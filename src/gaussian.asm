; ============================================================================
; gaussian.asm - Scalar and SSE2 SIMD 3x3 Gaussian smoothing
;
; C Signature (System V AMD64 ABI):
;   void gaussian_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
;   void gaussian_simd  (const uint8_t *src, uint8_t *dst, int w, int h);
;
; Border Policy: Copy border (perimeter pixels and sub-3x3 images copied).
; Kernel [1 2 1; 2 4 2; 1 2 1] / 16:
;   sum = (p00 + 2*p01 + p02) + (2*p10 + 4*p11 + 2*p12) + (p20 + 2*p21 + p22)
;   dst[y*w + x] = sum >> 4
; ============================================================================

%include "abi_macros.inc"

section .text

global gaussian_scalar
global gaussian_simd

; ----------------------------------------------------------------------------
; void gaussian_scalar(const uint8_t *src, uint8_t *dst, int w, int h)
; ----------------------------------------------------------------------------
gaussian_scalar:
    push    rbp
    mov     rbp, rsp
    LOAD_4ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    movsxd  r12, edx
    movsxd  r13, ecx
    mov     r14, rdi
    mov     r15, rsi

    test    r14, r14
    jz      .done
    test    r15, r15
    jz      .done
    test    r12, r12
    jle     .done
    test    r13, r13
    jle     .done

    cmp     r12, 3
    jl      .copy_all
    cmp     r13, 3
    jl      .copy_all

    ; Copy top border row (y = 0)
    mov     rsi, r14
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     movsb

    ; Copy bottom border row (y = h - 1)
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    rep     movsb

    mov     rbx, 1

.row_loop:
    lea     rax, [r13 - 1]
    cmp     rbx, rax
    jge     .done

    mov     rax, rbx
    imul    rax, r12
    lea     r9, [r14 + rax]
    mov     r8, r9
    sub     r8, r12
    lea     r10, [r9 + r12]
    lea     r11, [r15 + rax]

    mov     al, [r9]
    mov     [r11], al
    mov     al, [r9 + r12 - 1]
    mov     [r11 + r12 - 1], al

    mov     rcx, 1

.col_loop:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

    movzx   eax, byte [r8 + rcx - 1]
    movzx   edx, byte [r8 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r8 + rcx + 1]
    add     eax, edx

    movzx   edx, byte [r9 + rcx - 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r9 + rcx]
    shl     edx, 2
    add     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [r10 + rcx - 1]
    add     eax, edx
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     eax, edx

    shr     eax, 4
    mov     [r11 + rcx], al

    inc     rcx
    jmp     .col_loop

.next_row:
    inc     rbx
    jmp     .row_loop

.copy_all:
    mov     rcx, r12
    imul    rcx, r13
    mov     rsi, r14
    mov     rdi, r15
    cld
    rep     movsb

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_4ARGS
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; void gaussian_simd(const uint8_t *src, uint8_t *dst, int w, int h)
; Processes 8 interior pixels per iteration using SSE2 (xmm0, xmm1, xmm5 only)
; + scalar tail loop + copy border handling.
; ----------------------------------------------------------------------------
gaussian_simd:
    push    rbp
    mov     rbp, rsp
    LOAD_4ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    movsxd  r12, edx
    movsxd  r13, ecx
    mov     r14, rdi
    mov     r15, rsi

    test    r14, r14
    jz      .simd_done
    test    r15, r15
    jz      .simd_done
    test    r12, r12
    jle     .simd_done
    test    r13, r13
    jle     .simd_done

    cmp     r12, 3
    jl      .simd_copy_all
    cmp     r13, 3
    jl      .simd_copy_all

    ; Copy top border row (y = 0)
    mov     rsi, r14
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     movsb

    ; Copy bottom border row (y = h - 1)
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    rep     movsb

    pxor    xmm5, xmm5              ; xmm5 = 0 for punpcklbw zero-extension
    mov     rbx, 1

.simd_row_loop:
    lea     rax, [r13 - 1]
    cmp     rbx, rax
    jge     .simd_done

    mov     rax, rbx
    imul    rax, r12
    lea     r9, [r14 + rax]
    mov     r8, r9
    sub     r8, r12
    lea     r10, [r9 + r12]
    lea     r11, [r15 + rax]

    mov     al, [r9]
    mov     [r11], al
    mov     al, [r9 + r12 - 1]
    mov     [r11 + r12 - 1], al

    mov     rcx, 1
    lea     rdx, [r12 - 8]          ; vector limit

.simd_vec_loop:
    cmp     rcx, rdx
    jge     .simd_tail_check

    ; Row y-1: p00 + 2*p01 + p02
    movq      xmm0, [r8 + rcx - 1]
    punpcklbw xmm0, xmm5
    movq      xmm1, [r8 + rcx]
    punpcklbw xmm1, xmm5
    psllw     xmm1, 1
    paddw     xmm0, xmm1
    movq      xmm1, [r8 + rcx + 1]
    punpcklbw xmm1, xmm5
    paddw     xmm0, xmm1

    ; Row y: 2*p10 + 4*p11 + 2*p12
    movq      xmm1, [r9 + rcx - 1]
    punpcklbw xmm1, xmm5
    psllw     xmm1, 1
    paddw     xmm0, xmm1
    movq      xmm1, [r9 + rcx]
    punpcklbw xmm1, xmm5
    psllw     xmm1, 2
    paddw     xmm0, xmm1
    movq      xmm1, [r9 + rcx + 1]
    punpcklbw xmm1, xmm5
    psllw     xmm1, 1
    paddw     xmm0, xmm1

    ; Row y+1: p20 + 2*p21 + p22
    movq      xmm1, [r10 + rcx - 1]
    punpcklbw xmm1, xmm5
    paddw     xmm0, xmm1
    movq      xmm1, [r10 + rcx]
    punpcklbw xmm1, xmm5
    psllw     xmm1, 1
    paddw     xmm0, xmm1
    movq      xmm1, [r10 + rcx + 1]
    punpcklbw xmm1, xmm5
    paddw     xmm0, xmm1

    psrlw     xmm0, 4               ; exact / 16
    packuswb  xmm0, xmm0
    movq      [r11 + rcx], xmm0

    add     rcx, 8
    jmp     .simd_vec_loop

.simd_tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .simd_next_row

.simd_tail_loop:
    movzx   eax, byte [r8 + rcx - 1]
    movzx   edx, byte [r8 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r8 + rcx + 1]
    add     eax, edx

    movzx   edx, byte [r9 + rcx - 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r9 + rcx]
    shl     edx, 2
    add     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [r10 + rcx - 1]
    add     eax, edx
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     eax, edx

    shr     eax, 4
    mov     [r11 + rcx], al

    inc     rcx
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jl      .simd_tail_loop

.simd_next_row:
    inc     rbx
    jmp     .simd_row_loop

.simd_copy_all:
    mov     rcx, r12
    imul    rcx, r13
    mov     rsi, r14
    mov     rdi, r15
    cld
    rep     movsb

.simd_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_4ARGS
    pop     rbp
    ret

GNU_STACK_NOTE
