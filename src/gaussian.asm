; ============================================================================
; gaussian.asm - Scalar and Optimized SSE2 SIMD 3x3 Gaussian smoothing
;
; C Signature (System V AMD64 ABI):
;   void gaussian_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
;   void gaussian_simd  (const uint8_t *src, uint8_t *dst, int w, int h);
;
; Border Policy: Copy border (perimeter pixels and sub-3x3 images copied).
; Kernel [1 2 1; 2 4 2; 1 2 1] / 16:
;   sum = H(y-1) + 2*H(y) + H(y+1), where H(r) = p[r,x-1] + 2*p[r,x] + p[r,x+1]
;   dst[y*w + x] = sum >> 4
; ============================================================================

%include "abi_macros.inc"

section .text

global gaussian_scalar
global gaussian_simd

; Macro: compute H(row) = p_left + 2*p_mid + p_right for 8 pixels into %2
; using 1 unaligned 16-byte load at [%1 + rcx - 1] and psrldq horizontal reuse.
; Clobbers xmm0, xmm1; assumes xmm5 == 0.
%macro GAUSS_HORIZ_ROW 2
    movdqu    xmm0, [%1 + rcx - 1]      ; 1 load replaces 3 loads (-1, 0, +1)
    movdqa    xmm1, xmm0
    punpcklbw xmm0, xmm5                ; p_left
    psrldq    xmm1, 1
    movdqa    %2, xmm1
    punpcklbw %2, xmm5                  ; p_mid
    psllw     %2, 1                     ; 2*p_mid
    paddw     %2, xmm0                  ; p_left + 2*p_mid
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5                ; p_right
    paddw     %2, xmm1                  ; p_left + 2*p_mid + p_right
%endmacro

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
; 2x vertically unrolled (rows y and y+1 simultaneously) + horizontal
; movdqu/psrldq register reuse: processes 16 output pixels from just 4 loads
; (reusing H(y) in xmm2 and H(y+1) in xmm3 across both output rows).
; Uses ONLY volatile xmm0..xmm5.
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

    movsxd  r12, edx                ; width
    movsxd  r13, ecx                ; height
    mov     r14, rdi                ; src
    mov     r15, rsi                ; dst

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
    mov     rbx, 1                  ; y = 1

; --- 2x vertically unrolled row loop: y and y+1 together while y < h - 2 ---
.simd_2row_loop:
    lea     rax, [r13 - 2]
    cmp     rbx, rax
    jge     .simd_single_row_check

    mov     rax, rbx
    imul    rax, r12
    lea     r9, [r14 + rax]         ; src row y
    mov     r8, r9
    sub     r8, r12                 ; src row y-1
    lea     r10, [r9 + r12]         ; src row y+1
    lea     r11, [r15 + rax]        ; dst row y

    ; Copy left and right borders for row y and row y+1
    mov     al, [r9]
    mov     [r11], al
    mov     al, [r9 + r12 - 1]
    mov     [r11 + r12 - 1], al

    mov     al, [r10]
    mov     [r11 + r12], al
    lea     rax, [r10 + r12 - 1]
    mov     dl, [rax]
    lea     rax, [r11 + r12]
    mov     [rax + r12 - 1], dl

    mov     rcx, 1
    lea     rdx, [r12 - 14]         ; safe 16B movdqu limit: (x-1)+15 <= w-1

.simd_2row_vec_loop:
    cmp     rcx, rdx
    jge     .simd_2row_tail_check

    GAUSS_HORIZ_ROW r8,  xmm4       ; xmm4 = H(y-1)
    GAUSS_HORIZ_ROW r9,  xmm2       ; xmm2 = H(y)   (reused for row y+1!)
    GAUSS_HORIZ_ROW r10, xmm3       ; xmm3 = H(y+1) (reused for row y+1!)

    ; Row y output: (H(y-1) + 2*H(y) + H(y+1)) >> 4
    movdqa    xmm0, xmm2
    psllw     xmm0, 1
    paddw     xmm4, xmm0
    paddw     xmm4, xmm3
    psrlw     xmm4, 4
    packuswb  xmm4, xmm4
    movq      [r11 + rcx], xmm4

    ; Load row y+2 once and compute row y+1 output reusing H(y) & H(y+1)
    lea       rax, [r10 + r12]      ; src row y+2
    GAUSS_HORIZ_ROW rax, xmm4       ; xmm4 = H(y+2)

    movdqa    xmm0, xmm3
    psllw     xmm0, 1
    paddw     xmm2, xmm0            ; H(y) + 2*H(y+1)
    paddw     xmm2, xmm4            ; + H(y+2)
    psrlw     xmm2, 4
    packuswb  xmm2, xmm2
    lea       rax, [r11 + r12]      ; dst row y+1
    movq      [rax + rcx], xmm2

    add     rcx, 8
    jmp     .simd_2row_vec_loop

.simd_2row_tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .simd_2row_next

.simd_2row_tail_loop:
    ; Row y scalar pixel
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

    ; Row y+1 scalar pixel (rows r9, r10, r10+r12)
    lea     rsi, [r10 + r12]        ; src row y+2
    movzx   eax, byte [r9 + rcx - 1]
    movzx   edx, byte [r9 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    add     eax, edx

    movzx   edx, byte [r10 + rcx - 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r10 + rcx]
    shl     edx, 2
    add     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [rsi + rcx - 1]
    add     eax, edx
    movzx   edx, byte [rsi + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [rsi + rcx + 1]
    add     eax, edx
    shr     eax, 4
    lea     rdi, [r11 + r12]        ; dst row y+1
    mov     [rdi + rcx], al

    inc     rcx
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jl      .simd_2row_tail_loop

.simd_2row_next:
    add     rbx, 2
    jmp     .simd_2row_loop

; --- Leftover single interior row when (h - 2) is odd ---
.simd_single_row_check:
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
    lea     rdx, [r12 - 14]

.simd_1row_vec_loop:
    cmp     rcx, rdx
    jge     .simd_1row_tail_check

    GAUSS_HORIZ_ROW r8,  xmm4
    GAUSS_HORIZ_ROW r9,  xmm2
    GAUSS_HORIZ_ROW r10, xmm3

    psllw     xmm2, 1
    paddw     xmm4, xmm2
    paddw     xmm4, xmm3
    psrlw     xmm4, 4
    packuswb  xmm4, xmm4
    movq      [r11 + rcx], xmm4

    add     rcx, 8
    jmp     .simd_1row_vec_loop

.simd_1row_tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .simd_done

.simd_1row_tail_loop:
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
    jl      .simd_1row_tail_loop
    jmp     .simd_done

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
