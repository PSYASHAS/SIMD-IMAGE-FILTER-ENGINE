; ============================================================================
; sharpen.asm - Scalar and (Phase 4) SIMD 3x3 image sharpening
;
; C Signature (System V AMD64 ABI):
;   void sharpen_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
;
; Border Policy: Copy border (perimeter pixels and sub-3x3 images copied).
; Kernel [0 -1 0; -1 5 -1; 0 -1 0]:
;   val = 5*p11 - p01 - p10 - p12 - p21
;   dst[y*w + x] = clamp(val, 0, 255)
; ============================================================================

%include "abi_macros.inc"

section .text

global sharpen_scalar
global sharpen_simd

; ----------------------------------------------------------------------------
; void sharpen_scalar(const uint8_t *src, uint8_t *dst, int w, int h)
; Reuses 3x3 row-pointer addressing, callee-saved register preservation,
; LEA 5x scaling, and branchless cmov saturation clamping.
; ----------------------------------------------------------------------------
sharpen_scalar:
    push    rbp                     ; establish stack frame
    mov     rbp, rsp
    LOAD_4ARGS                      ; rdi=src, rsi=dst, edx=w, ecx=h
    push    rbx                     ; rbx = row index y
    push    r12                     ; r12 = w (stride)
    push    r13                     ; r13 = h
    push    r14                     ; r14 = src base pointer
    push    r15                     ; r15 = dst base pointer

    movsxd  r12, edx                ; r12 = width
    movsxd  r13, ecx                ; r13 = height
    mov     r14, rdi                ; r14 = src
    mov     r15, rsi                ; r15 = dst

    test    r12, r12
    jle     .done
    test    r13, r13
    jle     .done

    ; Sub-3x3 images: copy entire buffer unchanged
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

    ; Process interior rows y = 1 .. h - 2
    mov     rbx, 1

.row_loop:
    lea     rax, [r13 - 1]
    cmp     rbx, rax
    jge     .done

    ; Row pointers: r8 = row y-1, r9 = row y, r10 = row y+1, r11 = dst row y
    mov     rax, rbx
    imul    rax, r12
    lea     r9, [r14 + rax]
    mov     r8, r9
    sub     r8, r12
    lea     r10, [r9 + r12]
    lea     r11, [r15 + rax]

    ; Copy left and right border pixels for row y
    mov     al, [r9]
    mov     [r11], al
    mov     al, [r9 + r12 - 1]
    mov     [r11 + r12 - 1], al

    ; Interior columns x = 1 .. w - 2
    mov     rcx, 1

.col_loop:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

    ; val = 5*p11 - p01 - p10 - p12 - p21
    movzx   eax, byte [r9 + rcx]        ; p11
    lea     eax, [eax + eax * 4]        ; 5 * p11

    movzx   edx, byte [r8 + rcx]        ; p01 (top)
    sub     eax, edx
    movzx   edx, byte [r9 + rcx - 1]    ; p10 (left)
    sub     eax, edx
    movzx   edx, byte [r9 + rcx + 1]    ; p12 (right)
    sub     eax, edx
    movzx   edx, byte [r10 + rcx]       ; p21 (bottom)
    sub     eax, edx

    ; Clamp to [0, 255]
    xor     edx, edx
    test    eax, eax
    cmovs   eax, edx
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx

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
; Phase 4 placeholder for sharpen_simd (passthrough for now)
; ----------------------------------------------------------------------------
sharpen_simd:
    LOAD_4ARGS
    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdx, rdx
    jle     .simd_done
    test    rcx, rcx
    jle     .simd_done
    imul    rcx, rdx
    cld
    rep     movsb
.simd_done:
    RESTORE_4ARGS
    ret

GNU_STACK_NOTE
