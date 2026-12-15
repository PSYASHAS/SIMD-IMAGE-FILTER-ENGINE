; ============================================================================
; sharpen.asm - Scalar and Optimized SSE2 SIMD 3x3 image sharpening
;
; C Signature (System V AMD64 ABI):
;   void sharpen_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
;   void sharpen_simd  (const uint8_t *src, uint8_t *dst, int w, int h);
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
; ----------------------------------------------------------------------------
sharpen_scalar:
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

    movzx   eax, byte [r9 + rcx]
    lea     eax, [eax + eax * 4]    ; 5 * p11

    movzx   edx, byte [r8 + rcx]
    sub     eax, edx
    movzx   edx, byte [r9 + rcx - 1]
    sub     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    sub     eax, edx
    movzx   edx, byte [r10 + rcx]
    sub     eax, edx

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
; void sharpen_simd(const uint8_t *src, uint8_t *dst, int w, int h)
; 2x vertically unrolled (rows y and y+1 simultaneously) + horizontal
; movdqu/psrldq register reuse: 16 output pixels from 4 loads (reusing rows y
; and y+1 already in registers xmm3/xmm1/xmm0), pmullw 5x weight, packuswb.
; Uses ONLY volatile xmm0..xmm5.
; ----------------------------------------------------------------------------
sharpen_simd:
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

    pxor    xmm5, xmm5              ; xmm5 = 0 for punpcklbw
    mov     eax, 5
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00        ; xmm4 = 8 x int16(5) for pmullw
    mov     rbx, 1

; --- 2x vertically unrolled row loop: y and y+1 together ---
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
    lea     rdx, [r12 - 14]         ; safe 16B movdqu limit

.simd_2row_vec_loop:
    cmp     rcx, rdx
    jge     .simd_2row_tail_check

    ; Load row y-1 center (8 px)
    movq      xmm0, [r8 + rcx]
    punpcklbw xmm0, xmm5            ; xmm0 = p[y-1, x]

    ; Load row y (16 px) once -> extract p[y, x-1], p[y, x] (kept in xmm3), p[y, x+1]
    movdqu    xmm1, [r9 + rcx - 1]
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5            ; xmm2 = p[y, x-1]
    psrldq    xmm1, 1
    movdqa    xmm3, xmm1
    punpcklbw xmm3, xmm5            ; xmm3 = p[y, x] (reused for row y+1!)
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5            ; xmm1 = p[y, x+1]

    paddw     xmm0, xmm2            ; p[y-1, x] + p[y, x-1]
    paddw     xmm0, xmm1            ; + p[y, x+1]
    movdqa    xmm2, xmm3
    pmullw    xmm2, xmm4            ; 5 * p[y, x]
    psubw     xmm2, xmm0            ; xmm2 = 5*p[y,x] - top - left - right

    ; Load row y+1 (16 px) once -> reuse for BOTH row y bottom & row y+1 center/left/right
    movdqu    xmm1, [r10 + rcx - 1]
    movdqa    xmm0, xmm1
    psrldq    xmm0, 1
    punpcklbw xmm0, xmm5            ; xmm0 = p[y+1, x] (kept for row y+1!)

    psubw     xmm2, xmm0            ; finish row y
    packuswb  xmm2, xmm2
    movq      [r11 + rcx], xmm2     ; store 8 pixels to dst[y]

    ; Compute row y+1 reusing xmm1 (raw row y+1), xmm0 (p[y+1, x]), xmm3 (p[y, x])
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5            ; p[y+1, x-1]
    psrldq    xmm1, 2
    punpcklbw xmm1, xmm5            ; p[y+1, x+1]

    pmullw    xmm0, xmm4            ; 5 * p[y+1, x]
    psubw     xmm0, xmm3            ; - p[y, x]   (already in register!)
    psubw     xmm0, xmm2            ; - p[y+1, x-1]
    psubw     xmm0, xmm1            ; - p[y+1, x+1]

    lea       rax, [r10 + r12]      ; src row y+2
    movq      xmm1, [rax + rcx]
    punpcklbw xmm1, xmm5            ; p[y+2, x]
    psubw     xmm0, xmm1
    packuswb  xmm0, xmm0
    lea       rax, [r11 + r12]      ; dst row y+1
    movq      [rax + rcx], xmm0     ; store 8 pixels to dst[y+1]

    add     rcx, 8
    jmp     .simd_2row_vec_loop

.simd_2row_tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .simd_2row_next

.simd_2row_tail_loop:
    ; Row y scalar pixel
    movzx   eax, byte [r9 + rcx]
    lea     eax, [eax + eax * 4]
    movzx   edx, byte [r8 + rcx]
    sub     eax, edx
    movzx   edx, byte [r9 + rcx - 1]
    sub     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    sub     eax, edx
    movzx   edx, byte [r10 + rcx]
    sub     eax, edx
    xor     edx, edx
    test    eax, eax
    cmovs   eax, edx
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx
    mov     [r11 + rcx], al

    ; Row y+1 scalar pixel
    lea     rsi, [r10 + r12]
    movzx   eax, byte [r10 + rcx]
    lea     eax, [eax + eax * 4]
    movzx   edx, byte [r9 + rcx]
    sub     eax, edx
    movzx   edx, byte [r10 + rcx - 1]
    sub     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    sub     eax, edx
    movzx   edx, byte [rsi + rcx]
    sub     eax, edx
    xor     edx, edx
    test    eax, eax
    cmovs   eax, edx
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx
    lea     rdi, [r11 + r12]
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

    movdqu    xmm1, [r9 + rcx - 1]
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5            ; p10
    psrldq    xmm1, 1
    movdqa    xmm0, xmm1
    punpcklbw xmm0, xmm5            ; p11
    pmullw    xmm0, xmm4            ; 5 * p11
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5            ; p12

    psubw     xmm0, xmm2
    psubw     xmm0, xmm1
    movq      xmm1, [r8 + rcx]
    punpcklbw xmm1, xmm5            ; p01
    psubw     xmm0, xmm1
    movq      xmm1, [r10 + rcx]
    punpcklbw xmm1, xmm5            ; p21
    psubw     xmm0, xmm1

    packuswb  xmm0, xmm0
    movq      [r11 + rcx], xmm0

    add     rcx, 8
    jmp     .simd_1row_vec_loop

.simd_1row_tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .simd_done

.simd_1row_tail_loop:
    movzx   eax, byte [r9 + rcx]
    lea     eax, [eax + eax * 4]

    movzx   edx, byte [r8 + rcx]
    sub     eax, edx
    movzx   edx, byte [r9 + rcx - 1]
    sub     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    sub     eax, edx
    movzx   edx, byte [r10 + rcx]
    sub     eax, edx

    xor     edx, edx
    test    eax, eax
    cmovs   eax, edx
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx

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
