; ============================================================================
; sobel.asm - Scalar and Optimized SSE2 SIMD 3x3 Sobel edge detection
;
; C Signature (System V AMD64 ABI):
;   void sobel_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
;   void sobel_simd  (const uint8_t *src, uint8_t *dst, int w, int h);
;
; Border Policy: Zero border (perimeter pixels and sub-3x3 images set to 0).
; Formula (interior 1 <= x <= w-2, 1 <= y <= h-2):
;   gx = (-p00 + p02) + 2*(p12 - p10) + (-p20 + p22)
;   gy = (p20 + 2*p21 + p22) - (p00 + 2*p01 + p02)
;   dst[y*w + x] = clamp(|gx| + |gy|, 0, 255)
; ============================================================================

%include "abi_macros.inc"

section .text

global sobel_scalar
global sobel_simd

; ----------------------------------------------------------------------------
; void sobel_scalar(const uint8_t *src, uint8_t *dst, int w, int h)
; ----------------------------------------------------------------------------
sobel_scalar:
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
    jl      .zero_all
    cmp     r13, 3
    jl      .zero_all

    xor     eax, eax
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     stosb

    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    xor     eax, eax
    rep     stosb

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

    mov     byte [r11], 0
    mov     byte [r11 + r12 - 1], 0

    mov     rcx, 1

.col_loop:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

    movzx   eax, byte [r8 + rcx + 1]
    movzx   edx, byte [r8 + rcx - 1]
    sub     eax, edx

    movzx   edx, byte [r9 + rcx + 1]
    movzx   esi, byte [r9 + rcx - 1]
    sub     edx, esi
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [r10 + rcx + 1]
    movzx   esi, byte [r10 + rcx - 1]
    sub     edx, esi
    add     eax, edx

    mov     edx, eax
    sar     edx, 31
    xor     eax, edx
    sub     eax, edx

    movzx   edi, byte [r10 + rcx - 1]
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     edi, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     edi, edx

    movzx   edx, byte [r8 + rcx - 1]
    sub     edi, edx
    movzx   edx, byte [r8 + rcx]
    shl     edx, 1
    sub     edi, edx
    movzx   edx, byte [r8 + rcx + 1]
    sub     edi, edx

    mov     edx, edi
    sar     edx, 31
    xor     edi, edx
    sub     edi, edx

    add     eax, edi
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx
    mov     [r11 + rcx], al

    inc     rcx
    jmp     .col_loop

.next_row:
    inc     rbx
    jmp     .row_loop

.zero_all:
    mov     rcx, r12
    imul    rcx, r13
    xor     eax, eax
    mov     rdi, r15
    cld
    rep     stosb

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
; void sobel_simd(const uint8_t *src, uint8_t *dst, int w, int h)
; Cuts memory loads 4x (12 loads -> 3 loads per 8 pixels) by loading each
; row once with movdqu at offset -1 and extracting 0, +1 via psrldq to compute
; both gx (xmm3) and gy (xmm4) from registers. Uses ONLY volatile xmm0..xmm5.
; ----------------------------------------------------------------------------
sobel_simd:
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
    jl      .simd_zero_all
    cmp     r13, 3
    jl      .simd_zero_all

    xor     eax, eax
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     stosb

    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    xor     eax, eax
    rep     stosb

    pxor    xmm5, xmm5              ; xmm5 = 0 for punpcklbw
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

    mov     byte [r11], 0
    mov     byte [r11 + r12 - 1], 0

    mov     rcx, 1
    lea     rdx, [r12 - 14]         ; safe 16B movdqu limit

.simd_vec_loop:
    cmp     rcx, rdx
    jge     .simd_tail_check

    ; --- Row y-1 (1 load -> p00, p01, p02) ---
    movdqu    xmm1, [r8 + rcx - 1]
    movdqa    xmm0, xmm1
    punpcklbw xmm0, xmm5            ; p00
    psrldq    xmm1, 1
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5            ; p01
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5            ; p02

    movdqa    xmm3, xmm1
    psubw     xmm3, xmm0            ; xmm3 = gx = p02 - p00

    psllw     xmm2, 1               ; 2*p01
    paddw     xmm0, xmm2
    paddw     xmm0, xmm1
    pxor      xmm4, xmm4
    psubw     xmm4, xmm0            ; xmm4 = gy = -(p00 + 2*p01 + p02)

    ; --- Row y (1 load -> p10, p12) ---
    movdqu    xmm1, [r9 + rcx - 1]
    movdqa    xmm0, xmm1
    punpcklbw xmm0, xmm5            ; p10
    psrldq    xmm1, 2
    punpcklbw xmm1, xmm5            ; p12
    psubw     xmm1, xmm0            ; p12 - p10
    psllw     xmm1, 1               ; 2*(p12 - p10)
    paddw     xmm3, xmm1            ; gx += 2*(p12 - p10)

    ; --- Row y+1 (1 load -> p20, p21, p22) ---
    movdqu    xmm1, [r10 + rcx - 1]
    movdqa    xmm0, xmm1
    punpcklbw xmm0, xmm5            ; p20
    psrldq    xmm1, 1
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5            ; p21
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5            ; p22

    paddw     xmm3, xmm1
    psubw     xmm3, xmm0            ; gx += p22 - p20

    psllw     xmm2, 1               ; 2*p21
    paddw     xmm4, xmm0
    paddw     xmm4, xmm2
    paddw     xmm4, xmm1            ; gy += p20 + 2*p21 + p22

    ; |gx| in xmm3, |gy| in xmm4 using pure SSE2 pmaxsw
    pxor      xmm2, xmm2
    psubw     xmm2, xmm3
    pmaxsw    xmm3, xmm2            ; |gx|

    pxor      xmm2, xmm2
    psubw     xmm2, xmm4
    pmaxsw    xmm4, xmm2            ; |gy|

    paddw     xmm3, xmm4            ; |gx| + |gy|
    packuswb  xmm3, xmm3            ; saturate to [0, 255]
    movq      [r11 + rcx], xmm3

    add     rcx, 8
    jmp     .simd_vec_loop

.simd_tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .simd_next_row

.simd_tail_loop:
    movzx   eax, byte [r8 + rcx + 1]
    movzx   edx, byte [r8 + rcx - 1]
    sub     eax, edx

    movzx   edx, byte [r9 + rcx + 1]
    movzx   esi, byte [r9 + rcx - 1]
    sub     edx, esi
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [r10 + rcx + 1]
    movzx   esi, byte [r10 + rcx - 1]
    sub     edx, esi
    add     eax, edx

    mov     edx, eax
    sar     edx, 31
    xor     eax, edx
    sub     eax, edx

    movzx   edi, byte [r10 + rcx - 1]
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     edi, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     edi, edx

    movzx   edx, byte [r8 + rcx - 1]
    sub     edi, edx
    movzx   edx, byte [r8 + rcx]
    shl     edx, 1
    sub     edi, edx
    movzx   edx, byte [r8 + rcx + 1]
    sub     edi, edx

    mov     edx, edi
    sar     edx, 31
    xor     edi, edx
    sub     edi, edx

    add     eax, edi
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx
    mov     [r11 + rcx], al

    inc     rcx
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jl      .simd_tail_loop

.simd_next_row:
    inc     rbx
    jmp     .simd_row_loop

.simd_zero_all:
    mov     rcx, r12
    imul    rcx, r13
    xor     eax, eax
    mov     rdi, r15
    cld
    rep     stosb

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
