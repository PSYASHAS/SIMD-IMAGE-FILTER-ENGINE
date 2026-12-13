; ============================================================================
; sobel.asm - Scalar and SSE2 SIMD 3x3 Sobel edge detection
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
    push    rbx                     ; rbx = row index y
    push    r12                     ; r12 = w (stride)
    push    r13                     ; r13 = h
    push    r14                     ; r14 = src
    push    r15                     ; r15 = dst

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

    ; Zero top row (y = 0)
    xor     eax, eax
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     stosb

    ; Zero bottom row (y = h - 1)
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
    lea     r9, [r14 + rax]         ; row y
    mov     r8, r9
    sub     r8, r12                 ; row y-1
    lea     r10, [r9 + r12]         ; row y+1
    lea     r11, [r15 + rax]        ; dst row y

    mov     byte [r11], 0
    mov     byte [r11 + r12 - 1], 0

    mov     rcx, 1

.col_loop:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

    ; gx = (p02 - p00) + 2*(p12 - p10) + (p22 - p20)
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

    ; |gx|
    mov     edx, eax
    sar     edx, 31
    xor     eax, edx
    sub     eax, edx

    ; gy = (p20 + 2*p21 + p22) - (p00 + 2*p01 + p02)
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

    ; |gy|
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
; Processes 8 interior pixels per iteration using pure SSE2 (xmm0..xmm5 only),
; widening bytes -> signed int16, computing |gx|+|gy| via pmaxsw, and
; clamping to [0, 255] via packuswb + scalar tail loop for remaining columns.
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

    movsxd  r12, edx                ; r12 = width
    movsxd  r13, ecx                ; r13 = height
    mov     r14, rdi                ; r14 = src
    mov     r15, rsi                ; r15 = dst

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

    ; Zero top row (y = 0)
    xor     eax, eax
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     stosb

    ; Zero bottom row (y = h - 1)
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    xor     eax, eax
    rep     stosb

    pxor    xmm5, xmm5              ; xmm5 = 0 for punpcklbw zero-extension
    mov     rbx, 1                  ; y = 1

.simd_row_loop:
    lea     rax, [r13 - 1]
    cmp     rbx, rax
    jge     .simd_done

    mov     rax, rbx
    imul    rax, r12
    lea     r9, [r14 + rax]         ; row y
    mov     r8, r9
    sub     r8, r12                 ; row y-1
    lea     r10, [r9 + r12]         ; row y+1
    lea     r11, [r15 + rax]        ; dst row y

    mov     byte [r11], 0
    mov     byte [r11 + r12 - 1], 0

    mov     rcx, 1                  ; x = 1
    lea     rdx, [r12 - 8]          ; vector limit (reads up to x + 1 + 7 <= w - 1)

.simd_vec_loop:
    cmp     rcx, rdx
    jge     .simd_tail_check

    ; --- gx = (p02 - p00) + 2*(p12 - p10) + (p22 - p20) in xmm0 ---
    movq      xmm0, [r8 + rcx + 1]
    punpcklbw xmm0, xmm5            ; p02
    movq      xmm1, [r8 + rcx - 1]
    punpcklbw xmm1, xmm5            ; p00
    psubw     xmm0, xmm1            ; p02 - p00

    movq      xmm1, [r9 + rcx + 1]
    punpcklbw xmm1, xmm5            ; p12
    movq      xmm2, [r9 + rcx - 1]
    punpcklbw xmm2, xmm5            ; p10
    psubw     xmm1, xmm2            ; p12 - p10
    psllw     xmm1, 1               ; 2*(p12 - p10)
    paddw     xmm0, xmm1

    movq      xmm1, [r10 + rcx + 1]
    punpcklbw xmm1, xmm5            ; p22
    movq      xmm2, [r10 + rcx - 1]
    punpcklbw xmm2, xmm5            ; p20
    psubw     xmm1, xmm2            ; p22 - p20
    paddw     xmm0, xmm1            ; xmm0 = gx (signed int16)

    ; |gx| using pure SSE2: max(gx, -gx)
    pxor      xmm2, xmm2
    psubw     xmm2, xmm0
    pmaxsw    xmm0, xmm2            ; xmm0 = |gx|

    ; --- gy = (p20 + 2*p21 + p22) - (p00 + 2*p01 + p02) in xmm1 ---
    movq      xmm1, [r10 + rcx - 1]
    punpcklbw xmm1, xmm5            ; p20
    movq      xmm2, [r10 + rcx]
    punpcklbw xmm2, xmm5            ; p21
    psllw     xmm2, 1               ; 2*p21
    paddw     xmm1, xmm2
    movq      xmm2, [r10 + rcx + 1]
    punpcklbw xmm2, xmm5            ; p22
    paddw     xmm1, xmm2

    movq      xmm2, [r8 + rcx - 1]
    punpcklbw xmm2, xmm5            ; p00
    psubw     xmm1, xmm2
    movq      xmm2, [r8 + rcx]
    punpcklbw xmm2, xmm5            ; p01
    psllw     xmm2, 1               ; 2*p01
    psubw     xmm1, xmm2
    movq      xmm2, [r8 + rcx + 1]
    punpcklbw xmm2, xmm5            ; p02
    psubw     xmm1, xmm2            ; xmm1 = gy (signed int16)

    ; |gy| using pure SSE2: max(gy, -gy)
    pxor      xmm2, xmm2
    psubw     xmm2, xmm1
    pmaxsw    xmm1, xmm2            ; xmm1 = |gy|

    paddw     xmm0, xmm1            ; |gx| + |gy| (0..2040, fits in int16)
    packuswb  xmm0, xmm0            ; saturate int16 -> uint8 [0, 255]
    movq      [r11 + rcx], xmm0     ; store 8 output pixels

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
