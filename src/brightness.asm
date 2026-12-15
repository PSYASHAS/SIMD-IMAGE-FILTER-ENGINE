; ============================================================================
; brightness.asm - Scalar and 4x-unrolled SSE2 brightness/contrast adjustment
;
; C Signature (System V AMD64 ABI):
;   void brightness_contrast_scalar(const uint8_t *src, uint8_t *dst,
;                                   int w, int h,
;                                   int brightness, int contrast_pct);
;   void brightness_contrast_simd  (const uint8_t *src, uint8_t *dst,
;                                   int w, int h,
;                                   int brightness, int contrast_pct);
;
; Formula:
;   val = (((int)src[i] - 128) * contrast_pct) / 100 + 128 + brightness
;   dst[i] = clamp(val, 0, 255)
; ============================================================================

%include "abi_macros.inc"

section .text

global brightness_contrast_scalar
global brightness_contrast_simd

; ----------------------------------------------------------------------------
; void brightness_contrast_scalar(...)
; ----------------------------------------------------------------------------
brightness_contrast_scalar:
    LOAD_6ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdi, rdi
    jz      .done
    test    rsi, rsi
    jz      .done
    test    rdx, rdx
    jle     .done
    test    rcx, rcx
    jle     .done

    mov     r12, rcx
    imul    r12, rdx

    mov     r13d, r9d
    mov     r14d, r8d
    add     r14d, 128
    mov     r15d, 100
    xor     rbx, rbx

.scalar_loop:
    movzx   eax, byte [rdi + rbx]
    sub     eax, 128
    imul    eax, r13d
    cdq
    idiv    r15d
    add     eax, r14d

    xor     ecx, ecx
    test    eax, eax
    cmovs   eax, ecx
    mov     ecx, 255
    cmp     eax, 255
    cmovg   eax, ecx

    mov     [rsi + rbx], al
    inc     rbx
    cmp     rbx, r12
    jl      .scalar_loop

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

; ----------------------------------------------------------------------------
; void brightness_contrast_simd(...)
; - Fast path (contrast_pct == 100): 4x unrolled (64 px/iter) paddusb/psubusb
;   with aligned movdqa fast path when ((src|dst)&15)==0, plus 16B & tail.
; - Contrast path (contrast_pct != 100): aligned movdqa when possible,
;   punpcklbw/punpckhbw widening, pmullw, pmulhw /100, packuswb + tail.
; Uses ONLY volatile xmm0..xmm5.
; ----------------------------------------------------------------------------
brightness_contrast_simd:
    LOAD_6ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rax, rsp
    and     rsp, -16
    sub     rsp, 80
    mov     [rsp + 64], rax

    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdi, rdi
    jz      .simd_done
    test    rsi, rsi
    jz      .simd_done
    test    rdx, rdx
    jle     .simd_done
    test    rcx, rcx
    jle     .simd_done

    mov     r12, rcx
    imul    r12, rdx
    mov     r13d, r9d               ; contrast_pct
    mov     r14d, r8d               ; brightness
    mov     r15d, 100

    cmp     r13d, 0
    jl      .tail_only
    cmp     r13d, 255
    jg      .tail_only
    cmp     r14d, -255
    jl      .tail_only
    cmp     r14d, 255
    jg      .tail_only

    xor     rbx, rbx
    mov     r10, r12
    and     r10, -16
    jz      .tail_check_setup

    ; Check 16-byte alignment of (src | dst) -> r11 = 0 if aligned
    mov     r11, rdi
    or      r11, rsi
    and     r11, 15

    cmp     r13d, 100
    jne     .contrast_simd_setup

    ; --- Fast packed-byte brightness path (contrast == 100) ---
    test    r14d, r14d
    js      .sub_brightness_setup

    ; Positive brightness: paddusb (4x unrolled = 64 bytes/iter)
    mov     eax, r14d
    imul    eax, 0x01010101
    movd    xmm4, eax
    pshufd  xmm4, xmm4, 0x00

    mov     r9, r12
    and     r9, -64
    test    r11, r11
    jnz     .padd_unaligned64_check

    test    r9, r9
    jz      .padd_aligned16_check

.padd_aligned64_loop:
    movdqa  xmm0, [rdi + rbx]
    movdqa  xmm1, [rdi + rbx + 16]
    movdqa  xmm2, [rdi + rbx + 32]
    movdqa  xmm3, [rdi + rbx + 48]
    paddusb xmm0, xmm4
    paddusb xmm1, xmm4
    paddusb xmm2, xmm4
    paddusb xmm3, xmm4
    movdqa  [rsi + rbx], xmm0
    movdqa  [rsi + rbx + 16], xmm1
    movdqa  [rsi + rbx + 32], xmm2
    movdqa  [rsi + rbx + 48], xmm3
    add     rbx, 64
    cmp     rbx, r9
    jl      .padd_aligned64_loop

.padd_aligned16_check:
    cmp     rbx, r10
    jge     .tail_check_setup

.padd_aligned16_loop:
    movdqa  xmm0, [rdi + rbx]
    paddusb xmm0, xmm4
    movdqa  [rsi + rbx], xmm0
    add     rbx, 16
    cmp     rbx, r10
    jl      .padd_aligned16_loop
    jmp     .tail_check_setup

.padd_unaligned64_check:
    test    r9, r9
    jz      .padd_unaligned16_check

.padd_unaligned64_loop:
    movdqu  xmm0, [rdi + rbx]
    movdqu  xmm1, [rdi + rbx + 16]
    movdqu  xmm2, [rdi + rbx + 32]
    movdqu  xmm3, [rdi + rbx + 48]
    paddusb xmm0, xmm4
    paddusb xmm1, xmm4
    paddusb xmm2, xmm4
    paddusb xmm3, xmm4
    movdqu  [rsi + rbx], xmm0
    movdqu  [rsi + rbx + 16], xmm1
    movdqu  [rsi + rbx + 32], xmm2
    movdqu  [rsi + rbx + 48], xmm3
    add     rbx, 64
    cmp     rbx, r9
    jl      .padd_unaligned64_loop

.padd_unaligned16_check:
    cmp     rbx, r10
    jge     .tail_check_setup

.padd_unaligned16_loop:
    movdqu  xmm0, [rdi + rbx]
    paddusb xmm0, xmm4
    movdqu  [rsi + rbx], xmm0
    add     rbx, 16
    cmp     rbx, r10
    jl      .padd_unaligned16_loop
    jmp     .tail_check_setup

.sub_brightness_setup:
    ; Negative brightness: psubusb (4x unrolled = 64 bytes/iter)
    mov     eax, r14d
    neg     eax
    imul    eax, 0x01010101
    movd    xmm4, eax
    pshufd  xmm4, xmm4, 0x00

    mov     r9, r12
    and     r9, -64
    test    r11, r11
    jnz     .psub_unaligned64_check

    test    r9, r9
    jz      .psub_aligned16_check

.psub_aligned64_loop:
    movdqa  xmm0, [rdi + rbx]
    movdqa  xmm1, [rdi + rbx + 16]
    movdqa  xmm2, [rdi + rbx + 32]
    movdqa  xmm3, [rdi + rbx + 48]
    psubusb xmm0, xmm4
    psubusb xmm1, xmm4
    psubusb xmm2, xmm4
    psubusb xmm3, xmm4
    movdqa  [rsi + rbx], xmm0
    movdqa  [rsi + rbx + 16], xmm1
    movdqa  [rsi + rbx + 32], xmm2
    movdqa  [rsi + rbx + 48], xmm3
    add     rbx, 64
    cmp     rbx, r9
    jl      .psub_aligned64_loop

.psub_aligned16_check:
    cmp     rbx, r10
    jge     .tail_check_setup

.psub_aligned16_loop:
    movdqa  xmm0, [rdi + rbx]
    psubusb xmm0, xmm4
    movdqa  [rsi + rbx], xmm0
    add     rbx, 16
    cmp     rbx, r10
    jl      .psub_aligned16_loop
    jmp     .tail_check_setup

.psub_unaligned64_check:
    test    r9, r9
    jz      .psub_unaligned16_check

.psub_unaligned64_loop:
    movdqu  xmm0, [rdi + rbx]
    movdqu  xmm1, [rdi + rbx + 16]
    movdqu  xmm2, [rdi + rbx + 32]
    movdqu  xmm3, [rdi + rbx + 48]
    psubusb xmm0, xmm4
    psubusb xmm1, xmm4
    psubusb xmm2, xmm4
    psubusb xmm3, xmm4
    movdqu  [rsi + rbx], xmm0
    movdqu  [rsi + rbx + 16], xmm1
    movdqu  [rsi + rbx + 32], xmm2
    movdqu  [rsi + rbx + 48], xmm3
    add     rbx, 64
    cmp     rbx, r9
    jl      .psub_unaligned64_loop

.psub_unaligned16_check:
    cmp     rbx, r10
    jge     .tail_check_setup

.psub_unaligned16_loop:
    movdqu  xmm0, [rdi + rbx]
    psubusb xmm0, xmm4
    movdqu  [rsi + rbx], xmm0
    add     rbx, 16
    cmp     rbx, r10
    jl      .psub_unaligned16_loop
    jmp     .tail_check_setup

.contrast_simd_setup:
    ; Setup 16-byte aligned constants on stack
    mov     eax, 128
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 0], xmm4

    mov     eax, r13d
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 16], xmm4

    mov     eax, 20972
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 32], xmm4

    mov     eax, r14d
    add     eax, 128
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 48], xmm4

    pxor    xmm5, xmm5
    test    r11, r11
    jnz     .contrast_unaligned_loop

.contrast_aligned_loop:
    movdqa  xmm0, [rdi + rbx]
    movdqa  xmm1, xmm0
    punpcklbw xmm0, xmm5
    punpckhbw xmm1, xmm5

    psubw   xmm0, [rsp + 0]
    psubw   xmm1, [rsp + 0]

    pmullw  xmm0, [rsp + 16]
    pmullw  xmm1, [rsp + 16]

    movdqa  xmm2, xmm0
    movdqa  xmm3, xmm1
    pmulhw  xmm0, [rsp + 32]
    pmulhw  xmm1, [rsp + 32]
    psraw   xmm0, 5
    psraw   xmm1, 5
    psraw   xmm2, 15
    psraw   xmm3, 15
    psubw   xmm0, xmm2
    psubw   xmm1, xmm3

    paddw   xmm0, [rsp + 48]
    paddw   xmm1, [rsp + 48]

    packuswb xmm0, xmm1
    movdqa  [rsi + rbx], xmm0

    add     rbx, 16
    cmp     rbx, r10
    jl      .contrast_aligned_loop
    jmp     .tail_check_setup

.contrast_unaligned_loop:
    movdqu  xmm0, [rdi + rbx]
    movdqa  xmm1, xmm0
    punpcklbw xmm0, xmm5
    punpckhbw xmm1, xmm5

    psubw   xmm0, [rsp + 0]
    psubw   xmm1, [rsp + 0]

    pmullw  xmm0, [rsp + 16]
    pmullw  xmm1, [rsp + 16]

    movdqa  xmm2, xmm0
    movdqa  xmm3, xmm1
    pmulhw  xmm0, [rsp + 32]
    pmulhw  xmm1, [rsp + 32]
    psraw   xmm0, 5
    psraw   xmm1, 5
    psraw   xmm2, 15
    psraw   xmm3, 15
    psubw   xmm0, xmm2
    psubw   xmm1, xmm3

    paddw   xmm0, [rsp + 48]
    paddw   xmm1, [rsp + 48]

    packuswb xmm0, xmm1
    movdqu  [rsi + rbx], xmm0

    add     rbx, 16
    cmp     rbx, r10
    jl      .contrast_unaligned_loop

.tail_check_setup:
    cmp     rbx, r12
    jge     .simd_done
    add     r14d, 128
    jmp     .tail_loop

.tail_only:
    xor     rbx, rbx
    add     r14d, 128

.tail_loop:
    movzx   eax, byte [rdi + rbx]
    sub     eax, 128
    imul    eax, r13d
    cdq
    idiv    r15d
    add     eax, r14d

    xor     ecx, ecx
    test    eax, eax
    cmovs   eax, ecx
    mov     ecx, 255
    cmp     eax, 255
    cmovg   eax, ecx

    mov     [rsi + rbx], al
    inc     rbx
    cmp     rbx, r12
    jl      .tail_loop

.simd_done:
    mov     rsp, [rsp + 64]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

GNU_STACK_NOTE
