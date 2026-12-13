; ============================================================================
; brightness.asm - Scalar and SSE2 SIMD brightness/contrast adjustment
;
; C Signature (System V AMD64 ABI):
;   void brightness_contrast_scalar(const uint8_t *src, uint8_t *dst,
;                                   int w, int h,
;                                   int brightness, int contrast_pct);
;   void brightness_contrast_simd  (const uint8_t *src, uint8_t *dst,
;                                   int w, int h,
;                                   int brightness, int contrast_pct);
;
; Arguments after LOAD_6ARGS:
;   rdi = src
;   rsi = dst
;   edx = w
;   ecx = h
;   r8d = brightness (signed delta)
;   r9d = contrast_pct (percentage, 100 = 1.0x)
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
    LOAD_6ARGS                      ; rbp frame; rdi=src, rsi=dst, edx=w, ecx=h, r8d=b, r9d=c
    push    rbx                     ; rbx = pixel index i
    push    r12                     ; r12 = total pixel count (w * h)
    push    r13                     ; r13d = contrast_pct
    push    r14                     ; r14d = 128 + brightness
    push    r15                     ; r15d = constant 100 (divisor)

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
    imul    r12, rdx                ; r12 = w * h

    mov     r13d, r9d               ; r13d = contrast_pct
    mov     r14d, r8d
    add     r14d, 128               ; r14d = 128 + brightness
    mov     r15d, 100               ; r15d = 100
    xor     rbx, rbx                ; i = 0

.scalar_loop:
    movzx   eax, byte [rdi + rbx]   ; zero-extend src[i] to 32-bit signed int
    sub     eax, 128                ; centered = src[i] - 128
    imul    eax, r13d               ; centered * contrast_pct
    cdq                             ; sign-extend eax into edx:eax
    idiv    r15d                    ; eax = (centered * contrast_pct) / 100
    add     eax, r14d               ; + 128 + brightness

    ; Saturate to [0, 255] using conditional moves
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
;
; Uses ONLY volatile xmm0..xmm5 (compatible with both ELF64 and WIN64 ABIs):
;   - Fast byte path when contrast_pct == 100:
;       paddusb (brightness >= 0) / psubusb (brightness < 0), 16 px/iter + tail
;   - Contrast path (0 <= contrast_pct <= 255, -255 <= brightness <= 255):
;       punpcklbw / punpckhbw to 16-bit signed words, contrast multiply + exact
;       int16 division by 100 (pmulhw 20972), bias add, packuswb clamp + tail
; ----------------------------------------------------------------------------
brightness_contrast_simd:
    LOAD_6ARGS                      ; rbp frame; rdi=src, rsi=dst, edx=w, ecx=h, r8d=b, r9d=c
    push    rbx                     ; rbx = loop offset i
    push    r12                     ; r12 = total pixel count (w * h)
    push    r13                     ; r13d = contrast_pct
    push    r14                     ; r14d = brightness (and 128 + brightness)
    push    r15                     ; r15d = constant 100 (for scalar tail)

    ; Preserve stack pointer before aligning rsp to 16 bytes for XMM locals
    mov     rax, rsp
    and     rsp, -16
    sub     rsp, 80                 ; [rsp+0..48]: 4 XMM constants; [rsp+64]: saved rsp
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
    imul    r12, rdx                ; r12 = total pixel count
    mov     r13d, r9d               ; r13d = contrast_pct
    mov     r14d, r8d               ; r14d = brightness
    mov     r15d, 100               ; r15d = 100 for tail loop

    ; Fallback to full scalar loop if parameters exceed int16 safe range
    cmp     r13d, 0
    jl      .tail_only
    cmp     r13d, 255
    jg      .tail_only
    cmp     r14d, -255
    jl      .tail_only
    cmp     r14d, 255
    jg      .tail_only

    xor     rbx, rbx                ; byte offset i = 0
    mov     r10, r12
    and     r10, -16                ; r10 = floor(total / 16) * 16
    jz      .tail_check_setup

    ; Check if contrast_pct == 100 -> packed-byte paddusb / psubusb fast path
    cmp     r13d, 100
    jne     .contrast_simd_setup

    test    r14d, r14d
    js      .sub_brightness_setup

    ; --- Brightness >= 0 (contrast == 100): paddusb ---
    mov     eax, r14d
    imul    eax, 0x01010101         ; broadcast byte across dword
    movd    xmm1, eax
    pshufd  xmm1, xmm1, 0x00        ; xmm1 = 16 x uint8(brightness)

.paddusb_loop:
    movdqu  xmm0, [rdi + rbx]
    paddusb xmm0, xmm1              ; saturated unsigned byte add
    movdqu  [rsi + rbx], xmm0
    add     rbx, 16
    cmp     rbx, r10
    jl      .paddusb_loop
    jmp     .tail_check_setup

.sub_brightness_setup:
    ; --- Brightness < 0 (contrast == 100): psubusb ---
    mov     eax, r14d
    neg     eax                     ; abs(brightness) in [1, 255]
    imul    eax, 0x01010101
    movd    xmm1, eax
    pshufd  xmm1, xmm1, 0x00        ; xmm1 = 16 x uint8(|brightness|)

.psubusb_loop:
    movdqu  xmm0, [rdi + rbx]
    psubusb xmm0, xmm1              ; saturated unsigned byte subtract
    movdqu  [rsi + rbx], xmm0
    add     rbx, 16
    cmp     rbx, r10
    jl      .psubusb_loop
    jmp     .tail_check_setup

.contrast_simd_setup:
    ; --- Contrast != 100: widen with punpcklbw/punpckhbw, scale, packuswb ---
    ; [rsp + 0]  = 8 x int16(128)
    mov     eax, 128
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 0], xmm4

    ; [rsp + 16] = 8 x int16(contrast_pct)
    mov     eax, r13d
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 16], xmm4

    ; [rsp + 32] = 8 x int16(20972) [0x51EC for exact int16 / 100]
    mov     eax, 20972
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 32], xmm4

    ; [rsp + 48] = 8 x int16(128 + brightness)
    mov     eax, r14d
    add     eax, 128
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 48], xmm4

    pxor    xmm5, xmm5              ; xmm5 = 0 for byte->word zero-extension

.contrast_loop:
    movdqu  xmm0, [rdi + rbx]       ; load 16 input pixels
    movdqa  xmm1, xmm0
    punpcklbw xmm0, xmm5            ; low  8 bytes -> uint16
    punpckhbw xmm1, xmm5            ; high 8 bytes -> uint16

    psubw   xmm0, [rsp + 0]         ; centered = pixel - 128
    psubw   xmm1, [rsp + 0]

    pmullw  xmm0, [rsp + 16]        ; a = centered * contrast_pct
    pmullw  xmm1, [rsp + 16]

    ; Exact signed division by 100 toward zero:
    ;   q = (pmulhw(a, 20972) >> 5) - (a >> 15)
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

    paddw   xmm0, [rsp + 48]        ; + 128 + brightness
    paddw   xmm1, [rsp + 48]

    packuswb xmm0, xmm1             ; clamp [0, 255] & pack 16 bytes
    movdqu  [rsi + rbx], xmm0       ; store 16 output pixels

    add     rbx, 16
    cmp     rbx, r10
    jl      .contrast_loop

.tail_check_setup:
    cmp     rbx, r12
    jge     .simd_done
    add     r14d, 128               ; r14d = 128 + brightness for tail loop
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
    mov     rsp, [rsp + 64]         ; restore pre-aligned rsp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

GNU_STACK_NOTE
