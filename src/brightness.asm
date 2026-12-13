; ============================================================================
; brightness.asm - Scalar and (Phase 4) SIMD brightness/contrast adjustment
;
; C Signature (System V AMD64 ABI):
;   void brightness_contrast_scalar(const uint8_t *src, uint8_t *dst,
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
; Demonstrates 6-argument ABI handling, callee-saved register discipline,
; signed integer division (cdq/idiv), and branchless cmov saturation clamping.
; ----------------------------------------------------------------------------
brightness_contrast_scalar:
    LOAD_6ARGS                      ; sets up rbp; rdi=src, rsi=dst, edx=w, ecx=h, r8d=b, r9d=c
    push    rbx                     ; rbx = pixel index i
    push    r12                     ; r12 = total pixel count (w * h)
    push    r13                     ; r13d = contrast_pct
    push    r14                     ; r14d = 128 + brightness
    push    r15                     ; r15d = constant 100 (divisor)

    movsxd  rdx, edx
    movsxd  rcx, ecx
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
    cmovs   eax, ecx                ; clamp lower bound to 0
    mov     ecx, 255
    cmp     eax, 255
    cmovg   eax, ecx                ; clamp upper bound to 255

    mov     [rsi + rbx], al         ; store clamped byte to dst[i]
    inc     rbx
    cmp     rbx, r12
    jl      .scalar_loop

.done:
    pop     r15                     ; restore callee-saved registers in reverse order
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

; ----------------------------------------------------------------------------
; Phase 4 placeholder for brightness_contrast_simd (passthrough for now)
; ----------------------------------------------------------------------------
brightness_contrast_simd:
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
