; ============================================================================
; invert.asm - Scalar and SSE2 SIMD pixel inversion routines (x86-64 NASM)
;
;   void invert_scalar(const uint8_t *src, uint8_t *dst, int width, int height);
;   void invert_simd  (const uint8_t *src, uint8_t *dst, int width, int height);
;
; Computes dst[i] = 255 - src[i] (equivalent to src[i] XOR 0xFF for uint8_t).
; ============================================================================

%include "abi_macros.inc"

section .text

global invert_scalar
global invert_simd

; ----------------------------------------------------------------------------
; void invert_scalar(const uint8_t *src, uint8_t *dst, int width, int height)
; ----------------------------------------------------------------------------
invert_scalar:
    LOAD_4ARGS                      ; rdi=src, rsi=dst, edx=width, ecx=height

    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdx, rdx
    jle     .done
    test    rcx, rcx
    jle     .done

    imul    rcx, rdx                ; rcx = total pixel count (width * height)
    xor     r8, r8                  ; index = 0

.scalar_loop:
    mov     al, [rdi + r8]
    xor     al, 0xFF                ; 255 - al
    mov     [rsi + r8], al
    inc     r8
    cmp     r8, rcx
    jl      .scalar_loop

.done:
    RESTORE_4ARGS
    ret

; ----------------------------------------------------------------------------
; void invert_simd(const uint8_t *src, uint8_t *dst, int width, int height)
; Processes 16 pixels per iteration with SSE2 XMM registers + scalar tail loop.
; ----------------------------------------------------------------------------
invert_simd:
    LOAD_4ARGS                      ; rdi=src, rsi=dst, edx=width, ecx=height

    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdx, rdx
    jle     .done
    test    rcx, rcx
    jle     .done

    imul    rcx, rdx                ; rcx = total pixel count
    xor     r8, r8                  ; byte offset = 0

    mov     r9, rcx
    and     r9, -16                 ; r9 = vectorizable count (floor multiple of 16)
    jz      .tail_check

    pcmpeqb xmm1, xmm1              ; xmm1 = 16 x 0xFF

.simd_loop:
    movdqu  xmm0, [rdi + r8]        ; load 16 input pixels (unaligned-safe)
    pxor    xmm0, xmm1              ; 255 - pixel for all 16 lanes
    movdqu  [rsi + r8], xmm0        ; store 16 output pixels
    add     r8, 16
    cmp     r8, r9
    jl      .simd_loop

.tail_check:
    cmp     r8, rcx
    jge     .done

.tail_loop:
    mov     al, [rdi + r8]
    xor     al, 0xFF
    mov     [rsi + r8], al
    inc     r8
    cmp     r8, rcx
    jl      .tail_loop

.done:
    RESTORE_4ARGS
    ret

GNU_STACK_NOTE
