; ============================================================================
; invert.asm - Scalar and SSE2 SIMD pixel inversion routines (x86-64 NASM)
;
; C Signature (System V AMD64 ABI):
;   void invert_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
;   void invert_simd  (const uint8_t *src, uint8_t *dst, int w, int h);
;
; Arguments after LOAD_4ARGS:
;   rdi = src pointer
;   rsi = dst pointer
;   edx = w (width in pixels)
;   ecx = h (height in pixels)
;
; Formula: dst[i] = 255 - src[i] (bitwise XOR with 0xFF for unsigned bytes).
; ============================================================================

%include "abi_macros.inc"

section .text

global invert_scalar
global invert_simd

; ----------------------------------------------------------------------------
; void invert_scalar(const uint8_t *src, uint8_t *dst, int w, int h)
; Demonstrates standard stack frame, callee-saved register preservation,
; pointer traversal, and 64-bit byte-loop control.
; ----------------------------------------------------------------------------
invert_scalar:
    push    rbp                     ; establish stack frame
    mov     rbp, rsp
    LOAD_4ARGS                      ; rdi=src, rsi=dst, edx=w, ecx=h
    push    rbx                     ; save callee-saved rbx (loop index)
    push    r12                     ; save callee-saved r12 (total pixel count)

    movsxd  rdx, edx                ; sign-extend w to 64-bit
    movsxd  rcx, ecx                ; sign-extend h to 64-bit
    test    rdi, rdi
    jz      .done
    test    rsi, rsi
    jz      .done
    test    rdx, rdx
    jle     .done                   ; guard w <= 0
    test    rcx, rcx
    jle     .done                   ; guard h <= 0

    mov     r12, rcx
    imul    r12, rdx                ; r12 = total pixel count = w * h
    xor     rbx, rbx                ; rbx = linear pixel index i = 0

.scalar_loop:
    mov     al, [rdi + rbx]         ; load src[i] using base + index addressing
    mov     ah, 255
    sub     ah, al                  ; dst_pixel = 255 - src[i]
    mov     [rsi + rbx], ah         ; store dst[i]
    inc     rbx                     ; i++
    cmp     rbx, r12
    jl      .scalar_loop

.done:
    pop     r12                     ; restore callee-saved registers in reverse
    pop     rbx
    RESTORE_4ARGS
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; void invert_simd(const uint8_t *src, uint8_t *dst, int w, int h)
; Processes 16 pixels per iteration with SSE2 XMM registers + scalar tail loop.
; ----------------------------------------------------------------------------
invert_simd:
    LOAD_4ARGS                      ; rdi=src, rsi=dst, edx=w, ecx=h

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

    imul    rcx, rdx                ; rcx = total pixel count
    xor     r8, r8                  ; byte offset = 0

    mov     r9, rcx
    and     r9, -16                 ; r9 = floor(total / 16) * 16
    jz      .tail_check

    pcmpeqb xmm1, xmm1              ; xmm1 = 16 x 0xFF

.simd_loop:
    movdqu  xmm0, [rdi + r8]        ; load 16 input pixels (unaligned-safe)
    pxor    xmm0, xmm1              ; 255 - pixel across all 16 lanes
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
