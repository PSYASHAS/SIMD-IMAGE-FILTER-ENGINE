; ============================================================================
; invert.asm - Scalar and 4x-unrolled SSE2 SIMD pixel inversion (x86-64 NASM)
;
; C Signature (System V AMD64 ABI):
;   void invert_scalar        (const uint8_t *src, uint8_t *dst, int w, int h);
;   void invert_simd          (const uint8_t *src, uint8_t *dst, int w, int h);
;   void invert_simd_unaligned(const uint8_t *src, uint8_t *dst, int w, int h);
;
; Formula: dst[i] = 255 - src[i] (bitwise XOR with 0xFF for unsigned bytes).
; ============================================================================

%include "abi_macros.inc"

section .text

global invert_scalar
global invert_simd
global invert_simd_unaligned

; ----------------------------------------------------------------------------
; void invert_scalar(const uint8_t *src, uint8_t *dst, int w, int h)
; ----------------------------------------------------------------------------
invert_scalar:
    push    rbp
    mov     rbp, rsp
    LOAD_4ARGS
    push    rbx
    push    r12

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
    xor     rbx, rbx

.scalar_loop:
    mov     al, [rdi + rbx]
    mov     ah, 255
    sub     ah, al
    mov     [rsi + rbx], ah
    inc     rbx
    cmp     rbx, r12
    jl      .scalar_loop

.done:
    pop     r12
    pop     rbx
    RESTORE_4ARGS
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; void invert_simd(const uint8_t *src, uint8_t *dst, int w, int h)
; 4x unrolled (64 pixels/iter) using aligned movdqa when ((src|dst)&15)==0,
; falling back to movdqu unaligned 4x path otherwise + 16B & scalar tail.
; Uses only volatile xmm0..xmm4.
; ----------------------------------------------------------------------------
invert_simd:
    LOAD_4ARGS

    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdi, rdi
    jz      _invert_done
    test    rsi, rsi
    jz      _invert_done
    test    rdx, rdx
    jle     _invert_done
    test    rcx, rcx
    jle     _invert_done

    ; Runtime 16-byte alignment check on both src and dst
    mov     rax, rdi
    or      rax, rsi
    test    rax, 15
    jnz     _invert_unaligned_entry

    imul    rcx, rdx                ; rcx = total pixels
    xor     r8, r8                  ; byte offset = 0
    pcmpeqb xmm4, xmm4              ; xmm4 = 16 x 0xFF

    ; 4x unrolled aligned loop: 64 pixels per iteration
    mov     r9, rcx
    and     r9, -64
    jz      .aligned_vec16_check

.aligned_vec64_loop:
    movdqa  xmm0, [rdi + r8]
    movdqa  xmm1, [rdi + r8 + 16]
    movdqa  xmm2, [rdi + r8 + 32]
    movdqa  xmm3, [rdi + r8 + 48]
    pxor    xmm0, xmm4
    pxor    xmm1, xmm4
    pxor    xmm2, xmm4
    pxor    xmm3, xmm4
    movdqa  [rsi + r8], xmm0
    movdqa  [rsi + r8 + 16], xmm1
    movdqa  [rsi + r8 + 32], xmm2
    movdqa  [rsi + r8 + 48], xmm3
    add     r8, 64
    cmp     r8, r9
    jl      .aligned_vec64_loop

.aligned_vec16_check:
    mov     r9, rcx
    and     r9, -16
    cmp     r8, r9
    jge     _invert_tail_check

.aligned_vec16_loop:
    movdqa  xmm0, [rdi + r8]
    pxor    xmm0, xmm4
    movdqa  [rsi + r8], xmm0
    add     r8, 16
    cmp     r8, r9
    jl      .aligned_vec16_loop
    jmp     _invert_tail_check

; ----------------------------------------------------------------------------
; void invert_simd_unaligned(const uint8_t *src, uint8_t *dst, int w, int h)
; Identical 4x-unrolled kernel using movdqu for aligned vs unaligned comparison.
; ----------------------------------------------------------------------------
invert_simd_unaligned:
    LOAD_4ARGS

    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdi, rdi
    jz      _invert_done
    test    rsi, rsi
    jz      _invert_done
    test    rdx, rdx
    jle     _invert_done
    test    rcx, rcx
    jle     _invert_done

_invert_unaligned_entry:
    imul    rcx, rdx
    xor     r8, r8
    pcmpeqb xmm4, xmm4

    mov     r9, rcx
    and     r9, -64
    jz      .unaligned_vec16_check

.unaligned_vec64_loop:
    movdqu  xmm0, [rdi + r8]
    movdqu  xmm1, [rdi + r8 + 16]
    movdqu  xmm2, [rdi + r8 + 32]
    movdqu  xmm3, [rdi + r8 + 48]
    pxor    xmm0, xmm4
    pxor    xmm1, xmm4
    pxor    xmm2, xmm4
    pxor    xmm3, xmm4
    movdqu  [rsi + r8], xmm0
    movdqu  [rsi + r8 + 16], xmm1
    movdqu  [rsi + r8 + 32], xmm2
    movdqu  [rsi + r8 + 48], xmm3
    add     r8, 64
    cmp     r8, r9
    jl      .unaligned_vec64_loop

.unaligned_vec16_check:
    mov     r9, rcx
    and     r9, -16
    cmp     r8, r9
    jge     _invert_tail_check

.unaligned_vec16_loop:
    movdqu  xmm0, [rdi + r8]
    pxor    xmm0, xmm4
    movdqu  [rsi + r8], xmm0
    add     r8, 16
    cmp     r8, r9
    jl      .unaligned_vec16_loop

_invert_tail_check:
    cmp     r8, rcx
    jge     _invert_done

.tail_loop:
    mov     al, [rdi + r8]
    xor     al, 0xFF
    mov     [rsi + r8], al
    inc     r8
    cmp     r8, rcx
    jl      .tail_loop

_invert_done:
    RESTORE_4ARGS
    ret

GNU_STACK_NOTE
