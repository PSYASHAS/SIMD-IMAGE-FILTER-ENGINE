; ============================================================================
; analyze.asm - Fast SSE2 Image Statistics & 3x3 Laplacian Reductions
;
; C Signature (System V AMD64 & Microsoft x64 via LOAD_6ARGS):
;   void analyze_band_simd(const uint8_t *src, AnalyzeBandStats *out,
;                          int w, int h, int y_start, int y_end);
;
; Computes exact 64-bit integer partial sums matching analyze_band_ref bit-for-bit:
;   out[0] = sum_px       (uint64)  via psadbw + paddq (16 px/iter)
;   out[8] = sum_px_sq    (uint64)  via punpck*bw + pmaddwd + paddq
;   out[16]= sum_abs_lap  (uint64)  via L4 = p01+p10+p12+p21 - 4*p11, |L4|
;   out[24]= sum_lap      (int64)   via signed int32->int64 sign-extension
;   out[32]= sum_lap_sq   (uint64)  via L4^2 (pmaddwd) -> uint64
;   out[40]= lap_count    (uint64)  (w - 2) * (y_in_end - y_in_start)
;
; Uses ONLY volatile xmm0..xmm5 so both ELF64 and WIN64 ABIs are respected.
; ============================================================================

%include "abi_macros.inc"

section .text

global analyze_band_simd

analyze_band_simd:
    LOAD_6ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    ; Align stack for clean SSE2 temporaries & accumulators:
    ;   [rsp+0..15]  = zero (16 x 0x00)
    ;   [rsp+16..31] = ones (8 x int16(1))
    ;   [rsp+32..47] = lap_abs_acc  (2 x uint64)
    ;   [rsp+48..63] = lap_sum_acc  (2 x int64)
    ;   [rsp+64..79] = lap_sq_acc   (2 x uint64)
    ;   [rsp+80]     = saved rsp
    ;   [rsp+88]     = *out (AnalyzeBandStats *)
    mov     rax, rsp
    and     rsp, -16
    sub     rsp, 96
    mov     [rsp + 80], rax
    mov     [rsp + 88], rsi

    ; Zero *out struct (48 bytes) immediately
    test    rsi, rsi
    jz      .done
    xor     rax, rax
    mov     [rsi + 0], rax
    mov     [rsi + 8], rax
    mov     [rsi + 16], rax
    mov     [rsi + 24], rax
    mov     [rsi + 32], rax
    mov     [rsi + 40], rax

    movsxd  r12, edx                ; w
    movsxd  r13, ecx                ; h
    mov     r14, rdi                ; src
    movsxd  r8,  r8d                ; y_start
    movsxd  r9,  r9d                ; y_end

    test    r14, r14
    jz      .done
    test    r12, r12
    jle     .done
    test    r13, r13
    jle     .done

    xor     eax, eax
    test    r8, r8
    cmovs   r8, rax                 ; y_start = max(y_start, 0)
    cmp     r9, r13
    cmovg   r9, r13                 ; y_end   = min(y_end, h)
    cmp     r8, r9
    jge     .done

    ; Setup constants [rsp+0] = zero, [rsp+16] = 8 x int16(1)
    pxor    xmm0, xmm0
    movdqa  [rsp + 0], xmm0
    mov     eax, 1
    movd    xmm1, eax
    punpcklwd xmm1, xmm1
    pshufd  xmm1, xmm1, 0x00
    movdqa  [rsp + 16], xmm1

    ; ------------------------------------------------------------------------
    ; Pass 1: Mean & Variance stats (sum_px and sum_px_sq) over [y_start, y_end)
    ; ------------------------------------------------------------------------
    mov     rax, r8
    imul    rax, r12
    lea     rsi, [r14 + rax]        ; band src ptr
    mov     rbx, r9
    sub     rbx, r8
    imul    rbx, r12                ; total pixels in band

    pxor    xmm4, xmm4              ; xmm4 = sum_px (2 x uint64)
    pxor    xmm5, xmm5              ; xmm5 = sum_px_sq (2 x uint64)
    xor     rcx, rcx
    mov     rdx, rbx
    and     rdx, -16
    jz      .px_tail_prep

.px_vec16:
    movdqu    xmm0, [rsi + rcx]
    movdqa    xmm1, xmm0
    psadbw    xmm1, [rsp + 0]       ; 2 x uint64 partial byte sums
    paddq     xmm4, xmm1

    movdqa    xmm1, xmm0
    punpcklbw xmm0, [rsp + 0]       ; 8 x uint16
    punpckhbw xmm1, [rsp + 0]       ; 8 x uint16
    pmaddwd   xmm0, xmm0            ; 4 x uint32 (squares)
    pmaddwd   xmm1, xmm1
    paddd     xmm0, xmm1
    movdqa    xmm1, xmm0
    punpckldq xmm0, [rsp + 0]
    punpckhdq xmm1, [rsp + 0]
    paddq     xmm5, xmm0
    paddq     xmm5, xmm1

    add     rcx, 16
    cmp     rcx, rdx
    jl      .px_vec16

.px_tail_prep:
    movq    rax, xmm4
    psrldq  xmm4, 8
    movq    rdx, xmm4
    add     rax, rdx                ; r10 = sum_px
    mov     r10, rax

    movq    rax, xmm5
    psrldq  xmm5, 8
    movq    rdx, xmm5
    add     rax, rdx                ; r11 = sum_px_sq
    mov     r11, rax

    cmp     rcx, rbx
    jge     .px_store

.px_tail_loop:
    movzx   eax, byte [rsi + rcx]
    add     r10, rax
    imul    eax, eax
    add     r11, rax
    inc     rcx
    cmp     rcx, rbx
    jl      .px_tail_loop

.px_store:
    mov     rdi, [rsp + 88]
    mov     [rdi + 0], r10
    mov     [rdi + 8], r11

    ; ------------------------------------------------------------------------
    ; Pass 2: 3x3 Discrete Laplacian L4 = p01 + p10 + p12 + p21 - 4*p11
    ;         over interior rows [max(y_start,1), min(y_end, h-1)) and x in [1..w-2]
    ; ------------------------------------------------------------------------
    cmp     r12, 3
    jl      .done
    cmp     r13, 3
    jl      .done

    mov     rbx, 1
    cmp     r8, rbx
    cmovg   rbx, r8                 ; y_in0 = max(y_start, 1)
    dec     r13
    cmp     r9, r13
    cmovl   r13, r9                 ; r13 = y_in1 = min(y_end, h - 1)
    cmp     rbx, r13
    jge     .done

    ; Record exact interior lap_count = (w - 2) * (y_in1 - y_in0)
    mov     rax, r13
    sub     rax, rbx
    lea     rcx, [r12 - 2]
    imul    rax, rcx
    mov     [rdi + 40], rax

    pxor    xmm0, xmm0
    movdqa  [rsp + 32], xmm0        ; sum_abs_lap
    movdqa  [rsp + 48], xmm0        ; sum_lap
    movdqa  [rsp + 64], xmm0        ; sum_lap_sq

.lap_row_loop:
    cmp     rbx, r13
    jge     .lap_reduce

    mov     rax, rbx
    imul    rax, r12
    lea     rsi, [r14 + rax]        ; src row y
    mov     r10, rsi
    sub     r10, r12                ; src row y-1
    lea     r11, [rsi + r12]        ; src row y+1

    mov     rcx, 1
    lea     rdx, [r12 - 14]         ; safe 16B movdqu limit

.lap_vec_loop:
    cmp     rcx, rdx
    jge     .lap_tail_chk

    ; Load row y [x-1..x+14] once -> extract p10, p11, p12
    movdqu    xmm1, [rsi + rcx - 1]
    movdqa    xmm2, xmm1
    punpcklbw xmm2, [rsp + 0]       ; p10
    psrldq    xmm1, 1
    movdqa    xmm0, xmm1
    punpcklbw xmm0, [rsp + 0]       ; p11
    psllw     xmm0, 2               ; 4 * p11
    psrldq    xmm1, 1
    punpcklbw xmm1, [rsp + 0]       ; p12

    paddw     xmm2, xmm1            ; p10 + p12
    movq      xmm1, [r10 + rcx]
    punpcklbw xmm1, [rsp + 0]       ; p01
    paddw     xmm2, xmm1
    movq      xmm1, [r11 + rcx]
    punpcklbw xmm1, [rsp + 0]       ; p21
    paddw     xmm2, xmm1
    psubw     xmm2, xmm0            ; xmm2 = 8 x signed int16 L4 [-1020..1020]

    ; 1) sum_lap_sq += L4^2
    movdqa    xmm1, xmm2
    pmaddwd   xmm1, xmm1            ; 4 x uint32 (each <= 2*1020^2)
    movdqa    xmm0, xmm1
    punpckldq xmm0, [rsp + 0]
    punpckhdq xmm1, [rsp + 0]
    paddq     xmm0, xmm1
    paddq     xmm0, [rsp + 64]
    movdqa    [rsp + 64], xmm0

    ; 2) sum_abs_lap += |L4|
    pxor      xmm3, xmm3
    psubw     xmm3, xmm2
    pmaxsw    xmm3, xmm2            ; 8 x |L4| (each 0..1020)
    pmaddwd   xmm3, [rsp + 16]      ; 4 x uint32 pairwise sums
    movdqa    xmm1, xmm3
    punpckldq xmm3, [rsp + 0]
    punpckhdq xmm1, [rsp + 0]
    paddq     xmm3, xmm1
    paddq     xmm3, [rsp + 32]
    movdqa    [rsp + 32], xmm3

    ; 3) signed sum_lap += L4 (pure SSE2 int32 -> int64 sign-extension)
    pmaddwd   xmm2, [rsp + 16]      ; 4 x signed int32 pairwise sums
    movdqa    xmm1, xmm2
    psrad     xmm1, 31              ; sign bits (0 or -1) per int32 lane
    movdqa    xmm0, xmm2
    punpckldq xmm0, xmm1            ; 2 x signed int64
    punpckhdq xmm2, xmm1            ; 2 x signed int64
    paddq     xmm0, xmm2
    paddq     xmm0, [rsp + 48]
    movdqa    [rsp + 48], xmm0

    add     rcx, 8
    jmp     .lap_vec_loop

.lap_tail_chk:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .lap_next_row

    ; Scalar tail for remaining interior pixels in row y (using GPRs + stack accumulators)
    push    r8
    push    r9
    xor     r8, r8                  ; row tail abs_lap
    xor     r9, r9                  ; row tail sum_lap (signed)
    xor     r15, r15                ; row tail lap_sq (will reload out ptr? Wait: r15 unused in pass 2!)

.lap_tail_loop:
    movzx   eax, byte [rsi + rcx]
    shl     eax, 2                  ; 4*p11
    movzx   edi, byte [r10 + rcx]   ; p01
    movzx   edx, byte [r11 + rcx]   ; p21
    add     edi, edx
    movzx   edx, byte [rsi + rcx - 1]
    add     edi, edx
    movzx   edx, byte [rsi + rcx + 1]
    add     edi, edx
    sub     edi, eax
    movsxd  rax, edi                ; signed L4

    add     r9, rax
    mov     rdx, rax
    imul    rdx, rdx
    add     r15, rdx

    mov     rdx, rax
    neg     rdx
    test    rax, rax
    cmovs   rax, rdx
    add     r8, rax

    inc     rcx
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jl      .lap_tail_loop

    add     [rsp + 48], r8          ; +16 offset from 2 pushes: [rsp+32] -> [rsp+48]!
    add     [rsp + 64], r9          ; [rsp+48] -> [rsp+64]
    add     [rsp + 80], r15         ; [rsp+64] -> [rsp+80]
    pop     r9
    pop     r8

.lap_next_row:
    inc     rbx
    jmp     .lap_row_loop

.lap_reduce:
    mov     rdi, [rsp + 88]         ; AnalyzeBandStats *out

    movdqa  xmm0, [rsp + 32]
    movq    rax, xmm0
    psrldq  xmm0, 8
    movq    rdx, xmm0
    add     rax, rdx
    mov     [rdi + 16], rax         ; out->sum_abs_lap

    movdqa  xmm0, [rsp + 48]
    movq    rax, xmm0
    psrldq  xmm0, 8
    movq    rdx, xmm0
    add     rax, rdx
    mov     [rdi + 24], rax         ; out->sum_lap

    movdqa  xmm0, [rsp + 64]
    movq    rax, xmm0
    psrldq  xmm0, 8
    movq    rdx, xmm0
    add     rax, rdx
    mov     [rdi + 32], rax         ; out->sum_lap_sq

.done:
    mov     rsp, [rsp + 80]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

GNU_STACK_NOTE
