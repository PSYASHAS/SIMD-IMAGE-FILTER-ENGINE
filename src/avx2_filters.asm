; ============================================================================
; avx2_filters.asm - Runtime CPUID check + AVX2 (256-bit YMM) filter variants
;
; Uses ONLY volatile ymm0..ymm5 (compatible with both ELF64 and WIN64 ABIs)
; and issues vzeroupper before every AVX2 return.
;
; Exports:
;   int  cpu_supports_sse2(void);
;   int  cpu_supports_avx2(void);
;   void invert_avx2(const uint8_t *src, uint8_t *dst,
;                    int w, int h, int y_start, int y_end);
;   void brightness_contrast_avx2(const uint8_t *src, uint8_t *dst,
;                                 int w, int h, int y_start, int y_end,
;                                 int brightness, int contrast_pct);
;   void gaussian_avx2(const uint8_t *src, uint8_t *dst,
;                      int w, int h, int y_start, int y_end);
;   void sharpen_avx2(const uint8_t *src, uint8_t *dst,
;                     int w, int h, int y_start, int y_end);
;   void sobel_avx2(const uint8_t *src, uint8_t *dst,
;                   int w, int h, int y_start, int y_end);
; ============================================================================

%include "abi_macros.inc"

section .text

global cpu_supports_sse2
global cpu_supports_avx2
global invert_avx2
global brightness_contrast_avx2
global gaussian_avx2
global sharpen_avx2
global sobel_avx2

; ----------------------------------------------------------------------------
; int cpu_supports_sse2(void)
; Checks CPUID leaf 1 EDX bit 26 (SSE2). Preserves callee-saved rbx.
; ----------------------------------------------------------------------------
cpu_supports_sse2:
    push    rbx
    xor     eax, eax
    cpuid
    cmp     eax, 1
    jl      .no_sse2                ; leaf 1 unsupported
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    bt      edx, 26                 ; SSE2 support bit
    jnc     .no_sse2
    mov     eax, 1
    pop     rbx
    ret
.no_sse2:
    xor     eax, eax
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int cpu_supports_avx2(void)
; Checks CPUID leaf 1 (OSXSAVE + AVX), XGETBV XCR0[2:1]==3, and leaf 7 AVX2.
; Preserves callee-saved rbx.
; ----------------------------------------------------------------------------
cpu_supports_avx2:
    push    rbx
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jl      .no_avx2                ; leaf 7 unsupported

    mov     eax, 1
    xor     ecx, ecx
    cpuid
    ; Check OSXSAVE (bit 27) and AVX (bit 28) in ECX
    mov     edx, ecx
    and     edx, 0x18000000
    cmp     edx, 0x18000000
    jne     .no_avx2

    ; Check OS enabled XMM (bit 1) and YMM (bit 2) state via XGETBV(0)
    xor     ecx, ecx
    xgetbv
    and     eax, 0x06
    cmp     eax, 0x06
    jne     .no_avx2

    ; Check CPUID leaf 7 subleaf 0 EBX bit 5 (AVX2)
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      ebx, 5
    jnc     .no_avx2

    mov     eax, 1
    pop     rbx
    ret

.no_avx2:
    xor     eax, eax
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void invert_avx2(const uint8_t *src, uint8_t *dst,
;                  int w, int h, int y_start, int y_end)
; 2x unrolled 256-bit (64 px/iter) + 32B loop + scalar tail + vzeroupper.
; ----------------------------------------------------------------------------
invert_avx2:
    LOAD_6ARGS
    CLAMP_POINTWISE_BAND .done
    xor     r8, r8
    vpcmpeqb ymm4, ymm4, ymm4       ; 32 x 0xFF

    mov     r9, rcx
    and     r9, -64
    jz      .vec32_check

.vec64_loop:
    vmovdqu ymm0, [rdi + r8]
    vmovdqu ymm1, [rdi + r8 + 32]
    vpxor   ymm0, ymm0, ymm4
    vpxor   ymm1, ymm1, ymm4
    vmovdqu [rsi + r8], ymm0
    vmovdqu [rsi + r8 + 32], ymm1
    add     r8, 64
    cmp     r8, r9
    jl      .vec64_loop

.vec32_check:
    mov     r9, rcx
    and     r9, -32
    cmp     r8, r9
    jge     .tail_check

.vec32_loop:
    vmovdqu ymm0, [rdi + r8]
    vpxor   ymm0, ymm0, ymm4
    vmovdqu [rsi + r8], ymm0
    add     r8, 32
    cmp     r8, r9
    jl      .vec32_loop

.tail_check:
    cmp     r8, rcx
    jge     .done_vzero

.tail_loop:
    mov     al, [rdi + r8]
    xor     al, 0xFF
    mov     [rsi + r8], al
    inc     r8
    cmp     r8, rcx
    jl      .tail_loop

.done_vzero:
    vzeroupper
.done:
    RESTORE_6ARGS
    ret

; ----------------------------------------------------------------------------
; void brightness_contrast_avx2(src, dst, w, h, y_start, y_end, b, c_pct)
; - Fast path (contrast == 100): 32 px/iter vpaddusb / vpsubusb + tail
; - Contrast path: 16 px/iter vpmovzxbw + vpmullw + vpmulhw /100 + packuswb
; ----------------------------------------------------------------------------
brightness_contrast_avx2:
    LOAD_8ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rax, rsp
    and     rsp, -32                ; 32-byte aligned stack for AVX2 locals
    sub     rsp, 160
    mov     [rsp + 128], rax

    mov     r14d, r10d              ; brightness
    mov     r13d, r11d              ; contrast_pct
    CLAMP_POINTWISE_BAND .done
    mov     r12, rcx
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
    cmp     r13d, 100
    jne     .contrast_setup

    ; --- Fast packed-byte brightness path (32 px/iter) ---
    mov     r10, r12
    and     r10, -32
    jz      .tail_check_setup

    test    r14d, r14d
    js      .sub_setup

    mov     eax, r14d
    vmovd   xmm4, eax
    vpbroadcastb ymm4, xmm4

.padd_loop:
    vmovdqu  ymm0, [rdi + rbx]
    vpaddusb ymm0, ymm0, ymm4
    vmovdqu  [rsi + rbx], ymm0
    add      rbx, 32
    cmp      rbx, r10
    jl       .padd_loop
    jmp      .tail_check_setup

.sub_setup:
    mov     eax, r14d
    neg     eax
    vmovd   xmm4, eax
    vpbroadcastb ymm4, xmm4

.psub_loop:
    vmovdqu  ymm0, [rdi + rbx]
    vpsubusb ymm0, ymm0, ymm4
    vmovdqu  [rsi + rbx], ymm0
    add      rbx, 32
    cmp      rbx, r10
    jl       .psub_loop
    jmp      .tail_check_setup

.contrast_setup:
    mov     r10, r12
    and     r10, -16
    jz      .tail_check_setup

    mov     eax, 128
    vmovd   xmm4, eax
    vpbroadcastw ymm4, xmm4
    vmovdqa [rsp + 0], ymm4

    mov     eax, r13d
    vmovd   xmm4, eax
    vpbroadcastw ymm4, xmm4
    vmovdqa [rsp + 32], ymm4

    mov     eax, 20972
    vmovd   xmm4, eax
    vpbroadcastw ymm4, xmm4
    vmovdqa [rsp + 64], ymm4

    mov     eax, r14d
    add     eax, 128
    vmovd   xmm4, eax
    vpbroadcastw ymm4, xmm4
    vmovdqa [rsp + 96], ymm4

.contrast_loop:
    vpmovzxbw ymm0, [rdi + rbx]     ; 16 pixels -> 16 x uint16
    vpsubw    ymm0, ymm0, [rsp + 0] ; - 128
    vpmullw   ymm0, ymm0, [rsp + 32]; * contrast_pct

    vpmulhw   ymm1, ymm0, [rsp + 64]
    vpsraw    ymm1, ymm1, 5
    vpsraw    ymm2, ymm0, 15
    vpsubw    ymm0, ymm1, ymm2      ; exact / 100

    vpaddw    ymm0, ymm0, [rsp + 96]; + 128 + brightness
    vextracti128 xmm1, ymm0, 1
    vpackuswb xmm0, xmm0, xmm1      ; saturate & pack 16 bytes
    vmovdqu   [rsi + rbx], xmm0

    add     rbx, 16
    cmp     rbx, r10
    jl      .contrast_loop

.tail_check_setup:
    cmp     rbx, r12
    jge     .done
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

.done:
    vzeroupper
    mov     rsp, [rsp + 128]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_8ARGS
    ret

; ----------------------------------------------------------------------------
; void gaussian_avx2(const uint8_t *src, uint8_t *dst,
;                    int w, int h, int y_start, int y_end)
; 16 interior pixels/iter using vpmovzxbw + 3-operand AVX2 + vzeroupper.
; ----------------------------------------------------------------------------
gaussian_avx2:
    LOAD_6ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    CLAMP_CONV_BAND .done, .copy_band

    test    r8, r8
    jnz     .check_bottom
    mov     rsi, r14
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     movsb

.check_bottom:
    cmp     r9, r13
    jne     .setup_interior
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    cld
    rep     movsb

.setup_interior:
    mov     rbx, 1
    cmp     r8, rbx
    cmovg   rbx, r8
    dec     r13
    cmp     r9, r13
    cmovl   r13, r9

.row_loop:
    cmp     rbx, r13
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
    lea     rdx, [r12 - 16]         ; 16 px vector limit: (x+1)+15 <= w-1

.vec_loop:
    cmp     rcx, rdx
    jge     .tail_check

    ; Row y-1: p00 + 2*p01 + p02
    vpmovzxbw ymm0, [r8 + rcx - 1]
    vpmovzxbw ymm1, [r8 + rcx]
    vpsllw    ymm1, ymm1, 1
    vpaddw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r8 + rcx + 1]
    vpaddw    ymm0, ymm0, ymm1

    ; Row y: 2*p10 + 4*p11 + 2*p12
    vpmovzxbw ymm1, [r9 + rcx - 1]
    vpsllw    ymm1, ymm1, 1
    vpaddw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r9 + rcx]
    vpsllw    ymm1, ymm1, 2
    vpaddw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r9 + rcx + 1]
    vpsllw    ymm1, ymm1, 1
    vpaddw    ymm0, ymm0, ymm1

    ; Row y+1: p20 + 2*p21 + p22
    vpmovzxbw ymm1, [r10 + rcx - 1]
    vpaddw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r10 + rcx]
    vpsllw    ymm1, ymm1, 1
    vpaddw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r10 + rcx + 1]
    vpaddw    ymm0, ymm0, ymm1

    vpsrlw    ymm0, ymm0, 4
    vextracti128 xmm1, ymm0, 1
    vpackuswb xmm0, xmm0, xmm1
    vmovdqu   [r11 + rcx], xmm0

    add     rcx, 16
    jmp     .vec_loop

.tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

.tail_loop:
    movzx   eax, byte [r8 + rcx - 1]
    movzx   edx, byte [r8 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r8 + rcx + 1]
    add     eax, edx

    movzx   edx, byte [r9 + rcx - 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r9 + rcx]
    shl     edx, 2
    add     eax, edx
    movzx   edx, byte [r9 + rcx + 1]
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [r10 + rcx - 1]
    add     eax, edx
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     eax, edx

    shr     eax, 4
    mov     [r11 + rcx], al

    inc     rcx
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jl      .tail_loop

.next_row:
    inc     rbx
    jmp     .row_loop

.copy_band:
    mov     rax, r8
    imul    rax, r12
    mov     rcx, r9
    sub     rcx, r8
    imul    rcx, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    cld
    rep     movsb

.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

; ----------------------------------------------------------------------------
; void sharpen_avx2(const uint8_t *src, uint8_t *dst,
;                   int w, int h, int y_start, int y_end)
; 16 interior pixels/iter using vpmovzxbw + vpmullw + vpackuswb + vzeroupper.
; ----------------------------------------------------------------------------
sharpen_avx2:
    LOAD_6ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    CLAMP_CONV_BAND .done, .copy_band

    test    r8, r8
    jnz     .check_bottom
    mov     rsi, r14
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     movsb

.check_bottom:
    cmp     r9, r13
    jne     .setup_interior
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    cld
    rep     movsb

.setup_interior:
    mov     eax, 5
    vmovd   xmm4, eax
    vpbroadcastw ymm4, xmm4         ; 16 x int16(5)
    mov     rbx, 1
    cmp     r8, rbx
    cmovg   rbx, r8
    dec     r13
    cmp     r9, r13
    cmovl   r13, r9

.row_loop:
    cmp     rbx, r13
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
    lea     rdx, [r12 - 16]

.vec_loop:
    cmp     rcx, rdx
    jge     .tail_check

    vpmovzxbw ymm0, [r9 + rcx]
    vpmullw   ymm0, ymm0, ymm4      ; 5 * p11
    vpmovzxbw ymm1, [r8 + rcx]
    vpsubw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r9 + rcx - 1]
    vpsubw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r9 + rcx + 1]
    vpsubw    ymm0, ymm0, ymm1
    vpmovzxbw ymm1, [r10 + rcx]
    vpsubw    ymm0, ymm0, ymm1

    vextracti128 xmm1, ymm0, 1
    vpackuswb xmm0, xmm0, xmm1
    vmovdqu   [r11 + rcx], xmm0

    add     rcx, 16
    jmp     .vec_loop

.tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

.tail_loop:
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
    jl      .tail_loop

.next_row:
    inc     rbx
    jmp     .row_loop

.copy_band:
    mov     rax, r8
    imul    rax, r12
    mov     rcx, r9
    sub     rcx, r8
    imul    rcx, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    cld
    rep     movsb

.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

; ----------------------------------------------------------------------------
; void sobel_avx2(const uint8_t *src, uint8_t *dst,
;                 int w, int h, int y_start, int y_end)
; 16 interior pixels/iter using vpmovzxbw + vpabsw (AVX2!) + vpackuswb.
; ----------------------------------------------------------------------------
sobel_avx2:
    LOAD_6ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    CLAMP_CONV_BAND .done, .zero_band

    test    r8, r8
    jnz     .check_bottom
    xor     eax, eax
    mov     rdi, r15
    mov     rcx, r12
    cld
    rep     stosb

.check_bottom:
    cmp     r9, r13
    jne     .setup_interior
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    xor     eax, eax
    cld
    rep     stosb

.setup_interior:
    mov     rbx, 1
    cmp     r8, rbx
    cmovg   rbx, r8
    dec     r13
    cmp     r9, r13
    cmovl   r13, r9

.row_loop:
    cmp     rbx, r13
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
    lea     rdx, [r12 - 16]

.vec_loop:
    cmp     rcx, rdx
    jge     .tail_check

    ; gx -> ymm3, gy -> ymm4 (using ymm0, ymm1, ymm2 scratch; only ymm0..ymm4!)
    vpmovzxbw ymm0, [r8 + rcx - 1]  ; p00
    vpmovzxbw ymm1, [r8 + rcx]      ; p01
    vpmovzxbw ymm2, [r8 + rcx + 1]  ; p02

    vpsubw    ymm3, ymm2, ymm0      ; gx = p02 - p00
    vpsllw    ymm1, ymm1, 1         ; 2*p01
    vpaddw    ymm0, ymm0, ymm1
    vpaddw    ymm0, ymm0, ymm2      ; p00 + 2*p01 + p02
    vpxor     ymm4, ymm4, ymm4
    vpsubw    ymm4, ymm4, ymm0      ; gy = -(p00 + 2*p01 + p02)

    ; Row y
    vpmovzxbw ymm0, [r9 + rcx - 1]  ; p10
    vpmovzxbw ymm1, [r9 + rcx + 1]  ; p12
    vpsubw    ymm1, ymm1, ymm0
    vpsllw    ymm1, ymm1, 1
    vpaddw    ymm3, ymm3, ymm1      ; gx += 2*(p12 - p10)

    ; Row y+1
    vpmovzxbw ymm0, [r10 + rcx - 1] ; p20
    vpmovzxbw ymm1, [r10 + rcx]     ; p21
    vpmovzxbw ymm2, [r10 + rcx + 1] ; p22

    vpaddw    ymm3, ymm3, ymm2
    vpsubw    ymm3, ymm3, ymm0      ; gx += p22 - p20

    vpsllw    ymm1, ymm1, 1
    vpaddw    ymm4, ymm4, ymm0
    vpaddw    ymm4, ymm4, ymm1
    vpaddw    ymm4, ymm4, ymm2      ; gy += p20 + 2*p21 + p22

    vpabsw    ymm3, ymm3            ; |gx|
    vpabsw    ymm4, ymm4            ; |gy|
    vpaddw    ymm3, ymm3, ymm4      ; |gx| + |gy|

    vextracti128 xmm1, ymm3, 1
    vpackuswb xmm0, xmm3, xmm1
    vmovdqu   [r11 + rcx], xmm0

    add     rcx, 16
    jmp     .vec_loop

.tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

.tail_loop:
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
    jl      .tail_loop

.next_row:
    inc     rbx
    jmp     .row_loop

.zero_band:
    mov     rax, r8
    imul    rax, r12
    lea     rdi, [r15 + rax]
    mov     rcx, r9
    sub     rcx, r8
    imul    rcx, r12
    xor     eax, eax
    cld
    rep     stosb

.done:
    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_6ARGS
    ret

GNU_STACK_NOTE
