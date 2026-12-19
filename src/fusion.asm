; ============================================================================
; fusion.asm - SSE2 Register-Fused & Rolling-Window Row Kernels (x86-64 NASM)
;
; Exports:
;   void gaussian_bc_fused_simd(const uint8_t *src, uint8_t *dst,
;                               int w, int h, int y_start, int y_end,
;                               int brightness, int contrast_pct);
;   void gaussian_row_simd     (const uint8_t *r0, const uint8_t *r1,
;                               const uint8_t *r2, uint8_t *out, int w);
;   void sharpen_row_simd      (const uint8_t *r0, const uint8_t *r1,
;                               const uint8_t *r2, uint8_t *out, int w);
;
; Design:
;   - gaussian_bc_fused_simd computes 3x3 Gaussian blur into xmm4 and applies
;     brightness/contrast arithmetic directly in registers BEFORE packuswb store
;     (eliminates the intermediate full-image pass while matching unfused output).
;   - gaussian_row_simd & sharpen_row_simd compute 1 interior+border output row
;     from 3 row pointers so rolling-window pipelines stay inside L1 cache.
; ============================================================================

%include "abi_macros.inc"

section .text

global gaussian_bc_fused_simd
global gaussian_row_simd
global sharpen_row_simd

; Compute H(row) = p_left + 2*p_mid + p_right for 8 pixels into %2.
; Clobbers xmm0, xmm1; assumes xmm5 == 0.
%macro FUSE_GAUSS_HORIZ 2
    movdqu    xmm0, [%1 + rcx - 1]
    movdqa    xmm1, xmm0
    punpcklbw xmm0, xmm5
    psrldq    xmm1, 1
    movdqa    %2, xmm1
    punpcklbw %2, xmm5
    psllw     %2, 1
    paddw     %2, xmm0
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5
    paddw     %2, xmm1
%endmacro

; Apply scalar bc transform: eax = clamp(((eax - 128) * r11d) / 100 + 128 + r10d, 0, 255)
; Uses edx as scratch; expects r10d=brightness, r11d=contrast_pct, rbx=100? (NO, uses ecx=100/etc -> keep caller safe!).
; Helper inputs: edi=val_byte, esi=unused, clobbers eax, edx. Reads [rsp+0]=c128_b, [rsp+8]=contrast, [rsp+16]=100
%macro APPLY_SCALAR_BC_FROM_STACK 0
    sub     eax, 128
    imul    eax, dword [rsp + 64]
    cdq
    idiv    dword [rsp + 68]
    add     eax, dword [rsp + 72]
    xor     edx, edx
    test    eax, eax
    cmovs   eax, edx
    mov     edx, 255
    cmp     eax, 255
    cmovg   eax, edx
%endmacro

; ----------------------------------------------------------------------------
; void gaussian_bc_fused_simd(src, dst, w, h, y_start, y_end, brightness, contrast_pct)
; Processes band [y_start, y_end) in one pass: Gaussian blur + BC in registers.
; Falls back to scalar tail semantics on borders/edges for exact parity.
; ----------------------------------------------------------------------------
gaussian_bc_fused_simd:
    LOAD_8ARGS
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rax, rsp
    and     rsp, -16
    sub     rsp, 96
    mov     [rsp + 80], rax         ; saved rsp

    ; Save brightness (r10d) and contrast_pct (r11d) on aligned local frame
    mov     dword [rsp + 64], r11d  ; contrast_pct
    mov     dword [rsp + 68], 100   ; divisor 100
    lea     eax, [r10 + 128]
    mov     dword [rsp + 72], eax   ; 128 + brightness
    mov     dword [rsp + 76], r10d  ; brightness

    CLAMP_CONV_BAND .done, .sub3x3_band

    ; Validate contrast in [0..255] and brightness in [-255..255] for 16-bit vector path
    mov     eax, dword [rsp + 64]
    cmp     eax, 0
    jl      .scalar_full_band
    cmp     eax, 255
    jg      .scalar_full_band
    mov     eax, dword [rsp + 76]
    cmp     eax, -255
    jl      .scalar_full_band
    cmp     eax, 255
    jg      .scalar_full_band

    ; Prepare SIMD constants on stack [rsp+0..48]:
    ;   [rsp+0]  = 8 x 128
    ;   [rsp+16] = 8 x contrast_pct
    ;   [rsp+32] = 8 x 20972 (exact /100 reciprocal)
    ;   [rsp+48] = 8 x (128 + brightness)
    mov     eax, 128
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 0], xmm4

    mov     eax, dword [rsp + 64]
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 16], xmm4

    mov     eax, 20972
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 32], xmm4

    mov     eax, dword [rsp + 72]
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00
    movdqa  [rsp + 48], xmm4

    ; Global top border row (y == 0 -> copy src[0..w) with BC applied)
    test    r8, r8
    jnz     .check_bottom
    xor     rcx, rcx
.top_loop:
    movzx   eax, byte [r14 + rcx]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [r15 + rcx], al
    inc     rcx
    cmp     rcx, r12
    jl      .top_loop

.check_bottom:
    ; Global bottom border row (y == h - 1 -> copy src[bot..bot+w) with BC applied)
    cmp     r9, r13
    jne     .setup_interior
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    xor     rcx, rcx
.bot_loop:
    movzx   eax, byte [rsi + rcx]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + rcx], al
    inc     rcx
    cmp     rcx, r12
    jl      .bot_loop

.setup_interior:
    pxor    xmm5, xmm5
    mov     rbx, 1
    cmp     r8, rbx
    cmovg   rbx, r8                 ; y_in_start
    dec     r13
    cmp     r9, r13
    cmovl   r13, r9                 ; y_in_end

.row_loop:
    cmp     rbx, r13
    jge     .done

    mov     rax, rbx
    imul    rax, r12
    lea     rsi, [r14 + rax]        ; src row y
    mov     r10, rsi
    sub     r10, r12                ; src row y-1
    lea     r11, [rsi + r12]        ; src row y+1
    lea     rdi, [r15 + rax]        ; dst row y

    ; Left border pixel (col 0): copy policy + BC
    movzx   eax, byte [rsi]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi], al

    ; Right border pixel (col w-1): copy policy + BC
    movzx   eax, byte [rsi + r12 - 1]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + r12 - 1], al

    mov     rcx, 1
    lea     rdx, [r12 - 14]

.vec_loop:
    cmp     rcx, rdx
    jge     .tail_check

    FUSE_GAUSS_HORIZ r10, xmm4      ; H(y-1)
    FUSE_GAUSS_HORIZ rsi, xmm2      ; H(y)
    FUSE_GAUSS_HORIZ r11, xmm3      ; H(y+1)

    psllw   xmm2, 1
    paddw   xmm4, xmm2
    paddw   xmm4, xmm3
    psrlw   xmm4, 4                 ; xmm4 = 8 x uint16(gauss_result)

    ; Register-fused Brightness/Contrast BEFORE store:
    psubw   xmm4, [rsp + 0]         ; val - 128
    pmullw  xmm4, [rsp + 16]        ; * contrast_pct
    movdqa  xmm2, xmm4
    pmulhw  xmm4, [rsp + 32]        ; high product with 20972
    psraw   xmm4, 5
    psraw   xmm2, 15
    psubw   xmm4, xmm2              ; exact signed / 100
    paddw   xmm4, [rsp + 48]        ; + 128 + brightness
    packuswb xmm4, xmm4
    movq    [rdi + rcx], xmm4

    add     rcx, 8
    jmp     .vec_loop

.tail_check:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

.tail_loop:
    movzx   eax, byte [r10 + rcx - 1]
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     eax, edx

    movzx   edx, byte [rsi + rcx - 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [rsi + rcx]
    shl     edx, 2
    add     eax, edx
    movzx   edx, byte [rsi + rcx + 1]
    shl     edx, 1
    add     eax, edx

    movzx   edx, byte [r11 + rcx - 1]
    add     eax, edx
    movzx   edx, byte [r11 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r11 + rcx + 1]
    add     eax, edx
    shr     eax, 4

    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + rcx], al

    inc     rcx
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jl      .tail_loop

.next_row:
    inc     rbx
    jmp     .row_loop

; Fallback when contrast or brightness exceeds 16-bit vector domain
.scalar_full_band:
    test    r8, r8
    jnz     .sf_check_bot
    xor     rcx, rcx
.sf_top:
    movzx   eax, byte [r14 + rcx]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [r15 + rcx], al
    inc     rcx
    cmp     rcx, r12
    jl      .sf_top
.sf_check_bot:
    cmp     r9, r13
    jne     .sf_setup_in
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    xor     rcx, rcx
.sf_bot:
    movzx   eax, byte [rsi + rcx]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + rcx], al
    inc     rcx
    cmp     rcx, r12
    jl      .sf_bot
.sf_setup_in:
    mov     rbx, 1
    cmp     r8, rbx
    cmovg   rbx, r8
    dec     r13
    cmp     r9, r13
    cmovl   r13, r9
.sf_row:
    cmp     rbx, r13
    jge     .done
    mov     rax, rbx
    imul    rax, r12
    lea     rsi, [r14 + rax]
    mov     r10, rsi
    sub     r10, r12
    lea     r11, [rsi + r12]
    lea     rdi, [r15 + rax]
    movzx   eax, byte [rsi]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi], al
    movzx   eax, byte [rsi + r12 - 1]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + r12 - 1], al
    mov     rcx, 1
.sf_col:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .sf_next
    movzx   eax, byte [r10 + rcx - 1]
    movzx   edx, byte [r10 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r10 + rcx + 1]
    add     eax, edx
    movzx   edx, byte [rsi + rcx - 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [rsi + rcx]
    shl     edx, 2
    add     eax, edx
    movzx   edx, byte [rsi + rcx + 1]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r11 + rcx - 1]
    add     eax, edx
    movzx   edx, byte [r11 + rcx]
    shl     edx, 1
    add     eax, edx
    movzx   edx, byte [r11 + rcx + 1]
    add     eax, edx
    shr     eax, 4
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + rcx], al
    inc     rcx
    jmp     .sf_col
.sf_next:
    inc     rbx
    jmp     .sf_row

.sub3x3_band:
    mov     rax, r8
    imul    rax, r12
    mov     rbx, r9
    sub     rbx, r8
    imul    rbx, r12                ; total bytes in band
    lea     rsi, [r14 + rax]
    lea     rdi, [r15 + rax]
    xor     rcx, rcx
.sub_loop:
    movzx   eax, byte [rsi + rcx]
    APPLY_SCALAR_BC_FROM_STACK
    mov     [rdi + rcx], al
    inc     rcx
    cmp     rcx, rbx
    jl      .sub_loop

.done:
    mov     rsp, [rsp + 80]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    RESTORE_8ARGS
    ret

; ----------------------------------------------------------------------------
; void gaussian_row_simd(const uint8_t *r0, const uint8_t *r1,
;                        const uint8_t *r2, uint8_t *out, int w)
; System V args: rdi=r0, rsi=r1, rdx=r2, rcx=out, r8d=w
; WIN64 args   : rcx=r0, rdx=r1, r8=r2,  r9=out,  [rsp+40]=w
; Computes 1 Gaussian output row (copy border at x=0 and x=w-1). Uses xmm0..xmm5.
; ----------------------------------------------------------------------------
gaussian_row_simd:
%ifdef WIN64
    push    rbp
    mov     rbp, rsp
    push    rdi
    push    rsi
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    mov     rcx, r9
    mov     r8d, dword [rbp + 48]
%endif
    movsxd  r9, r8d                 ; w
    cmp     r9, 3
    jl      .gr_copy_all

    ; Copy left & right border pixels
    mov     al, [rsi]
    mov     [rcx], al
    mov     al, [rsi + r9 - 1]
    mov     [rcx + r9 - 1], al

    pxor    xmm5, xmm5
    mov     r10, 1                  ; x = 1
    lea     r11, [r9 - 14]          ; safe 16B movdqu limit

.gr_vec:
    cmp     r10, r11
    jge     .gr_tail_chk

    movdqu    xmm0, [rdi + r10 - 1]
    movdqa    xmm1, xmm0
    punpcklbw xmm0, xmm5
    psrldq    xmm1, 1
    movdqa    xmm4, xmm1
    punpcklbw xmm4, xmm5
    psllw     xmm4, 1
    paddw     xmm4, xmm0
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5
    paddw     xmm4, xmm1            ; H(r0)

    movdqu    xmm0, [rsi + r10 - 1]
    movdqa    xmm1, xmm0
    punpcklbw xmm0, xmm5
    psrldq    xmm1, 1
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5
    psllw     xmm2, 1
    paddw     xmm2, xmm0
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5
    paddw     xmm2, xmm1            ; H(r1)
    psllw     xmm2, 1
    paddw     xmm4, xmm2

    movdqu    xmm0, [rdx + r10 - 1]
    movdqa    xmm1, xmm0
    punpcklbw xmm0, xmm5
    psrldq    xmm1, 1
    movdqa    xmm3, xmm1
    punpcklbw xmm3, xmm5
    psllw     xmm3, 1
    paddw     xmm3, xmm0
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5
    paddw     xmm3, xmm1            ; H(r2)
    paddw     xmm4, xmm3

    psrlw     xmm4, 4
    packuswb  xmm4, xmm4
    movq      [rcx + r10], xmm4

    add     r10, 8
    jmp     .gr_vec

.gr_tail_chk:
    dec     r9                      ; w - 1
    cmp     r10, r9
    jge     .gr_done

    push    rbx
.gr_tail:
    movzx   eax, byte [rdi + r10 - 1]
    movzx   ebx, byte [rdi + r10]
    shl     ebx, 1
    add     eax, ebx
    movzx   ebx, byte [rdi + r10 + 1]
    add     eax, ebx

    movzx   ebx, byte [rsi + r10 - 1]
    shl     ebx, 1
    add     eax, ebx
    movzx   ebx, byte [rsi + r10]
    shl     ebx, 2
    add     eax, ebx
    movzx   ebx, byte [rsi + r10 + 1]
    shl     ebx, 1
    add     eax, ebx

    movzx   ebx, byte [rdx + r10 - 1]
    add     eax, ebx
    movzx   ebx, byte [rdx + r10]
    shl     ebx, 1
    add     eax, ebx
    movzx   ebx, byte [rdx + r10 + 1]
    add     eax, ebx

    shr     eax, 4
    mov     [rcx + r10], al
    inc     r10
    cmp     r10, r9
    jl      .gr_tail
    pop     rbx
    jmp     .gr_done

.gr_copy_all:
    test    r9, r9
    jle     .gr_done
    xor     r10, r10
.gr_cp:
    mov     al, [rsi + r10]
    mov     [rcx + r10], al
    inc     r10
    cmp     r10, r9
    jl      .gr_cp

.gr_done:
%ifdef WIN64
    pop     rsi
    pop     rdi
    pop     rbp
%endif
    ret

; ----------------------------------------------------------------------------
; void sharpen_row_simd(const uint8_t *r0, const uint8_t *r1,
;                       const uint8_t *r2, uint8_t *out, int w)
; Computes 1 Sharpen output row (copy border at x=0 and x=w-1). Uses xmm0..xmm5.
; ----------------------------------------------------------------------------
sharpen_row_simd:
%ifdef WIN64
    push    rbp
    mov     rbp, rsp
    push    rdi
    push    rsi
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    mov     rcx, r9
    mov     r8d, dword [rbp + 48]
%endif
    movsxd  r9, r8d                 ; w
    cmp     r9, 3
    jl      .sr_copy_all

    mov     al, [rsi]
    mov     [rcx], al
    mov     al, [rsi + r9 - 1]
    mov     [rcx + r9 - 1], al

    pxor    xmm5, xmm5
    mov     eax, 5
    movd    xmm4, eax
    punpcklwd xmm4, xmm4
    pshufd  xmm4, xmm4, 0x00        ; 8 x 5

    mov     r10, 1
    lea     r11, [r9 - 14]

.sr_vec:
    cmp     r10, r11
    jge     .sr_tail_chk

    movdqu    xmm1, [rsi + r10 - 1]
    movdqa    xmm2, xmm1
    punpcklbw xmm2, xmm5            ; p10
    psrldq    xmm1, 1
    movdqa    xmm0, xmm1
    punpcklbw xmm0, xmm5            ; p11
    pmullw    xmm0, xmm4            ; 5 * p11
    psrldq    xmm1, 1
    punpcklbw xmm1, xmm5            ; p12

    psubw     xmm0, xmm2
    psubw     xmm0, xmm1
    movq      xmm1, [rdi + r10]
    punpcklbw xmm1, xmm5            ; p01
    psubw     xmm0, xmm1
    movq      xmm1, [rdx + r10]
    punpcklbw xmm1, xmm5            ; p21
    psubw     xmm0, xmm1

    packuswb  xmm0, xmm0
    movq      [rcx + r10], xmm0

    add     r10, 8
    jmp     .sr_vec

.sr_tail_chk:
    dec     r9
    cmp     r10, r9
    jge     .sr_done

    push    rbx
.sr_tail:
    movzx   eax, byte [rsi + r10]
    lea     eax, [eax + eax * 4]
    movzx   ebx, byte [rdi + r10]
    sub     eax, ebx
    movzx   ebx, byte [rsi + r10 - 1]
    sub     eax, ebx
    movzx   ebx, byte [rsi + r10 + 1]
    sub     eax, ebx
    movzx   ebx, byte [rdx + r10]
    sub     eax, ebx

    xor     ebx, ebx
    test    eax, eax
    cmovs   eax, ebx
    mov     ebx, 255
    cmp     eax, 255
    cmovg   eax, ebx
    mov     [rcx + r10], al

    inc     r10
    cmp     r10, r9
    jl      .sr_tail
    pop     rbx
    jmp     .sr_done

.sr_copy_all:
    test    r9, r9
    jle     .sr_done
    xor     r10, r10
.sr_cp:
    mov     al, [rsi + r10]
    mov     [rcx + r10], al
    inc     r10
    cmp     r10, r9
    jl      .sr_cp

.sr_done:
%ifdef WIN64
    pop     rsi
    pop     rdi
    pop     rbp
%endif
    ret

GNU_STACK_NOTE
