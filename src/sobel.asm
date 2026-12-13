; ============================================================================
; sobel.asm - Scalar and (Phase 4) SIMD 3x3 Sobel edge detection
;
; C Signature (System V AMD64 ABI):
;   void sobel_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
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
; Demonstrates 3x3 effective-address calculation (base + y*w + x), row-pointer
; setup, zero-border handling, callee-saved register preservation, and
; branchless two's-complement abs() + cmovg clamping.
; ----------------------------------------------------------------------------
sobel_scalar:
    push    rbp                     ; establish stack frame
    mov     rbp, rsp
    LOAD_4ARGS                      ; rdi=src, rsi=dst, edx=w, ecx=h
    push    rbx                     ; rbx = row index y
    push    r12                     ; r12 = w (row stride)
    push    r13                     ; r13 = h
    push    r14                     ; r14 = src base pointer
    push    r15                     ; r15 = dst base pointer

    movsxd  r12, edx                ; r12 = width
    movsxd  r13, ecx                ; r13 = height
    mov     r14, rdi                ; r14 = src
    mov     r15, rsi                ; r15 = dst

    test    r12, r12
    jle     .done
    test    r13, r13
    jle     .done

    ; Sub-3x3 images (1x1, 2xN, Nx2): entire output is zero border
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

    ; Zero bottom row (y = h - 1) at dst + (h - 1) * w
    mov     rax, r13
    dec     rax
    imul    rax, r12
    lea     rdi, [r15 + rax]
    mov     rcx, r12
    xor     eax, eax
    rep     stosb

    ; Process interior rows y = 1 .. h - 2
    mov     rbx, 1                  ; y = 1

.row_loop:
    lea     rax, [r13 - 1]
    cmp     rbx, rax
    jge     .done

    ; Calculate Base + y*w for current row, plus row-1 and row+1 pointers
    mov     rax, rbx
    imul    rax, r12                ; rax = y * w
    lea     r9, [r14 + rax]         ; r9  = src + y*w     (row y)
    mov     r8, r9
    sub     r8, r12                 ; r8  = src + (y-1)*w (row y-1)
    lea     r10, [r9 + r12]         ; r10 = src + (y+1)*w (row y+1)
    lea     r11, [r15 + rax]        ; r11 = dst + y*w     (out row y)

    ; Zero left and right border pixels of row y
    mov     byte [r11], 0
    mov     byte [r11 + r12 - 1], 0

    ; Process interior columns x = 1 .. w - 2
    mov     rcx, 1

.col_loop:
    lea     rdx, [r12 - 1]
    cmp     rcx, rdx
    jge     .next_row

    ; --- Compute gx = (p02 - p00) + 2*(p12 - p10) + (p22 - p20) ---
    movzx   eax, byte [r8 + rcx + 1]    ; p02
    movzx   edx, byte [r8 + rcx - 1]    ; p00
    sub     eax, edx                    ; p02 - p00

    movzx   edx, byte [r9 + rcx + 1]    ; p12
    movzx   esi, byte [r9 + rcx - 1]    ; p10
    sub     edx, esi
    shl     edx, 1                      ; 2*(p12 - p10)
    add     eax, edx

    movzx   edx, byte [r10 + rcx + 1]   ; p22
    movzx   esi, byte [r10 + rcx - 1]   ; p20
    sub     edx, esi
    add     eax, edx                    ; eax = gx

    ; Branchless abs(gx)
    mov     edx, eax
    sar     edx, 31
    xor     eax, edx
    sub     eax, edx                    ; eax = |gx|

    ; --- Compute gy = (p20 + 2*p21 + p22) - (p00 + 2*p01 + p02) ---
    movzx   edi, byte [r10 + rcx - 1]   ; p20
    movzx   edx, byte [r10 + rcx]       ; p21
    shl     edx, 1
    add     edi, edx
    movzx   edx, byte [r10 + rcx + 1]   ; p22
    add     edi, edx

    movzx   edx, byte [r8 + rcx - 1]    ; p00
    sub     edi, edx
    movzx   edx, byte [r8 + rcx]        ; p01
    shl     edx, 1
    sub     edi, edx
    movzx   edx, byte [r8 + rcx + 1]    ; p02
    sub     edi, edx                    ; edi = gy

    ; Branchless abs(gy)
    mov     edx, edi
    sar     edx, 31
    xor     edi, edx
    sub     edi, edx                    ; edi = |gy|

    ; |gx| + |gy| clamped to 255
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
; Phase 4 placeholder for sobel_simd (passthrough for now)
; ----------------------------------------------------------------------------
sobel_simd:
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
