; ============================================================================
; abi_macros.inc - Cross-platform x86-64 ABI helpers for NASM
;
; Supports:
;   - ELF64 / System V AMD64 ABI (Ubuntu / WSL2 / Linux): nasm -f elf64 -DELF64
;       Args 1..6: rdi, rsi, rdx, rcx, r8, r9
;       Volatile : rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11, xmm0..xmm15
;       Callee   : rbx, rbp, r12, r13, r14, r15
;   - WIN64 / Microsoft x64 ABI (Windows MinGW/w64devkit): nasm -f win64 -DWIN64
;       Args 1..4: rcx, rdx, r8, r9; Args 5..6 on stack [rsp+40], [rsp+48]
;       Volatile : rax, rcx, rdx, r8, r9, r10, r11, xmm0..xmm5
;       Callee   : rbx, rbp, rdi, rsi, r12, r13, r14, r15, xmm6..xmm15
; ============================================================================

%ifndef ABI_MACROS_INC
%define ABI_MACROS_INC

%ifdef WIN64
    ; Normalize Microsoft x64 ABI args 1..4 (rcx, rdx, r8, r9) into
    ; System V register convention (rdi, rsi, rdx, rcx), preserving rdi/rsi.
    %macro LOAD_4ARGS 0
        push    rdi
        push    rsi
        mov     rdi, rcx
        mov     rsi, rdx
        mov     rdx, r8
        mov     rcx, r9
    %endmacro

    %macro RESTORE_4ARGS 0
        pop     rsi
        pop     rdi
    %endmacro

    ; Normalize Microsoft x64 ABI args 1..6 into System V convention
    ; (rdi, rsi, rdx, rcx, r8, r9) inside an rbp-anchored stack frame:
    ;   [rbp+0]  = saved rbp
    ;   [rbp+8]  = return address
    ;   [rbp+16..40] = 32-byte Microsoft x64 shadow space
    ;   [rbp+48] = arg5 (brightness)
    ;   [rbp+56] = arg6 (contrast_pct)
    %macro LOAD_6ARGS 0
        push    rbp
        mov     rbp, rsp
        push    rdi
        push    rsi
        mov     rdi, rcx
        mov     rsi, rdx
        mov     rdx, r8
        mov     rcx, r9
        mov     r8d, dword [rbp + 48]
        mov     r9d, dword [rbp + 56]
    %endmacro

    %macro RESTORE_6ARGS 0
        pop     rsi
        pop     rdi
        pop     rbp
    %endmacro

    ; Normalize Microsoft x64 ABI args 1..8 into:
    ;   rdi, rsi, rdx, rcx, r8, r9 (args 1..6)
    ;   r10d = arg7 ([rbp + 64]), r11d = arg8 ([rbp + 72])
    %macro LOAD_8ARGS 0
        LOAD_6ARGS
        mov     r10d, dword [rbp + 64]
        mov     r11d, dword [rbp + 72]
    %endmacro

    %macro RESTORE_8ARGS 0
        RESTORE_6ARGS
    %endmacro
%else
    %macro LOAD_4ARGS 0
        ; System V AMD64 ABI already passes args 1..4 in rdi, rsi, rdx, rcx
    %endmacro

    %macro RESTORE_4ARGS 0
    %endmacro

    %macro LOAD_6ARGS 0
        ; System V AMD64 ABI already passes args 1..6 in rdi, rsi, rdx, rcx, r8, r9
        push    rbp
        mov     rbp, rsp
    %endmacro

    %macro RESTORE_6ARGS 0
        pop     rbp
    %endmacro

    ; System V AMD64 ABI passes args 1..6 in regs, arg7=[rbp+16], arg8=[rbp+24]
    ; after push rbp; load arg7 -> r10d, arg8 -> r11d (both volatile).
    %macro LOAD_8ARGS 0
        push    rbp
        mov     rbp, rsp
        mov     r10d, dword [rbp + 16]
        mov     r11d, dword [rbp + 24]
    %endmacro

    %macro RESTORE_8ARGS 0
        pop     rbp
    %endmacro
%endif

; Clamp [y_start, y_end) to [0, h), advance rdi/rsi to band start, set rcx = pixel count.
; Inputs: rdi=src, rsi=dst, edx=w, ecx=h, r8d=y_start, r9d=y_end
; Jumps to %1 if invalid/empty. Clobbers rax, rdx, rcx, r8, r9 (preserves r10..r15, rbx).
%macro CLAMP_POINTWISE_BAND 1
    movsxd  rdx, edx
    movsxd  rcx, ecx
    movsxd  r8,  r8d
    movsxd  r9,  r9d
    test    rdi, rdi
    jz      %1
    test    rsi, rsi
    jz      %1
    test    rdx, rdx
    jle     %1
    test    rcx, rcx
    jle     %1
    xor     eax, eax
    test    r8, r8
    cmovs   r8, rax
    cmp     r9, rcx
    cmovg   r9, rcx
    sub     r9, r8
    jle     %1
    mov     rax, r8
    imul    rax, rdx
    add     rdi, rax
    add     rsi, rax
    mov     rcx, r9
    imul    rcx, rdx
%endmacro

; Clamp [y_start, y_end) for 3x3 convolution filters; preserve args in callee-saved regs.
; Outputs: r12=w, r13=h, r14=src, r15=dst, r8=clamped y_start, r9=clamped y_end.
; Jumps to %1 if invalid/empty; jumps to %2 if w < 3 || h < 3.
%macro CLAMP_CONV_BAND 2
    movsxd  r12, edx
    movsxd  r13, ecx
    mov     r14, rdi
    mov     r15, rsi
    movsxd  r8,  r8d
    movsxd  r9,  r9d
    test    r14, r14
    jz      %1
    test    r15, r15
    jz      %1
    test    r12, r12
    jle     %1
    test    r13, r13
    jle     %1
    xor     eax, eax
    test    r8, r8
    cmovs   r8, rax
    cmp     r9, r13
    cmovg   r9, r13
    cmp     r8, r9
    jge     %1
    cmp     r12, 3
    jl      %2
    cmp     r13, 3
    jl      %2
%endmacro

%macro GNU_STACK_NOTE 0
%ifdef ELF64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
%endmacro

%endif ; ABI_MACROS_INC
