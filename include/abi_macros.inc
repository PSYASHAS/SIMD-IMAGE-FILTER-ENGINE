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
%endif

%macro GNU_STACK_NOTE 0
%ifdef ELF64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
%endmacro

%endif ; ABI_MACROS_INC
