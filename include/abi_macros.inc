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
    ; Map logical System-V-like argument registers to Microsoft x64 ABI
    ; Callers using these macros should normalize args at function entry.
    %macro LOAD_4ARGS 0
        ; On entry: rcx=arg1, rdx=arg2, r8=arg3, r9=arg4
        ; Move into rdi=arg1, rsi=arg2, rdx=arg3, rcx=arg4 (preserving rdi/rsi!)
        push rdi
        push rsi
        mov rdi, rcx
        mov rsi, rdx
        mov rdx, r8
        mov rcx, r9
    %endmacro

    %macro RESTORE_4ARGS 0
        pop rsi
        pop rdi
    %endmacro
%else
    %macro LOAD_4ARGS 0
        ; System V AMD64 ABI already passes arg1..arg4 in rdi, rsi, rdx, rcx
    %endmacro

    %macro RESTORE_4ARGS 0
    %endmacro
%endif

%macro GNU_STACK_NOTE 0
%ifdef ELF64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
%endmacro

%endif ; ABI_MACROS_INC
