; ============================================================================
; filters_stub.asm - Phase 0 passthrough stubs for upcoming filters
;
; Provides linkable x86-64 ABI-compliant stubs for Phases 1-4:
;   - sobel_scalar / sobel_simd
;   - gaussian_scalar / gaussian_simd
;   - sharpen_scalar / sharpen_simd
;   - brightness_contrast_scalar / brightness_contrast_simd
;
; Each stub currently performs a safe bounds-checked byte copy (src -> dst)
; so the Phase 0 harness, CLI, and test runner compile, link, and run cleanly.
; ============================================================================

%include "abi_macros.inc"

section .text

global sobel_scalar
global sobel_simd
global gaussian_scalar
global gaussian_simd
global sharpen_scalar
global sharpen_simd
global brightness_contrast_scalar
global brightness_contrast_simd

; Shared passthrough helper: rdi=src, rsi=dst, edx=width, ecx=height
; Note: Caller must already have executed LOAD_4ARGS; helper executes RESTORE_4ARGS.
_copy_passthrough:
    movsxd  rdx, edx
    movsxd  rcx, ecx
    test    rdx, rdx
    jle     .done
    test    rcx, rcx
    jle     .done

    imul    rcx, rdx
    cld
    rep     movsb

.done:
    RESTORE_4ARGS
    ret

sobel_scalar:
sobel_simd:
gaussian_scalar:
gaussian_simd:
sharpen_scalar:
sharpen_simd:
brightness_contrast_scalar:
brightness_contrast_simd:
    LOAD_4ARGS
    jmp     _copy_passthrough

GNU_STACK_NOTE
