# SIMD-Accelerated x86-64 Assembly Engine for Real-Time Image Filtering and Enhancement

**ADLD&CO Experiential Learning Project — RV College of Engineering (CSE)**  
Team: P S Yashas (`1RV25CS118`) | Nishan Jain B (`1RV25CS114`) | Prakhyath L (`1RV25CS126`)

## Overview

An x86-64 NASM assembly image-processing engine paired with a C11 driver for binary PGM (`P5`) grayscale images. All five filters are implemented in **C reference**, **scalar x86-64 assembly**, and **SSE2 SIMD assembly** (`XMM` vector registers + scalar tail handling) and verified **byte-for-byte identical** (`MaxDiff = 0`) across standard, real-photo, odd-width, and degenerate (`1×1`, `3×3`) test images.

### Implemented Filters & Ground-Truth Policies
1. **Pixel Inversion** (`255 - src[i]`) — Scalar byte loop + SSE2 `pxor` (16 px/iter + tail)
2. **Brightness / Contrast** (`clamp(((src[i] - 128) * c) / 100 + 128 + b, 0, 255)`) — Scalar + SSE2 (`paddusb`/`psubusb` fast path when `c=100`, `punpcklbw`/`punpckhbw` + `packuswb` contrast path)
3. **Sobel Edge Detection** (`clamp(|gx| + |gy|, 0, 255)`, **zero border**) — Scalar 3×3 + SSE2 (`movq` + `punpcklbw` + `pmaxsw` + `packuswb`, 8 interior px/iter + tail)
4. **Gaussian Smoothing** (`[1 2 1; 2 4 2; 1 2 1] >> 4`, **copy border**) — Scalar 3×3 + SSE2 (8 interior px/iter + tail)
5. **Sharpening** (`clamp(5*p11 - p01 - p10 - p12 - p21, 0, 255)`, **copy border**) — Scalar 3×3 + SSE2 (`packuswb` clamping, 8 interior px/iter + tail)

## Repository Layout

```text
.
├── include/
│   ├── abi_macros.inc   # System V AMD64 (elf64) & Windows x64 (win64) macros
│   ├── bench.h          # High-resolution timing harness interface
│   ├── filters.h        # Assembly filter declarations (System V ABI)
│   ├── pgm.h            # Binary PGM (P5) image API
│   └── ref_filters.h    # Ground-truth C reference declarations
├── src/
│   ├── main.c           # Interactive menu & CLI driver (--copy, --bench-all, -m ref)
│   ├── pgm.c            # Strict PGM (P5) parser, writer, and pixel diff
│   ├── bench.c          # Scalar vs SIMD benchmark runner (clock_gettime / QPC)
│   ├── ref_filters.c    # Ground-truth C reference implementations
│   ├── invert.asm       # Scalar + SSE2 pixel inversion
│   ├── brightness.asm   # Scalar + SSE2 brightness/contrast
│   ├── sobel.asm        # Scalar + SSE2 3x3 Sobel edge detection
│   ├── gaussian.asm     # Scalar + SSE2 3x3 Gaussian smoothing
│   └── sharpen.asm      # Scalar + SSE2 3x3 sharpening
├── tests/
│   ├── images/          # Gradient, checkerboard, noisy, real photo, odd/border PGMs
│   ├── ref/             # Reference outputs for automated verification
│   └── test_runner.c    # Byte-exact ASM vs C reference & I/O verification suite
├── scripts/
│   ├── generate_test_pgms.py
│   └── setup_ubuntu.sh
├── output/
└── Makefile
```

## Toolchain Setup (Ubuntu / WSL2)

```bash
chmod +x scripts/setup_ubuntu.sh
./scripts/setup_ubuntu.sh
```

Packages installed: `build-essential`, `nasm`, `gcc`, `make`, `gdb`, `imagemagick`.

## Build, Test & Benchmark

```bash
make          # Build simd_filter
make test     # Run full byte-exact ASM vs C reference + PGM I/O test suite
make debug    # Build with DWARF (Linux) / CV8 (Windows) debug symbols for gdb
```

### Usage

Interactive menu (`1–6`, including Brightness/Contrast prompts and `Benchmark All`):
```bash
./simd_filter
```

Single filter & comparison:
```bash
./simd_filter -i tests/images/photo_real_512x512.pgm -f 2 -m both -n 200 -o output/sobel.pgm
```

Benchmark all 5 filters on an image:
```bash
./simd_filter --bench-all -i tests/images/photo_real_512x512.pgm -n 200
```

Byte-identical PGM I/O copy check:
```bash
./simd_filter --copy -i tests/images/photo_real_512x512.pgm -o output/copy.pgm
```

Generate a C reference output:
```bash
./simd_filter -i tests/images/photo_real_512x512.pgm -f 2 -m ref -o output/ref_sobel.pgm
```

### Measured Performance (`512×512`, 200 iterations, Ubuntu WSL2 `elf64`)

| Filter | Scalar (ms) | SIMD (ms) | Speedup | MaxDiff |
| :--- | :---: | :---: | :---: | :---: |
| Inversion | 0.6063 | 0.0060 | 101.03x | 0 |
| Brightness / Contrast (`b=20, c=120%`) | 0.3732 | 0.0247 | 15.09x | 0 |
| Sobel Edge Detection | 0.6024 | 0.0994 | 6.06x | 0 |
| Gaussian Smoothing | 0.3516 | 0.0677 | 5.20x | 0 |
| Sharpening | 0.3314 | 0.0566 | 5.86x | 0 |
