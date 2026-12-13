# SIMD-Accelerated x86-64 Assembly Engine for Real-Time Image Filtering and Enhancement

**ADLD&CO Experiential Learning Project — RV College of Engineering (CSE)**  
Team: P S Yashas (`1RV25CS118`) | Nishan Jain B (`1RV25CS114`) | Prakhyath L (`1RV25CS126`)

## Overview

An x86-64 NASM assembly image-processing engine paired with a C11 driver for binary PGM (`P5`) grayscale images. Each filter compares a scalar assembly baseline against an SSE2 SIMD-accelerated implementation (`XMM` registers + scalar tail handling).

### Planned & Implemented Filters
1. **Pixel Inversion** (`255 - pixel`) — Scalar + SSE2 (`pxor` with `0xFF`, 16 pixels/iter + tail loop) *(implemented)*
2. **Sobel Edge Detection** (3×3 horizontal/vertical gradients) *(Phase 1+)*
3. **Gaussian Smoothing** (3×3 weighted neighborhood) *(Phase 2+)*
4. **Sharpening** (3×3 Laplacian-based sharpen kernel) *(Phase 3+)*
5. **Brightness / Contrast Adjustment** *(Phase 4+)*

## Repository Layout

```text
.
├── include/
│   ├── abi_macros.inc   # System V AMD64 (elf64) & Windows x64 (win64) macros
│   ├── bench.h          # High-resolution timing harness interface
│   ├── filters.h        # Assembly filter declarations
│   └── pgm.h            # Binary PGM (P5) image API
├── src/
│   ├── main.c           # Interactive menu & CLI driver
│   ├── pgm.c            # PGM (P5) parser, writer, and pixel diff
│   ├── bench.c          # Scalar vs SIMD benchmark runner
│   ├── invert.asm       # Scalar + SSE2 pixel inversion
│   └── filters_stub.asm # Phase 0 ABI-verified passthrough stubs
├── tests/
│   ├── images/          # Gradient, checkerboard, noisy, real photo, odd/border PGMs
│   ├── ref/             # Reference outputs for automated verification
│   └── test_runner.c    # Automated C + ASM verification suite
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

Packages installed: `nasm`, `gcc`, `make`, `gdb`, `imagemagick`.

## Build & Test

```bash
make          # Build simd_filter
make test     # Run automated test suite against all test PGMs
make debug    # Build with DWARF debug symbols for gdb
```

### Usage

Interactive menu:
```bash
./simd_filter
```

CLI mode:
```bash
./simd_filter -i tests/images/photo_real_512x512.pgm -f 1 -m both -o output/inverted.pgm
```

## Test PGMs (`tests/images/`)

| File | Dimensions | Purpose |
| :--- | :---: | :--- |
| `gradient_256x256.pgm` | 256×256 | Smooth 0–255 intensity ramp |
| `checkerboard_256x256.pgm` | 256×256 | Sharp high-contrast edges |
| `noisy_256x256.pgm` | 256×256 | Salt-and-pepper + Gaussian noise |
| `photo_real_512x512.pgm` | 512×512 | Natural grayscale photograph |
| `odd_17x13.pgm` | 17×13 | 16-byte SIMD block + 1-pixel tail |
| `odd_15x11.pgm` | 15×11 | Width < 16 (pure scalar tail) |
| `odd_31x19.pgm` | 31×19 | 16-byte SIMD block + 15-pixel tail |
| `tiny_1x1.pgm` | 1×1 | Degenerate single-pixel border edge case |
| `tiny_3x3.pgm` | 3×3 | Minimum 3×3 convolution window |
