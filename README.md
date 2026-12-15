# SIMD-Accelerated x86-64 Assembly Engine for Real-Time Image Filtering and Enhancement

**ADLD&CO Experiential Learning Project — RV College of Engineering (CSE)**  
Team: P S Yashas (`1RV25CS118`) | Nishan Jain B (`1RV25CS114`) | Prakhyath L (`1RV25CS126`)

## Overview

An x86-64 NASM assembly image-processing engine paired with a C11 driver for binary PGM (`P5`) grayscale images. All five filters are implemented in **C reference**, **scalar x86-64 assembly**, and **SSE2 SIMD assembly** (`XMM` vector registers + scalar tail handling) and verified **byte-for-byte identical** (`MaxDiff = 0`) across standard, real-photo, odd-width, and degenerate (`1×1`, `3×3`) test images.

### Implemented Filters & Ground-Truth Policies
1. **Pixel Inversion** (`255 - src[i]`) — Scalar byte loop + **4×-unrolled** SSE2 `pxor` (64 px/iter, `movdqa` aligned fast path + `movdqu` fallback + tail)
2. **Brightness / Contrast** (`clamp(((src[i] - 128) * c) / 100 + 128 + b, 0, 255)`) — Scalar + SSE2 (**4×-unrolled** `paddusb`/`psubusb` `movdqa` fast path when `c=100`, `punpcklbw`/`punpckhbw` + `pmullw` + `packuswb` contrast path)
3. **Sobel Edge Detection** (`clamp(|gx| + |gy|, 0, 255)`, **zero border**) — Scalar 3×3 + SSE2 (`movdqu` + `psrldq` horizontal register reuse cutting 12 loads → 3 loads per 8 pixels, `pmaxsw` + `packuswb` + scalar borders/tails)
4. **Gaussian Smoothing** (`[1 2 1; 2 4 2; 1 2 1] >> 4`, **copy border**) — Scalar 3×3 + **2× vertically unrolled** SSE2 with horizontal `psrldq` & row register reuse (16 output pixels from 4 loads + scalar borders/tails)
5. **Sharpening** (`clamp(5*p11 - p01 - p10 - p12 - p21, 0, 255)`, **copy border**) — Scalar 3×3 + **2× vertically unrolled** SSE2 with row register reuse, `pmullw`, and `packuswb` clamping (16 output pixels from 4 loads + scalar borders/tails)

### Memory Alignment (`aligned_alloc` & `movdqa` vs `movdqu`)
`pgm_create()` allocates pixel buffers on 16-byte boundaries (`aligned_alloc(16, ...)` on POSIX/Ubuntu, `_aligned_malloc(..., 16)` on Windows). `invert_simd` and `brightness_contrast_simd` check `((src | dst) & 15) == 0` at runtime to select `movdqa` vs `movdqu`.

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

Compare `movdqa` (16-byte aligned) vs `movdqu` (aligned & `+1` misaligned):
```bash
./simd_filter --bench-align -n 200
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
| Inversion | 0.4795 | 0.0062 | 76.94x | 0 |
| Brightness / Contrast (`b=20, c=120%`) | 0.6133 | 0.0370 | 16.56x | 0 |
| Sobel Edge Detection | 0.6451 | 0.1215 | 5.31x | 0 |
| Gaussian Smoothing | 0.5070 | 0.1075 | 4.72x | 0 |
| Sharpening | 0.3183 | 0.0418 | 7.62x | 0 |

### `movdqa` vs `movdqu` Alignment Comparison (Ubuntu WSL2 `elf64`, 200 iters)

| Size | `movdqa` (16B aligned) | `movdqu` (16B aligned ptr) | `movdqu` (`+1` misaligned ptr) |
| :--- | :---: | :---: | :---: |
| `512×512` (L2-resident) | 0.0052 ms (50,064 MP/s) | 0.0051 ms (51,485 MP/s) | 0.0078 ms (33,573 MP/s) |
| `2048×2048` (4 MB stream) | 0.5761 ms (7,281 MP/s) | 0.9034 ms (4,643 MP/s) | 0.9426 ms (4,450 MP/s) |
