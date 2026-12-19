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
│   ├── invert.asm       # Scalar + 4x-unrolled SSE2 pixel inversion
│   ├── brightness.asm   # Scalar + 4x-unrolled SSE2 brightness/contrast
│   ├── sobel.asm        # Scalar + SSE2 3x3 Sobel edge detection
│   ├── gaussian.asm     # Scalar + 2x-unrolled SSE2 3x3 Gaussian smoothing
│   ├── sharpen.asm      # Scalar + 2x-unrolled SSE2 3x3 sharpening
│   └── avx2_filters.asm # Runtime CPUID check + 256-bit AVX2 variants for all 5 filters
├── tests/
│   ├── images/          # Gradient, checkerboard, noisy, real photo, odd/border PGMs
│   ├── ref/             # Reference outputs for automated verification
│   └── test_runner.c    # Byte-exact ASM vs C reference & I/O verification suite
├── scripts/
│   ├── demo.sh
│   ├── generate_deliverables.py
│   ├── generate_test_pgms.py
│   ├── plot_benchmarks.py
│   └── setup_ubuntu.sh
├── docs/
│   ├── REPORT.md        # Final project report (block diagram, flowchart, results)
│   ├── GDB_WALKTHROUGH.md # Live GDB GPR & XMM register inspection walkthrough
│   └── images/          # Before/after filter comparison PNGs
├── benchmarks/
│   ├── benchmark_results.csv
│   ├── speedup_per_filter.png
│   ├── execution_time_comparison.png
│   └── avx2_vs_sse2_512.png
├── output/
└── Makefile
```

## Toolchain Setup (Ubuntu / WSL2)

```bash
chmod +x scripts/setup_ubuntu.sh
./scripts/setup_ubuntu.sh
```

Packages installed: `build-essential`, `nasm`, `gcc`, `make`, `gdb`, `imagemagick`.

## Build Flags & Targets

This engine uses **POSIX threads (`-pthread`)** instead of OpenMP (`-fopenmp`) for explicit persistent thread-pool lifecycle control, 64-byte cache-line isolated worker slots, and zero per-call thread creation overhead.

| Target | Key Compiler / Linker Flags | Purpose |
| :--- | :--- | :--- |
| `make` | `-Wall -Wextra -Werror -O2 -std=c11 -Iinclude -pthread -lm` | Optimized release build (`simd_filter`). `ref_filters.c` uses `-fno-tree-vectorize`; `c_autovec.c` uses `-O3 -msse2 -ftree-vectorize`. |
| `make debug` | `-g -O0 -pthread -lm` + NASM `-g -F dwarf` | Debug symbols for GDB inspection. |
| `make tsan` | `-g -O1 -pthread -fsanitize=thread -lm` | Isolated ThreadSanitizer build (`build_tsan/test_runner_tsan`) with `TSAN_OPTIONS=allocator_may_return_null=1`. |
| `make test` | Release + isolated TSan | Runs `test_runner` (C ref vs all variants, band split, dispatch, MT, pipeline, fusion, analyzer, adaptive rules, PSNR/SSIM, error/tiny-band guards), CLI checks + error-path checks (bad `--threads`, bad `--pipeline`, `1×1` MT), **and** `make tsan`. |
| `make bench` | Release | Phase 7 multi-size median benchmark (`benchmarks/benchmark_results.csv`). |
| `make bench-phase18` | Release | Phase 18 extended dashboard benchmark (`benchmarks/phase18_extended.csv`, 5 warm-ups + 25 timed runs, wall + `CLOCK_PROCESS_CPUTIME_ID`). |
| `make clean` | — | Removes `build/`, `build_tsan/`, binaries, and temporary `_test_*.pgm` outputs. |

## Usage

### Interactive Menu (`0–15`)
```bash
./simd_filter
```
- `1–5`: Single filter (Inversion, Sobel, Gaussian, Sharpening, Brightness/Contrast)
- `6`: Apply All Filters batch (`output/*.pgm`)
- `7`: Benchmark Mode (quick image table, `movdqa`/`movdqu` alignment, or Phase 18 extended CSV)
- `8`: Toggle Execution Mode (`Compare / Hybrid / 1T Dispatch / Scalar / SSE2 / AVX2`)
- `9`: Change Input PGM Path (auto-normalizes Windows paths like `C:\...` to `/mnt/c/...` in WSL2)
- `10`: Custom Filter Pipeline (`gauss,bc,sharpen`, `photo-enhance`, unfused / fused / compare)
- `11`: Analyze Image Metrics (`{ mean, contrast, noise, sharpness }`)
- `12`: Auto-Enhance Image (analyze → adaptive decision → fused MT pipeline)
- `13`: Quality Metrics Table (Phase 17 Before/After PSNR & SSIM + equivalence)
- `14`: Set Thread Count (`1..64`, Enter for detected logical cores)
- `15`: Select SIMD Variant (`auto` / `scalar` / `sse2` / `avx2`)

### Command-Line Interface

Single filter with mode, thread count, and backend override:
```bash
./simd_filter -i tests/images/photo_real_512x512.pgm -f 2 -m hybrid --threads 12 --force auto -n 200 -o output/sobel.pgm
./simd_filter -i tests/images/photo_real_512x512.pgm -f 2 -m both -n 200 -o output/sobel.pgm
```
Supported `-m` modes: `hybrid` (`mt`), `mimd`, `dispatch` (`auto`), `scalar`, `simd` (SSE2), `avx2`, `both`, `ref`.  
Supported `--force` tiers: `auto`, `scalar`, `sse2`, `avx2`.

Custom filter pipeline & Phase 14 fusion comparison:
```bash
./simd_filter --pipeline gauss,bc,sharpen -i tests/images/photo_real_512x512.pgm -o output/pipeline.pgm -b 15 -c 120 --threads 12
./simd_filter --pipeline photo-enhance -i tests/images/photo_real_512x512.pgm -o output/pipeline.pgm --fuse
./simd_filter --pipeline photo-enhance -i tests/images/photo_real_512x512.pgm --fuse-compare
```

Adaptive image analysis, auto-enhance, and PSNR/SSIM quality metrics:
```bash
./simd_filter --analyze -i tests/images/photo_real_512x512.pgm --threads 12
./simd_filter --auto -i tests/images/photo_real_512x512.pgm -o output/auto.pgm --threads 12
./simd_filter --quality -i tests/images/photo_real_512x512.pgm
./simd_filter --psnr tests/images/photo_real_512x512.pgm output/auto.pgm
```

Apply all 5 filters in batch (`inverted.pgm`, `sobel.pgm`, `blurred.pgm`, `sharpened.pgm`, `adjusted.pgm`):
```bash
./simd_filter --apply-all -i tests/images/photo_real_512x512.pgm -m avx2 -n 50
```

Benchmarking & plotting (Phase 7 + Phase 18):
```bash
./simd_filter --bench-all -i tests/images/photo_real_512x512.pgm -n 200
make bench && python3 scripts/plot_benchmarks.py
make bench-phase18 && python3 scripts/plot_phase18.py
```

Compare `movdqa` (16-byte aligned) vs `movdqu` (aligned & `+1` misaligned):
```bash
./simd_filter --bench-align -n 200
```

Byte-identical PGM I/O copy check & C reference output:
```bash
./simd_filter --copy -i tests/images/photo_real_512x512.pgm -o output/copy.pgm
./simd_filter -i tests/images/photo_real_512x512.pgm -f 2 -m ref -o output/ref_sobel.pgm
```

### Phase 18 Extended Benchmark Highlights (`MaxDiff = 0`, 25 Runs Median, 12T WSL2)
- Unified dataset: [benchmarks/phase18_extended.csv](benchmarks/phase18_extended.csv) (194 rows covering `modes`, `scalability`, `crossover`, `pipeline`, `quality`, and `equivalence`).
- Charts: [Modes & Speedup](benchmarks/phase18_modes_speedup.png) | [Throughput (MP/s)](benchmarks/phase18_throughput.png) | [Scalability & CPU Util](benchmarks/phase18_scalability.png) | [Small-Image Crossover](benchmarks/phase18_crossover.png) | [Pipeline & Quality](benchmarks/phase18_pipeline_quality.png).
- Peak `512²` cache-resident throughput: **41,577 MP/s** (`0.006 ms`, **144.5x**) on Inversion AVX2 (1T).
- Tuned MT small-image guard: `MT_DEFAULT_THRESHOLD = 1024×1024` (`1,048,576 px`), matching the measured AVX2 vs 12T crossover (`Sobel 0.98x`).
- DRAM-bound `4096²` Hybrid (12T AVX2): **9.62x** on Sobel (`43.51 → 4.52 ms`, **3,710 MP/s**); thread scaling flattens at **1.05x–2.00x** vs 1T AVX2 due to shared memory bandwidth (CPU util **544%–690%**).
- Pipeline fusion `photo-enhance` cuts full-image memory R/W passes from **8 → 2** (**2.36x** faster at `4096²`).

### Phase 7 Measured Performance (Ubuntu WSL2 `elf64`, Median of 25 Runs, 5 Warmups, `MaxDiff = 0`)

| Size | Filter | Scalar C (`-O2 no-vec`) | Scalar ASM | SSE2 SIMD ASM | GCC AutoVec C (`-O3`) | Speedup vs Scalar ASM | Speedup vs Scalar C |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `512×512` | Inversion | 0.156 ms | 1.043 ms | **0.011 ms** | 0.011 ms | **91.92x** | 13.76x |
| `512×512` | Brightness/Contrast | 0.501 ms | 0.507 ms | **0.023 ms** | 0.249 ms | **22.49x** | 22.24x |
| `512×512` | Gaussian | 0.233 ms | 0.268 ms | **0.057 ms** | 0.072 ms | **4.74x** | 4.11x |
| `512×512` | Sharpening | 0.341 ms | 0.383 ms | **0.083 ms** | 0.202 ms | **4.63x** | 4.12x |
| `512×512` | Sobel | 0.624 ms | 0.729 ms | **0.172 ms** | 0.149 ms | **4.25x** | 3.64x |
| `2048×2048` | Inversion | 1.179 ms | 7.476 ms | **0.183 ms** | 0.328 ms | **40.96x** | 6.46x |
| `2048×2048` | Brightness/Contrast | 3.461 ms | 6.239 ms | **0.364 ms** | 4.953 ms | **17.13x** | 9.50x |
| `2048×2048` | Gaussian | 4.232 ms | 4.776 ms | **0.998 ms** | 1.186 ms | **4.78x** | 4.24x |
| `2048×2048` | Sharpening | 5.443 ms | 3.973 ms | **1.008 ms** | 2.568 ms | **3.94x** | 5.40x |
| `2048×2048` | Sobel | 6.764 ms | 8.446 ms | **1.443 ms** | 2.250 ms | **5.85x** | 4.69x |
| `4096×4096` | Inversion | 5.273 ms | 28.054 ms | **2.937 ms** | 3.166 ms | **9.55x** | 1.80x |
| `4096×4096` | Brightness/Contrast | 15.618 ms | 28.368 ms | **2.643 ms** | 17.809 ms | **10.73x** | 5.91x |
| `4096×4096` | Gaussian | 18.706 ms | 21.650 ms | **4.338 ms** | 5.005 ms | **4.99x** | 4.31x |
| `4096×4096` | Sharpening | 20.029 ms | 17.066 ms | **4.587 ms** | 6.166 ms | **3.72x** | 4.37x |
| `4096×4096` | Sobel | 27.995 ms | 35.101 ms | **7.710 ms** | 6.469 ms | **4.55x** | 3.63x |

![Speedup per filter](benchmarks/speedup_per_filter.png)
![Execution time comparison](benchmarks/execution_time_comparison.png)
![Scalar vs SSE2 vs AVX2](benchmarks/avx2_vs_sse2_512.png)

---

## Deliverables & Visual Showcase

- **Final Project Report (with System Block Diagram & Flowchart)**: [docs/REPORT.md](docs/REPORT.md)
- **Live GDB Register Walkthrough (`invert_simd` & `sobel_simd`)**: [docs/GDB_WALKTHROUGH.md](docs/GDB_WALKTHROUGH.md)
- **One-Command Demo Script (Ubuntu / WSL2)**:
  ```bash
  chmod +x scripts/demo.sh && ./scripts/demo.sh
  ```

### Before & After Filter Outputs
![All Filters Showcase](docs/images/all_filters_grid.png)

- [Inversion](docs/images/compare_invert.png) | [Sobel Edge Detection](docs/images/compare_sobel.png) | [Gaussian Smoothing (Noisy)](docs/images/compare_gaussian.png) | [Sharpening](docs/images/compare_sharpen.png) | [Brightness / Contrast](docs/images/compare_brightness_contrast.png)

### `movdqa` vs `movdqu` Alignment Comparison (Ubuntu WSL2 `elf64`, 200 iters)

| Size | `movdqa` (16B aligned) | `movdqu` (16B aligned ptr) | `movdqu` (`+1` misaligned ptr) |
| :--- | :---: | :---: | :---: |
| `512×512` (L2-resident) | 0.0052 ms (50,064 MP/s) | 0.0051 ms (51,485 MP/s) | 0.0078 ms (33,573 MP/s) |
| `2048×2048` (4 MB stream) | 0.5761 ms (7,281 MP/s) | 0.9034 ms (4,643 MP/s) | 0.9426 ms (4,450 MP/s) |
