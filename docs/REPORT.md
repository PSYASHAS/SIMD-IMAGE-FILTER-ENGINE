# SIMD-Accelerated Hybrid x86-64 Assembly Engine for Adaptive Image Filtering and Enhancement

**RV College of Engineering — Department of Computer Science and Engineering**  
**ADLD&CO | Experiential Learning Project**  
**Team:** P S Yashas (`1RV25CS118`) | Nishan Jain B (`1RV25CS114`) | Prakhyath L (`1RV25CS126`)  
**Domain:** Assembly Language Programming & Computer Organization | **Platform:** x86-64 CPU (Ubuntu/WSL2 ELF64 & Windows x64)

---

## 1. Abstract

Digital images are widely used in communication, healthcare, security, automation, and multimedia applications, where visual quality can be degraded by noise, poor contrast, low brightness, and blur. This project implements a **hybrid SIMD + MIMD x86-64 NASM assembly image-processing engine** integrated with a C11 driver for binary PGM (`P5`) grayscale images. The engine executes five established filters—**Pixel Inversion**, **Sobel Edge Detection**, **Gaussian Smoothing**, **Sharpening**, and **Brightness/Contrast Adjustment**—through an end-to-end adaptive architecture:

**`Image → Analyser → Decision Layer → Pipeline → Thread Splitter → Per-Thread SIMD → Merged Output`**

An image analyser measures brightness, contrast, noise, and sharpness using multithreaded SSE2/scalar kernels; a threshold-driven decision layer orders denoising before tone adjustment and sharpening (with a noise guard that prevents sharpening noisy images); a fusion planner collapses consecutive memory sweeps (e.g., `photo-enhance` from **8 → 2** full-image memory R/W passes); and a persistent POSIX pthread pool splits rows into cache-friendly bands where each thread dispatches the runtime-selected backend (**AVX2**, **SSE2**, or **Scalar ASM**) verified via `CPUID` + `OSXSAVE` + `XGETBV`. Every variant is checked byte-for-byte identical (`MaxDiff = 0`, `MSE = 0`, `PSNR = inf dB`, `SSIM = 1.0000`) against the plain C reference and audited race-free with ThreadSanitizer.

> **Contribution Scope:** This project's contribution is **systems and performance engineering plus an adaptive orchestration layer built on well-established image-processing algorithms** (standard 3×3 Sobel, Gaussian, Laplacian/sharpen kernels, linear tone scaling, MSE/PSNR, and SSIM)—**not** new image-processing algorithms.

---

## 2. Objectives

- Implement five established filters in x86-64 NASM assembly with row-range `[y_start, y_end)` System V/Win64 ABI signatures integrated with a strict C11 `P5` PGM driver.
- Demonstrate core computer-organization concepts: row-major addressing (`Base + y × Width + x`), callee-saved register discipline (`rbx, rbp, r12–r15`), stack alignment, loop unrolling, register row reuse, and 16-byte memory alignment (`aligned_alloc(16, ...)`).
- Perform runtime CPU feature detection (`CPUID`, `OSXSAVE`, `XGETBV` for YMM state) to dispatch **AVX2** (256-bit), **SSE2** (128-bit), or **Scalar ASM** via a function-pointer table with `vzeroupper` transition hygiene.
- Combine **data parallelism (SIMD)** with **task parallelism (MIMD)** using a persistent POSIX pthread pool (`-pthread`) with 64-byte cache-line-isolated worker descriptors, 4-row-aligned bands, and a small-image guard.
- Build a **fused filter pipeline** (pointwise LUT fusion, register-fused `Gaussian + B/C`, and 3-row rolling L1 `Gaussian + PW + Sharpen`) that reduces full-image DRAM read/write passes.
- Implement a **SIMD/MT image analyser** (`mean`, `contrast`, `noise`, `sharpness`) and an **adaptive decision layer** (`--auto`) that selects and orders enhancement stages automatically.
- Evaluate correctness, **ThreadSanitizer** race freedom, **PSNR/SSIM** quality, and **Phase 18** multi-size/scalability/crossover/CPU-utilization benchmarks against realistic memory-bandwidth limits.

---

## 3. System Block Diagram

```mermaid
flowchart LR
    IMG["Input Image (PGM P5)"] --> ANA["Analyser (SIMD + MT: mean, contrast, noise, sharpness)"]
    ANA --> DEC["Decision Layer (Rules + Noise Guard + Param Tuning)"]
    DEC --> PIPE["Pipeline & Fusion Planner (LUT / Gauss+BC / Rolling Window)"]
    PIPE --> SPLIT["Thread Splitter (Persistent Pthread Pool, 4-Row Aligned Bands)"]
    SPLIT --> SIMD["Per-Thread SIMD (CPUID/XGETBV Dispatch: AVX2 / SSE2 / Scalar ASM)"]
    SIMD --> OUT["Merged Output (Disjoint dst Rows -> output/*.pgm + Metrics)"]
```

---

## 4. Hybrid Parallelism Diagram (MIMD Threads × AVX2 SIMD)

Each thread owns a disjoint horizontal output band `[y_start, y_end)` of `dst` while reading read-only halo rows `[y_start - 1, y_end]` from `src` (zero halo copying, zero false sharing via `_Alignas(64)` worker slots). Within each band, every thread executes 256-bit **AVX2 (`YMM0–YMM15`)** vector kernels on 32 pixels (or 16 widened 16-bit words) per iteration, handling 1-pixel borders and vector tails with scalar code and exiting with `vzeroupper`.

```mermaid
flowchart TD
    SRC["Read-Only Input Image (src, 16B Aligned)"] --> POOL["Main Thread + Persistent Pthread Pool (-pthread)"]
    POOL --> T0["Thread 0: Rows 0..y1-1 | AVX2 YMM (32 B/iter) + Tail"]
    POOL --> T1["Thread 1: Rows y1..y2-1 | Halo y1-1, y2 | AVX2 YMM (32 B/iter) + Tail"]
    POOL --> T2["Thread 2: Rows y2..y3-1 | Halo y2-1, y3 | AVX2 YMM (32 B/iter) + Tail"]
    POOL --> TN["Thread T-1: Rows y(T-1)..h-1 | AVX2 YMM (32 B/iter) + Tail"]
    T0 --> DST["Disjoint dst Writes -> Barrier Sync (pthread_cond_wait) -> vzeroupper -> Merged Output"]
    T1 --> DST
    T2 --> DST
    TN --> DST
```

---

## 5. Program Flowchart (`--auto` & Pipeline Execution)

```mermaid
flowchart TD
    S(["Start: Initialize CPU Dispatch & Validate Input"]) --> R["Load PGM (P5), Skip # Comments, Validate maxval=255"]
    R --> A["Allocate 16B-Aligned src, dst & ping-pong tmp Buffers"]
    A --> M{"Mode?"}
    M -->|"--auto"| AN["Analyze Image (psadbw mean, variance, L4 noise & sharpness)"]
    AN --> DR["Decision Layer: Denoise -> Tone -> Sharpen (Never sharpen noisy)"]
    DR --> PL["Build Fused Pipeline Plan (or Passthrough if Clean)"]
    M -->|"--pipeline / single"| PL
    PL --> G{"pixels >= guard and T > 1?"}
    G -->|"Yes"| MT["Split Rows into 4-Row Aligned Bands Across Persistent Pthreads"]
    G -->|"No"| ST["Single-Threaded Execution (Avoid Wakeup Overhead)"]
    MT --> K["Execute Dispatched AVX2 / SSE2 / Scalar ASM Kernel on Each Band"]
    ST --> K
    K --> W["Write Output PGM & Report Time, Passes, PSNR/SSIM"]
    W --> E(["End"])
```

---

## 6. Components & Toolchain

| Component / Tool | Role in Project |
| :--- | :--- |
| **x86-64 CPU / ALU** | Scalar address math (`Base + y*w + x`), pointer traversal, bit shifts, and fallback tails |
| **GPRs (`rax–r15`)** | Band arguments (`rdi, rsi, edx, ecx, r8d, r9d` + stack args), row pointers, loop bounds |
| **XMM / YMM Registers** | 128-bit SSE2 (16 B / 8 words) and 256-bit AVX2 (32 B / 16 words) data-parallel execution |
| **POSIX Threads (`-pthread`)** | Persistent worker pool with `_Alignas(64)` slots, band-splitting barrier, zero per-call spawn |
| **NASM & GCC (`-std=c11`)** | Assemble `elf64`/`win64` kernels, compile C driver with `-Wall -Wextra -Werror`, isolate TSan in `build_tsan/` |
| **Python / Matplotlib** | Generates benchmark dashboard charts and before/after visual comparisons |

---

## 7. Filter Specifications & Optimizations

| Filter | Ground-Truth Definition & Border Policy | Key Assembly & SIMD Techniques |
| :--- | :--- | :--- |
| **1. Inversion** | `dst[i] = 255 - src[i]` | 4× unrolled (64 px/iter), runtime `movdqa`/`movdqu` dispatch, `pxor`/`vpxor` `0xFF` + scalar tail |
| **2. Sobel Edge** | `clamp(\|gx\|+\|gy\|,0,255)`; **zero border** | `movdqu` + `psrldq` load reuse, `pmaxsw` (`vpabsw` in AVX2) + `packuswb` |
| **3. Gaussian** | `[1 2 1; 2 4 2; 1 2 1] >> 4`; **copy border** | 2× vertically unrolled + row register reuse; `psrlw 4` |
| **4. Sharpening** | `clamp(5*p11 - p01 - p10 - p12 - p21, 0, 255)`; **copy border** | 2× vertically unrolled + row register reuse, `pmullw`, `packuswb` |
| **5. Brightness / Contrast** | `clamp(((src[i]-128)*c)/100 + 128 + b, 0, 255)` | 4× unrolled `paddusb`/`psubusb` fast path (`c=100`); widened `pmulhw` exact `/100` path |

---

## 8. Visual Results: Individual Filters & Auto-Enhance Cases

### Individual Filter Outputs (Before & After)
![All Filters Grid](images/all_filters_grid.png)

### Auto-Enhance Cases (`--auto` on `photo_real_512x512.pgm` Degraded Variants)

All seven test cases were generated identically to `quality_run_suite()` and processed directly through the compiled `./simd_filter --auto` engine (12T AVX2, fused MT execution):

![Auto-Enhance All Cases Grid](images/auto_enhance_grid.png)

| Test Case | PSNR (Pre) | PSNR (After) | Delta | SSIM (Pre) | SSIM (After) | dSSIM | Triggered First Stage | Comparison |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| Clean (original) | inf dB | inf dB | 0.00 dB | 1.0000 | 1.0000 | +0.0000 | `passthrough` | ![Clean](images/auto_clean.png) |
| Dark (`-65`) | 14.51 dB | 15.12 dB | +0.61 dB | 0.4315 | 0.6663 | +0.2349 | `brightness` (+80) | ![Dark](images/auto_dark.png) |
| Bright (`+90`) | 9.38 dB | 14.17 dB | +4.79 dB | 0.5852 | 0.6938 | +0.1086 | `brightness` (-38) | ![Bright](images/auto_bright.png) |
| LowContrast (`45%`) | 10.45 dB | 11.49 dB | +1.04 dB | 0.5551 | 0.5014 | -0.0537 | `contrast` (mean-preserving pivot → `sharpen`) | ![Low Contrast](images/auto_lowcontrast.png) |
| Blurred (Gauss) | 30.94 dB | 31.33 dB | +0.40 dB | 0.9261 | 0.9407 | +0.0146 | `sharpen` | ![Blurred](images/auto_blurred.png) |
| Noisy (`±28`) | 24.26 dB | 28.51 dB | +4.25 dB | 0.4779 | 0.7445 | +0.2666 | `noise_reduction(gauss)` | ![Noisy](images/auto_noisy.png) |
| Noisy+Dark (`±35, -65`) | 14.18 dB | 14.93 dB | +0.75 dB | 0.2370 | 0.5371 | +0.3002 | `noise_reduction(gauss)` → `brightness` (`fused_reg`) | ![Noisy+Dark](images/auto_noisy_dark.png) |

*Note on `LowContrast (45%)`:* Switching from a hardcoded `128` contrast pivot to a **mean-preserving contrast pivot** (`b_pivot = round((128 - pivot) * (c - 100) / 100)`) flipped PSNR from **`9.90 dB (-0.55 dB)` to `11.49 dB (+1.04 dB)`** (**+1.59 dB gain**) and lifted SSIM from **`0.4762` to `0.5014`**, with zero extra memory passes. Because the original clean photo was dark (`mean = 81.39`) while synthetic degradation shifted the mean to `146.55`, SSIM still trails the un-degraded input slightly (`-0.0537`), though every single degraded test case now gains PSNR after `--auto`.

---

## 9. Verification & Extended Benchmark Dashboard (Phase 18)

### Correctness & Race-Freedom (`make test`)
- **9/9 core image suites** + **7 sub-3×3 shapes** + **odd-width tails** + **row-band split checks** (Phases 10–19)
- **Exact equivalence (`MaxDiff = 0`, `MSE = 0.000`, `PSNR = inf dB`, `SSIM = 1.0000`)** across Scalar C, Scalar ASM, SSE2, AVX2, MIMD, Hybrid, and Unfused vs Fused (`photo-enhance`)
- **Error-handling checks**: invalid `--threads` (`0`, `999`, `abc`), invalid `--pipeline` (`badstage`, `"gauss,"`, `""`), tiny images (`h < threads`), malformed PGMs, and OOM guards
- **Isolated ThreadSanitizer (`build_tsan/test_runner_tsan`)**: **0 data races**, **0 warnings** (`-Wall -Wextra -Werror`)

### Phase 18 Extended Benchmark Dashboard
Unified dataset: [`benchmarks/phase18_extended.csv`](../benchmarks/phase18_extended.csv) (194 rows, 5 warm-ups + **25 timed runs**, median reported, `-O2` build, 12 logical cores, AVX2 enabled, governor `unavailable(virtualized/WSL2)`).

![Modes and Speedup](../benchmarks/phase18_modes_speedup.png)
![Throughput](../benchmarks/phase18_throughput.png)
![Thread Scalability and CPU Utilization](../benchmarks/phase18_scalability.png)
![Small-Image Crossover](../benchmarks/phase18_crossover.png)
![Pipeline Fusion and Quality](../benchmarks/phase18_pipeline_quality.png)

### Key Measured Takeaways
1. **Five-Mode Execution & Throughput (`MaxDiff = 0`)**:
   - **Cache-resident (`512×512`)**: Single-threaded AVX2 dominates because pthread wake/join overhead (~0.25–0.6 ms in WSL2) exceeds kernel runtime. Peak throughput: **41,577.2 MP/s** (`0.006 ms`, **144.51x** vs Scalar ASM) on Inversion and **5,345.1 MP/s** (`0.049 ms`, **9.66x**) on Sobel.
   - **DRAM-bound (`4096×4096`, 16.78 MP)**: Hybrid (12T AVX2) achieves **9.62x** on Sobel (`43.509 → 4.522 ms`, **3,710.0 MP/s**), **7.57x** on Inversion, **6.72x** on Brightness/Contrast, **5.17x** on Gaussian, and **3.54x** on Sharpening.
2. **Thread Scalability & Memory-Bandwidth Flattening (`4096×4096`)**:
   - Speedup vs 1T AVX2 **flattens well below the ideal linear curve** because pixel and 3×3 stencil filters have low arithmetic intensity and saturate shared **DRAM memory bandwidth**: `Sobel 1.00x → 1.10x → 1.09x → 1.60x → 2.00x`, `Inversion 1.49x`, `Gaussian 1.37x`, `B/C` & `Sharpening 1.05x` at 12T.
   - Process CPU utilization (`CLOCK_PROCESS_CPUTIME_ID / CLOCK_MONOTONIC`) climbs to **544%–690%** (of 1200% theoretical), confirming active multi-core execution stalling on memory traffic and barrier overhead.
3. **Small-Image Crossover & Guard Update**: With the guard disabled during the sweep, 1T AVX2 beats 12T Hybrid up to **`1024×1024` (1,048,576 px)** (`Sobel`: `0.3058 ms` 1T vs `0.3105 ms` 12T = **`0.98x`**). Accordingly, `MT_DEFAULT_THRESHOLD` in `include/mt.h` was updated from the initial `256×256` (`65,536 px`) placeholder to the measured **`1024×1024` (`1,048,576 px`)** crossover so smaller images avoid pthread wake/join overhead.
4. **Pipeline Fusion (`MaxDiff = 0`)**:
   - `photo-enhance` cuts full-image memory R/W passes from **8 → 2 (4× reduction)**: **2.72x** faster at `512²` (`1.088 → 0.400 ms`), **1.32x** at `2048²`, **2.36x** at `4096²` (`20.013 → 8.488 ms`).
   - `gauss+bc` cuts passes from **4 → 2 (2× reduction)**: **1.71x** at `512²`, **1.45x** at `2048²`, **1.62x** at `4096²`.

### Phase 7 Reference Comparison (SSE2 vs Scalar C / Scalar ASM / GCC AutoVec C)
![Speedup per filter](../benchmarks/speedup_per_filter.png)
![Execution time comparison](../benchmarks/execution_time_comparison.png)
![Scalar vs SSE2 vs AVX2](../benchmarks/avx2_vs_sse2_512.png)

- **Alignment (`--bench-align`, `2048×2048`)**: `movdqa` (`0.5761 ms`, `7,281 MP/s`) outperformed `movdqu` (`0.9034 ms` aligned ptr / `0.9426 ms` `+1` misaligned ptr) by **1.57x–1.64x**.

---

## 10. Live Demo Script

Run the updated Phase 20 demo in Ubuntu / WSL2:
```bash
chmod +x scripts/demo.sh
./scripts/demo.sh
```
The script builds the release binary, executes `--auto` on a **dark image** (`tests/images/demo_dark_512x512.pgm`) and a **noisy image** (`tests/images/demo_noisy_512x512.pgm`) printing the measured metrics and adaptive decisions, runs a fused vs unfused `photo-enhance` comparison, and displays the path to (and opens, when a GUI viewer is available) the **scalability chart** (`benchmarks/phase18_scalability.png`).

---

## 11. Conclusion

This project demonstrates how **hybrid x86-64 performance engineering**—combining row-major assembly addressing, 128-bit SSE2 / 256-bit AVX2 vectorization, runtime `CPUID`/`XGETBV` dispatch, persistent POSIX thread parallelism, and pipeline fusion—can accelerate established image-processing algorithms by an order of magnitude on single-threaded kernels and cut multi-stage DRAM traffic by **4×**, while an adaptive analysis/decision layer automates enhancement safely without sharpening noisy inputs. All claims are backed by reproducible `make test` (including ThreadSanitizer), PSNR/SSIM equivalence (`inf dB` / `1.0000`), and the unified Phase 18 benchmark CSV and charts.
