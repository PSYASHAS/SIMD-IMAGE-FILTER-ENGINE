# SIMD-Accelerated x86-64 Assembly Engine for Real-Time Image Filtering and Enhancement

**RV College of Engineering — Department of Computer Science and Engineering**  
**ADLD&CO | Experiential Learning Project**  
**Team:** P S Yashas (`1RV25CS118`) | Nishan Jain B (`1RV25CS114`) | Prakhyath L (`1RV25CS126`)  
**Domain:** Assembly Language Programming | **Platform:** x86-64 CPU (Ubuntu/WSL2 ELF64 & Windows x64)

---

## 1. Abstract

Digital images are widely used in communication, healthcare, security, automation, and multimedia applications, where visual quality can be degraded by noise, poor contrast, low brightness, and unclear edges. This project implements an x86-64 NASM assembly image-processing engine integrated with a C11 driver for binary PGM (`P5`) grayscale images. The engine supports five operations: **Pixel Inversion**, **Sobel Edge Detection**, **Gaussian Smoothing**, **Sharpening**, and **Brightness/Contrast Adjustment**.

For each filter, a plain C ground-truth reference, a scalar x86-64 assembly baseline, a 128-bit **SSE2** SIMD routine, and a runtime-detected 256-bit **AVX2** routine are implemented and verified byte-for-byte identical (`MaxDiff = 0`). Core computer-organization concepts—row-major effective-address calculation (`Base + y × Width + x`), pointer traversal, callee-saved register discipline, stack-frame management, loop unrolling, register reuse, and 16-byte memory alignment—are demonstrated and empirically benchmarked under identical test conditions.

---

## 2. Objectives

- Implement five image-filtering routines in x86-64 NASM assembly integrated with a C11 `P5` PGM I/O driver.
- Demonstrate memory addressing (`Base + y × Width + x`), pointer traversal, callee-saved register preservation (`rbx, rbp, r12–r15`), stack alignment, and loop control.
- Apply packed-byte and widened 16-bit **SSE2** (and **AVX2**) SIMD instructions with loop unrolling, register row reuse, and scalar border/tail loops.
- Compare Scalar C, Scalar ASM, SSE2 ASM, GCC Auto-Vectorized C, and AVX2 ASM for byte-exact correctness and measured execution speedup.

---

## 3. System Block Diagram

```mermaid
flowchart TD
    A["Input PGM Image (P5) / Image Metadata"] --> B["C Driver: Validate Header & Allocate 16B-Aligned src / dst Buffers"]
    B --> C["x86-64 Assembly Engine: Select Filter & Calculate Pixel Addresses"]
    C --> D["Scalar, SSE2 (128-bit), or AVX2 (256-bit) Processing (Pixel Ops / 3x3 Convolution)"]
    D --> E["Output Buffer: Processed Pixel Data"]
    E --> F["Write Output PGM Image & Report Execution Time / Speedup"]
```

---

## 4. Program Flowchart

```mermaid
flowchart TD
    S(["Start: Initialize Program & Validate Input"]) --> R["Read PGM (P5) Header (Skip # Comments, Validate maxval=255) & Load src Buffer"]
    R --> A["Allocate Separate 16B-Aligned dst Buffer & Select Filter / Mode"]
    A --> C["Call x86-64 Assembly Routine (src, dst, width, height)"]
    C --> L["Calculate Base + y*w + x; Process Scalar or SSE2/AVX2 Vector Blocks"]
    L --> B["Handle 1px Image Borders (Zero/Copy) & Scalar Vector Tails Safely"]
    B --> W["Write Processed Pixels to Output PGM File (output/*.pgm)"]
    W --> T["Display Completion Status, Verification Diff & Measured Execution Time"]
    T --> E(["End"])
```

---

## 5. Components & Toolchain

| Component / Tool | Role in Project |
| :--- | :--- |
| **x86-64 CPU / ALU** | Executes integer arithmetic, bitwise XOR, shifts (`shl`/`shr`), `cdq`/`idiv`, `cmov`, and effective-address math |
| **GPRs (`rax–r15`)** | Hold `src`/`dst` pointers, row pointers (`r8–r11`), loop counters, dimensions, and temporary values |
| **XMM / YMM Registers** | Process 16 bytes (SSE2 `pxor`, `paddusb`) / 8 widened words (`punpcklbw`) or 32 bytes / 16 words (AVX2) in parallel |
| **16B-Aligned Buffers** | Separate `src` and `dst` buffers allocated via `aligned_alloc(16, ...)` (`_aligned_malloc` on Windows) |
| **NASM & GCC** | Assemble `elf64` (Ubuntu/WSL2) and `win64` (Windows) object files and link with `-Wall -Wextra -Werror` |
| **GDB & ImageMagick/GIMP** | Inspect live GPR/XMM state in loops and visualize PGM inputs/outputs |

---

## 6. Filter Specifications & Optimizations

| Filter | Ground-Truth Definition & Border Policy | Key Assembly & SIMD Techniques |
| :--- | :--- | :--- |
| **1. Inversion** | `dst[i] = 255 - src[i]` | 4× unrolled (64 px/iter), runtime `movdqa`/`movdqu` dispatch, `pxor` `0xFF` + scalar tail |
| **2. Sobel Edge** | `gx = (-p00+p02)+2(p12-p10)+(-p20+p22)`, `gy = (p20+2p21+p22)-(p00+2p01+p02)`, `clamp(\|gx\|+\|gy\|,0,255)`; **zero border** | `movdqu` + `psrldq` cuts 12 loads → 3 loads per 8 px; `psubw`/`pmaxsw` (`vpabsw` in AVX2) + `packuswb` |
| **3. Gaussian** | `[1 2 1; 2 4 2; 1 2 1] >> 4`; **copy border** | 2× vertically unrolled + horizontal `psrldq` row reuse (16 out px from 4 loads); `psrlw 4` |
| **4. Sharpening** | `clamp(5*p11 - p01 - p10 - p12 - p21, 0, 255)`; **copy border** | 2× vertically unrolled + row register reuse, `pmullw` (`*5`), `packuswb` saturation |
| **5. Brightness / Contrast** | `clamp(((src[i]-128)*c)/100 + 128 + b, 0, 255)` | 4× unrolled `paddusb`/`psubusb` fast path (`c=100`); `punpcklbw`/`punpckhbw` + `pmulhw` exact `/100` + `packuswb` |

---

## 7. Visual Results (Before & After)

![All Filters Grid](images/all_filters_grid.png)

| Filter | Comparison |
| :--- | :--- |
| **Inversion** | ![Inversion Comparison](images/compare_invert.png) |
| **Sobel Edge Detection** | ![Sobel Comparison](images/compare_sobel.png) |
| **Gaussian Smoothing (Noisy 256×256)** | ![Gaussian Comparison](images/compare_gaussian.png) |
| **Sharpening** | ![Sharpening Comparison](images/compare_sharpen.png) |
| **Brightness / Contrast (`+20, 120%`)** | ![Brightness/Contrast Comparison](images/compare_brightness_contrast.png) |

---

## 8. Verification & Measured Performance (Ubuntu WSL2 `elf64`)

### Correctness Suite (`make test`)
- **9/9 core image suites** (`gradient_256x256`, `checkerboard_256x256`, `noisy_256x256`, `photo_real_512x512`, `odd_17x13`, `odd_15x11`, `odd_31x19`, `tiny_1x1`, `tiny_3x3`)
- **7 sub-3×3 rectangular shapes** (`1×2`, `2×1`, `2×2`, `1×17`, `17×1`, `2×19`, `19×2`)
- **100% byte-identical (`MaxDiff = 0`)** across Scalar C, Scalar ASM, SSE2 ASM, and AVX2 ASM
- Negative & robustness checks: `#`-commented headers with binary pixels (`#`, `\n`, ` `), invalid magic/maxval/truncation, `INT_MAX` overflow & 1 TB OOM returning `NULL`, misaligned (`+1`) buffers, and `NULL`/empty guards

### Multi-Size Median Benchmark (5 Warmups Discarded, 25 Timed Runs, `b=20, c=120%`)

| Size | Filter | Scalar C (`-O2 no-vec`) | Scalar ASM | SSE2 ASM | GCC AutoVec C (`-O3`) | Speedup vs Scalar ASM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `512×512` | Inversion | 0.156 ms | 1.043 ms | **0.011 ms** | 0.011 ms | **91.92x** |
| `512×512` | Brightness/Contrast | 0.501 ms | 0.507 ms | **0.023 ms** | 0.249 ms | **22.49x** |
| `512×512` | Gaussian | 0.233 ms | 0.268 ms | **0.057 ms** | 0.072 ms | **4.74x** |
| `512×512` | Sharpening | 0.341 ms | 0.383 ms | **0.083 ms** | 0.202 ms | **4.63x** |
| `512×512` | Sobel | 0.624 ms | 0.729 ms | **0.172 ms** | 0.149 ms | **4.25x** |
| `2048×2048` | Inversion | 1.179 ms | 7.476 ms | **0.183 ms** | 0.328 ms | **40.96x** |
| `2048×2048` | Brightness/Contrast | 3.461 ms | 6.239 ms | **0.364 ms** | 4.953 ms | **17.13x** |
| `2048×2048` | Gaussian | 4.232 ms | 4.776 ms | **0.998 ms** | 1.186 ms | **4.78x** |
| `2048×2048` | Sharpening | 5.443 ms | 3.973 ms | **1.008 ms** | 2.568 ms | **3.94x** |
| `2048×2048` | Sobel | 6.764 ms | 8.446 ms | **1.443 ms** | 2.250 ms | **5.85x** |
| `4096×4096` | Inversion | 5.273 ms | 28.054 ms | **2.937 ms** | 3.166 ms | **9.55x** |
| `4096×4096` | Brightness/Contrast | 15.618 ms | 28.368 ms | **2.643 ms** | 17.809 ms | **10.73x** |
| `4096×4096` | Gaussian | 18.706 ms | 21.650 ms | **4.338 ms** | 5.005 ms | **4.99x** |
| `4096×4096` | Sharpening | 20.029 ms | 17.066 ms | **4.587 ms** | 6.166 ms | **3.72x** |
| `4096×4096` | Sobel | 27.995 ms | 35.101 ms | **7.710 ms** | 6.469 ms | **4.55x** |

![Speedup per filter](../benchmarks/speedup_per_filter.png)
![Execution time comparison](../benchmarks/execution_time_comparison.png)

### Bonus: Scalar vs. SSE2 (128-bit) vs. AVX2 (256-bit) (`512×512`, 200 Iters, Ubuntu WSL2)

![Scalar vs SSE2 vs AVX2](../benchmarks/avx2_vs_sse2_512.png)

- **Alignment comparison (`--bench-align` on `2048×2048`)**: `movdqa` (`0.5761 ms`, `7,281 MP/s`) outperformed `movdqu` (`0.9034 ms` aligned ptr / `0.9426 ms` `+1` misaligned ptr) by ~**1.57x–1.64x** on streaming buffers larger than L2 cache.

---

## 9. Live Demo & Conclusion

Run the full automated demo script in Ubuntu / WSL2:
```bash
chmod +x scripts/demo.sh
./scripts/demo.sh
```

By implementing pixel and 3×3 convolution filters in x86-64 NASM assembly and optimizing them with SSE2/AVX2 vectorization, unrolling, register reuse, and 16-byte alignment, the engine achieves **3.7x–91.9x** speedups with SSE2 (and up to **18.0x** on Brightness/Contrast and **11.4x** on Gaussian with AVX2) while maintaining **100% byte-identical** accuracy against the C reference.
