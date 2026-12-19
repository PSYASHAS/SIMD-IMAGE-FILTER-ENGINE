#ifndef BENCH_H
#define BENCH_H

#include "filters.h"
#include "pgm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double elapsed_ms;
    double megapixels_per_sec;
} BenchResult;

/**
 * Return monotonic wall-clock timestamp in nanoseconds.
 */
uint64_t bench_now_ns(void);

/**
 * Benchmark a single filter execution (averaged over `iterations` runs,
 * after a warmup iteration when iterations > 1).
 */
BenchResult bench_run_filter(FilterType filter, ExecMode mode,
                             const PGMImage *src, PGMImage *dst,
                             int brightness, int contrast_pct,
                             int iterations);

/**
 * Run both scalar and SIMD variants on the same input and print timing + speedup.
 */
void bench_compare_filter(FilterType filter,
                          const PGMImage *src,
                          int brightness, int contrast_pct,
                          int iterations);

/**
 * Run and print a summary benchmark table across all 5 filters.
 */
void bench_all_filters(const PGMImage *src,
                       int brightness, int contrast_pct,
                       int iterations);

/**
 * Compare movdqa (aligned) vs movdqu (aligned buffer) vs movdqu (misaligned +1).
 */
void bench_compare_alignment(int width, int height, int iterations);

/**
 * Run Phase 7 multi-size benchmark (512^2, 2048^2, 4096^2) comparing:
 *   Scalar C (-O2 -fno-tree-vectorize), Scalar ASM, SSE2 SIMD ASM, and
 *   GCC Auto-Vec C (-O3), discarding warmup runs and reporting median ms.
 * Exports results to csv_path (if non-NULL). Returns 0 on success, -1 on error.
 */
int bench_phase7_suite(const char *base_pgm_path,
                       const char *csv_path,
                       int brightness, int contrast_pct,
                       int warmup_runs, int timed_runs);

/**
 * Run Phase 18 extended benchmark dashboard and export one unified CSV:
 *   - 5 modes (scalar, sse2, avx2, mimd, hybrid) x 5 filters x (512^2, 2048^2, 4096^2)
 *   - Thread scalability (1, 2, 4, 8, ..., cores) with ideal linear speedup & CPU util
 *   - Small-image MT crossover sweep (32^2 .. 1024^2, guard disabled during sweep)
 *   - Pipeline fused vs unfused timing & memory R/W passes
 *   - Phase 17 PSNR/SSIM before/after & implementation equivalence rows
 * Uses CLOCK_MONOTONIC for wall time and CLOCK_PROCESS_CPUTIME_ID for CPU time.
 */
int bench_phase18_suite(const char *base_pgm_path,
                        const char *csv_path,
                        int brightness, int contrast_pct,
                        int warmup_runs, int timed_runs);

#ifdef __cplusplus
}
#endif

#endif /* BENCH_H */
