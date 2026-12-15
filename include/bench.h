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

#ifdef __cplusplus
}
#endif

#endif /* BENCH_H */
