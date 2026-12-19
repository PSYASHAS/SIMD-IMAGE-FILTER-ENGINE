#ifndef QUALITY_H
#define QUALITY_H

#include "pgm.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double mse;         /* Mean Squared Error [0..65025] */
    double psnr_db;     /* Peak Signal-to-Noise Ratio in dB (INFINITY if identical) */
    double ssim;        /* Structural Similarity Index in [-1, 1] (1.0 if identical) */
    int is_identical;   /* 1 iff mse == 0.0 (byte-identical) */
} QualityMetrics;

/* Compute MSE, PSNR (dB), and 8x8 block SSIM (global fallback if w < 8 || h < 8).
 * Returns 0 on success, -1 on NULL or dimension mismatch. */
int quality_compare(const PGMImage *ref, const PGMImage *test, QualityMetrics *out);

/* Individual metric helpers (return -1.0 on error; PSNR returns INFINITY if MSE==0). */
double quality_mse(const PGMImage *ref, const PGMImage *test);
double quality_psnr(const PGMImage *ref, const PGMImage *test);
double quality_ssim_8x8(const PGMImage *ref, const PGMImage *test);
double quality_ssim_global(const PGMImage *ref, const PGMImage *test);

/* Print formatted single-pair comparison. */
void quality_print_metrics(const char *label, const QualityMetrics *m);

/* Run full Phase 17 quality table on degraded variants of `clean_path`
 * (dark, bright, low-contrast, blurred, noisy, noisy+dark, clean) showing
 * Before vs After --auto PSNR & SSIM, plus Scalar/SIMD/AVX2/Fused equivalence. */
int quality_run_suite(const char *clean_path, int nthreads);

/* Append Phase 17 quality & equivalence rows in Phase 18 unified CSV format. */
int quality_write_phase18_rows(const char *clean_path, int nthreads, FILE *csv);

#ifdef __cplusplus
}
#endif

#endif /* QUALITY_H */
