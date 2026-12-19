#include "quality.h"
#include "adaptive.h"
#include "filters.h"
#include "mt.h"
#include "pipeline.h"
#include "ref_filters.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Standard SSIM stabilization constants for 8-bit dynamic range L = 255 */
static const double kSsimC1 = 6.5025;   /* (0.01 * 255)^2 */
static const double kSsimC2 = 58.5225;  /* (0.03 * 255)^2 */

static int validate_pair(const PGMImage *ref, const PGMImage *test) {
    if (!ref || !test || !ref->data || !test->data) {
        return 0;
    }
    if (ref->width <= 0 || ref->height <= 0) {
        return 0;
    }
    if (ref->width != test->width || ref->height != test->height) {
        return 0;
    }
    return 1;
}

static double ssim_from_sums(uint64_t sx, uint64_t sy,
                             uint64_t sx2, uint64_t sy2, uint64_t sxy,
                             double count) {
    double ux = (double)sx / count;
    double uy = (double)sy / count;
    double vx = ((double)sx2 / count) - ux * ux;
    double vy = ((double)sy2 / count) - uy * uy;
    double cov = ((double)sxy / count) - ux * uy;
    if (vx < 0.0) vx = 0.0;
    if (vy < 0.0) vy = 0.0;

    double num = (2.0 * ux * uy + kSsimC1) * (2.0 * cov + kSsimC2);
    double den = (ux * ux + uy * uy + kSsimC1) * (vx + vy + kSsimC2);
    if (den <= 0.0) {
        return 1.0;
    }
    return num / den;
}

double quality_mse(const PGMImage *ref, const PGMImage *test) {
    if (!validate_pair(ref, test)) {
        return -1.0;
    }
    size_t n = (size_t)ref->width * (size_t)ref->height;
    uint64_t sum_sq = 0;
    for (size_t i = 0; i < n; i++) {
        int d = (int)ref->data[i] - (int)test->data[i];
        sum_sq += (uint64_t)(d * d);
    }
    return (double)sum_sq / (double)n;
}

double quality_psnr(const PGMImage *ref, const PGMImage *test) {
    double mse = quality_mse(ref, test);
    if (mse < 0.0) {
        return -1.0;
    }
    if (mse == 0.0) {
        return INFINITY;
    }
    return 10.0 * log10((255.0 * 255.0) / mse);
}

double quality_ssim_global(const PGMImage *ref, const PGMImage *test) {
    if (!validate_pair(ref, test)) {
        return -1.0;
    }
    size_t n = (size_t)ref->width * (size_t)ref->height;
    uint64_t sx = 0, sy = 0, sx2 = 0, sy2 = 0, sxy = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t x = (uint64_t)ref->data[i];
        uint64_t y = (uint64_t)test->data[i];
        sx  += x;
        sy  += y;
        sx2 += x * x;
        sy2 += y * y;
        sxy += x * y;
    }
    return ssim_from_sums(sx, sy, sx2, sy2, sxy, (double)n);
}

double quality_ssim_8x8(const PGMImage *ref, const PGMImage *test) {
    if (!validate_pair(ref, test)) {
        return -1.0;
    }
    int w = ref->width;
    int h = ref->height;
    if (w < 8 || h < 8) {
        return quality_ssim_global(ref, test);
    }

    size_t stride = (size_t)w;
    double ssim_sum = 0.0;
    size_t blocks = 0;

    for (int by = 0; by + 8 <= h; by += 8) {
        for (int bx = 0; bx + 8 <= w; bx += 8) {
            uint64_t sx = 0, sy = 0, sx2 = 0, sy2 = 0, sxy = 0;
            for (int dy = 0; dy < 8; dy++) {
                size_t row_off = (size_t)(by + dy) * stride + (size_t)bx;
                const uint8_t *rx = ref->data + row_off;
                const uint8_t *ry = test->data + row_off;
                for (int dx = 0; dx < 8; dx++) {
                    uint64_t x = (uint64_t)rx[dx];
                    uint64_t y = (uint64_t)ry[dx];
                    sx  += x;
                    sy  += y;
                    sx2 += x * x;
                    sy2 += y * y;
                    sxy += x * y;
                }
            }
            ssim_sum += ssim_from_sums(sx, sy, sx2, sy2, sxy, 64.0);
            blocks++;
        }
    }

    return (blocks > 0) ? (ssim_sum / (double)blocks) : quality_ssim_global(ref, test);
}

int quality_compare(const PGMImage *ref, const PGMImage *test, QualityMetrics *out) {
    if (!out || !validate_pair(ref, test)) {
        return -1;
    }
    double mse = quality_mse(ref, test);
    out->mse = mse;
    out->is_identical = (mse == 0.0);
    out->psnr_db = (mse == 0.0) ? INFINITY : (10.0 * log10((255.0 * 255.0) / mse));
    out->ssim = (mse == 0.0) ? 1.0 : quality_ssim_8x8(ref, test);
    return 0;
}

static void fmt_psnr(double psnr_db, char *buf, size_t cap) {
    if (isinf(psnr_db)) {
        snprintf(buf, cap, "inf dB");
    } else {
        snprintf(buf, cap, "%.2f dB", psnr_db);
    }
}

void quality_print_metrics(const char *label, const QualityMetrics *m) {
    if (!m) {
        return;
    }
    char psnr_buf[32];
    fmt_psnr(m->psnr_db, psnr_buf, sizeof(psnr_buf));
    printf("  %-24s | MSE = %8.3f | PSNR = %9s | SSIM = %.4f%s\n",
           label ? label : "Compare", m->mse, psnr_buf, m->ssim,
           m->is_identical ? " (exact)" : "");
}

static void add_det_noise(const PGMImage *src, PGMImage *dst, int amp) {
    int w = src->width, h = src->height;
    int mod = 2 * amp + 1;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint32_t hval = (uint32_t)(x * 73856093u) ^ (uint32_t)(y * 19349663u);
            hval ^= (hval >> 13);
            hval *= 1274126177u;
            hval ^= (hval >> 16);
            int n = (int)(hval % (uint32_t)mod) - amp;
            size_t idx = (size_t)y * (size_t)w + (size_t)x;
            int v = (int)src->data[idx] + n;
            if (v < 0) v = 0;
            else if (v > 255) v = 255;
            dst->data[idx] = (uint8_t)v;
        }
    }
}

static int run_quality_case(const char *name, const PGMImage *clean,
                            const PGMImage *degraded, int nthreads,
                            FILE *csv, int quiet) {
    PGMImage *enhanced = pgm_create(clean->width, clean->height, 255);
    if (!enhanced) {
        return -1;
    }

    QualityMetrics before, after;
    AdaptiveDecision dec;
    quality_compare(clean, degraded, &before);
    adaptive_run(degraded, enhanced, nthreads, 1, &dec, NULL);
    quality_compare(clean, enhanced, &after);

    const char *stage = (dec.pipeline.count == 0) ? "passthrough" : dec.pipeline.stages[0].label;

    if (!quiet) {
        char b_psnr[24], a_psnr[24], d_psnr[24];
        fmt_psnr(before.psnr_db, b_psnr, sizeof(b_psnr));
        fmt_psnr(after.psnr_db, a_psnr, sizeof(a_psnr));
        if (isinf(before.psnr_db) && isinf(after.psnr_db)) {
            snprintf(d_psnr, sizeof(d_psnr), "0.00 dB");
        } else if (isinf(after.psnr_db)) {
            snprintf(d_psnr, sizeof(d_psnr), "+inf");
        } else {
            snprintf(d_psnr, sizeof(d_psnr), "%+.2f dB", after.psnr_db - before.psnr_db);
        }

        printf("%-18s | %9s | %9s | %8s | %6.4f | %6.4f | %+6.4f | %s\n",
               name, b_psnr, a_psnr, d_psnr,
               before.ssim, after.ssim, after.ssim - before.ssim, stage);
    }

    if (csv) {
        size_t px = (size_t)clean->width * (size_t)clean->height;
        fprintf(csv, "quality,%dx%d,%d,%d,%zu,%s,auto,%d,,,,,,,,,",
                clean->width, clean->height, clean->width, clean->height, px,
                name, nthreads);
        if (isinf(before.psnr_db)) fprintf(csv, "inf,");
        else fprintf(csv, "%.4f,", before.psnr_db);
        if (isinf(after.psnr_db)) fprintf(csv, "inf,");
        else fprintf(csv, "%.4f,", after.psnr_db);
        fprintf(csv, "%.4f,%.4f,0,%s\n", before.ssim, after.ssim, stage);
    }

    pgm_free(enhanced);
    return 0;
}

static void write_equiv_row(FILE *csv, int w, int h, const char *label,
                            const QualityMetrics *qm) {
    if (!csv || !qm) {
        return;
    }
    size_t px = (size_t)w * (size_t)h;
    fprintf(csv, "equivalence,%dx%d,%d,%d,%zu,%s,compare,1,,,,,,,,,",
            w, h, w, h, px, label);
    if (isinf(qm->psnr_db)) fprintf(csv, "inf,inf,");
    else fprintf(csv, "%.4f,%.4f,", qm->psnr_db, qm->psnr_db);
    fprintf(csv, "%.4f,%.4f,%d,mse=%.3f\n",
            qm->ssim, qm->ssim, qm->is_identical ? 0 : 1, qm->mse);
}

static int run_quality_suite_impl(const char *clean_path, int nthreads,
                                  FILE *csv, int quiet) {
    const char *path = clean_path ? clean_path : "tests/images/photo_real_512x512.pgm";
    PGMImage *clean = pgm_load(path);
    if (!clean) {
        return -1;
    }
    int w = clean->width, h = clean->height;
    int nt = (nthreads > 0) ? nthreads : mt_get_default_threads();

    PGMImage *deg = pgm_create(w, h, 255);
    PGMImage *tmp = pgm_create(w, h, 255);
    PGMImage *out_s = pgm_create(w, h, 255);
    PGMImage *out_v = pgm_create(w, h, 255);
    if (!deg || !tmp || !out_s || !out_v) {
        pgm_free(clean);
        pgm_free(deg);
        pgm_free(tmp);
        pgm_free(out_s);
        pgm_free(out_v);
        return -1;
    }

    if (!quiet) {
        printf("=== Phase 17 Quality Table: Before vs After --auto (%s, %dx%d, %dT) ===\n",
               path, w, h, nt);
        printf("%-18s | %9s | %9s | %8s | %6s | %6s | %7s | %s\n",
               "Test Case", "PSNR(Pre)", "PSNR(Aft)", "Delta", "SSIM-P", "SSIM-A", "dSSIM", "First Stage");
        printf("-------------------+-----------+-----------+----------+--------+--------+---------+-----------------------\n");
    }

    /* 1. Clean (unmodified) */
    run_quality_case("Clean (original)", clean, clean, nt, csv, quiet);

    /* 2. Dark (-65, unclipped midtones) */
    ref_bc(clean->data, deg->data, w, h, 0, h, -65, 100);
    run_quality_case("Dark (-65)", clean, deg, nt, csv, quiet);

    /* 3. Bright (+90, pushes mean above ADAPTIVE_BRIGHT_MEAN_THRESH=162) */
    ref_bc(clean->data, deg->data, w, h, 0, h, +90, 100);
    run_quality_case("Bright (+90)", clean, deg, nt, csv, quiet);

    /* 4. Low contrast (+40, 45%) */
    ref_bc(clean->data, deg->data, w, h, 0, h, +40, 45);
    run_quality_case("LowContrast (45%)", clean, deg, nt, csv, quiet);

    /* 5. Blurred (Gaussian) */
    ref_gauss(clean->data, deg->data, w, h, 0, h);
    run_quality_case("Blurred (Gauss)", clean, deg, nt, csv, quiet);

    /* 6. Noisy (+/- 28 deterministic noise) */
    add_det_noise(clean, deg, 28);
    run_quality_case("Noisy (+/-28)", clean, deg, nt, csv, quiet);

    /* 7. Noisy (+/-35) + Dark (-65) */
    add_det_noise(clean, tmp, 35);
    ref_bc(tmp->data, deg->data, w, h, 0, h, -65, 100);
    run_quality_case("Noisy+Dark", clean, deg, nt, csv, quiet);

    /* Part 2: PSNR/SSIM equivalence across Scalar, SSE2, AVX2, and Fused vs Unfused */
    if (!quiet) {
        printf("\n=== Implementation Equivalence Check (PSNR / SSIM) ===\n");
    }
    QualityMetrics qm;
    SimdTier saved = g_filter_dispatch.is_forced ? g_filter_dispatch.active_tier : SIMD_TIER_AUTO;

    sobel_scalar(clean->data, out_s->data, w, h, 0, h);
    sobel_simd(clean->data, out_v->data, w, h, 0, h);
    quality_compare(out_s, out_v, &qm);
    if (!quiet) quality_print_metrics("Sobel Scalar vs SSE2", &qm);
    write_equiv_row(csv, w, h, "Sobel Scalar vs SSE2", &qm);

    if (cpu_supports_avx2()) {
        sobel_avx2(clean->data, out_v->data, w, h, 0, h);
        quality_compare(out_s, out_v, &qm);
        if (!quiet) quality_print_metrics("Sobel Scalar vs AVX2", &qm);
        write_equiv_row(csv, w, h, "Sobel Scalar vs AVX2", &qm);
    }

    FilterPipeline pe;
    pipeline_init_photo_enhance(&pe, 15, 120);
    filter_dispatch_init(saved);
    pipeline_execute_mode(&pe, clean->data, out_s->data, tmp->data, w, h, nt, 0, NULL);
    pipeline_execute_mode(&pe, clean->data, out_v->data, tmp->data, w, h, nt, 1, NULL);
    quality_compare(out_s, out_v, &qm);
    if (!quiet) quality_print_metrics("Unfused vs Fused (PE)", &qm);
    write_equiv_row(csv, w, h, "Unfused vs Fused (PE)", &qm);

    filter_dispatch_init(saved);
    pgm_free(clean);
    pgm_free(deg);
    pgm_free(tmp);
    pgm_free(out_s);
    pgm_free(out_v);
    return 0;
}

int quality_run_suite(const char *clean_path, int nthreads) {
    return run_quality_suite_impl(clean_path, nthreads, NULL, 0);
}

int quality_write_phase18_rows(const char *clean_path, int nthreads, FILE *csv) {
    return run_quality_suite_impl(clean_path, nthreads, csv, 1);
}
