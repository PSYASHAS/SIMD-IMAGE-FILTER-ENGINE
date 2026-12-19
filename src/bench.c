#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "bench.h"
#include "c_autovec.h"
#include "mt.h"
#include "ref_filters.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

uint64_t bench_now_ns(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    /* Split into quotient + remainder to prevent 64-bit overflow on uptime > ~30 min */
    uint64_t f = (uint64_t)freq.QuadPart;
    uint64_t c = (uint64_t)counter.QuadPart;
    uint64_t q = c / f;
    uint64_t r = c % f;
    return q * 1000000000ULL + (r * 1000000000ULL) / f;
}
#else
#include <time.h>

uint64_t bench_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

typedef enum {
    IMPL_SCALAR_C = 0,
    IMPL_SCALAR_ASM = 1,
    IMPL_SIMD_ASM = 2,
    IMPL_AUTOVEC_C = 3,
    IMPL_AVX2_ASM = 4,
    IMPL_DISPATCH = 5,
    IMPL_MT_DISPATCH = 6
} ImplKind;

static void dispatch_impl(FilterType filter, ImplKind impl,
                          const uint8_t *src, uint8_t *dst,
                          int width, int height,
                          int brightness, int contrast_pct) {
    if (impl == IMPL_MT_DISPATCH) {
        run_filter_mt_ex(filter, src, dst, width, height,
                         brightness, contrast_pct, mt_get_default_threads());
        return;
    }
    if (impl == IMPL_DISPATCH) {
        filter_dispatch_apply(filter, src, dst, width, height, 0, height,
                              brightness, contrast_pct);
        return;
    }
    if (impl == IMPL_AVX2_ASM && !cpu_supports_avx2()) {
        impl = IMPL_SIMD_ASM;
    }
    switch (filter) {
        case FILTER_INVERT:
            if (impl == IMPL_SCALAR_C)       ref_invert(src, dst, width, height, 0, height);
            else if (impl == IMPL_SCALAR_ASM) invert_scalar(src, dst, width, height, 0, height);
            else if (impl == IMPL_SIMD_ASM)   invert_simd(src, dst, width, height, 0, height);
            else if (impl == IMPL_AVX2_ASM)   invert_avx2(src, dst, width, height, 0, height);
            else                              autovec_invert(src, dst, width, height, 0, height);
            break;
        case FILTER_SOBEL:
            if (impl == IMPL_SCALAR_C)       ref_sobel(src, dst, width, height, 0, height);
            else if (impl == IMPL_SCALAR_ASM) sobel_scalar(src, dst, width, height, 0, height);
            else if (impl == IMPL_SIMD_ASM)   sobel_simd(src, dst, width, height, 0, height);
            else if (impl == IMPL_AVX2_ASM)   sobel_avx2(src, dst, width, height, 0, height);
            else                              autovec_sobel(src, dst, width, height, 0, height);
            break;
        case FILTER_GAUSSIAN:
            if (impl == IMPL_SCALAR_C)       ref_gauss(src, dst, width, height, 0, height);
            else if (impl == IMPL_SCALAR_ASM) gaussian_scalar(src, dst, width, height, 0, height);
            else if (impl == IMPL_SIMD_ASM)   gaussian_simd(src, dst, width, height, 0, height);
            else if (impl == IMPL_AVX2_ASM)   gaussian_avx2(src, dst, width, height, 0, height);
            else                              autovec_gauss(src, dst, width, height, 0, height);
            break;
        case FILTER_SHARPEN:
            if (impl == IMPL_SCALAR_C)       ref_sharpen(src, dst, width, height, 0, height);
            else if (impl == IMPL_SCALAR_ASM) sharpen_scalar(src, dst, width, height, 0, height);
            else if (impl == IMPL_SIMD_ASM)   sharpen_simd(src, dst, width, height, 0, height);
            else if (impl == IMPL_AVX2_ASM)   sharpen_avx2(src, dst, width, height, 0, height);
            else                              autovec_sharpen(src, dst, width, height, 0, height);
            break;
        case FILTER_BRIGHTNESS_CONTRAST:
            if (impl == IMPL_SCALAR_C)       ref_bc(src, dst, width, height, 0, height, brightness, contrast_pct);
            else if (impl == IMPL_SCALAR_ASM) brightness_contrast_scalar(src, dst, width, height, 0, height, brightness, contrast_pct);
            else if (impl == IMPL_SIMD_ASM)   brightness_contrast_simd(src, dst, width, height, 0, height, brightness, contrast_pct);
            else if (impl == IMPL_AVX2_ASM)   brightness_contrast_avx2(src, dst, width, height, 0, height, brightness, contrast_pct);
            else                              autovec_bc(src, dst, width, height, 0, height, brightness, contrast_pct);
            break;
    }
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static double measure_median_ms(FilterType filter, ImplKind impl,
                                const PGMImage *src, PGMImage *dst,
                                int brightness, int contrast_pct,
                                int warmup_runs, int timed_runs,
                                double *samples_buf) {
    for (int w = 0; w < warmup_runs; w++) {
        dispatch_impl(filter, impl, src->data, dst->data,
                      src->width, src->height, brightness, contrast_pct);
    }

    for (int i = 0; i < timed_runs; i++) {
        uint64_t t0 = bench_now_ns();
        dispatch_impl(filter, impl, src->data, dst->data,
                      src->width, src->height, brightness, contrast_pct);
        uint64_t t1 = bench_now_ns();
        samples_buf[i] = (double)(t1 - t0) / 1e6;
    }

    qsort(samples_buf, (size_t)timed_runs, sizeof(double), cmp_double);
    if ((timed_runs & 1) != 0) {
        return samples_buf[timed_runs / 2];
    }
    return 0.5 * (samples_buf[timed_runs / 2 - 1] + samples_buf[timed_runs / 2]);
}

BenchResult bench_run_filter(FilterType filter, ExecMode mode,
                             const PGMImage *src, PGMImage *dst,
                             int brightness, int contrast_pct,
                             int iterations) {
    BenchResult res = {0.0, 0.0};
    if (!src || !dst || !src->data || !dst->data || iterations <= 0) {
        return res;
    }

    ImplKind impl = IMPL_SCALAR_ASM;
    if (mode == EXEC_SIMD)          impl = IMPL_SIMD_ASM;
    else if (mode == EXEC_AVX2)     impl = IMPL_AVX2_ASM;
    else if (mode == EXEC_DISPATCH) impl = IMPL_DISPATCH;
    else if (mode == EXEC_MT) {
        impl = IMPL_MT_DISPATCH;
        mt_pool_init(mt_get_default_threads()); /* exclude thread creation from loop */
    }
    if (iterations > 1) {
        dispatch_impl(filter, impl, src->data, dst->data,
                      src->width, src->height, brightness, contrast_pct);
    }

    uint64_t start = bench_now_ns();
    for (int i = 0; i < iterations; i++) {
        dispatch_impl(filter, impl, src->data, dst->data,
                      src->width, src->height, brightness, contrast_pct);
    }
    uint64_t end = bench_now_ns();

    double total_ns = (double)(end - start);
    double avg_ms = (total_ns / (double)iterations) / 1e6;
    double pixels = (double)src->width * (double)src->height;
    double avg_sec = avg_ms / 1000.0;

    res.elapsed_ms = avg_ms;
    res.megapixels_per_sec = (avg_sec > 0.0) ? (pixels / 1e6) / avg_sec : 0.0;
    return res;
}

void bench_compare_filter(FilterType filter,
                          const PGMImage *src,
                          int brightness, int contrast_pct,
                          int iterations) {
    if (!src || iterations <= 0) {
        return;
    }
    PGMImage *dst_scalar = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_simd = pgm_create(src->width, src->height, src->maxval);
    if (!dst_scalar || !dst_simd) {
        pgm_free(dst_scalar);
        pgm_free(dst_simd);
        return;
    }

    BenchResult s_res = bench_run_filter(filter, EXEC_SCALAR, src, dst_scalar,
                                         brightness, contrast_pct, iterations);
    BenchResult v_res = bench_run_filter(filter, EXEC_SIMD, src, dst_simd,
                                         brightness, contrast_pct, iterations);

    int max_diff = 0;
    size_t mismatches = 0;
    pgm_diff(dst_scalar, dst_simd, &max_diff, &mismatches);

    double speedup = (v_res.elapsed_ms > 0.0) ? (s_res.elapsed_ms / v_res.elapsed_ms) : 0.0;

    printf("Benchmark (%dx%d, %d iters):\n", src->width, src->height, iterations);
    printf("  Scalar : %.4f ms (%.2f MP/s)\n", s_res.elapsed_ms, s_res.megapixels_per_sec);
    printf("  SSE2   : %.4f ms (%.2f MP/s) | Speedup: %.2fx | Diff: max=%d, mismatches=%zu\n",
           v_res.elapsed_ms, v_res.megapixels_per_sec, speedup, max_diff, mismatches);

    if (cpu_supports_avx2()) {
        PGMImage *dst_avx2 = pgm_create(src->width, src->height, src->maxval);
        if (dst_avx2) {
            BenchResult a_res = bench_run_filter(filter, EXEC_AVX2, src, dst_avx2,
                                                 brightness, contrast_pct, iterations);
            int a_diff = 0;
            size_t a_mis = 0;
            pgm_diff(dst_scalar, dst_avx2, &a_diff, &a_mis);
            double a_spd = (a_res.elapsed_ms > 0.0) ? (s_res.elapsed_ms / a_res.elapsed_ms) : 0.0;
            printf("  AVX2   : %.4f ms (%.2f MP/s) | Speedup: %.2fx | Diff: max=%d, mismatches=%zu\n",
                   a_res.elapsed_ms, a_res.megapixels_per_sec, a_spd, a_diff, a_mis);
            pgm_free(dst_avx2);
        }
    }

    int nt = mt_get_default_threads();
    if (nt > 1) {
        PGMImage *dst_mt = pgm_create(src->width, src->height, src->maxval);
        if (dst_mt) {
            SimdTier saved_tier = g_filter_dispatch.is_forced
                                  ? g_filter_dispatch.active_tier
                                  : SIMD_TIER_AUTO;

            filter_dispatch_init(SIMD_TIER_SCALAR);
            BenchResult mimd_res = bench_run_filter(filter, EXEC_MT, src, dst_mt,
                                                    brightness, contrast_pct, iterations);
            int m_diff = 0;
            size_t m_mis = 0;
            pgm_diff(dst_scalar, dst_mt, &m_diff, &m_mis);
            double m_spd = (mimd_res.elapsed_ms > 0.0) ? (s_res.elapsed_ms / mimd_res.elapsed_ms) : 0.0;
            printf("  MIMD(%2dT): %.4f ms (%.2f MP/s) | Speedup: %.2fx | Diff: max=%d, mismatches=%zu\n",
                   nt, mimd_res.elapsed_ms, mimd_res.megapixels_per_sec, m_spd, m_diff, m_mis);

            filter_dispatch_init(saved_tier);
            BenchResult hyb_res = bench_run_filter(filter, EXEC_MT, src, dst_mt,
                                                   brightness, contrast_pct, iterations);
            int h_diff = 0;
            size_t h_mis = 0;
            pgm_diff(dst_scalar, dst_mt, &h_diff, &h_mis);
            double h_spd = (hyb_res.elapsed_ms > 0.0) ? (s_res.elapsed_ms / hyb_res.elapsed_ms) : 0.0;
            printf("  Hyb(%s,%dT): %.4f ms (%.2f MP/s) | Speedup: %.2fx | Diff: max=%d, mismatches=%zu\n",
                   g_filter_dispatch.active_name, nt,
                   hyb_res.elapsed_ms, hyb_res.megapixels_per_sec, h_spd, h_diff, h_mis);

            pgm_free(dst_mt);
        }
    }

    pgm_free(dst_scalar);
    pgm_free(dst_simd);
}

void bench_all_filters(const PGMImage *src,
                       int brightness, int contrast_pct,
                       int iterations) {
    static const struct {
        FilterType type;
        const char *label;
    } kAll[] = {
        {FILTER_INVERT,              "Inversion"},
        {FILTER_BRIGHTNESS_CONTRAST, "Brightness / Contrast"},
        {FILTER_SOBEL,               "Sobel Edge Detection"},
        {FILTER_GAUSSIAN,            "Gaussian Smoothing"},
        {FILTER_SHARPEN,             "Sharpening"}
    };

    if (!src || iterations <= 0) {
        return;
    }
    if (!g_filter_dispatch.initialized) {
        filter_dispatch_init(SIMD_TIER_AUTO);
    }
    PGMImage *dst_s = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_v = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_m = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_h = pgm_create(src->width, src->height, src->maxval);
    if (!dst_s || !dst_v || !dst_m || !dst_h) {
        pgm_free(dst_s);
        pgm_free(dst_v);
        pgm_free(dst_m);
        pgm_free(dst_h);
        return;
    }

    int nt = mt_get_default_threads();
    SimdTier saved_tier = g_filter_dispatch.is_forced
                          ? g_filter_dispatch.active_tier
                          : SIMD_TIER_AUTO;
    mt_pool_init(nt);

    char disp_col[16];
    snprintf(disp_col, sizeof(disp_col), "%s(1T)", g_filter_dispatch.active_name);

    printf("=== Full 4-Mode Benchmark (%dx%d, %d iters, b=%d, c=%d%%, threads=%d) ===\n",
           src->width, src->height, iterations, brightness, contrast_pct, nt);
    printf("Dispatch: detected=%s | selected=%s (%s) | pool=persistent\n",
           filter_dispatch_tier_name(g_filter_dispatch.detected_tier),
           g_filter_dispatch.active_name,
           g_filter_dispatch.is_forced ? "forced" : "auto");
    printf("%-22s | %10s | %10s | %10s | %10s | %8s | %8s\n",
           "Filter", "Scalar(1T)", disp_col, "MIMD(MT)", "Hybrid(MT)", "HybSpd", "MaxDiff");
    printf("-----------------------+------------+------------+------------+------------+----------+---------\n");

    for (size_t i = 0; i < sizeof(kAll) / sizeof(kAll[0]); i++) {
        BenchResult s = bench_run_filter(kAll[i].type, EXEC_SCALAR, src, dst_s,
                                         brightness, contrast_pct, iterations);
        filter_dispatch_init(saved_tier);
        BenchResult v = bench_run_filter(kAll[i].type, EXEC_DISPATCH, src, dst_v,
                                         brightness, contrast_pct, iterations);
        filter_dispatch_init(SIMD_TIER_SCALAR);
        BenchResult m = bench_run_filter(kAll[i].type, EXEC_MT, src, dst_m,
                                         brightness, contrast_pct, iterations);
        filter_dispatch_init(saved_tier);
        BenchResult h = bench_run_filter(kAll[i].type, EXEC_MT, src, dst_h,
                                         brightness, contrast_pct, iterations);

        int d1 = 0, d2 = 0, d3 = 0;
        size_t mis = 0;
        pgm_diff(dst_s, dst_v, &d1, &mis);
        pgm_diff(dst_s, dst_m, &d2, &mis);
        pgm_diff(dst_s, dst_h, &d3, &mis);
        int max_diff = d1;
        if (d2 > max_diff) max_diff = d2;
        if (d3 > max_diff) max_diff = d3;

        double speedup = (h.elapsed_ms > 0.0) ? (s.elapsed_ms / h.elapsed_ms) : 0.0;

        printf("%-22s | %10.4f | %10.4f | %10.4f | %10.4f | %7.2fx | %8d\n",
               kAll[i].label, s.elapsed_ms, v.elapsed_ms,
               m.elapsed_ms, h.elapsed_ms, speedup, max_diff);
    }

    pgm_free(dst_s);
    pgm_free(dst_v);
    pgm_free(dst_m);
    pgm_free(dst_h);
}

void bench_compare_alignment(int width, int height, int iterations) {
    if (width <= 0 || height <= 0 || iterations <= 0) {
        return;
    }
    PGMImage *src_pad = pgm_create(width + 16, height, 255);
    PGMImage *dst_pad = pgm_create(width + 16, height, 255);
    if (!src_pad || !dst_pad) {
        pgm_free(src_pad);
        pgm_free(dst_pad);
        return;
    }

    size_t total = (size_t)width * (size_t)height;
    for (size_t i = 0; i < total + 16; i++) {
        src_pad->data[i] = (uint8_t)(i & 0xFF);
    }

    invert_simd(src_pad->data, dst_pad->data, width, height, 0, height);
    invert_simd_unaligned(src_pad->data, dst_pad->data, width, height, 0, height);
    invert_simd_unaligned(src_pad->data + 1, dst_pad->data + 1, width, height, 0, height);

    uint64_t t0 = bench_now_ns();
    for (int i = 0; i < iterations; i++) {
        invert_simd(src_pad->data, dst_pad->data, width, height, 0, height);
    }
    uint64_t t1 = bench_now_ns();

    for (int i = 0; i < iterations; i++) {
        invert_simd_unaligned(src_pad->data, dst_pad->data, width, height, 0, height);
    }
    uint64_t t2 = bench_now_ns();

    for (int i = 0; i < iterations; i++) {
        invert_simd_unaligned(src_pad->data + 1, dst_pad->data + 1, width, height, 0, height);
    }
    uint64_t t3 = bench_now_ns();

    double ms_dqa     = ((double)(t1 - t0) / (double)iterations) / 1e6;
    double ms_dqu_aln = ((double)(t2 - t1) / (double)iterations) / 1e6;
    double ms_dqu_mis = ((double)(t3 - t2) / (double)iterations) / 1e6;
    double mp = (double)total / 1e6;

    printf("=== Alignment Benchmark: movdqa vs movdqu (%dx%d, %d iters) ===\n",
           width, height, iterations);
    printf("  movdqa (16B aligned ptr)   : %.4f ms (%.2f MP/s)\n",
           ms_dqa, (ms_dqa > 0.0) ? mp / (ms_dqa / 1000.0) : 0.0);
    printf("  movdqu (16B aligned ptr)   : %.4f ms (%.2f MP/s)\n",
           ms_dqu_aln, (ms_dqu_aln > 0.0) ? mp / (ms_dqu_aln / 1000.0) : 0.0);
    printf("  movdqu (+1 misaligned ptr) : %.4f ms (%.2f MP/s)\n",
           ms_dqu_mis, (ms_dqu_mis > 0.0) ? mp / (ms_dqu_mis / 1000.0) : 0.0);

    pgm_free(src_pad);
    pgm_free(dst_pad);
}

static PGMImage *build_tiled_image(const PGMImage *tile, int width, int height) {
    PGMImage *img = pgm_create(width, height, 255);
    if (!img) {
        return NULL;
    }
    if (tile && tile->data && tile->width > 0 && tile->height > 0) {
        for (int y = 0; y < height; y++) {
            int sy = y % tile->height;
            const uint8_t *srow = tile->data + (size_t)sy * (size_t)tile->width;
            uint8_t *drow = img->data + (size_t)y * (size_t)width;
            for (int x = 0; x < width; x += tile->width) {
                int chunk = width - x;
                if (chunk > tile->width) {
                    chunk = tile->width;
                }
                memcpy(drow + x, srow, (size_t)chunk);
            }
        }
    } else {
        for (int y = 0; y < height; y++) {
            uint8_t *drow = img->data + (size_t)y * (size_t)width;
            for (int x = 0; x < width; x++) {
                drow[x] = (uint8_t)((x * 7 + y * 13) & 0xFF);
            }
        }
    }
    return img;
}

int bench_phase7_suite(const char *base_pgm_path,
                       const char *csv_path,
                       int brightness, int contrast_pct,
                       int warmup_runs, int timed_runs) {
    if (warmup_runs < 0 || timed_runs <= 0) {
        return -1;
    }

    static const int kSizes[] = {512, 2048, 4096};
    static const struct {
        FilterType type;
        const char *name;
    } kFilters[] = {
        {FILTER_INVERT,              "Inversion"},
        {FILTER_BRIGHTNESS_CONTRAST, "BrightnessContrast"},
        {FILTER_GAUSSIAN,            "Gaussian"},
        {FILTER_SHARPEN,             "Sharpening"},
        {FILTER_SOBEL,               "Sobel"}
    };

    double *samples = (double *)malloc((size_t)timed_runs * sizeof(double));
    if (!samples) {
        fprintf(stderr, "bench_phase7_suite: failed to allocate timing buffer\n");
        return -1;
    }

    PGMImage *base = base_pgm_path ? pgm_load(base_pgm_path) : NULL;
    FILE *csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) {
            fprintf(stderr, "bench_phase7_suite: failed to open CSV '%s'\n", csv_path);
            pgm_free(base);
            free(samples);
            return -1;
        }
        fprintf(csv,
                "size,width,height,filter,scalar_c_ms,scalar_asm_ms,simd_asm_ms,"
                "autovec_c_ms,speedup_vs_scalar_asm,speedup_vs_scalar_c,"
                "simd_mp_per_sec,max_diff\n");
    }

    if (!g_filter_dispatch.initialized) {
        filter_dispatch_init(SIMD_TIER_AUTO);
    }

    printf("=== Phase 7 Median Benchmark (warmup=%d, runs=%d, b=%d, c=%d%%, dispatch=%s [%s]) ===\n",
           warmup_runs, timed_runs, brightness, contrast_pct,
           g_filter_dispatch.active_name,
           g_filter_dispatch.is_forced ? "forced" : "auto");

    for (size_t s = 0; s < sizeof(kSizes) / sizeof(kSizes[0]); s++) {
        int dim = kSizes[s];
        PGMImage *src = build_tiled_image(base, dim, dim);
        PGMImage *dst_c = pgm_create(dim, dim, 255);
        PGMImage *dst_sa = pgm_create(dim, dim, 255);
        PGMImage *dst_va = pgm_create(dim, dim, 255);
        PGMImage *dst_av = pgm_create(dim, dim, 255);

        if (!src || !dst_c || !dst_sa || !dst_va || !dst_av) {
            fprintf(stderr, "bench_phase7_suite: allocation failed for %dx%d\n", dim, dim);
            pgm_free(src);
            pgm_free(dst_c);
            pgm_free(dst_sa);
            pgm_free(dst_va);
            pgm_free(dst_av);
            if (csv) fclose(csv);
            pgm_free(base);
            free(samples);
            return -1;
        }

        double mp = ((double)dim * (double)dim) / 1e6;
        printf("\n--- Image Size: %dx%d (%.2f MP) ---\n", dim, dim, mp);
        printf("%-18s | %9s | %10s | %9s | %10s | %9s | %8s\n",
               "Filter", "ScalarC", "ScalarASM", "SIMD_ASM", "AutoVecC",
               "vsAsmSpd", "MaxDiff");
        printf("-------------------+-----------+------------+-----------+------------+-----------+---------\n");

        for (size_t f = 0; f < sizeof(kFilters) / sizeof(kFilters[0]); f++) {
            FilterType ft = kFilters[f].type;
            double ms_sc = measure_median_ms(ft, IMPL_SCALAR_C, src, dst_c,
                                             brightness, contrast_pct,
                                             warmup_runs, timed_runs, samples);
            double ms_sa = measure_median_ms(ft, IMPL_SCALAR_ASM, src, dst_sa,
                                             brightness, contrast_pct,
                                             warmup_runs, timed_runs, samples);
            double ms_va = measure_median_ms(ft, IMPL_DISPATCH, src, dst_va,
                                             brightness, contrast_pct,
                                             warmup_runs, timed_runs, samples);
            double ms_av = measure_median_ms(ft, IMPL_AUTOVEC_C, src, dst_av,
                                             brightness, contrast_pct,
                                             warmup_runs, timed_runs, samples);

            int d1 = 0, d2 = 0, d3 = 0;
            size_t m1 = 0, m2 = 0, m3 = 0;
            pgm_diff(dst_c, dst_sa, &d1, &m1);
            pgm_diff(dst_c, dst_va, &d2, &m2);
            pgm_diff(dst_c, dst_av, &d3, &m3);
            int max_diff = d1;
            if (d2 > max_diff) max_diff = d2;
            if (d3 > max_diff) max_diff = d3;

            double spd_asm = (ms_va > 0.0) ? (ms_sa / ms_va) : 0.0;
            double spd_c   = (ms_va > 0.0) ? (ms_sc / ms_va) : 0.0;
            double mp_s    = (ms_va > 0.0) ? (mp / (ms_va / 1000.0)) : 0.0;

            printf("%-18s | %7.3fms | %8.3fms | %7.3fms | %8.3fms | %8.2fx | %7d\n",
                   kFilters[f].name, ms_sc, ms_sa, ms_va, ms_av, spd_asm, max_diff);

            if (csv) {
                fprintf(csv,
                        "%dx%d,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.2f,%d\n",
                        dim, dim, dim, dim, kFilters[f].name,
                        ms_sc, ms_sa, ms_va, ms_av,
                        spd_asm, spd_c, mp_s, max_diff);
            }
        }

        pgm_free(src);
        pgm_free(dst_c);
        pgm_free(dst_sa);
        pgm_free(dst_va);
        pgm_free(dst_av);
    }

    if (csv) {
        fclose(csv);
        printf("\nExported CSV results to: %s\n", csv_path);
    }

    pgm_free(base);
    free(samples);
    return 0;
}
