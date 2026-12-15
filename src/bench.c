#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "bench.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

static void dispatch_filter(FilterType filter, ExecMode mode,
                            const uint8_t *src, uint8_t *dst,
                            int width, int height,
                            int brightness, int contrast_pct) {
    switch (filter) {
        case FILTER_INVERT:
            if (mode == EXEC_SIMD) invert_simd(src, dst, width, height);
            else                   invert_scalar(src, dst, width, height);
            break;
        case FILTER_SOBEL:
            if (mode == EXEC_SIMD) sobel_simd(src, dst, width, height);
            else                   sobel_scalar(src, dst, width, height);
            break;
        case FILTER_GAUSSIAN:
            if (mode == EXEC_SIMD) gaussian_simd(src, dst, width, height);
            else                   gaussian_scalar(src, dst, width, height);
            break;
        case FILTER_SHARPEN:
            if (mode == EXEC_SIMD) sharpen_simd(src, dst, width, height);
            else                   sharpen_scalar(src, dst, width, height);
            break;
        case FILTER_BRIGHTNESS_CONTRAST:
            if (mode == EXEC_SIMD) brightness_contrast_simd(src, dst, width, height, brightness, contrast_pct);
            else                   brightness_contrast_scalar(src, dst, width, height, brightness, contrast_pct);
            break;
    }
}

BenchResult bench_run_filter(FilterType filter, ExecMode mode,
                             const PGMImage *src, PGMImage *dst,
                             int brightness, int contrast_pct,
                             int iterations) {
    BenchResult res = {0.0, 0.0};
    if (!src || !dst || !src->data || !dst->data || iterations <= 0) {
        return res;
    }

    /* Warmup pass to fault pages & warm instruction/data caches */
    if (iterations > 1) {
        dispatch_filter(filter, mode, src->data, dst->data,
                        src->width, src->height, brightness, contrast_pct);
    }

    uint64_t start = bench_now_ns();
    for (int i = 0; i < iterations; i++) {
        dispatch_filter(filter, mode, src->data, dst->data,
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
    printf("  SIMD   : %.4f ms (%.2f MP/s)\n", v_res.elapsed_ms, v_res.megapixels_per_sec);
    printf("  Speedup: %.2fx | Diff: max=%d, mismatches=%zu\n",
           speedup, max_diff, mismatches);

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
    PGMImage *dst_s = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_v = pgm_create(src->width, src->height, src->maxval);
    if (!dst_s || !dst_v) {
        pgm_free(dst_s);
        pgm_free(dst_v);
        return;
    }

    printf("=== Full Benchmark (%dx%d, %d iters, b=%d, c=%d%%) ===\n",
           src->width, src->height, iterations, brightness, contrast_pct);
    printf("%-22s | %10s | %10s | %8s | %8s\n",
           "Filter", "Scalar(ms)", "SIMD(ms)", "Speedup", "MaxDiff");
    printf("-----------------------+------------+------------+----------+---------\n");

    for (size_t i = 0; i < sizeof(kAll) / sizeof(kAll[0]); i++) {
        BenchResult s = bench_run_filter(kAll[i].type, EXEC_SCALAR, src, dst_s,
                                         brightness, contrast_pct, iterations);
        BenchResult v = bench_run_filter(kAll[i].type, EXEC_SIMD, src, dst_v,
                                         brightness, contrast_pct, iterations);
        int max_diff = 0;
        size_t mismatches = 0;
        pgm_diff(dst_s, dst_v, &max_diff, &mismatches);
        double speedup = (v.elapsed_ms > 0.0) ? (s.elapsed_ms / v.elapsed_ms) : 0.0;

        printf("%-22s | %10.4f | %10.4f | %7.2fx | %8d\n",
               kAll[i].label, s.elapsed_ms, v.elapsed_ms, speedup, max_diff);
    }

    pgm_free(dst_s);
    pgm_free(dst_v);
}

void bench_compare_alignment(int width, int height, int iterations) {
    if (width <= 0 || height <= 0 || iterations <= 0) {
        return;
    }
    /* Allocate +16 extra bytes so we can test a +1 misaligned offset safely */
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

    /* Warmup */
    invert_simd(src_pad->data, dst_pad->data, width, height);
    invert_simd_unaligned(src_pad->data, dst_pad->data, width, height);
    invert_simd_unaligned(src_pad->data + 1, dst_pad->data + 1, width, height);

    uint64_t t0 = bench_now_ns();
    for (int i = 0; i < iterations; i++) {
        invert_simd(src_pad->data, dst_pad->data, width, height);
    }
    uint64_t t1 = bench_now_ns();

    for (int i = 0; i < iterations; i++) {
        invert_simd_unaligned(src_pad->data, dst_pad->data, width, height);
    }
    uint64_t t2 = bench_now_ns();

    for (int i = 0; i < iterations; i++) {
        invert_simd_unaligned(src_pad->data + 1, dst_pad->data + 1, width, height);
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
