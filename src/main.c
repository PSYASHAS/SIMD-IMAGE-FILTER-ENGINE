#include "adaptive.h"
#include "analyze.h"
#include "bench.h"
#include "filters.h"
#include "mt.h"
#include "pgm.h"
#include "pipeline.h"
#include "quality.h"
#include "ref_filters.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    RUN_DISPATCH = 0,
    RUN_SCALAR = 1,
    RUN_SIMD = 2,
    RUN_AVX2 = 3,
    RUN_MT = 4,
    RUN_BOTH = 5,
    RUN_REF = 6
} RunSelection;

static const char *filter_name(FilterType f) {
    switch (f) {
        case FILTER_INVERT:              return "Inversion";
        case FILTER_SOBEL:               return "Sobel Edge Detection";
        case FILTER_GAUSSIAN:            return "Gaussian Smoothing";
        case FILTER_SHARPEN:             return "Sharpening";
        case FILTER_BRIGHTNESS_CONTRAST: return "Brightness / Contrast";
        default:                         return "Unknown";
    }
}

static const char *default_output_path(FilterType f) {
    switch (f) {
        case FILTER_INVERT:              return "output/inverted.pgm";
        case FILTER_SOBEL:               return "output/sobel.pgm";
        case FILTER_GAUSSIAN:            return "output/blurred.pgm";
        case FILTER_SHARPEN:             return "output/sharpened.pgm";
        case FILTER_BRIGHTNESS_CONTRAST: return "output/adjusted.pgm";
        default:                         return "output/out.pgm";
    }
}

static const char *run_selection_name(RunSelection sel) {
    static char dispatch_buf[80];
    switch (sel) {
        case RUN_DISPATCH:
            snprintf(dispatch_buf, sizeof(dispatch_buf), "1T Dispatch (%s%s)",
                     g_filter_dispatch.active_name ? g_filter_dispatch.active_name : "?",
                     g_filter_dispatch.is_forced ? ", forced" : "");
            return dispatch_buf;
        case RUN_MT: {
            int nt = mt_get_default_threads();
            const char *kind = (nt <= 1) ? ((g_filter_dispatch.active_tier == SIMD_TIER_SCALAR) ? "Scalar 1T" : "SIMD 1T")
                             : ((g_filter_dispatch.active_tier == SIMD_TIER_SCALAR) ? "MIMD Scalar" : "Hybrid SIMD");
            snprintf(dispatch_buf, sizeof(dispatch_buf), "%s (%s, %dT)",
                     kind,
                     g_filter_dispatch.active_name ? g_filter_dispatch.active_name : "?",
                     nt);
            return dispatch_buf;
        }
        case RUN_SCALAR: return "Scalar ASM (1T)";
        case RUN_SIMD:   return "SIMD (SSE2, 1T)";
        case RUN_AVX2:   return cpu_supports_avx2() ? "SIMD (AVX2, 1T)" : "SIMD (AVX2 -> SSE2 fallback, 1T)";
        case RUN_BOTH:   return "Compare All 4 Modes (Scalar/SIMD/MIMD/Hybrid)";
        case RUN_REF:    return "C Reference";
        default:         return "Unknown";
    }
}

static void print_dispatch_banner(void) {
    printf("CPU Features: SSE2=%s, AVX2(OSXSAVE+XGETBV YMM)=%s | Active Dispatch: %s (%s) | Threads: %d (guard < %zu px)\n",
           cpu_supports_sse2() ? "YES" : "NO",
           cpu_supports_avx2() ? "YES" : "NO",
           g_filter_dispatch.active_name,
           g_filter_dispatch.is_forced ? "forced" : "auto",
           mt_get_default_threads(),
           mt_get_small_threshold());
}

static int parse_int_strict(const char *s, int min_v, int max_v, int *out_v) {
    if (!s || s[0] == '\0') {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    long val = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || val < min_v || val > max_v) {
        return -1;
    }
    *out_v = (int)val;
    return 0;
}

static int read_line_trimmed(char *buf, size_t size) {
    if (!fgets(buf, (int)size, stdin)) {
        buf[0] = '\0';
        return 0;
    }
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
        buf[--len] = '\0';
    }
    return 1;
}

static void normalize_input_path(char *dst, size_t dst_size, const char *raw) {
    if (!raw || dst_size == 0) {
        return;
    }
    while (*raw == ' ' || *raw == '\t') {
        raw++;
    }
    size_t len = strlen(raw);
    while (len > 0 && (raw[len - 1] == ' ' || raw[len - 1] == '\t')) {
        len--;
    }
    if (len >= 2 && ((raw[0] == '"' && raw[len - 1] == '"') ||
                     (raw[0] == '\'' && raw[len - 1] == '\''))) {
        raw++;
        len -= 2;
    }
#ifndef _WIN32
    if (len >= 3 && isalpha((unsigned char)raw[0]) && raw[1] == ':' &&
        (raw[2] == '\\' || raw[2] == '/')) {
        char drive = (char)tolower((unsigned char)raw[0]);
        int prefix_len = snprintf(dst, dst_size, "/mnt/%c/", drive);
        if (prefix_len > 0 && (size_t)prefix_len < dst_size) {
            size_t j = (size_t)prefix_len;
            for (size_t i = 3; i < len && j + 1 < dst_size; i++) {
                dst[j++] = (raw[i] == '\\') ? '/' : raw[i];
            }
            dst[j] = '\0';
            return;
        }
    }
#endif
    if (len >= dst_size) {
        len = dst_size - 1;
    }
    memcpy(dst, raw, len);
    dst[len] = '\0';
}

static void print_menu(RunSelection sel, const char *input_path) {
    printf("\n==============================================\n");
    printf("SIMD IMAGE FILTER ENGINE\n");
    printf("Input: %s\n", input_path);
    printf("CPU  : Detected=%s | Variant=%s (%s) | Threads=%d (cores=%d)\n",
           filter_dispatch_tier_name(g_filter_dispatch.detected_tier),
           g_filter_dispatch.active_name,
           g_filter_dispatch.is_forced ? "forced" : "auto",
           mt_get_default_threads(),
           mt_default_threads());
    printf("Mode : %s\n", run_selection_name(sel));
    printf("----------------------------------------------\n");
    printf("1. Inversion               (-> output/inverted.pgm)\n");
    printf("2. Sobel Edge Detection    (-> output/sobel.pgm)\n");
    printf("3. Gaussian Smoothing      (-> output/blurred.pgm)\n");
    printf("4. Sharpening              (-> output/sharpened.pgm)\n");
    printf("5. Brightness / Contrast   (-> output/adjusted.pgm)\n");
    printf("6. Apply All Filters Batch (-> output/*.pgm)\n");
    printf("7. Benchmark All Filters\n");
    printf("8. Toggle Execution Mode   (Dispatch / Scalar / SSE2 / AVX2 / Compare)\n");
    printf("9. Change Input PGM Path\n");
    printf("10. Run Filter Pipeline    (-> output/pipeline.pgm)\n");
    printf("11. Analyze Image Metrics  (Mean / Contrast / Noise / Sharpness)\n");
    printf("12. Auto-Enhance Image     (Analyze -> Decide -> Fused MT, -> output/auto.pgm)\n");
    printf("13. Quality Metrics Table  (Before/After PSNR & SSIM + Equivalence)\n");
    printf("14. Set Thread Count       (1..%d, current: %d)\n",
           MT_MAX_THREADS, mt_get_default_threads());
    printf("15. Select SIMD Variant    (auto / scalar / sse2 / avx2)\n");
    printf("0. Exit\n");
    printf("==============================================\n");
}

static void print_usage(const char *prog) {
    printf("Usage:\n");
    printf("  %s                          Interactive menu mode\n", prog);
    printf("  %s -i <in.pgm> -f <1..5> [-o <out.pgm>] [--threads N] [--force scalar|sse2|avx2|auto] [-m hybrid|mimd|dispatch|scalar|simd|avx2|both|ref] [-n iters] [-b delta] [-c pct]\n", prog);
    printf("  %s --pipeline <stages|photo-enhance> -i <in.pgm> [-o <out.pgm>] [--fuse | --fuse-compare] [--threads N] [--force scalar|sse2|avx2|auto] [-n iters] [-b delta] [-c pct]\n", prog);
    printf("  %s --analyze -i <in.pgm> [--threads N] [--force scalar|sse2|avx2|auto]\n", prog);
    printf("  %s --auto -i <in.pgm> [-o <out.pgm>] [--threads N] [--force scalar|sse2|avx2|auto]\n", prog);
    printf("  %s --quality [-i <clean.pgm>] [--threads N]\n", prog);
    printf("  %s --psnr <ref.pgm> <test.pgm>\n", prog);
    printf("  %s --apply-all -i <in.pgm> [--threads N] [--force scalar|sse2|avx2|auto] [-m hybrid|mimd|dispatch|scalar|simd|avx2|both|ref] [-n iters] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-all -i <in.pgm> [--threads N] [--force scalar|sse2|avx2|auto] [-n iters] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-csv <out.csv> [--threads N] [--force scalar|sse2|avx2|auto] [-i <tile.pgm>] [-n runs] [-w warmup] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-phase18 <out.csv> [-i <tile.pgm>] [-n runs] [-w warmup] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-align [-n iters]\n", prog);
    printf("  %s --copy -i <in.pgm> -o <out.pgm>\n", prog);
}

static void run_ref_filter(FilterType filter, const PGMImage *src, PGMImage *dst,
                           int brightness, int contrast_pct) {
    switch (filter) {
        case FILTER_INVERT:
            ref_invert(src->data, dst->data, src->width, src->height, 0, src->height);
            break;
        case FILTER_SOBEL:
            ref_sobel(src->data, dst->data, src->width, src->height, 0, src->height);
            break;
        case FILTER_GAUSSIAN:
            ref_gauss(src->data, dst->data, src->width, src->height, 0, src->height);
            break;
        case FILTER_SHARPEN:
            ref_sharpen(src->data, dst->data, src->width, src->height, 0, src->height);
            break;
        case FILTER_BRIGHTNESS_CONTRAST:
            ref_bc(src->data, dst->data, src->width, src->height, 0, src->height,
                   brightness, contrast_pct);
            break;
    }
}

static int run_once(const char *input_path, const char *output_path,
                    FilterType filter, RunSelection sel,
                    int brightness, int contrast_pct, int iters) {
    PGMImage *src = pgm_load(input_path);
    if (!src) {
        return 1;
    }

    PGMImage *dst = pgm_create(src->width, src->height, src->maxval);
    if (!dst) {
        fprintf(stderr, "Failed to allocate destination buffer\n");
        pgm_free(src);
        return 1;
    }

    printf("Filter: %s\n", filter_name(filter));
    printf("Input: %s (%d x %d)\n", input_path, src->width, src->height);

    if (sel == RUN_REF) {
        uint64_t t0 = bench_now_ns();
        run_ref_filter(filter, src, dst, brightness, contrast_pct);
        uint64_t t1 = bench_now_ns();
        printf("Mode: C Reference\n");
        printf("Execution time: %.4f ms\n", (double)(t1 - t0) / 1e6);
    } else if (sel == RUN_BOTH) {
        bench_compare_filter(filter, src, brightness, contrast_pct, iters);
        ExecMode save_mode = cpu_supports_avx2() ? EXEC_AVX2 : EXEC_SIMD;
        bench_run_filter(filter, save_mode, src, dst, brightness, contrast_pct, 1);
    } else {
        ExecMode em = EXEC_DISPATCH;
        if (sel == RUN_SCALAR)    em = EXEC_SCALAR;
        else if (sel == RUN_SIMD) em = EXEC_SIMD;
        else if (sel == RUN_AVX2) em = EXEC_AVX2;
        else if (sel == RUN_MT)   em = EXEC_MT;
        BenchResult r = bench_run_filter(filter, em, src, dst,
                                         brightness, contrast_pct, iters);
        printf("Mode: %s\n", run_selection_name(sel));
        printf("Execution time: %.4f ms (%.2f MP/s)\n", r.elapsed_ms, r.megapixels_per_sec);
    }

    if (pgm_save(output_path, dst) != 0) {
        pgm_free(dst);
        pgm_free(src);
        return 1;
    }

    printf("Processing completed.\n");
    printf("Output: %s\n", output_path);

    pgm_free(dst);
    pgm_free(src);
    return 0;
}

static int run_apply_all(const char *input_path, RunSelection sel,
                         int brightness, int contrast_pct, int iters) {
    PGMImage *src = pgm_load(input_path);
    if (!src) {
        return 1;
    }
    PGMImage *dst = pgm_create(src->width, src->height, src->maxval);
    if (!dst) {
        fprintf(stderr, "Failed to allocate destination buffer\n");
        pgm_free(src);
        return 1;
    }

    printf("=== Batch Apply All Filters (%s, %dx%d, %s) ===\n",
           input_path, src->width, src->height, run_selection_name(sel));

    double total_ms = 0.0;
    for (int f = FILTER_INVERT; f <= FILTER_BRIGHTNESS_CONTRAST; f++) {
        FilterType ft = (FilterType)f;
        const char *out_path = default_output_path(ft);
        double elapsed_ms = 0.0;

        if (sel == RUN_REF) {
            uint64_t t0 = bench_now_ns();
            run_ref_filter(ft, src, dst, brightness, contrast_pct);
            uint64_t t1 = bench_now_ns();
            elapsed_ms = (double)(t1 - t0) / 1e6;
        } else {
            ExecMode em = EXEC_DISPATCH;
            if (sel == RUN_SCALAR)    em = EXEC_SCALAR;
            else if (sel == RUN_SIMD) em = EXEC_SIMD;
            else if (sel == RUN_AVX2) em = cpu_supports_avx2() ? EXEC_AVX2 : EXEC_SIMD;
            else if (sel == RUN_MT || sel == RUN_BOTH) em = EXEC_MT;
            BenchResult r = bench_run_filter(ft, em, src, dst,
                                             brightness, contrast_pct, iters);
            elapsed_ms = r.elapsed_ms;
        }

        if (pgm_save(out_path, dst) != 0) {
            pgm_free(dst);
            pgm_free(src);
            return 1;
        }
        total_ms += elapsed_ms;
        printf("  %-22s -> %-22s (%.4f ms)\n", filter_name(ft), out_path, elapsed_ms);
    }
    printf("Batch completed (sum of filter medians/avgs: %.4f ms).\n", total_ms);

    pgm_free(dst);
    pgm_free(src);
    return 0;
}

static int run_copy_roundtrip(const char *input_path, const char *output_path) {
    PGMImage *src = pgm_load(input_path);
    if (!src) {
        return 1;
    }

    PGMImage *dst = pgm_create(src->width, src->height, src->maxval);
    if (!dst) {
        fprintf(stderr, "Failed to allocate destination buffer\n");
        pgm_free(src);
        return 1;
    }

    uint64_t t0 = bench_now_ns();
    memcpy(dst->data, src->data, (size_t)src->width * (size_t)src->height);
    uint64_t t1 = bench_now_ns();

    if (pgm_save(output_path, dst) != 0) {
        pgm_free(dst);
        pgm_free(src);
        return 1;
    }

    printf("Mode: PGM I/O Byte-Identical Copy\n");
    printf("Input: %s (%d x %d, maxval=%d)\n",
           input_path, src->width, src->height, src->maxval);
    printf("Execution time: %.4f ms\n", (double)(t1 - t0) / 1e6);
    printf("Output: %s\n", output_path);

    pgm_free(dst);
    pgm_free(src);
    return 0;
}

static int run_pipeline_once(const char *input_path, const char *output_path,
                             const FilterPipeline *pipeline, int nthreads,
                             int iters, int fuse, int compare_fuse) {
    PGMImage *src = pgm_load(input_path);
    if (!src) {
        return 1;
    }
    PGMImage *dst = pgm_create(src->width, src->height, src->maxval);
    if (!dst) {
        fprintf(stderr, "Failed to allocate destination buffer\n");
        pgm_free(src);
        return 1;
    }

    printf("Input: %s (%d x %d)\n", input_path, src->width, src->height);
    pipeline_print_summary(pipeline);

    if (compare_fuse) {
        PGMImage *dst_fused = pgm_create(src->width, src->height, src->maxval);
        if (!dst_fused) {
            fprintf(stderr, "Failed to allocate fused comparison buffer\n");
            pgm_free(dst);
            pgm_free(src);
            return 1;
        }
        PipelineStats st_unfused = {0}, st_fused = {0};
        double ms_u = pipeline_run_bench_mode(pipeline, src, dst, nthreads, iters, 0, &st_unfused);
        double ms_f = pipeline_run_bench_mode(pipeline, src, dst_fused, nthreads, iters, 1, &st_fused);
        int max_diff = 0;
        size_t mis = 0;
        pgm_diff(dst, dst_fused, &max_diff, &mis);
        double spd = (ms_f > 0.0) ? (ms_u / ms_f) : 0.0;
        double mem_red = (st_fused.memory_rw_passes > 0)
                         ? ((double)st_unfused.memory_rw_passes / (double)st_fused.memory_rw_passes)
                         : 1.0;

        printf("Dispatch: %s | Threads: %d\n", g_filter_dispatch.active_name, nthreads);
        printf("  Unfused : %.4f ms | Memory R/W passes: %d (%d sweeps) [%s]\n",
               ms_u, st_unfused.memory_rw_passes, st_unfused.fused_passes, st_unfused.plan_desc);
        printf("  Fused   : %.4f ms | Memory R/W passes: %d (%d sweeps) [%s]\n",
               ms_f, st_fused.memory_rw_passes, st_fused.fused_passes, st_fused.plan_desc);
        printf("  Compare : Speedup=%.2fx | Pass reduction=%.2fx | MaxDiff=%d (mismatches=%zu)\n",
               spd, mem_red, max_diff, mis);

        if (pgm_save(output_path, dst_fused) != 0) {
            pgm_free(dst_fused);
            pgm_free(dst);
            pgm_free(src);
            return 1;
        }
        pgm_free(dst_fused);
    } else {
        PipelineStats st = {0};
        double ms = pipeline_run_bench_mode(pipeline, src, dst, nthreads, iters, fuse, &st);
        if (ms < 0.0) {
            fprintf(stderr, "Pipeline execution failed\n");
            pgm_free(dst);
            pgm_free(src);
            return 1;
        }

        double mp = ((double)src->width * (double)src->height) / 1e6;
        double mp_s = (ms > 0.0) ? (mp / (ms / 1000.0)) : 0.0;
        printf("Dispatch: %s | Threads: %d | Mode: %s [%s]\n",
               g_filter_dispatch.active_name, nthreads,
               fuse ? "FUSED (--fuse)" : "UNFUSED (sequential)",
               st.plan_desc);
        printf("Pipeline time: %.4f ms (%.2f MP/s) | Memory R/W passes: %d (%d sweeps)\n",
               ms, mp_s, st.memory_rw_passes, st.fused_passes);

        if (pgm_save(output_path, dst) != 0) {
            pgm_free(dst);
            pgm_free(src);
            return 1;
        }
    }

    printf("Processing completed.\n");
    printf("Output: %s\n", output_path);

    pgm_free(dst);
    pgm_free(src);
    return 0;
}

static int run_analyze_once(const char *input_path, int nthreads) {
    PGMImage *src = pgm_load(input_path);
    if (!src) {
        return 1;
    }
    int use_simd = (g_filter_dispatch.active_tier != SIMD_TIER_SCALAR);
    ImageStats stats;
    uint64_t t0 = bench_now_ns();
    int rc = analyze_image(src, &stats, nthreads, use_simd);
    uint64_t t1 = bench_now_ns();
    if (rc != 0) {
        pgm_free(src);
        return 1;
    }
    printf("Input: %s (%d x %d) | Backend: %s (%d threads)\n",
           input_path, src->width, src->height,
           use_simd ? "SSE2" : "Scalar C", nthreads);
    analyze_print_stats(NULL, &stats);
    printf("Analysis time: %.4f ms\n", (double)(t1 - t0) / 1e6);
    pgm_free(src);
    return 0;
}

static int run_auto_once(const char *input_path, const char *output_path, int nthreads) {
    PGMImage *src = pgm_load(input_path);
    if (!src) {
        return 1;
    }
    PGMImage *dst = pgm_create(src->width, src->height, src->maxval);
    if (!dst) {
        fprintf(stderr, "Failed to allocate destination buffer\n");
        pgm_free(src);
        return 1;
    }

    AdaptiveDecision decision;
    PipelineStats pstats;
    uint64_t t0 = bench_now_ns();
    int rc = adaptive_run(src, dst, nthreads, 1, &decision, &pstats);
    uint64_t t1 = bench_now_ns();
    if (rc != 0) {
        fprintf(stderr, "Adaptive enhancement failed\n");
        pgm_free(dst);
        pgm_free(src);
        return 1;
    }

    printf("Input: %s (%d x %d) | Dispatch: %s | Threads: %d\n",
           input_path, src->width, src->height,
           g_filter_dispatch.active_name, nthreads);
    analyze_print_stats("measured", &decision.stats);
    adaptive_print_decision(&decision);
    printf("Execution: [%s] | Memory R/W passes: %d (%d sweeps) | Total time: %.4f ms\n",
           pstats.plan_desc, pstats.memory_rw_passes, pstats.fused_passes,
           (double)(t1 - t0) / 1e6);

    if (pgm_save(output_path, dst) != 0) {
        pgm_free(dst);
        pgm_free(src);
        return 1;
    }
    printf("Output: %s\n", output_path);

    pgm_free(dst);
    pgm_free(src);
    return 0;
}

static int run_interactive(void) {
    char input_path[512] = "tests/images/photo_real_512x512.pgm";
    char line[512];
    RunSelection sel = RUN_BOTH;
    int brightness = 20;
    int contrast_pct = 120;

    for (;;) {
        int choice = -1;
        print_menu(sel, input_path);
        printf("Select option [0-15]: ");
        if (!read_line_trimmed(line, sizeof(line))) {
            return 0; /* clean exit on EOF */
        }
        if (parse_int_strict(line, 0, 15, &choice) != 0) {
            fprintf(stderr, "Invalid selection '%s' (enter 0..15).\n", line);
            continue;
        }
        if (choice == 0) {
            printf("Exiting SIMD Image Filter Engine.\n");
            return 0;
        }
        if (choice == 8) {
            if (sel == RUN_BOTH)          sel = RUN_MT;
            else if (sel == RUN_MT)       sel = RUN_DISPATCH;
            else if (sel == RUN_DISPATCH) sel = RUN_SCALAR;
            else if (sel == RUN_SCALAR)   sel = RUN_SIMD;
            else if (sel == RUN_SIMD)     sel = cpu_supports_avx2() ? RUN_AVX2 : RUN_BOTH;
            else                          sel = RUN_BOTH;
            printf("Execution mode set to: %s\n", run_selection_name(sel));
            continue;
        }
        if (choice == 9) {
            printf("New input PGM path [current: %s]: ", input_path);
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            if (line[0] != '\0') {
                normalize_input_path(input_path, sizeof(input_path), line);
            }
            continue;
        }

        if (choice == FILTER_BRIGHTNESS_CONTRAST || choice == 6 || choice == 7 || choice == 10) {
            printf("Brightness delta [-255..255, default: %d]: ", brightness);
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            if (line[0] != '\0' && parse_int_strict(line, -255, 255, &brightness) != 0) {
                fprintf(stderr, "Invalid brightness delta.\n");
                continue;
            }

            printf("Contrast percentage [0..255, default: %d]: ", contrast_pct);
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            if (line[0] != '\0' && parse_int_strict(line, 0, 255, &contrast_pct) != 0) {
                fprintf(stderr, "Invalid contrast percentage.\n");
                continue;
            }
        }

        if (choice == 10) {
            FilterPipeline pipe;
            printf("Stages (Enter for photo-enhance preset, or e.g. gauss,bc,sharpen): ");
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            const char *spec = (line[0] == '\0') ? "photo-enhance" : line;
            if (pipeline_parse(spec, brightness, contrast_pct, &pipe) != 0) {
                fprintf(stderr, "Invalid pipeline '%s'. Valid stages: invert, sobel, gauss, sharpen, bc, brightness, contrast, photo-enhance.\n", spec);
                continue;
            }
            printf("Fusion mode [u=unfused, f=fused, c=compare (default: c)]: ");
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            int fuse = (line[0] == 'f' || line[0] == 'F');
            int compare_fuse = (line[0] == '\0' || line[0] == 'c' || line[0] == 'C');
            int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                     ? 1 : mt_get_default_threads();
            run_pipeline_once(input_path, "output/pipeline.pgm", &pipe, nt, 50, fuse, compare_fuse);
            continue;
        }

        if (choice == 6) {
            run_apply_all(input_path, sel, brightness, contrast_pct, 50);
            continue;
        }
        if (choice == 7) {
            printf("Benchmark [q=image table (default), a=alignment movdqa/movdqu, e=Phase 18 extended CSV]: ");
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            if (line[0] == 'a' || line[0] == 'A') {
                bench_compare_alignment(512, 512, 200);
                bench_compare_alignment(2048, 2048, 200);
            } else if (line[0] == 'e' || line[0] == 'E') {
                bench_phase18_suite(input_path, "benchmarks/phase18_extended.csv",
                                    brightness, contrast_pct, 5, 25);
            } else {
                PGMImage *src = pgm_load(input_path);
                if (src) {
                    bench_all_filters(src, brightness, contrast_pct, 100);
                    pgm_free(src);
                }
            }
            continue;
        }

        if (choice == 11) {
            int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                     ? 1 : mt_get_default_threads();
            run_analyze_once(input_path, nt);
            continue;
        }
        if (choice == 12) {
            int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                     ? 1 : mt_get_default_threads();
            run_auto_once(input_path, "output/auto.pgm", nt);
            continue;
        }
        if (choice == 13) {
            int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                     ? 1 : mt_get_default_threads();
            quality_run_suite(input_path, nt);
            continue;
        }
        if (choice == 14) {
            printf("Thread count [1..%d, Enter for detected=%d]: ",
                   MT_MAX_THREADS, mt_default_threads());
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            int nt = mt_default_threads();
            if (line[0] != '\0' && parse_int_strict(line, 1, MT_MAX_THREADS, &nt) != 0) {
                fprintf(stderr, "Invalid thread count '%s' (expected 1..%d).\n",
                        line, MT_MAX_THREADS);
                continue;
            }
            mt_set_default_threads(nt);
            printf("Thread count set to: %d\n", mt_get_default_threads());
            continue;
        }
        if (choice == 15) {
            printf("SIMD variant [auto | scalar | sse2 | avx2]: ");
            if (!read_line_trimmed(line, sizeof(line))) {
                return 0;
            }
            SimdTier tier = SIMD_TIER_AUTO;
            if (strcmp(line, "auto") == 0)        tier = SIMD_TIER_AUTO;
            else if (strcmp(line, "scalar") == 0) tier = SIMD_TIER_SCALAR;
            else if (strcmp(line, "sse2") == 0)   tier = SIMD_TIER_SSE2;
            else if (strcmp(line, "avx2") == 0)   tier = SIMD_TIER_AVX2;
            else {
                fprintf(stderr, "Invalid SIMD variant '%s' (expected auto|scalar|sse2|avx2).\n", line);
                continue;
            }
            if (filter_dispatch_init(tier) != 0) {
                fprintf(stderr, "Variant '%s' is not supported on this CPU.\n", line);
                continue;
            }
            printf("SIMD variant set to: %s (%s)\n",
                   g_filter_dispatch.active_name,
                   g_filter_dispatch.is_forced ? "forced" : "auto");
            continue;
        }

        FilterType filter = (FilterType)choice;
        run_once(input_path, default_output_path(filter), filter, sel,
                 brightness, contrast_pct, 50);
    }
}

int main(int argc, char **argv) {
    filter_dispatch_init(SIMD_TIER_AUTO);
    mt_set_default_threads(mt_default_threads());

    if (argc == 1) {
        return run_interactive();
    }

    const char *input_path = NULL;
    const char *output_path = NULL;
    const char *bench_csv_path = NULL;
    const char *bench_phase18_path = NULL;
    const char *pipeline_spec = NULL;
    const char *psnr_ref_path = NULL;
    const char *psnr_test_path = NULL;
    int filter_id = 1;
    RunSelection sel = RUN_MT;
    SimdTier force_tier = SIMD_TIER_AUTO;
    int requested_threads = 0;
    int copy_only = 0;
    int apply_all = 0;
    int bench_all = 0;
    int bench_align = 0;
    int fuse = 0;
    int compare_fuse = 0;
    int analyze_only = 0;
    int auto_mode = 0;
    int quality_mode = 0;
    int iters = 25;
    int warmup = 5;
    int brightness = 20;
    int contrast_pct = 120;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--copy") == 0) {
            copy_only = 1;
        } else if (strcmp(argv[i], "--apply-all") == 0) {
            apply_all = 1;
        } else if (strcmp(argv[i], "--bench-all") == 0) {
            bench_all = 1;
        } else if (strcmp(argv[i], "--bench-align") == 0) {
            bench_align = 1;
        } else if (strcmp(argv[i], "--fuse") == 0) {
            fuse = 1;
        } else if (strcmp(argv[i], "--fuse-compare") == 0) {
            compare_fuse = 1;
        } else if (strcmp(argv[i], "--analyze") == 0) {
            analyze_only = 1;
        } else if (strcmp(argv[i], "--auto") == 0) {
            auto_mode = 1;
        } else if (strcmp(argv[i], "--quality") == 0) {
            quality_mode = 1;
        } else if (strcmp(argv[i], "--psnr") == 0 && i + 2 < argc) {
            psnr_ref_path = argv[++i];
            psnr_test_path = argv[++i];
        } else if ((strcmp(argv[i], "--pipeline") == 0 || strcmp(argv[i], "--preset") == 0) && i + 1 < argc) {
            pipeline_spec = argv[++i];
        } else if (strcmp(argv[i], "--bench-csv") == 0 && i + 1 < argc) {
            bench_csv_path = argv[++i];
        } else if (strcmp(argv[i], "--bench-phase18") == 0 && i + 1 < argc) {
            bench_phase18_path = argv[++i];
        } else if ((strcmp(argv[i], "-w") == 0 || strcmp(argv[i], "--warmup") == 0) && i + 1 < argc) {
            if (parse_int_strict(argv[++i], 0, 1000, &warmup) != 0) {
                fprintf(stderr, "Invalid warmup count '%s'\n", argv[i]);
                return 1;
            }
        } else if ((strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--input") == 0) && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) {
            output_path = argv[++i];
        } else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--filter") == 0) && i + 1 < argc) {
            if (parse_int_strict(argv[++i], 1, 5, &filter_id) != 0) {
                fprintf(stderr, "Invalid filter id '%s' (expected 1..5)\n", argv[i]);
                return 1;
            }
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--iters") == 0) && i + 1 < argc) {
            if (parse_int_strict(argv[++i], 1, 1000000, &iters) != 0) {
                fprintf(stderr, "Invalid iteration count '%s'\n", argv[i]);
                return 1;
            }
        } else if ((strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--brightness") == 0) && i + 1 < argc) {
            if (parse_int_strict(argv[++i], -255, 255, &brightness) != 0) {
                fprintf(stderr, "Invalid brightness '%s' (expected -255..255)\n", argv[i]);
                return 1;
            }
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--contrast") == 0) && i + 1 < argc) {
            if (parse_int_strict(argv[++i], 0, 1000, &contrast_pct) != 0) {
                fprintf(stderr, "Invalid contrast '%s' (expected 0..1000)\n", argv[i]);
                return 1;
            }
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            if (parse_int_strict(argv[++i], 1, MT_MAX_THREADS, &requested_threads) != 0) {
                fprintf(stderr, "Invalid thread count '%s' (expected 1..%d)\n",
                        argv[i], MT_MAX_THREADS);
                return 1;
            }
            mt_set_default_threads(requested_threads);
        } else if (strcmp(argv[i], "--force") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            if (strcmp(t, "scalar") == 0)    force_tier = SIMD_TIER_SCALAR;
            else if (strcmp(t, "sse2") == 0) force_tier = SIMD_TIER_SSE2;
            else if (strcmp(t, "avx2") == 0) force_tier = SIMD_TIER_AVX2;
            else if (strcmp(t, "auto") == 0) force_tier = SIMD_TIER_AUTO;
            else {
                fprintf(stderr, "Unknown --force backend '%s' (expected scalar|sse2|avx2|auto)\n", t);
                return 1;
            }
            if (filter_dispatch_init(force_tier) != 0) {
                fprintf(stderr, "Requested backend '%s' is not supported on this CPU.\n", t);
                return 1;
            }
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--mode") == 0) && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "hybrid") == 0 || strcmp(m, "mt") == 0) {
                sel = RUN_MT;
            } else if (strcmp(m, "mimd") == 0) {
                filter_dispatch_init(SIMD_TIER_SCALAR);
                sel = RUN_MT;
            } else if (strcmp(m, "dispatch") == 0 || strcmp(m, "auto") == 0) {
                sel = RUN_DISPATCH;
            } else if (strcmp(m, "scalar") == 0) sel = RUN_SCALAR;
            else if (strcmp(m, "simd") == 0)   sel = RUN_SIMD;
            else if (strcmp(m, "avx2") == 0)   sel = RUN_AVX2;
            else if (strcmp(m, "both") == 0)   sel = RUN_BOTH;
            else if (strcmp(m, "ref") == 0)    sel = RUN_REF;
            else {
                fprintf(stderr, "Unknown mode '%s'\n", m);
                return 1;
            }
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (copy_only) {
        if (!input_path) {
            print_usage(argv[0]);
            return 1;
        }
        if (!output_path) {
            output_path = "output/copy.pgm";
        }
        return run_copy_roundtrip(input_path, output_path);
    }

    if (psnr_ref_path && psnr_test_path) {
        PGMImage *ref_img = pgm_load(psnr_ref_path);
        PGMImage *test_img = pgm_load(psnr_test_path);
        if (!ref_img || !test_img) {
            pgm_free(ref_img);
            pgm_free(test_img);
            return 1;
        }
        QualityMetrics qm;
        if (quality_compare(ref_img, test_img, &qm) != 0) {
            fprintf(stderr, "Quality comparison failed (dimension mismatch?).\n");
            pgm_free(ref_img);
            pgm_free(test_img);
            return 1;
        }
        printf("Quality Metrics (%s vs %s, %dx%d):\n",
               psnr_ref_path, psnr_test_path, ref_img->width, ref_img->height);
        quality_print_metrics("Result", &qm);
        pgm_free(ref_img);
        pgm_free(test_img);
        return 0;
    }

    if (quality_mode) {
        int nt = (requested_threads > 0) ? requested_threads : mt_get_default_threads();
        print_dispatch_banner();
        return (quality_run_suite(input_path, nt) == 0) ? 0 : 1;
    }

    if (auto_mode) {
        if (!input_path) {
            print_usage(argv[0]);
            return 1;
        }
        if (sel == RUN_SCALAR)      filter_dispatch_init(SIMD_TIER_SCALAR);
        else if (sel == RUN_SIMD)   filter_dispatch_init(SIMD_TIER_SSE2);
        else if (sel == RUN_AVX2)   filter_dispatch_init(SIMD_TIER_AVX2);
        int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                 ? 1 : mt_get_default_threads();
        if (requested_threads > 0) {
            nt = requested_threads;
        }
        if (!output_path) {
            output_path = "output/auto.pgm";
        }
        print_dispatch_banner();
        return run_auto_once(input_path, output_path, nt);
    }

    if (analyze_only) {
        if (!input_path) {
            print_usage(argv[0]);
            return 1;
        }
        int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                 ? 1 : mt_get_default_threads();
        if (requested_threads > 0) {
            nt = requested_threads;
        }
        print_dispatch_banner();
        return run_analyze_once(input_path, nt);
    }

    if (pipeline_spec) {
        if (!input_path) {
            print_usage(argv[0]);
            return 1;
        }
        FilterPipeline pipe;
        if (pipeline_parse(pipeline_spec, brightness, contrast_pct, &pipe) != 0) {
            fprintf(stderr, "Invalid --pipeline spec '%s'\n", pipeline_spec);
            return 1;
        }
        if (sel == RUN_SCALAR)      filter_dispatch_init(SIMD_TIER_SCALAR);
        else if (sel == RUN_SIMD)   filter_dispatch_init(SIMD_TIER_SSE2);
        else if (sel == RUN_AVX2)   filter_dispatch_init(SIMD_TIER_AVX2);
        int nt = (sel == RUN_SCALAR || sel == RUN_SIMD || sel == RUN_AVX2 || sel == RUN_DISPATCH)
                 ? 1 : mt_get_default_threads();
        if (requested_threads > 0) {
            nt = requested_threads;
        }
        if (!output_path) {
            output_path = "output/pipeline.pgm";
        }
        print_dispatch_banner();
        return run_pipeline_once(input_path, output_path, &pipe, nt, iters, fuse, compare_fuse);
    }

    if (bench_phase18_path) {
        print_dispatch_banner();
        const char *tile = input_path ? input_path : "tests/images/photo_real_512x512.pgm";
        return (bench_phase18_suite(tile, bench_phase18_path,
                                    brightness, contrast_pct, warmup, iters) == 0) ? 0 : 1;
    }

    if (bench_csv_path) {
        print_dispatch_banner();
        const char *tile = input_path ? input_path : "tests/images/photo_real_512x512.pgm";
        return (bench_phase7_suite(tile, bench_csv_path,
                                   brightness, contrast_pct, warmup, iters) == 0) ? 0 : 1;
    }

    if (bench_align) {
        print_dispatch_banner();
        bench_compare_alignment(512, 512, iters);
        bench_compare_alignment(2048, 2048, iters);
        return 0;
    }

    if (apply_all) {
        if (!input_path) {
            print_usage(argv[0]);
            return 1;
        }
        print_dispatch_banner();
        return run_apply_all(input_path, sel, brightness, contrast_pct, iters);
    }

    if (bench_all) {
        if (!input_path) {
            print_usage(argv[0]);
            return 1;
        }
        PGMImage *src = pgm_load(input_path);
        if (!src) {
            return 1;
        }
        print_dispatch_banner();
        bench_all_filters(src, brightness, contrast_pct, iters);
        pgm_free(src);
        return 0;
    }

    if (!input_path) {
        print_usage(argv[0]);
        return 1;
    }

    FilterType filter = (FilterType)filter_id;
    if (!output_path) {
        output_path = default_output_path(filter);
    }

    print_dispatch_banner();
    return run_once(input_path, output_path, filter, sel,
                    brightness, contrast_pct, iters);
}
