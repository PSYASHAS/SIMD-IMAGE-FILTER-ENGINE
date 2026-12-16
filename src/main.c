#include "bench.h"
#include "filters.h"
#include "pgm.h"
#include "ref_filters.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void read_line_trimmed(char *buf, size_t size) {
    if (!fgets(buf, (int)size, stdin)) {
        buf[0] = '\0';
        return;
    }
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
        buf[--len] = '\0';
    }
}

static void print_menu(void) {
    printf("SIMD IMAGE FILTER ENGINE\n");
    printf("1. Inversion\n");
    printf("2. Sobel Edge Detection\n");
    printf("3. Gaussian Smoothing\n");
    printf("4. Sharpening\n");
    printf("5. Brightness / Contrast\n");
    printf("6. Benchmark All Filters\n");
}

static void print_usage(const char *prog) {
    printf("Usage:\n");
    printf("  %s                          Interactive menu mode\n", prog);
    printf("  %s -i <in.pgm> -f <1..5> [-o <out.pgm>] [-m scalar|simd|both|ref] [-n iters] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-all -i <in.pgm> [-n iters] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-csv <out.csv> [-i <tile.pgm>] [-n runs] [-w warmup] [-b delta] [-c pct]\n", prog);
    printf("  %s --bench-align [-n iters]\n", prog);
    printf("  %s --copy -i <in.pgm> -o <out.pgm>\n", prog);
}

static void run_ref_filter(FilterType filter, const PGMImage *src, PGMImage *dst,
                           int brightness, int contrast_pct) {
    switch (filter) {
        case FILTER_INVERT:
            ref_invert(src->data, dst->data, src->width, src->height);
            break;
        case FILTER_SOBEL:
            ref_sobel(src->data, dst->data, src->width, src->height);
            break;
        case FILTER_GAUSSIAN:
            ref_gauss(src->data, dst->data, src->width, src->height);
            break;
        case FILTER_SHARPEN:
            ref_sharpen(src->data, dst->data, src->width, src->height);
            break;
        case FILTER_BRIGHTNESS_CONTRAST:
            ref_bc(src->data, dst->data, src->width, src->height, brightness, contrast_pct);
            break;
    }
}

static int run_once(const char *input_path, const char *output_path,
                    FilterType filter, ExecMode mode, int compare_both, int ref_only,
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

    if (ref_only) {
        uint64_t t0 = bench_now_ns();
        run_ref_filter(filter, src, dst, brightness, contrast_pct);
        uint64_t t1 = bench_now_ns();
        printf("Mode: C Reference\n");
        printf("Execution time: %.4f ms\n", (double)(t1 - t0) / 1e6);
    } else if (compare_both) {
        bench_compare_filter(filter, src, brightness, contrast_pct, iters);
        bench_run_filter(filter, EXEC_SIMD, src, dst, brightness, contrast_pct, 1);
    } else {
        BenchResult r = bench_run_filter(filter, mode, src, dst,
                                         brightness, contrast_pct, iters);
        printf("Mode: %s\n", mode == EXEC_SIMD ? "SIMD (SSE2)" : "Scalar");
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

static int run_interactive(void) {
    char input_path[512] = "tests/images/photo_real_512x512.pgm";
    char line[512];
    int choice = 0;

    print_menu();
    printf("Select filter [1-6]: ");
    read_line_trimmed(line, sizeof(line));
    if (parse_int_strict(line, 1, 6, &choice) != 0) {
        fprintf(stderr, "Invalid filter selection.\n");
        return 1;
    }

    printf("Input PGM path [default: %s]: ", input_path);
    read_line_trimmed(line, sizeof(line));
    if (line[0] != '\0') {
        snprintf(input_path, sizeof(input_path), "%s", line);
    }

    int brightness = 20;
    int contrast_pct = 120;
    if (choice == FILTER_BRIGHTNESS_CONTRAST || choice == 6) {
        printf("Brightness delta [-255..255, default: %d]: ", brightness);
        read_line_trimmed(line, sizeof(line));
        if (line[0] != '\0' && parse_int_strict(line, -255, 255, &brightness) != 0) {
            fprintf(stderr, "Invalid brightness delta.\n");
            return 1;
        }

        printf("Contrast percentage [0..255, default: %d]: ", contrast_pct);
        read_line_trimmed(line, sizeof(line));
        if (line[0] != '\0' && parse_int_strict(line, 0, 255, &contrast_pct) != 0) {
            fprintf(stderr, "Invalid contrast percentage.\n");
            return 1;
        }
    }

    if (choice == 6) {
        PGMImage *src = pgm_load(input_path);
        if (!src) {
            return 1;
        }
        bench_all_filters(src, brightness, contrast_pct, 100);
        pgm_free(src);
        return 0;
    }

    FilterType filter = (FilterType)choice;
    return run_once(input_path, default_output_path(filter), filter,
                    EXEC_SIMD, 1, 0, brightness, contrast_pct, 50);
}

int main(int argc, char **argv) {
    if (argc == 1) {
        return run_interactive();
    }

    const char *input_path = NULL;
    const char *output_path = NULL;
    const char *bench_csv_path = NULL;
    int filter_id = 1;
    ExecMode mode = EXEC_SIMD;
    int compare_both = 0;
    int ref_only = 0;
    int copy_only = 0;
    int bench_all = 0;
    int bench_align = 0;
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
        } else if (strcmp(argv[i], "--bench-all") == 0) {
            bench_all = 1;
        } else if (strcmp(argv[i], "--bench-align") == 0) {
            bench_align = 1;
        } else if (strcmp(argv[i], "--bench-csv") == 0 && i + 1 < argc) {
            bench_csv_path = argv[++i];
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
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--mode") == 0) && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "scalar") == 0) {
                mode = EXEC_SCALAR;
                compare_both = 0;
                ref_only = 0;
            } else if (strcmp(m, "simd") == 0) {
                mode = EXEC_SIMD;
                compare_both = 0;
                ref_only = 0;
            } else if (strcmp(m, "both") == 0) {
                compare_both = 1;
                ref_only = 0;
            } else if (strcmp(m, "ref") == 0) {
                ref_only = 1;
                compare_both = 0;
            } else {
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

    if (bench_csv_path) {
        const char *tile = input_path ? input_path : "tests/images/photo_real_512x512.pgm";
        return (bench_phase7_suite(tile, bench_csv_path,
                                   brightness, contrast_pct, warmup, iters) == 0) ? 0 : 1;
    }

    if (bench_align) {
        bench_compare_alignment(512, 512, iters);
        bench_compare_alignment(2048, 2048, iters);
        return 0;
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

    return run_once(input_path, output_path, filter, mode, compare_both, ref_only,
                    brightness, contrast_pct, iters);
}
