#include "adaptive.h"
#include "analyze.h"
#include "bench.h"
#include "c_autovec.h"
#include "filters.h"
#include "mt.h"
#include "pgm.h"
#include "pipeline.h"
#include "quality.h"
#include "ref_filters.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    const char *input_path;
    const char *invert_ref_path;
    int expected_w;
    int expected_h;
} TestCase;

static const TestCase kTestCases[] = {
    {
        "gradient_256x256",
        "tests/images/gradient_256x256.pgm",
        "tests/ref/gradient_256x256_invert.pgm",
        256, 256
    },
    {
        "checkerboard_256x256",
        "tests/images/checkerboard_256x256.pgm",
        "tests/ref/checkerboard_256x256_invert.pgm",
        256, 256
    },
    {
        "noisy_256x256",
        "tests/images/noisy_256x256.pgm",
        "tests/ref/noisy_256x256_invert.pgm",
        256, 256
    },
    {
        "photo_real_512x512",
        "tests/images/photo_real_512x512.pgm",
        "tests/ref/photo_real_512x512_invert.pgm",
        512, 512
    },
    {
        "odd_17x13",
        "tests/images/odd_17x13.pgm",
        "tests/ref/odd_17x13_invert.pgm",
        17, 13
    },
    {
        "odd_15x11",
        "tests/images/odd_15x11.pgm",
        "tests/ref/odd_15x11_invert.pgm",
        15, 11
    },
    {
        "odd_31x19",
        "tests/images/odd_31x19.pgm",
        "tests/ref/odd_31x19_invert.pgm",
        31, 19
    },
    {
        "tiny_1x1",
        "tests/images/tiny_1x1.pgm",
        "tests/ref/tiny_1x1_invert.pgm",
        1, 1
    },
    {
        "tiny_3x3",
        "tests/images/tiny_3x3.pgm",
        "tests/ref/tiny_3x3_invert.pgm",
        3, 3
    }
};

typedef struct {
    const char *name;
    FilterType type;
    int scalar_implemented;
    int simd_implemented;
} FilterSpec;

static const FilterSpec kFilters[] = {
    {"invert",  FILTER_INVERT,              1, 1},
    {"sobel",   FILTER_SOBEL,               1, 1},
    {"gauss",   FILTER_GAUSSIAN,            1, 1},
    {"sharpen", FILTER_SHARPEN,             1, 1},
    {"bc",      FILTER_BRIGHTNESS_CONTRAST, 1, 1}
};

static uint8_t *read_raw_file(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len > 0 ? len : 1);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (len > 0 && fread(buf, 1, len, fp) != len) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = len;
    return buf;
}

static int verify_files_byte_identical(const char *path_a, const char *path_b) {
    size_t len_a = 0, len_b = 0;
    uint8_t *a = read_raw_file(path_a, &len_a);
    uint8_t *b = read_raw_file(path_b, &len_b);
    int fail = 0;

    if (!a || !b) {
        fprintf(stderr, "  [FAIL] raw file comparison could not read '%s' or '%s'\n",
                path_a, path_b);
        fail = 1;
    } else if (len_a != len_b || memcmp(a, b, len_a) != 0) {
        fprintf(stderr, "  [FAIL] raw file mismatch (%zu vs %zu bytes)\n", len_a, len_b);
        fail = 1;
    }

    free(a);
    free(b);
    return fail;
}

static int verify_exact(const char *label, const PGMImage *actual, const PGMImage *expected) {
    int max_diff = -1;
    size_t mismatches = 0;
    if (pgm_diff(actual, expected, &max_diff, &mismatches) != 0) {
        fprintf(stderr, "  [FAIL] %s: dimension mismatch (%dx%d vs %dx%d)\n",
                label, actual->width, actual->height,
                expected->width, expected->height);
        return 1;
    }
    if (mismatches != 0) {
        fprintf(stderr, "  [FAIL] %s: %zu mismatched pixels (max_diff=%d)\n",
                label, mismatches, max_diff);
        return 1;
    }
    return 0;
}

static int write_raw_bytes(const char *path, const void *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return -1;
    }
    size_t written = fwrite(data, 1, len, fp);
    if (fclose(fp) != 0 || written != len) {
        return -1;
    }
    return 0;
}

static void run_c_reference_band(FilterType filter, const uint8_t *src, uint8_t *dst,
                                 int w, int h, int y0, int y1,
                                 int brightness, int contrast_pct) {
    switch (filter) {
        case FILTER_INVERT:              ref_invert(src, dst, w, h, y0, y1); break;
        case FILTER_SOBEL:               ref_sobel(src, dst, w, h, y0, y1); break;
        case FILTER_GAUSSIAN:            ref_gauss(src, dst, w, h, y0, y1); break;
        case FILTER_SHARPEN:             ref_sharpen(src, dst, w, h, y0, y1); break;
        case FILTER_BRIGHTNESS_CONTRAST: ref_bc(src, dst, w, h, y0, y1, brightness, contrast_pct); break;
    }
}

static void run_autovec_band(FilterType filter, const uint8_t *src, uint8_t *dst,
                             int w, int h, int y0, int y1,
                             int brightness, int contrast_pct) {
    switch (filter) {
        case FILTER_INVERT:              autovec_invert(src, dst, w, h, y0, y1); break;
        case FILTER_SOBEL:               autovec_sobel(src, dst, w, h, y0, y1); break;
        case FILTER_GAUSSIAN:            autovec_gauss(src, dst, w, h, y0, y1); break;
        case FILTER_SHARPEN:             autovec_sharpen(src, dst, w, h, y0, y1); break;
        case FILTER_BRIGHTNESS_CONTRAST: autovec_bc(src, dst, w, h, y0, y1, brightness, contrast_pct); break;
    }
}

static void run_c_reference(FilterType filter, const uint8_t *src, uint8_t *dst,
                            int w, int h, int brightness, int contrast_pct) {
    run_c_reference_band(filter, src, dst, w, h, 0, h, brightness, contrast_pct);
}

static void run_asm_filter_band(FilterType filter, ExecMode mode,
                                const uint8_t *src, uint8_t *dst,
                                int w, int h, int y0, int y1,
                                int brightness, int contrast_pct) {
    switch (filter) {
        case FILTER_INVERT:
            if (mode == EXEC_AVX2)      invert_avx2(src, dst, w, h, y0, y1);
            else if (mode == EXEC_SIMD) invert_simd(src, dst, w, h, y0, y1);
            else                        invert_scalar(src, dst, w, h, y0, y1);
            break;
        case FILTER_SOBEL:
            if (mode == EXEC_AVX2)      sobel_avx2(src, dst, w, h, y0, y1);
            else if (mode == EXEC_SIMD) sobel_simd(src, dst, w, h, y0, y1);
            else                        sobel_scalar(src, dst, w, h, y0, y1);
            break;
        case FILTER_GAUSSIAN:
            if (mode == EXEC_AVX2)      gaussian_avx2(src, dst, w, h, y0, y1);
            else if (mode == EXEC_SIMD) gaussian_simd(src, dst, w, h, y0, y1);
            else                        gaussian_scalar(src, dst, w, h, y0, y1);
            break;
        case FILTER_SHARPEN:
            if (mode == EXEC_AVX2)      sharpen_avx2(src, dst, w, h, y0, y1);
            else if (mode == EXEC_SIMD) sharpen_simd(src, dst, w, h, y0, y1);
            else                        sharpen_scalar(src, dst, w, h, y0, y1);
            break;
        case FILTER_BRIGHTNESS_CONTRAST:
            if (mode == EXEC_AVX2)      brightness_contrast_avx2(src, dst, w, h, y0, y1, brightness, contrast_pct);
            else if (mode == EXEC_SIMD) brightness_contrast_simd(src, dst, w, h, y0, y1, brightness, contrast_pct);
            else                        brightness_contrast_scalar(src, dst, w, h, y0, y1, brightness, contrast_pct);
            break;
    }
}

static void run_asm_filter(FilterType filter, ExecMode mode,
                           const uint8_t *src, uint8_t *dst,
                           int w, int h, int brightness, int contrast_pct) {
    run_asm_filter_band(filter, mode, src, dst, w, h, 0, h, brightness, contrast_pct);
}

static int compare_asm_to_c_reference(const FilterSpec *spec, const PGMImage *src,
                                      int brightness, int contrast_pct,
                                      int check_scalar, int check_simd) {
    PGMImage *dst_ref = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_scalar = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_simd = pgm_create(src->width, src->height, src->maxval);
    PGMImage *dst_avx2 = cpu_supports_avx2() ? pgm_create(src->width, src->height, src->maxval) : NULL;
    if (!dst_ref || !dst_scalar || !dst_simd || (cpu_supports_avx2() && !dst_avx2)) {
        pgm_free(dst_ref);
        pgm_free(dst_scalar);
        pgm_free(dst_simd);
        pgm_free(dst_avx2);
        return 1;
    }

    run_c_reference(spec->type, src->data, dst_ref->data,
                    src->width, src->height, brightness, contrast_pct);
    run_asm_filter(spec->type, EXEC_SCALAR, src->data, dst_scalar->data,
                   src->width, src->height, brightness, contrast_pct);
    run_asm_filter(spec->type, EXEC_SIMD, src->data, dst_simd->data,
                   src->width, src->height, brightness, contrast_pct);

    int fail = 0;
    if (check_scalar) {
        char label_s[64];
        snprintf(label_s, sizeof(label_s), "%s_scalar_vs_ref", spec->name);
        fail += verify_exact(label_s, dst_scalar, dst_ref);
    }
    if (check_simd) {
        char label_v[64];
        snprintf(label_v, sizeof(label_v), "%s_simd_vs_ref", spec->name);
        fail += verify_exact(label_v, dst_simd, dst_ref);
    }
    if (check_scalar && check_simd) {
        char label_sv[64];
        snprintf(label_sv, sizeof(label_sv), "%s_simd_vs_scalar", spec->name);
        fail += verify_exact(label_sv, dst_simd, dst_scalar);
    }
    if (check_simd && dst_avx2) {
        char label_a[64];
        snprintf(label_a, sizeof(label_a), "%s_avx2_vs_ref", spec->name);
        run_asm_filter(spec->type, EXEC_AVX2, src->data, dst_avx2->data,
                       src->width, src->height, brightness, contrast_pct);
        fail += verify_exact(label_a, dst_avx2, dst_ref);
    }

    pgm_free(dst_ref);
    pgm_free(dst_scalar);
    pgm_free(dst_simd);
    pgm_free(dst_avx2);
    return fail;
}

static int test_c_reference_unit_cases(void) {
    int fail = 0;
    printf("[TEST] c_reference_ground_truth (all 5 filters)... ");

    const uint8_t img3x3[9] = {
        10,  80, 200,
        40, 150, 220,
         0, 128, 255
    };
    uint8_t out[9];

    /* 1. ref_invert */
    ref_invert(img3x3, out, 3, 3, 0, 3);
    const uint8_t exp_inv[9] = {245, 175, 55, 215, 105, 35, 255, 127, 0};
    if (memcmp(out, exp_inv, 9) != 0) fail++;

    /* 2. ref_sobel: zero border, center gx=805, gy=141 -> |gx|+|gy|=946 -> clamp 255 */
    ref_sobel(img3x3, out, 3, 3, 0, 3);
    const uint8_t exp_sob[9] = {0, 0, 0, 0, 255, 0, 0, 0, 0};
    if (memcmp(out, exp_sob, 9) != 0) fail++;

    /* 3. ref_gauss: copy border, center sum=(10+160+200+80+600+440+0+256+255)=2001 -> 2001>>4=125 */
    ref_gauss(img3x3, out, 3, 3, 0, 3);
    const uint8_t exp_gau[9] = {10, 80, 200, 40, 125, 220, 0, 128, 255};
    if (memcmp(out, exp_gau, 9) != 0) fail++;

    /* 4. ref_sharpen: copy border, center=5*150 - 80 - 40 - 220 - 128 = 282 -> clamp 255 */
    ref_sharpen(img3x3, out, 3, 3, 0, 3);
    const uint8_t exp_shp[9] = {10, 80, 200, 40, 255, 220, 0, 128, 255};
    if (memcmp(out, exp_shp, 9) != 0) fail++;

    /* 5. ref_bc: brightness=+20, contrast=150% -> ((p-128)*150)/100 + 128 + 20 */
    ref_bc(img3x3, out, 3, 3, 0, 3, 20, 150);
    const uint8_t exp_bc[9] = {0, 76, 255, 16, 181, 255, 0, 148, 255};
    if (memcmp(out, exp_bc, 9) != 0) fail++;

    /* 1x1 border handling check */
    uint8_t p1 = 77, o1 = 0;
    ref_sobel(&p1, &o1, 1, 1, 0, 1);  if (o1 != 0) fail++;
    ref_gauss(&p1, &o1, 1, 1, 0, 1);  if (o1 != 77) fail++;
    ref_sharpen(&p1, &o1, 1, 1, 0, 1); if (o1 != 77) fail++;

    if (fail == 0) {
        printf("PASS\n");
    } else {
        printf("FAIL (%d assertion(s))\n", fail);
    }
    return fail;
}

static int test_pgm_parser_edge_cases(void) {
    int failures = 0;
    const char *tmp_path = "output/_test_header.pgm";

    printf("[TEST] pgm_header_comments & tricky pixels... ");
    const uint8_t valid_hdr[] =
        "P5\n# comment line 1\n# comment line 2\n5 # inline width comment\n"
        "1\n# before maxval\n255\n#\n \x00\xff";
    if (write_raw_bytes(tmp_path, valid_hdr, sizeof(valid_hdr) - 1) != 0) {
        printf("FAIL (write temp)\n");
        return 1;
    }
    PGMImage *img = pgm_load(tmp_path);
    const uint8_t expected_pixels[5] = {'#', '\n', ' ', 0x00, 0xFF};
    if (!img || img->width != 5 || img->height != 1 || img->maxval != 255 ||
        memcmp(img->data, expected_pixels, 5) != 0) {
        printf("FAIL (commented header / binary pixel boundary)\n");
        failures++;
    } else {
        printf("PASS\n");
    }
    pgm_free(img);
    remove(tmp_path);

    printf("[TEST] pgm_invalid_inputs & alloc_failure (empty, P2, maxval!=255, OOM)... ");
    const char *bad_cases[] = {
        "",
        "P2\n2 2\n255\n0 1 2 3\n",
        "P5\n",
        "P5\n2 2\n128\n\x00\x01\x02\x03",
        "P5\n2 2\n256\n\x00\x01\x02\x03",
        "P5\n2 2\n65535\n\x00\x01\x02\x03",
        "P5\n0 2\n255\n",
        "P5\n2 2\n255\n\x00\x01"
    };
    const size_t bad_lens[] = {0, 21, 3, 15, 15, 17, 11, 13};
    int bad_fail = 0;
    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        if (write_raw_bytes(tmp_path, bad_cases[i], bad_lens[i]) != 0) {
            bad_fail++;
            continue;
        }
        PGMImage *bad = pgm_load(tmp_path);
        if (bad != NULL) {
            fprintf(stderr, "  [FAIL] invalid case %zu unexpectedly succeeded\n", i);
            pgm_free(bad);
            bad_fail++;
        }
        remove(tmp_path);
    }
    if (pgm_load(NULL) != NULL) bad_fail++;
    if (pgm_load("") != NULL) bad_fail++;
    if (pgm_load("tests/images/does_not_exist.pgm") != NULL) bad_fail++;
    if (pgm_load("tests/images") != NULL) bad_fail++;
    if (pgm_create(0, 10, 255) != NULL) bad_fail++;
    if (pgm_create(10, -5, 255) != NULL) bad_fail++;
    if (pgm_create(10, 10, 128) != NULL) bad_fail++;
    if (pgm_create(INT_MAX, INT_MAX, 255) != NULL) bad_fail++;
    if (pgm_create(1000000, 1000000, 255) != NULL) bad_fail++; /* 1 TB OOM */
    if (bad_fail == 0) {
        printf("PASS\n");
    } else {
        printf("FAIL (%d case(s))\n", bad_fail);
        failures++;
    }

    printf("[TEST] bench_timing_harness... ");
    uint64_t t0 = bench_now_ns();
    PGMImage *g = pgm_load("tests/images/gradient_256x256.pgm");
    PGMImage *dst = g ? pgm_create(g->width, g->height, g->maxval) : NULL;
    BenchResult r = bench_run_filter(FILTER_INVERT, EXEC_SIMD, g, dst, 0, 100, 10);
    uint64_t t1 = bench_now_ns();
    if (!g || !dst || t1 < t0 || r.elapsed_ms < 0.0) {
        printf("FAIL\n");
        failures++;
    } else {
        printf("PASS (%.4f ms)\n", r.elapsed_ms);
    }
    pgm_free(dst);
    pgm_free(g);

    return failures;
}

int main(int argc, char **argv) {
    const char *only_filter = NULL;
    int mode_mask = 3; /* bit 0 = scalar, bit 1 = simd */
    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--filter") == 0) && i + 1 < argc) {
            only_filter = argv[++i];
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--mode") == 0) && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "scalar") == 0) mode_mask = 1;
            else if (strcmp(m, "simd") == 0) mode_mask = 2;
            else if (strcmp(m, "both") == 0) mode_mask = 3;
            else {
                fprintf(stderr, "Unknown mode: %s\n", m);
                return 1;
            }
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--filter invert|sobel|gauss|sharpen|bc|all] [--mode scalar|simd|both]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    const size_t num_cases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    const size_t num_filters = sizeof(kFilters) / sizeof(kFilters[0]);
    int failures = 0;
    const int brightness = 20;
    const int contrast_pct = 150;

    printf("=== SIMD Image Filter Engine: Full Scalar + SSE2 Test Runner ===\n");

    for (size_t i = 0; i < num_cases; i++) {
        const TestCase *tc = &kTestCases[i];
        printf("[TEST] %-22s (%dx%d)... ", tc->name, tc->expected_w, tc->expected_h);

        PGMImage *src = pgm_load(tc->input_path);
        PGMImage *ref = pgm_load(tc->invert_ref_path);
        if (!src || !ref) {
            printf("FAIL (could not load input/reference PGM)\n");
            pgm_free(src);
            pgm_free(ref);
            failures++;
            continue;
        }

        if (src->width != tc->expected_w || src->height != tc->expected_h) {
            printf("FAIL (unexpected dimensions %dx%d)\n", src->width, src->height);
            pgm_free(src);
            pgm_free(ref);
            failures++;
            continue;
        }

        int case_fail = 0;

        /* 1. Phase 1 Checkpoint: Load and write back byte-identical */
        const char *tmp_path = "output/_test_roundtrip.pgm";
        PGMImage *reloaded = NULL;
        if (pgm_save(tmp_path, src) != 0 || (reloaded = pgm_load(tmp_path)) == NULL) {
            fprintf(stderr, "  [FAIL] PGM round-trip I/O failed\n");
            case_fail++;
        } else {
            case_fail += verify_exact("pgm_roundtrip", reloaded, src);
            case_fail += verify_files_byte_identical(tc->input_path, tmp_path);
        }
        pgm_free(reloaded);
        remove(tmp_path);

        /* 2. Check invert reference PGM matches ref_invert() byte-for-byte */
        PGMImage *c_inv = pgm_create(src->width, src->height, src->maxval);
        if (!c_inv) {
            case_fail++;
        } else {
            ref_invert(src->data, c_inv->data, src->width, src->height, 0, src->height);
            case_fail += verify_exact("ref_invert_vs_disk", c_inv, ref);
            pgm_free(c_inv);
        }

        /* 3. Compare ASM scalar & SIMD against C reference byte-for-byte */
        for (size_t f = 0; f < num_filters; f++) {
            const FilterSpec *fs = &kFilters[f];
            if (only_filter != NULL) {
                if (strcmp(only_filter, "all") != 0 && strcmp(only_filter, fs->name) != 0) {
                    continue;
                }
                case_fail += compare_asm_to_c_reference(fs, src, brightness, contrast_pct,
                                                        (mode_mask & 1) != 0,
                                                        (mode_mask & 2) != 0);
            } else {
                case_fail += compare_asm_to_c_reference(fs, src, brightness, contrast_pct,
                                                        fs->scalar_implemented && ((mode_mask & 1) != 0),
                                                        fs->simd_implemented && ((mode_mask & 2) != 0));
            }
        }

        pgm_free(src);
        pgm_free(ref);

        if (case_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", case_fail);
            failures++;
        }
    }

    if (only_filter == NULL) {
        /* Test all BC SSE2 paths across every test image (including odd widths) */
        const int bc_params[][2] = {
            {  20, 100}, /* paddusb path */
            { -35, 100}, /* psubusb path */
            { -40,  60}, /* contrast < 100 + negative brightness */
            {   0, 100}  /* identity */
        };
        printf("[TEST] bc_simd_all_modes (paddusb/psubusb/contrast/odd-tails)... ");
        int bc_fail = 0;
        for (size_t i = 0; i < num_cases; i++) {
            PGMImage *src = pgm_load(kTestCases[i].input_path);
            if (!src) {
                bc_fail++;
                continue;
            }
            for (size_t p = 0; p < sizeof(bc_params) / sizeof(bc_params[0]); p++) {
                bc_fail += compare_asm_to_c_reference(&kFilters[4], src,
                                                      bc_params[p][0], bc_params[p][1],
                                                      1, 1);
            }
            pgm_free(src);
        }
        if (bc_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", bc_fail);
            failures++;
        }

        /* Verify tiny sub-3x3 rectangular dimensions across all 5 filters (Scalar, SSE2, AVX2) */
        printf("[TEST] tiny_sub3x3_shapes (1x2, 2x1, 2x2, 1x17, 17x1, 2x19, 19x2)... ");
        static const int tiny_dims[][2] = {
            {1, 2}, {2, 1}, {2, 2}, {1, 17}, {17, 1}, {2, 19}, {19, 2}
        };
        int tiny_fail = 0;
        for (size_t td = 0; td < sizeof(tiny_dims) / sizeof(tiny_dims[0]); td++) {
            int tw = tiny_dims[td][0], th = tiny_dims[td][1];
            PGMImage *tsrc = pgm_create(tw, th, 255);
            if (!tsrc) {
                tiny_fail++;
                continue;
            }
            for (int k = 0; k < tw * th; k++) {
                tsrc->data[k] = (uint8_t)((k * 37 + 19) & 0xFF);
            }
            for (size_t f = 0; f < num_filters; f++) {
                tiny_fail += compare_asm_to_c_reference(&kFilters[f], tsrc,
                                                        brightness, contrast_pct, 1, 1);
            }
            pgm_free(tsrc);
        }
        if (tiny_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", tiny_fail);
            failures++;
        }

        /* Verify 16-byte alignment of pgm_create and misaligned (+1) SIMD fallback */
        printf("[TEST] aligned_alloc_and_misaligned_simd... ");
        PGMImage *aln_src = pgm_load("tests/images/odd_31x19.pgm");
        PGMImage *aln_dst = aln_src ? pgm_create(aln_src->width, aln_src->height, 255) : NULL;
        int aln_fail = 0;
        if (!aln_src || !aln_dst ||
            (((uintptr_t)aln_src->data & 15U) != 0) ||
            (((uintptr_t)aln_dst->data & 15U) != 0)) {
            aln_fail++;
        } else {
            uint8_t raw_in[70], raw_ref[70], raw_out[70];
            for (int k = 0; k < 70; k++) {
                raw_in[k] = (uint8_t)(k * 3 + 7);
            }
            /* Deliberately pass +1 misaligned buffer pointers of size 67 (4x16 + 3 tail) */
            ref_invert(raw_in + 1, raw_ref + 1, 67, 1, 0, 1);
            invert_simd(raw_in + 1, raw_out + 1, 67, 1, 0, 1);
            if (memcmp(raw_out + 1, raw_ref + 1, 67) != 0) aln_fail++;
            memset(raw_out, 0, sizeof(raw_out));
            invert_simd_unaligned(raw_in + 1, raw_out + 1, 67, 1, 0, 1);
            if (memcmp(raw_out + 1, raw_ref + 1, 67) != 0) aln_fail++;
            ref_bc(raw_in + 1, raw_ref + 1, 67, 1, 0, 1, 20, 100);
            brightness_contrast_simd(raw_in + 1, raw_out + 1, 67, 1, 0, 1, 20, 100);
            if (memcmp(raw_out + 1, raw_ref + 1, 67) != 0) aln_fail++;
            ref_bc(raw_in + 1, raw_ref + 1, 67, 1, 0, 1, 20, 150);
            brightness_contrast_simd(raw_in + 1, raw_out + 1, 67, 1, 0, 1, 20, 150);
            if (memcmp(raw_out + 1, raw_ref + 1, 67) != 0) aln_fail++;
        }
        pgm_free(aln_src);
        pgm_free(aln_dst);
        if (aln_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", aln_fail);
            failures++;
        }

        /* Verify NULL-pointer and non-positive dimension guards across all ASM routines */
        printf("[TEST] asm_null_and_empty_guards (CPU AVX2=%s)... ",
               cpu_supports_avx2() ? "YES" : "NO");
        uint8_t dummy = 42;
        invert_scalar(NULL, &dummy, 1, 1, 0, 1);
        invert_simd(&dummy, NULL, 1, 1, 0, 1);
        sobel_scalar(NULL, &dummy, 0, 5, 0, 5);
        sobel_simd(&dummy, &dummy, 5, 0, 0, 5);
        gaussian_scalar(NULL, &dummy, -1, 5, 0, 5);
        gaussian_simd(&dummy, NULL, 5, 5, 0, 5);
        sharpen_scalar(NULL, &dummy, 5, 5, 0, 5);
        sharpen_simd(&dummy, &dummy, 0, 0, 0, 0);
        brightness_contrast_scalar(NULL, &dummy, 5, 5, 0, 5, 10, 100);
        brightness_contrast_simd(&dummy, NULL, 5, 5, 0, 5, 10, 100);
        invert_scalar(&dummy, &dummy, 1, 1, 1, 1);   /* empty band */
        sobel_simd(&dummy, &dummy, 1, 1, 5, 2);      /* reversed band */
        gaussian_simd(&dummy, &dummy, 1, 1, -3, 0);  /* before-0 band */
        sharpen_scalar(&dummy, &dummy, 1, 1, 1, 4);  /* beyond-h band */
        if (cpu_supports_avx2()) {
            invert_avx2(NULL, &dummy, 1, 1, 0, 1);
            sobel_avx2(&dummy, &dummy, 5, 0, 0, 5);
            gaussian_avx2(NULL, &dummy, -1, 5, 0, 5);
            sharpen_avx2(&dummy, NULL, 5, 5, 0, 5);
            brightness_contrast_avx2(NULL, &dummy, 5, 5, 0, 5, 10, 100);
            sobel_avx2(&dummy, &dummy, 1, 1, 1, 1);
        }
        if (dummy == 42) {
            printf("PASS\n");
        } else {
            printf("FAIL (dummy modified)\n");
            failures++;
        }

        failures += test_c_reference_unit_cases();
        failures += test_pgm_parser_edge_cases();

        /* Phase 10 Checkpoint: Two-half (0..h/2, h/2..h) & multi-band splits == full call */
        printf("[TEST] phase10_band_split (2-halves + odd bands + poison check)... ");
        int split_fail = 0;
        const int has_avx2 = cpu_supports_avx2();
        for (size_t i = 0; i < num_cases; i++) {
            PGMImage *src = pgm_load(kTestCases[i].input_path);
            if (!src) {
                split_fail++;
                continue;
            }
            int w = src->width, h = src->height, mid = h / 2;
            PGMImage *dst_full = pgm_create(w, h, 255);
            PGMImage *dst_split = pgm_create(w, h, 255);
            if (!dst_full || !dst_split) {
                pgm_free(src);
                pgm_free(dst_full);
                pgm_free(dst_split);
                split_fail++;
                continue;
            }
            size_t total = (size_t)w * (size_t)h;

            for (size_t f = 0; f < num_filters; f++) {
                FilterType ft = kFilters[f].type;

                /* 1. C Reference: full vs 2 halves */
                memset(dst_split->data, 0xAA, total);
                run_c_reference_band(ft, src->data, dst_full->data, w, h, 0, h, brightness, contrast_pct);
                run_c_reference_band(ft, src->data, dst_split->data, w, h, 0, mid, brightness, contrast_pct);
                run_c_reference_band(ft, src->data, dst_split->data, w, h, mid, h, brightness, contrast_pct);
                if (verify_exact("band_ref", dst_split, dst_full) != 0) split_fail++;

                /* 2. GCC AutoVec C: full vs 2 halves */
                memset(dst_split->data, 0xAA, total);
                run_autovec_band(ft, src->data, dst_split->data, w, h, 0, mid, brightness, contrast_pct);
                run_autovec_band(ft, src->data, dst_split->data, w, h, mid, h, brightness, contrast_pct);
                if (verify_exact("band_autovec", dst_split, dst_full) != 0) split_fail++;

                /* 3. Scalar ASM, SSE2 ASM, AVX2 ASM: full vs 2 halves + 4-band poison test */
                ExecMode modes[3] = {EXEC_SCALAR, EXEC_SIMD, EXEC_AVX2};
                int nmodes = has_avx2 ? 3 : 2;
                for (int m = 0; m < nmodes; m++) {
                    memset(dst_split->data, 0xAA, total);
                    run_asm_filter_band(ft, modes[m], src->data, dst_split->data, w, h, 0, mid, brightness, contrast_pct);
                    /* Ensure upper band did not overwrite bottom half */
                    for (size_t k = (size_t)mid * (size_t)w; k < total; k++) {
                        if (dst_split->data[k] != 0xAA) {
                            split_fail++;
                            break;
                        }
                    }
                    run_asm_filter_band(ft, modes[m], src->data, dst_split->data, w, h, mid, h, brightness, contrast_pct);
                    if (verify_exact("band_asm_halves", dst_split, dst_full) != 0) split_fail++;

                    /* Multi-cut disjoint odd row boundaries: [0,1), [1,2), [2,h-1), [h-1,h) */
                    memset(dst_split->data, 0xAA, total);
                    int c1 = (1 < h) ? 1 : h;
                    int c2 = (2 < h) ? 2 : h;
                    int c3 = (h - 1 > c2) ? (h - 1) : c2;
                    int cuts[5] = {0, c1, c2, c3, h};
                    for (int c = 0; c < 4; c++) {
                        run_asm_filter_band(ft, modes[m], src->data, dst_split->data,
                                            w, h, cuts[c], cuts[c + 1], brightness, contrast_pct);
                    }
                    if (verify_exact("band_asm_multicut", dst_split, dst_full) != 0) split_fail++;
                }
            }

            /* 4. Extra check for SSE2 fast-path (contrast==100) + invert_simd_unaligned halves */
            memset(dst_split->data, 0xAA, total);
            ref_bc(src->data, dst_full->data, w, h, 0, h, 20, 100);
            brightness_contrast_simd(src->data, dst_split->data, w, h, 0, mid, 20, 100);
            brightness_contrast_simd(src->data, dst_split->data, w, h, mid, h, 20, 100);
            if (verify_exact("band_bc_fast_simd", dst_split, dst_full) != 0) split_fail++;

            memset(dst_split->data, 0xAA, total);
            ref_invert(src->data, dst_full->data, w, h, 0, h);
            invert_simd_unaligned(src->data, dst_split->data, w, h, 0, mid);
            invert_simd_unaligned(src->data, dst_split->data, w, h, mid, h);
            if (verify_exact("band_invert_unaligned", dst_split, dst_full) != 0) split_fail++;

            pgm_free(src);
            pgm_free(dst_full);
            pgm_free(dst_split);
        }
        if (split_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", split_fail);
            failures++;
        }

        /* Phase 11 Checkpoint: CPUID detection, dispatch table, and --force equivalence */
        printf("[TEST] phase11_cpu_dispatch (CPUID/XGETBV SSE2=%s AVX2=%s)... ",
               cpu_supports_sse2() ? "YES" : "NO",
               cpu_supports_avx2() ? "YES" : "NO");
        int disp_fail = 0;
        if (filter_dispatch_init(SIMD_TIER_AUTO) != 0 ||
            !g_filter_dispatch.initialized ||
            g_filter_dispatch.is_forced != 0 ||
            !g_filter_dispatch.invert || !g_filter_dispatch.sobel ||
            !g_filter_dispatch.gaussian || !g_filter_dispatch.sharpen ||
            !g_filter_dispatch.brightness_contrast) {
            disp_fail++;
        }

        SimdTier expected_auto = cpu_supports_avx2() ? SIMD_TIER_AVX2
                               : (cpu_supports_sse2() ? SIMD_TIER_SSE2 : SIMD_TIER_SCALAR);
        if (g_filter_dispatch.detected_tier != expected_auto ||
            g_filter_dispatch.active_tier != expected_auto) {
            disp_fail++;
        }

        const char *disp_imgs[2] = {
            "tests/images/odd_17x13.pgm",
            "tests/images/photo_real_512x512.pgm"
        };
        SimdTier tiers[4] = {
            SIMD_TIER_AUTO, SIMD_TIER_SCALAR, SIMD_TIER_SSE2, SIMD_TIER_AVX2
        };
        int n_tiers = cpu_supports_avx2() ? 4 : 3;

        for (size_t im = 0; im < 2; im++) {
            PGMImage *src = pgm_load(disp_imgs[im]);
            if (!src) {
                disp_fail++;
                continue;
            }
            PGMImage *ref_out = pgm_create(src->width, src->height, 255);
            PGMImage *disp_out = pgm_create(src->width, src->height, 255);
            if (!ref_out || !disp_out) {
                pgm_free(src);
                pgm_free(ref_out);
                pgm_free(disp_out);
                disp_fail++;
                continue;
            }

            for (size_t f = 0; f < num_filters; f++) {
                FilterType ft = kFilters[f].type;
                run_c_reference_band(ft, src->data, ref_out->data,
                                     src->width, src->height, 0, src->height,
                                     brightness, contrast_pct);
                for (int t = 0; t < n_tiers; t++) {
                    if (filter_dispatch_init(tiers[t]) != 0) {
                        disp_fail++;
                        continue;
                    }
                    SimdTier want = (tiers[t] == SIMD_TIER_AUTO) ? expected_auto : tiers[t];
                    if (g_filter_dispatch.active_tier != want ||
                        g_filter_dispatch.is_forced != (tiers[t] != SIMD_TIER_AUTO)) {
                        disp_fail++;
                    }
                    filter_dispatch_apply(ft, src->data, disp_out->data,
                                          src->width, src->height, 0, src->height,
                                          brightness, contrast_pct);
                    if (verify_exact("dispatch_tier", disp_out, ref_out) != 0) {
                        disp_fail++;
                    }
                }
            }
            pgm_free(src);
            pgm_free(ref_out);
            pgm_free(disp_out);
        }
        filter_dispatch_init(SIMD_TIER_AUTO);
        if (disp_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", disp_fail);
            failures++;
        }

        /* Phase 12 Checkpoint: 4 execution modes (Scalar 1T, SIMD 1T, MIMD MT, Hybrid MT)
         * across all test images (including odd h not divisible by thread count) */
        printf("[TEST] phase12_hybrid_mt (4 modes across 1,2,3,5,8 threads, cores=%d)... ",
               mt_default_threads());
        int mt_fail = 0;
        if (mt_default_threads() < 1 || mt_get_small_threshold() != MT_DEFAULT_THRESHOLD) {
            mt_fail++;
        }

        /* Verify NULL guards on run_filter_mt */
        uint8_t mt_dummy = 99;
        run_filter_mt(FILTER_INVERT, NULL, &mt_dummy, 4, 4, 4);
        run_filter_mt(FILTER_SOBEL, &mt_dummy, NULL, 4, 4, 4);
        run_filter_mt(FILTER_GAUSSIAN, &mt_dummy, &mt_dummy, 0, 4, 4);
        if (mt_dummy != 99) mt_fail++;

        /* Verify small-image guard path works on tiny 17x13 (default threshold = 1048576 px) */
        {
            PGMImage *sm_src = pgm_load("tests/images/odd_17x13.pgm");
            PGMImage *sm_dst = sm_src ? pgm_create(sm_src->width, sm_src->height, 255) : NULL;
            PGMImage *sm_ref = sm_src ? pgm_create(sm_src->width, sm_src->height, 255) : NULL;
            if (!sm_src || !sm_dst || !sm_ref) {
                mt_fail++;
            } else {
                ref_gauss(sm_src->data, sm_ref->data, sm_src->width, sm_src->height, 0, sm_src->height);
                run_filter_mt(FILTER_GAUSSIAN, sm_src->data, sm_dst->data,
                              sm_src->width, sm_src->height, 4);
                if (verify_exact("mt_small_guard", sm_dst, sm_ref) != 0) mt_fail++;
            }
            pgm_free(sm_src);
            pgm_free(sm_dst);
            pgm_free(sm_ref);
        }

        /* Bypass small-image threshold temporarily so all 9 images (including 1x1, 3x3,
         * 17x13, 15x11, 31x19) run multi-threaded with prime/odd thread counts */
        mt_set_small_threshold(0);
        const int thread_counts[5] = {1, 2, 3, 5, 8};
        const SimdTier mt_tiers[3] = {SIMD_TIER_SCALAR, SIMD_TIER_SSE2, SIMD_TIER_AVX2};
        const int num_mt_tiers = cpu_supports_avx2() ? 3 : 2;

        for (size_t i = 0; i < num_cases; i++) {
            PGMImage *src = pgm_load(kTestCases[i].input_path);
            if (!src) {
                mt_fail++;
                continue;
            }
            PGMImage *ref_out = pgm_create(src->width, src->height, 255);
            PGMImage *mt_out = pgm_create(src->width, src->height, 255);
            if (!ref_out || !mt_out) {
                pgm_free(src);
                pgm_free(ref_out);
                pgm_free(mt_out);
                mt_fail++;
                continue;
            }
            size_t total = (size_t)src->width * (size_t)src->height;

            for (size_t f = 0; f < num_filters; f++) {
                FilterType ft = kFilters[f].type;
                run_c_reference_band(ft, src->data, ref_out->data,
                                     src->width, src->height, 0, src->height,
                                     brightness, contrast_pct);

                for (int tr = 0; tr < num_mt_tiers; tr++) {
                    if (filter_dispatch_init(mt_tiers[tr]) != 0) {
                        mt_fail++;
                        continue;
                    }
                    for (int tc_idx = 0; tc_idx < 5; tc_idx++) {
                        int nt = thread_counts[tc_idx];
                        memset(mt_out->data, 0xAA, total);
                        run_filter_mt_ex(ft, src->data, mt_out->data,
                                         src->width, src->height,
                                         brightness, contrast_pct, nt);
                        if (verify_exact("mt_4mode", mt_out, ref_out) != 0) {
                            mt_fail++;
                        }
                    }
                }
            }

            /* Exercise exact 6-arg run_filter_mt(...) entry point on odd thread counts */
            filter_dispatch_init(SIMD_TIER_AUTO);
            ref_sobel(src->data, ref_out->data, src->width, src->height, 0, src->height);
            memset(mt_out->data, 0xAA, total);
            run_filter_mt(FILTER_SOBEL, src->data, mt_out->data,
                          src->width, src->height, 5);
            if (verify_exact("run_filter_mt_sobel", mt_out, ref_out) != 0) {
                mt_fail++;
            }

            pgm_free(src);
            pgm_free(ref_out);
            pgm_free(mt_out);
        }

        mt_set_small_threshold(MT_DEFAULT_THRESHOLD);
        filter_dispatch_init(SIMD_TIER_AUTO);
        mt_pool_shutdown();
        if (mt_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", mt_fail);
            failures++;
        }

        /* Phase 13 Checkpoint: Sequential ping-pong pipeline == manual filter chaining */
        printf("[TEST] phase13_pipeline (presets, parser, ping-pong vs manual chain)... ");
        int pipe_fail = 0;
        FilterPipeline p_chk;
        if (pipeline_parse("", 20, 120, &p_chk) == 0) pipe_fail++;
        if (pipeline_parse(NULL, 20, 120, &p_chk) == 0) pipe_fail++;
        if (pipeline_parse("gauss,", 20, 120, &p_chk) == 0) pipe_fail++;
        if (pipeline_parse("unknown_filter", 20, 120, &p_chk) == 0) pipe_fail++;
        if (pipeline_parse("gauss,bc,sharpen", 20, 120, &p_chk) != 0 || p_chk.count != 3 ||
            p_chk.stages[0].filter != FILTER_GAUSSIAN ||
            p_chk.stages[1].filter != FILTER_BRIGHTNESS_CONTRAST ||
            p_chk.stages[2].filter != FILTER_SHARPEN) {
            pipe_fail++;
        }
        if (pipeline_parse("photo-enhance", 15, 125, &p_chk) != 0 || p_chk.count != 4 ||
            p_chk.stages[0].filter != FILTER_GAUSSIAN ||
            p_chk.stages[1].filter != FILTER_BRIGHTNESS_CONTRAST ||
            p_chk.stages[1].brightness != 15 || p_chk.stages[1].contrast_pct != 100 ||
            p_chk.stages[2].brightness != 0  || p_chk.stages[2].contrast_pct != 125 ||
            p_chk.stages[3].filter != FILTER_SHARPEN) {
            pipe_fail++;
        }
        /* Reject > PIPELINE_MAX_STAGES stages */
        if (pipeline_parse("invert,invert,invert,invert,invert,invert,invert,invert,"
                           "invert,invert,invert,invert,invert,invert,invert,invert,invert",
                           0, 100, &p_chk) == 0) {
            pipe_fail++;
        }

        const char *pipe_specs[4] = {
            "invert",
            "gauss,bc,sharpen",
            "photo-enhance",
            "invert,sobel,gauss,sharpen,bc"
        };
        const char *pipe_imgs[5] = {
            "tests/images/odd_17x13.pgm",
            "tests/images/odd_31x19.pgm",
            "tests/images/tiny_1x1.pgm",
            "tests/images/tiny_3x3.pgm",
            "tests/images/photo_real_512x512.pgm"
        };

        mt_set_small_threshold(0);
        for (size_t im = 0; im < 5; im++) {
            PGMImage *src = pgm_load(pipe_imgs[im]);
            if (!src) {
                pipe_fail++;
                continue;
            }
            int w = src->width, h = src->height;
            size_t total = (size_t)w * (size_t)h;
            PGMImage *src_copy = pgm_create(w, h, 255);
            PGMImage *man_a = pgm_create(w, h, 255);
            PGMImage *man_b = pgm_create(w, h, 255);
            PGMImage *pipe_out = pgm_create(w, h, 255);
            PGMImage *pipe_tmp = pgm_create(w, h, 255);
            if (!src_copy || !man_a || !man_b || !pipe_out || !pipe_tmp) {
                pgm_free(src);
                pgm_free(src_copy);
                pgm_free(man_a);
                pgm_free(man_b);
                pgm_free(pipe_out);
                pgm_free(pipe_tmp);
                pipe_fail++;
                continue;
            }
            memcpy(src_copy->data, src->data, total);

            for (size_t sp = 0; sp < 4; sp++) {
                FilterPipeline pipe;
                if (pipeline_parse(pipe_specs[sp], 15, 120, &pipe) != 0) {
                    pipe_fail++;
                    continue;
                }

                /* Manual stage-by-stage chaining via plain C references */
                memcpy(man_a->data, src->data, total);
                for (int s = 0; s < pipe.count; s++) {
                    run_c_reference_band(pipe.stages[s].filter,
                                         man_a->data, man_b->data,
                                         w, h, 0, h,
                                         pipe.stages[s].brightness,
                                         pipe.stages[s].contrast_pct);
                    memcpy(man_a->data, man_b->data, total);
                }

                /* Verify ping-pong pipeline under Scalar 1T, SIMD 1T, MIMD 4T, Hybrid 5T */
                const SimdTier p_tiers[4] = {SIMD_TIER_SCALAR, SIMD_TIER_SSE2, SIMD_TIER_SCALAR, SIMD_TIER_AUTO};
                const int p_nth[4]        = {1, 1, 4, 5};
                for (int mode = 0; mode < 4; mode++) {
                    filter_dispatch_init(p_tiers[mode]);
                    memset(pipe_out->data, 0xAA, total);
                    memset(pipe_tmp->data, 0x55, total);
                    if (pipeline_execute_buffers(&pipe, src->data, pipe_out->data,
                                                 pipe_tmp->data, w, h, p_nth[mode]) != 0) {
                        pipe_fail++;
                    }
                    if (verify_exact("pipeline_vs_manual", pipe_out, man_a) != 0) {
                        pipe_fail++;
                    }
                }

                /* Also verify pipeline_run_bench convenience wrapper */
                filter_dispatch_init(SIMD_TIER_AUTO);
                memset(pipe_out->data, 0xAA, total);
                if (pipeline_run_bench(&pipe, src, pipe_out, 3, 2) < 0.0 ||
                    verify_exact("pipeline_bench_vs_manual", pipe_out, man_a) != 0) {
                    pipe_fail++;
                }
            }

            /* Ensure read-only src was never mutated */
            if (verify_exact("pipeline_src_immutable", src, src_copy) != 0) {
                pipe_fail++;
            }

            pgm_free(src);
            pgm_free(src_copy);
            pgm_free(man_a);
            pgm_free(man_b);
            pgm_free(pipe_out);
            pgm_free(pipe_tmp);
        }

        mt_set_small_threshold(MT_DEFAULT_THRESHOLD);
        filter_dispatch_init(SIMD_TIER_AUTO);
        mt_pool_shutdown();
        if (pipe_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", pipe_fail);
            failures++;
        }

        /* Phase 14 Checkpoint: Filter Fusion (LUT, register-fused ASM, rolling L1 window) */
        printf("[TEST] phase14_fusion (LUT, gauss+bc reg-fused ASM, rolling gauss+sharpen)... ");
        int fuse_fail = 0;
        const char *fuse_specs[8] = {
            "brightness,contrast",
            "invert,brightness,contrast",
            "gauss,bc",
            "sobel,bc",
            "sharpen,invert",
            "gauss,sharpen",
            "gauss,bc,sharpen",
            "photo-enhance"
        };
        const char *fuse_imgs[5] = {
            "tests/images/odd_17x13.pgm",
            "tests/images/odd_31x19.pgm",
            "tests/images/tiny_1x1.pgm",
            "tests/images/tiny_3x3.pgm",
            "tests/images/photo_real_512x512.pgm"
        };

        mt_set_small_threshold(0);
        for (size_t im = 0; im < 5; im++) {
            PGMImage *src = pgm_load(fuse_imgs[im]);
            if (!src) {
                fuse_fail++;
                continue;
            }
            int w = src->width, h = src->height;
            size_t total = (size_t)w * (size_t)h;
            PGMImage *unfused = pgm_create(w, h, 255);
            PGMImage *fused = pgm_create(w, h, 255);
            PGMImage *tmp = pgm_create(w, h, 255);
            if (!unfused || !fused || !tmp) {
                pgm_free(src);
                pgm_free(unfused);
                pgm_free(fused);
                pgm_free(tmp);
                fuse_fail++;
                continue;
            }

            for (size_t sp = 0; sp < 8; sp++) {
                FilterPipeline pipe;
                if (pipeline_parse(fuse_specs[sp], 20, 125, &pipe) != 0) {
                    fuse_fail++;
                    continue;
                }
                PipelineStats st_u = {0}, st_f = {0};
                filter_dispatch_init(SIMD_TIER_AUTO);
                memset(unfused->data, 0xAA, total);
                pipeline_execute_mode(&pipe, src->data, unfused->data, tmp->data,
                                      w, h, 4, 0, &st_u);

                const SimdTier f_tiers[4] = {SIMD_TIER_SCALAR, SIMD_TIER_SSE2, SIMD_TIER_SCALAR, SIMD_TIER_AUTO};
                const int f_nth[4]        = {1, 1, 3, 5};
                for (int mode = 0; mode < 4; mode++) {
                    filter_dispatch_init(f_tiers[mode]);
                    memset(fused->data, 0x55, total);
                    pipeline_execute_mode(&pipe, src->data, fused->data, tmp->data,
                                          w, h, f_nth[mode], 1, &st_f);
                    if (verify_exact("fused_vs_unfused", fused, unfused) != 0) {
                        fuse_fail++;
                    }
                    if (st_f.memory_rw_passes >= st_u.memory_rw_passes || st_f.fused_passes != 1) {
                        fuse_fail++;
                    }
                }
            }

            /* Direct test of gaussian_bc_fused_simd fallback (contrast > 255) vs ref */
            if (w == 17 && h == 13) {
                ref_gauss(src->data, tmp->data, w, h, 0, h);
                ref_bc(tmp->data, unfused->data, w, h, 0, h, -15, 300);
                memset(fused->data, 0xAA, total);
                gaussian_bc_fused_simd(src->data, fused->data, w, h, 0, h, -15, 300);
                if (verify_exact("gauss_bc_fused_300pct", fused, unfused) != 0) {
                    fuse_fail++;
                }
            }

            pgm_free(src);
            pgm_free(unfused);
            pgm_free(fused);
            pgm_free(tmp);
        }

        mt_set_small_threshold(MT_DEFAULT_THRESHOLD);
        filter_dispatch_init(SIMD_TIER_AUTO);
        mt_pool_shutdown();
        if (fuse_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", fuse_fail);
            failures++;
        }

        /* Phase 15 Checkpoint: Adaptive Image Analysis (ASM == C ref, MT reduction,
         * and directional sanity on dark, bright, noisy, blurred, clean images) */
        printf("[TEST] phase15_analyze (SSE2 ASM vs ref, MT sums, 5 image types)... ");
        int an_fail = 0;

        /* 1. Exact bit-for-bit integer sum parity between analyze_band_simd and analyze_band_ref */
        mt_set_small_threshold(0);
        for (size_t i = 0; i < num_cases; i++) {
            PGMImage *src = pgm_load(kTestCases[i].input_path);
            if (!src) {
                an_fail++;
                continue;
            }
            AnalyzeBandStats ref_b, simd_b;
            analyze_band_ref(src->data, &ref_b, src->width, src->height, 0, src->height);
            analyze_band_simd(src->data, &simd_b, src->width, src->height, 0, src->height);
            if (memcmp(&ref_b, &simd_b, sizeof(ref_b)) != 0) {
                fprintf(stderr, "\n  [FAIL] analyze exact mismatch on %s\n", kTestCases[i].name);
                an_fail++;
            }

            /* Partial-band parity (1..h-1 and h/2..h) */
            if (src->height >= 3) {
                int mid = src->height / 2;
                analyze_band_ref(src->data, &ref_b, src->width, src->height, mid, src->height);
                analyze_band_simd(src->data, &simd_b, src->width, src->height, mid, src->height);
                if (memcmp(&ref_b, &simd_b, sizeof(ref_b)) != 0) {
                    an_fail++;
                }
            }

            /* Multi-threaded analyze_image across 1, 2, 3, 5, 8 threads vs ref */
            ImageStats st_ref, st_mt;
            if (analyze_image_ref(src, &st_ref) != 0) an_fail++;
            const int an_threads[5] = {1, 2, 3, 5, 8};
            for (int t = 0; t < 5; t++) {
                if (analyze_image(src, &st_mt, an_threads[t], 1) != 0 ||
                    fabs(st_mt.mean - st_ref.mean) > 1e-12 ||
                    fabs(st_mt.contrast - st_ref.contrast) > 1e-12 ||
                    fabs(st_mt.noise - st_ref.noise) > 1e-12 ||
                    fabs(st_mt.sharpness - st_ref.sharpness) > 1e-12) {
                    an_fail++;
                }
            }
            pgm_free(src);
        }

        /* 2. Directional sanity across 5 image categories: dark, bright, noisy, blurred, clean */
        PGMImage *clean = pgm_load("tests/images/photo_real_512x512.pgm");
        PGMImage *grad  = pgm_load("tests/images/gradient_256x256.pgm");
        PGMImage *noisy_g = pgm_load("tests/images/noisy_256x256.pgm");
        if (!clean || !grad || !noisy_g) {
            an_fail++;
        } else {
            int w = clean->width, h = clean->height;
            PGMImage *dark    = pgm_create(w, h, 255);
            PGMImage *bright  = pgm_create(w, h, 255);
            PGMImage *blurred = pgm_create(w, h, 255);
            PGMImage *noisy_p = pgm_create(w, h, 255);
            if (!dark || !bright || !blurred || !noisy_p) {
                an_fail++;
            } else {
                ref_bc(clean->data, dark->data,   w, h, 0, h, -90, 100);
                ref_bc(clean->data, bright->data, w, h, 0, h, +90, 100);
                ref_gauss(clean->data, blurred->data, w, h, 0, h);
                for (int y = 0; y < h; y++) {
                    for (int x = 0; x < w; x++) {
                        int n = (((x * 37 + y * 91) ^ (x * y)) & 63) - 32;
                        int v = (int)clean->data[(size_t)y * (size_t)w + (size_t)x] + n;
                        if (v < 0) v = 0;
                        if (v > 255) v = 255;
                        noisy_p->data[(size_t)y * (size_t)w + (size_t)x] = (uint8_t)v;
                    }
                }

                ImageStats s_clean, s_dark, s_bright, s_blur, s_noisy, s_grad, s_n256;
                analyze_image(clean,   &s_clean,  4, 1);
                analyze_image(dark,    &s_dark,   4, 1);
                analyze_image(bright,  &s_bright, 4, 1);
                analyze_image(blurred, &s_blur,   4, 1);
                analyze_image(noisy_p, &s_noisy,  4, 1);
                analyze_image(grad,    &s_grad,   4, 1);
                analyze_image(noisy_g, &s_n256,   4, 1);

                /* Expected trends:
                 * - dark.mean < clean.mean < bright.mean
                 * - blurred.sharpness < clean.sharpness
                 * - blurred.noise < clean.noise < noisy.noise
                 * - smooth gradient noise < noisy_256x256 noise */
                if (!(s_dark.mean < s_clean.mean && s_clean.mean < s_bright.mean)) an_fail++;
                if (!(s_blur.sharpness < s_clean.sharpness)) an_fail++;
                if (!(s_blur.noise < s_clean.noise && s_clean.noise < s_noisy.noise)) an_fail++;
                if (!(s_grad.noise < 1.0 && s_n256.noise > s_grad.noise * 10.0)) an_fail++;
            }
            pgm_free(dark);
            pgm_free(bright);
            pgm_free(blurred);
            pgm_free(noisy_p);
        }
        pgm_free(clean);
        pgm_free(grad);
        pgm_free(noisy_g);

        mt_set_small_threshold(MT_DEFAULT_THRESHOLD);
        mt_pool_shutdown();
        if (an_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", an_fail);
            failures++;
        }

        /* Phase 16 Checkpoint: Adaptive Decision Layer (rule ordering, noise guard,
         * clean passthrough, fused execution parity across dark/bright/low-contrast/noisy/blurry/clean) */
        printf("[TEST] phase16_adaptive (rules, order, noise guard, end-to-end --auto)... ");
        int ad_fail = 0;

        /* 1. Unit tests of adaptive_decide rules */
        {
            AdaptiveDecision d;
            ImageStats s_ok = {120.0, 60.0, 3.0, 900.0};
            if (adaptive_decide(&s_ok, &d) != 0 || d.pipeline.count != 0) ad_fail++;

            ImageStats s_dk = {35.0, 55.0, 3.0, 900.0};
            if (adaptive_decide(&s_dk, &d) != 0 || !d.apply_brightness || d.brightness_delta <= 0 ||
                d.apply_denoise || d.apply_sharpen) ad_fail++;

            ImageStats s_br = {210.0, 55.0, 3.0, 900.0};
            if (adaptive_decide(&s_br, &d) != 0 || !d.apply_brightness || d.brightness_delta >= 0 ||
                d.apply_denoise || d.apply_sharpen) ad_fail++;

            ImageStats s_lc = {128.0, 25.0, 3.0, 900.0};
            if (adaptive_decide(&s_lc, &d) != 0 || !d.apply_contrast || d.contrast_pct <= 100 ||
                d.apply_denoise || d.apply_sharpen) ad_fail++;

            ImageStats s_bl = {128.0, 60.0, 2.0, 150.0};
            if (adaptive_decide(&s_bl, &d) != 0 || !d.apply_sharpen || d.apply_denoise) ad_fail++;

            /* Never sharpen a noisy image even if sharpness is low */
            ImageStats s_nb = {128.0, 60.0, 25.0, 150.0};
            if (adaptive_decide(&s_nb, &d) != 0 || !d.apply_denoise || d.apply_sharpen) ad_fail++;

            /* Ordering: denoise -> brightness -> contrast (and never sharpen when noisy) */
            ImageStats s_all = {40.0, 25.0, 20.0, 100.0};
            if (adaptive_decide(&s_all, &d) != 0 || d.pipeline.count != 3 ||
                d.pipeline.stages[0].filter != FILTER_GAUSSIAN ||
                d.pipeline.stages[1].filter != FILTER_BRIGHTNESS_CONTRAST ||
                d.pipeline.stages[2].filter != FILTER_BRIGHTNESS_CONTRAST ||
                d.apply_sharpen != 0) ad_fail++;
        }

        /* 2. End-to-end adaptive_run on real & derived test images */
        {
            PGMImage *src_clean = pgm_load("tests/images/photo_real_512x512.pgm");
            PGMImage *src_noisy = pgm_load("tests/images/noisy_256x256.pgm");
            if (!src_clean || !src_noisy) {
                ad_fail++;
            } else {
                int w = src_clean->width, h = src_clean->height;
                PGMImage *dark = pgm_create(w, h, 255);
                PGMImage *bright = pgm_create(w, h, 255);
                PGMImage *lowc = pgm_create(w, h, 255);
                PGMImage *blur = pgm_create(w, h, 255);
                PGMImage *out_f = pgm_create(w, h, 255);
                PGMImage *out_u = pgm_create(w, h, 255);
                PGMImage *out_n = pgm_create(src_noisy->width, src_noisy->height, 255);

                if (!dark || !bright || !lowc || !blur || !out_f || !out_u || !out_n) {
                    ad_fail++;
                } else {
                    AdaptiveDecision dc, dd, db, dl, dg, dn;
                    PipelineStats ps_f, ps_u;

                    /* Clean well-exposed photo: left completely unchanged */
                    if (adaptive_run(src_clean, out_f, 4, 1, &dc, &ps_f) != 0 ||
                        dc.pipeline.count != 0 ||
                        verify_exact("auto_clean_passthrough", out_f, src_clean) != 0) {
                        ad_fail++;
                    }

                    /* Dark photo -> brightness boost */
                    ref_bc(src_clean->data, dark->data, w, h, 0, h, -90, 100);
                    if (adaptive_run(dark, out_f, 4, 1, &dd, &ps_f) != 0 ||
                        !dd.apply_brightness || dd.brightness_delta <= 0) {
                        ad_fail++;
                    }

                    /* Bright photo -> brightness reduction */
                    ref_bc(src_clean->data, bright->data, w, h, 0, h, +90, 100);
                    if (adaptive_run(bright, out_f, 4, 1, &db, &ps_f) != 0 ||
                        !db.apply_brightness || db.brightness_delta >= 0) {
                        ad_fail++;
                    }

                    /* Low-contrast photo -> contrast boost with mean-preserving pivot offset */
                    ref_bc(src_clean->data, lowc->data, w, h, 0, h, +40, 45);
                    if (adaptive_run(lowc, out_f, 4, 1, &dl, &ps_f) != 0 ||
                        !dl.apply_contrast || dl.contrast_pct <= 100 ||
                        dl.pipeline.stages[0].brightness >= 0) {
                        ad_fail++;
                    }

                    /* Blurred clean photo -> sharpen (no denoise) */
                    ref_gauss(src_clean->data, blur->data, w, h, 0, h);
                    if (adaptive_run(blur, out_f, 4, 1, &dg, &ps_f) != 0 ||
                        !dg.apply_sharpen || dg.apply_denoise) {
                        ad_fail++;
                    }

                    /* Fused vs unfused parity on adaptive decision */
                    if (adaptive_run(lowc, out_u, 4, 0, NULL, &ps_u) != 0 ||
                        adaptive_run(lowc, out_f, 4, 1, NULL, &ps_f) != 0 ||
                        verify_exact("auto_fused_vs_unfused", out_f, out_u) != 0) {
                        ad_fail++;
                    }

                    /* Noisy image -> denoise, NEVER sharpen */
                    if (adaptive_run(src_noisy, out_n, 4, 1, &dn, &ps_f) != 0 ||
                        !dn.apply_denoise || dn.apply_sharpen) {
                        ad_fail++;
                    }
                }
                pgm_free(dark);
                pgm_free(bright);
                pgm_free(lowc);
                pgm_free(blur);
                pgm_free(out_f);
                pgm_free(out_u);
                pgm_free(out_n);
            }
            pgm_free(src_clean);
            pgm_free(src_noisy);
        }

        mt_pool_shutdown();
        if (ad_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", ad_fail);
            failures++;
        }

        /* Phase 17 Checkpoint: PSNR/SSIM unit math, backend equivalence, recovery direction */
        printf("[TEST] phase17_quality (MSE/PSNR/SSIM, equivalence, before/after recovery)... ");
        int q_fail = 0;
        {
            PGMImage *clean = pgm_load("tests/images/photo_real_512x512.pgm");
            PGMImage *t1 = pgm_load("tests/images/tiny_1x1.pgm");
            PGMImage *t3 = pgm_load("tests/images/tiny_3x3.pgm");
            if (!clean || !t1 || !t3) {
                q_fail++;
            } else {
                int w = clean->width, h = clean->height;
                QualityMetrics m;

                /* 1. Identical images: MSE=0, PSNR=inf, SSIM=1.0 */
                if (quality_compare(clean, clean, &m) != 0 ||
                    m.mse != 0.0 || !isinf(m.psnr_db) || m.ssim != 1.0 || !m.is_identical) {
                    q_fail++;
                }

                /* 2. Sub-8x8 global SSIM fallback */
                if (quality_compare(t1, t1, &m) != 0 || m.ssim != 1.0 || !isinf(m.psnr_db)) q_fail++;
                if (quality_compare(t3, t3, &m) != 0 || m.ssim != 1.0 || !isinf(m.psnr_db)) q_fail++;

                /* 3. Known MSE/PSNR: constant +10 shift on uniform 100 image -> MSE=100, PSNR=28.1308 dB */
                PGMImage *u1 = pgm_create(16, 16, 255);
                PGMImage *u2 = pgm_create(16, 16, 255);
                if (!u1 || !u2) {
                    q_fail++;
                } else {
                    memset(u1->data, 100, 256);
                    memset(u2->data, 110, 256);
                    double exp_psnr = 10.0 * log10((255.0 * 255.0) / 100.0);
                    if (quality_compare(u1, u2, &m) != 0 ||
                        fabs(m.mse - 100.0) > 1e-9 ||
                        fabs(m.psnr_db - exp_psnr) > 1e-6 ||
                        m.is_identical != 0) {
                        q_fail++;
                    }
                }
                pgm_free(u1);
                pgm_free(u2);

                /* 4. Scalar vs SSE2 vs AVX2 vs Fused equivalence via PSNR/SSIM */
                PGMImage *out_s = pgm_create(w, h, 255);
                PGMImage *out_v = pgm_create(w, h, 255);
                PGMImage *tmp = pgm_create(w, h, 255);
                if (!out_s || !out_v || !tmp) {
                    q_fail++;
                } else {
                    gaussian_scalar(clean->data, out_s->data, w, h, 0, h);
                    gaussian_simd(clean->data, out_v->data, w, h, 0, h);
                    if (quality_compare(out_s, out_v, &m) != 0 || !m.is_identical || m.ssim != 1.0) q_fail++;
                    if (cpu_supports_avx2()) {
                        gaussian_avx2(clean->data, out_v->data, w, h, 0, h);
                        if (quality_compare(out_s, out_v, &m) != 0 || !m.is_identical || m.ssim != 1.0) q_fail++;
                    }
                    FilterPipeline pe;
                    pipeline_init_photo_enhance(&pe, 15, 120);
                    pipeline_execute_mode(&pe, clean->data, out_s->data, tmp->data, w, h, 4, 0, NULL);
                    pipeline_execute_mode(&pe, clean->data, out_v->data, tmp->data, w, h, 4, 1, NULL);
                    if (quality_compare(out_s, out_v, &m) != 0 || !m.is_identical || m.ssim != 1.0) q_fail++;

                    /* 5. Auto-enhance moves degraded dark/bright images strictly closer to clean */
                    ref_bc(clean->data, tmp->data, w, h, 0, h, -65, 100);
                    QualityMetrics mb, ma;
                    quality_compare(clean, tmp, &mb);
                    adaptive_run(tmp, out_v, 4, 1, NULL, NULL);
                    quality_compare(clean, out_v, &ma);
                    if (!(ma.psnr_db > mb.psnr_db && ma.ssim > mb.ssim)) q_fail++;

                    ref_bc(clean->data, tmp->data, w, h, 0, h, +90, 100);
                    quality_compare(clean, tmp, &mb);
                    adaptive_run(tmp, out_v, 4, 1, NULL, NULL);
                    quality_compare(clean, out_v, &ma);
                    if (!(ma.psnr_db > mb.psnr_db && ma.ssim > mb.ssim)) q_fail++;

                    /* Blurred clean photo -> sharpen raises PSNR and SSIM */
                    ref_gauss(clean->data, tmp->data, w, h, 0, h);
                    quality_compare(clean, tmp, &mb);
                    adaptive_run(tmp, out_v, 4, 1, NULL, NULL);
                    quality_compare(clean, out_v, &ma);
                    if (!(ma.psnr_db > mb.psnr_db && ma.ssim > mb.ssim)) q_fail++;
                }
                pgm_free(out_s);
                pgm_free(out_v);
                pgm_free(tmp);
            }
            pgm_free(clean);
            pgm_free(t1);
            pgm_free(t3);
        }

        mt_pool_shutdown();
        if (q_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", q_fail);
            failures++;
        }

        /* Phase 19 Checkpoint: Error handling (bad pipelines, thread clamps, tiny images < threads) */
        printf("[TEST] phase19_errors_and_tiny_bands (bad syntax, thread clamps, h<T)... ");
        int p19_fail = 0;
        FilterPipeline p19;
        if (pipeline_parse("   ", 0, 100, &p19) == 0)            p19_fail++;
        if (pipeline_parse(",gauss", 0, 100, &p19) == 0)         p19_fail++;
        if (pipeline_parse("gauss,,sharpen", 0, 100, &p19) == 0) p19_fail++;
        if (pipeline_parse("gauss,invalid", 0, 100, &p19) == 0)  p19_fail++;

        /* Verify invalid thread count setters clamp safely into [1, MT_MAX_THREADS] */
        int orig_nt = mt_get_default_threads();
        mt_set_default_threads(0);
        if (mt_get_default_threads() < 1 || mt_get_default_threads() > MT_MAX_THREADS) p19_fail++;
        mt_set_default_threads(MT_MAX_THREADS + 100);
        if (mt_get_default_threads() != MT_MAX_THREADS) p19_fail++;
        mt_set_default_threads(orig_nt);

        /* Force guard=0 so images with height < nthreads exercise band clamping directly */
        static const struct { int w; int h; } kTiny[] = {
            {1, 1}, {1, 17}, {17, 1}, {2, 19}, {3, 3}
        };
        mt_set_small_threshold(0);
        filter_dispatch_init(SIMD_TIER_AUTO);
        for (size_t i = 0; i < sizeof(kTiny) / sizeof(kTiny[0]); i++) {
            PGMImage *src = pgm_create(kTiny[i].w, kTiny[i].h, 255);
            PGMImage *ref_o = pgm_create(kTiny[i].w, kTiny[i].h, 255);
            PGMImage *mt_o  = pgm_create(kTiny[i].w, kTiny[i].h, 255);
            if (!src || !ref_o || !mt_o) {
                pgm_free(src); pgm_free(ref_o); pgm_free(mt_o);
                p19_fail++;
                continue;
            }
            size_t total = (size_t)kTiny[i].w * (size_t)kTiny[i].h;
            for (size_t px = 0; px < total; px++) {
                src->data[px] = (uint8_t)((px * 37 + 13) & 0xFF);
            }
            ref_sobel(src->data, ref_o->data, kTiny[i].w, kTiny[i].h, 0, kTiny[i].h);
            run_filter_mt_ex(FILTER_SOBEL, src->data, mt_o->data,
                             kTiny[i].w, kTiny[i].h, 0, 100, 12);
            if (verify_exact("tiny_mt_sobel", mt_o, ref_o) != 0) p19_fail++;

            ref_gauss(src->data, ref_o->data, kTiny[i].w, kTiny[i].h, 0, kTiny[i].h);
            run_filter_mt_ex(FILTER_GAUSSIAN, src->data, mt_o->data,
                             kTiny[i].w, kTiny[i].h, 0, 100, 12);
            if (verify_exact("tiny_mt_gauss", mt_o, ref_o) != 0) p19_fail++;

            pgm_free(src); pgm_free(ref_o); pgm_free(mt_o);
        }
        mt_set_small_threshold(MT_DEFAULT_THRESHOLD);
        mt_pool_shutdown();
        if (p19_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", p19_fail);
            failures++;
        }

        printf("Note: All 5 filters, dispatch, MT, pipelines, fusion, analysis, adaptive, quality & error guards verified.\n");
    }

    printf("=== Summary: %zu/%zu image suites %s ===\n",
           num_cases - (size_t)(failures > (int)num_cases ? (int)num_cases : failures),
           num_cases, (failures == 0) ? "PASSED" : "FAILED");
    return (failures == 0) ? 0 : 1;
}
