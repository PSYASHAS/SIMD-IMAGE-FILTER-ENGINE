#include "bench.h"
#include "filters.h"
#include "pgm.h"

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

static int test_pgm_parser_edge_cases(void) {
    int failures = 0;
    const char *tmp_path = "output/_test_header.pgm";

    printf("[TEST] pgm_header_comments & tricky pixels... ");
    /* Header with multiple # comments and raster starting with '#', '\n', ' ', 0, 255 */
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

    /* Negative validation cases: errors must be rejected cleanly (return NULL) */
    printf("[TEST] pgm_invalid_inputs (P2, maxval!=255, truncated)... ");
    const char *bad_cases[] = {
        "P2\n2 2\n255\n0 1 2 3\n",            /* ASCII PGM instead of P5 */
        "P5\n2 2\n128\n\x00\x01\x02\x03",     /* maxval != 255 */
        "P5\n2 2\n65535\n\x00\x01\x02\x03",   /* 16-bit maxval != 255 */
        "P5\n0 2\n255\n",                     /* zero width */
        "P5\n2 2\n255\n\x00\x01"              /* truncated pixel payload */
    };
    const size_t bad_lens[] = {
        21, 15, 17, 11, 13
    };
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
    if (pgm_load("tests/images/does_not_exist.pgm") != NULL) {
        bad_fail++;
    }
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

int main(void) {
    const size_t num_cases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    int failures = 0;

    printf("=== SIMD Image Filter Engine: Phase 0/1 Test Runner ===\n");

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

        /* 1. Phase 1 Checkpoint: Load and write back byte-identical */
        const char *tmp_path = "output/_test_roundtrip.pgm";
        PGMImage *reloaded = NULL;
        int case_fail = 0;

        if (pgm_save(tmp_path, src) != 0 || (reloaded = pgm_load(tmp_path)) == NULL) {
            fprintf(stderr, "  [FAIL] PGM round-trip I/O failed\n");
            case_fail++;
        } else {
            case_fail += verify_exact("pgm_roundtrip", reloaded, src);
            case_fail += verify_files_byte_identical(tc->input_path, tmp_path);
        }
        pgm_free(reloaded);
        remove(tmp_path);

        /* 2. Scalar vs Reference & SIMD vs Reference for invert */
        PGMImage *dst_scalar = pgm_create(src->width, src->height, src->maxval);
        PGMImage *dst_simd = pgm_create(src->width, src->height, src->maxval);
        if (!dst_scalar || !dst_simd) {
            fprintf(stderr, "  [FAIL] allocation failure\n");
            case_fail++;
        } else {
            invert_scalar(src->data, dst_scalar->data, src->width, src->height);
            invert_simd(src->data, dst_simd->data, src->width, src->height);
            case_fail += verify_exact("invert_scalar", dst_scalar, ref);
            case_fail += verify_exact("invert_simd", dst_simd, ref);

            /* 3. Smoke link check for upcoming filters (passthrough stubs) */
            PGMImage *dst_stub = pgm_create(src->width, src->height, src->maxval);
            if (!dst_stub) {
                case_fail++;
            } else {
                sobel_scalar(src->data, dst_stub->data, src->width, src->height);
                sobel_simd(src->data, dst_stub->data, src->width, src->height);
                gaussian_scalar(src->data, dst_stub->data, src->width, src->height);
                gaussian_simd(src->data, dst_stub->data, src->width, src->height);
                sharpen_scalar(src->data, dst_stub->data, src->width, src->height);
                sharpen_simd(src->data, dst_stub->data, src->width, src->height);
                brightness_contrast_scalar(src->data, dst_stub->data,
                                           src->width, src->height, 0, 100);
                brightness_contrast_simd(src->data, dst_stub->data,
                                         src->width, src->height, 0, 100);
                pgm_free(dst_stub);
            }
        }

        pgm_free(dst_scalar);
        pgm_free(dst_simd);
        pgm_free(src);
        pgm_free(ref);

        if (case_fail == 0) {
            printf("PASS\n");
        } else {
            printf("FAIL (%d check(s))\n", case_fail);
            failures++;
        }
    }

    failures += test_pgm_parser_edge_cases();

    printf("=== Summary: %zu/%zu image suites + parser/timing checks %s ===\n",
           num_cases, num_cases, (failures == 0) ? "PASSED" : "FAILED");
    return (failures == 0) ? 0 : 1;
}
