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

int main(void) {
    const size_t num_cases = sizeof(kTestCases) / sizeof(kTestCases[0]);
    int failures = 0;

    printf("=== SIMD Image Filter Engine: Phase 0 Test Runner ===\n");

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

        /* 1. PGM save/reload round-trip */
        const char *tmp_path = "output/_test_roundtrip.pgm";
        PGMImage *reloaded = NULL;
        int case_fail = 0;

        if (pgm_save(tmp_path, src) != 0 || (reloaded = pgm_load(tmp_path)) == NULL) {
            fprintf(stderr, "  [FAIL] PGM round-trip I/O failed\n");
            case_fail++;
        } else {
            case_fail += verify_exact("pgm_roundtrip", reloaded, src);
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

            /* 3. Phase 0 smoke link check for upcoming filters (passthrough stubs) */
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

    printf("=== Summary: %zu/%zu test cases passed ===\n",
           num_cases - (size_t)failures, num_cases);
    return (failures == 0) ? 0 : 1;
}
