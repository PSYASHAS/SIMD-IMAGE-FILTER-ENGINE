#ifndef FILTERS_H
#define FILTERS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FILTER_INVERT = 1,
    FILTER_SOBEL = 2,
    FILTER_GAUSSIAN = 3,
    FILTER_SHARPEN = 4,
    FILTER_BRIGHTNESS_CONTRAST = 5
} FilterType;

typedef enum {
    EXEC_SCALAR = 0,
    EXEC_SIMD = 1,
    EXEC_AVX2 = 2
} ExecMode;

/* Runtime CPUID check: returns 1 if OS + CPU support AVX2, 0 otherwise */
int cpu_supports_avx2(void);

/* ============================================================================
 * x86-64 NASM Assembly Filter Routines
 *
 * System V AMD64 ABI (Ubuntu / WSL2 / Linux ELF64):
 *   void filter(const uint8_t *src, uint8_t *dst, int w, int h);
 *   Arguments arrive in:
 *     rdi = src (const uint8_t *)
 *     rsi = dst (uint8_t *, must not alias src)
 *     edx = w   (image width in pixels, > 0)
 *     ecx = h   (image height in pixels, > 0)
 *   (brightness_contrast_* also receives r8d = brightness, r9d = contrast_pct)
 * ========================================================================== */

/* 1. Pixel Inversion: dst[i] = 255 - src[i] */
void invert_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
void invert_simd(const uint8_t *src, uint8_t *dst, int w, int h);
void invert_simd_unaligned(const uint8_t *src, uint8_t *dst, int w, int h);
void invert_avx2(const uint8_t *src, uint8_t *dst, int w, int h);

/* 2. Sobel Edge Detection (3x3 Gx/Gy gradient magnitude) */
void sobel_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
void sobel_simd(const uint8_t *src, uint8_t *dst, int w, int h);
void sobel_avx2(const uint8_t *src, uint8_t *dst, int w, int h);

/* 3. Gaussian Smoothing (3x3 [1 2 1; 2 4 2; 1 2 1] / 16) */
void gaussian_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
void gaussian_simd(const uint8_t *src, uint8_t *dst, int w, int h);
void gaussian_avx2(const uint8_t *src, uint8_t *dst, int w, int h);

/* 4. Sharpening (3x3 [0 -1 0; -1 5 -1; 0 -1 0]) */
void sharpen_scalar(const uint8_t *src, uint8_t *dst, int w, int h);
void sharpen_simd(const uint8_t *src, uint8_t *dst, int w, int h);
void sharpen_avx2(const uint8_t *src, uint8_t *dst, int w, int h);

/* 5. Brightness / Contrast adjustment
 *    brightness   : signed delta in [-255, 255] (r8d)
 *    contrast_pct : scale percentage (100 = 1.0x, 150 = 1.5x, etc.) (r9d)
 */
void brightness_contrast_scalar(const uint8_t *src, uint8_t *dst,
                                int w, int h,
                                int brightness, int contrast_pct);
void brightness_contrast_simd(const uint8_t *src, uint8_t *dst,
                              int w, int h,
                              int brightness, int contrast_pct);
void brightness_contrast_avx2(const uint8_t *src, uint8_t *dst,
                              int w, int h,
                              int brightness, int contrast_pct);

#ifdef __cplusplus
}
#endif

#endif /* FILTERS_H */
