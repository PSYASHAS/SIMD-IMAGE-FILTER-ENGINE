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
    EXEC_SIMD = 1
} ExecMode;

/* ============================================================================
 * x86-64 NASM Assembly Filter Routines
 *
 * Common signature:
 *   src    : pointer to input 8-bit grayscale pixel buffer
 *   dst    : pointer to output 8-bit grayscale pixel buffer (must not alias src)
 *   width  : image width in pixels (> 0)
 *   height : image height in pixels (> 0)
 * ========================================================================== */

/* 1. Pixel Inversion: dst[i] = 255 - src[i] */
void invert_scalar(const uint8_t *src, uint8_t *dst, int width, int height);
void invert_simd(const uint8_t *src, uint8_t *dst, int width, int height);

/* 2. Sobel Edge Detection (3x3 Gx/Gy gradient magnitude) */
void sobel_scalar(const uint8_t *src, uint8_t *dst, int width, int height);
void sobel_simd(const uint8_t *src, uint8_t *dst, int width, int height);

/* 3. Gaussian Smoothing (3x3 [1 2 1; 2 4 2; 1 2 1] / 16) */
void gaussian_scalar(const uint8_t *src, uint8_t *dst, int width, int height);
void gaussian_simd(const uint8_t *src, uint8_t *dst, int width, int height);

/* 4. Sharpening (3x3 [0 -1 0; -1 5 -1; 0 -1 0]) */
void sharpen_scalar(const uint8_t *src, uint8_t *dst, int width, int height);
void sharpen_simd(const uint8_t *src, uint8_t *dst, int width, int height);

/* 5. Brightness / Contrast adjustment
 *    brightness   : signed delta in [-255, 255]
 *    contrast_pct : scale percentage (100 = 1.0x, 150 = 1.5x, etc.)
 */
void brightness_contrast_scalar(const uint8_t *src, uint8_t *dst,
                                int width, int height,
                                int brightness, int contrast_pct);
void brightness_contrast_simd(const uint8_t *src, uint8_t *dst,
                              int width, int height,
                              int brightness, int contrast_pct);

#ifdef __cplusplus
}
#endif

#endif /* FILTERS_H */
