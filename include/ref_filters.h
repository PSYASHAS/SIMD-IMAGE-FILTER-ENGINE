#ifndef REF_FILTERS_H
#define REF_FILTERS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * C Reference Implementations (Ground Truth for Byte-Exact ASM Verification)
 *
 * Border Policy (for 3x3 kernels):
 *   - ref_sobel  : Zero border (dst = 0 on 1px perimeter, or all pixels if w<3 || h<3)
 *   - ref_gauss  : Copy border (dst = src on 1px perimeter, or all pixels if w<3 || h<3)
 *   - ref_sharpen: Copy border (dst = src on 1px perimeter, or all pixels if w<3 || h<3)
 *
 * Exact Integer Formulas:
 *   1. ref_invert : dst[i] = 255 - src[i]
 *   2. ref_sobel  : gx = (-p00 + p02 - 2*p10 + 2*p12 - p20 + p22)
 *                   gy = (-p00 - 2*p01 - p02 + p20 + 2*p21 + p22)
 *                   dst = clamp_u8(|gx| + |gy|)
 *   3. ref_gauss  : sum = p00 + 2*p01 + p02 + 2*p10 + 4*p11 + 2*p12 + p20 + 2*p21 + p22
 *                   dst = (uint8_t)(sum >> 4)   [exact / 16]
 *   4. ref_sharpen: Kernel [0 -1 0; -1 5 -1; 0 -1 0]
 *                   dst = clamp_u8(5*p11 - p01 - p10 - p12 - p21)
 *   5. ref_bc     : val = (((int)src[i] - 128) * contrast_pct) / 100 + 128 + brightness
 *                   dst = clamp_u8(val)
 * ========================================================================== */

void ref_invert(const uint8_t *src, uint8_t *dst,
                int w, int h, int y_start, int y_end);
void ref_sobel(const uint8_t *src, uint8_t *dst,
               int w, int h, int y_start, int y_end);
void ref_gauss(const uint8_t *src, uint8_t *dst,
               int w, int h, int y_start, int y_end);
void ref_sharpen(const uint8_t *src, uint8_t *dst,
                 int w, int h, int y_start, int y_end);
void ref_bc(const uint8_t *src, uint8_t *dst,
            int w, int h, int y_start, int y_end,
            int brightness, int contrast_pct);

#ifdef __cplusplus
}
#endif

#endif /* REF_FILTERS_H */
