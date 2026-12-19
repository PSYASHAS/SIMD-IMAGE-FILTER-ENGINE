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
    EXEC_AVX2 = 2,
    EXEC_DISPATCH = 3,
    EXEC_MT = 4
} ExecMode;

/* Runtime CPUID checks:
 *   cpu_supports_sse2: CPUID leaf 1 EDX bit 26
 *   cpu_supports_avx2: CPUID leaf 1 OSXSAVE+AVX, XGETBV XCR0[2:1]==3, leaf 7 EBX bit 5
 */
int cpu_supports_sse2(void);
int cpu_supports_avx2(void);

typedef enum {
    SIMD_TIER_AUTO = -1,
    SIMD_TIER_SCALAR = 0,
    SIMD_TIER_SSE2 = 1,
    SIMD_TIER_AVX2 = 2
} SimdTier;

typedef void (*FilterFunc)(const uint8_t *src, uint8_t *dst,
                           int w, int h, int y_start, int y_end);
typedef void (*BCFilterFunc)(const uint8_t *src, uint8_t *dst,
                             int w, int h, int y_start, int y_end,
                             int brightness, int contrast_pct);

typedef struct {
    int initialized;
    SimdTier detected_tier;
    SimdTier active_tier;
    int is_forced;
    const char *active_name;
    FilterFunc invert;
    FilterFunc sobel;
    FilterFunc gaussian;
    FilterFunc sharpen;
    BCFilterFunc brightness_contrast;
} FilterDispatchTable;

extern FilterDispatchTable g_filter_dispatch;

/* Populate g_filter_dispatch once at startup (AVX2 -> SSE2 -> Scalar) or via override.
 * Returns 0 on success, -1 if requested override is unsupported on this CPU (falls back). */
int filter_dispatch_init(SimdTier override_tier);
const char *filter_dispatch_tier_name(SimdTier tier);
void filter_dispatch_apply(FilterType filter,
                           const uint8_t *src, uint8_t *dst,
                           int w, int h, int y_start, int y_end,
                           int brightness, int contrast_pct);

/* ============================================================================
 * x86-64 NASM Assembly Filter Routines
 *
 * System V AMD64 ABI (Ubuntu / WSL2 / Linux ELF64):
 *   void filter(const uint8_t *src, uint8_t *dst,
 *               int w, int h, int y_start, int y_end);
 *   Arguments arrive in:
 *     rdi = src     (const uint8_t *)
 *     rsi = dst     (uint8_t *, must not alias src)
 *     edx = w       (image width in pixels, > 0)
 *     ecx = h       (image height in pixels, > 0)
 *     r8d = y_start (inclusive starting row index)
 *     r9d = y_end   (exclusive ending row index)
 *   (brightness_contrast_* also receives brightness at [rsp+8],
 *    contrast_pct at [rsp+16] on System V AMD64 ABI)
 * ========================================================================== */

/* 1. Pixel Inversion: dst[i] = 255 - src[i] */
void invert_scalar(const uint8_t *src, uint8_t *dst,
                   int w, int h, int y_start, int y_end);
void invert_simd(const uint8_t *src, uint8_t *dst,
                 int w, int h, int y_start, int y_end);
void invert_simd_unaligned(const uint8_t *src, uint8_t *dst,
                           int w, int h, int y_start, int y_end);
void invert_avx2(const uint8_t *src, uint8_t *dst,
                 int w, int h, int y_start, int y_end);

/* 2. Sobel Edge Detection (3x3 Gx/Gy gradient magnitude) */
void sobel_scalar(const uint8_t *src, uint8_t *dst,
                  int w, int h, int y_start, int y_end);
void sobel_simd(const uint8_t *src, uint8_t *dst,
                int w, int h, int y_start, int y_end);
void sobel_avx2(const uint8_t *src, uint8_t *dst,
                int w, int h, int y_start, int y_end);

/* 3. Gaussian Smoothing (3x3 [1 2 1; 2 4 2; 1 2 1] / 16) */
void gaussian_scalar(const uint8_t *src, uint8_t *dst,
                     int w, int h, int y_start, int y_end);
void gaussian_simd(const uint8_t *src, uint8_t *dst,
                   int w, int h, int y_start, int y_end);
void gaussian_avx2(const uint8_t *src, uint8_t *dst,
                   int w, int h, int y_start, int y_end);

/* 4. Sharpening (3x3 [0 -1 0; -1 5 -1; 0 -1 0]) */
void sharpen_scalar(const uint8_t *src, uint8_t *dst,
                    int w, int h, int y_start, int y_end);
void sharpen_simd(const uint8_t *src, uint8_t *dst,
                  int w, int h, int y_start, int y_end);
void sharpen_avx2(const uint8_t *src, uint8_t *dst,
                  int w, int h, int y_start, int y_end);

/* 5. Brightness / Contrast adjustment
 *    brightness   : signed delta in [-255, 255]
 *    contrast_pct : scale percentage (100 = 1.0x, 150 = 1.5x, etc.)
 */
void brightness_contrast_scalar(const uint8_t *src, uint8_t *dst,
                                int w, int h, int y_start, int y_end,
                                int brightness, int contrast_pct);
void brightness_contrast_simd(const uint8_t *src, uint8_t *dst,
                              int w, int h, int y_start, int y_end,
                              int brightness, int contrast_pct);
void brightness_contrast_avx2(const uint8_t *src, uint8_t *dst,
                              int w, int h, int y_start, int y_end,
                              int brightness, int contrast_pct);

/* 6. Phase 14 Filter Fusion Kernels (register-fused & L1 row-level SIMD) */
void gaussian_bc_fused_simd(const uint8_t *src, uint8_t *dst,
                            int w, int h, int y_start, int y_end,
                            int brightness, int contrast_pct);
void gaussian_row_simd(const uint8_t *r0, const uint8_t *r1,
                       const uint8_t *r2, uint8_t *out, int w);
void sharpen_row_simd(const uint8_t *r0, const uint8_t *r1,
                      const uint8_t *r2, uint8_t *out, int w);

#ifdef __cplusplus
}
#endif

#endif /* FILTERS_H */
