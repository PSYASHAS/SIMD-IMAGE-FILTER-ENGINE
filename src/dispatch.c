#include "filters.h"

#include <stddef.h>

FilterDispatchTable g_filter_dispatch = {0};

const char *filter_dispatch_tier_name(SimdTier tier) {
    switch (tier) {
        case SIMD_TIER_AVX2:   return "AVX2";
        case SIMD_TIER_SSE2:   return "SSE2";
        case SIMD_TIER_SCALAR: return "Scalar";
        case SIMD_TIER_AUTO:   return "Auto";
        default:               return "Unknown";
    }
}

int filter_dispatch_init(SimdTier override_tier) {
    int has_avx2 = cpu_supports_avx2();
    int has_sse2 = cpu_supports_sse2();

    SimdTier detected = SIMD_TIER_SCALAR;
    if (has_avx2) {
        detected = SIMD_TIER_AVX2;
    } else if (has_sse2) {
        detected = SIMD_TIER_SSE2;
    }

    int rc = 0;
    int forced = 0;
    SimdTier selected = detected;

    if (override_tier != SIMD_TIER_AUTO) {
        if (override_tier == SIMD_TIER_AVX2 && !has_avx2) {
            rc = -1;
        } else if (override_tier == SIMD_TIER_SSE2 && !has_sse2) {
            rc = -1;
        } else if (override_tier == SIMD_TIER_SCALAR ||
                   override_tier == SIMD_TIER_SSE2 ||
                   override_tier == SIMD_TIER_AVX2) {
            selected = override_tier;
            forced = 1;
        } else {
            rc = -1;
        }
    }

    g_filter_dispatch.initialized = 1;
    g_filter_dispatch.detected_tier = detected;
    g_filter_dispatch.active_tier = selected;
    g_filter_dispatch.is_forced = forced;
    g_filter_dispatch.active_name = filter_dispatch_tier_name(selected);

    if (selected == SIMD_TIER_AVX2) {
        g_filter_dispatch.invert              = invert_avx2;
        g_filter_dispatch.sobel               = sobel_avx2;
        g_filter_dispatch.gaussian            = gaussian_avx2;
        g_filter_dispatch.sharpen             = sharpen_avx2;
        g_filter_dispatch.brightness_contrast = brightness_contrast_avx2;
    } else if (selected == SIMD_TIER_SSE2) {
        g_filter_dispatch.invert              = invert_simd;
        g_filter_dispatch.sobel               = sobel_simd;
        g_filter_dispatch.gaussian            = gaussian_simd;
        g_filter_dispatch.sharpen             = sharpen_simd;
        g_filter_dispatch.brightness_contrast = brightness_contrast_simd;
    } else {
        g_filter_dispatch.invert              = invert_scalar;
        g_filter_dispatch.sobel               = sobel_scalar;
        g_filter_dispatch.gaussian            = gaussian_scalar;
        g_filter_dispatch.sharpen             = sharpen_scalar;
        g_filter_dispatch.brightness_contrast = brightness_contrast_scalar;
    }

    return rc;
}

void filter_dispatch_apply(FilterType filter,
                           const uint8_t *src, uint8_t *dst,
                           int w, int h, int y_start, int y_end,
                           int brightness, int contrast_pct) {
    if (!g_filter_dispatch.initialized) {
        filter_dispatch_init(SIMD_TIER_AUTO);
    }

    switch (filter) {
        case FILTER_INVERT:
            g_filter_dispatch.invert(src, dst, w, h, y_start, y_end);
            break;
        case FILTER_SOBEL:
            g_filter_dispatch.sobel(src, dst, w, h, y_start, y_end);
            break;
        case FILTER_GAUSSIAN:
            g_filter_dispatch.gaussian(src, dst, w, h, y_start, y_end);
            break;
        case FILTER_SHARPEN:
            g_filter_dispatch.sharpen(src, dst, w, h, y_start, y_end);
            break;
        case FILTER_BRIGHTNESS_CONTRAST:
            g_filter_dispatch.brightness_contrast(src, dst, w, h, y_start, y_end,
                                                  brightness, contrast_pct);
            break;
    }
}
