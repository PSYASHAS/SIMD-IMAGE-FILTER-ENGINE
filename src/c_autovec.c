#include "c_autovec.h"

#include <stddef.h>
#include <string.h>

static inline uint8_t clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static inline int iabs(int v) {
    return (v < 0) ? -v : v;
}

void autovec_invert(const uint8_t *restrict src, uint8_t *restrict dst, int w, int h) {
    if (!src || !dst || w <= 0 || h <= 0) return;
    size_t total = (size_t)w * (size_t)h;
    for (size_t i = 0; i < total; i++) {
        dst[i] = (uint8_t)(255 - src[i]);
    }
}

void autovec_sobel(const uint8_t *restrict src, uint8_t *restrict dst, int w, int h) {
    if (!src || !dst || w <= 0 || h <= 0) return;
    size_t stride = (size_t)w;
    if (w < 3 || h < 3) {
        memset(dst, 0, stride * (size_t)h);
        return;
    }
    memset(dst, 0, stride);
    memset(dst + (size_t)(h - 1) * stride, 0, stride);

    for (int y = 1; y < h - 1; y++) {
        const uint8_t *r0 = src + (size_t)(y - 1) * stride;
        const uint8_t *r1 = src + (size_t)y * stride;
        const uint8_t *r2 = src + (size_t)(y + 1) * stride;
        uint8_t *out = dst + (size_t)y * stride;
        out[0] = 0;
        out[w - 1] = 0;
        for (int x = 1; x < w - 1; x++) {
            int gx = (-r0[x - 1] + r0[x + 1])
                   + (-2 * r1[x - 1] + 2 * r1[x + 1])
                   + (-r2[x - 1] + r2[x + 1]);
            int gy = (-r0[x - 1] - 2 * r0[x] - r0[x + 1])
                   + (r2[x - 1] + 2 * r2[x] + r2[x + 1]);
            out[x] = clamp_u8(iabs(gx) + iabs(gy));
        }
    }
}

void autovec_gauss(const uint8_t *restrict src, uint8_t *restrict dst, int w, int h) {
    if (!src || !dst || w <= 0 || h <= 0) return;
    size_t stride = (size_t)w;
    if (w < 3 || h < 3) {
        memcpy(dst, src, stride * (size_t)h);
        return;
    }
    memcpy(dst, src, stride);
    memcpy(dst + (size_t)(h - 1) * stride, src + (size_t)(h - 1) * stride, stride);

    for (int y = 1; y < h - 1; y++) {
        const uint8_t *r0 = src + (size_t)(y - 1) * stride;
        const uint8_t *r1 = src + (size_t)y * stride;
        const uint8_t *r2 = src + (size_t)(y + 1) * stride;
        uint8_t *out = dst + (size_t)y * stride;
        out[0] = r1[0];
        out[w - 1] = r1[w - 1];
        for (int x = 1; x < w - 1; x++) {
            int sum = r0[x - 1] + 2 * r0[x] + r0[x + 1]
                    + 2 * r1[x - 1] + 4 * r1[x] + 2 * r1[x + 1]
                    + r2[x - 1] + 2 * r2[x] + r2[x + 1];
            out[x] = (uint8_t)(sum >> 4);
        }
    }
}

void autovec_sharpen(const uint8_t *restrict src, uint8_t *restrict dst, int w, int h) {
    if (!src || !dst || w <= 0 || h <= 0) return;
    size_t stride = (size_t)w;
    if (w < 3 || h < 3) {
        memcpy(dst, src, stride * (size_t)h);
        return;
    }
    memcpy(dst, src, stride);
    memcpy(dst + (size_t)(h - 1) * stride, src + (size_t)(h - 1) * stride, stride);

    for (int y = 1; y < h - 1; y++) {
        const uint8_t *r0 = src + (size_t)(y - 1) * stride;
        const uint8_t *r1 = src + (size_t)y * stride;
        const uint8_t *r2 = src + (size_t)(y + 1) * stride;
        uint8_t *out = dst + (size_t)y * stride;
        out[0] = r1[0];
        out[w - 1] = r1[w - 1];
        for (int x = 1; x < w - 1; x++) {
            int val = 5 * r1[x] - r0[x] - r1[x - 1] - r1[x + 1] - r2[x];
            out[x] = clamp_u8(val);
        }
    }
}

void autovec_bc(const uint8_t *restrict src, uint8_t *restrict dst, int w, int h,
                int brightness, int contrast_pct) {
    if (!src || !dst || w <= 0 || h <= 0) return;
    size_t total = (size_t)w * (size_t)h;
    for (size_t i = 0; i < total; i++) {
        int centered = (int)src[i] - 128;
        int val = (centered * contrast_pct) / 100 + 128 + brightness;
        dst[i] = clamp_u8(val);
    }
}
