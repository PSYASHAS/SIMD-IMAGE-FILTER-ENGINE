#include "ref_filters.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static inline uint8_t clamp_u8(int v) {
    if (v < 0) {
        return 0;
    }
    if (v > 255) {
        return 255;
    }
    return (uint8_t)v;
}

static inline int iabs(int v) {
    return (v < 0) ? -v : v;
}

static inline int clamp_band(int w, int h, int *y_start, int *y_end) {
    if (w <= 0 || h <= 0) {
        return 0;
    }
    int ys = (*y_start < 0) ? 0 : *y_start;
    int ye = (*y_end > h) ? h : *y_end;
    if (ys >= ye) {
        return 0;
    }
    *y_start = ys;
    *y_end = ye;
    return 1;
}

static inline void handle_copy_border_band(const uint8_t *src, uint8_t *dst,
                                           size_t stride, int h,
                                           int y_start, int y_end) {
    if (y_start == 0) {
        memcpy(dst, src, stride);
    }
    if (y_end == h) {
        size_t bot = (size_t)(h - 1) * stride;
        memcpy(dst + bot, src + bot, stride);
    }
}

void ref_invert(const uint8_t *src, uint8_t *dst,
                int w, int h, int y_start, int y_end) {
    if (!src || !dst || !clamp_band(w, h, &y_start, &y_end)) {
        return;
    }
    size_t stride = (size_t)w;
    size_t off = (size_t)y_start * stride;
    size_t count = (size_t)(y_end - y_start) * stride;
    for (size_t i = 0; i < count; i++) {
        dst[off + i] = (uint8_t)(255 - src[off + i]);
    }
}

void ref_sobel(const uint8_t *src, uint8_t *dst,
               int w, int h, int y_start, int y_end) {
    if (!src || !dst || !clamp_band(w, h, &y_start, &y_end)) {
        return;
    }
    size_t stride = (size_t)w;

    /* Zero border policy: no valid 3x3 gradient on global perimeter or sub-3x3 */
    if (w < 3 || h < 3) {
        memset(dst + (size_t)y_start * stride, 0,
               (size_t)(y_end - y_start) * stride);
        return;
    }

    if (y_start == 0) {
        memset(dst, 0, stride);
    }
    if (y_end == h) {
        memset(dst + (size_t)(h - 1) * stride, 0, stride);
    }

    int y_in_start = (y_start > 1) ? y_start : 1;
    int y_in_end = (y_end < h - 1) ? y_end : (h - 1);
    for (int y = y_in_start; y < y_in_end; y++) {
        const uint8_t *r0 = src + (size_t)(y - 1) * stride;
        const uint8_t *r1 = src + (size_t)y * stride;
        const uint8_t *r2 = src + (size_t)(y + 1) * stride;
        uint8_t *out = dst + (size_t)y * stride;

        out[0] = 0;
        out[w - 1] = 0;

        for (int x = 1; x < w - 1; x++) {
            int p00 = r0[x - 1], p01 = r0[x], p02 = r0[x + 1];
            int p10 = r1[x - 1],              p12 = r1[x + 1];
            int p20 = r2[x - 1], p21 = r2[x], p22 = r2[x + 1];

            int gx = (-p00 + p02) + (-2 * p10 + 2 * p12) + (-p20 + p22);
            int gy = (-p00 - 2 * p01 - p02) + (p20 + 2 * p21 + p22);

            out[x] = clamp_u8(iabs(gx) + iabs(gy));
        }
    }
}

void ref_gauss(const uint8_t *src, uint8_t *dst,
               int w, int h, int y_start, int y_end) {
    if (!src || !dst || !clamp_band(w, h, &y_start, &y_end)) {
        return;
    }
    size_t stride = (size_t)w;

    /* Copy border policy: preserve global boundary pixels */
    if (w < 3 || h < 3) {
        size_t off = (size_t)y_start * stride;
        memcpy(dst + off, src + off, (size_t)(y_end - y_start) * stride);
        return;
    }

    handle_copy_border_band(src, dst, stride, h, y_start, y_end);

    int y_in_start = (y_start > 1) ? y_start : 1;
    int y_in_end = (y_end < h - 1) ? y_end : (h - 1);
    for (int y = y_in_start; y < y_in_end; y++) {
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

void ref_sharpen(const uint8_t *src, uint8_t *dst,
                 int w, int h, int y_start, int y_end) {
    if (!src || !dst || !clamp_band(w, h, &y_start, &y_end)) {
        return;
    }
    size_t stride = (size_t)w;

    /* Copy border policy: preserve global boundary pixels */
    if (w < 3 || h < 3) {
        size_t off = (size_t)y_start * stride;
        memcpy(dst + off, src + off, (size_t)(y_end - y_start) * stride);
        return;
    }

    handle_copy_border_band(src, dst, stride, h, y_start, y_end);

    int y_in_start = (y_start > 1) ? y_start : 1;
    int y_in_end = (y_end < h - 1) ? y_end : (h - 1);
    for (int y = y_in_start; y < y_in_end; y++) {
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

void ref_bc(const uint8_t *src, uint8_t *dst,
            int w, int h, int y_start, int y_end,
            int brightness, int contrast_pct) {
    if (!src || !dst || !clamp_band(w, h, &y_start, &y_end)) {
        return;
    }
    size_t stride = (size_t)w;
    size_t off = (size_t)y_start * stride;
    size_t count = (size_t)(y_end - y_start) * stride;
    for (size_t i = 0; i < count; i++) {
        int centered = (int)src[off + i] - 128;
        int val = (centered * contrast_pct) / 100 + 128 + brightness;
        dst[off + i] = clamp_u8(val);
    }
}
