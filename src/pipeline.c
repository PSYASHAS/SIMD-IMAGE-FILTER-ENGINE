#include "pipeline.h"
#include "bench.h"
#include "mt.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int eq_ci(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return 0;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static char *trim_span(char *s) {
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

static inline uint8_t clamp_u8_int(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static inline int is_pointwise_filter(FilterType f) {
    return f == FILTER_INVERT || f == FILTER_BRIGHTNESS_CONTRAST;
}

static inline int is_conv_filter(FilterType f) {
    return f == FILTER_GAUSSIAN || f == FILTER_SHARPEN || f == FILTER_SOBEL;
}

static void build_composed_lut(const PipelineStage *stages, int start, int end_incl,
                               uint8_t lut[256]) {
    for (int x = 0; x < 256; x++) {
        int val = x;
        for (int s = start; s <= end_incl; s++) {
            if (stages[s].filter == FILTER_INVERT) {
                val = 255 - val;
            } else if (stages[s].filter == FILTER_BRIGHTNESS_CONTRAST) {
                int centered = val - 128;
                val = (centered * stages[s].contrast_pct) / 100 + 128 + stages[s].brightness;
                if (val < 0) val = 0;
                else if (val > 255) val = 255;
            }
        }
        lut[x] = (uint8_t)val;
    }
}

/* --------------------------------------------------------------------------
 * Scalar row fallbacks for fused passes when user forces --force scalar
 * -------------------------------------------------------------------------- */
static void gaussian_row_scalar(const uint8_t *r0, const uint8_t *r1,
                                const uint8_t *r2, uint8_t *out, int w) {
    if (w < 3) {
        memcpy(out, r1, (size_t)w);
        return;
    }
    out[0] = r1[0];
    out[w - 1] = r1[w - 1];
    for (int x = 1; x < w - 1; x++) {
        int sum = r0[x - 1] + 2 * r0[x] + r0[x + 1]
                + 2 * r1[x - 1] + 4 * r1[x] + 2 * r1[x + 1]
                + r2[x - 1] + 2 * r2[x] + r2[x + 1];
        out[x] = (uint8_t)(sum >> 4);
    }
}

static void sharpen_row_scalar(const uint8_t *r0, const uint8_t *r1,
                               const uint8_t *r2, uint8_t *out, int w) {
    if (w < 3) {
        memcpy(out, r1, (size_t)w);
        return;
    }
    out[0] = r1[0];
    out[w - 1] = r1[w - 1];
    for (int x = 1; x < w - 1; x++) {
        int val = 5 * r1[x] - r0[x] - r1[x - 1] - r1[x + 1] - r2[x];
        out[x] = clamp_u8_int(val);
    }
}

static void sobel_row_scalar(const uint8_t *r0, const uint8_t *r1,
                             const uint8_t *r2, uint8_t *out, int w) {
    if (w < 3) {
        memset(out, 0, (size_t)w);
        return;
    }
    out[0] = 0;
    out[w - 1] = 0;
    for (int x = 1; x < w - 1; x++) {
        int gx = (-r0[x - 1] + r0[x + 1])
               + (-2 * r1[x - 1] + 2 * r1[x + 1])
               + (-r2[x - 1] + r2[x + 1]);
        int gy = (-r0[x - 1] - 2 * r0[x] - r0[x + 1])
               + (r2[x - 1] + 2 * r2[x] + r2[x + 1]);
        int ax = (gx < 0) ? -gx : gx;
        int ay = (gy < 0) ? -gy : gy;
        out[x] = clamp_u8_int(ax + ay);
    }
}

static inline void apply_lut_span(uint8_t *buf, int w, const uint8_t *lut) {
    if (!lut) {
        return;
    }
    int x = 0;
    for (; x + 4 <= w; x += 4) {
        buf[x + 0] = lut[buf[x + 0]];
        buf[x + 1] = lut[buf[x + 1]];
        buf[x + 2] = lut[buf[x + 2]];
        buf[x + 3] = lut[buf[x + 3]];
    }
    for (; x < w; x++) {
        buf[x] = lut[buf[x]];
    }
}

/* --------------------------------------------------------------------------
 * Fused Pass Worker 1: Point-wise LUT pass (collapses N pointwise stages)
 * -------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int w;
    uint8_t lut[256];
} FusedLutCtx;

static void fused_lut_band_worker(int y_start, int y_end, void *ctx) {
    const FusedLutCtx *c = (const FusedLutCtx *)ctx;
    size_t stride = (size_t)c->w;
    size_t off = (size_t)y_start * stride;
    size_t count = (size_t)(y_end - y_start) * stride;
    const uint8_t *s = c->src + off;
    uint8_t *d = c->dst + off;
    const uint8_t *lut = c->lut;

    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        d[i + 0] = lut[s[i + 0]];
        d[i + 1] = lut[s[i + 1]];
        d[i + 2] = lut[s[i + 2]];
        d[i + 3] = lut[s[i + 3]];
        d[i + 4] = lut[s[i + 4]];
        d[i + 5] = lut[s[i + 5]];
        d[i + 6] = lut[s[i + 6]];
        d[i + 7] = lut[s[i + 7]];
    }
    for (; i < count; i++) {
        d[i] = lut[s[i]];
    }
}

/* --------------------------------------------------------------------------
 * Fused Pass Worker 2: Gaussian + Brightness/Contrast (register-fused ASM)
 * -------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int w;
    int h;
    int brightness;
    int contrast_pct;
} FusedGaussBcCtx;

static void fused_gauss_bc_band_worker(int y_start, int y_end, void *ctx) {
    const FusedGaussBcCtx *c = (const FusedGaussBcCtx *)ctx;
    gaussian_bc_fused_simd(c->src, c->dst, c->w, c->h, y_start, y_end,
                           c->brightness, c->contrast_pct);
}

/* --------------------------------------------------------------------------
 * Fused Pass Worker 3: Generic Convolution + Point-wise LUT (L1 row buffer)
 * -------------------------------------------------------------------------- */
typedef struct {
    FilterType conv;
    const uint8_t *src;
    uint8_t *dst;
    int w;
    int h;
    int use_simd;
    uint8_t lut[256];
} FusedConvLutCtx;

static void fused_conv_lut_band_worker(int y_start, int y_end, void *ctx) {
    const FusedConvLutCtx *c = (const FusedConvLutCtx *)ctx;
    int w = c->w, h = c->h;
    size_t stride = (size_t)w;

    if (w < 3 || h < 3) {
        if (c->conv == FILTER_SOBEL) {
            uint8_t z = c->lut[0];
            size_t off = (size_t)y_start * stride;
            memset(c->dst + off, z, (size_t)(y_end - y_start) * stride);
        } else {
            for (int y = y_start; y < y_end; y++) {
                const uint8_t *sr = c->src + (size_t)y * stride;
                uint8_t *dr = c->dst + (size_t)y * stride;
                for (int x = 0; x < w; x++) {
                    dr[x] = c->lut[sr[x]];
                }
            }
        }
        return;
    }

    if (y_start == 0) {
        if (c->conv == FILTER_SOBEL) {
            memset(c->dst, c->lut[0], stride);
        } else {
            for (int x = 0; x < w; x++) {
                c->dst[x] = c->lut[c->src[x]];
            }
        }
    }
    if (y_end == h) {
        size_t bot = (size_t)(h - 1) * stride;
        if (c->conv == FILTER_SOBEL) {
            memset(c->dst + bot, c->lut[0], stride);
        } else {
            const uint8_t *sr = c->src + bot;
            uint8_t *dr = c->dst + bot;
            for (int x = 0; x < w; x++) {
                dr[x] = c->lut[sr[x]];
            }
        }
    }

    int y_in0 = (y_start > 1) ? y_start : 1;
    int y_in1 = (y_end < h - 1) ? y_end : (h - 1);
    for (int y = y_in0; y < y_in1; y++) {
        const uint8_t *r0 = c->src + (size_t)(y - 1) * stride;
        const uint8_t *r1 = c->src + (size_t)y * stride;
        const uint8_t *r2 = c->src + (size_t)(y + 1) * stride;
        uint8_t *dr = c->dst + (size_t)y * stride;

        if (c->conv == FILTER_GAUSSIAN) {
            if (c->use_simd) gaussian_row_simd(r0, r1, r2, dr, w);
            else             gaussian_row_scalar(r0, r1, r2, dr, w);
        } else if (c->conv == FILTER_SHARPEN) {
            if (c->use_simd) sharpen_row_simd(r0, r1, r2, dr, w);
            else             sharpen_row_scalar(r0, r1, r2, dr, w);
        } else {
            sobel_row_scalar(r0, r1, r2, dr, w);
        }
        apply_lut_span(dr, w, c->lut);
    }
}

/* --------------------------------------------------------------------------
 * Fused Pass Worker 4: 3-Row Rolling Window Gaussian -> [LUT] -> Sharpen
 * Reads src in 1 streaming sweep, keeps 3 intermediate rows strictly in L1
 * cache (zero full-size intermediate DRAM buffer), and stores sharpened dst.
 * -------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int w;
    int h;
    int use_simd;
    int has_lut;
    int use_pw_simd;
    int pw_count;
    PipelineStage pw_stages[PIPELINE_MAX_STAGES];
    uint8_t lut[256];
} FusedRollingCtx;

static void apply_pw_row_in_place(const FusedRollingCtx *c, uint8_t *out) {
    if (c->use_pw_simd) {
        /* Execute pointwise stages on the hot L1 row via dispatched SIMD/AVX2
         * kernels (32 px/iter brightness, 16 px/iter contrast) instead of
         * serial scalar byte-by-byte LUT lookups. */
        for (int i = 0; i < c->pw_count; i++) {
            const PipelineStage *st = &c->pw_stages[i];
            if (st->filter == FILTER_INVERT) {
                g_filter_dispatch.invert(out, out, c->w, 1, 0, 1);
            } else {
                g_filter_dispatch.brightness_contrast(out, out, c->w, 1, 0, 1,
                                                      st->brightness, st->contrast_pct);
            }
        }
    } else {
        apply_lut_span(out, c->w, c->lut);
    }
}

static void eval_gauss_pw_row(const FusedRollingCtx *c, int row, uint8_t *out) {
    size_t stride = (size_t)c->w;
    if (c->w < 3 || c->h < 3 || row == 0 || row == c->h - 1) {
        const uint8_t *sr = c->src + (size_t)row * stride;
        if (c->has_lut) {
            if (c->use_pw_simd) {
                memcpy(out, sr, stride);
                apply_pw_row_in_place(c, out);
            } else {
                for (int x = 0; x < c->w; x++) {
                    out[x] = c->lut[sr[x]];
                }
            }
        } else {
            memcpy(out, sr, stride);
        }
        return;
    }

    const uint8_t *r0 = c->src + (size_t)(row - 1) * stride;
    const uint8_t *r1 = c->src + (size_t)row * stride;
    const uint8_t *r2 = c->src + (size_t)(row + 1) * stride;
    if (c->use_simd) gaussian_row_simd(r0, r1, r2, out, c->w);
    else             gaussian_row_scalar(r0, r1, r2, out, c->w);
    if (c->has_lut) {
        apply_pw_row_in_place(c, out);
    }
}

static void fused_rolling_band_worker(int y_start, int y_end, void *ctx) {
    const FusedRollingCtx *c = (const FusedRollingCtx *)ctx;
    int w = c->w, h = c->h;
    size_t stride = (size_t)w;

    if (w < 3 || h < 3) {
        for (int y = y_start; y < y_end; y++) {
            eval_gauss_pw_row(c, y, c->dst + (size_t)y * stride);
        }
        return;
    }

    if (y_start == 0) {
        eval_gauss_pw_row(c, 0, c->dst);
    }
    if (y_end == h) {
        eval_gauss_pw_row(c, h - 1, c->dst + (size_t)(h - 1) * stride);
    }

    int y_in0 = (y_start > 1) ? y_start : 1;
    int y_in1 = (y_end < h - 1) ? y_end : (h - 1);
    if (y_in0 >= y_in1) {
        return;
    }

    /* Stack-allocated 3-row L1 ring buffer up to w=4096; heap fallback only if huge */
    size_t row_bytes = ((size_t)w + 15U) & ~15U;
    uint8_t stack_ring[3 * 4096 + 16];
    uint8_t *heap_ring = NULL;
    uint8_t *ring_base = stack_ring;
    if (row_bytes > 4096U) {
        heap_ring = (uint8_t *)malloc(3 * row_bytes + 16U);
        if (!heap_ring) {
            return;
        }
        ring_base = heap_ring;
    }
    uintptr_t aligned_addr = ((uintptr_t)ring_base + 15U) & ~(uintptr_t)15U;
    uint8_t *ring[3] = {
        (uint8_t *)aligned_addr,
        (uint8_t *)aligned_addr + row_bytes,
        (uint8_t *)aligned_addr + 2 * row_bytes
    };

    /* Prime 2 rows in L1 ring before interior sharpen sweep */
    eval_gauss_pw_row(c, y_in0 - 1, ring[(y_in0 - 1) % 3]);
    eval_gauss_pw_row(c, y_in0,     ring[y_in0 % 3]);

    for (int y = y_in0; y < y_in1; y++) {
        uint8_t *g_prev = ring[(y - 1) % 3];
        uint8_t *g_curr = ring[y % 3];
        uint8_t *g_next = ring[(y + 1) % 3];
        eval_gauss_pw_row(c, y + 1, g_next);

        uint8_t *out = c->dst + (size_t)y * stride;
        if (c->use_simd) sharpen_row_simd(g_prev, g_curr, g_next, out, w);
        else             sharpen_row_scalar(g_prev, g_curr, g_next, out, w);
    }

    free(heap_ring);
}

/* --------------------------------------------------------------------------
 * Fused Pipeline Planner
 * -------------------------------------------------------------------------- */
typedef enum {
    FOP_SINGLE = 0,
    FOP_POINTWISE_LUT = 1,
    FOP_GAUSS_BC_REG = 2,
    FOP_CONV_LUT = 3,
    FOP_ROLLING_GAUSS_PW_SHARPEN = 4
} FusedOpKind;

typedef struct {
    FusedOpKind kind;
    int s_start;
    int s_end_incl;
} FusedOp;

typedef struct {
    FusedOp ops[PIPELINE_MAX_STAGES];
    int count;
    char desc[256];
} FusedPlan;

static void append_desc(char *dst, size_t cap, const char *part) {
    size_t cur = strlen(dst);
    if (cur > 0 && cur + 4 < cap) {
        snprintf(dst + cur, cap - cur, " -> %s", part);
    } else if (cur == 0) {
        snprintf(dst, cap, "%s", part);
    }
}

static void build_fused_plan(const FilterPipeline *p, FusedPlan *plan) {
    memset(plan, 0, sizeof(*plan));
    int i = 0;
    while (i < p->count) {
        /* Pattern A (Advanced): Gaussian + [0..N pointwise] + Sharpen (rolling L1 window) */
        if (p->stages[i].filter == FILTER_GAUSSIAN) {
            int j = i + 1;
            while (j < p->count && is_pointwise_filter(p->stages[j].filter)) {
                j++;
            }
            if (j < p->count && p->stages[j].filter == FILTER_SHARPEN) {
                plan->ops[plan->count++] = (FusedOp){FOP_ROLLING_GAUSS_PW_SHARPEN, i, j};
                append_desc(plan->desc, sizeof(plan->desc),
                            (j == i + 1) ? "fused_rolling(gauss+sharpen)"
                                         : "fused_rolling(gauss+pw+sharpen)");
                i = j + 1;
                continue;
            }
        }

        /* Pattern B: Convolution + [1..N pointwise] */
        if (is_conv_filter(p->stages[i].filter) && i + 1 < p->count &&
            is_pointwise_filter(p->stages[i + 1].filter)) {
            int j = i + 1;
            while (j + 1 < p->count && is_pointwise_filter(p->stages[j + 1].filter)) {
                j++;
            }
            if (j == i + 1 && p->stages[i].filter == FILTER_GAUSSIAN &&
                p->stages[i + 1].filter == FILTER_BRIGHTNESS_CONTRAST) {
                plan->ops[plan->count++] = (FusedOp){FOP_GAUSS_BC_REG, i, j};
                append_desc(plan->desc, sizeof(plan->desc), "fused_reg(gauss+bc)");
            } else {
                plan->ops[plan->count++] = (FusedOp){FOP_CONV_LUT, i, j};
                append_desc(plan->desc, sizeof(plan->desc), "fused(conv+lut)");
            }
            i = j + 1;
            continue;
        }

        /* Pattern C: 2+ consecutive point-wise stages (LUT fusion) */
        if (is_pointwise_filter(p->stages[i].filter) && i + 1 < p->count &&
            is_pointwise_filter(p->stages[i + 1].filter)) {
            int j = i + 1;
            while (j + 1 < p->count && is_pointwise_filter(p->stages[j + 1].filter)) {
                j++;
            }
            plan->ops[plan->count++] = (FusedOp){FOP_POINTWISE_LUT, i, j};
            append_desc(plan->desc, sizeof(plan->desc), "fused_lut(pointwise)");
            i = j + 1;
            continue;
        }

        /* Standalone single stage */
        plan->ops[plan->count++] = (FusedOp){FOP_SINGLE, i, i};
        append_desc(plan->desc, sizeof(plan->desc),
                    p->stages[i].label ? p->stages[i].label : "stage");
        i++;
    }
}

/* --------------------------------------------------------------------------
 * Public Pipeline API
 * -------------------------------------------------------------------------- */
void pipeline_init_photo_enhance(FilterPipeline *p, int brightness, int contrast_pct) {
    if (!p) {
        return;
    }
    memset(p, 0, sizeof(*p));
    p->preset_name = "photo-enhance";
    p->count = 4;

    p->stages[0] = (PipelineStage){FILTER_GAUSSIAN, 0, 100, "noise_reduction(gauss)"};
    p->stages[1] = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, brightness, 100, "brightness"};
    p->stages[2] = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, 0, contrast_pct, "contrast"};
    p->stages[3] = (PipelineStage){FILTER_SHARPEN, 0, 100, "sharpen"};
}

static int parse_stage_token(const char *tok, int brightness, int contrast_pct,
                             PipelineStage *st) {
    if (eq_ci(tok, "invert") || eq_ci(tok, "inv")) {
        *st = (PipelineStage){FILTER_INVERT, 0, 100, "invert"};
        return 0;
    }
    if (eq_ci(tok, "sobel") || eq_ci(tok, "edge")) {
        *st = (PipelineStage){FILTER_SOBEL, 0, 100, "sobel"};
        return 0;
    }
    if (eq_ci(tok, "gauss") || eq_ci(tok, "gaussian") ||
        eq_ci(tok, "blur") || eq_ci(tok, "noise_reduction")) {
        *st = (PipelineStage){FILTER_GAUSSIAN, 0, 100, "gauss"};
        return 0;
    }
    if (eq_ci(tok, "sharpen") || eq_ci(tok, "sharp")) {
        *st = (PipelineStage){FILTER_SHARPEN, 0, 100, "sharpen"};
        return 0;
    }
    if (eq_ci(tok, "bc")) {
        *st = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, brightness, contrast_pct, "bc"};
        return 0;
    }
    if (eq_ci(tok, "brightness")) {
        *st = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, brightness, 100, "brightness"};
        return 0;
    }
    if (eq_ci(tok, "contrast")) {
        *st = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, 0, contrast_pct, "contrast"};
        return 0;
    }
    return -1;
}

int pipeline_parse(const char *spec, int brightness, int contrast_pct,
                   FilterPipeline *out) {
    if (!spec || !out) {
        return -1;
    }

    size_t len = strlen(spec);
    if (len == 0 || len >= 512) {
        return -1;
    }

    char copy[512];
    memcpy(copy, spec, len + 1);
    char *trimmed = trim_span(copy);
    if (trimmed[0] == '\0') {
        return -1;
    }

    if (eq_ci(trimmed, "photo-enhance") || eq_ci(trimmed, "photo_enhance") ||
        eq_ci(trimmed, "preset")) {
        pipeline_init_photo_enhance(out, brightness, contrast_pct);
        return 0;
    }

    memset(out, 0, sizeof(*out));
    out->preset_name = NULL;

    char *cursor = trimmed;
    for (;;) {
        char *comma = strchr(cursor, ',');
        if (comma) {
            *comma = '\0';
        }
        char *tok = trim_span(cursor);
        if (tok[0] == '\0' || out->count >= PIPELINE_MAX_STAGES) {
            return -1;
        }
        if (parse_stage_token(tok, brightness, contrast_pct,
                              &out->stages[out->count]) != 0) {
            return -1;
        }
        out->count++;
        if (!comma) {
            break;
        }
        cursor = comma + 1;
    }

    return (out->count > 0) ? 0 : -1;
}

int pipeline_execute_mode(const FilterPipeline *p,
                          const uint8_t *src, uint8_t *dst, uint8_t *tmp,
                          int w, int h, int nthreads, int fuse,
                          PipelineStats *stats) {
    if (!p || p->count <= 0 || !src || !dst || w <= 0 || h <= 0) {
        return -1;
    }
    if (!g_filter_dispatch.initialized) {
        filter_dispatch_init(SIMD_TIER_AUTO);
    }

    if (!fuse) {
        if (p->count > 1 && !tmp) {
            return -1;
        }
        uint8_t *buf[2] = {tmp, dst};
        int w_idx = (p->count & 1);
        const uint8_t *cur_in = src;

        for (int s = 0; s < p->count; s++) {
            uint8_t *cur_out = buf[w_idx];
            const PipelineStage *st = &p->stages[s];
            run_filter_mt_ex(st->filter, cur_in, cur_out, w, h,
                             st->brightness, st->contrast_pct, nthreads);
            cur_in = cur_out;
            w_idx ^= 1;
        }

        if (stats) {
            stats->stages_original = p->count;
            stats->fused_passes = p->count;
            stats->memory_rw_passes = 2 * p->count;
            stats->fused_enabled = 0;
            stats->elapsed_ms = 0.0;
            snprintf(stats->plan_desc, sizeof(stats->plan_desc), "unfused(%d passes)", p->count);
        }
        return 0;
    }

    FusedPlan plan;
    build_fused_plan(p, &plan);
    if (plan.count > 1 && !tmp) {
        return -1;
    }

    uint8_t *buf[2] = {tmp, dst};
    int w_idx = (plan.count & 1);
    const uint8_t *cur_in = src;
    int use_simd = (g_filter_dispatch.active_tier != SIMD_TIER_SCALAR);

    for (int op_i = 0; op_i < plan.count; op_i++) {
        uint8_t *cur_out = buf[w_idx];
        const FusedOp *op = &plan.ops[op_i];

        if (op->kind == FOP_SINGLE) {
            const PipelineStage *st = &p->stages[op->s_start];
            run_filter_mt_ex(st->filter, cur_in, cur_out, w, h,
                             st->brightness, st->contrast_pct, nthreads);
        } else if (op->kind == FOP_POINTWISE_LUT) {
            FusedLutCtx lctx;
            lctx.src = cur_in;
            lctx.dst = cur_out;
            lctx.w = w;
            build_composed_lut(p->stages, op->s_start, op->s_end_incl, lctx.lut);
            mt_parallel_for_rows(w, h, nthreads, fused_lut_band_worker, &lctx);
        } else if (op->kind == FOP_GAUSS_BC_REG) {
            const PipelineStage *bc = &p->stages[op->s_end_incl];
            FusedGaussBcCtx gctx = {
                cur_in, cur_out, w, h, bc->brightness, bc->contrast_pct
            };
            mt_parallel_for_rows(w, h, nthreads, fused_gauss_bc_band_worker, &gctx);
        } else if (op->kind == FOP_CONV_LUT) {
            FusedConvLutCtx cctx;
            cctx.conv = p->stages[op->s_start].filter;
            cctx.src = cur_in;
            cctx.dst = cur_out;
            cctx.w = w;
            cctx.h = h;
            cctx.use_simd = use_simd;
            build_composed_lut(p->stages, op->s_start + 1, op->s_end_incl, cctx.lut);
            mt_parallel_for_rows(w, h, nthreads, fused_conv_lut_band_worker, &cctx);
        } else { /* FOP_ROLLING_GAUSS_PW_SHARPEN */
            FusedRollingCtx rctx;
            rctx.src = cur_in;
            rctx.dst = cur_out;
            rctx.w = w;
            rctx.h = h;
            rctx.use_simd = use_simd;
            rctx.has_lut = (op->s_end_incl > op->s_start + 1);
            rctx.pw_count = 0;
            rctx.use_pw_simd = 0;
            if (rctx.has_lut) {
                int s0 = op->s_start + 1;
                int s1 = op->s_end_incl - 1;
                int cnt = s1 - s0 + 1;
                if (use_simd && cnt <= 3) {
                    /* Keep LUT for tiny chains only when >3 stages; for 1..3 stages
                     * SIMD/AVX2 row execution beats serial scalar LUT gather. */
                    rctx.use_pw_simd = 1;
                    rctx.pw_count = cnt;
                    for (int k = 0; k < cnt; k++) {
                        rctx.pw_stages[k] = p->stages[s0 + k];
                    }
                } else {
                    build_composed_lut(p->stages, s0, s1, rctx.lut);
                }
            }
            mt_parallel_for_rows(w, h, nthreads, fused_rolling_band_worker, &rctx);
        }

        cur_in = cur_out;
        w_idx ^= 1;
    }

    if (stats) {
        stats->stages_original = p->count;
        stats->fused_passes = plan.count;
        stats->memory_rw_passes = 2 * plan.count;
        stats->fused_enabled = 1;
        stats->elapsed_ms = 0.0;
        memcpy(stats->plan_desc, plan.desc, sizeof(stats->plan_desc));
    }
    return 0;
}

int pipeline_execute_buffers(const FilterPipeline *p,
                             const uint8_t *src, uint8_t *dst, uint8_t *tmp,
                             int w, int h, int nthreads) {
    return pipeline_execute_mode(p, src, dst, tmp, w, h, nthreads, 0, NULL);
}

double pipeline_run_bench_mode(const FilterPipeline *p,
                               const PGMImage *src, PGMImage *dst,
                               int nthreads, int iterations, int fuse,
                               PipelineStats *stats) {
    if (!p || p->count <= 0 || !src || !dst || !src->data || !dst->data ||
        src->width != dst->width || src->height != dst->height || iterations <= 0) {
        return -1.0;
    }

    PGMImage *tmp = NULL;
    if (p->count > 1) {
        tmp = pgm_create(src->width, src->height, src->maxval);
        if (!tmp) {
            return -1.0;
        }
    }

    int eff_threads = (nthreads > 0) ? nthreads : mt_get_default_threads();
    mt_pool_init(eff_threads);

    uint8_t *tmp_ptr = tmp ? tmp->data : NULL;
    PipelineStats local_stats = {0};
    if (iterations > 1) {
        pipeline_execute_mode(p, src->data, dst->data, tmp_ptr,
                              src->width, src->height, eff_threads, fuse, &local_stats);
    }

    uint64_t t0 = bench_now_ns();
    for (int i = 0; i < iterations; i++) {
        pipeline_execute_mode(p, src->data, dst->data, tmp_ptr,
                              src->width, src->height, eff_threads, fuse, &local_stats);
    }
    uint64_t t1 = bench_now_ns();

    double ms = ((double)(t1 - t0) / (double)iterations) / 1e6;
    local_stats.elapsed_ms = ms;
    if (stats) {
        *stats = local_stats;
    }

    pgm_free(tmp);
    return ms;
}

double pipeline_run_bench(const FilterPipeline *p,
                          const PGMImage *src, PGMImage *dst,
                          int nthreads, int iterations) {
    return pipeline_run_bench_mode(p, src, dst, nthreads, iterations, 0, NULL);
}

void pipeline_print_summary(const FilterPipeline *p) {
    if (!p) {
        return;
    }
    printf("Pipeline (%d stage%s%s%s): ",
           p->count,
           (p->count == 1) ? "" : "s",
           p->preset_name ? ", preset=" : "",
           p->preset_name ? p->preset_name : "");
    for (int i = 0; i < p->count; i++) {
        if (i > 0) {
            printf(" -> ");
        }
        printf("%s", p->stages[i].label ? p->stages[i].label : "stage");
    }
    printf("\n");
}
