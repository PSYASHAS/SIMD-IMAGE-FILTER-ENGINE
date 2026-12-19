#include "analyze.h"
#include "mt.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef CRITICAL_SECTION an_mutex_t;
static inline void an_mutex_init(an_mutex_t *m)    { InitializeCriticalSection(m); }
static inline void an_mutex_destroy(an_mutex_t *m) { DeleteCriticalSection(m); }
static inline void an_mutex_lock(an_mutex_t *m)    { EnterCriticalSection(m); }
static inline void an_mutex_unlock(an_mutex_t *m)  { LeaveCriticalSection(m); }
#else
#include <pthread.h>
typedef pthread_mutex_t an_mutex_t;
static inline void an_mutex_init(an_mutex_t *m)    { pthread_mutex_init(m, NULL); }
static inline void an_mutex_destroy(an_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void an_mutex_lock(an_mutex_t *m)    { pthread_mutex_lock(m); }
static inline void an_mutex_unlock(an_mutex_t *m)  { pthread_mutex_unlock(m); }
#endif

/* sqrt(pi / 40.0) for L4 discrete Laplacian = p01 + p10 + p12 + p21 - 4*p11:
 * Var(L4) = 20 * sigma^2  =>  E[|L4|] = sqrt(2/pi) * sqrt(20) * sigma */
static const double kLaplacianNoiseScale = 0.28024956081989647;

void analyze_band_ref(const uint8_t *src, AnalyzeBandStats *out,
                      int w, int h, int y_start, int y_end) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!src || w <= 0 || h <= 0) {
        return;
    }
    if (y_start < 0) y_start = 0;
    if (y_end > h)   y_end = h;
    if (y_start >= y_end) {
        return;
    }

    size_t stride = (size_t)w;
    size_t off = (size_t)y_start * stride;
    size_t count = (size_t)(y_end - y_start) * stride;

    uint64_t sum_px = 0;
    uint64_t sum_px_sq = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t p = (uint64_t)src[off + i];
        sum_px += p;
        sum_px_sq += p * p;
    }
    out->sum_px = sum_px;
    out->sum_px_sq = sum_px_sq;

    if (w < 3 || h < 3) {
        return;
    }

    int y_in0 = (y_start > 1) ? y_start : 1;
    int y_in1 = (y_end < h - 1) ? y_end : (h - 1);
    if (y_in0 >= y_in1) {
        return;
    }

    uint64_t abs_lap = 0;
    int64_t  sum_lap = 0;
    uint64_t sq_lap  = 0;
    uint64_t lap_n   = 0;

    for (int y = y_in0; y < y_in1; y++) {
        const uint8_t *r0 = src + (size_t)(y - 1) * stride;
        const uint8_t *r1 = src + (size_t)y * stride;
        const uint8_t *r2 = src + (size_t)(y + 1) * stride;
        for (int x = 1; x < w - 1; x++) {
            int lap = (int)r0[x] + (int)r2[x] + (int)r1[x - 1] + (int)r1[x + 1]
                    - 4 * (int)r1[x];
            int al = (lap < 0) ? -lap : lap;
            abs_lap += (uint64_t)al;
            sum_lap += (int64_t)lap;
            sq_lap  += (uint64_t)((int64_t)lap * (int64_t)lap);
            lap_n++;
        }
    }

    out->sum_abs_lap = abs_lap;
    out->sum_lap     = sum_lap;
    out->sum_lap_sq  = sq_lap;
    out->lap_count   = lap_n;
}

static void finalize_image_stats(const AnalyzeBandStats *tot, size_t total_px,
                                 ImageStats *out) {
    memset(out, 0, sizeof(*out));
    if (total_px == 0) {
        return;
    }

    double n = (double)total_px;
    double mean = (double)tot->sum_px / n;
    double var = ((double)tot->sum_px_sq / n) - mean * mean;
    if (var < 0.0) {
        var = 0.0;
    }
    out->mean = mean;
    out->contrast = sqrt(var);

    if (tot->lap_count > 0) {
        double ln = (double)tot->lap_count;
        double mean_abs_lap = (double)tot->sum_abs_lap / ln;
        double mean_lap = (double)tot->sum_lap / ln;
        double lap_var = ((double)tot->sum_lap_sq / ln) - mean_lap * mean_lap;
        if (lap_var < 0.0) {
            lap_var = 0.0;
        }
        out->noise = mean_abs_lap * kLaplacianNoiseScale;
        out->sharpness = lap_var;
    }
}

int analyze_image_ref(const PGMImage *img, ImageStats *out) {
    if (!img || !img->data || img->width <= 0 || img->height <= 0 || !out) {
        return -1;
    }
    AnalyzeBandStats tot;
    analyze_band_ref(img->data, &tot, img->width, img->height, 0, img->height);
    finalize_image_stats(&tot, (size_t)img->width * (size_t)img->height, out);
    return 0;
}

typedef struct {
    const uint8_t *src;
    int w;
    int h;
    int use_simd;
    an_mutex_t mutex;
    AnalyzeBandStats total;
} AnalyzeMtCtx;

static void analyze_band_worker(int y_start, int y_end, void *vctx) {
    AnalyzeMtCtx *ctx = (AnalyzeMtCtx *)vctx;
    AnalyzeBandStats local = {0};

    if (ctx->use_simd) {
        analyze_band_simd(ctx->src, &local, ctx->w, ctx->h, y_start, y_end);
    } else {
        analyze_band_ref(ctx->src, &local, ctx->w, ctx->h, y_start, y_end);
    }

    an_mutex_lock(&ctx->mutex);
    ctx->total.sum_px      += local.sum_px;
    ctx->total.sum_px_sq   += local.sum_px_sq;
    ctx->total.sum_abs_lap += local.sum_abs_lap;
    ctx->total.sum_lap     += local.sum_lap;
    ctx->total.sum_lap_sq  += local.sum_lap_sq;
    ctx->total.lap_count   += local.lap_count;
    an_mutex_unlock(&ctx->mutex);
}

int analyze_image(const PGMImage *img, ImageStats *out,
                  int nthreads, int use_simd) {
    if (!img || !img->data || img->width <= 0 || img->height <= 0 || !out) {
        return -1;
    }
    int nt = (nthreads > 0) ? nthreads : mt_get_default_threads();
    AnalyzeMtCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src = img->data;
    ctx.w = img->width;
    ctx.h = img->height;
    ctx.use_simd = use_simd;
    an_mutex_init(&ctx.mutex);

    mt_parallel_for_rows(img->width, img->height, nt, analyze_band_worker, &ctx);

    an_mutex_destroy(&ctx.mutex);
    finalize_image_stats(&ctx.total, (size_t)img->width * (size_t)img->height, out);
    return 0;
}

void analyze_print_stats(const char *label, const ImageStats *s) {
    if (!s) {
        return;
    }
    printf("Image Analysis%s%s%s:\n",
           label ? " (" : "",
           label ? label : "",
           label ? ")" : "");
    printf("  { mean = %.2f, contrast = %.2f, noise = %.2f, sharpness = %.2f }\n",
           s->mean, s->contrast, s->noise, s->sharpness);
}
