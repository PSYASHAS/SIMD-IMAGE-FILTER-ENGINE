#include "adaptive.h"
#include "mt.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static void add_reason(AdaptiveDecision *d, const char *fmt, ...) {
    if (!d || d->num_reasons >= ADAPTIVE_MAX_REASONS) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(d->reasons[d->num_reasons], sizeof(d->reasons[0]), fmt, args);
    va_end(args);
    d->num_reasons++;
}

static void add_stage(FilterPipeline *p, FilterType filter,
                      int brightness, int contrast_pct, const char *label) {
    if (!p || p->count >= PIPELINE_MAX_STAGES) {
        return;
    }
    p->stages[p->count].filter = filter;
    p->stages[p->count].brightness = brightness;
    p->stages[p->count].contrast_pct = contrast_pct;
    p->stages[p->count].label = label;
    p->count++;
}

int adaptive_decide(const ImageStats *stats, AdaptiveDecision *out) {
    if (!stats || !out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->stats = *stats;
    out->brightness_delta = 0;
    out->contrast_pct = 100;
    out->pipeline.preset_name = "adaptive-auto";

    int is_noisy = (stats->noise >= ADAPTIVE_HIGH_NOISE_THRESH);

    /* Stage 1: Denoise FIRST so subsequent tone/edge operations do not amplify noise */
    if (is_noisy) {
        out->apply_denoise = 1;
        add_stage(&out->pipeline, FILTER_GAUSSIAN, 0, 100, "noise_reduction(gauss)");
        add_reason(out, "High noise detected (noise=%.2f >= %.1f): applying Gaussian smoothing",
                   stats->noise, ADAPTIVE_HIGH_NOISE_THRESH);
    }

    /* Stage 2a: Brightness adjustment derived from measured mean toward ADAPTIVE_TARGET_MEAN */
    if (stats->mean < ADAPTIVE_DARK_MEAN_THRESH || stats->mean > ADAPTIVE_BRIGHT_MEAN_THRESH) {
        double raw_shift = ADAPTIVE_TARGET_MEAN - stats->mean;
        int delta = (int)llround(raw_shift);
        if (delta > ADAPTIVE_MAX_BRIGHTNESS_DELTA) {
            delta = ADAPTIVE_MAX_BRIGHTNESS_DELTA;
        } else if (delta < -ADAPTIVE_MAX_BRIGHTNESS_DELTA) {
            delta = -ADAPTIVE_MAX_BRIGHTNESS_DELTA;
        }
        if (delta >= ADAPTIVE_MIN_BRIGHTNESS_STEP || delta <= -ADAPTIVE_MIN_BRIGHTNESS_STEP) {
            out->apply_brightness = 1;
            out->brightness_delta = delta;
            add_stage(&out->pipeline, FILTER_BRIGHTNESS_CONTRAST, delta, 100, "brightness");
            if (delta > 0) {
                add_reason(out, "Dark image detected (mean=%.2f < %.1f): applying brightness +%d",
                           stats->mean, ADAPTIVE_DARK_MEAN_THRESH, delta);
            } else {
                add_reason(out, "Bright image detected (mean=%.2f > %.1f): applying brightness %d",
                           stats->mean, ADAPTIVE_BRIGHT_MEAN_THRESH, delta);
            }
        }
    }

    /* Stage 2b: Contrast enhancement derived from measured stddev toward ADAPTIVE_TARGET_CONTRAST,
     * pivoted around the image's expected mean instead of hardcoded 128 so bright low-contrast
     * images don't blow out highlights and dark low-contrast images don't crush shadows. */
    if (stats->contrast < ADAPTIVE_LOW_CONTRAST_THRESH) {
        double denom = (stats->contrast > 1.0) ? stats->contrast : 1.0;
        int pct = (int)llround((ADAPTIVE_TARGET_CONTRAST / denom) * 100.0);
        if (pct < ADAPTIVE_MIN_CONTRAST_PCT) {
            pct = ADAPTIVE_MIN_CONTRAST_PCT;
        } else if (pct > ADAPTIVE_MAX_CONTRAST_PCT) {
            pct = ADAPTIVE_MAX_CONTRAST_PCT;
        }
        double pivot = stats->mean + (double)out->brightness_delta;
        if (pivot < 0.0) pivot = 0.0;
        else if (pivot > 255.0) pivot = 255.0;
        int b_pivot = (int)llround((128.0 - pivot) * ((double)(pct - 100) / 100.0));
        if (b_pivot > 255) b_pivot = 255;
        else if (b_pivot < -255) b_pivot = -255;
        out->apply_contrast = 1;
        out->contrast_pct = pct;
        add_stage(&out->pipeline, FILTER_BRIGHTNESS_CONTRAST, b_pivot, pct, "contrast");
        add_reason(out, "Low contrast detected (stddev=%.2f < %.1f): applying contrast %d%% (pivot=%.1f, offset=%+d)",
                   stats->contrast, ADAPTIVE_LOW_CONTRAST_THRESH, pct, pivot, b_pivot);
    }

    /* Stage 3: Sharpen LAST — strictly suppressed when image is noisy */
    if (stats->sharpness < ADAPTIVE_LOW_SHARPNESS_THRESH) {
        if (is_noisy) {
            add_reason(out, "Low sharpness (%.2f < %.1f) skipped because image is noisy (avoiding noise amplification)",
                       stats->sharpness, ADAPTIVE_LOW_SHARPNESS_THRESH);
        } else {
            out->apply_sharpen = 1;
            add_stage(&out->pipeline, FILTER_SHARPEN, 0, 100, "sharpen");
            add_reason(out, "Blurry image detected (sharpness=%.2f < %.1f, noise=%.2f): applying sharpening",
                       stats->sharpness, ADAPTIVE_LOW_SHARPNESS_THRESH, stats->noise);
        }
    }

    if (out->pipeline.count == 0) {
        add_reason(out, "Clean, well-exposed image detected: leaving image unchanged (passthrough)");
    }

    return 0;
}

void adaptive_print_decision(const AdaptiveDecision *d) {
    if (!d) {
        return;
    }
    printf("Adaptive Decisions:\n");
    for (int i = 0; i < d->num_reasons; i++) {
        printf("  - %s\n", d->reasons[i]);
    }
    if (d->pipeline.count > 0) {
        pipeline_print_summary(&d->pipeline);
    } else {
        printf("Pipeline (0 stages): passthrough copy\n");
    }
}

int adaptive_run(const PGMImage *src, PGMImage *dst, int nthreads, int fuse,
                 AdaptiveDecision *out_decision, PipelineStats *out_stats) {
    if (!src || !dst || !src->data || !dst->data ||
        src->width != dst->width || src->height != dst->height) {
        return -1;
    }
    if (!g_filter_dispatch.initialized) {
        filter_dispatch_init(SIMD_TIER_AUTO);
    }

    int eff_threads = (nthreads > 0) ? nthreads : mt_get_default_threads();
    int use_simd = (g_filter_dispatch.active_tier != SIMD_TIER_SCALAR);

    ImageStats stats;
    if (analyze_image(src, &stats, eff_threads, use_simd) != 0) {
        return -1;
    }

    AdaptiveDecision decision;
    if (adaptive_decide(&stats, &decision) != 0) {
        return -1;
    }

    PipelineStats pstats;
    memset(&pstats, 0, sizeof(pstats));

    if (decision.pipeline.count == 0) {
        size_t total = (size_t)src->width * (size_t)src->height;
        memcpy(dst->data, src->data, total);
        pstats.stages_original = 0;
        pstats.fused_passes = 1;
        pstats.memory_rw_passes = 2;
        pstats.fused_enabled = fuse;
        snprintf(pstats.plan_desc, sizeof(pstats.plan_desc), "passthrough(copy)");
    } else {
        double ms = pipeline_run_bench_mode(&decision.pipeline, src, dst,
                                            eff_threads, 1, fuse, &pstats);
        if (ms < 0.0) {
            return -1;
        }
    }

    if (out_decision) {
        *out_decision = decision;
    }
    if (out_stats) {
        *out_stats = pstats;
    }
    return 0;
}
