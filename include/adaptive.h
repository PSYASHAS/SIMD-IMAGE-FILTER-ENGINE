#ifndef ADAPTIVE_H
#define ADAPTIVE_H

#include "adaptive_config.h"
#include "analyze.h"
#include "pipeline.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ADAPTIVE_MAX_REASONS 8

typedef struct {
    ImageStats stats;
    FilterPipeline pipeline;

    int apply_denoise;
    int apply_brightness;
    int apply_contrast;
    int apply_sharpen;

    int brightness_delta;
    int contrast_pct;

    int num_reasons;
    char reasons[ADAPTIVE_MAX_REASONS][128];
} AdaptiveDecision;

/* Map measured image statistics to an ordered enhancement pipeline:
 *   1. Denoise (Gaussian) if noise is high
 *   2. Tone adjustment (Brightness toward 128, then Contrast boost)
 *   3. Sharpen last, ONLY when blurry AND NOT noisy
 * Returns 0 on success, -1 on invalid arguments. */
int adaptive_decide(const ImageStats *stats, AdaptiveDecision *out);

/* Print human-readable explanation of all triggered (or skipped) rules. */
void adaptive_print_decision(const AdaptiveDecision *d);

/* Full --auto pipeline:
 *   analyze_image (SIMD+MT) -> adaptive_decide -> run through fused, threaded engine.
 * Leaves dst as an exact copy of src when no enhancement is needed. */
int adaptive_run(const PGMImage *src, PGMImage *dst, int nthreads, int fuse,
                 AdaptiveDecision *out_decision, PipelineStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* ADAPTIVE_H */
