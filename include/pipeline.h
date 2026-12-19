#ifndef PIPELINE_H
#define PIPELINE_H

#include "filters.h"
#include "pgm.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PIPELINE_MAX_STAGES 16

typedef struct {
    FilterType filter;
    int brightness;
    int contrast_pct;
    const char *label;
} PipelineStage;

typedef struct {
    PipelineStage stages[PIPELINE_MAX_STAGES];
    int count;
    const char *preset_name;
} FilterPipeline;

/* Populate standard "photo enhancement" preset:
 *   noise_reduction (Gaussian) -> brightness -> contrast -> sharpen
 */
void pipeline_init_photo_enhance(FilterPipeline *p, int brightness, int contrast_pct);

/* Parse comma-separated pipeline string (e.g. "gauss,bc,sharpen",
 * "noise_reduction,brightness,contrast,sharpen", or "photo-enhance").
 * Uses `brightness` and `contrast_pct` for bc / brightness / contrast stages.
 * Returns 0 on success, -1 on syntax or capacity error. */
int pipeline_parse(const char *spec, int brightness, int contrast_pct,
                   FilterPipeline *out);

/* Execute ordered stages sequentially via Phase 12 threaded dispatcher
 * (`run_filter_mt_ex`), using two pre-allocated ping-pong buffers with zero
 * per-stage allocation (`tmp` must have size w*h; when p->count == 1, tmp may be NULL).
 * Returns 0 on success, -1 on invalid arguments. */
int pipeline_execute_buffers(const FilterPipeline *p,
                             const uint8_t *src, uint8_t *dst, uint8_t *tmp,
                             int w, int h, int nthreads);

/* Execute pipeline and return averaged elapsed milliseconds across `iterations`
 * (allocates ping-pong scratch once outside timing loop). */
double pipeline_run_bench(const FilterPipeline *p,
                          const PGMImage *src, PGMImage *dst,
                          int nthreads, int iterations);

void pipeline_print_summary(const FilterPipeline *p);

#ifdef __cplusplus
}
#endif

#endif /* PIPELINE_H */
