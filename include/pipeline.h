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

typedef struct {
    int stages_original;
    int fused_passes;      /* full-image sweeps executed */
    int memory_rw_passes;  /* 2 * fused_passes (full-image reads + writes) */
    int fused_enabled;
    double elapsed_ms;
    char plan_desc[256];
} PipelineStats;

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

/* Execute ordered stages sequentially (unfused ping-pong) via Phase 12 dispatcher. */
int pipeline_execute_buffers(const FilterPipeline *p,
                             const uint8_t *src, uint8_t *dst, uint8_t *tmp,
                             int w, int h, int nthreads);

/* Execute ordered stages with optional Phase 14 fusion (`fuse != 0`) and report stats. */
int pipeline_execute_mode(const FilterPipeline *p,
                          const uint8_t *src, uint8_t *dst, uint8_t *tmp,
                          int w, int h, int nthreads, int fuse,
                          PipelineStats *stats);

/* Execute pipeline and return averaged elapsed milliseconds across `iterations`. */
double pipeline_run_bench(const FilterPipeline *p,
                          const PGMImage *src, PGMImage *dst,
                          int nthreads, int iterations);

double pipeline_run_bench_mode(const FilterPipeline *p,
                               const PGMImage *src, PGMImage *dst,
                               int nthreads, int iterations, int fuse,
                               PipelineStats *stats);

void pipeline_print_summary(const FilterPipeline *p);

#ifdef __cplusplus
}
#endif

#endif /* PIPELINE_H */
