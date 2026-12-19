#ifndef MT_H
#define MT_H

#include "filters.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MT_MAX_THREADS       64
#define MT_DEFAULT_THRESHOLD (1024U * 1024U) /* Pixels below this run single-threaded (tuned from Phase 18 crossover) */

/* Return online logical CPU count clamped to [1, MT_MAX_THREADS]. */
int mt_default_threads(void);

void   mt_set_default_threads(int nthreads);
int    mt_get_default_threads(void);
void   mt_set_small_threshold(size_t min_pixels);
size_t mt_get_small_threshold(void);

/* Persistent thread-pool lifecycle (eliminates per-call thread spawn overhead). */
int  mt_pool_init(int nthreads);
void mt_pool_shutdown(void);

/* Phase 12 core API: split rows into nthreads bands (4-row cache-friendly alignment
 * when height allows), execute dispatched backend on each band, and synchronize. */
void run_filter_mt(FilterType filter, const uint8_t *src, uint8_t *dst,
                   int w, int h, int nthreads);

/* Extended version forwarding brightness/contrast parameters. */
void run_filter_mt_ex(FilterType filter, const uint8_t *src, uint8_t *dst,
                      int w, int h, int brightness, int contrast_pct,
                      int nthreads);

/* Generic band-parallel callback using persistent pool (used by Phase 14 fused passes). */
typedef void (*MtBandCallback)(int y_start, int y_end, void *ctx);
void mt_parallel_for_rows(int w, int h, int nthreads,
                          MtBandCallback fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* MT_H */
