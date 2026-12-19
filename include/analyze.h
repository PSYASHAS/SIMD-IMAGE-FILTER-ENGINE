#ifndef ANALYZE_H
#define ANALYZE_H

#include "pgm.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Integer partial sums computed per thread/band so C reference and SSE2 ASM
 * match bit-for-bit before floating-point finalization. */
typedef struct {
    uint64_t sum_px;       /* sum of all pixel values in band */
    uint64_t sum_px_sq;    /* sum of p^2 for all pixels in band */
    uint64_t sum_abs_lap;  /* sum of |L4(x,y)| over interior points */
    int64_t  sum_lap;      /* signed sum of L4(x,y) over interior points */
    uint64_t sum_lap_sq;   /* sum of L4(x,y)^2 over interior points */
    uint64_t lap_count;    /* number of interior pixels evaluated */
} AnalyzeBandStats;

typedef struct {
    double mean;       /* Average pixel brightness [0..255] */
    double contrast;   /* Population standard deviation of pixel intensities */
    double noise;      /* Scaled Laplacian mean absolute response (sigma est.) */
    double sharpness;  /* Variance of the 3x3 Laplacian response */
} ImageStats;

/* Band kernels: (src, out, w, h, y_start, y_end) */
void analyze_band_ref (const uint8_t *src, AnalyzeBandStats *out,
                       int w, int h, int y_start, int y_end);
void analyze_band_simd(const uint8_t *src, AnalyzeBandStats *out,
                       int w, int h, int y_start, int y_end);

/* Single-threaded C reference and multi-threaded SIMD/Scalar analyzers */
int analyze_image_ref(const PGMImage *img, ImageStats *out);
int analyze_image(const PGMImage *img, ImageStats *out,
                  int nthreads, int use_simd);

void analyze_print_stats(const char *label, const ImageStats *s);

#ifdef __cplusplus
}
#endif

#endif /* ANALYZE_H */
