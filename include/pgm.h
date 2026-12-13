#ifndef PGM_H
#define PGM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Represents an 8-bit grayscale binary PGM (P5) image in row-major order.
 * Pixel (x, y) is located at data[y * width + x].
 */
typedef struct {
    uint8_t *data;
    int width;
    int height;
    int maxval;
} PGMImage;

/**
 * Allocate a blank PGM image initialized to zero.
 * Returns NULL on invalid dimensions or allocation failure.
 */
PGMImage *pgm_create(int width, int height, int maxval);

/**
 * Deep-copy an existing PGM image.
 */
PGMImage *pgm_clone(const PGMImage *src);

/**
 * Load a binary PGM (P5) image from disk.
 * Skips header comments (# ...) and validates dimensions and maxval <= 255.
 * Returns NULL on I/O or format error.
 */
PGMImage *pgm_load(const char *path);

/**
 * Write a PGMImage to disk in binary PGM (P5) format.
 * Returns 0 on success, -1 on failure.
 */
int pgm_save(const char *path, const PGMImage *img);

/**
 * Free all memory associated with a PGMImage.
 */
void pgm_free(PGMImage *img);

/**
 * Compare two PGM images pixel-by-pixel.
 * Returns 0 if dimensions match (and populates max_diff / mismatch_count),
 * or -1 if images are NULL or have differing dimensions.
 */
int pgm_diff(const PGMImage *a, const PGMImage *b,
             int *max_diff_out, size_t *mismatch_count_out);

#ifdef __cplusplus
}
#endif

#endif /* PGM_H */
