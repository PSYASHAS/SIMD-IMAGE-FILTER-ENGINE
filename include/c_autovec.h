#ifndef C_AUTOVEC_H
#define C_AUTOVEC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bonus: GCC -O3 auto-vectorized C implementations (with restrict pointers) */
void autovec_invert(const uint8_t *restrict src, uint8_t *restrict dst,
                    int w, int h, int y_start, int y_end);
void autovec_sobel(const uint8_t *restrict src, uint8_t *restrict dst,
                   int w, int h, int y_start, int y_end);
void autovec_gauss(const uint8_t *restrict src, uint8_t *restrict dst,
                   int w, int h, int y_start, int y_end);
void autovec_sharpen(const uint8_t *restrict src, uint8_t *restrict dst,
                     int w, int h, int y_start, int y_end);
void autovec_bc(const uint8_t *restrict src, uint8_t *restrict dst,
                int w, int h, int y_start, int y_end,
                int brightness, int contrast_pct);

#ifdef __cplusplus
}
#endif

#endif /* C_AUTOVEC_H */
