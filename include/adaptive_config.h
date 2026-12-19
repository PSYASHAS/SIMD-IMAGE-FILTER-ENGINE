#ifndef ADAPTIVE_CONFIG_H
#define ADAPTIVE_CONFIG_H

/* ============================================================================
 * Adaptive Decision Layer Thresholds (Phase 16)
 *
 * All detection thresholds, target metrics, and parameter clamps live here
 * so behavior can be tuned in one place without modifying engine logic.
 *
 * Tuned against measured Phase 15 statistics (L4 Laplacian scale):
 *   photo_real_512x512 (clean)   : mean= 81.39, contrast=70.36, noise= 4.78, sharpness= 1087.71
 *   dark (photo - 90)            : mean= 27.90, contrast=40.88, noise= 2.86, sharpness=  711.61
 *   bright (photo + 90)          : mean=166.30, contrast=61.31, noise= 4.14, sharpness=  828.66
 *   blurred (gauss(photo))       : mean= 80.92, contrast=68.94, noise= 1.95, sharpness=  175.64
 *   noisy_256x256                : mean=127.32, contrast=60.53, noise=30.09, sharpness=23079.70
 *   gradient_256x256 (smooth)    : mean=127.50, contrast=52.26, noise= 0.28, sharpness=    2.00
 * ========================================================================== */

/* --- Brightness / exposure rules --- */
#define ADAPTIVE_TARGET_MEAN           128.0
#define ADAPTIVE_DARK_MEAN_THRESH       70.0   /* mean < 70  -> dark, boost toward 128 */
#define ADAPTIVE_BRIGHT_MEAN_THRESH    162.0   /* mean > 162 -> bright, dim toward 128 */
#define ADAPTIVE_MIN_BRIGHTNESS_STEP    10     /* skip tiny adjustments smaller than +/-10 */
#define ADAPTIVE_MAX_BRIGHTNESS_DELTA   80     /* clamp shift to [-80, +80] */

/* --- Contrast (population stddev) rules --- */
#define ADAPTIVE_LOW_CONTRAST_THRESH    38.0   /* stddev < 38 -> enhance contrast */
#define ADAPTIVE_TARGET_CONTRAST        55.0   /* target stddev for scale computation */
#define ADAPTIVE_MIN_CONTRAST_PCT      110     /* minimum boost when triggered (1.10x) */
#define ADAPTIVE_MAX_CONTRAST_PCT      180     /* maximum boost clamp (1.80x) */

/* --- Noise (scaled L4 Laplacian MAE) rules --- */
#define ADAPTIVE_HIGH_NOISE_THRESH      10.0   /* noise >= 10 -> Gaussian denoise (and skip sharpen) */

/* --- Sharpness (L4 Laplacian variance) rules --- */
#define ADAPTIVE_LOW_SHARPNESS_THRESH  350.0   /* sharpness < 350 (and not noisy) -> sharpen */

#endif /* ADAPTIVE_CONFIG_H */
