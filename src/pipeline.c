#include "pipeline.h"
#include "bench.h"
#include "mt.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int eq_ci(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return 0;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static char *trim_span(char *s) {
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

void pipeline_init_photo_enhance(FilterPipeline *p, int brightness, int contrast_pct) {
    if (!p) {
        return;
    }
    memset(p, 0, sizeof(*p));
    p->preset_name = "photo-enhance";
    p->count = 4;

    p->stages[0] = (PipelineStage){FILTER_GAUSSIAN, 0, 100, "noise_reduction(gauss)"};
    p->stages[1] = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, brightness, 100, "brightness"};
    p->stages[2] = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, 0, contrast_pct, "contrast"};
    p->stages[3] = (PipelineStage){FILTER_SHARPEN, 0, 100, "sharpen"};
}

static int parse_stage_token(const char *tok, int brightness, int contrast_pct,
                             PipelineStage *st) {
    if (eq_ci(tok, "invert") || eq_ci(tok, "inv")) {
        *st = (PipelineStage){FILTER_INVERT, 0, 100, "invert"};
        return 0;
    }
    if (eq_ci(tok, "sobel") || eq_ci(tok, "edge")) {
        *st = (PipelineStage){FILTER_SOBEL, 0, 100, "sobel"};
        return 0;
    }
    if (eq_ci(tok, "gauss") || eq_ci(tok, "gaussian") ||
        eq_ci(tok, "blur") || eq_ci(tok, "noise_reduction")) {
        *st = (PipelineStage){FILTER_GAUSSIAN, 0, 100, "gauss"};
        return 0;
    }
    if (eq_ci(tok, "sharpen") || eq_ci(tok, "sharp")) {
        *st = (PipelineStage){FILTER_SHARPEN, 0, 100, "sharpen"};
        return 0;
    }
    if (eq_ci(tok, "bc")) {
        *st = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, brightness, contrast_pct, "bc"};
        return 0;
    }
    if (eq_ci(tok, "brightness")) {
        *st = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, brightness, 100, "brightness"};
        return 0;
    }
    if (eq_ci(tok, "contrast")) {
        *st = (PipelineStage){FILTER_BRIGHTNESS_CONTRAST, 0, contrast_pct, "contrast"};
        return 0;
    }
    return -1;
}

int pipeline_parse(const char *spec, int brightness, int contrast_pct,
                   FilterPipeline *out) {
    if (!spec || !out) {
        return -1;
    }

    size_t len = strlen(spec);
    if (len == 0 || len >= 512) {
        return -1;
    }

    char copy[512];
    memcpy(copy, spec, len + 1);
    char *trimmed = trim_span(copy);
    if (trimmed[0] == '\0') {
        return -1;
    }

    if (eq_ci(trimmed, "photo-enhance") || eq_ci(trimmed, "photo_enhance") ||
        eq_ci(trimmed, "preset")) {
        pipeline_init_photo_enhance(out, brightness, contrast_pct);
        return 0;
    }

    memset(out, 0, sizeof(*out));
    out->preset_name = NULL;

    char *cursor = trimmed;
    for (;;) {
        char *comma = strchr(cursor, ',');
        if (comma) {
            *comma = '\0';
        }
        char *tok = trim_span(cursor);
        if (tok[0] == '\0' || out->count >= PIPELINE_MAX_STAGES) {
            return -1;
        }
        if (parse_stage_token(tok, brightness, contrast_pct,
                              &out->stages[out->count]) != 0) {
            return -1;
        }
        out->count++;
        if (!comma) {
            break;
        }
        cursor = comma + 1;
    }

    return (out->count > 0) ? 0 : -1;
}

int pipeline_execute_buffers(const FilterPipeline *p,
                             const uint8_t *src, uint8_t *dst, uint8_t *tmp,
                             int w, int h, int nthreads) {
    if (!p || p->count <= 0 || !src || !dst || w <= 0 || h <= 0) {
        return -1;
    }
    if (p->count > 1 && !tmp) {
        return -1;
    }

    /* Ping-pong buffer table: buf[0] = tmp, buf[1] = dst.
     * Choosing initial target w_idx = (p->count & 1) ensures the final stage
     * always lands directly in dst (buf[1]) with zero extra copy. */
    uint8_t *buf[2] = {tmp, dst};
    int w_idx = (p->count & 1);
    const uint8_t *cur_in = src;

    for (int s = 0; s < p->count; s++) {
        uint8_t *cur_out = buf[w_idx];
        const PipelineStage *st = &p->stages[s];
        run_filter_mt_ex(st->filter, cur_in, cur_out, w, h,
                         st->brightness, st->contrast_pct, nthreads);
        cur_in = cur_out;
        w_idx ^= 1;
    }

    return 0;
}

double pipeline_run_bench(const FilterPipeline *p,
                          const PGMImage *src, PGMImage *dst,
                          int nthreads, int iterations) {
    if (!p || p->count <= 0 || !src || !dst || !src->data || !dst->data ||
        src->width != dst->width || src->height != dst->height || iterations <= 0) {
        return -1.0;
    }

    PGMImage *tmp = NULL;
    if (p->count > 1) {
        tmp = pgm_create(src->width, src->height, src->maxval);
        if (!tmp) {
            return -1.0;
        }
    }

    int eff_threads = (nthreads > 0) ? nthreads : mt_get_default_threads();
    mt_pool_init(eff_threads);

    uint8_t *tmp_ptr = tmp ? tmp->data : NULL;
    if (iterations > 1) {
        pipeline_execute_buffers(p, src->data, dst->data, tmp_ptr,
                                 src->width, src->height, eff_threads);
    }

    uint64_t t0 = bench_now_ns();
    for (int i = 0; i < iterations; i++) {
        pipeline_execute_buffers(p, src->data, dst->data, tmp_ptr,
                                 src->width, src->height, eff_threads);
    }
    uint64_t t1 = bench_now_ns();

    pgm_free(tmp);
    return ((double)(t1 - t0) / (double)iterations) / 1e6;
}

void pipeline_print_summary(const FilterPipeline *p) {
    if (!p) {
        return;
    }
    printf("Pipeline (%d stage%s%s%s): ",
           p->count,
           (p->count == 1) ? "" : "s",
           p->preset_name ? ", preset=" : "",
           p->preset_name ? p->preset_name : "");
    for (int i = 0; i < p->count; i++) {
        if (i > 0) {
            printf(" -> ");
        }
        printf("%s", p->stages[i].label ? p->stages[i].label : "stage");
    }
    printf("\n");
}
