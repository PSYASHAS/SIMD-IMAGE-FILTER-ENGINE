#include "pgm.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int skip_ws_and_comments(FILE *fp) {
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (isspace((unsigned char)c)) {
            continue;
        }
        if (c == '#') {
            while ((c = fgetc(fp)) != EOF && c != '\n') {
            }
            continue;
        }
        ungetc(c, fp);
        return 0;
    }
    return -1;
}

static int read_header_int(FILE *fp, int *out_val) {
    if (skip_ws_and_comments(fp) != 0) {
        return -1;
    }
    char buf[32];
    size_t idx = 0;
    int c;
    while ((c = fgetc(fp)) != EOF && !isspace((unsigned char)c) && c != '#') {
        if (!isdigit((unsigned char)c) || idx + 1 >= sizeof(buf)) {
            return -1;
        }
        buf[idx++] = (char)c;
    }
    if (c == '#') {
        ungetc(c, fp);
    }
    if (idx == 0) {
        return -1;
    }
    buf[idx] = '\0';
    long val = strtol(buf, NULL, 10);
    if (val <= 0 || val > INT_MAX) {
        return -1;
    }
    *out_val = (int)val;
    return 0;
}

PGMImage *pgm_create(int width, int height, int maxval) {
    if (width <= 0 || height <= 0 || maxval <= 0 || maxval > 255) {
        return NULL;
    }
    size_t w = (size_t)width;
    size_t h = (size_t)height;
    if (w > SIZE_MAX / h) {
        return NULL;
    }
    size_t total = w * h;

    PGMImage *img = (PGMImage *)malloc(sizeof(PGMImage));
    if (!img) {
        return NULL;
    }
    img->data = (uint8_t *)calloc(total, sizeof(uint8_t));
    if (!img->data) {
        free(img);
        return NULL;
    }
    img->width = width;
    img->height = height;
    img->maxval = maxval;
    return img;
}

PGMImage *pgm_clone(const PGMImage *src) {
    if (!src || !src->data) {
        return NULL;
    }
    PGMImage *copy = pgm_create(src->width, src->height, src->maxval);
    if (!copy) {
        return NULL;
    }
    size_t total = (size_t)src->width * (size_t)src->height;
    memcpy(copy->data, src->data, total);
    return copy;
}

PGMImage *pgm_load(const char *path) {
    if (!path) {
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "pgm_load: failed to open '%s'\n", path);
        return NULL;
    }

    char magic[3] = {0};
    if (fread(magic, 1, 2, fp) != 2 || magic[0] != 'P' || magic[1] != '5') {
        fprintf(stderr, "pgm_load: '%s' is not a binary PGM (P5) file\n", path);
        fclose(fp);
        return NULL;
    }

    int width = 0;
    int height = 0;
    int maxval = 0;
    if (read_header_int(fp, &width) != 0 ||
        read_header_int(fp, &height) != 0 ||
        read_header_int(fp, &maxval) != 0) {
        fprintf(stderr, "pgm_load: invalid PGM header in '%s'\n", path);
        fclose(fp);
        return NULL;
    }

    if (maxval <= 0 || maxval > 255) {
        fprintf(stderr, "pgm_load: unsupported maxval=%d (expected 1..255)\n", maxval);
        fclose(fp);
        return NULL;
    }

    /* Per PGM spec, exactly one whitespace byte precedes raster data,
     * though read_header_int already consumed the delimiter after maxval.
     * Wait: if maxval was followed by '#' comment, skip_ws_and_comments isn't
     * used after the single whitespace byte; check if we stopped on '#'. */
    PGMImage *img = pgm_create(width, height, maxval);
    if (!img) {
        fclose(fp);
        return NULL;
    }

    size_t total = (size_t)width * (size_t)height;
    size_t read_bytes = fread(img->data, 1, total, fp);
    fclose(fp);

    if (read_bytes != total) {
        fprintf(stderr, "pgm_load: truncated pixel data in '%s' (got %zu, expected %zu)\n",
                path, read_bytes, total);
        pgm_free(img);
        return NULL;
    }

    return img;
}

int pgm_save(const char *path, const PGMImage *img) {
    if (!path || !img || !img->data || img->width <= 0 || img->height <= 0) {
        return -1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "pgm_save: failed to open '%s' for writing\n", path);
        return -1;
    }

    if (fprintf(fp, "P5\n%d %d\n%d\n", img->width, img->height, img->maxval) < 0) {
        fclose(fp);
        return -1;
    }

    size_t total = (size_t)img->width * (size_t)img->height;
    size_t written = fwrite(img->data, 1, total, fp);
    if (fclose(fp) != 0 || written != total) {
        fprintf(stderr, "pgm_save: write error on '%s'\n", path);
        return -1;
    }
    return 0;
}

void pgm_free(PGMImage *img) {
    if (!img) {
        return;
    }
    free(img->data);
    free(img);
}

int pgm_diff(const PGMImage *a, const PGMImage *b,
             int *max_diff_out, size_t *mismatch_count_out) {
    if (!a || !b || !a->data || !b->data) {
        return -1;
    }
    if (a->width != b->width || a->height != b->height) {
        return -1;
    }

    size_t total = (size_t)a->width * (size_t)a->height;
    int max_diff = 0;
    size_t mismatches = 0;

    for (size_t i = 0; i < total; i++) {
        int d = (int)a->data[i] - (int)b->data[i];
        if (d < 0) {
            d = -d;
        }
        if (d > 0) {
            mismatches++;
            if (d > max_diff) {
                max_diff = d;
            }
        }
    }

    if (max_diff_out) {
        *max_diff_out = max_diff;
    }
    if (mismatch_count_out) {
        *mismatch_count_out = mismatches;
    }
    return 0;
}
