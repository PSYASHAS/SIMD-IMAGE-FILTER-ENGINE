#if !defined(_WIN32) && !defined(_ISOC11_SOURCE)
#define _ISOC11_SOURCE
#endif

#include "pgm.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#endif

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

static int read_header_int(FILE *fp, const char *path, const char *field_name,
                           int require_single_ws_after, int *out_val) {
    if (skip_ws_and_comments(fp) != 0) {
        fprintf(stderr, "pgm_load: unexpected EOF reading %s in '%s'\n",
                field_name, path);
        return -1;
    }

    char buf[32];
    size_t idx = 0;
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (isspace((unsigned char)c) || c == '#') {
            break;
        }
        if (!isdigit((unsigned char)c)) {
            fprintf(stderr, "pgm_load: non-numeric %s in '%s'\n", field_name, path);
            return -1;
        }
        if (idx + 1 >= sizeof(buf)) {
            fprintf(stderr, "pgm_load: %s token too long in '%s'\n", field_name, path);
            return -1;
        }
        buf[idx++] = (char)c;
    }

    if (idx == 0) {
        fprintf(stderr, "pgm_load: missing %s in '%s'\n", field_name, path);
        return -1;
    }

    if (require_single_ws_after) {
        /* Per Netpbm P5 spec, maxval must be terminated by a single whitespace byte */
        if (c == EOF || !isspace((unsigned char)c)) {
            fprintf(stderr, "pgm_load: missing whitespace delimiter after %s in '%s'\n",
                    field_name, path);
            return -1;
        }
    } else if (c == '#') {
        ungetc(c, fp);
    }

    buf[idx] = '\0';
    errno = 0;
    long val = strtol(buf, NULL, 10);
    if (errno != 0 || val <= 0 || val > INT_MAX) {
        fprintf(stderr, "pgm_load: invalid %s '%s' in '%s'\n", field_name, buf, path);
        return -1;
    }

    *out_val = (int)val;
    return 0;
}

PGMImage *pgm_create(int width, int height, int maxval) {
    if (width <= 0 || height <= 0) {
        fprintf(stderr, "pgm_create: invalid dimensions %dx%d\n", width, height);
        return NULL;
    }
    if (maxval != 255) {
        fprintf(stderr, "pgm_create: invalid maxval %d (expected 255)\n", maxval);
        return NULL;
    }
    size_t w = (size_t)width;
    size_t h = (size_t)height;
    if (w > SIZE_MAX / h) {
        fprintf(stderr, "pgm_create: image size overflow (%dx%d)\n", width, height);
        return NULL;
    }
    size_t total = w * h;
    if (total > SIZE_MAX - 15) {
        fprintf(stderr, "pgm_create: aligned allocation size overflow\n");
        return NULL;
    }
    /* aligned_alloc(16, size) requires size to be a multiple of 16 */
    size_t aligned_total = (total + 15U) & ~(size_t)15U;

    PGMImage *img = (PGMImage *)malloc(sizeof(PGMImage));
    if (!img) {
        fprintf(stderr, "pgm_create: out of memory allocating header\n");
        return NULL;
    }
#ifdef _WIN32
    img->data = (uint8_t *)_aligned_malloc(aligned_total, 16);
#else
    img->data = (uint8_t *)aligned_alloc(16, aligned_total);
#endif
    if (!img->data) {
        fprintf(stderr, "pgm_create: out of memory allocating %zu aligned pixel bytes\n",
                aligned_total);
        free(img);
        return NULL;
    }
    memset(img->data, 0, aligned_total);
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
    if (!path || path[0] == '\0') {
        fprintf(stderr, "pgm_load: empty or NULL file path\n");
        return NULL;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "pgm_load: failed to open '%s': %s\n", path, strerror(errno));
        return NULL;
    }

    char magic[2] = {0};
    if (fread(magic, 1, 2, fp) != 2 || magic[0] != 'P' || magic[1] != '5') {
        fprintf(stderr, "pgm_load: '%s' is not a binary PGM (P5) file\n", path);
        fclose(fp);
        return NULL;
    }

    int delim = fgetc(fp);
    if (delim == EOF || (!isspace((unsigned char)delim) && delim != '#')) {
        fprintf(stderr, "pgm_load: invalid magic header delimiter in '%s'\n", path);
        fclose(fp);
        return NULL;
    }
    if (delim == '#') {
        ungetc(delim, fp);
    }

    int width = 0;
    int height = 0;
    int maxval = 0;
    if (read_header_int(fp, path, "width", 0, &width) != 0 ||
        read_header_int(fp, path, "height", 0, &height) != 0 ||
        read_header_int(fp, path, "maxval", 1, &maxval) != 0) {
        fclose(fp);
        return NULL;
    }

    if (maxval != 255) {
        fprintf(stderr, "pgm_load: unsupported maxval=%d in '%s' (expected 255)\n",
                maxval, path);
        fclose(fp);
        return NULL;
    }

    PGMImage *img = pgm_create(width, height, maxval);
    if (!img) {
        fclose(fp);
        return NULL;
    }

    size_t total = (size_t)width * (size_t)height;
    size_t read_bytes = fread(img->data, 1, total, fp);
    if (ferror(fp)) {
        fprintf(stderr, "pgm_load: I/O read error on '%s': %s\n", path, strerror(errno));
        fclose(fp);
        pgm_free(img);
        return NULL;
    }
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
    if (!path || path[0] == '\0' || !img || !img->data ||
        img->width <= 0 || img->height <= 0 || img->maxval != 255) {
        fprintf(stderr, "pgm_save: invalid argument or image metadata\n");
        return -1;
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "pgm_save: failed to open '%s' for writing: %s\n",
                path, strerror(errno));
        return -1;
    }

    if (fprintf(fp, "P5\n%d %d\n%d\n", img->width, img->height, img->maxval) < 0) {
        fprintf(stderr, "pgm_save: failed to write header to '%s'\n", path);
        fclose(fp);
        return -1;
    }

    size_t total = (size_t)img->width * (size_t)img->height;
    size_t written = fwrite(img->data, 1, total, fp);
    if (fclose(fp) != 0 || written != total) {
        fprintf(stderr, "pgm_save: write error on '%s' (wrote %zu of %zu bytes)\n",
                path, written, total);
        return -1;
    }
    return 0;
}

void pgm_free(PGMImage *img) {
    if (!img) {
        return;
    }
#ifdef _WIN32
    _aligned_free(img->data);
#else
    free(img->data);
#endif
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
