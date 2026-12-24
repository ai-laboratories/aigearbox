#ifndef AIGEARBOX_PICTURE_H
#define AIGEARBOX_PICTURE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_paint_picture {
    const unsigned char *rgb;
    int w, h;
} ag_paint_picture;
#define AG_PAINT_PICTURES 4

typedef struct ag_paint_ask {
    int width, height;
    int steps;
    uint64_t seed;
    const ag_paint_picture *pics;
    int n_pics;
    float strength;
    const char *dump;
} ag_paint_ask;

typedef struct ag_painted {
    unsigned char *rgb;
    int width, height;
} ag_painted;
void ag_painted_free(ag_painted *p);

unsigned char *ag_painted_png(const ag_painted *p, size_t *len, char *why, size_t why_len);

const char *ag_paint_family_of(const char *path);

const char *const *ag_paint_companions(const char *family);

int ag_paint_takes(const char *family);

unsigned char *ag_picture_lanczos(const unsigned char *rgb, int w, int h, int nw, int nh);

typedef struct ag_painter ag_painter;

ag_painter *ag_painter_open(const char *path, const char *companions, int card, char *why, size_t why_len);
void ag_painter_close(ag_painter *p);
size_t ag_painter_card_bytes(const ag_painter *p);
const char *ag_painter_family(const ag_painter *p);

int ag_paint(ag_painter *p, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len);

void ag_paint_dump(const char *dir, const char *name, const float *x, const int64_t *shape, int n_dims);

#ifdef __cplusplus
}
#endif
#endif
