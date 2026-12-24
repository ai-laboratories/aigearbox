#ifndef AIGEARBOX_VIDEO_INTERNAL_H
#define AIGEARBOX_VIDEO_INTERNAL_H

#include "aigearbox/video.h"

typedef struct ag_film_family {
    const char *name;
    int (*is_its)(const char *path);
    void *(*open)(const char *path, const char *companions, int card, char *why, size_t why_len);
    int (*film)(void *m, const char *prompt, const ag_film_ask *ask, void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx,
                int keep, ag_filmed *out, char *why, size_t why_len);
    size_t (*card_bytes)(const void *m);
    void (*close)(void *m);
    const char *const *companions;
    int width, height;
    size_t ram_most;
} ag_film_family;

#endif
