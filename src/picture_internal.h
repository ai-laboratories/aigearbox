#ifndef AIGEARBOX_PICTURE_INTERNAL_H
#define AIGEARBOX_PICTURE_INTERNAL_H

#include "aigearbox/picture.h"

typedef struct ag_paint_family {
    const char *name;
    int (*is_its)(const char *path);
    void *(*open)(const char *path, const char *companions, int card, char *why, size_t why_len);
    int (*paint)(void *m, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len);
    size_t (*card_bytes)(const void *m);
    void (*close)(void *m);
    const char *const *companions;
    int pictures;
} ag_paint_family;

#endif
