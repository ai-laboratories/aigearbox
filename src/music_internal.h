#ifndef AIGEARBOX_MUSIC_INTERNAL_H
#define AIGEARBOX_MUSIC_INTERNAL_H

#include "aigearbox/music.h"

typedef struct ag_compose_family {
    const char *name;
    int (*is_its)(const char *path);
    void *(*open)(const char *path, const char *companions, int card, char *why, size_t why_len);
    int (*compose)(void *m, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len);
    size_t (*card_bytes)(const void *m);
    void (*close)(void *m);
    const char *const *companions;
} ag_compose_family;

#endif
