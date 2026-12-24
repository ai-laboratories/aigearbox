#ifndef AIGEARBOX_LIPS_H
#define AIGEARBOX_LIPS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AG_LIPS_RAM_MOST ((size_t)3700 << 20)
#define AG_LIPS_STEPS 3
#define AG_LIPS_STEPS_512 2
#define AG_LIPS_LEFT 1
#define AG_LIPS_RIGHT 2
#define AG_LIPS_SECONDS 300

typedef struct ag_lips ag_lips;

typedef struct ag_lips_ask {
    const unsigned char *film;
    size_t film_len;
    const unsigned char *voice;
    size_t voice_len;
    int steps;
    unsigned long long seed;
    int face;
    int test;
    void (*step)(void *ctx, int done, int of);
    void *ctx;
} ag_lips_ask;

const char *ag_lips_family_of(const char *path);
const char *const *ag_lips_companions(const char *family);
ag_lips *ag_lips_open(const char *path, const char *companions, int card, char *why, size_t why_len);
void ag_lips_close(ag_lips *l);
size_t ag_lips_card_bytes(const ag_lips *l);
unsigned char *ag_lips_film(ag_lips *l, const ag_lips_ask *ask, size_t *len, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif

#endif
