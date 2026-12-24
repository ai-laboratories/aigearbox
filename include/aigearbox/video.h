#ifndef AIGEARBOX_VIDEO_H
#define AIGEARBOX_VIDEO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AG_FILM_PICTURES 10
typedef struct ag_film_picture {
    const unsigned char *rgb;
    int w, h, frame;
} ag_film_picture;

void ag_film_own_size(const char *path, int *w, int *h);

typedef struct ag_film_ask {
    int width, height;
    int frames;
    int fps;
    int64_t seed;
    const struct ag_film_picture *pics;
    int n_pics;
    void (*step)(void *ctx, int done, int of);
    void *ctx;
} ag_film_ask;

typedef struct ag_filmed {
    unsigned char *rgb;
    int frames, width, height, fps;
    double ms[4];
} ag_filmed;
void ag_filmed_free(ag_filmed *f);

const char *ag_film_family_of(const char *path);

const char *const *ag_film_companions(const char *family);

size_t ag_film_ram_most(const char *path);

typedef struct ag_filmer ag_filmer;

ag_filmer *ag_filmer_open(const char *path, const char *companions, int card, char *why, size_t why_len);
void ag_filmer_close(ag_filmer *v);
size_t ag_filmer_card_bytes(const ag_filmer *v);
const char *ag_filmer_family(const ag_filmer *v);

int ag_film(ag_filmer *v, const char *prompt, const ag_film_ask *ask, ag_filmed *out, char *why, size_t why_len);

unsigned char *ag_film_mp4(ag_filmer *v, const char *prompt, const ag_film_ask *ask, size_t *len, ag_filmed *raw, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
