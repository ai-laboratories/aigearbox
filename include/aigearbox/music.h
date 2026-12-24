#ifndef AIGEARBOX_MUSIC_H
#define AIGEARBOX_MUSIC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_compose_ask {
    const char *lyrics;
    float seconds;
    int64_t seed;
    const char *dump;
    const float *audio;
    int audio_frames;
    int audio_mode;
    float strength;
    float from, to;
    const char *parts;
    const float *style;
    int style_frames;
    int gaps;
    float gap_from[3], gap_to[3];
} ag_compose_ask;
enum { AG_COMPOSE_CONTINUE = 1, AG_COMPOSE_REWORK = 2, AG_COMPOSE_REDO = 3, AG_COMPOSE_ADD = 4, AG_COMPOSE_PULL_OUT = 5, AG_COMPOSE_JOIN = 6 };
enum { AG_COMPOSE_PIECES = 4 };

const char *ag_compose_ways(const char *path);

int ag_compose_piece_rate(const char *family);

typedef struct ag_composed {
    float *pcm;
    int n, rate;
    int round;
} ag_composed;
void ag_composed_free(ag_composed *t);

unsigned char *ag_composed_wav(const ag_composed *t, size_t *len);

const char *ag_compose_family_of(const char *path);

const char *const *ag_compose_companions(const char *family);

typedef struct ag_composer ag_composer;

ag_composer *ag_composer_open(const char *path, const char *companions, int card, char *why, size_t why_len);
void ag_composer_close(ag_composer *c);
size_t ag_composer_card_bytes(const ag_composer *c);
const char *ag_composer_family(const ag_composer *c);

int ag_compose(ag_composer *c, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
