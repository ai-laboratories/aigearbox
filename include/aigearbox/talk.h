#ifndef AIGEARBOX_TALK_H
#define AIGEARBOX_TALK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ag_model;
struct ag_session;
typedef struct ag_talk ag_talk;

int ag_talk_in(const char *path, char *why, size_t why_len);
ag_talk *ag_talk_open(const char *path, struct ag_model *m, char *why, size_t why_len);
void ag_talk_close(ag_talk *t);
size_t ag_talk_card_bytes(const ag_talk *t);
size_t ag_talk_card_reserve(void);
int ag_talk_rate(const ag_talk *t);

typedef struct ag_talk_ask {
    float temp;
    uint32_t seed;
    int max_frames;
} ag_talk_ask;

int ag_talk_say(ag_talk *t, struct ag_session *s, int slot, const int32_t *prompt, int n_prompt, const ag_talk_ask *ask, float **pcm, int *n,
                char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
