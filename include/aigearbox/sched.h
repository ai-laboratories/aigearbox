#ifndef AIGEARBOX_SCHED_H
#define AIGEARBOX_SCHED_H

#include <stddef.h>
#include <stdint.h>

#include "aigearbox/model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_sched ag_sched;

enum { AG_END_EOG = -1, AG_END_LENGTH = -2, AG_END_CANCELLED = -3, AG_END_FAILED = -4 };
typedef void (*ag_on_id)(int request, int32_t id, int done, void *ud);

ag_sched *ag_sched_new(ag_model *m, ag_session *s);
void ag_sched_free(ag_sched *q);

int ag_sched_add(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict, ag_on_id on_id, void *ud);
struct ag_sampling;
int ag_sched_add_sampled(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict,
                         const struct ag_sampling *sp, ag_on_id on_id, void *ud);
struct ag_picture;
struct ag_vision;
struct ag_sound_piece;
struct ag_audio;
typedef struct ag_media {
    int start, n_tokens, n_pos, nx;
    struct ag_picture *pic;
    struct ag_sound_piece *snd;
} ag_media;
void ag_sched_set_vision(ag_sched *q, struct ag_vision *v);
void ag_sched_set_audio(ag_sched *q, struct ag_audio *a);
int ag_sched_add_media(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict,
                       const struct ag_sampling *sp, ag_media *media, int n_media, ag_on_id on_id, void *ud);
typedef struct {
    const char *gbnf;
    size_t len;
    const int32_t *prefill;
    int n_prefill;
    int lazy;
    const char *patterns;
    size_t patterns_len;
    const int32_t *trigger_tokens;
    int n_trigger_tokens;
} ag_ask_grammar;
int ag_sched_add_full(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict,
                      const struct ag_sampling *sp, ag_media *media, int n_media, const ag_ask_grammar *gr, ag_on_id on_id, void *ud);
int ag_sched_set_slot(ag_sched *q, int req, int slot);

typedef void (*ag_on_score)(int request, const float *logits, int n, void *ud);
int ag_sched_set_score(ag_sched *q, int req, const int32_t *cand, int n, ag_on_score on_score);
int ag_sched_cancel(ag_sched *q, int req);
int ag_sched_cached(const ag_sched *q, int req);
int ag_sched_reading(const ag_sched *q, int *req, int *done, int *total, int max);

int ag_sched_step(ag_sched *q, char *why, size_t why_len);

int ag_sched_borrow_slot(ag_sched *q);

#ifdef __cplusplus
}
#endif

#endif
