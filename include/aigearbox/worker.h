#ifndef AIGEARBOX_WORKER_H
#define AIGEARBOX_WORKER_H

#include <stddef.h>
#include <stdint.h>

#include "aigearbox/chat.h"
#include "aigearbox/model.h"
#include "aigearbox/sample.h"
#include "aigearbox/sched.h"
#include "aigearbox/hear.h"
#include "aigearbox/lips.h"
#include "aigearbox/speak.h"
#include "aigearbox/music.h"
#include "aigearbox/picture.h"
#include "aigearbox/video.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_worker_config {
    char model[1024];
    ag_placement placement;
    int card, n_ctx, n_threads, n_slots;
    int cache_bits;
    int loops;
    int self_spec;
    int keep_split, n_layers_experts_in_memory;
    char cpu_cores[256];
    int card_sms;
    const char *chat_template;
    const char *ollama_template;
    char ollama_renderer[64];
    char ollama_parser[64];
    int ollama_thinks;
    char mmproj[1024];
    char mtp[1024];
    char companions[1024];
    size_t card_need;
    int ram_ok;
    size_t card_promised;
} ag_worker_config;

typedef struct ag_supervisor ag_supervisor;

enum { AG_SUP_EOG = -1, AG_SUP_LENGTH = -2, AG_SUP_CANCELLED = -3, AG_SUP_FAILED = -4 };

typedef void (*ag_on_word)(int32_t id, void *ud);
typedef void (*ag_on_end)(int why, const char *words, void *ud);

ag_supervisor *ag_supervisor_start(const ag_worker_config *cfg, char *why, size_t why_len);
ag_supervisor *ag_supervisor_start2(const ag_worker_config *cfg, size_t *card_short, char *why, size_t why_len);

int ag_supervisor_down(ag_supervisor *sv, size_t *copied, size_t *let_go, size_t *kept, double *secs, char *why, size_t why_len);
int ag_supervisor_up(ag_supervisor *sv, size_t promised, size_t *short_bytes, double *secs, char *why, size_t why_len);
const ag_worker_config *ag_supervisor_config(const ag_supervisor *sv);

const ag_model *ag_supervisor_model(const ag_supervisor *sv);
const ag_chat *ag_supervisor_chat(const ag_supervisor *sv);

long ag_supervisor_submit(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                          const ag_sampling *sp, ag_on_word on_word, ag_on_end on_end, void *ud, char *why, size_t why_len);
long ag_supervisor_submit_ex(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                             const ag_sampling *sp, ag_on_word on_word, ag_on_end on_end, void (*on_cached)(int cached, void *ud),
                             void *ud, char *why, size_t why_len);
struct ag_media;
long ag_supervisor_submit_media(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                                const ag_sampling *sp, const struct ag_media *media, int n_media, ag_on_word on_word, ag_on_end on_end,
                                void (*on_cached)(int cached, void *ud), void *ud, char *why, size_t why_len);
long ag_supervisor_submit_full(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                               const ag_sampling *sp, const struct ag_media *media, int n_media, const ag_ask_grammar *gr, ag_on_word on_word,
                               ag_on_end on_end, void (*on_cached)(int cached, void *ud), void *ud, char *why, size_t why_len);
int ag_supervisor_embed(ag_supervisor *sv, const int32_t *ids, int n, float *out, int max, int *dim, char *why, size_t why_len);
int ag_supervisor_joint(ag_supervisor *sv, const int32_t *ids, const int32_t *order, int n, const ag_media *media, int n_media, float *out, int max,
                        int *n_out, char *why, size_t why_len);
int ag_supervisor_embed_media(ag_supervisor *sv, const int32_t *ids, int n, const ag_media *media, int n_media, float *out, int max, int *dim,
                              char *why, size_t why_len);
int ag_supervisor_score(ag_supervisor *sv, const int32_t *ids, int n_ids, const int32_t *cand, int n_cand, float *out, char *why, size_t why_len);
int ag_supervisor_decide(ag_supervisor *sv, const int32_t *ids, int n_ids, const ag_media *media, int n_media, const int32_t *markers, int n_markers,
                         int column, float *out, char *why, size_t why_len);
int ag_supervisor_score_media(ag_supervisor *sv, const int32_t *ids, int n_ids, const ag_media *media, int n_media, const int32_t *cand, int n_cand,
                              float *out, char *why, size_t why_len);
int ag_supervisor_hears(const ag_supervisor *sv);
int ag_supervisor_hear(ag_supervisor *sv, const float *pcm, int n, const ag_hear_ask *ask, char **heard, size_t *heard_len, char *why, size_t why_len);
int ag_supervisor_speaks(const ag_supervisor *sv);
int ag_supervisor_speak(ag_supervisor *sv, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len);
struct ag_talk_ask;
int ag_supervisor_talk(ag_supervisor *sv, const int32_t *ids, int n, const struct ag_talk_ask *ask, ag_spoken *out, char *why, size_t why_len);
int ag_supervisor_make_voice(ag_supervisor *sv, const unsigned char *rec, size_t rn, const char *name, const char *ref_text, int *frames, char *why,
                             size_t why_len);
int ag_supervisor_paints(const ag_supervisor *sv);
int ag_supervisor_paint(ag_supervisor *sv, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len);

int ag_supervisor_composes(const ag_supervisor *sv);
int ag_supervisor_separates(const ag_supervisor *sv);
int ag_supervisor_separate(ag_supervisor *sv, const float *song, int frames, int six, float **out, int *n_parts, char *names, size_t names_len,
                           char *why, size_t why_len);
int ag_supervisor_compose(ag_supervisor *sv, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len);

int ag_supervisor_films(const ag_supervisor *sv);
int ag_supervisor_film(ag_supervisor *sv, const char *prompt, const ag_film_ask *ask, unsigned char **mp4, size_t *len, char *why,
                       size_t why_len);
int ag_supervisor_lipsyncs(const ag_supervisor *sv);
void ag_supervisor_end_now(ag_supervisor *sv);
int ag_supervisor_lips(ag_supervisor *sv, const ag_lips_ask *ask, unsigned char **mp4, size_t *len, char *why, size_t why_len);
void ag_supervisor_cancel(ag_supervisor *sv, long rid);
int ag_supervisor_read_so_far(ag_supervisor *sv, long rid, int *done, int *total);
void ag_supervisor_hold(ag_supervisor *sv);
void ag_supervisor_go(ag_supervisor *sv);

int ag_supervisor_answer(ag_supervisor *sv, const char *request, size_t request_len, int n_predict,
                         void (*on_token)(int32_t id, void *ud), void *ud, char *why, size_t why_len);

const char *ag_supervisor_state(const ag_supervisor *sv);
int ag_supervisor_restarts(const ag_supervisor *sv);
const ag_place *ag_supervisor_place(const ag_supervisor *sv);
int ag_supervisor_slots(const ag_supervisor *sv);

void ag_supervisor_stop(ag_supervisor *sv);

#ifdef __cplusplus
}
#endif

#endif
