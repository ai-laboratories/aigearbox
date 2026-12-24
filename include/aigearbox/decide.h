#ifndef AIGEARBOX_DECIDE_H
#define AIGEARBOX_DECIDE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ag_model;
typedef struct ag_decider ag_decider;

int ag_decider_is(const struct ag_model *m);
ag_decider *ag_decider_open(struct ag_model *m, int card_index, char *why, size_t why_len);
void ag_decider_close(ag_decider *d);
size_t ag_decider_card_bytes(const ag_decider *d);
int ag_decider_context(const ag_decider *d);
int ag_decider_width(const ag_decider *d);

int ag_decider_run(ag_decider *d, const float *media, int n_media, const int32_t *ids, int n_ids, const int *markers, int n_markers, int column,
                   float *scores, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
