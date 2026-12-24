#ifndef AIGEARBOX_CLEF_H
#define AIGEARBOX_CLEF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ag_model;
typedef struct ag_clef ag_clef;

enum { AG_CLEF_NONE = 0, AG_CLEF_NOUL = 1, AG_CLEF_CHOICE = 2, AG_CLEF_SCORE = 3, AG_CLEF_OPTION = 4 };

int ag_clef_is(const struct ag_model *m);
ag_clef *ag_clef_open(struct ag_model *m, char *why, size_t why_len);
void ag_clef_close(ag_clef *c);
size_t ag_clef_card_bytes(const ag_clef *c);

int ag_clef_run(ag_clef *c, const float *hidden, const int32_t *ids, const int32_t *order, int n, float *scores, int max, int *n_scores,
                char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
