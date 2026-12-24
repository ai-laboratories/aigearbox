#ifndef AIGEARBOX_SAMPLE_H
#define AIGEARBOX_SAMPLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AG_SEED_RANDOM 0xFFFFFFFFu

typedef struct ag_sampling {
    float temp;
    int top_k;
    float top_p;
    float min_p;
    int penalty_last_n;
    float penalty_repeat;
    float penalty_freq, penalty_present;
    uint32_t seed;
    int min_keep;
    int n_probs;
} ag_sampling;

struct ag_model;

void ag_sampling_defaults(ag_sampling *sp, const struct ag_model *m);

typedef struct ag_sampler ag_sampler;

ag_sampler *ag_sampler_new(const ag_sampling *sp, int n_vocab);
void ag_sampler_free(ag_sampler *s);
void ag_sampler_accept(ag_sampler *s, int32_t token);
int32_t ag_sampler_sample(ag_sampler *s, const float *logits);
int ag_sampler_cand_ok(const ag_sampler *s, int n_cand);
int32_t ag_sampler_sample_cand(ag_sampler *s, const int32_t *ids, const float *vals, int n);
uint32_t ag_sampler_seed(const ag_sampler *s);

#ifdef __cplusplus
}
#endif

#endif
