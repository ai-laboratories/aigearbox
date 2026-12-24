#ifndef AIGEARBOX_HEAR_INTERNAL_H
#define AIGEARBOX_HEAR_INTERNAL_H

#include "aigearbox/hear.h"

typedef struct ag_hear_family {
    const char *name;
    int (*is_its)(const unsigned char *head, size_t n);
    void *(*open)(const char *path, int card, char *why, size_t why_len);
    int (*hear)(void *m, const float *pcm, int n, const ag_hear_ask *ask, ag_heard *out, char *why, size_t why_len);
    size_t (*card_bytes)(const void *m);
    void (*close)(void *m);
    const char *const *languages;
    int test_samples;
} ag_hear_family;

extern const ag_hear_family ag_hear_whisper;
extern const ag_hear_family ag_hear_parakeet;

typedef struct ag_fft {
    int n_table;
    float *sin_t, *cos_t;
} ag_fft;
void ag_fft_init(ag_fft *f, int n_table);
void ag_fft_free(ag_fft *f);
void ag_fft_real(const ag_fft *f, float *in, int n, float *out);
void ag_hann_periodic(int n, float *w);

#define AG_HEAR_N_LANGUAGES 100
extern const char *const ag_hear_lang_code[AG_HEAR_N_LANGUAGES];
extern const char *const ag_hear_lang_name[AG_HEAR_N_LANGUAGES];
int ag_hear_lang_index(const char *code_or_name);

#endif
