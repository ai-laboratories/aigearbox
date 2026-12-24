#ifndef AIGEARBOX_PHONEMIZE_H
#define AIGEARBOX_PHONEMIZE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int ag_phonemize_en(const char *text, char **out, char *why, size_t why_len);

int ag_phonemize_en_words(const char *text, char **out, char *why, size_t why_len);

int ag_phonemize_en_tokens(const char *text, char ***sounds, int **space, int *n, char *why, size_t why_len);
void ag_phonemize_free(char **sounds, int *space, int n);

#ifdef __cplusplus
}
#endif
#endif
