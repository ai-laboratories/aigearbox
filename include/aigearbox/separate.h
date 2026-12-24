#ifndef AIGEARBOX_SEPARATE_H
#define AIGEARBOX_SEPARATE_H

#include <stddef.h>

const char *ag_separate_family_of(const char *path);
const char *const *ag_separate_companions(const char *family);

typedef struct ag_separator ag_separator;
ag_separator *ag_separator_open(const char *path, const char *companions, int card, char *why, size_t why_len);
void ag_separator_close(ag_separator *s);
size_t ag_separator_card_bytes(const ag_separator *s);
const char *ag_separator_parts(ag_separator *s, int six);
int ag_separate(ag_separator *s, int six, const float *song, int n, float **out, int *n_parts, char *why, size_t why_len);

#define AG_SEPARATE_RATE 44100

#endif
