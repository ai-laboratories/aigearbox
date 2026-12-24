#ifndef AIGEARBOX_SEPARATE_TORCH_H
#define AIGEARBOX_SEPARATE_TORCH_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct agt_demucs agt_demucs;

typedef agt_demucs *(*agt_demucs_open_fn)(const char *file4, const char *file6, const char *programs, int card, char *why, size_t why_len);
typedef void (*agt_demucs_close_fn)(agt_demucs *d);
typedef const char *(*agt_demucs_parts_fn)(agt_demucs *d, int six);
typedef int (*agt_demucs_separate_fn)(agt_demucs *d, int six, const float *song, int n, float **out, int *n_parts, char *why, size_t why_len);
typedef size_t (*agt_demucs_card_bytes_fn)(agt_demucs *d);

#ifdef __cplusplus
}
#endif

#endif
