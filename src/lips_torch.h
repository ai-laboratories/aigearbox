#ifndef AIGEARBOX_LIPS_TORCH_H
#define AIGEARBOX_LIPS_TORCH_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct agt_lips agt_lips;

typedef agt_lips *(*agt_lips_open_fn)(const char *family, const char *unet, const char *vae, const char *ear, const char *programs, const char *faces, int card, char *why, size_t why_len);
typedef void (*agt_lips_close_fn)(agt_lips *l);
typedef size_t (*agt_lips_card_bytes_fn)(agt_lips *l);
typedef int (*agt_lips_paint_fn)(agt_lips *l, unsigned char *rgb, int n, int w, int h, const float *voice, int n_voice, int steps, unsigned long long seed, int face, int test,
                                 void (*step)(void *ctx, int done, int of), void *ctx, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif

#endif
