#ifndef AIGEARBOX_SPEAK_TORCH_H
#define AIGEARBOX_SPEAK_TORCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AGT_API_VERSION 1
#define AGT_API_SYMBOL "agt_api_get"

typedef struct agt_kokoro agt_kokoro;

typedef struct agt_api {
    int version;
    agt_kokoro *(*kokoro_open)(const char *code_dir, const char *weights, int card, char *why, size_t why_len);
    int (*kokoro_say)(agt_kokoro *k, const int64_t *ids, int n, const char *voice_file, int voice_row, float speed, float noise,
                      uint64_t seed, float **pcm, int *n_pcm, double *ms, char *why, size_t why_len);
    size_t (*kokoro_card_bytes)(const agt_kokoro *k);
    void (*kokoro_close)(agt_kokoro *k);
} agt_api;

typedef const agt_api *(*agt_api_get_fn)(void);

#define AGT_LTX_API_SYMBOL "agt_ltx_api_get"

typedef struct agt_ltx agt_ltx;
struct ag_film_picture;

typedef struct agt_ltx_api {
    agt_ltx *(*open)(const char *code_dir, const char *model, const char *companions, int card, char *why, size_t why_len);
    int (*film)(agt_ltx *l, const int32_t *ids, int n, int width, int height, int frames, int fps, uint64_t seed,
                const struct ag_film_picture *pics, int n_pics,
                void (*step)(void *ctx, int done, int of), void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx,
                unsigned char **rgb, double *ms, char *why, size_t why_len);
    size_t (*card_bytes)(const agt_ltx *l);
    void (*close)(agt_ltx *l);
} agt_ltx_api;

typedef const agt_ltx_api *(*agt_ltx_api_get_fn)(void);

#define AGT_SD_API_SYMBOL "agt_sd_api_get"

typedef struct agt_sd agt_sd;

typedef struct agt_sd_api {
    agt_sd *(*open)(const char *code_dir, const char *model, int card, char *why, size_t why_len);
    int (*paint)(agt_sd *s, const int32_t *ids, const int32_t *uids, int width, int height, int steps, float guidance, uint64_t seed,
                 unsigned char **rgb, double *ms, char *why, size_t why_len);
    size_t (*card_bytes)(const agt_sd *s);
    void (*close)(agt_sd *s);
} agt_sd_api;

typedef const agt_sd_api *(*agt_sd_api_get_fn)(void);

#ifdef __cplusplus
}
#endif
#endif
