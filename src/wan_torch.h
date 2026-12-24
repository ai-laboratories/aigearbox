#ifndef AIGEARBOX_WAN_TORCH_H
#define AIGEARBOX_WAN_TORCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AGT_WAN_API_SYMBOL "agt_wan_api_get"
#define AGT_WAN_PIECES 512

typedef struct agt_wan agt_wan;
struct ag_film_picture;

typedef struct agt_wan_api {
    agt_wan *(*open)(const char *code_dir, const char *model, const char *companions, int card, char *why, size_t why_len);
    int (*film)(agt_wan *w, const int32_t *ids, int n, int width, int height, int frames, uint64_t seed, const struct ag_film_picture *pics, int n_pics, void (*step)(void *ctx, int done, int of),
                void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx, unsigned char **rgb, double *ms, char *why, size_t why_len);
    size_t (*card_bytes)(const agt_wan *w);
    void (*close)(agt_wan *w);
} agt_wan_api;

typedef const agt_wan_api *(*agt_wan_api_get_fn)(void);

#ifdef __cplusplus
}
#endif

#endif
