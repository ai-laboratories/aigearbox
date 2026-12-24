#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"
#include "stfile.h"
#include "torch_module.h"
#include "video_internal.h"
#include "wan_torch.h"

static int wan_is_its(const char *path) {
    ag_st_file f;
    char why[256];
    if (ag_st_open(path, &f, why, sizeof(why)) != 0) return 0;
    const ag_st_tensor *lay = ag_st_find(&f, "patch_embedding.weight"), *t6 = ag_st_find(&f, "condition_embedder.time_proj.weight");
    const int its = lay && lay->n_dims == 5 && lay->shape[0] == 3072 && lay->shape[1] == 48 && t6 && t6->shape[0] == 6 * 3072 && ag_st_find(&f, "blocks.29.ffn.net.2.weight") &&
                    !ag_st_find(&f, "blocks.30.ffn.net.2.weight") && !ag_st_find(&f, "blocks.0.attn2.add_k_proj.weight");
    ag_st_close(&f);
    return its;
}

typedef struct {
    const agt_wan_api *api;
    agt_wan *w;
    ag_vocab *vocab;
    size_t in_ram;
} wan_t;

static void wan_close(void *p) {
    wan_t *t = p;
    if (!t) return;
    if (t->w) t->api->close(t->w);
    ag_vocab_free(t->vocab);
    free(t);
}

static void *wan_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    wan_t *t = calloc(1, sizeof(*t));
    char sp[1200], home[1024], code[1200];
    if (!t) { snprintf(why, why_len, "no memory to open Wan 2.2"); return NULL; }
    snprintf(sp, sizeof(sp), "%s/spiece.model", companions ? companions : ".");
    t->vocab = ag_vocab_spiece(sp, why, why_len);
    if (!t->vocab) goto fail;
    const agt_wan_api_get_fn get = (agt_wan_api_get_fn)ag_torch_symbol(AGT_WAN_API_SYMBOL, home, sizeof(home), why, why_len);
    if (!get || !(t->api = get())) goto fail;
    snprintf(code, sizeof(code), "%s/pytorch/wan-video", home);
    ag_torch_ram_ask();
    t->w = t->api->open(code, path, companions ? companions : ".", card, why, why_len);
    t->in_ram = ag_torch_ram_took();
    if (!t->w) goto fail;
    return t;
fail:
    wan_close(t);
    return NULL;
}

static size_t wan_card_bytes(const void *p) { const wan_t *t = p; return t->api->card_bytes(t->w) + t->in_ram; }

static char *cleaned(const char *s) {
    char *out = malloc(strlen(s) + 1), *o = out;
    if (!out) return NULL;
    for (; *s; s++) {
        const int blank = *s == ' ' || (*s >= '\t' && *s <= '\r');
        if (!blank) *o++ = *s;
        else if (o > out && o[-1] != ' ') *o++ = ' ';
    }
    while (o > out && o[-1] == ' ') o--;
    *o = 0;
    return out;
}

static int wan_film(void *p, const char *prompt, const ag_film_ask *ask, void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx, int keep, ag_filmed *out, char *why, size_t why_len) {
    wan_t *t = p;
    int32_t ids[AGT_WAN_PIECES];
    char *clean = cleaned(prompt);
    int n = clean ? ag_vocab_tokenize(t->vocab, clean, strlen(clean), 1, ids, AGT_WAN_PIECES - 1) : -1;
    free(clean);
    if (n < 0) { snprintf(why, why_len, "the prompt could not be read into UMT5's pieces"); return -1; }
    if (n > AGT_WAN_PIECES - 1) n = AGT_WAN_PIECES - 1;
    ids[n++] = ag_vocab_eos(t->vocab) >= 0 ? ag_vocab_eos(t->vocab) : 1;
    unsigned char *rgb = NULL;
    if (t->api->film(t->w, ids, n, ask->width, ask->height, ask->frames, (uint64_t)ask->seed, ask->pics, ask->n_pics, ask->step, pictures, ctx, keep ? &rgb : NULL, out->ms, why, why_len) != 0) return -1;
    out->rgb = rgb, out->frames = ask->frames, out->width = ask->width, out->height = ask->height, out->fps = ask->fps;
    return 0;
}

static const char *const WAN_COMPANIONS[] = {"QuantStack/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q8_0.gguf", "city96/umt5-xxl-encoder-gguf/umt5-xxl-encoder-Q8_0.gguf",
                                             "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/tokenizer/spiece.model", "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/vae/diffusion_pytorch_model.safetensors",
                                             "lightx2v/Autoencoders/lighttaew2_2_v2.safetensors", NULL};

const ag_film_family ag_film_wan = {"wan-video", wan_is_its, wan_open, wan_film, wan_card_bytes, wan_close, WAN_COMPANIONS, 1280, 704, (size_t)5200 << 20};
