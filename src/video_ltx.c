#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"
#include "speak_torch.h"
#include "stfile.h"
#include "torch_module.h"
#include "video_internal.h"

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

enum { IDS = 256 };

static int ltx_is_its(const char *path) {
    ag_st_file f;
    char why[256];
    if (ag_st_open(path, &f, why, sizeof(why)) != 0) return 0;
    const ag_st_tensor *q = ag_st_find(&f, "model.diffusion_model.transformer_blocks.27.attn1.to_q.weight");
    const int its = q && q->kind == AG_ST_F8_E4M3 && !ag_st_find(&f, "model.diffusion_model.transformer_blocks.28.attn1.to_q.weight") &&
                    ag_st_find(&f, "model.diffusion_model.adaln_single.linear.weight") && ag_st_find(&f, "vae.decoder.conv_in.conv.weight");
    ag_st_close(&f);
    return its;
}

typedef struct {
    const agt_ltx_api *api;
    agt_ltx *l;
    ag_vocab *vocab;
    size_t in_ram;
} ltx_t;

static void ltx_close(void *p) {
    ltx_t *t = p;
    if (!t) return;
    if (t->l) t->api->close(t->l);
    ag_vocab_free(t->vocab);
    free(t);
}

static void *ltx_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    ltx_t *t = calloc(1, sizeof(*t));
    char sp[1200], home[1024], code[1200];
    snprintf(sp, sizeof(sp), "%s/spiece.model", companions ? companions : ".");
    t->vocab = ag_vocab_spiece(sp, why, why_len);
    if (!t->vocab) goto fail;
    const agt_ltx_api_get_fn get = (agt_ltx_api_get_fn)ag_torch_symbol(AGT_LTX_API_SYMBOL, home, sizeof(home), why, why_len);
    if (!get || !(t->api = get())) goto fail;
    snprintf(code, sizeof(code), "%s/pytorch/ltx-video", home);
    ag_torch_ram_ask();
    t->l = t->api->open(code, path, companions ? companions : ".", card, why, why_len);
    t->in_ram = ag_torch_ram_took();
    if (!t->l) goto fail;
    return t;
fail:
    ltx_close(t);
    return NULL;
}

static size_t ltx_card_bytes(const void *p) { const ltx_t *t = p; return t->api->card_bytes(t->l) + t->in_ram; }

static int ltx_film(void *p, const char *prompt, const ag_film_ask *ask, void (*pictures)(void *ctx, const unsigned char *rgb, int n), void *ctx,
                    int keep, ag_filmed *out, char *why, size_t why_len) {
    ltx_t *t = p;
    int32_t ids[IDS];
    int n = ag_vocab_tokenize(t->vocab, prompt, strlen(prompt), 1, ids, IDS - 1);
    if (n < 0) { say(why, why_len, "the prompt could not be read into T5's ids"); return -1; }
    if (n > IDS - 1) n = IDS - 1;
    ids[n++] = ag_vocab_eos(t->vocab) >= 0 ? ag_vocab_eos(t->vocab) : 1;
    const int frames = ask->frames;
    unsigned char *rgb = NULL;
    if (t->api->film(t->l, ids, n, ask->width, ask->height, frames, ask->fps, (uint64_t)ask->seed, ask->pics, ask->n_pics,
                     ask->step, pictures, ctx, keep ? &rgb : NULL,
                     out->ms, why, why_len) != 0)
        return -1;
    out->rgb = rgb, out->frames = frames, out->width = ask->width, out->height = ask->height, out->fps = ask->fps;
    return 0;
}

static const char *const LTX_COMPANIONS[] = {"diffusers/t5-nf4/model-00001-of-00002.safetensors", "diffusers/t5-nf4/model-00002-of-00002.safetensors",
                                             "Lightricks/LTX-Video/tokenizer/spiece.model", NULL};

const ag_film_family ag_film_ltx = {"ltx-video", ltx_is_its, ltx_open, ltx_film, ltx_card_bytes, ltx_close, LTX_COMPANIONS, 768, 512, 0};
