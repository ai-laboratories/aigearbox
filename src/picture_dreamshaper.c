#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "picture_internal.h"
#include "speak_torch.h"
#include "stfile.h"
#include "tokenizer_clip.h"
#include "torch_module.h"

#define DS_IDS 77
#define DS_STEPS 25
#define DS_GUIDANCE 7.0f
#define DS_SIDE 512

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static int ds_is_its(const char *path) {
    ag_st_file f;
    char why[256];
    if (ag_st_open(path, &f, why, sizeof(why)) != 0) return 0;
    const ag_st_tensor *k = ag_st_find(&f, "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight");
    const int its = k && k->n_dims == 2 && k->shape[1] == 768 && ag_st_find(&f, "model.diffusion_model.input_blocks.0.0.weight") &&
                    ag_st_find(&f, "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight") &&
                    ag_st_find(&f, "first_stage_model.decoder.conv_in.weight");
    ag_st_close(&f);
    return its;
}

typedef struct {
    const agt_sd_api *api;
    agt_sd *s;
    ag_clip_tok *tok;
    size_t in_ram;
} ds_t;

static void ds_close(void *p) {
    ds_t *t = p;
    if (!t) return;
    if (t->s) t->api->close(t->s);
    ag_clip_tok_close(t->tok);
    free(t);
}

static void *ds_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    ds_t *t = calloc(1, sizeof(*t));
    char vocab[1200], merges[1200], home[1024], code[1200];
    snprintf(vocab, sizeof(vocab), "%s/vocab.json", companions ? companions : ".");
    snprintf(merges, sizeof(merges), "%s/merges.txt", companions ? companions : ".");
    t->tok = ag_clip_tok_open(vocab, merges, why, why_len);
    if (!t->tok) goto fail;
    const agt_sd_api_get_fn get = (agt_sd_api_get_fn)ag_torch_symbol(AGT_SD_API_SYMBOL, home, sizeof(home), why, why_len);
    if (!get || !(t->api = get())) goto fail;
    snprintf(code, sizeof(code), "%s/pytorch/dreamshaper", home);
    ag_torch_ram_ask();
    t->s = t->api->open(code, path, card, why, why_len);
    t->in_ram = ag_torch_ram_took();
    if (!t->s) goto fail;
    return t;
fail:
    ds_close(t);
    return NULL;
}

static size_t ds_card_bytes(const void *p) { const ds_t *t = p; return t->api->card_bytes(t->s) + t->in_ram; }

static int ds_paint(void *p, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len) {
    ds_t *t = p;
    const int W = ask->width > 0 ? ask->width : DS_SIDE, H = ask->height > 0 ? ask->height : DS_SIDE;
    const int steps = ask->steps > 0 ? ask->steps : DS_STEPS;
    if (W % 64 || H % 64 || W > 1536 || H > 1536) {
        say(why, why_len, "a picture's sides are each a multiple of 64 from 64 to 1536 for DreamShaper (%dx%d asked)", W, H);
        return -1;
    }
    if (steps > 100) { say(why, why_len, "DreamShaper's steps are 1 to 100 (%d asked)", steps); return -1; }
    int32_t ids[DS_IDS], uids[DS_IDS];
    if (ag_clip_tokenize(t->tok, prompt, ids, DS_IDS, why, why_len) < 0 || ag_clip_tokenize(t->tok, "", uids, DS_IDS, why, why_len) < 0) return -1;
    const uint64_t seed = ask->seed ? ask->seed : (uint64_t)time(NULL);
    unsigned char *rgb = NULL;
    double ms[3];
    if (t->api->paint(t->s, ids, uids, W, H, steps, DS_GUIDANCE, seed, &rgb, ms, why, why_len) != 0) return -1;
    if (getenv("AG_PAINT_TIMES"))
        fprintf(stderr, "AG_PAINT_TIMES %.0f ms: the words %.0f, %d steps %.0f (%.0f a step), the VAE %.0f (%dx%d)\n", ms[0] + ms[1] + ms[2], ms[0],
                steps, ms[1], ms[1] / steps, ms[2], W, H);
    out->rgb = rgb, out->width = W, out->height = H;
    return 0;
}

static const char *const DS_COMPANIONS[] = {"stable-diffusion-v1-5/stable-diffusion-v1-5/tokenizer/vocab.json",
                                            "stable-diffusion-v1-5/stable-diffusion-v1-5/tokenizer/merges.txt", NULL};

const ag_paint_family ag_paint_dreamshaper = {"dreamshaper", ds_is_its, ds_open, ds_paint, ds_card_bytes, ds_close, DS_COMPANIONS, 0};
