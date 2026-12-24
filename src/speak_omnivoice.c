#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "aigearbox/sound.h"
#include "card_ram.h"
#include "json.h"
#include "model_internal.h"
#include "speak_internal.h"
#include "speak_omnivoice_tables.h"

#define O_MAX_LAYERS 64
#define O_K 8
#define O_RATE 24000
#define O_HOP 960
#define O_MAX_NODES 8192
#define O_NUM_STEP 32
#define O_GUIDANCE 2.0f
#define O_T_SHIFT 0.1f
#define O_LAYER_PENALTY 5.0f
#define O_POS_TEMP 5.0f
#define O_CHUNK_SEC 15.0f
#define O_CHUNK_THRESHOLD_SEC 30.0f
#define O_MIN_CHUNK_LEN 3
#define O_MAX_VOICE_SEC 15

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

typedef struct {
    struct ggml_tensor *in_norm, *post_norm, *qkv, *o, *q_norm, *k_norm, *gate_up, *down;
} olayer_t;

typedef struct {
    struct ggml_tensor *a, *inv_b;
} osnake_t;

typedef struct {
    osnake_t s1, s2;
    struct ggml_tensor *c1w, *c1b, *c2w, *c2b;
    int dil;
} ores_t;

typedef struct {
    osnake_t s1;
    struct ggml_tensor *ctw, *ctb;
    int stride, kernel, pad, out_pad, out_ch;
    ores_t ru[3];
} oblock_t;

typedef struct omni {
    int hidden, n_layers, n_head, n_kv, hd, V, mask_id;
    float eps, theta;
    int sp_lang_start, sp_lang_end, sp_instruct_start, sp_instruct_end, sp_text_start, sp_text_end;
    ag_model *tm;
    struct ggml_context *tmeta;
    ggml_backend_t card, cpu;
    struct ggml_context *wctx, *cctx;
    ggml_backend_buffer_t wbuf, cbuf;
    olayer_t L[O_MAX_LAYERS];
    struct ggml_tensor *embed, *audio_emb, *audio_heads, *norm;
    struct ggml_tensor *rvq_embed[O_K], *rvq_out_w[O_K], *rvq_out_b[O_K], *fc2_w, *fc2_b;
    struct ggml_tensor *c1w, *c1b, *c2w, *c2b;
    osnake_t s_final;
    oblock_t blk[5];
    struct ggml_context *gctx;
    ggml_gallocr_t gal;
    struct ggml_cgraph *gf;
    int g_S, g_T;
    struct ggml_tensor *g_text, *g_shift, *g_mask, *g_inv, *g_pos, *g_attn, *g_cond, *g_uncond;
    char path[4096], companions[4096], codec[4096 + 256 + 2];
    struct oenc *enc;
    size_t enc_bytes;
} omni_t;

static uint64_t rd64(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = v << 8 | p[i];
    return v;
}

static int head_arch(const char *path, char *arch, size_t n) {
    arch[0] = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    unsigned char h[128];
    const size_t got = fread(h, 1, sizeof(h), f);
    fclose(f);
    if (got < 24 + 8 + 20 + 4 + 8 || memcmp(h, "GGUF", 4) || rd64(h + 24) != 20 || memcmp(h + 32, "general.architecture", 20) || h[52] != 8) return -1;
    const uint64_t vl = rd64(h + 56);
    if (vl == 0 || vl >= n || 64 + vl > got) return -1;
    memcpy(arch, h + 64, vl), arch[vl] = 0;
    return 0;
}

static int is_omnivoice(const char *path) {
    char a[64];
    return head_arch(path, a, sizeof(a)) == 0 && !strcmp(a, "omnivoice-lm");
}

static int find_codec(const char *path, const char *companions, char *out, size_t n) {
    char dirs[2][4096], want[300] = "";
    snprintf(dirs[0], sizeof(dirs[0]), "%s", companions && *companions ? companions : "");
    snprintf(dirs[1], sizeof(dirs[1]), "%s", path);
    char *slash = strrchr(dirs[1], '/');
    if (slash) *slash = 0;
    else snprintf(dirs[1], sizeof(dirs[1]), ".");
    {
        const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path, *dash = strrchr(base, '-'), *dot = strstr(base, ".gguf");
        if (!strncmp(base, "omnivoice-base-", 15) && dash && dot && dot > dash + 1) snprintf(want, sizeof(want), "omnivoice-tokenizer%.*s", (int)(dot - dash + 5), dash);
    }
    for (int d = 0; d < 2; d++) {
        if (!dirs[d][0]) continue;
        DIR *dp = opendir(dirs[d]);
        if (!dp) continue;
        struct dirent *e;
        char first[4096 + 256 + 2] = "";
        while ((e = readdir(dp))) {
            const size_t l = strlen(e->d_name);
            if (l < 5 || strcmp(e->d_name + l - 5, ".gguf")) continue;
            char p[4096 + 256 + 2], a[64];
            snprintf(p, sizeof(p), "%.4095s/%.255s", dirs[d], e->d_name);
            if (head_arch(p, a, sizeof(a)) != 0 || strcmp(a, "omnivoice-tokenizer")) continue;
            if (want[0] && !strcmp(e->d_name, want)) {
                snprintf(out, n, "%s", p);
                closedir(dp);
                return 0;
            }
            if (!first[0]) snprintf(first, sizeof(first), "%s", p);
        }
        closedir(dp);
        if (first[0]) { snprintf(out, n, "%s", first); return 0; }
    }
    return -1;
}

static long long kv_int(const struct gguf_context *g, const char *key, long long dflt) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return dflt;
    switch (gguf_get_kv_type(g, id)) {
    case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
    case GGUF_TYPE_INT32: return gguf_get_val_i32(g, id);
    case GGUF_TYPE_UINT64: return (long long)gguf_get_val_u64(g, id);
    case GGUF_TYPE_INT64: return gguf_get_val_i64(g, id);
    default: return dflt;
    }
}

static double kv_float(const struct gguf_context *g, const char *key, double dflt) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return dflt;
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(g, id);
    return (double)kv_int(g, key, (long long)dflt);
}

static void o_close(void *p);
static struct oenc *enc_load(struct omni *o, char *why, size_t why_len);
static void enc_free(struct oenc *e);

static float bf16f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void to_f32(const void *raw, enum ggml_type t, size_t n, float *out) {
    if (t == GGML_TYPE_F32) memcpy(out, raw, n * sizeof(float));
    else if (t == GGML_TYPE_F16) ggml_fp16_to_fp32_row(raw, out, (int64_t)n);
    else if (t == GGML_TYPE_BF16) for (size_t i = 0; i < n; i++) out[i] = bf16f(((const uint16_t *)raw)[i]);
    else ggml_get_type_traits(t)->to_float(raw, out, (int64_t)n);
}

static void *read_raw(FILE *f, size_t base, const struct gguf_context *g, int64_t i, size_t nb) {
    void *b = malloc(nb ? nb : 1);
    if (!b || fseeko(f, (off_t)(base + gguf_get_tensor_offset(g, i)), SEEK_SET) != 0 || fread(b, 1, nb, f) != nb) { free(b); return NULL; }
    return b;
}

static int put_tensor(FILE *f, size_t base, const struct gguf_context *g, struct ggml_context *meta, const char *name, struct ggml_tensor *dst, size_t off,
                      int as_f32) {
    const int64_t ti = gguf_find_tensor(g, name);
    struct ggml_tensor *st = ggml_get_tensor(meta, name);
    if (ti < 0 || !st) return -1;
    const size_t nb = ggml_nbytes(st), ne = (size_t)ggml_nelements(st);
    void *raw = read_raw(f, base, g, ti, nb);
    if (!raw) return -1;
    if (as_f32) {
        float *w = malloc(sizeof(float) * ne);
        to_f32(raw, st->type, ne, w);
        ggml_backend_tensor_set(dst, w, off, sizeof(float) * ne);
        free(w);
    } else ggml_backend_tensor_set(dst, raw, off, nb);
    free(raw);
    return 0;
}

static const char *const O_SPECIALS[] = {"<|endoftext|>", "<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>", "<|instruct_end|>",
                                         "<|text_start|>", "<|text_end|>", NULL};

enum { C_AS_IS, C_F32, C_F16, C_CTW, C_SNAKE_A, C_SNAKE_INV };

typedef struct {
    const char *name;
    struct ggml_tensor *t;
    int how;
} ld_t;

static int ld_fill(FILE *f, size_t base, const struct gguf_context *cg, struct ggml_context *cmeta, const ld_t *ld, int nld, const char *codec, char *why,
                   size_t why_len) {
    for (int i = 0; i < nld; i++) {
        const int64_t ti = gguf_find_tensor(cg, ld[i].name);
        struct ggml_tensor *s = ggml_get_tensor(cmeta, ld[i].name);
        if (ti < 0 || !s) { say(why, why_len, "%s lacks %s", codec, ld[i].name); return -1; }
        const size_t nb = ggml_nbytes(s), ne = (size_t)ggml_nelements(s);
        void *raw = read_raw(f, base, cg, ti, nb);
        if (!raw) { say(why, why_len, "%s is cut short", codec); return -1; }
        if (ld[i].how == C_AS_IS) {
            if (nb != ggml_nbytes(ld[i].t)) { free(raw); say(why, why_len, "%s's %s is not the shape its codec reads", codec, ld[i].name); return -1; }
            ggml_backend_tensor_set(ld[i].t, raw, 0, nb);
        } else {
            float *w = malloc(sizeof(float) * ne);
            to_f32(raw, s->type, ne, w);
            if ((size_t)ggml_nelements(ld[i].t) != ne) { free(w), free(raw); say(why, why_len, "%s's %s is not the shape its codec reads", codec, ld[i].name); return -1; }
            if (ld[i].how == C_F32) ggml_backend_tensor_set(ld[i].t, w, 0, sizeof(float) * ne);
            else if (ld[i].how == C_SNAKE_A) ggml_backend_tensor_set(ld[i].t, w, 0, sizeof(float) * ne);
            else if (ld[i].how == C_SNAKE_INV) {
                for (size_t k = 0; k < ne; k++) w[k] = 1.0f / (w[k] + 1e-9f);
                ggml_backend_tensor_set(ld[i].t, w, 0, sizeof(float) * ne);
            } else {
                ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * ne);
                if (ld[i].how == C_F16) {
                    if (s->type == GGML_TYPE_F16) memcpy(h, raw, nb);
                    else ggml_fp32_to_fp16_row(w, h, (int64_t)ne);
                } else {
                    const int K = (int)s->ne[0], OC = (int)s->ne[1], IC = (int)s->ne[2];
                    for (int ic = 0; ic < IC; ic++)
                        for (int oc = 0; oc < OC; oc++)
                            for (int k = 0; k < K; k++) h[(size_t)(oc * K + k) * IC + ic] = ggml_fp32_to_fp16(w[(size_t)ic * OC * K + (size_t)oc * K + k]);
                }
                ggml_backend_tensor_set(ld[i].t, h, 0, sizeof(ggml_fp16_t) * ne);
                free(h);
            }
            free(w);
        }
        free(raw);
    }
    return 0;
}

static void *o_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    omni_t *o = calloc(1, sizeof(*o));
    struct ggml_context *cmeta = NULL;
    struct gguf_context *cg = NULL;
    FILE *f = NULL;
    char nm[192], codec[4096 + 256 + 2];
    struct gguf_init_params gp = {true, &o->tmeta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); free(o); return NULL; }
    o->tm = calloc(1, sizeof(*o->tm));
    o->tm->gguf = g;
    o->tm->vocab_pre = "qwen2";
    o->tm->vocab_specials = O_SPECIALS;
    if (ag_vocab_load(o->tm, why, why_len) != 0) goto fail;
    o->hidden = (int)kv_int(g, "omnivoice-lm.embedding_length", 0), o->n_layers = (int)kv_int(g, "omnivoice-lm.block_count", 0);
    o->n_head = (int)kv_int(g, "omnivoice-lm.attention.head_count", 0), o->n_kv = (int)kv_int(g, "omnivoice-lm.attention.head_count_kv", 0);
    o->hd = (int)kv_int(g, "omnivoice-lm.attention.key_length", 0);
    o->eps = (float)kv_float(g, "omnivoice-lm.attention.layer_norm_rms_epsilon", 1e-6), o->theta = (float)kv_float(g, "omnivoice-lm.rope.freq_base", 1e6);
    o->V = (int)kv_int(g, "omnivoice.audio_vocab_size", 0), o->mask_id = (int)kv_int(g, "omnivoice.audio_mask_id", -1);
    o->sp_lang_start = (int)kv_int(g, "omnivoice.special.lang_start", -1), o->sp_lang_end = (int)kv_int(g, "omnivoice.special.lang_end", -1);
    o->sp_instruct_start = (int)kv_int(g, "omnivoice.special.instruct_start", -1), o->sp_instruct_end = (int)kv_int(g, "omnivoice.special.instruct_end", -1);
    o->sp_text_start = (int)kv_int(g, "omnivoice.special.text_start", -1), o->sp_text_end = (int)kv_int(g, "omnivoice.special.text_end", -1);
    if (kv_int(g, "omnivoice.num_audio_codebook", 0) != O_K || o->n_layers <= 0 || o->n_layers > O_MAX_LAYERS || o->hidden <= 0 || o->hd <= 0 || o->V <= 1 ||
        o->mask_id < 0 || o->mask_id >= o->V || o->sp_text_end < 0) {
        say(why, why_len, "%s is an OmniVoice of a shape AIGearbox does not speak with", path);
        goto fail;
    }
    if (find_codec(path, companions, codec, sizeof(codec)) != 0) { say(why, why_len, "no OmniVoice codec (an omnivoice-tokenizer GGUF) beside %s", path); goto fail; }
    snprintf(o->path, sizeof(o->path), "%s", path), snprintf(o->companions, sizeof(o->companions), "%s", companions ? companions : "");
    snprintf(o->codec, sizeof(o->codec), "%s", codec);
    {
        struct gguf_init_params cp = {true, &cmeta};
        cg = gguf_init_from_file(codec, cp);
        if (!cg) { say(why, why_len, "%s is not a GGUF file ggml can read", codec); goto fail; }
        if (kv_int(cg, "omnivoice.acoustic.hop_length", 0) != O_HOP || kv_int(cg, "omnivoice.sample_rate", 0) != O_RATE) {
            say(why, why_len, "%s is an OmniVoice codec of a shape AIGearbox does not decode", codec);
            goto fail;
        }
    }
    {
        struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(16 * O_MAX_LAYERS + 64), NULL, true};
        o->wctx = ggml_init(ip);
        struct ggml_tensor *e = ggml_get_tensor(o->tmeta, "llm.embed_tokens.weight"), *ae = ggml_get_tensor(o->tmeta, "audio_embeddings.weight");
        struct ggml_tensor *ah = ggml_get_tensor(o->tmeta, "audio_heads.weight"), *nw = ggml_get_tensor(o->tmeta, "llm.norm.weight");
        if (!e || !ae || !ah || !nw) { say(why, why_len, "%s lacks a tensor OmniVoice needs", path); goto fail; }
        o->embed = ggml_dup_tensor(o->wctx, e), o->audio_emb = ggml_dup_tensor(o->wctx, ae), o->audio_heads = ggml_dup_tensor(o->wctx, ah);
        o->norm = ggml_new_tensor_1d(o->wctx, GGML_TYPE_F32, nw->ne[0]);
        for (int l = 0; l < o->n_layers; l++) {
            struct ggml_tensor *s[11];
            static const char *const sfx[11] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                                "self_attn.q_norm", "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
            for (int k = 0; k < 11; k++) {
                snprintf(nm, sizeof(nm), "llm.layers.%d.%s.weight", l, sfx[k]);
                if (!(s[k] = ggml_get_tensor(o->tmeta, nm))) { say(why, why_len, "%s lacks %s", path, nm); goto fail; }
            }
            if (s[2]->type != s[3]->type || s[3]->type != s[4]->type || s[8]->type != s[9]->type || s[2]->ne[0] != s[3]->ne[0] || s[8]->ne[0] != s[9]->ne[0]) {
                say(why, why_len, "%s's attention or MLP weights are of mixed types (omnivoice.cpp then keeps them apart; AIGearbox reads them fused)", path);
                goto fail;
            }
            olayer_t *L = &o->L[l];
            L->in_norm = ggml_new_tensor_1d(o->wctx, GGML_TYPE_F32, s[0]->ne[0]), L->post_norm = ggml_new_tensor_1d(o->wctx, GGML_TYPE_F32, s[1]->ne[0]);
            L->qkv = ggml_new_tensor_2d(o->wctx, s[2]->type, s[2]->ne[0], s[2]->ne[1] + s[3]->ne[1] + s[4]->ne[1]);
            L->o = ggml_dup_tensor(o->wctx, s[5]);
            L->q_norm = ggml_new_tensor_1d(o->wctx, GGML_TYPE_F32, s[6]->ne[0]), L->k_norm = ggml_new_tensor_1d(o->wctx, GGML_TYPE_F32, s[7]->ne[0]);
            L->gate_up = ggml_new_tensor_2d(o->wctx, s[8]->type, s[8]->ne[0], s[8]->ne[1] + s[9]->ne[1]);
            L->down = ggml_dup_tensor(o->wctx, s[10]);
        }
    }
    {
        struct ggml_init_params ip = {ggml_tensor_overhead() * 256, NULL, true};
        o->cctx = ggml_init(ip);
        for (int k = 0; k < O_K; k++) {
            struct ggml_tensor *s;
            snprintf(nm, sizeof(nm), "quantizer.quantizers.%d.codebook.embed", k);
            if (!(s = ggml_get_tensor(cmeta, nm))) { say(why, why_len, "%s lacks %s", codec, nm); goto fail; }
            o->rvq_embed[k] = ggml_dup_tensor(o->cctx, s);
            snprintf(nm, sizeof(nm), "quantizer.quantizers.%d.project_out.weight", k);
            if (!(s = ggml_get_tensor(cmeta, nm))) { say(why, why_len, "%s lacks %s", codec, nm); goto fail; }
            o->rvq_out_w[k] = ggml_dup_tensor(o->cctx, s);
            snprintf(nm, sizeof(nm), "quantizer.quantizers.%d.project_out.bias", k);
            if (!(s = ggml_get_tensor(cmeta, nm))) { say(why, why_len, "%s lacks %s", codec, nm); goto fail; }
            o->rvq_out_b[k] = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, s->ne[0]);
        }
        struct ggml_tensor *s = ggml_get_tensor(cmeta, "fc2.weight"), *sb = ggml_get_tensor(cmeta, "fc2.bias");
        if (!s || !sb) { say(why, why_len, "%s lacks fc2", codec); goto fail; }
        o->fc2_w = ggml_dup_tensor(o->cctx, s), o->fc2_b = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, sb->ne[0]);
        o->c1w = ggml_new_tensor_3d(o->cctx, GGML_TYPE_F16, 7, 256, 1024), o->c1b = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, 1024);
        static const int strides[5] = {8, 5, 4, 2, 3}, ins[5] = {1024, 512, 256, 128, 64}, outs[5] = {512, 256, 128, 64, 32}, dils[3] = {1, 3, 9};
        for (int i = 0; i < 5; i++) {
            oblock_t *b = &o->blk[i];
            b->stride = strides[i], b->kernel = 2 * strides[i], b->pad = (strides[i] + 1) / 2, b->out_pad = strides[i] % 2, b->out_ch = outs[i];
            b->s1.a = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, ins[i]), b->s1.inv_b = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, ins[i]);
            b->ctw = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F16, ins[i], b->kernel * outs[i]), b->ctb = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, outs[i]);
            for (int r = 0; r < 3; r++) {
                ores_t *u = &b->ru[r];
                u->dil = dils[r];
                u->s1.a = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, outs[i]), u->s1.inv_b = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, outs[i]);
                u->c1w = ggml_new_tensor_3d(o->cctx, GGML_TYPE_F16, 7, outs[i], outs[i]), u->c1b = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, outs[i]);
                u->s2.a = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, outs[i]), u->s2.inv_b = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, outs[i]);
                u->c2w = ggml_new_tensor_3d(o->cctx, GGML_TYPE_F16, 1, outs[i], outs[i]), u->c2b = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, outs[i]);
            }
        }
        o->s_final.a = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, 32), o->s_final.inv_b = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F32, 1, 32);
        o->c2w = ggml_new_tensor_2d(o->cctx, GGML_TYPE_F16, 7, 32), o->c2b = ggml_new_tensor_1d(o->cctx, GGML_TYPE_F32, 1);
    }
    {
        ggml_backend_dev_t dev = ag_card_dev(card);
        if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
        o->card = ggml_backend_dev_init(dev, NULL);
        o->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        if (!o->card || !o->cpu) { say(why, why_len, "the card could not be started"); goto fail; }
    }
    o->cbuf = ag_alloc_weights(o->cctx, o->card);
    o->wbuf = o->cbuf ? ag_alloc_weights(o->wctx, o->card) : NULL;
    if (!o->wbuf || !o->cbuf) { say(why, why_len, "the card has no room for OmniVoice (%s)", path); goto fail; }
    ggml_backend_buffer_set_usage(o->wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(o->cbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        f = fopen(path, "rb");
        if (!f) { say(why, why_len, "%s could not be opened", path); goto fail; }
        const size_t base = gguf_get_data_offset(g);
        int bad = 0;
        bad |= put_tensor(f, base, g, o->tmeta, "llm.embed_tokens.weight", o->embed, 0, 0);
        bad |= put_tensor(f, base, g, o->tmeta, "audio_embeddings.weight", o->audio_emb, 0, 0);
        bad |= put_tensor(f, base, g, o->tmeta, "audio_heads.weight", o->audio_heads, 0, 0);
        bad |= put_tensor(f, base, g, o->tmeta, "llm.norm.weight", o->norm, 0, 1);
        for (int l = 0; l < o->n_layers && !bad; l++) {
            olayer_t *L = &o->L[l];
            static const char *const f32s[4] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"};
            struct ggml_tensor *const f32d[4] = {L->in_norm, L->post_norm, L->q_norm, L->k_norm};
            for (int k = 0; k < 4; k++) {
                snprintf(nm, sizeof(nm), "llm.layers.%d.%s.weight", l, f32s[k]);
                bad |= put_tensor(f, base, g, o->tmeta, nm, f32d[k], 0, 1);
            }
            size_t off = 0;
            static const char *const qkv[3] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"};
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof(nm), "llm.layers.%d.%s.weight", l, qkv[k]);
                bad |= put_tensor(f, base, g, o->tmeta, nm, L->qkv, off, 0);
                off += ggml_nbytes(ggml_get_tensor(o->tmeta, nm));
            }
            off = 0;
            static const char *const gu[2] = {"mlp.gate_proj", "mlp.up_proj"};
            for (int k = 0; k < 2; k++) {
                snprintf(nm, sizeof(nm), "llm.layers.%d.%s.weight", l, gu[k]);
                bad |= put_tensor(f, base, g, o->tmeta, nm, L->gate_up, off, 0);
                off += ggml_nbytes(ggml_get_tensor(o->tmeta, nm));
            }
            snprintf(nm, sizeof(nm), "llm.layers.%d.self_attn.o_proj.weight", l), bad |= put_tensor(f, base, g, o->tmeta, nm, L->o, 0, 0);
            snprintf(nm, sizeof(nm), "llm.layers.%d.mlp.down_proj.weight", l), bad |= put_tensor(f, base, g, o->tmeta, nm, L->down, 0, 0);
        }
        if (bad) { say(why, why_len, "%s is cut short", path); goto fail; }
        fclose(f), f = NULL;
    }
    {
        f = fopen(codec, "rb");
        if (!f) { say(why, why_len, "%s could not be opened", codec); goto fail; }
        const size_t base = gguf_get_data_offset(cg);
        ld_t ld[192];
        int nld = 0;
        static char names[192][96];
#define LD(t_, how_, ...) (snprintf(names[nld], sizeof(names[nld]), __VA_ARGS__), ld[nld].name = names[nld], ld[nld].t = (t_), ld[nld].how = (how_), nld++)
        for (int k = 0; k < O_K; k++) {
            LD(o->rvq_embed[k], C_AS_IS, "quantizer.quantizers.%d.codebook.embed", k);
            LD(o->rvq_out_w[k], C_AS_IS, "quantizer.quantizers.%d.project_out.weight", k);
            LD(o->rvq_out_b[k], C_F32, "quantizer.quantizers.%d.project_out.bias", k);
        }
        LD(o->fc2_w, C_AS_IS, "fc2.weight"), LD(o->fc2_b, C_F32, "fc2.bias");
        LD(o->c1w, C_F16, "acoustic_decoder.conv1.weight"), LD(o->c1b, C_F32, "acoustic_decoder.conv1.bias");
        for (int i = 0; i < 5; i++) {
            oblock_t *b = &o->blk[i];
            LD(b->s1.a, C_SNAKE_A, "acoustic_decoder.block.%d.snake1.alpha", i), LD(b->s1.inv_b, C_SNAKE_INV, "acoustic_decoder.block.%d.snake1.alpha", i);
            LD(b->ctw, C_CTW, "acoustic_decoder.block.%d.conv_t1.weight", i), LD(b->ctb, C_F32, "acoustic_decoder.block.%d.conv_t1.bias", i);
            for (int r = 0; r < 3; r++) {
                ores_t *u = &b->ru[r];
                LD(u->s1.a, C_SNAKE_A, "acoustic_decoder.block.%d.res_unit%d.snake1.alpha", i, r + 1);
                LD(u->s1.inv_b, C_SNAKE_INV, "acoustic_decoder.block.%d.res_unit%d.snake1.alpha", i, r + 1);
                LD(u->c1w, C_F16, "acoustic_decoder.block.%d.res_unit%d.conv1.weight", i, r + 1), LD(u->c1b, C_F32, "acoustic_decoder.block.%d.res_unit%d.conv1.bias", i, r + 1);
                LD(u->s2.a, C_SNAKE_A, "acoustic_decoder.block.%d.res_unit%d.snake2.alpha", i, r + 1);
                LD(u->s2.inv_b, C_SNAKE_INV, "acoustic_decoder.block.%d.res_unit%d.snake2.alpha", i, r + 1);
                LD(u->c2w, C_F16, "acoustic_decoder.block.%d.res_unit%d.conv2.weight", i, r + 1), LD(u->c2b, C_F32, "acoustic_decoder.block.%d.res_unit%d.conv2.bias", i, r + 1);
            }
        }
        LD(o->s_final.a, C_SNAKE_A, "acoustic_decoder.snake1.alpha"), LD(o->s_final.inv_b, C_SNAKE_INV, "acoustic_decoder.snake1.alpha");
        LD(o->c2w, C_F16, "acoustic_decoder.conv2.weight"), LD(o->c2b, C_F32, "acoustic_decoder.conv2.bias");
#undef LD
        if (ld_fill(f, base, cg, cmeta, ld, nld, codec, why, why_len) != 0) goto fail;
        fclose(f), f = NULL;
    }
    gguf_free(cg), cg = NULL;
    ggml_free(cmeta), cmeta = NULL;
    if (!(o->enc = enc_load(o, why, why_len))) goto fail;
    return o;
fail:
    if (f) fclose(f);
    if (cg) gguf_free(cg);
    if (cmeta) ggml_free(cmeta);
    o_close(o);
    return NULL;
}

static void lm_graph_free(omni_t *o) {
    if (o->gal) ggml_gallocr_free(o->gal);
    if (o->gctx) ggml_free(o->gctx);
    o->gal = NULL, o->gctx = NULL, o->gf = NULL, o->g_S = o->g_T = 0;
}

static void o_close(void *p) {
    omni_t *o = p;
    if (!o) return;
    lm_graph_free(o);
    enc_free(o->enc);
    if (o->wbuf) ggml_backend_buffer_free(o->wbuf);
    if (o->cbuf) ggml_backend_buffer_free(o->cbuf);
    if (o->wctx) ggml_free(o->wctx);
    if (o->cctx) ggml_free(o->cctx);
    if (o->card) ggml_backend_free(o->card);
    if (o->cpu) ggml_backend_free(o->cpu);
    if (o->tm) {
        if (o->tm->vocab) ag_vocab_free(o->tm->vocab);
        if (o->tm->gguf) gguf_free(o->tm->gguf);
        free(o->tm);
    }
    if (o->tmeta) ggml_free(o->tmeta);
    free(o);
}

static size_t o_card_bytes(const void *p) {
    const omni_t *o = p;
    return ggml_backend_buffer_get_size(o->wbuf) + ggml_backend_buffer_get_size(o->cbuf) + o->enc_bytes;
}

static int u8dec(const char *p, size_t avail, uint32_t *cp) {
    if (!avail) return 0;
    const uint8_t c = (uint8_t)p[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && avail >= 2) { *cp = ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)p[1] & 0x3F); return 2; }
    if ((c & 0xF0) == 0xE0 && avail >= 3) { *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((uint8_t)p[1] & 0x3F) << 6) | ((uint8_t)p[2] & 0x3F); return 3; }
    if ((c & 0xF8) == 0xF0 && avail >= 4) {
        *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((uint8_t)p[1] & 0x3F) << 12) | ((uint32_t)((uint8_t)p[2] & 0x3F) << 6) | ((uint8_t)p[3] & 0x3F);
        return 4;
    }
    return 0;
}

static void u8put(char **s, size_t *n, size_t *cap, uint32_t cp) {
    if (*n + 5 > *cap) *cap = (*n + 5) * 2, *s = realloc(*s, *cap);
    char *o = *s + *n;
    if (cp < 0x80) o[0] = (char)cp, *n += 1;
    else if (cp < 0x800) o[0] = (char)(0xC0 | (cp >> 6)), o[1] = (char)(0x80 | (cp & 0x3F)), *n += 2;
    else if (cp < 0x10000) o[0] = (char)(0xE0 | (cp >> 12)), o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)), o[2] = (char)(0x80 | (cp & 0x3F)), *n += 3;
    else o[0] = (char)(0xF0 | (cp >> 18)), o[1] = (char)(0x80 | ((cp >> 12) & 0x3F)), o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)), o[3] = (char)(0x80 | (cp & 0x3F)), *n += 4;
    (*s)[*n] = 0;
}

static int lead_len(unsigned char b) { return (b & 0x80) == 0 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1; }

static int is_cjk(uint32_t cp) { return cp >= 0x4E00 && cp <= 0x9FFF; }

static const float DUR_W[20] = {3.0f, 2.5f, 2.2f, 3.0f, 3.0f, 1.8f, 1.5f, 1.8f, 1.5f, 1.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.2f, 3.5f, 0.0f};
enum { W_CJK = 0, W_LATIN = 10, W_DEFAULT = 15, W_PUNCT = 16, W_SPACE = 17, W_DIGIT = 18, W_MARK = 19 };

static float char_weight(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return DUR_W[W_LATIN];
    if (cp == 0x20) return DUR_W[W_SPACE];
    if (cp == 0x0640) return DUR_W[W_MARK];
    int lo = 0, hi = (int)(sizeof(OV_CAT) / sizeof(OV_CAT[0])) - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (cp < OV_CAT[mid].start) hi = mid - 1;
        else if (cp > OV_CAT[mid].end) lo = mid + 1;
        else {
            switch (OV_CAT[mid].cls) {
            case 0: return DUR_W[W_MARK];
            case 1:
            case 2: return DUR_W[W_PUNCT];
            case 3: return DUR_W[W_SPACE];
            case 4: return DUR_W[W_DIGIT];
            }
            break;
        }
    }
    const int n = (int)(sizeof(OV_SCRIPT) / sizeof(OV_SCRIPT[0]));
    lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (OV_SCRIPT[mid].end < cp) lo = mid + 1;
        else hi = mid;
    }
    if (lo < n) return DUR_W[OV_SCRIPT[lo].script];
    if (cp > 0x20000) return DUR_W[W_CJK];
    return DUR_W[W_DEFAULT];
}

static float total_weight(const char *s) {
    float t = 0.0f;
    const size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        uint32_t cp = 0;
        const int k = u8dec(s + i, n - i, &cp);
        if (!k) { i++; continue; }
        t += char_weight(cp), i += (size_t)k;
    }
    return t;
}

static int estimate_tokens(const char *text, const char *ref_text, int ref_frames) {
    const char *rt = ref_frames > 0 && ref_text && *ref_text ? ref_text : "Nice to meet you.";
    const float rd = ref_frames > 0 && ref_text && *ref_text ? (float)ref_frames : 25.0f;
    const float rw = total_weight(rt);
    float est = 0.0f;
    if (rd > 0.0f && rw != 0.0f) {
        est = total_weight(text) / (rw / rd);
        if (est < 50.0f) est = 50.0f * powf(est / 50.0f, 1.0f / 3.0f);
    }
    const int t = (int)est;
    return t < 1 ? 1 : t;
}

typedef struct {
    char **cp;
    int n, cap;
} cps_t;

static void cps_push(cps_t *c, const char *b, int n) {
    if (c->n == c->cap) c->cap = c->cap ? 2 * c->cap : 16, c->cp = realloc(c->cp, sizeof(char *) * (size_t)c->cap);
    c->cp[c->n++] = strndup(b, (size_t)n);
}

static void cps_free(cps_t *c) {
    for (int i = 0; i < c->n; i++) free(c->cp[i]);
    free(c->cp);
    memset(c, 0, sizeof(*c));
}

static int in_list(const char *s, const char *const *l) {
    for (; *l; l++)
        if (!strcmp(s, *l)) return 1;
    return 0;
}

static const char *const SPLIT_P[] = {".", ",", ";", ":", "!", "?", "\xe3\x80\x82", "\xef\xbc\x8c", "\xef\xbc\x9b", "\xef\xbc\x9a", "\xef\xbc\x81", "\xef\xbc\x9f", NULL};
static const char *const CLOSING[] = {"\"", "'", "]", ">", "\xe2\x80\x9c", "\xe2\x80\x9d", "\xe2\x80\x98", "\xe2\x80\x99", "\xef\xbc\x89", "\xe3\x80\x8b", "\xe3\x80\x8d", "\xe3\x80\x91", NULL};
static const char *const ABBREV[] = {"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Fr.", "Hon.", "Pres.", "Gov.", "Capt.", "Gen.", "Sen.", "Rep.", "Col.", "Maj.",
                                     "Lt.", "Cmdr.", "Sgt.", "Cpl.", "Co.", "Corp.", "Inc.", "Ltd.", "Est.", "Dept.", "St.", "Ave.", "Blvd.", "Rd.", "Mt.", "Ft.", "No.", "Jan.",
                                     "Feb.", "Mar.", "Apr.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "i.e.", "e.g.", "vs.", "Vs.", "Etc.", "approx.", "fig.", "def.", NULL};

static int is_uws(const char *cp) {
    const size_t n = strlen(cp);
    if (n == 1) return strchr(" \t\n\r\v\f", cp[0]) != NULL && cp[0];
    if (n == 2) return (unsigned char)cp[0] == 0xC2 && ((unsigned char)cp[1] == 0x85 || (unsigned char)cp[1] == 0xA0);
    if (n == 3) {
        const uint32_t u = ((uint32_t)((unsigned char)cp[0] & 0x0F) << 12) | ((uint32_t)((unsigned char)cp[1] & 0x3F) << 6) | ((unsigned char)cp[2] & 0x3F);
        return u == 0x1680 || (u >= 0x2000 && u <= 0x200A) || u == 0x2028 || u == 0x2029 || u == 0x202F || u == 0x205F || u == 0x3000 || u == 0xFEFF;
    }
    return 0;
}

static char *join_strip(char **cp, int n) {
    int a = 0, b = n;
    while (a < b && is_uws(cp[a])) a++;
    while (b > a && is_uws(cp[b - 1])) b--;
    size_t len = 1;
    for (int i = a; i < b; i++) len += strlen(cp[i]);
    char *s = malloc(len);
    s[0] = 0;
    for (int i = a; i < b; i++) strcat(s, cp[i]);
    return s;
}

static int last_word_is_abbrev(char **cp, int n) {
    int e = n;
    while (e > 0 && is_uws(cp[e - 1])) e--;
    if (e == 0) return 0;
    int s = e;
    while (s > 0 && !is_uws(cp[s - 1])) s--;
    char w[64];
    size_t k = 0;
    for (int i = s; i < e; i++) {
        const size_t l = strlen(cp[i]);
        if (k + l >= sizeof(w)) return 0;
        memcpy(w + k, cp[i], l), k += l;
    }
    w[k] = 0;
    return in_list(w, ABBREV);
}

static char **chunk_text(const char *text, int chunk_len, int min_len, int *n_out) {
    cps_t *sent = NULL, cur = {0};
    int ns = 0;
    const size_t tn = strlen(text);
    for (size_t i = 0; i < tn;) {
        int k = lead_len((unsigned char)text[i]);
        if (i + (size_t)k > tn) k = (int)(tn - i);
        char cp[8];
        memcpy(cp, text + i, (size_t)k), cp[k] = 0, i += (size_t)k;
        const int split = in_list(cp, SPLIT_P), closing = in_list(cp, CLOSING);
        if (cur.n == 0 && ns > 0 && (split || closing)) { cps_push(&sent[ns - 1], cp, k); continue; }
        cps_push(&cur, cp, k);
        if (!split) continue;
        if (!strcmp(cp, ".") && last_word_is_abbrev(cur.cp, cur.n)) continue;
        sent = realloc(sent, sizeof(cps_t) * (size_t)(ns + 1)), sent[ns++] = cur, memset(&cur, 0, sizeof(cur));
    }
    if (cur.n) sent = realloc(sent, sizeof(cps_t) * (size_t)(ns + 1)), sent[ns++] = cur, memset(&cur, 0, sizeof(cur));
    cps_t *merged = NULL, cc = {0};
    int nm = 0;
    for (int s = 0; s < ns; s++) {
        if (cc.n + sent[s].n <= chunk_len) {
            for (int j = 0; j < sent[s].n; j++) cps_push(&cc, sent[s].cp[j], (int)strlen(sent[s].cp[j]));
        } else {
            if (cc.n) merged = realloc(merged, sizeof(cps_t) * (size_t)(nm + 1)), merged[nm++] = cc, memset(&cc, 0, sizeof(cc));
            for (int j = 0; j < sent[s].n; j++) cps_push(&cc, sent[s].cp[j], (int)strlen(sent[s].cp[j]));
        }
    }
    if (cc.n) merged = realloc(merged, sizeof(cps_t) * (size_t)(nm + 1)), merged[nm++] = cc, memset(&cc, 0, sizeof(cc));
    for (int s = 0; s < ns; s++) cps_free(&sent[s]);
    free(sent);
    cps_t *fin = calloc((size_t)(nm ? nm : 1), sizeof(cps_t));
    int nf = 0;
    const int first_short = nm > 0 && merged[0].n < min_len;
    for (int i = 0; i < nm; i++) {
        if (min_len > 0 && ((i == 1 && first_short) || (merged[i].n < min_len && nf > 0))) {
            for (int j = 0; j < merged[i].n; j++) cps_push(&fin[nf - 1], merged[i].cp[j], (int)strlen(merged[i].cp[j]));
            cps_free(&merged[i]);
            continue;
        }
        fin[nf++] = merged[i];
    }
    free(merged);
    char **out = calloc((size_t)(nf ? nf : 1), sizeof(char *));
    int no = 0;
    for (int i = 0; i < nf; i++) {
        char *s = join_strip(fin[i].cp, fin[i].n);
        if (*s) out[no++] = s;
        else free(s);
        cps_free(&fin[i]);
    }
    free(fin);
    *n_out = no;
    return out;
}

static int u8count(const char *s) {
    int n = 0;
    const size_t len = strlen(s);
    for (size_t i = 0; i < len; n++) {
        int k = lead_len((unsigned char)s[i]);
        if (i + (size_t)k > len) k = (int)(len - i);
        i += (size_t)k;
    }
    return n;
}

static const char *const NONVERBAL[] = {"[laughter]", "[sigh]", "[confirmation-en]", "[question-en]", "[question-ah]", "[question-oh]", "[question-ei]",
                                        "[question-yi]", "[surprise-ah]", "[surprise-oh]", "[surprise-wa]", "[surprise-yo]", "[dissatisfaction-hnn]", NULL};

typedef struct {
    int32_t *v;
    int n, cap;
} ids_t;

static void ids_add(omni_t *o, ids_t *ids, const char *s, size_t len) {
    if (!len) return;
    int need = ag_vocab_tokenize(o->tm->vocab, s, len, 1, NULL, 0);
    if (need <= 0) return;
    if (ids->n + need > ids->cap) ids->cap = (ids->n + need) * 2, ids->v = realloc(ids->v, sizeof(int32_t) * (size_t)ids->cap);
    ids->n += ag_vocab_tokenize(o->tm->vocab, s, len, 1, ids->v + ids->n, ids->cap - ids->n);
}

static void strip_st(const char *s, size_t *a, size_t *b) {
    *a = 0, *b = strlen(s);
    while (*a < *b && (s[*a] == ' ' || s[*a] == '\t')) (*a)++;
    while (*b > *a && (s[*b - 1] == ' ' || s[*b - 1] == '\t')) (*b)--;
}

static char *combine_text(const char *text, const char *ref_text) {
    size_t ta, tb, ra = 0, rb = 0;
    strip_st(text, &ta, &tb);
    const int has_ref = ref_text && *ref_text;
    if (has_ref) strip_st(ref_text, &ra, &rb);
    char *raw = malloc((rb - ra) + 1 + (tb - ta) + 1);
    size_t b = 0;
    if (has_ref) memcpy(raw, ref_text + ra, rb - ra), b = rb - ra, raw[b++] = ' ';
    memcpy(raw + b, text + ta, tb - ta), b += tb - ta, raw[b] = 0;
    uint32_t *cps = malloc(sizeof(uint32_t) * (b + 1));
    int n = 0;
    for (size_t i = 0; i < b;) {
        uint32_t cp = 0;
        const int k = u8dec(raw + i, b - i, &cp);
        if (!k) { i++; continue; }
        i += (size_t)k;
        if (cp == '\r' || cp == '\n') continue;
        if (cp == 0xFF08) cp = '(';
        else if (cp == 0xFF09) cp = ')';
        cps[n++] = cp;
    }
    int m = 0, in_space = 0;
    for (int i = 0; i < n; i++) {
        const int ws = cps[i] == ' ' || cps[i] == '\t';
        if (ws) {
            if (!in_space) cps[m++] = ' ', in_space = 1;
        } else cps[m++] = cps[i], in_space = 0;
    }
    char *out = NULL;
    size_t on = 0, cap = 0;
    u8put(&out, &on, &cap, 0), on = 0, out[0] = 0;
    for (int j = 0; j < m; j++) {
        if (cps[j] == ' ' && ((j > 0 && is_cjk(cps[j - 1])) || (j + 1 < m && is_cjk(cps[j + 1])))) continue;
        u8put(&out, &on, &cap, cps[j]);
    }
    free(cps), free(raw);
    return out;
}

typedef struct {
    int S, T;
    int32_t *ids;
    int32_t *amask;
    ggml_fp16_t *attn;
} prompt_t;

static void prompt_free(prompt_t *p) {
    free(p->ids), free(p->amask), free(p->attn);
    memset(p, 0, sizeof(*p));
}

static int prompt_build(omni_t *o, const char *text, const char *ref_text, const int32_t *ref_tok, int ref_T, const char *lang, const char *instruct, int T,
                        prompt_t *p) {
    memset(p, 0, sizeof(*p));
    ids_t style = {0}, tid = {0};
    char *st = malloc(strlen(instruct) + strlen(lang) + 128);
    sprintf(st, "%s<|lang_start|>%s<|lang_end|><|instruct_start|>%s<|instruct_end|>", ref_tok ? "<|denoise|>" : "", *lang ? lang : "None", *instruct ? instruct : "None");
    ids_add(o, &style, st, strlen(st));
    free(st);
    char *full = combine_text(text, ref_tok ? ref_text : NULL), *wrapped = malloc(strlen(full) + 32);
    sprintf(wrapped, "<|text_start|>%s<|text_end|>", full);
    free(full);
    for (size_t pos = 0, wl = strlen(wrapped); pos < wl;) {
        const char *best = NULL;
        size_t bl = 0;
        for (int i = 0; NONVERBAL[i]; i++) {
            const char *h = strstr(wrapped + pos, NONVERBAL[i]);
            if (h && (!best || h < best)) best = h, bl = strlen(NONVERBAL[i]);
        }
        if (!best) { ids_add(o, &tid, wrapped + pos, wl - pos); break; }
        if ((size_t)(best - wrapped) > pos) ids_add(o, &tid, wrapped + pos, (size_t)(best - wrapped) - pos);
        ids_add(o, &tid, best, bl);
        pos = (size_t)(best - wrapped) + bl;
    }
    free(wrapped);
    const int Sref = ref_tok ? ref_T : 0, N1 = style.n, N2 = tid.n, S = N1 + N2 + Sref + T, K = O_K;
    p->S = S, p->T = T;
    p->ids = malloc(sizeof(int32_t) * 2 * K * (size_t)S);
    p->amask = calloc(2 * (size_t)S, sizeof(int32_t));
    p->attn = malloc(sizeof(ggml_fp16_t) * 2 * (size_t)S * S);
    for (size_t i = 0; i < 2 * (size_t)K * S; i++) p->ids[i] = o->mask_id;
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N1; n++) p->ids[(size_t)k * S + n] = style.v[n];
        for (int n = 0; n < N2; n++) p->ids[(size_t)k * S + N1 + n] = tid.v[n];
        for (int t = 0; t < Sref; t++) p->ids[(size_t)k * S + N1 + N2 + t] = ref_tok[(size_t)k * Sref + t];
    }
    for (int s = N1 + N2; s < S; s++) p->amask[s] = 1;
    for (int k = 0; k < K; k++)
        for (int s = 0; s < T; s++) p->ids[((size_t)K + k) * S + s] = p->ids[(size_t)k * S + (S - T + s)];
    for (int s = 0; s < T; s++) p->amask[(size_t)S + s] = 1;
    const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f), zero = ggml_fp32_to_fp16(0.0f);
    for (size_t i = 0; i < (size_t)S * S; i++) p->attn[i] = one;
    for (int q = 0; q < S; q++)
        for (int k = 0; k < S; k++) p->attn[(size_t)S * S + (size_t)q * S + k] = (q < T && k < T) || (q >= T && q == k) ? one : zero;
    free(style.v), free(tid.v);
    return 0;
}

static void graph_note(const char *what, ggml_gallocr_t gal, int size) {
    if (gal && getenv("AG_SPEAK_TIMES")) fprintf(stderr, "AG_SPEAK_TIMES graph %s (%d): %.1f MB\n", what, size, ggml_gallocr_get_buffer_size(gal, 0) / 1e6);
}

static struct ggml_tensor *rms(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) { return ggml_mul(c, ggml_rms_norm(c, x, eps), w); }

static int lm_graph(omni_t *o, int S, int T, const prompt_t *p) {
    lm_graph_free(o);
    const int H = o->hidden, B = 2, D = o->hd, Nh = o->n_head, Nkv = o->n_kv, V = o->V, K = O_K;
    struct ggml_init_params ip = {ggml_tensor_overhead() * O_MAX_NODES + ggml_graph_overhead_custom(O_MAX_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_tensor *text = ggml_new_tensor_1d(c, GGML_TYPE_I32, B * S), *shift = ggml_new_tensor_2d(c, GGML_TYPE_I32, B * S, K);
    struct ggml_tensor *mask = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, S, B), *inv = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, S, B);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S), *attn = ggml_new_tensor_4d(c, GGML_TYPE_F16, S, S, 1, B);
    ggml_set_input(text), ggml_set_input(shift), ggml_set_input(mask), ggml_set_input(inv), ggml_set_input(pos), ggml_set_input(attn);
    ggml_set_output(mask), ggml_set_output(inv), ggml_set_output(pos), ggml_set_output(attn);
    struct ggml_tensor *te = ggml_reshape_3d(c, ggml_get_rows(c, o->embed, text), H, S, B), *ae = NULL;
    for (int k = 0; k < K; k++) {
        struct ggml_tensor *e = ggml_get_rows(c, o->audio_emb, ggml_view_1d(c, shift, B * S, (size_t)k * (size_t)(B * S) * sizeof(int32_t)));
        ae = k == 0 ? e : ggml_add(c, ae, e);
    }
    ae = ggml_reshape_3d(c, ae, H, S, B);
    struct ggml_tensor *h = ggml_add(c, ggml_mul(c, te, inv), ggml_mul(c, ae, mask));
    for (int l = 0; l < o->n_layers; l++) {
        const olayer_t *L = &o->L[l];
        struct ggml_tensor *n = rms(c, h, L->in_norm, o->eps);
        struct ggml_tensor *qkv = ggml_mul_mat(c, L->qkv, n);
        const size_t es = ggml_element_size(qkv);
        struct ggml_tensor *q = ggml_view_4d(c, qkv, D, Nh, S, B, D * es, qkv->nb[1], qkv->nb[2], 0);
        struct ggml_tensor *k = ggml_view_4d(c, qkv, D, Nkv, S, B, D * es, qkv->nb[1], qkv->nb[2], (size_t)Nh * D * es);
        struct ggml_tensor *v = ggml_view_4d(c, qkv, D, Nkv, S, B, D * es, qkv->nb[1], qkv->nb[2], (size_t)(Nh + Nkv) * D * es);
        q = rms(c, q, L->q_norm, o->eps), k = rms(c, k, L->k_norm, o->eps);
        q = ggml_rope_ext(c, q, pos, NULL, D, 2, 0, o->theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(c, k, pos, NULL, D, 2, 0, o->theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        struct ggml_tensor *a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), attn,
                                                    1.0f / sqrtf((float)D), 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        h = ggml_add(c, h, ggml_mul_mat(c, L->o, ggml_reshape_3d(c, a, Nh * D, S, B)));
        n = rms(c, h, L->post_norm, o->eps);
        h = ggml_add(c, h, ggml_mul_mat(c, L->down, ggml_swiglu(c, ggml_mul_mat(c, L->gate_up, n))));
    }
    h = rms(c, h, o->norm, o->eps);
    struct ggml_tensor *lg = ggml_reshape_4d(c, ggml_mul_mat(c, o->audio_heads, h), V, K, S, B);
    struct ggml_tensor *cond = ggml_cont(c, ggml_view_4d(c, lg, V, K, T, 1, lg->nb[1], lg->nb[2], lg->nb[3], (size_t)(S - T) * lg->nb[2]));
    struct ggml_tensor *uncond = ggml_cont(c, ggml_view_4d(c, lg, V, K, T, 1, lg->nb[1], lg->nb[2], lg->nb[3], lg->nb[3]));
    ggml_set_output(cond), ggml_set_output(uncond);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, O_MAX_NODES, false);
    ggml_build_forward_expand(gf, cond);
    ggml_build_forward_expand(gf, uncond);
    ggml_gallocr_t gal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(o->card));
    if (!gal || !ggml_gallocr_alloc_graph(gal, gf)) {
        if (gal) ggml_gallocr_free(gal);
        ggml_free(c);
        return -1;
    }
    graph_note("language model, positions", gal, S);
    o->gctx = c, o->gal = gal, o->gf = gf, o->g_S = S, o->g_T = T;
    o->g_text = text, o->g_shift = shift, o->g_mask = mask, o->g_inv = inv, o->g_pos = pos, o->g_attn = attn, o->g_cond = cond, o->g_uncond = uncond;
    float *mf = malloc(sizeof(float) * 2 * (size_t)S), *mi = malloc(sizeof(float) * 2 * (size_t)S);
    int32_t *ps = malloc(sizeof(int32_t) * (size_t)S);
    for (int i = 0; i < 2 * S; i++) mf[i] = p->amask[i] ? 1.0f : 0.0f, mi[i] = p->amask[i] ? 0.0f : 1.0f;
    for (int i = 0; i < S; i++) ps[i] = i;
    ggml_backend_tensor_set(mask, mf, 0, sizeof(float) * 2 * (size_t)S), ggml_backend_tensor_set(inv, mi, 0, sizeof(float) * 2 * (size_t)S);
    ggml_backend_tensor_set(pos, ps, 0, sizeof(int32_t) * (size_t)S), ggml_backend_tensor_set(attn, p->attn, 0, sizeof(ggml_fp16_t) * 2 * (size_t)S * S);
    free(mf), free(mi), free(ps);
    return 0;
}

static float philox_u(int64_t seed, int64_t subseq, uint32_t ctr_lo) {
    uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)((uint64_t)seed >> 32);
    const uint64_t s = (uint64_t)subseq;
    uint32_t c[4] = {ctr_lo, 0u, (uint32_t)s, (uint32_t)(s >> 32)};
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * c[0], p1 = (uint64_t)0xCD9E8D57u * c[2];
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
        c[0] = n0, c[1] = (uint32_t)p1, c[2] = n2, c[3] = (uint32_t)p0;
        if (r < 9) k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
    }
    return ((float)c[0] + 0.5f) * 2.3283064365386963e-10f;
}

static void log_softmax(float *x, int V) {
    float m = x[0];
    for (int v = 1; v < V; v++)
        if (x[v] > m) m = x[v];
    float sum = 0.0f;
    for (int v = 0; v < V; v++) sum += expf(x[v] - m);
    const float lse = m + logf(sum);
    for (int v = 0; v < V; v++) x[v] = x[v] - lse;
}

typedef struct {
    const float *cond, *unc;
    const int32_t *tokens;
    int32_t *pred;
    float *conf;
    int T, K, V, mask_id;
    int64_t seed;
    uint32_t ctr_lo;
    int from, to;
} score_job_t;

static void *score_range(void *arg) {
    score_job_t *j = arg;
    const int V = j->V, K = j->K, T = j->T;
    float *c = malloc(sizeof(float) * (size_t)V * 3), *u = c + V, *lp = u + V;
    const float inv_t = 1.0f / O_POS_TEMP;
    for (int i = j->from; i < j->to; i++) {
        if (j->tokens[i] != j->mask_id) { j->conf[i] = -INFINITY; continue; }
        const int k = i / T, t = i % T;
        memcpy(c, j->cond + ((size_t)t * K + k) * V, sizeof(float) * (size_t)V);
        memcpy(u, j->unc + ((size_t)t * K + k) * V, sizeof(float) * (size_t)V);
        log_softmax(c, V), log_softmax(u, V);
        for (int v = 0; v < V; v++) lp[v] = c[v] + O_GUIDANCE * (c[v] - u[v]);
        log_softmax(lp, V);
        lp[j->mask_id] = -INFINITY;
        int best = 0;
        float bv = lp[0];
        for (int v = 1; v < V; v++)
            if (lp[v] > bv) bv = lp[v], best = v;
        j->pred[i] = best;
        const float u01 = philox_u(j->seed, i, j->ctr_lo);
        const float g = -logf(-logf(u01 + 1e-10f) + 1e-10f);
        j->conf[i] = (bv - (float)k * O_LAYER_PENALTY) * inv_t + g;
    }
    free(c);
    return NULL;
}

static void score_cells(const score_job_t *base, int n) {
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = nc > 1 ? (int)(nc < 8 ? nc : 8) : 1;
    if (n < 256) nt = 1;
    score_job_t jobs[8];
    pthread_t th[8];
    int started[8] = {0};
    for (int w = 0; w < nt; w++) {
        jobs[w] = *base, jobs[w].from = (int)((long)n * w / nt), jobs[w].to = (int)((long)n * (w + 1) / nt);
        if (w > 0) started[w] = pthread_create(&th[w], NULL, score_range, &jobs[w]) == 0;
    }
    score_range(&jobs[0]);
    for (int w = 1; w < nt; w++) {
        if (started[w]) pthread_join(th[w], NULL);
        else score_range(&jobs[w]);
    }
}

static const float *conf_of;
static int by_conf(const void *a, const void *b) {
    const float x = conf_of[*(const int *)a], y = conf_of[*(const int *)b];
    return x > y ? -1 : x < y ? 1 : (*(const int *)a - *(const int *)b);
}

static double t_lm, t_host, t_codec;

static int maskgit(omni_t *o, prompt_t *p, int64_t seed, uint32_t *ctr_lo, int32_t *tokens, char *why, size_t why_len) {
    const int K = O_K, T = p->T, S = p->S, V = o->V;
    for (int i = 0; i < K * T; i++) tokens[i] = o->mask_id;
    int sched[O_NUM_STEP];
    {
        float ts[O_NUM_STEP + 1];
        for (int i = 0; i <= O_NUM_STEP; i++) {
            const float t = (float)i / (float)O_NUM_STEP;
            ts[i] = O_T_SHIFT * t / (1.0f + (O_T_SHIFT - 1.0f) * t);
        }
        int rem = K * T;
        for (int s = 0; s < O_NUM_STEP; s++) {
            int num = rem;
            if (s < O_NUM_STEP - 1) {
                const int target = (int)ceil((double)(K * T) * (double)(ts[s + 1] - ts[s]));
                num = target < rem ? target : rem;
            }
            sched[s] = num, rem -= num;
        }
    }
    if (lm_graph(o, S, T, p) != 0) { say(why, why_len, "the card has no room for OmniVoice's language model over %d positions", S); return -1; }
    int32_t *text = malloc(sizeof(int32_t) * 2 * (size_t)S), *shift = malloc(sizeof(int32_t) * (size_t)K * 2 * S);
    float *cond = malloc(sizeof(float) * (size_t)V * K * T), *unc = malloc(sizeof(float) * (size_t)V * K * T);
    float *conf = malloc(sizeof(float) * (size_t)K * T);
    int32_t *pred = malloc(sizeof(int32_t) * (size_t)K * T);
    int *idx = malloc(sizeof(int) * (size_t)K * T), rc = 0;
    for (int step = 0; step < O_NUM_STEP && rc == 0; step++) {
        const int kd = sched[step];
        if (kd <= 0) continue;
        double t0 = now_ms();
        for (int b = 0; b < 2; b++)
            for (int s = 0; s < S; s++) {
                const int m = p->amask[(size_t)b * S + s] != 0;
                text[(size_t)b * S + s] = p->ids[((size_t)b * K) * S + s];
                for (int k = 0; k < K; k++) shift[((size_t)k * 2 + b) * S + s] = p->ids[((size_t)b * K + k) * S + s] * m + k * V;
            }
        ggml_backend_tensor_set(o->g_text, text, 0, sizeof(int32_t) * 2 * (size_t)S);
        ggml_backend_tensor_set(o->g_shift, shift, 0, sizeof(int32_t) * (size_t)K * 2 * S);
        if (ggml_backend_graph_compute(o->card, o->gf) != GGML_STATUS_SUCCESS) { rc = -1; say(why, why_len, "OmniVoice's language model failed on the card"); break; }
        ggml_backend_tensor_get(o->g_cond, cond, 0, sizeof(float) * (size_t)V * K * T);
        ggml_backend_tensor_get(o->g_uncond, unc, 0, sizeof(float) * (size_t)V * K * T);
        t_lm += now_ms() - t0, t0 = now_ms();
        {
            score_job_t job = {cond, unc, tokens, pred, conf, T, K, V, o->mask_id, seed, *ctr_lo, 0, 0};
            score_cells(&job, K * T);
            (*ctr_lo)++;
        }
        for (int i = 0; i < K * T; i++) idx[i] = i;
        conf_of = conf;
        qsort(idx, (size_t)K * T, sizeof(int), by_conf);
        for (int j = 0; j < kd; j++) {
            const int i = idx[j], k = i / T, t = i % T;
            const int32_t v = pred[(size_t)k * T + t];
            tokens[(size_t)k * T + t] = v;
            p->ids[(size_t)k * S + (S - T + t)] = v;
            p->ids[((size_t)K + k) * S + t] = v;
        }
        t_host += now_ms() - t0;
    }
    free(text), free(shift), free(cond), free(unc), free(conf), free(pred), free(idx);
    lm_graph_free(o);
    for (int i = 0; rc == 0 && i < K * T; i++)
        if (tokens[i] == o->mask_id) { rc = -1; say(why, why_len, "OmniVoice left a code unwritten; its sound was not made"); }
    return rc;
}

static struct ggml_tensor *snake(struct ggml_context *c, struct ggml_tensor *x, const osnake_t *s) {
    return ggml_add(c, x, ggml_mul(c, ggml_sqr(c, ggml_sin(c, ggml_mul(c, x, s->a))), s->inv_b));
}

static struct ggml_tensor *conv1d(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b, struct ggml_tensor *x, int stride, int pad, int dil) {
    struct ggml_tensor *y = ggml_conv_2d_direct(c, ggml_reshape_4d(c, w, w->ne[0], 1, w->ne[1], w->ne[2]), ggml_reshape_4d(c, x, x->ne[0], 1, x->ne[1], 1), stride, 1,
                                                pad, 0, dil, 1);
    y = ggml_reshape_2d(c, y, y->ne[0], y->ne[2]);
    return b ? ggml_add(c, y, ggml_reshape_2d(c, b, 1, b->ne[0])) : y;
}

static int codec_decode(omni_t *o, const int32_t *codes, int T, float **pcm, int *n) {
    *pcm = NULL, *n = 0;
    struct ggml_init_params ip = {ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_tensor *cin = ggml_new_tensor_2d(c, GGML_TYPE_I32, T, O_K);
    ggml_set_input(cin);
    struct ggml_tensor *acc = NULL;
    for (int k = 0; k < O_K; k++) {
        struct ggml_tensor *e = ggml_get_rows(c, o->rvq_embed[k], ggml_view_1d(c, cin, T, (size_t)k * cin->nb[1]));
        struct ggml_tensor *pk = ggml_add(c, ggml_mul_mat(c, o->rvq_out_w[k], e), o->rvq_out_b[k]);
        acc = k == 0 ? pk : ggml_add(c, acc, pk);
    }
    struct ggml_tensor *x = ggml_cont(c, ggml_transpose(c, ggml_add(c, ggml_mul_mat(c, o->fc2_w, acc), o->fc2_b)));
    x = conv1d(c, o->c1w, o->c1b, x, 1, 3, 1);
    for (int i = 0; i < 5; i++) {
        const oblock_t *b = &o->blk[i];
        x = snake(c, x, &b->s1);
        struct ggml_tensor *col = ggml_mul_mat(c, b->ctw, ggml_cont(c, ggml_transpose(c, x)));
        x = ggml_col2im_1d(c, col, b->stride, b->out_ch, b->pad);
        if (b->out_pad > 0) x = ggml_pad(c, x, b->out_pad, 0, 0, 0);
        x = ggml_add(c, x, ggml_reshape_2d(c, b->ctb, 1, b->ctb->ne[0]));
        for (int r = 0; r < 3; r++) {
            const ores_t *u = &b->ru[r];
            struct ggml_tensor *y = conv1d(c, u->c1w, u->c1b, snake(c, x, &u->s1), 1, 3 * u->dil, u->dil);
            y = conv1d(c, u->c2w, u->c2b, snake(c, y, &u->s2), 1, 0, 1);
            x = ggml_add(c, x, y);
        }
    }
    x = conv1d(c, o->c2w, o->c2b, snake(c, x, &o->s_final), 1, 3, 1);
    ggml_set_output(x);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
    ggml_build_forward_expand(gf, x);
    ggml_gallocr_t gal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(o->card));
    int rc = -1;
    if (gal && ggml_gallocr_alloc_graph(gal, gf)) {
        graph_note("codec decoder, frames", gal, T);
        int32_t *cd = malloc(sizeof(int32_t) * (size_t)T * O_K);
        for (int k = 0; k < O_K; k++)
            for (int t = 0; t < T; t++) cd[(size_t)k * T + t] = codes[(size_t)k * T + t];
        ggml_backend_tensor_set(cin, cd, 0, sizeof(int32_t) * (size_t)T * O_K);
        free(cd);
        if (ggml_backend_graph_compute(o->card, gf) == GGML_STATUS_SUCCESS) {
            *n = (int)x->ne[0];
            *pcm = malloc(sizeof(float) * (size_t)*n);
            ggml_backend_tensor_get(x, *pcm, 0, sizeof(float) * (size_t)*n);
            rc = 0;
        }
    }
    if (gal) ggml_gallocr_free(gal);
    ggml_free(c);
    return rc;
}

#define H_LAYERS 12
#define H_HIDDEN 768
#define H_HEADS 12
#define H_HD 64

typedef struct {
    ores_t ru[3];
    osnake_t s_post;
    struct ggml_tensor *cw, *cb;
    int stride, pad;
} eblock_t;

typedef struct {
    struct ggml_tensor *qw, *qb, *kw, *kb, *vw, *vb, *ow, *ob, *f1w, *f1b, *f2w, *f2b, *l1w, *l1b, *l2w, *l2b;
} hlayer_t;

typedef struct oenc {
    struct ggml_context *ctx;
    ggml_backend_buffer_t buf;
    struct ggml_tensor *c1w, *c1b, *c2w, *c2b;
    osnake_t s_final;
    eblock_t blk[5];
    struct ggml_tensor *sc_w, *sru_c1[2][2], *sru_c2[2][2], *sb_w[2], *sb_b[2];
    struct ggml_tensor *fx[7], *gn_w, *gn_b, *pln_w, *pln_b, *proj_w, *proj_b, *pos_w, *pos_b, *eln_w, *eln_b;
    hlayer_t hl[H_LAYERS];
    struct ggml_tensor *fc_w, *fc_b, *pin_w[O_K], *pin_b[O_K], *esq[O_K];
} oenc_t;

static void enc_free(oenc_t *e) {
    if (!e) return;
    if (e->buf) ggml_backend_buffer_free(e->buf);
    if (e->ctx) ggml_free(e->ctx);
    free(e);
}

static oenc_t *enc_load(omni_t *o, char *why, size_t why_len) {
    oenc_t *e = calloc(1, sizeof(*e));
    struct ggml_context *cmeta = NULL;
    struct gguf_init_params cp = {true, &cmeta};
    struct gguf_context *cg = gguf_init_from_file(o->codec, cp);
    FILE *f = NULL;
    ld_t *ld = calloc(512, sizeof(ld_t));
    static char names[512][96];
    int nld = 0, rc = -1;
    if (!cg) { say(why, why_len, "%s is not a GGUF file ggml can read", o->codec); goto out; }
    {
        struct ggml_init_params ip = {ggml_tensor_overhead() * 512, NULL, true};
        e->ctx = ggml_init(ip);
    }
#define EN(dst_, how_, ...)                                                                                                                      \
    do {                                                                                                                                         \
        snprintf(names[nld], sizeof(names[nld]), __VA_ARGS__);                                                                                   \
        struct ggml_tensor *s_ = ggml_get_tensor(cmeta, names[nld]);                                                                             \
        if (!s_) { say(why, why_len, "%s lacks %s", o->codec, names[nld]); goto out; }                                                           \
        (dst_) = (how_) == C_AS_IS ? ggml_dup_tensor(e->ctx, s_)                                                                                  \
               : (how_) == C_SNAKE_A || (how_) == C_SNAKE_INV ? ggml_new_tensor_2d(e->ctx, GGML_TYPE_F32, 1, s_->ne[1])                          \
                                                              : ggml_new_tensor(e->ctx, (how_) == C_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32, ggml_n_dims(s_), s_->ne); \
        ld[nld].name = names[nld], ld[nld].t = (dst_), ld[nld].how = (how_), nld++;                                                             \
    } while (0)
    {
        static const int strides[5] = {8, 5, 4, 2, 3}, pads[5] = {4, 3, 2, 1, 2}, dils[3] = {1, 3, 9};
        EN(e->c1w, C_F16, "acoustic_encoder.conv1.weight");
        EN(e->c1b, C_F32, "acoustic_encoder.conv1.bias");
        for (int i = 0; i < 5; i++) {
            eblock_t *b = &e->blk[i];
            b->stride = strides[i], b->pad = pads[i];
            for (int r = 0; r < 3; r++) {
                ores_t *u = &b->ru[r];
                u->dil = dils[r];
                EN(u->s1.a, C_SNAKE_A, "acoustic_encoder.block.%d.res_unit%d.snake1.alpha", i, r + 1);
                EN(u->s1.inv_b, C_SNAKE_INV, "acoustic_encoder.block.%d.res_unit%d.snake1.alpha", i, r + 1);
                EN(u->c1w, C_F16, "acoustic_encoder.block.%d.res_unit%d.conv1.weight", i, r + 1);
                EN(u->c1b, C_F32, "acoustic_encoder.block.%d.res_unit%d.conv1.bias", i, r + 1);
                EN(u->s2.a, C_SNAKE_A, "acoustic_encoder.block.%d.res_unit%d.snake2.alpha", i, r + 1);
                EN(u->s2.inv_b, C_SNAKE_INV, "acoustic_encoder.block.%d.res_unit%d.snake2.alpha", i, r + 1);
                EN(u->c2w, C_F16, "acoustic_encoder.block.%d.res_unit%d.conv2.weight", i, r + 1);
                EN(u->c2b, C_F32, "acoustic_encoder.block.%d.res_unit%d.conv2.bias", i, r + 1);
            }
            EN(b->s_post.a, C_SNAKE_A, "acoustic_encoder.block.%d.snake1.alpha", i);
            EN(b->s_post.inv_b, C_SNAKE_INV, "acoustic_encoder.block.%d.snake1.alpha", i);
            EN(b->cw, C_F16, "acoustic_encoder.block.%d.conv1.weight", i);
            EN(b->cb, C_F32, "acoustic_encoder.block.%d.conv1.bias", i);
        }
        EN(e->s_final.a, C_SNAKE_A, "acoustic_encoder.snake1.alpha");
        EN(e->s_final.inv_b, C_SNAKE_INV, "acoustic_encoder.snake1.alpha");
        EN(e->c2w, C_F16, "acoustic_encoder.conv2.weight");
        EN(e->c2b, C_F32, "acoustic_encoder.conv2.bias");
        EN(e->sc_w, C_F16, "encoder_semantic.conv.weight");
        for (int i = 0; i < 2; i++) {
            for (int r = 0; r < 2; r++) {
                EN(e->sru_c1[i][r], C_F16, "encoder_semantic.conv_blocks.%d.res_units.%d.conv1.weight", i, r);
                EN(e->sru_c2[i][r], C_F16, "encoder_semantic.conv_blocks.%d.res_units.%d.conv2.weight", i, r);
            }
            EN(e->sb_w[i], C_F16, "encoder_semantic.conv_blocks.%d.conv.weight", i);
            EN(e->sb_b[i], C_F32, "encoder_semantic.conv_blocks.%d.conv.bias", i);
        }
        for (int i = 0; i < 7; i++) EN(e->fx[i], C_F16, "semantic_model.feature_extractor.conv_layers.%d.conv.weight", i);
        EN(e->gn_w, C_F32, "semantic_model.feature_extractor.conv_layers.0.layer_norm.weight");
        EN(e->gn_b, C_F32, "semantic_model.feature_extractor.conv_layers.0.layer_norm.bias");
        EN(e->pln_w, C_F32, "semantic_model.feature_projection.layer_norm.weight");
        EN(e->pln_b, C_F32, "semantic_model.feature_projection.layer_norm.bias");
        EN(e->proj_w, C_AS_IS, "semantic_model.feature_projection.projection.weight");
        EN(e->proj_b, C_F32, "semantic_model.feature_projection.projection.bias");
        EN(e->pos_w, C_F16, "semantic_model.encoder.pos_conv_embed.conv.weight");
        EN(e->pos_b, C_F32, "semantic_model.encoder.pos_conv_embed.conv.bias");
        EN(e->eln_w, C_F32, "semantic_model.encoder.layer_norm.weight");
        EN(e->eln_b, C_F32, "semantic_model.encoder.layer_norm.bias");
        for (int l = 0; l < H_LAYERS; l++) {
            hlayer_t *L = &e->hl[l];
            static const char *const P = "semantic_model.encoder.layers";
            EN(L->qw, C_AS_IS, "%s.%d.attention.q_proj.weight", P, l); EN(L->qb, C_F32, "%s.%d.attention.q_proj.bias", P, l);
            EN(L->kw, C_AS_IS, "%s.%d.attention.k_proj.weight", P, l); EN(L->kb, C_F32, "%s.%d.attention.k_proj.bias", P, l);
            EN(L->vw, C_AS_IS, "%s.%d.attention.v_proj.weight", P, l); EN(L->vb, C_F32, "%s.%d.attention.v_proj.bias", P, l);
            EN(L->ow, C_AS_IS, "%s.%d.attention.out_proj.weight", P, l); EN(L->ob, C_F32, "%s.%d.attention.out_proj.bias", P, l);
            EN(L->f1w, C_AS_IS, "%s.%d.feed_forward.intermediate_dense.weight", P, l); EN(L->f1b, C_F32, "%s.%d.feed_forward.intermediate_dense.bias", P, l);
            EN(L->f2w, C_AS_IS, "%s.%d.feed_forward.output_dense.weight", P, l); EN(L->f2b, C_F32, "%s.%d.feed_forward.output_dense.bias", P, l);
            EN(L->l1w, C_F32, "%s.%d.layer_norm.weight", P, l); EN(L->l1b, C_F32, "%s.%d.layer_norm.bias", P, l);
            EN(L->l2w, C_F32, "%s.%d.final_layer_norm.weight", P, l); EN(L->l2b, C_F32, "%s.%d.final_layer_norm.bias", P, l);
        }
        EN(e->fc_w, C_AS_IS, "fc.weight");
        EN(e->fc_b, C_F32, "fc.bias");
        for (int k = 0; k < O_K; k++) {
            EN(e->pin_w[k], C_AS_IS, "quantizer.quantizers.%d.project_in.weight", k);
            EN(e->pin_b[k], C_F32, "quantizer.quantizers.%d.project_in.bias", k);
            e->esq[k] = ggml_new_tensor_1d(e->ctx, GGML_TYPE_F32, o->rvq_embed[k]->ne[1]);
        }
    }
#undef EN
    e->buf = ag_alloc_weights(e->ctx, o->card);
    if (!e->buf) { say(why, why_len, "the card has no room for OmniVoice's encoder"); goto out; }
    o->enc_bytes = ggml_backend_buffer_get_size(e->buf);
    ggml_backend_buffer_set_usage(e->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    f = fopen(o->codec, "rb");
    if (!f) { say(why, why_len, "%s could not be opened", o->codec); goto out; }
    if (ld_fill(f, gguf_get_data_offset(cg), cg, cmeta, ld, nld, o->codec, why, why_len) != 0) goto out;
    for (int k = 0; k < O_K; k++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "quantizer.quantizers.%d.codebook.embed", k);
        const int64_t ti = gguf_find_tensor(cg, nm);
        struct ggml_tensor *s = ggml_get_tensor(cmeta, nm);
        if (ti < 0 || !s) { say(why, why_len, "%s lacks %s", o->codec, nm); goto out; }
        const int dim = (int)s->ne[0], size = (int)s->ne[1];
        void *raw = read_raw(f, gguf_get_data_offset(cg), cg, ti, ggml_nbytes(s));
        if (!raw) { say(why, why_len, "%s is cut short", o->codec); goto out; }
        float *w = malloc(sizeof(float) * (size_t)dim * size), *sq = malloc(sizeof(float) * (size_t)size);
        to_f32(raw, s->type, (size_t)dim * size, w);
        for (int j = 0; j < size; j++) {
            float acc = 0.0f;
            for (int i = 0; i < dim; i++) {
                const float v = w[(size_t)j * dim + i];
                acc += v * v;
            }
            sq[j] = acc;
        }
        ggml_backend_tensor_set(e->esq[k], sq, 0, sizeof(float) * (size_t)size);
        free(w), free(sq), free(raw);
    }
    rc = 0;
out:
    if (f) fclose(f);
    if (cg) gguf_free(cg);
    if (cmeta) ggml_free(cmeta);
    free(ld);
    if (rc != 0) enc_free(e), e = NULL;
    return e;
}

static ggml_gallocr_t card_graph(omni_t *o, struct ggml_cgraph *gf, const char *what, int size) {
    ggml_gallocr_t gal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(o->card));
    if (gal && !ggml_gallocr_alloc_graph(gal, gf)) ggml_gallocr_free(gal), gal = NULL;
    graph_note(what, gal, size);
    return gal;
}

static struct ggml_tensor *h_ln(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, struct ggml_tensor *b, int C) {
    x = ggml_norm(c, x, 1e-5f);
    x = ggml_mul(c, x, ggml_reshape_2d(c, w, C, 1));
    return ggml_add(c, x, ggml_reshape_2d(c, b, C, 1));
}

static struct ggml_tensor *h_linear(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b, struct ggml_tensor *x, int out) {
    return ggml_add(c, ggml_mul_mat(c, w, x), ggml_reshape_2d(c, b, out, 1));
}

static float *enc_hubert(omni_t *o, const oenc_t *e, const float *a, int n, int *T_s) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_tensor *in = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, 1);
    ggml_set_input(in);
    static const int S[7] = {5, 2, 2, 2, 2, 2, 2};
    struct ggml_tensor *x = in;
    for (int i = 0; i < 7; i++) {
        x = conv1d(c, e->fx[i], NULL, x, S[i], 0, 1);
        if (i == 0) {
            const int T = (int)x->ne[0], C = (int)e->fx[0]->ne[2];
            x = ggml_reshape_2d(c, ggml_group_norm(c, ggml_reshape_3d(c, x, T, 1, C), C, 1e-5f), T, C);
            x = ggml_add(c, ggml_mul(c, x, ggml_reshape_2d(c, e->gn_w, 1, C)), ggml_reshape_2d(c, e->gn_b, 1, C));
        }
        x = ggml_gelu_erf(c, x);
    }
    x = h_linear(c, e->proj_w, e->proj_b, h_ln(c, ggml_cont(c, ggml_transpose(c, x)), e->pln_w, e->pln_b, (int)e->pln_w->ne[0]), H_HIDDEN);
    {
        const int T = (int)x->ne[1], G = 16, CG = H_HIDDEN / 16, KP = (int)e->pos_w->ne[0];
        struct ggml_tensor *x3 = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, x)), T, CG, G), *y = NULL;
        for (int g = 0; g < G; g++) {
            struct ggml_tensor *xg = ggml_view_2d(c, x3, T, CG, x3->nb[1], (size_t)g * x3->nb[2]);
            struct ggml_tensor *wg = ggml_view_3d(c, e->pos_w, KP, CG, CG, e->pos_w->nb[1], e->pos_w->nb[2], (size_t)g * CG * e->pos_w->nb[2]);
            struct ggml_tensor *bg = ggml_view_1d(c, e->pos_b, CG, (size_t)g * CG * e->pos_b->nb[0]);
            struct ggml_tensor *og = conv1d(c, wg, bg, xg, 1, KP / 2, 1);
            y = g == 0 ? og : ggml_concat(c, y, og, 1);
        }
        y = ggml_gelu_erf(c, ggml_cont(c, ggml_view_2d(c, y, T, H_HIDDEN, y->nb[1], 0)));
        x = h_ln(c, ggml_add(c, x, ggml_cont(c, ggml_transpose(c, y))), e->eln_w, e->eln_b, H_HIDDEN);
    }
    struct ggml_tensor *states[H_LAYERS + 1];
    states[0] = x;
    for (int l = 0; l < H_LAYERS; l++) {
        const hlayer_t *L = &e->hl[l];
        const int T = (int)x->ne[1];
        struct ggml_tensor *q = ggml_reshape_3d(c, h_linear(c, L->qw, L->qb, x, H_HIDDEN), H_HD, H_HEADS, T);
        struct ggml_tensor *k = ggml_reshape_3d(c, h_linear(c, L->kw, L->kb, x, H_HIDDEN), H_HD, H_HEADS, T);
        struct ggml_tensor *v = ggml_reshape_3d(c, h_linear(c, L->vw, L->vb, x, H_HIDDEN), H_HD, H_HEADS, T);
        q = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)), k = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)), v = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
        struct ggml_tensor *sc = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / sqrtf((float)H_HD)));
        struct ggml_tensor *at = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, v, sc), 0, 2, 1, 3)), H_HIDDEN, T);
        x = h_ln(c, ggml_add(c, x, h_linear(c, L->ow, L->ob, at, H_HIDDEN)), L->l1w, L->l1b, H_HIDDEN);
        struct ggml_tensor *ff = h_linear(c, L->f2w, L->f2b, ggml_gelu_erf(c, h_linear(c, L->f1w, L->f1b, x, (int)L->f1w->ne[1])), H_HIDDEN);
        x = h_ln(c, ggml_add(c, x, ff), L->l2w, L->l2b, H_HIDDEN);
        states[l + 1] = x;
    }
    struct ggml_tensor *sum = states[0];
    for (int i = 1; i <= H_LAYERS; i++) sum = ggml_add(c, sum, states[i]);
    struct ggml_tensor *mean = ggml_scale(c, sum, 1.0f / (float)(H_LAYERS + 1));
    const int Th = (int)mean->ne[1], To = Th / 2;
    struct ggml_tensor *feat = ggml_cont(c, ggml_view_2d(c, mean, H_HIDDEN, To, 2 * mean->nb[1], 0));
    ggml_set_output(feat);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 16384, false);
    ggml_build_forward_expand(gf, feat);
    float *out = NULL;
    ggml_gallocr_t gal = card_graph(o, gf, "HuBERT, samples", n);
    if (gal) {
        ggml_backend_tensor_set(in, a, 0, sizeof(float) * (size_t)n);
        if (ggml_backend_graph_compute(o->card, gf) == GGML_STATUS_SUCCESS) {
            out = malloc(sizeof(float) * (size_t)H_HIDDEN * To);
            ggml_backend_tensor_get(feat, out, 0, sizeof(float) * (size_t)H_HIDDEN * To);
            *T_s = To;
        }
        ggml_gallocr_free(gal);
    }
    ggml_free(c);
    return out;
}

static float *enc_semantic(omni_t *o, const oenc_t *e, const float *ft, int T) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_tensor *in = ggml_new_tensor_2d(c, GGML_TYPE_F32, T, H_HIDDEN);
    ggml_set_input(in);
    struct ggml_tensor *x = conv1d(c, e->sc_w, NULL, in, 1, 1, 1);
    for (int i = 0; i < 2; i++) {
        for (int r = 0; r < 2; r++) {
            struct ggml_tensor *y = conv1d(c, e->sru_c1[i][r], NULL, ggml_elu(c, x), 1, 1, 1);
            y = conv1d(c, e->sru_c2[i][r], NULL, ggml_elu(c, y), 1, 0, 1);
            x = ggml_add(c, x, y);
        }
        x = conv1d(c, e->sb_w[i], e->sb_b[i], x, 1, 1, 1);
    }
    ggml_set_output(x);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
    ggml_build_forward_expand(gf, x);
    float *out = NULL;
    ggml_gallocr_t gal = card_graph(o, gf, "semantic encoder, frames", T);
    if (gal) {
        ggml_backend_tensor_set(in, ft, 0, sizeof(float) * (size_t)T * H_HIDDEN);
        if (ggml_backend_graph_compute(o->card, gf) == GGML_STATUS_SUCCESS) {
            out = malloc(sizeof(float) * (size_t)ggml_nelements(x));
            ggml_backend_tensor_get(x, out, 0, sizeof(float) * (size_t)ggml_nelements(x));
        }
        ggml_gallocr_free(gal);
    }
    ggml_free(c);
    return out;
}

static float *enc_dac(omni_t *o, const oenc_t *e, const float *a, int n, int *T_a) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_tensor *in = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, 1);
    ggml_set_input(in);
    struct ggml_tensor *x = conv1d(c, e->c1w, e->c1b, in, 1, 3, 1);
    for (int i = 0; i < 5; i++) {
        const eblock_t *b = &e->blk[i];
        for (int r = 0; r < 3; r++) {
            const ores_t *u = &b->ru[r];
            struct ggml_tensor *y = conv1d(c, u->c1w, u->c1b, snake(c, x, &u->s1), 1, 3 * u->dil, u->dil);
            y = conv1d(c, u->c2w, u->c2b, snake(c, y, &u->s2), 1, 0, 1);
            x = ggml_add(c, x, y);
        }
        x = conv1d(c, b->cw, b->cb, snake(c, x, &b->s_post), b->stride, b->pad, 1);
    }
    x = conv1d(c, e->c2w, e->c2b, snake(c, x, &e->s_final), 1, 1, 1);
    ggml_set_output(x);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
    ggml_build_forward_expand(gf, x);
    float *out = NULL;
    ggml_gallocr_t gal = card_graph(o, gf, "acoustic encoder, samples", n);
    if (gal) {
        ggml_backend_tensor_set(in, a, 0, sizeof(float) * (size_t)n);
        if (ggml_backend_graph_compute(o->card, gf) == GGML_STATUS_SUCCESS) {
            out = malloc(sizeof(float) * (size_t)ggml_nelements(x));
            ggml_backend_tensor_get(x, out, 0, sizeof(float) * (size_t)ggml_nelements(x));
            *T_a = (int)x->ne[0];
        }
        ggml_gallocr_free(gal);
    }
    ggml_free(c);
    return out;
}

static int enc_rvq(omni_t *o, const oenc_t *e, const float *ac, const float *sem, int T, int32_t *codes) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    const int CA = (int)e->c2w->ne[2];
    struct ggml_tensor *ac_t = ggml_new_tensor_2d(c, GGML_TYPE_F32, T, CA), *sem_t = ggml_new_tensor_2d(c, GGML_TYPE_F32, T, H_HIDDEN);
    ggml_set_input(ac_t), ggml_set_input(sem_t);
    struct ggml_tensor *pre = ggml_concat(c, ggml_cont(c, ggml_transpose(c, ac_t)), ggml_cont(c, ggml_transpose(c, sem_t)), 0);
    struct ggml_tensor *res = ggml_add(c, ggml_mul_mat(c, e->fc_w, pre), ggml_reshape_2d(c, e->fc_b, e->fc_b->ne[0], 1)), *idx[O_K];
    for (int k = 0; k < O_K; k++) {
        struct ggml_tensor *h = ggml_add(c, ggml_mul_mat(c, e->pin_w[k], res), e->pin_b[k]);
        struct ggml_tensor *score = ggml_sub(c, ggml_scale(c, ggml_mul_mat(c, o->rvq_embed[k], h), 2.0f), e->esq[k]);
        idx[k] = ggml_argmax(c, score);
        ggml_set_output(idx[k]);
        struct ggml_tensor *q = ggml_add(c, ggml_mul_mat(c, o->rvq_out_w[k], ggml_get_rows(c, o->rvq_embed[k], idx[k])), o->rvq_out_b[k]);
        res = ggml_sub(c, res, q);
    }
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
    for (int k = 0; k < O_K; k++) ggml_build_forward_expand(gf, idx[k]);
    int rc = -1;
    ggml_gallocr_t gal = card_graph(o, gf, "quantizer, frames", T);
    if (gal) {
        ggml_backend_tensor_set(ac_t, ac, 0, sizeof(float) * (size_t)T * CA);
        ggml_backend_tensor_set(sem_t, sem, 0, sizeof(float) * (size_t)T * H_HIDDEN);
        if (ggml_backend_graph_compute(o->card, gf) == GGML_STATUS_SUCCESS) {
            for (int k = 0; k < O_K; k++) ggml_backend_tensor_get(idx[k], codes + (size_t)k * T, 0, sizeof(int32_t) * (size_t)T);
            rc = 0;
        }
        ggml_gallocr_free(gal);
    }
    ggml_free(c);
    return rc;
}

static float *resample(const float *in, int n_in, int sr_in, int sr_out, int nch, int *n_out) {
    *n_out = 0;
    if (!in || n_in <= 0 || sr_in <= 0 || sr_out <= 0 || nch <= 0) return NULL;
    if (sr_in == sr_out) {
        float *o = malloc(sizeof(float) * (size_t)n_in * nch);
        memcpy(o, in, sizeof(float) * (size_t)n_in * nch);
        *n_out = n_in;
        return o;
    }
    int a = sr_in, b = sr_out;
    while (b) { const int t = b; b = a % b, a = t; }
    const int orig = sr_in / a, newf = sr_out / a, base_int = orig < newf ? orig : newf;
    const double base = (double)base_int * 0.99;
    const int width = (int)ceil(6.0 * (double)orig / base), K = 2 * width + orig;
    float *ker = malloc(sizeof(float) * (size_t)newf * K);
    const double scale = base / (double)orig, inv_o = 1.0 / (double)orig, inv_n = 1.0 / (double)newf, pi = 3.14159265358979323846;
    for (int j = 0; j < newf; j++) {
        const double t_off = (double)(-j) * inv_n;
        for (int k = 0; k < K; k++) {
            double t = (t_off + (double)(k - width) * inv_o) * base;
            if (t < -6) t = -6;
            if (t > 6) t = 6;
            double w = cos(t * pi / (double)6 / 2.0);
            w = w * w;
            const double tp = t * pi, sinc = tp == 0.0 ? 1.0 : sin(tp) / tp;
            ker[(size_t)j * K + k] = (float)(sinc * w * scale);
        }
    }
    const long long target = (long long)ceil((double)sr_out * (double)n_in / (double)sr_in);
    if (target <= 0) { free(ker); return NULL; }
    float *out = malloc(sizeof(float) * (size_t)target * nch);
    const int Np = n_in + 2 * width + orig;
    float *padded = malloc(sizeof(float) * (size_t)Np);
    for (int ch = 0; ch < nch; ch++) {
        memset(padded, 0, sizeof(float) * (size_t)Np);
        memcpy(padded + width, in + (size_t)ch * n_in, sizeof(float) * (size_t)n_in);
        const long long per = (long long)((Np - K) / orig + 1) * newf, len = target < per ? target : per;
        float *dst = out + (size_t)ch * target;
        for (long long t = 0; t < len; t++) {
            const float *w = ker + (size_t)(t % newf) * K, *x = padded + (size_t)(t / newf) * orig;
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += x[k] * w[k];
            dst[t] = sum;
        }
    }
    free(padded), free(ker);
    *n_out = (int)target;
    return out;
}

static int dac_frames(int n) {
    static const int K[5] = {16, 10, 8, 4, 6}, S[5] = {8, 5, 4, 2, 3}, P[5] = {4, 3, 2, 1, 2};
    for (int i = 0; i < 5; i++) n = (n + 2 * P[i] - K[i]) / S[i] + 1;
    return n;
}

static int codec_encode(omni_t *o, const oenc_t *e, const float *a24, int n, int32_t **codes, int *T_out, char *why, size_t why_len) {
    int n16 = 0, T_s = 0, T_a = 0, rc = -1;
    float *r16 = resample(a24, n, O_RATE, 16000, 1, &n16), *pad = NULL, *feat = NULL, *ft = NULL, *sem = NULL, *ac = NULL;
    if (!r16 || n16 <= 0) { say(why, why_len, "the recording could not be made 16 kHz"); goto out; }
    pad = calloc((size_t)n16 + 320, sizeof(float));
    memcpy(pad + 160, r16, sizeof(float) * (size_t)n16);
    if (!(feat = enc_hubert(o, e, pad, n16 + 320, &T_s)) || T_s <= 0) { say(why, why_len, "OmniVoice's HuBERT failed on the card"); goto out; }
    ft = malloc(sizeof(float) * (size_t)T_s * H_HIDDEN);
    for (int t = 0; t < T_s; t++)
        for (int k = 0; k < H_HIDDEN; k++) ft[t + (size_t)k * T_s] = feat[k + (size_t)t * H_HIDDEN];
    if (!(sem = enc_semantic(o, e, ft, T_s))) { say(why, why_len, "OmniVoice's semantic encoder failed on the card"); goto out; }
    if (dac_frames(n) != T_s) {
        const int p = O_HOP / 2;
        float *pa = calloc((size_t)n + 2 * (size_t)p, sizeof(float));
        memcpy(pa + p, a24, sizeof(float) * (size_t)n);
        ac = enc_dac(o, e, pa, n + 2 * p, &T_a);
        free(pa);
    } else ac = enc_dac(o, e, a24, n, &T_a);
    if (!ac) { say(why, why_len, "OmniVoice's acoustic encoder failed on the card"); goto out; }
    if (T_a != T_s) { say(why, why_len, "the recording's acoustic frames (%d) do not meet its semantic ones (%d)", T_a, T_s); goto out; }
    *codes = malloc(sizeof(int32_t) * (size_t)O_K * T_s);
    if (enc_rvq(o, e, ac, sem, T_s, *codes) != 0) { free(*codes), *codes = NULL; say(why, why_len, "OmniVoice's quantizer failed on the card"); goto out; }
    *T_out = T_s, rc = 0;
out:
    free(r16), free(pad), free(feat), free(ft), free(sem), free(ac);
    return rc;
}

static double rms_s16(const int16_t *s, int n, int start, int len) {
    int end = start + len;
    if (end > n) end = n;
    if (start >= end) return 0.0;
    int64_t ssq = 0;
    for (int i = start; i < end; i++) ssq += (int64_t)s[i] * s[i];
    return sqrt((double)ssq / (double)(end - start));
}

static int lead_silence(const int16_t *s, int n, double th, int chunk) {
    int trim = 0;
    while (trim < n) {
        const int e = trim + chunk < n ? trim + chunk : n;
        if (rms_s16(s, n, trim, e - trim) >= th) break;
        trim += chunk;
    }
    return trim > n ? n : trim;
}

static void remove_silence(float **a, int *n, int sr, int mid_ms, int lead_ms, int trail_ms, double db) {
    if (*n <= 0) return;
    int16_t *s = malloc(sizeof(int16_t) * (size_t)*n);
    for (int i = 0; i < *n; i++) {
        double v = (double)(*a)[i] * 32768.0;
        if (v > 32767.0) v = 32767.0;
        if (v < -32768.0) v = -32768.0;
        s[i] = (int16_t)v;
    }
    int len = *n;
    const double th = 32768.0 * pow(10.0, db / 20.0);
    const int seek = sr / 100;
    if (mid_ms > 0) {
        const int min_sil = sr * mid_ms / 1000, keep = min_sil;
        int *sil_s = NULL, n_ss = 0, *rs = NULL, *re = NULL, nr = 0;
        if (len >= min_sil) {
            const int last = len - min_sil;
            for (int i = 0; i <= last; i += seek)
                if (rms_s16(s, len, i, min_sil) <= th) sil_s = realloc(sil_s, sizeof(int) * (size_t)(n_ss + 1)), sil_s[n_ss++] = i;
            if (last % seek != 0 && rms_s16(s, len, last, min_sil) <= th) sil_s = realloc(sil_s, sizeof(int) * (size_t)(n_ss + 1)), sil_s[n_ss++] = last;
        }
        int *sr_s = NULL, *sr_e = NULL, nsr = 0;
        if (n_ss) {
            int prev = sil_s[0], start = prev;
            for (int k = 1; k < n_ss; k++) {
                const int si = sil_s[k];
                if (!(si == prev + seek) && si > prev + min_sil) {
                    sr_s = realloc(sr_s, sizeof(int) * (size_t)(nsr + 1)), sr_e = realloc(sr_e, sizeof(int) * (size_t)(nsr + 1));
                    sr_s[nsr] = start, sr_e[nsr++] = prev + min_sil, start = si;
                }
                prev = si;
            }
            sr_s = realloc(sr_s, sizeof(int) * (size_t)(nsr + 1)), sr_e = realloc(sr_e, sizeof(int) * (size_t)(nsr + 1));
            sr_s[nsr] = start, sr_e[nsr++] = prev + min_sil;
        }
        if (!nsr) {
            rs = malloc(sizeof(int)), re = malloc(sizeof(int)), rs[0] = 0, re[0] = len, nr = 1;
        } else if (!(sr_s[0] == 0 && sr_e[0] == len)) {
            int prev_end = 0, last_end = 0;
            rs = malloc(sizeof(int) * (size_t)(nsr + 1)), re = malloc(sizeof(int) * (size_t)(nsr + 1));
            for (int k = 0; k < nsr; k++) rs[nr] = prev_end, re[nr++] = sr_s[k], prev_end = sr_e[k], last_end = sr_e[k];
            if (last_end != len) rs[nr] = prev_end, re[nr++] = len;
            if (nr && rs[0] == 0 && re[0] == 0) memmove(rs, rs + 1, sizeof(int) * (size_t)(nr - 1)), memmove(re, re + 1, sizeof(int) * (size_t)(nr - 1)), nr--;
        }
        for (int k = 0; k < nr; k++) rs[k] -= keep, re[k] += keep;
        for (int k = 0; k + 1 < nr; k++)
            if (rs[k + 1] < re[k]) {
                const int mid = (re[k] + rs[k + 1]) / 2;
                re[k] = mid, rs[k + 1] = mid;
            }
        int16_t *out = malloc(sizeof(int16_t) * (size_t)(len ? len : 1));
        int on = 0;
        for (int k = 0; k < nr; k++) {
            const int cs = rs[k] > 0 ? rs[k] : 0, ce = re[k] < len ? re[k] : len;
            if (cs < ce) {
                if (on + (ce - cs) > len) out = realloc(out, sizeof(int16_t) * (size_t)(on + (ce - cs)));
                memcpy(out + on, s + cs, sizeof(int16_t) * (size_t)(ce - cs)), on += ce - cs;
            }
        }
        free(s), s = out, len = on;
        free(sil_s), free(sr_s), free(sr_e), free(rs), free(re);
    }
    int tl = lead_silence(s, len, th, sr / 100) - sr * lead_ms / 1000;
    if (tl > 0) memmove(s, s + tl, sizeof(int16_t) * (size_t)(len - tl)), len -= tl;
    for (int i = 0; i < len / 2; i++) { const int16_t t = s[i]; s[i] = s[len - 1 - i], s[len - 1 - i] = t; }
    int tt = lead_silence(s, len, th, sr / 100) - sr * trail_ms / 1000;
    if (tt > 0) memmove(s, s + tt, sizeof(int16_t) * (size_t)(len - tt)), len -= tt;
    for (int i = 0; i < len / 2; i++) { const int16_t t = s[i]; s[i] = s[len - 1 - i], s[len - 1 - i] = t; }
    *a = realloc(*a, sizeof(float) * (size_t)(len ? len : 1));
    for (int i = 0; i < len; i++) (*a)[i] = (float)((double)s[i] / 32768.0);
    *n = len;
    free(s);
}

static uint32_t le32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }

static float *wav_planar(const unsigned char *d, size_t size, int *T, int *sr) {
    if (size < 12 || memcmp(d, "RIFF", 4) || memcmp(d + 8, "WAVE", 4)) return NULL;
    int ch = 0, rate = 0, bits = 0, fmt = 0, n = 0;
    float *lr = NULL;
    size_t pos = 12;
    while (pos + 8 <= size) {
        const unsigned char *id = d + pos;
        uint32_t cs = le32(d + pos + 4);
        pos += 8;
        if (pos + (size_t)cs > size) cs = (uint32_t)(size - pos);
        if (!memcmp(id, "fmt ", 4) && cs >= 16) {
            fmt = le16(d + pos), ch = le16(d + pos + 2), rate = (int)le32(d + pos + 4), bits = le16(d + pos + 14);
            if (fmt == 0xFFFE && cs >= 40) {
                const int sub = le16(d + pos + 24);
                if (sub == 1 || sub == 3) fmt = sub;
            }
            pos += cs;
        } else if (!memcmp(id, "data", 4) && ch > 0) {
            const unsigned char *p = d + pos;
            const int bps = fmt == 1 && bits == 16 ? 2 : fmt == 1 && bits == 24 ? 3 : fmt == 3 && bits == 32 ? 4 : 0;
            if (!bps) return NULL;
            n = (int)(cs / ((size_t)ch * bps));
            lr = malloc(sizeof(float) * 2 * (size_t)(n ? n : 1));
            for (int t = 0; t < n; t++)
                for (int c = 0; c < 2; c++) {
                    const unsigned char *s = p + (size_t)t * ch * bps + (size_t)(ch == 1 ? 0 : c) * bps;
                    float v;
                    if (bps == 2) v = (float)(int16_t)le16(s) / 32768.0f;
                    else if (bps == 3) {
                        uint32_t u = (uint32_t)s[0] | (uint32_t)s[1] << 8 | (uint32_t)s[2] << 16;
                        if (u & 0x00800000u) u |= 0xff000000u;
                        v = (float)(int32_t)u / 8388608.0f;
                    } else {
                        const uint32_t u = le32(s);
                        memcpy(&v, &u, 4);
                    }
                    lr[(size_t)c * n + t] = v;
                }
            break;
        } else pos += cs;
        if (cs & 1) pos += 1;
    }
    if (!lr) return NULL;
    *T = n, *sr = rate;
    return lr;
}

static float *recording_24k(const unsigned char *rec, size_t n, int *out_n, char *why, size_t why_len) {
    int T = 0, sr = 0;
    float *lr = wav_planar(rec, n, &T, &sr);
    if (lr) {
        if (T <= 0 || sr <= 0) { free(lr); say(why, why_len, "the recording holds no samples"); return NULL; }
        if (sr != O_RATE) {
            int T2 = 0;
            float *rs = resample(lr, T, sr, O_RATE, 2, &T2);
            free(lr);
            if (!rs) { say(why, why_len, "the recording could not be made 24 kHz"); return NULL; }
            lr = rs, T = T2;
        }
        float *m = malloc(sizeof(float) * (size_t)T);
        for (int i = 0; i < T; i++) m[i] = 0.5f * (lr[i] + lr[(size_t)T + i]);
        free(lr);
        *out_n = T;
        return m;
    }
    float *pcm = NULL;
    if (ag_sound_read(rec, n, O_RATE, &pcm, out_n, why, why_len) != 0) return NULL;
    return pcm;
}

static int name_ok(const char *s) {
    const size_t n = s ? strlen(s) : 0;
    if (n == 0 || n > 63 || s[0] == '.' || s[0] == ' ' || s[n - 1] == ' ') return 0;
    for (size_t i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= '0' && s[i] <= '9') || strchr(" -_.", s[i]))) return 0;
    return 1;
}

static const char *const O_VOICES[] = {"auto", "female child", "female teenager", "female young adult", "female middle-aged", "female elderly",
                                       "male child", "male teenager", "male young adult", "male middle-aged", "male elderly", NULL};

static int is_builtin(const char *v) {
    for (int i = 0; O_VOICES[i]; i++)
        if (!strcasecmp(O_VOICES[i], v)) return 1;
    return 0;
}

static void voices_dir(const char *path, const char *companions, char *out, size_t n) {
    if (companions && *companions) { snprintf(out, n, "%s/voices", companions); return; }
    const char *s = strrchr(path, '/');
    if (s) snprintf(out, n, "%.*s/voices", (int)(s - path), path);
    else snprintf(out, n, "voices");
}

static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

typedef struct {
    int32_t *codes;
    int T;
    char *ref_text;
    float rms;
} ovoice_t;

static void voice_free(ovoice_t *v) {
    free(v->codes), free(v->ref_text);
    memset(v, 0, sizeof(*v));
}

static int voice_read(const char *path, const char *companions, const char *name, ovoice_t *v, char *why, size_t why_len) {
    memset(v, 0, sizeof(*v));
    if (!name_ok(name)) return 1;
    char dir[4200], p[4400];
    voices_dir(path, companions, dir, sizeof(dir));
    snprintf(p, sizeof(p), "%s/%s.json", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = sz > 0 ? malloc((size_t)sz + 1) : NULL;
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f), free(b); say(why, why_len, "the voice %s could not be read", name); return -1; }
    fclose(f);
    b[sz] = 0;
    ag_json j = {b, b + sz, 0};
    int ok = ag_json_take(&j, '{'), nc = 0, frames = -1, have_rms = 0;
    int32_t *codes = NULL;
    while (ok && !ag_json_take(&j, '}')) {
        char key[32];
        if (!ag_json_string(&j, key, sizeof(key)) || !ag_json_take(&j, ':')) { ok = 0; break; }
        if (!strcmp(key, "ref_text")) {
            free(v->ref_text), v->ref_text = malloc((size_t)sz + 1);
            ok = ag_json_string(&j, v->ref_text, (size_t)sz + 1);
        } else if (!strcmp(key, "rms")) {
            ag_json_peek(&j, ' ');
            char *e = NULL;
            v->rms = strtof(j.p, &e);
            ok = e && e > j.p, have_rms = 1;
            if (ok) j.p = e;
        } else if (!strcmp(key, "frames")) {
            int64_t x = 0;
            ok = ag_json_int(&j, &x) && x > 0 && x < (1 << 20), frames = (int)x;
        } else if (!strcmp(key, "codes")) {
            ok = ag_json_take(&j, '[');
            int cap = 0;
            while (ok && !ag_json_take(&j, ']')) {
                int64_t x = 0;
                if (nc && !ag_json_take(&j, ',')) { ok = 0; break; }
                if (!ag_json_int(&j, &x)) { ok = 0; break; }
                if (nc == cap) cap = cap ? 2 * cap : 2048, codes = realloc(codes, sizeof(int32_t) * (size_t)cap);
                codes[nc++] = (int32_t)x;
            }
        } else ok = ag_json_skip(&j);
        if (ok && !ag_json_take(&j, ',') && !ag_json_peek(&j, '}')) ok = 0;
    }
    free(b);
    if (!ok || j.bad || frames <= 0 || nc != O_K * frames || !v->ref_text || !*v->ref_text || !have_rms) {
        free(codes), voice_free(v);
        say(why, why_len, "the voice %s's file is not one OmniVoice reads", name);
        return -1;
    }
    v->codes = codes, v->T = frames;
    return 0;
}

static double raise_quiet(float *a, int an) {
    double sumsq = 0.0;
    for (int i = 0; i < an; i++) sumsq += (double)a[i] * (double)a[i];
    const double rms = an > 0 ? sqrt(sumsq / (double)an) : 0.0;
    if (rms > 0.0 && rms < 0.1) {
        const float gain = (float)(0.1 / rms);
        for (int i = 0; i < an; i++) a[i] *= gain;
    }
    return rms;
}

static double kept_speech_s(const float *a, int n) {
    float *c = malloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
    if (!c) return 1e9;
    memcpy(c, a, sizeof(float) * (size_t)(n > 0 ? n : 0));
    int m = n;
    remove_silence(&c, &m, O_RATE, 200, 100, 200, -50.0);
    free(c);
    return (double)(m / O_HOP * O_HOP) / O_RATE;
}

#define O_FIT_MOST_SEC 10.0
#define O_FIT_LEAST_SEC 3.0
#define O_FIT_WALL_SEC 60.0
static int o_fit_voice(const unsigned char *rec, size_t n, double *until_s, double *all_s, char *why, size_t why_len) {
    int an = 0;
    float *a = recording_24k(rec, n, &an, why, why_len);
    if (!a) return -1;
    *all_s = (double)an / O_RATE;
    raise_quiet(a, an);
    if (kept_speech_s(a, an) <= O_FIT_MOST_SEC) { *until_s = *all_s; free(a); return 0; }
    const int win = O_RATE / 50, nw = an / win, wall = (int)(O_FIT_WALL_SEC * O_RATE);
    double *db = malloc(sizeof(double) * (size_t)(nw > 0 ? nw : 1)), *sorted = malloc(sizeof(double) * (size_t)(nw > 0 ? nw : 1));
    if (!db || !sorted || nw <= 0) { free(db), free(sorted), free(a); say(why, why_len, "the recording is too short to cut"); return -1; }
    for (int w = 0; w < nw; w++) {
        double e = 0.0;
        for (int i = w * win; i < (w + 1) * win; i++) e += (double)a[i] * (double)a[i];
        db[w] = 10.0 * log10(e / win + 1e-12);
        sorted[w] = db[w];
    }
    for (int i = 1; i < nw; i++)
        for (int j = i; j > 0 && sorted[j] < sorted[j - 1]; j--) { const double t = sorted[j]; sorted[j] = sorted[j - 1], sorted[j - 1] = t; }
    double th = sorted[nw / 10] + 10.0;
    if (th < -50.0) th = -50.0;
    free(sorted);
    int best = -1;
    for (int w = 0, run = 0; w < nw && w * win <= wall; w++) {
        run = db[w] < th ? run + 1 : 0;
        if (run != 8) continue;
        const int cut = (w - 4) * win;
        const double kept = kept_speech_s(a, cut);
        if (kept > O_FIT_MOST_SEC) break;
        if (kept >= O_FIT_LEAST_SEC) best = cut;
    }
    if (best < 0) {
        int lo = 0, hi = an < wall ? an : wall;
        while (hi - lo > win) {
            const int mid = lo + (hi - lo) / 2;
            if (kept_speech_s(a, mid) <= O_FIT_MOST_SEC) lo = mid; else hi = mid;
        }
        best = lo;
    }
    free(db), free(a);
    if (best <= 0) { say(why, why_len, "the recording could not be cut to a voice's length"); return -1; }
    *until_s = (double)best / O_RATE;
    return 0;
}

static int o_make_voice(void *p, const unsigned char *rec, size_t n, const char *name, const char *ref_text, int *frames, char *why, size_t why_len) {
    omni_t *o = p;
    if (!name_ok(name)) { say(why, why_len, "a voice's name is 1 to 63 letters, digits, spaces, '-', '_' or '.'"); return -1; }
    if (is_builtin(name)) { say(why, why_len, "%s is one of OmniVoice's own voices; a voice made needs a name of its own", name); return -1; }
    const double t0 = now_ms();
    int an = 0, T = 0;
    float *a = recording_24k(rec, n, &an, why, why_len);
    if (!a) return -1;
    if (an < O_HOP) { free(a); say(why, why_len, "the recording is too short: %d samples at 24 kHz, a voice needs %d at least", an, O_HOP); return -1; }
    const double rms = raise_quiet(a, an);
    remove_silence(&a, &an, O_RATE, 200, 100, 200, -50.0);
    const int aligned = an / O_HOP * O_HOP;
    if (aligned <= 0) { free(a); say(why, why_len, "the recording is silence, or too short once its silences are trimmed"); return -1; }
    if (aligned > O_MAX_VOICE_SEC * O_RATE) {
        free(a);
        say(why, why_len, "the recording speaks %.1f s once its silences are trimmed; a voice is made from %d s at most", aligned / (double)O_RATE, O_MAX_VOICE_SEC);
        return -1;
    }
    const double t1 = now_ms();
    int32_t *codes = NULL;
    const int rc = codec_encode(o, o->enc, a, aligned, &codes, &T, why, why_len);
    free(a);
    if (rc != 0) return -1;
    const double t3 = now_ms();
    char dir[4200], tmp[4400], dst[4400];
    voices_dir(o->path, o->companions, dir, sizeof(dir));
    mkdir(dir, 0755);
    snprintf(tmp, sizeof(tmp), "%s/.%s.json.part", dir, name), snprintf(dst, sizeof(dst), "%s/%s.json", dir, name);
    FILE *f = fopen(tmp, "wb");
    if (!f) { free(codes); say(why, why_len, "the voice could not be kept in %s: %s", dir, strerror(errno)); return -1; }
    fprintf(f, "{\"name\": ");
    json_str(f, name);
    fprintf(f, ", \"ref_text\": ");
    json_str(f, ref_text);
    fprintf(f, ", \"rms\": %.9g, \"frames\": %d, \"codes\": [", (double)(float)rms, T);
    for (int i = 0; i < O_K * T; i++) fprintf(f, "%s%d", i ? "," : "", codes[i]);
    fprintf(f, "]}\n");
    free(codes);
    if (fclose(f) != 0 || rename(tmp, dst) != 0) { unlink(tmp); say(why, why_len, "the voice could not be kept in %s: %s", dir, strerror(errno)); return -1; }
    *frames = T;
    if (getenv("AG_SPEAK_TIMES"))
        fprintf(stderr, "AG_SPEAK_TIMES voice %s: %.2f s of recording, %d frames, read and trimmed %.1f ms, encoded %.1f ms\n", name, aligned / (double)O_RATE, T,
                t1 - t0, t3 - t1);
    return 0;
}

static int o_unmake_voice(const char *path, const char *companions, const char *name, char *why, size_t why_len) {
    if (!name_ok(name)) return 1;
    char dir[4200], p[4400];
    voices_dir(path, companions, dir, sizeof(dir));
    snprintf(p, sizeof(p), "%s/%s.json", dir, name);
    if (unlink(p) == 0) return 0;
    if (errno == ENOENT) return 1;
    say(why, why_len, "the voice %s could not be let go: %s", name, strerror(errno));
    return -1;
}

static int o_voice_export(const char *path, const char *companions, const char *name, char **out, size_t *n, char *why, size_t why_len) {
    *out = NULL, *n = 0;
    if (!name_ok(name)) return 1;
    char dir[4200], p[4400];
    voices_dir(path, companions, dir, sizeof(dir));
    snprintf(p, sizeof(p), "%s/%s.json", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = sz > 0 && sz < (64L << 20) ? malloc((size_t)sz) : NULL;
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f), free(b); say(why, why_len, "the voice %s could not be read", name); return -1; }
    fclose(f);
    *out = b, *n = (size_t)sz;
    return 0;
}

static int o_voice_import(const char *path, const char *companions, const char *name, const char *file, size_t n, char *why, size_t why_len) {
    if (!name_ok(name) || is_builtin(name)) { say(why, why_len, "a voice's name is its own, 1 to 63 letters, digits, spaces, '-', '_' or '.'"); return -1; }
    if (!file || !n || n > ((size_t)64 << 20)) { say(why, why_len, "the voice's file is empty or past 64 MB"); return -1; }
    char dir[4200], tmp[4400], dst[4400];
    voices_dir(path, companions, dir, sizeof(dir));
    mkdir(dir, 0755);
    snprintf(tmp, sizeof(tmp), "%s/.%s.json.part", dir, name), snprintf(dst, sizeof(dst), "%s/%s.json", dir, name);
    FILE *f = fopen(tmp, "wb");
    if (!f) { say(why, why_len, "the voice could not be kept in %s: %s", dir, strerror(errno)); return -1; }
    const int wrote = fwrite(file, 1, n, f) == n;
    if (fclose(f) != 0 || !wrote || rename(tmp, dst) != 0) { unlink(tmp); say(why, why_len, "the voice could not be kept in %s: %s", dir, strerror(errno)); return -1; }
    ovoice_t v;
    char w[300] = "";
    if (voice_read(path, companions, name, &v, w, sizeof(w)) != 0) {
        unlink(dst);
        say(why, why_len, "the file is not a voice OmniVoice reads%s%s", w[0] ? ": " : "", w);
        return -1;
    }
    voice_free(&v);
    return 0;
}

static char *o_voices_made(const char *path, const char *companions) {
    char dir[4200];
    voices_dir(path, companions, dir, sizeof(dir));
    char **names = NULL;
    int nn = 0;
    DIR *dp = opendir(dir);
    struct dirent *de;
    while (dp && (de = readdir(dp))) {
        const size_t l = strlen(de->d_name);
        if (l <= 5 || strcmp(de->d_name + l - 5, ".json")) continue;
        char nm[64];
        if (l - 5 >= sizeof(nm)) continue;
        memcpy(nm, de->d_name, l - 5), nm[l - 5] = 0;
        if (!name_ok(nm) || is_builtin(nm)) continue;
        names = realloc(names, sizeof(char *) * (size_t)(nn + 1)), names[nn++] = strdup(nm);
    }
    if (dp) closedir(dp);
    for (int i = 1; i < nn; i++)
        for (int k = i; k > 0 && strcmp(names[k - 1], names[k]) > 0; k--) { char *t = names[k]; names[k] = names[k - 1], names[k - 1] = t; }
    size_t len = 1;
    for (int i = 0; i < nn; i++) len += strlen(names[i]) + 1;
    char *s = calloc(len, 1);
    for (int i = 0; i < nn; i++) {
        if (i) strcat(s, ",");
        strcat(s, names[i]), free(names[i]);
    }
    free(names);
    return s;
}

static const char *language_code(const char *lang) {
    if (!lang || !*lang) return "";
    char low[64];
    size_t n = strlen(lang);
    if (n >= sizeof(low)) return NULL;
    for (size_t i = 0; i <= n; i++) low[i] = lang[i] >= 'A' && lang[i] <= 'Z' ? (char)(lang[i] + 32) : lang[i];
    if (!strcmp(low, "none")) return "";
    const int nl = (int)(sizeof(OV_LANG) / sizeof(OV_LANG[0]));
    for (int i = 0; i < nl; i++)
        if (!strcmp(OV_LANG[i].code, lang)) return OV_LANG[i].code;
    for (int i = 0; i < nl; i++)
        if (!strcmp(OV_LANG[i].name, low)) return OV_LANG[i].code;
    return NULL;
}

static int o_language_ok(const char *language, char *why, size_t why_len) {
    if (language_code(language)) return 0;
    say(why, why_len, "OmniVoice knows no language called %s (a code as \"en\", or its name as \"English\")", language);
    return -1;
}

static int voice_instruct(const char *voice, const char *text, char *out, size_t n) {
    out[0] = 0;
    if (!voice || !*voice || !strcasecmp(voice, "auto")) return 0;
    int vi = -1;
    for (int i = 1; O_VOICES[i]; i++)
        if (!strcasecmp(O_VOICES[i], voice)) vi = i;
    if (vi < 0) return -1;
    int zh = 0;
    for (size_t i = 0, tl = strlen(text); i < tl;) {
        uint32_t cp = 0;
        const int k = u8dec(text + i, tl - i, &cp);
        if (!k) { i++; continue; }
        if (is_cjk(cp)) zh = 1;
        i += (size_t)k;
    }
    static const char *const AGE_EN[5] = {"child", "teenager", "young adult", "middle-aged", "elderly"};
    static const char *const AGE_ZH[5] = {"儿童", "少年", "青年", "中年", "老年"};
    const int female = vi <= 5, age = (vi - 1) % 5;
    if (zh) snprintf(out, n, "%s，%s", female ? "女" : "男", AGE_ZH[age]);
    else snprintf(out, n, "%s, %s", female ? "female" : "male", AGE_EN[age]);
    return 0;
}

static int say_chunk(omni_t *o, const char *text, const char *ref_text, const int32_t *ref_tok, int ref_T, const char *lang, const char *instruct, int T,
                     int64_t seed, uint32_t *ctr, const char *dump, int32_t **tok_out, float **audio, int *an, char *why, size_t why_len) {
    prompt_t pr;
    prompt_build(o, text, ref_text, ref_tok, ref_T, lang, instruct, T, &pr);
    int32_t *tok = malloc(sizeof(int32_t) * O_K * (size_t)T);
    int rc = maskgit(o, &pr, seed, ctr, tok, why, why_len);
    prompt_free(&pr);
    if (rc == 0) {
        if (dump) {
            float *fc = malloc(sizeof(float) * O_K * (size_t)T);
            for (int i = 0; i < O_K * T; i++) fc[i] = (float)tok[i];
            ag_speak_dump(dump, "codes", fc, O_K * (size_t)T);
            free(fc);
        }
        const double tc = now_ms();
        if ((rc = codec_decode(o, tok, T, audio, an)) != 0) say(why, why_len, "OmniVoice's codec failed on the card");
        t_codec += now_ms() - tc;
    }
    if (rc == 0 && tok_out) *tok_out = tok;
    else free(tok);
    return rc;
}

static void cross_fade(float **merged, int *mn, const float *chunk, int cn) {
    const int fade = (int)(0.3 * (double)O_RATE) / 3;
    const int fo = fade < *mn ? fade : *mn, fi = fade < cn ? fade : cn;
    if (fo > 0) {
        const int denom = fo - 1 > 1 ? fo - 1 : 1;
        for (int j = 0; j < fo; j++) (*merged)[*mn - fo + j] *= 1.0f - (float)j / (float)denom;
    }
    *merged = realloc(*merged, sizeof(float) * ((size_t)*mn + (size_t)fade + (size_t)cn + 1));
    memset(*merged + *mn, 0, sizeof(float) * (size_t)fade);
    float *h = *merged + *mn + fade;
    memcpy(h, chunk, sizeof(float) * (size_t)cn);
    if (fi > 0) {
        const int denom = fi - 1 > 1 ? fi - 1 : 1;
        for (int j = 0; j < fi; j++) h[j] *= (float)j / (float)denom;
    }
    *mn += fade + cn;
}

static const char *const END_P[] = {";", ":", ",", ".", "!", "?", ")", "]", "}", "\"", "'", "\xe2\x80\xa6", "\xe2\x80\x9c", "\xe2\x80\x9d", "\xe2\x80\x98",
                                    "\xe2\x80\x99", "\xef\xbc\x9b", "\xef\xbc\x9a", "\xef\xbc\x8c", "\xe3\x80\x82", "\xef\xbc\x81", "\xef\xbc\x9f", "\xe3\x80\x81",
                                    "\xef\xbc\x89", "\xe3\x80\x91", NULL};

static char *add_punct(const char *t) {
    cps_t c = {0};
    for (size_t i = 0, tn = strlen(t); i < tn;) {
        int k = lead_len((unsigned char)t[i]);
        if (i + (size_t)k > tn) k = (int)(tn - i);
        cps_push(&c, t + i, k), i += (size_t)k;
    }
    char *s = join_strip(c.cp, c.n);
    cps_free(&c);
    if (!*s) return s;
    const char *last = s + strlen(s) - 1;
    while (last > s && ((unsigned char)*last & 0xC0) == 0x80) last--;
    if (in_list(last, END_P)) return s;
    int zh = 0;
    for (size_t i = 0, sn = strlen(s); i < sn;) {
        uint32_t cp = 0;
        const int k = u8dec(s + i, sn - i, &cp);
        if (!k) { i++; continue; }
        if (k == 3 && is_cjk(cp)) zh = 1;
        i += (size_t)k;
    }
    s = realloc(s, strlen(s) + 4);
    strcat(s, zh ? "\xe3\x80\x82" : ".");
    return s;
}

static const char O_TEST_TEXT[] =
    "This is a test of the speaking engine. The quick brown fox jumps over the lazy dog, and the lazy dog does not mind at all, because it is a warm afternoon "
    "and nobody is in a hurry. Meanwhile, at the station, the last train of the evening was already twenty minutes late, and the passengers on the platform had "
    "started to talk among themselves about the weather and the timetable. A porter walked slowly along the platform, checking the doors, and a "
    "child pointed at the pigeons.";

static int o_speak_text(void *p, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    omni_t *o = p;
    memset(out, 0, sizeof(*out));
    const double t0 = now_ms();
    t_lm = t_host = t_codec = 0;
    if (ask->speed != 0.0f && fabsf(ask->speed - 1.0f) > 1e-6f) { say(why, why_len, "OmniVoice speaks at its own pace; it takes speed 1 only (asked %g)", (double)ask->speed); return -1; }
    const char *lang = language_code(ask->language);
    if (!lang) return o_language_ok(ask->language, why, why_len);
    char instruct[128];
    ovoice_t mv = {0};
    char *ref_text = NULL;
    if (voice_instruct(ask->voice, text, instruct, sizeof(instruct)) != 0) {
        const int r = voice_read(o->path, o->companions, ask->voice, &mv, why, why_len);
        if (r != 0) {
            if (r > 0) say(why, why_len, "this model has no voice called %s", ask->voice);
            return -1;
        }
        ref_text = add_punct(mv.ref_text);
    }
    const int32_t *ref = mv.codes;
    const int ref_T = mv.T;
    int64_t seed = (int64_t)ask->seed;
    if (seed == 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        seed = (int64_t)(((uint64_t)ts.tv_nsec << 20) ^ (uint64_t)ts.tv_sec) & INT64_MAX;
    }
    const int T_total = estimate_tokens(text, ref ? ref_text : NULL, ref ? ref_T : 0), frame_rate = O_RATE / O_HOP;
    uint32_t ctr = 0;
    float *audio = NULL;
    int an = 0, rc = 0, nch = 1;
    if (T_total <= (int)(O_CHUNK_THRESHOLD_SEC * (float)frame_rate)) {
        rc = say_chunk(o, text, ref_text, ref, ref_T, lang, instruct, T_total, seed, &ctr, ask->dump, NULL, &audio, &an, why, why_len);
    } else {
        const int n_chars = u8count(text) > 0 ? u8count(text) : 1;
        int chunk_len = (int)((double)O_CHUNK_SEC * (double)frame_rate / ((double)T_total / (double)n_chars));
        if (chunk_len < 1) chunk_len = 1;
        char **chunks = chunk_text(text, chunk_len, O_MIN_CHUNK_LEN, &nch);
        if (!nch) { free(chunks), free(ref_text), voice_free(&mv); say(why, why_len, "the text has nothing to say"); return -1; }
        int32_t *c0 = NULL;
        int c0_T = 0;
        for (int i = 0; i < nch && rc == 0; i++) {
            const int first_no_ref = i == 0 && !ref;
            const char *pt = first_no_ref ? NULL : ref ? ref_text : chunks[0];
            const int32_t *ptok = first_no_ref ? NULL : ref ? ref : c0;
            const int pT = first_no_ref ? 0 : ref ? ref_T : c0_T;
            const int Ti = estimate_tokens(chunks[i], pt, pT);
            if (getenv("AG_SPEAK_TIMES")) fprintf(stderr, "AG_SPEAK_TIMES chunk %d/%d: %d characters, %d frames, voice prompt %d\n", i + 1, nch, u8count(chunks[i]), Ti, pT);
            float *a = NULL;
            int n = 0;
            rc = say_chunk(o, chunks[i], pt, ptok, pT, lang, instruct, Ti, seed, &ctr, i == 0 ? ask->dump : NULL, first_no_ref ? &c0 : NULL, &a, &n, why, why_len);
            if (rc != 0) { free(a); break; }
            if (first_no_ref) c0_T = Ti;
            if (i == 0) audio = a, an = n;
            else cross_fade(&audio, &an, a, n), free(a);
        }
        free(c0);
        for (int i = 0; i < nch; i++) free(chunks[i]);
        free(chunks);
    }
    const float ref_rms = ref ? mv.rms : -1.0f;
    free(ref_text), voice_free(&mv);
    if (rc != 0) { free(audio); return -1; }
    remove_silence(&audio, &an, O_RATE, 500, 100, 100, -50.0);
    if (ref_rms < 0.0f) {
        float peak = 0.0f;
        for (int i = 0; i < an; i++) peak = fabsf(audio[i]) > peak ? fabsf(audio[i]) : peak;
        if (peak > 1e-6f) {
            const float k = 0.5f / peak;
            for (int i = 0; i < an; i++) audio[i] *= k;
        }
    } else if (ref_rms < 0.1f) {
        const float k = ref_rms / 0.1f;
        for (int i = 0; i < an; i++) audio[i] *= k;
    }
    if (an > 0) {
        const int fade = (int)(0.1 * (double)O_RATE), pad = (int)(0.1 * (double)O_RATE);
        const int k = fade < an / 2 ? fade : an / 2;
        if (k > 0) {
            const int denom = k - 1 > 1 ? k - 1 : 1;
            for (int i = 0; i < k; i++) audio[i] *= (float)i / (float)denom;
            for (int i = 0; i < k; i++) audio[an - k + i] *= 1.0f - (float)i / (float)denom;
        }
        float *pd = calloc((size_t)an + 2 * (size_t)pad, sizeof(float));
        memcpy(pd + pad, audio, sizeof(float) * (size_t)an);
        free(audio), audio = pd, an += 2 * pad;
    }
    out->pcm = audio, out->n = an, out->rate = O_RATE;
    if (getenv("AG_SPEAK_TIMES"))
        fprintf(stderr, "AG_SPEAK_TIMES whole %.1f ms: %d frames estimated in %d chunk(s) (%.2f s of speech), voice prompt %d, language model %.1f, mask-predict on the host %.1f, codec %.1f\n",
                now_ms() - t0, T_total, nch, an / (double)O_RATE, ref_T, t_lm, t_host, t_codec);
    return 0;
}

static char *all_voices(const char *path, const char *companions) {
    char *made = o_voices_made(path, companions);
    size_t len = 2 + (made ? strlen(made) : 0);
    for (int i = 0; O_VOICES[i]; i++) len += strlen(O_VOICES[i]) + 1;
    char *s = calloc(len, 1);
    for (int i = 0; O_VOICES[i]; i++) {
        if (i) strcat(s, ",");
        strcat(s, O_VOICES[i]);
    }
    if (made && *made) strcat(s, ","), strcat(s, made);
    free(made);
    return s;
}

static char *o_voices(const void *p) {
    const omni_t *o = p;
    return all_voices(o->path, o->companions);
}

static char *o_voices_in(const char *path, const char *companions) { return all_voices(path, companions); }

static const char *o_voice_language(const void *p, const char *voice) {
    (void)p, (void)voice;
    return "auto";
}

const ag_speak_family ag_speak_omnivoice = {"omnivoice", is_omnivoice, o_open, NULL, o_speak_text, o_voices, o_voices_in, o_voice_language, o_card_bytes, o_close,
                                              O_TEST_TEXT, o_make_voice, o_unmake_voice, o_voices_made, o_language_ok,
                                              "646 languages, Romanian, German, French, Spanish, Italian, Portuguese, Russian, Chinese "
                                              "and Japanese among them; name it in language", "*", o_fit_voice,
                                              o_voice_export, o_voice_import};
