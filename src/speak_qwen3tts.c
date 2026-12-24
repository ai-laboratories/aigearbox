#define _GNU_SOURCE
#include <dirent.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "card_ram.h"
#include "model_internal.h"
#include "speak_internal.h"

#define Q_MAX_LAYERS 64
#define Q_GROUPS 16
#define Q_KV_MAX 4096
#define Q_RATE 24000
#define Q_HOP 1920
#define Q_CHUNK 300
#define Q_LEFT 144
#define Q_MAX_NODES 16384
#define Q_MAX_NEW 2048
#define Q_TEMP 0.9f
#define Q_TOP_K 50
#define Q_TOP_P 1.0f
#define Q_REP 1.05f
#define Q_SUB_TEMP 0.9f
#define Q_SUB_TOP_K 50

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
    struct ggml_tensor *attn_norm, *q, *k, *v, *o, *q_norm, *k_norm, *ffn_norm, *gate, *up, *down;
} qlayer_t;

typedef struct {
    struct ggml_tensor *attn_norm, *q, *k, *v, *o, *attn_scale, *ffn_norm, *gate, *up, *down, *ffn_scale;
} clayer_t;

typedef struct {
    struct ggml_tensor *a, *inv_b;
} snake_t;

typedef struct {
    snake_t act1, act2;
    struct ggml_tensor *c1w, *c1b, *c2w, *c2b;
    int dil;
} resunit_t;

typedef struct {
    snake_t snake;
    struct ggml_tensor *tcw, *tcb;
    int stride, kernel, out_ch;
    resunit_t ru[3];
} dacblock_t;

typedef struct qtts {
    int hidden, n_layers, n_head, n_kv, hd, vocab;
    float eps, theta;
    int p_hidden, p_layers, p_head, p_kv, p_hd, p_vocab;
    float p_eps, p_theta;
    int c_pad, c_bos, c_eos, c_think, c_nothink, c_think_bos, c_think_eos;
    int t_pad, t_bos, t_eos;
    int n_lang, n_spk;
    char **lang_name, **spk_name, **spk_dialect;
    int *lang_id, *spk_id;
    int c_layers, c_heads, c_hd, c_window, latent;
    float c_eps, c_theta;
    ag_model *tm;
    struct ggml_context *tmeta;
    void *cemb;
    enum ggml_type cemb_type;
    size_t cemb_row;
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    struct ggml_context *wctx, *cctx;
    ggml_backend_buffer_t wbuf, cbuf;
    qlayer_t L[Q_MAX_LAYERS], P[Q_MAX_LAYERS];
    struct ggml_tensor *t_norm, *t_head, *t_cemb, *t_temb, *fc1w, *fc1b, *fc2w, *fc2b;
    struct ggml_tensor *p_norm, *p_mtp_w, *p_mtp_b, *p_emb[Q_GROUPS], *p_lm[Q_GROUPS];
    struct ggml_tensor *vq_first_proj, *vq_rest_proj, *vq_cb[Q_GROUPS];
    struct ggml_tensor *pre_conv_w, *pre_conv_b, *tr_in_w, *tr_in_b, *tr_norm, *tr_out_w, *tr_out_b;
    clayer_t C[Q_MAX_LAYERS];
    struct ggml_tensor *up_tcw[2], *up_tcb[2], *cn_dw_w[2], *cn_dw_b[2], *cn_norm_w[2], *cn_norm_b[2], *cn_pw1_w[2], *cn_pw1_b[2], *cn_pw2_w[2],
        *cn_pw2_b[2], *cn_gamma[2];
    struct ggml_tensor *dac_pre_w, *dac_pre_b, *dac_post_w, *dac_post_b;
    snake_t dac_snake_post;
    dacblock_t dac[4];
    struct ggml_context *sctx;
    ggml_backend_buffer_t sbuf;
    struct ggml_tensor *tk[Q_MAX_LAYERS], *tv[Q_MAX_LAYERS], *pk[Q_MAX_LAYERS], *pv[Q_MAX_LAYERS];
    struct ggml_tensor *bridge, *s_state, *s_codes;
    struct ggml_context *pgctx;
    ggml_gallocr_t pgal;
    struct ggml_cgraph *pgf;
    struct {
        struct ggml_context *ctx;
        ggml_gallocr_t gal;
        struct ggml_cgraph *gf;
        struct ggml_tensor *ids, *overlay, *pos, *rows, *mask, *logits;
    } dg[Q_KV_MAX / 256];
    float *tts_bos, *tts_eos, *tts_pad, *codec_pad_e, *codec_bos_e;
} qtts_t;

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

static int is_qwen3tts(const char *path) {
    char a[64];
    return head_arch(path, a, sizeof(a)) == 0 && !strcmp(a, "qwen3-tts");
}

static int find_codec(const char *path, const char *companions, char *out, size_t n) {
    char dirs[2][4096];
    snprintf(dirs[0], sizeof(dirs[0]), "%s", companions && *companions ? companions : "");
    snprintf(dirs[1], sizeof(dirs[1]), "%s", path);
    char *slash = strrchr(dirs[1], '/');
    if (slash) *slash = 0;
    else snprintf(dirs[1], sizeof(dirs[1]), ".");
    for (int d = 0; d < 2; d++) {
        if (!dirs[d][0]) continue;
        DIR *dp = opendir(dirs[d]);
        if (!dp) continue;
        struct dirent *e;
        while ((e = readdir(dp))) {
            const size_t l = strlen(e->d_name);
            if (l < 5 || strcmp(e->d_name + l - 5, ".gguf")) continue;
            char p[4096 + 256 + 2], a[64];
            snprintf(p, sizeof(p), "%.4095s/%.255s", dirs[d], e->d_name);
            if (head_arch(p, a, sizeof(a)) == 0 && !strcmp(a, "qwen3-tts-tokenizer")) {
                snprintf(out, n, "%s", p);
                closedir(dp);
                return 0;
            }
        }
        closedir(dp);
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
    case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, id);
    case GGUF_TYPE_UINT8: return gguf_get_val_u8(g, id);
    default: return dflt;
    }
}

static double kv_float(const struct gguf_context *g, const char *key, double dflt) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return dflt;
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(g, id);
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT64) return gguf_get_val_f64(g, id);
    return (double)kv_int(g, key, (long long)dflt);
}

static int kv_names(const struct gguf_context *g, const char *names, const char *ids, char ***out_names, int **out_ids) {
    const int64_t kn = gguf_find_key(g, names), ki = gguf_find_key(g, ids);
    *out_names = NULL, *out_ids = NULL;
    if (kn < 0 || ki < 0) return 0;
    const int n = (int)gguf_get_arr_n(g, kn);
    if (n != (int)gguf_get_arr_n(g, ki) || (gguf_get_arr_type(g, ki) != GGUF_TYPE_UINT32 && gguf_get_arr_type(g, ki) != GGUF_TYPE_INT32)) return -1;
    *out_names = calloc((size_t)n + 1, sizeof(char *));
    *out_ids = calloc((size_t)n + 1, sizeof(int));
    const uint32_t *d = gguf_get_arr_data(g, ki);
    for (int i = 0; i < n; i++) (*out_names)[i] = strdup(gguf_get_arr_str(g, kn, i)), (*out_ids)[i] = (int)d[i];
    return n;
}

static void q_close(void *p);

static struct ggml_tensor *wneed(struct ggml_context *ctx, const char *name, int *bad) {
    struct ggml_tensor *t = ggml_get_tensor(ctx, name);
    if (!t && !*bad) fprintf(stderr, "aigearbox: the Qwen3 TTS talker lacks %s\n", name);
    if (!t) *bad = 1;
    return t;
}

enum { AS_IS, AS_F16, AS_CTW, AS_SNAKE_A, AS_SNAKE_INVB, AS_PROJ1 };
typedef struct {
    struct ggml_tensor *t;
    int64_t src;
    int how;
} cload_t;

static float src_at(const void *raw, enum ggml_type t, size_t i) {
    if (t == GGML_TYPE_F32) return ((const float *)raw)[i];
    if (t == GGML_TYPE_F16) return ggml_fp16_to_fp32(((const ggml_fp16_t *)raw)[i]);
    return ggml_bf16_to_fp32(((const ggml_bf16_t *)raw)[i]);
}

static struct ggml_tensor *cmake(qtts_t *q, struct gguf_context *g, struct ggml_context *meta, cload_t *list, int *n, const char *name, int how, int *bad) {
    const int64_t i = gguf_find_tensor(g, name);
    struct ggml_tensor *s = ggml_get_tensor(meta, name);
    if (i < 0 || !s) {
        if (!*bad) fprintf(stderr, "aigearbox: the Qwen3 TTS codec lacks %s\n", name);
        *bad = 1;
        return NULL;
    }
    struct ggml_tensor *t;
    if (how == AS_IS) t = ggml_dup_tensor(q->cctx, s);
    else if (how == AS_F16) {
        if (s->type != GGML_TYPE_F16 && s->type != GGML_TYPE_F32 && s->type != GGML_TYPE_BF16) { *bad = 1; return NULL; }
        t = ggml_new_tensor(q->cctx, GGML_TYPE_F16, ggml_n_dims(s), s->ne);
    } else if (how == AS_CTW) t = ggml_new_tensor_2d(q->cctx, GGML_TYPE_F32, s->ne[2], s->ne[0] * s->ne[1]);
    else if (how == AS_SNAKE_A || how == AS_SNAKE_INVB) {
        if (s->type != GGML_TYPE_F32) { *bad = 1; return NULL; }
        t = ggml_new_tensor_2d(q->cctx, GGML_TYPE_F32, 1, s->ne[0]);
    } else t = ggml_new_tensor_2d(q->cctx, s->type, s->ne[1], s->ne[2]);
    if ((how == AS_CTW) && s->type != GGML_TYPE_F32 && s->type != GGML_TYPE_F16 && s->type != GGML_TYPE_BF16) { *bad = 1; return NULL; }
    list[(*n)++] = (cload_t){t, i, how};
    return t;
}

static void *q_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    qtts_t *q = calloc(1, sizeof(*q));
    struct ggml_context *cmeta = NULL;
    struct gguf_context *cg = NULL;
    cload_t *cl = NULL;
    FILE *f = NULL;
    char nm[192], codec[4096 + 256 + 2];
    struct gguf_init_params gp = {true, &q->tmeta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); free(q); return NULL; }
    q->tm = calloc(1, sizeof(*q->tm));
    q->tm->gguf = g;
    q->tm->vocab_pre = "qwen2";
    if (ag_vocab_load(q->tm, why, why_len) != 0) goto fail;
    {
        const char *mt = gguf_find_key(g, "qwen3-tts.model_type") >= 0 ? gguf_get_val_str(g, gguf_find_key(g, "qwen3-tts.model_type")) : "";
        if (strcmp(mt, "custom_voice")) {
            say(why, why_len, "%s is Qwen3 TTS's %s; AIGearbox speaks its CustomVoice models (named voices) so far", path, *mt ? mt : "(unknown)");
            goto fail;
        }
    }
    q->hidden = (int)kv_int(g, "qwen3-tts.talker.embedding_length", 0), q->n_layers = (int)kv_int(g, "qwen3-tts.talker.block_count", 0);
    q->n_head = (int)kv_int(g, "qwen3-tts.talker.attention.head_count", 0), q->n_kv = (int)kv_int(g, "qwen3-tts.talker.attention.head_count_kv", 0);
    q->hd = (int)kv_int(g, "qwen3-tts.talker.attention.key_length", 0), q->vocab = (int)kv_int(g, "qwen3-tts.talker.vocab_size", 0);
    q->eps = (float)kv_float(g, "qwen3-tts.talker.attention.layer_norm_rms_epsilon", 1e-6), q->theta = (float)kv_float(g, "qwen3-tts.talker.rope.freq_base", 1e6);
    q->p_hidden = (int)kv_int(g, "qwen3-tts.code_pred.embedding_length", 0), q->p_layers = (int)kv_int(g, "qwen3-tts.code_pred.block_count", 0);
    q->p_head = (int)kv_int(g, "qwen3-tts.code_pred.attention.head_count", 0), q->p_kv = (int)kv_int(g, "qwen3-tts.code_pred.attention.head_count_kv", 0);
    q->p_hd = (int)kv_int(g, "qwen3-tts.code_pred.attention.key_length", 0), q->p_vocab = (int)kv_int(g, "qwen3-tts.code_pred.vocab_size", 0);
    q->p_eps = (float)kv_float(g, "qwen3-tts.code_pred.attention.layer_norm_rms_epsilon", 1e-6), q->p_theta = (float)kv_float(g, "qwen3-tts.code_pred.rope.freq_base", 1e6);
    if (kv_int(g, "qwen3-tts.num_code_groups", 0) != Q_GROUPS || q->n_layers <= 0 || q->n_layers > Q_MAX_LAYERS || q->p_layers <= 0 || q->p_layers > Q_MAX_LAYERS ||
        q->hidden <= 0 || q->hd <= 0 || q->p_hd <= 0 || q->vocab <= 1024 || q->p_vocab <= Q_SUB_TOP_K) {
        say(why, why_len, "%s is a Qwen3 TTS of a shape AIGearbox does not speak with", path);
        goto fail;
    }
    {
        static const char *const ck[7] = {"pad_id", "bos_id", "eos_id", "think_id", "nothink_id", "think_bos_id", "think_eos_id"};
        int *const cv[7] = {&q->c_pad, &q->c_bos, &q->c_eos, &q->c_think, &q->c_nothink, &q->c_think_bos, &q->c_think_eos};
        for (int i = 0; i < 7; i++) {
            snprintf(nm, sizeof(nm), "qwen3-tts.codec.%s", ck[i]);
            if ((*cv[i] = (int)kv_int(g, nm, -1)) < 0) { say(why, why_len, "%s lacks %s", path, nm); goto fail; }
        }
        static const char *const tk[3] = {"tts_pad_id", "tts_bos_id", "tts_eos_id"};
        int *const tv[3] = {&q->t_pad, &q->t_bos, &q->t_eos};
        for (int i = 0; i < 3; i++) {
            snprintf(nm, sizeof(nm), "qwen3-tts.text.%s", tk[i]);
            if ((*tv[i] = (int)kv_int(g, nm, -1)) < 0) { say(why, why_len, "%s lacks %s", path, nm); goto fail; }
        }
    }
    q->n_lang = kv_names(g, "qwen3-tts.codec.language_names", "qwen3-tts.codec.language_ids", &q->lang_name, &q->lang_id);
    q->n_spk = kv_names(g, "qwen3-tts.codec.speaker_names", "qwen3-tts.codec.speaker_ids", &q->spk_name, &q->spk_id);
    {
        const int64_t kd = gguf_find_key(g, "qwen3-tts.codec.speaker_dialects");
        if (q->n_spk <= 0 || q->n_lang < 0 || kd < 0 || (int)gguf_get_arr_n(g, kd) != q->n_spk) { say(why, why_len, "%s names no voices", path); goto fail; }
        q->spk_dialect = calloc((size_t)q->n_spk + 1, sizeof(char *));
        for (int i = 0; i < q->n_spk; i++) q->spk_dialect[i] = strdup(gguf_get_arr_str(g, kd, i));
    }
    {
        const int64_t n = gguf_get_n_tensors(g);
        struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(n + 1), NULL, true};
        q->wctx = ggml_init(ip);
        for (int64_t i = 0; i < n; i++) {
            const char *name = gguf_get_tensor_name(g, i);
            struct ggml_tensor *t = ggml_dup_tensor(q->wctx, ggml_get_tensor(q->tmeta, name));
            ggml_set_name(t, name);
        }
    }
    int bad = 0;
#define W(field, name) ((field) = wneed(q->wctx, name, &bad))
    W(q->t_norm, "talker.output_norm.weight"), W(q->t_head, "talker.codec_head.weight"), W(q->t_cemb, "talker.codec_embd.weight");
    W(q->t_temb, "talker.text_embd.weight"), W(q->fc1w, "talker.text_proj.fc1.weight"), W(q->fc1b, "talker.text_proj.fc1.bias");
    W(q->fc2w, "talker.text_proj.fc2.weight"), W(q->fc2b, "talker.text_proj.fc2.bias"), W(q->p_norm, "code_pred.output_norm.weight");
    q->p_mtp_w = ggml_get_tensor(q->wctx, "code_pred.mtp_proj.weight"), q->p_mtp_b = ggml_get_tensor(q->wctx, "code_pred.mtp_proj.bias");
    for (int pass = 0; pass < 2; pass++) {
        const char *pre = pass ? "code_pred" : "talker";
        qlayer_t *Ls = pass ? q->P : q->L;
        for (int l = 0; l < (pass ? q->p_layers : q->n_layers); l++) {
            static const char *const sfx[11] = {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"};
            struct ggml_tensor **dst[11] = {&Ls[l].attn_norm, &Ls[l].q, &Ls[l].k, &Ls[l].v, &Ls[l].o, &Ls[l].q_norm, &Ls[l].k_norm, &Ls[l].ffn_norm, &Ls[l].gate, &Ls[l].up, &Ls[l].down};
            for (int k = 0; k < 11; k++) {
                snprintf(nm, sizeof(nm), "%s.blk.%d.%s.weight", pre, l, sfx[k]);
                W(*dst[k], nm);
            }
        }
    }
    for (int gi = 0; gi < Q_GROUPS - 1; gi++) {
        snprintf(nm, sizeof(nm), "code_pred.codec_embd.%d.weight", gi), W(q->p_emb[gi], nm);
        snprintf(nm, sizeof(nm), "code_pred.lm_head.%d.weight", gi), W(q->p_lm[gi], nm);
    }
#undef W
    if (bad) { say(why, why_len, "%s lacks a tensor Qwen3 TTS's talker needs", path); goto fail; }
    if (q->t_cemb->ne[0] != q->hidden || q->t_cemb->ne[1] != q->vocab || q->p_emb[0]->ne[0] != q->hidden || q->p_lm[0]->ne[1] != q->p_vocab) {
        say(why, why_len, "%s's tensors are not the shapes its settings say", path);
        goto fail;
    }
    if (find_codec(path, companions, codec, sizeof(codec)) != 0) {
        say(why, why_len, "no Qwen3 TTS codec (a qwen-tokenizer-12hz GGUF) beside %s", path);
        goto fail;
    }
    {
        struct gguf_init_params cp = {true, &cmeta};
        cg = gguf_init_from_file(codec, cp);
        if (!cg) { say(why, why_len, "%s is not a GGUF file ggml can read", codec); goto fail; }
        q->c_layers = (int)kv_int(cg, "qwen3-tts-tokenizer.decoder.num_hidden_layers", 0), q->c_heads = (int)kv_int(cg, "qwen3-tts-tokenizer.decoder.num_attention_heads", 0);
        q->c_hd = (int)kv_int(cg, "qwen3-tts-tokenizer.decoder.head_dim", 0), q->c_window = (int)kv_int(cg, "qwen3-tts-tokenizer.decoder.sliding_window", 0);
        q->latent = (int)kv_int(cg, "qwen3-tts-tokenizer.decoder.latent_dim", 0);
        q->c_eps = (float)kv_float(cg, "qwen3-tts-tokenizer.decoder.rms_norm_eps", 1e-5), q->c_theta = (float)kv_float(cg, "qwen3-tts-tokenizer.decoder.rope_theta", 1e4);
        if (q->c_layers <= 0 || q->c_layers > Q_MAX_LAYERS || q->c_heads <= 0 || q->c_hd <= 0 || q->c_window <= 0 || q->latent <= 0 ||
            kv_int(cg, "qwen3-tts-tokenizer.decoder.num_quantizers", 0) != Q_GROUPS || kv_int(cg, "qwen3-tts-tokenizer.decoder.num_semantic_quantizers", 0) != 1 ||
            kv_int(cg, "qwen3-tts-tokenizer.decode_upsample_rate", 0) != Q_HOP) {
            say(why, why_len, "%s is a Qwen3 TTS codec of a shape AIGearbox does not decode", codec);
            goto fail;
        }
        cl = calloc(1024, sizeof(cload_t));
        int nl = 0;
        struct ggml_init_params ip = {ggml_tensor_overhead() * 1024, NULL, true};
        q->cctx = ggml_init(ip);
#define CM(name, how) cmake(q, cg, cmeta, cl, &nl, name, how, &bad)
        q->vq_first_proj = CM("tok_dec.vq_first.output_proj.weight", AS_PROJ1), q->vq_rest_proj = CM("tok_dec.vq_rest.output_proj.weight", AS_PROJ1);
        q->vq_cb[0] = CM("tok_dec.vq_first.0.codebook", AS_IS);
        for (int k = 0; k < Q_GROUPS - 1; k++) snprintf(nm, sizeof(nm), "tok_dec.vq_rest.%d.codebook", k), q->vq_cb[k + 1] = CM(nm, AS_IS);
        q->pre_conv_w = CM("tok_dec.pre_conv.weight", AS_F16), q->pre_conv_b = CM("tok_dec.pre_conv.bias", AS_IS);
        q->tr_in_w = CM("tok_dec.pre_tfm.input_proj.weight", AS_IS), q->tr_in_b = CM("tok_dec.pre_tfm.input_proj.bias", AS_IS);
        q->tr_norm = CM("tok_dec.pre_tfm.norm.weight", AS_IS), q->tr_out_w = CM("tok_dec.pre_tfm.output_proj.weight", AS_IS);
        q->tr_out_b = CM("tok_dec.pre_tfm.output_proj.bias", AS_IS);
        for (int l = 0; l < q->c_layers; l++) {
            static const char *const sfx[11] = {"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_scale",
                                                "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_scale"};
            struct ggml_tensor **dst[11] = {&q->C[l].attn_norm, &q->C[l].q, &q->C[l].k, &q->C[l].v, &q->C[l].o, &q->C[l].attn_scale,
                                            &q->C[l].ffn_norm, &q->C[l].gate, &q->C[l].up, &q->C[l].down, &q->C[l].ffn_scale};
            for (int k = 0; k < 11; k++) snprintf(nm, sizeof(nm), "tok_dec.pre_tfm.blk.%d.%s", l, sfx[k]), *dst[k] = CM(nm, AS_IS);
        }
        for (int i = 0; i < 2; i++) {
#define UP(field, sfx, how) (snprintf(nm, sizeof(nm), "tok_dec.upsample.%d.%s", i, sfx), field = CM(nm, how))
            UP(q->up_tcw[i], "conv.weight", AS_CTW), UP(q->up_tcb[i], "conv.bias", AS_IS), UP(q->cn_dw_w[i], "dwconv.weight", AS_F16);
            UP(q->cn_dw_b[i], "dwconv.bias", AS_IS), UP(q->cn_norm_w[i], "norm.weight", AS_IS), UP(q->cn_norm_b[i], "norm.bias", AS_IS);
            UP(q->cn_pw1_w[i], "pwconv1.weight", AS_IS), UP(q->cn_pw1_b[i], "pwconv1.bias", AS_IS), UP(q->cn_pw2_w[i], "pwconv2.weight", AS_IS);
            UP(q->cn_pw2_b[i], "pwconv2.bias", AS_IS), UP(q->cn_gamma[i], "gamma", AS_IS);
#undef UP
        }
        q->dac_pre_w = CM("tok_dec.dec.0.conv.weight", AS_F16), q->dac_pre_b = CM("tok_dec.dec.0.conv.bias", AS_IS);
        static const int strides[4] = {8, 5, 4, 3}, chs[5] = {1536, 768, 384, 192, 96}, dils[3] = {1, 3, 9};
        for (int i = 0; i < 4; i++) {
            dacblock_t *b = &q->dac[i];
            b->stride = strides[i], b->kernel = 2 * strides[i], b->out_ch = chs[i + 1];
            snprintf(nm, sizeof(nm), "tok_dec.dec.%d.snake.alpha", i + 1), b->snake.a = CM(nm, AS_SNAKE_A);
            snprintf(nm, sizeof(nm), "tok_dec.dec.%d.snake.beta", i + 1), b->snake.inv_b = CM(nm, AS_SNAKE_INVB);
            snprintf(nm, sizeof(nm), "tok_dec.dec.%d.conv_t.weight", i + 1), b->tcw = CM(nm, AS_CTW);
            snprintf(nm, sizeof(nm), "tok_dec.dec.%d.conv_t.bias", i + 1), b->tcb = CM(nm, AS_IS);
            for (int r = 0; r < 3; r++) {
                resunit_t *u = &b->ru[r];
                u->dil = dils[r];
#define RU(field, sfx, how) (snprintf(nm, sizeof(nm), "tok_dec.dec.%d.res.%d.%s", i + 1, r, sfx), field = CM(nm, how))
                RU(u->act1.a, "act1.alpha", AS_SNAKE_A), RU(u->act1.inv_b, "act1.beta", AS_SNAKE_INVB), RU(u->c1w, "conv1.weight", AS_F16);
                RU(u->c1b, "conv1.bias", AS_IS), RU(u->act2.a, "act2.alpha", AS_SNAKE_A), RU(u->act2.inv_b, "act2.beta", AS_SNAKE_INVB);
                RU(u->c2w, "conv2.weight", AS_F16), RU(u->c2b, "conv2.bias", AS_IS);
#undef RU
            }
        }
        q->dac_snake_post.a = CM("tok_dec.dec.5.snake.alpha", AS_SNAKE_A), q->dac_snake_post.inv_b = CM("tok_dec.dec.5.snake.beta", AS_SNAKE_INVB);
        q->dac_post_w = CM("tok_dec.dec.6.conv.weight", AS_F16), q->dac_post_b = CM("tok_dec.dec.6.conv.bias", AS_IS);
#undef CM
        if (bad) { say(why, why_len, "%s lacks a tensor Qwen3 TTS's codec needs", codec); goto fail; }
        cl[nl].t = NULL;
    }
    {
        ggml_backend_dev_t dev = ag_card_dev(card);
        if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
        q->card = ggml_backend_dev_init(dev, NULL);
        q->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        if (!q->card || !q->cpu) { say(why, why_len, "the card could not be started"); goto fail; }
    }
    q->cbuf = ag_alloc_weights(q->cctx, q->card);
    q->wbuf = q->cbuf ? ag_alloc_weights(q->wctx, q->card) : NULL;
    if (!q->wbuf || !q->cbuf) { say(why, why_len, "the card has no room for Qwen3 TTS (%s)", path); goto fail; }
    ggml_backend_buffer_set_usage(q->wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(q->cbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        f = fopen(path, "rb");
        if (!f) { say(why, why_len, "%s could not be opened", path); goto fail; }
        const size_t base = gguf_get_data_offset(g);
        size_t cap = 0;
        char *buf = NULL;
        for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
            struct ggml_tensor *t = ggml_get_tensor(q->wctx, gguf_get_tensor_name(g, i));
            const size_t nb = ggml_nbytes(t);
            if (nb > cap) { free(buf); cap = nb; buf = malloc(cap); }
            if (!buf || fseeko(f, (off_t)(base + gguf_get_tensor_offset(g, i)), SEEK_SET) != 0 || fread(buf, 1, nb, f) != nb) { free(buf); say(why, why_len, "%s is cut short", path); goto fail; }
            ggml_backend_tensor_set(t, buf, 0, nb);
            if (t == q->t_cemb) {
                q->cemb = malloc(nb), memcpy(q->cemb, buf, nb);
                q->cemb_type = t->type, q->cemb_row = ggml_row_size(t->type, q->hidden);
            }
        }
        free(buf);
        fclose(f), f = NULL;
    }
    {
        f = fopen(codec, "rb");
        if (!f) { say(why, why_len, "%s could not be opened", codec); goto fail; }
        const size_t base = gguf_get_data_offset(cg);
        for (int i = 0; cl[i].t; i++) {
            const cload_t *c = &cl[i];
            struct ggml_tensor *s = ggml_get_tensor(cmeta, gguf_get_tensor_name(cg, c->src));
            const size_t nb = ggml_nbytes(s);
            char *raw = malloc(nb);
            if (!raw || fseeko(f, (off_t)(base + gguf_get_tensor_offset(cg, c->src)), SEEK_SET) != 0 || fread(raw, 1, nb, f) != nb) { free(raw); say(why, why_len, "%s is cut short", codec); goto fail; }
            const size_t ne = (size_t)ggml_nelements(s);
            if (c->how == AS_IS || c->how == AS_PROJ1 || (c->how == AS_F16 && s->type == GGML_TYPE_F16)) ggml_backend_tensor_set(c->t, raw, 0, nb);
            else if (c->how == AS_F16) {
                float *w = malloc(sizeof(float) * ne);
                ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * ne);
                for (size_t k = 0; k < ne; k++) w[k] = src_at(raw, s->type, k);
                ggml_fp32_to_fp16_row(w, h, (int64_t)ne);
                ggml_backend_tensor_set(c->t, h, 0, sizeof(ggml_fp16_t) * ne);
                free(w), free(h);
            } else if (c->how == AS_CTW) {
                const int K = (int)s->ne[0], OC = (int)s->ne[1], IC = (int)s->ne[2];
                float *d = malloc(sizeof(float) * ne);
                for (int ic = 0; ic < IC; ic++)
                    for (int oc = 0; oc < OC; oc++)
                        for (int k = 0; k < K; k++) d[(size_t)(oc * K + k) * IC + ic] = src_at(raw, s->type, (size_t)ic * OC * K + (size_t)oc * K + k);
                ggml_backend_tensor_set(c->t, d, 0, sizeof(float) * ne);
                free(d);
            } else {
                float *d = malloc(sizeof(float) * ne);
                for (size_t k = 0; k < ne; k++) d[k] = c->how == AS_SNAKE_A ? expf(((const float *)raw)[k]) : 1.0f / (expf(((const float *)raw)[k]) + 1e-9f);
                ggml_backend_tensor_set(c->t, d, 0, sizeof(float) * ne);
                free(d);
            }
            free(raw);
        }
        fclose(f), f = NULL;
    }
    {
        struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(4 * Q_MAX_LAYERS + 8), NULL, true};
        q->sctx = ggml_init(ip);
        for (int l = 0; l < q->n_layers; l++)
            q->tk[l] = ggml_new_tensor_4d(q->sctx, GGML_TYPE_F32, q->hd, Q_KV_MAX, q->n_kv, 1), q->tv[l] = ggml_new_tensor_4d(q->sctx, GGML_TYPE_F32, q->hd, Q_KV_MAX, q->n_kv, 1);
        for (int l = 0; l < q->p_layers; l++)
            q->pk[l] = ggml_new_tensor_4d(q->sctx, GGML_TYPE_F32, q->p_hd, Q_GROUPS, q->p_kv, 1), q->pv[l] = ggml_new_tensor_4d(q->sctx, GGML_TYPE_F32, q->p_hd, Q_GROUPS, q->p_kv, 1);
        q->bridge = ggml_new_tensor_2d(q->sctx, GGML_TYPE_F32, q->hidden, 1);
        q->s_state = ggml_new_tensor_3d(q->sctx, GGML_TYPE_F32, 3, 1, Q_GROUPS - 1);
        q->s_codes = ggml_new_tensor_2d(q->sctx, GGML_TYPE_I32, 1, Q_GROUPS);
        q->sbuf = ggml_backend_alloc_ctx_tensors(q->sctx, q->card);
        if (!q->sbuf) { say(why, why_len, "the card has no room for Qwen3 TTS's caches"); goto fail; }
        ggml_backend_buffer_clear(q->sbuf, 0);
    }
    {
        ggml_backend_t backends[2] = {q->card, q->cpu};
        q->sched = ggml_backend_sched_new(backends, NULL, 2, Q_MAX_NODES, false, true);
    }
    gguf_free(cg), cg = NULL;
    ggml_free(cmeta), cmeta = NULL;
    free(cl), cl = NULL;
    return q;
fail:
    if (f) fclose(f);
    if (cg) gguf_free(cg);
    if (cmeta) ggml_free(cmeta);
    free(cl);
    q_close(q);
    return NULL;
}

static void graphs_free(qtts_t *q) {
    for (int i = 0; i < Q_KV_MAX / 256; i++) {
        if (q->dg[i].gal) ggml_gallocr_free(q->dg[i].gal);
        if (q->dg[i].ctx) ggml_free(q->dg[i].ctx);
        memset(&q->dg[i], 0, sizeof(q->dg[i]));
    }
    if (q->pgal) ggml_gallocr_free(q->pgal);
    if (q->pgctx) ggml_free(q->pgctx);
    q->pgal = NULL, q->pgctx = NULL, q->pgf = NULL;
}

static void q_close(void *p) {
    qtts_t *q = p;
    if (!q) return;
    graphs_free(q);
    if (q->sched) ggml_backend_sched_free(q->sched);
    if (q->sbuf) ggml_backend_buffer_free(q->sbuf);
    if (q->sctx) ggml_free(q->sctx);
    if (q->wbuf) ggml_backend_buffer_free(q->wbuf);
    if (q->cbuf) ggml_backend_buffer_free(q->cbuf);
    if (q->wctx) ggml_free(q->wctx);
    if (q->cctx) ggml_free(q->cctx);
    if (q->card) ggml_backend_free(q->card);
    if (q->cpu) ggml_backend_free(q->cpu);
    if (q->tm) {
        if (q->tm->vocab) ag_vocab_free(q->tm->vocab);
        if (q->tm->gguf) gguf_free(q->tm->gguf);
        free(q->tm);
    }
    if (q->tmeta) ggml_free(q->tmeta);
    for (int i = 0; q->lang_name && i < q->n_lang; i++) free(q->lang_name[i]);
    for (int i = 0; q->spk_name && i < q->n_spk; i++) free(q->spk_name[i]), free(q->spk_dialect ? q->spk_dialect[i] : NULL);
    free(q->lang_name), free(q->lang_id), free(q->spk_name), free(q->spk_id), free(q->spk_dialect), free(q->cemb);
    free(q->tts_bos), free(q->tts_eos), free(q->tts_pad), free(q->codec_pad_e), free(q->codec_bos_e);
    free(q);
}

static size_t q_card_bytes(const void *p) {
    const qtts_t *q = p;
    return ggml_backend_buffer_get_size(q->wbuf) + ggml_backend_buffer_get_size(q->cbuf) + ggml_backend_buffer_get_size(q->sbuf);
}

typedef struct {
    struct ggml_tensor *t[24];
    const void *d[24];
    size_t n[24];
    int k;
} qin_t;

static struct ggml_tensor *qinput(struct ggml_context *c, qin_t *in, enum ggml_type type, int nd, const int64_t *ne, const void *data, size_t n) {
    struct ggml_tensor *t = ggml_new_tensor(c, type, nd, ne);
    ggml_set_input(t);
    in->t[in->k] = t, in->d[in->k] = data, in->n[in->k] = n, in->k++;
    return t;
}

static int qrun(qtts_t *q, struct ggml_cgraph *gf, const qin_t *in) {
    ggml_backend_sched_reset(q->sched);
    if (!ggml_backend_sched_alloc_graph(q->sched, gf)) return -1;
    for (int i = 0; i < in->k; i++) ggml_backend_tensor_set(in->t[i], in->d[i], 0, in->n[i]);
    return ggml_backend_sched_graph_compute(q->sched, gf) == GGML_STATUS_SUCCESS ? 0 : -1;
}

static struct ggml_context *gctx_new(int nodes) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)nodes + ggml_graph_overhead_custom((size_t)nodes, false), NULL, true};
    return ggml_init(ip);
}

static int text_proj(qtts_t *q, const int32_t *ids, int n, float *dst) {
    if (n <= 0) return 0;
    struct ggml_context *c = gctx_new(64);
    qin_t in = {0};
    const int64_t ne[1] = {n};
    struct ggml_tensor *x = qinput(c, &in, GGML_TYPE_I32, 1, ne, ids, sizeof(int32_t) * (size_t)n);
    struct ggml_tensor *h = ggml_get_rows(c, q->t_temb, x);
    h = ggml_mul_mat(c, q->fc1w, h);
    ggml_prec_set_acc(h, GGML_PREC_F32);
    h = ggml_silu(c, ggml_add(c, h, q->fc1b));
    struct ggml_tensor *o = ggml_mul_mat(c, q->fc2w, h);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_add(c, o, q->fc2b);
    ggml_set_output(o);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 64, false);
    ggml_build_forward_expand(gf, o);
    const int rc = qrun(q, gf, &in);
    if (rc == 0) ggml_backend_tensor_get(o, dst, 0, sizeof(float) * (size_t)n * q->hidden);
    ggml_backend_sched_reset(q->sched);
    ggml_free(c);
    return rc;
}

static void cemb_row(const qtts_t *q, int id, float *dst) {
    const uint8_t *row = (const uint8_t *)q->cemb + (size_t)id * q->cemb_row;
    if (q->cemb_type == GGML_TYPE_F32) memcpy(dst, row, sizeof(float) * (size_t)q->hidden);
    else ggml_get_type_traits(q->cemb_type)->to_float(row, dst, q->hidden);
}

static void vadd(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static int prompt_cache(qtts_t *q) {
    if (q->tts_pad) return 0;
    const int H = q->hidden;
    float *proj = malloc(sizeof(float) * 3 * (size_t)H);
    const int32_t ids[3] = {q->t_bos, q->t_eos, q->t_pad};
    if (text_proj(q, ids, 3, proj) != 0) { free(proj); return -1; }
    q->tts_bos = malloc(sizeof(float) * (size_t)H), q->tts_eos = malloc(sizeof(float) * (size_t)H), q->tts_pad = malloc(sizeof(float) * (size_t)H);
    memcpy(q->tts_bos, proj, sizeof(float) * (size_t)H), memcpy(q->tts_eos, proj + H, sizeof(float) * (size_t)H), memcpy(q->tts_pad, proj + 2 * H, sizeof(float) * (size_t)H);
    free(proj);
    q->codec_pad_e = malloc(sizeof(float) * (size_t)H), q->codec_bos_e = malloc(sizeof(float) * (size_t)H);
    cemb_row(q, q->c_pad, q->codec_pad_e), cemb_row(q, q->c_bos, q->codec_bos_e);
    return 0;
}

static int lang_index(const qtts_t *q, const char *name) {
    for (int i = 0; i < q->n_lang; i++)
        if (!strcasecmp(q->lang_name[i], name)) return i;
    return -1;
}

static int spk_index(const qtts_t *q, const char *name) {
    for (int i = 0; i < q->n_spk; i++)
        if (!strcasecmp(q->spk_name[i], name)) return i;
    return -1;
}

static float *prompt_build(qtts_t *q, const char *text, const char *lang, int spk, int *T_ctx, int32_t **ids_out, int *n_ids, char *why, size_t why_len) {
    const int H = q->hidden;
    *T_ctx = 0, *ids_out = NULL, *n_ids = 0;
    if (prompt_cache(q) != 0) { say(why, why_len, "the prompt's fixed rows could not be worked out on the card"); return NULL; }
    const size_t tl = strlen(text);
    char *full = malloc(tl + 64);
    sprintf(full, "<|im_start|>assistant\n%s<|im_end|>\n<|im_start|>assistant\n", text);
    int cap = (int)(strlen(full) + 16);
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    int n = ag_vocab_tokenize(q->tm->vocab, full, strlen(full), 1, ids, cap);
    free(full);
    if (n < 8) { free(ids); say(why, why_len, "the text made too few tokens to speak"); return NULL; }
    const int N_text = n - 3 - 5;
    int language_id = -1;
    if (strcasecmp(lang, "auto")) {
        const int li = lang_index(q, lang);
        if (li < 0) { free(ids); say(why, why_len, "the language \"%s\" is not one this Qwen3 TTS speaks", lang); return NULL; }
        language_id = q->lang_id[li];
    }
    if (q->spk_dialect[spk][0] && (!strcasecmp(lang, "chinese") || !strcasecmp(lang, "auto"))) {
        const int di = lang_index(q, q->spk_dialect[spk]);
        if (di < 0) { free(ids); say(why, why_len, "the voice's dialect %s is not in its languages", q->spk_dialect[spk]); return NULL; }
        language_id = q->lang_id[di];
    }
    int left[8], nl = 0;
    if (language_id < 0) left[nl++] = q->c_nothink, left[nl++] = q->c_think_bos, left[nl++] = q->c_think_eos;
    else left[nl++] = q->c_think, left[nl++] = q->c_think_bos, left[nl++] = language_id, left[nl++] = q->c_think_eos;
    left[nl++] = q->spk_id[spk];
    left[nl++] = q->c_pad;
    const int T = 3 + nl + N_text + 2;
    float *rows = calloc((size_t)T * H, sizeof(float)), *ce = malloc(sizeof(float) * (size_t)H);
    int r = 0;
    if (text_proj(q, ids, 3, rows) != 0) goto bad;
    r = 3;
    for (int i = 0; i < nl; i++, r++) {
        float *row = rows + (size_t)r * H;
        memcpy(row, i == nl - 1 ? q->tts_bos : q->tts_pad, sizeof(float) * (size_t)H);
        cemb_row(q, left[i], ce);
        vadd(row, ce, H);
    }
    if (text_proj(q, ids + 3, N_text, rows + (size_t)r * H) != 0) goto bad;
    for (int i = 0; i < N_text; i++) vadd(rows + (size_t)(r + i) * H, q->codec_pad_e, H);
    r += N_text;
    memcpy(rows + (size_t)r * H, q->tts_eos, sizeof(float) * (size_t)H), vadd(rows + (size_t)r * H, q->codec_pad_e, H), r++;
    memcpy(rows + (size_t)r * H, q->tts_pad, sizeof(float) * (size_t)H), vadd(rows + (size_t)r * H, q->codec_bos_e, H), r++;
    free(ce);
    *T_ctx = T, *ids_out = ids, *n_ids = n;
    return rows;
bad:
    free(rows), free(ce), free(ids);
    say(why, why_len, "the text's projection failed on the card");
    return NULL;
}

static struct ggml_tensor *rms(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) { return ggml_mul(c, ggml_rms_norm(c, x, eps), w); }

static struct ggml_tensor *swiglu_ffn(struct ggml_context *c, const qlayer_t *L, struct ggml_tensor *x, float eps) {
    struct ggml_tensor *h = rms(c, x, L->ffn_norm, eps);
    struct ggml_tensor *gu = ggml_swiglu_split(c, ggml_mul_mat(c, L->gate, h), ggml_mul_mat(c, L->up, h));
    return ggml_add(c, x, ggml_mul_mat(c, L->down, gu));
}

static struct ggml_tensor *talker_layer(struct ggml_context *c, struct ggml_cgraph *gf, const qlayer_t *L, struct ggml_tensor *x, struct ggml_tensor *pos,
                                        struct ggml_tensor *mask, struct ggml_tensor *rows, struct ggml_tensor *k4, struct ggml_tensor *v4, int T, int n_kv_pad,
                                        int n_head, int n_kv, int hd, float eps, float theta) {
    struct ggml_tensor *h = rms(c, x, L->attn_norm, eps);
    struct ggml_tensor *qq = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, h), hd, n_head, T);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, h), hd, n_kv, T);
    struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->v, h), hd, n_kv, T);
    qq = rms(c, qq, L->q_norm, eps), k = rms(c, k, L->k_norm, eps);
    qq = ggml_rope_ext(c, qq, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    struct ggml_tensor *kc = ggml_view_3d(c, k4, hd, k4->ne[1], n_kv, k4->nb[1], k4->nb[2], 0), *vc = ggml_view_3d(c, v4, hd, v4->ne[1], n_kv, v4->nb[1], v4->nb[2], 0);
    ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)), rows));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3)), rows));
    struct ggml_tensor *kf = ggml_view_3d(c, kc, hd, n_kv_pad, n_kv, kc->nb[1], kc->nb[2], 0), *vf = ggml_view_3d(c, vc, hd, n_kv_pad, n_kv, vc->nb[1], vc->nb[2], 0);
    struct ggml_tensor *a = ggml_flash_attn_ext(c, ggml_permute(c, qq, 0, 2, 1, 3), kf, vf, mask, 1.0f / sqrtf((float)hd), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    x = ggml_add(c, x, ggml_mul_mat(c, L->o, ggml_reshape_2d(c, a, n_head * hd, T)));
    return swiglu_ffn(c, L, x, eps);
}

static struct ggml_tensor *talker_layer_step(struct ggml_context *c, struct ggml_cgraph *gf, const qlayer_t *L, struct ggml_tensor *x, struct ggml_tensor *pos,
                                             struct ggml_tensor *mask, struct ggml_tensor *rows, struct ggml_tensor *k4, struct ggml_tensor *v4, int n_kv_pad,
                                             int n_head, int n_kv, int hd, float eps, float theta) {
    struct ggml_tensor *h = rms(c, x, L->attn_norm, eps);
    struct ggml_tensor *qq = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, h), hd, n_head, 1);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, h), hd, n_kv, 1);
    struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->v, h), hd, n_kv, 1);
    qq = rms(c, qq, L->q_norm, eps), k = rms(c, k, L->k_norm, eps);
    qq = ggml_rope_ext(c, qq, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    struct ggml_tensor *ks = ggml_view_4d(c, k4, hd, k4->ne[1], n_kv, 1, k4->nb[1], k4->nb[2], k4->nb[3], 0);
    struct ggml_tensor *vs = ggml_view_4d(c, v4, hd, v4->ne[1], n_kv, 1, v4->nb[1], v4->nb[2], v4->nb[3], 0);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ks, ggml_reshape_4d(c, k, hd, 1, n_kv, 1), rows));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vs, ggml_reshape_4d(c, v, hd, 1, n_kv, 1), rows));
    struct ggml_tensor *kb = ggml_view_4d(c, k4, hd, n_kv_pad, n_kv, 1, k4->nb[1], k4->nb[2], k4->nb[3], 0);
    struct ggml_tensor *vb = ggml_view_4d(c, v4, hd, n_kv_pad, n_kv, 1, v4->nb[1], v4->nb[2], v4->nb[3], 0);
    struct ggml_tensor *a = ggml_flash_attn_ext(c, ggml_reshape_4d(c, qq, hd, 1, n_head, 1), kb, vb, mask, 1.0f / sqrtf((float)hd), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    x = ggml_add(c, x, ggml_mul_mat(c, L->o, ggml_reshape_2d(c, a, n_head * hd, 1)));
    return swiglu_ffn(c, L, x, eps);
}

static void fill_mask(ggml_fp16_t *m, int n_kv_pad, int T, int n_past) {
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int qi = 0; qi < T; qi++)
        for (int k = 0; k < n_kv_pad; k++) m[(size_t)qi * n_kv_pad + k] = k <= n_past + qi ? zero : ninf;
}

static double t_prefill, t_talker, t_pred, t_codec, t_host;
static int n_frames_made;

static int talker_prefill(qtts_t *q, const float *rows, int T, float *logits) {
    const int n_kv_pad = GGML_PAD(T, 256) < Q_KV_MAX ? GGML_PAD(T, 256) : Q_KV_MAX;
    const int nodes = 48 * q->n_layers + 256;
    struct ggml_context *c = gctx_new(nodes);
    qin_t in = {0};
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)T);
    int64_t *rw = malloc(sizeof(int64_t) * (size_t)T);
    ggml_fp16_t *mk = malloc(sizeof(ggml_fp16_t) * (size_t)T * n_kv_pad);
    for (int i = 0; i < T; i++) pos[i] = i, rw[i] = i;
    fill_mask(mk, n_kv_pad, T, 0);
    const int64_t ne_p[1] = {T}, ne_m[2] = {n_kv_pad, T}, ne_x[2] = {q->hidden, T};
    struct ggml_tensor *tpos = qinput(c, &in, GGML_TYPE_I32, 1, ne_p, pos, sizeof(int32_t) * (size_t)T);
    struct ggml_tensor *tmask = qinput(c, &in, GGML_TYPE_F16, 2, ne_m, mk, sizeof(ggml_fp16_t) * (size_t)T * n_kv_pad);
    struct ggml_tensor *trows = qinput(c, &in, GGML_TYPE_I64, 1, ne_p, rw, sizeof(int64_t) * (size_t)T);
    struct ggml_tensor *x = qinput(c, &in, GGML_TYPE_F32, 2, ne_x, rows, sizeof(float) * (size_t)T * q->hidden);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, nodes, false);
    struct ggml_tensor *h = x;
    for (int l = 0; l < q->n_layers; l++)
        h = talker_layer(c, gf, &q->L[l], h, tpos, tmask, trows, q->tk[l], q->tv[l], T, n_kv_pad, q->n_head, q->n_kv, q->hd, q->eps, q->theta);
    struct ggml_tensor *hf = rms(c, h, q->t_norm, q->eps);
    struct ggml_tensor *last = ggml_view_1d(c, hf, q->hidden, (size_t)(T - 1) * q->hidden * sizeof(float));
    struct ggml_tensor *bc = ggml_cpy(c, last, ggml_view_1d(c, q->bridge, q->hidden, 0));
    struct ggml_tensor *lg = ggml_mul_mat(c, q->t_head, hf);
    ggml_set_output(lg);
    ggml_build_forward_expand(gf, lg);
    ggml_build_forward_expand(gf, bc);
    const int rc = qrun(q, gf, &in);
    if (rc == 0) ggml_backend_tensor_get(lg, logits, (size_t)(T - 1) * q->vocab * sizeof(float), sizeof(float) * (size_t)q->vocab);
    ggml_backend_sched_reset(q->sched);
    ggml_free(c);
    free(pos), free(rw), free(mk);
    return rc;
}

static int talker_step_graph(qtts_t *q, int cls) {
    if (q->dg[cls].gf) return 0;
    const int n_kv_pad = (cls + 1) * 256 < Q_KV_MAX ? (cls + 1) * 256 : Q_KV_MAX;
    const int nodes = 48 * q->n_layers + 256 + 64;
    struct ggml_context *c = gctx_new(nodes);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), *mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, n_kv_pad, 1, 1, 1);
    struct ggml_tensor *rows = ggml_new_tensor_3d(c, GGML_TYPE_I64, 1, 1, 1), *ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, Q_GROUPS);
    struct ggml_tensor *ov = ggml_new_tensor_2d(c, GGML_TYPE_F32, q->hidden, 1);
    ggml_set_input(pos), ggml_set_input(mask), ggml_set_input(rows), ggml_set_input(ids), ggml_set_input(ov);
    struct ggml_tensor *x = ggml_get_rows(c, q->t_cemb, ggml_view_1d(c, ids, 1, 0));
    for (int g = 0; g < Q_GROUPS - 1; g++) x = ggml_add(c, x, ggml_get_rows(c, q->p_emb[g], ggml_view_1d(c, ids, 1, (size_t)(g + 1) * sizeof(int32_t))));
    x = ggml_add(c, x, ov);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, nodes, false);
    struct ggml_tensor *h = x;
    for (int l = 0; l < q->n_layers; l++)
        h = talker_layer_step(c, gf, &q->L[l], h, pos, mask, rows, q->tk[l], q->tv[l], n_kv_pad, q->n_head, q->n_kv, q->hd, q->eps, q->theta);
    struct ggml_tensor *hf = rms(c, h, q->t_norm, q->eps);
    struct ggml_tensor *bc = ggml_cpy(c, hf, ggml_view_2d(c, q->bridge, q->hidden, 1, q->bridge->nb[1], 0));
    struct ggml_tensor *lg = ggml_mul_mat(c, q->t_head, hf);
    ggml_set_output(lg);
    ggml_build_forward_expand(gf, lg);
    ggml_build_forward_expand(gf, bc);
    ggml_gallocr_t gal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(q->card));
    if (!gal || !ggml_gallocr_alloc_graph(gal, gf)) {
        if (gal) ggml_gallocr_free(gal);
        ggml_free(c);
        return -1;
    }
    q->dg[cls].ctx = c, q->dg[cls].gal = gal, q->dg[cls].gf = gf;
    q->dg[cls].ids = ids, q->dg[cls].overlay = ov, q->dg[cls].pos = pos, q->dg[cls].rows = rows, q->dg[cls].mask = mask, q->dg[cls].logits = lg;
    return 0;
}

static int talker_step(qtts_t *q, const int32_t *codes, const float *overlay, int n_past, float *logits) {
    if (n_past + 1 > Q_KV_MAX) return -1;
    const int n_kv_pad = GGML_PAD(n_past + 1, 256) < Q_KV_MAX ? GGML_PAD(n_past + 1, 256) : Q_KV_MAX;
    const int cls = (n_kv_pad + 255) / 256 - 1;
    if (talker_step_graph(q, cls) != 0) return -1;
    const int32_t p = n_past;
    const int64_t r = n_past;
    ggml_fp16_t *mk = malloc(sizeof(ggml_fp16_t) * (size_t)n_kv_pad);
    fill_mask(mk, n_kv_pad, 1, n_past);
    ggml_backend_tensor_set(q->dg[cls].ids, codes, 0, sizeof(int32_t) * Q_GROUPS);
    ggml_backend_tensor_set(q->dg[cls].overlay, overlay, 0, sizeof(float) * (size_t)q->hidden);
    ggml_backend_tensor_set(q->dg[cls].pos, &p, 0, sizeof(p));
    ggml_backend_tensor_set(q->dg[cls].rows, &r, 0, sizeof(r));
    ggml_backend_tensor_set(q->dg[cls].mask, mk, 0, sizeof(ggml_fp16_t) * (size_t)n_kv_pad);
    free(mk);
    if (ggml_backend_graph_compute(q->card, q->dg[cls].gf) != GGML_STATUS_SUCCESS) return -1;
    ggml_backend_tensor_get(q->dg[cls].logits, logits, 0, sizeof(float) * (size_t)q->vocab);
    return 0;
}

static struct ggml_tensor *pred_layer(struct ggml_context *c, struct ggml_cgraph *gf, const qtts_t *q, const qlayer_t *L, struct ggml_tensor *x, struct ggml_tensor *pos,
                                      struct ggml_tensor *mask, struct ggml_tensor *rows, struct ggml_tensor *k4, struct ggml_tensor *v4, int T) {
    const int hd = q->p_hd, nh = q->p_head, nk = q->p_kv;
    struct ggml_tensor *h = rms(c, x, L->attn_norm, q->p_eps);
    struct ggml_tensor *qq = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, h), hd, nh, T);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, h), hd, nk, T);
    struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->v, h), hd, nk, T);
    qq = rms(c, qq, L->q_norm, q->p_eps), k = rms(c, k, L->k_norm, q->p_eps);
    qq = ggml_rope_ext(c, qq, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, q->p_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, q->p_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    struct ggml_tensor *kp = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, k, hd, nk, T, 1), 0, 2, 1, 3));
    struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, v, hd, nk, T, 1), 0, 2, 1, 3));
    struct ggml_tensor *ks = ggml_view_4d(c, k4, hd, k4->ne[1], nk, 1, k4->nb[1], k4->nb[2], k4->nb[3], 0);
    struct ggml_tensor *vs = ggml_view_4d(c, v4, hd, v4->ne[1], nk, 1, v4->nb[1], v4->nb[2], v4->nb[3], 0);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ks, kp, rows));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vs, vp, rows));
    struct ggml_tensor *kf = ggml_view_4d(c, k4, hd, Q_GROUPS, nk, 1, k4->nb[1], k4->nb[2], k4->nb[3], 0);
    struct ggml_tensor *vf = ggml_view_4d(c, v4, hd, Q_GROUPS, nk, 1, v4->nb[1], v4->nb[2], v4->nb[3], 0);
    struct ggml_tensor *qp = ggml_permute(c, ggml_reshape_4d(c, qq, hd, nh, T, 1), 0, 2, 1, 3);
    struct ggml_tensor *a = ggml_flash_attn_ext(c, qp, kf, vf, mask, 1.0f / sqrtf((float)hd), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    x = ggml_add(c, x, ggml_mul_mat(c, L->o, ggml_reshape_2d(c, a, nh * hd, T)));
    return swiglu_ffn(c, L, x, q->p_eps);
}

static struct ggml_tensor *sample_tail(struct ggml_context *c, qtts_t *q, struct ggml_tensor *logits, int g) {
    const int64_t V = logits->ne[0];
    const size_t off = (size_t)g * q->s_state->nb[2];
    struct ggml_tensor *temp = ggml_view_2d(c, q->s_state, 1, 1, q->s_state->nb[1], off);
    struct ggml_tensor *u = ggml_view_2d(c, q->s_state, 1, 1, q->s_state->nb[1], off + q->s_state->nb[0]);
    struct ggml_tensor *cur = ggml_div(c, logits, temp);
    struct ggml_tensor *order = ggml_argsort(c, cur, GGML_SORT_ORDER_DESC);
    struct ggml_tensor *cur3 = ggml_reshape_3d(c, cur, 1, V, 1);
    struct ggml_tensor *cand_ids = ggml_cont(c, ggml_view_2d(c, order, Q_SUB_TOP_K, 1, order->nb[1], 0));
    struct ggml_tensor *cands = ggml_reshape_2d(c, ggml_get_rows(c, cur3, cand_ids), Q_SUB_TOP_K, 1);
    struct ggml_tensor *probs = ggml_soft_max(c, cands);
    struct ggml_tensor *cross = ggml_step(c, ggml_sub(c, ggml_cumsum(c, probs), u));
    struct ggml_tensor *rank = ggml_cast(c, ggml_scale_bias(c, ggml_sum_rows(c, cross), -1.0f, (float)Q_SUB_TOP_K), GGML_TYPE_I32);
    struct ggml_tensor *id = ggml_get_rows(c, ggml_reshape_3d(c, cand_ids, 1, Q_SUB_TOP_K, 1), rank);
    return ggml_cpy(c, ggml_reshape_1d(c, id, 1), ggml_view_1d(c, q->s_codes, 1, (size_t)(g + 1) * q->s_codes->nb[1]));
}

static int pred_graph(qtts_t *q) {
    if (q->pgf) return 0;
    const int nodes = (40 * q->p_layers + 64) * (Q_GROUPS - 1) + 256;
    struct ggml_context *c = gctx_new(nodes);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, nodes, false);
    struct ggml_tensor *pos_t[Q_GROUPS], *rows_t[Q_GROUPS], *mask_t[Q_GROUPS];
    for (int g = 0; g < Q_GROUPS - 1; g++) {
        const int T = g == 0 ? 2 : 1;
        struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T), *mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, Q_GROUPS, T, 1, 1);
        struct ggml_tensor *rows = ggml_new_tensor_3d(c, GGML_TYPE_I64, T, 1, 1);
        ggml_set_input(pos), ggml_set_output(pos), ggml_set_input(mask), ggml_set_output(mask), ggml_set_input(rows), ggml_set_output(rows);
        pos_t[g] = pos, rows_t[g] = rows, mask_t[g] = mask;
        struct ggml_tensor *ids = ggml_view_1d(c, q->s_codes, 1, (size_t)g * q->s_codes->nb[1]);
        struct ggml_tensor *x = ggml_get_rows(c, g == 0 ? q->t_cemb : q->p_emb[g - 1], ids);
        if (T == 2) {
            struct ggml_tensor *b3 = ggml_reshape_3d(c, ggml_view_2d(c, q->bridge, q->bridge->ne[0], 1, q->bridge->nb[1], 0), q->bridge->ne[0], 1, 1);
            x = ggml_reshape_2d(c, ggml_concat(c, b3, ggml_reshape_3d(c, x, x->ne[0], 1, 1), 1), q->hidden, 2);
        }
        struct ggml_tensor *h = x;
        if (q->p_mtp_w) {
            h = ggml_mul_mat(c, q->p_mtp_w, h);
            if (q->p_mtp_b) h = ggml_add(c, h, q->p_mtp_b);
        }
        for (int l = 0; l < q->p_layers; l++) h = pred_layer(c, gf, q, &q->P[l], h, pos, mask, rows, q->pk[l], q->pv[l], T);
        struct ggml_tensor *hf = rms(c, h, q->p_norm, q->p_eps);
        if (T > 1) hf = ggml_cont(c, ggml_view_2d(c, hf, hf->ne[0], 1, (size_t)T * hf->nb[1], (size_t)(T - 1) * hf->nb[1]));
        struct ggml_tensor *lg = ggml_mul_mat(c, q->p_lm[g], hf);
        ggml_set_output(lg);
        ggml_build_forward_expand(gf, lg);
        ggml_build_forward_expand(gf, sample_tail(c, q, lg, g));
    }
    ggml_gallocr_t gal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(q->card));
    if (!gal || !ggml_gallocr_alloc_graph(gal, gf)) {
        if (gal) ggml_gallocr_free(gal);
        ggml_free(c);
        return -1;
    }
    for (int g = 0; g < Q_GROUPS - 1; g++) {
        const int T = g == 0 ? 2 : 1, n_past = g == 0 ? 0 : g + 1;
        int32_t pos[2];
        int64_t rw[2];
        ggml_fp16_t mk[2 * Q_GROUPS];
        for (int t = 0; t < T; t++) pos[t] = n_past + t, rw[t] = n_past + t;
        fill_mask(mk, Q_GROUPS, T, n_past);
        ggml_backend_tensor_set(pos_t[g], pos, 0, sizeof(int32_t) * (size_t)T);
        ggml_backend_tensor_set(rows_t[g], rw, 0, sizeof(int64_t) * (size_t)T);
        ggml_backend_tensor_set(mask_t[g], mk, 0, sizeof(ggml_fp16_t) * (size_t)T * Q_GROUPS);
    }
    q->pgctx = c, q->pgal = gal, q->pgf = gf;
    return 0;
}

static void philox_round(uint32_t c[4], uint32_t k0, uint32_t k1) {
    const uint64_t p0 = (uint64_t)0xD2511F53u * c[0], p1 = (uint64_t)0xCD9E8D57u * c[2];
    const uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0, hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
    const uint32_t n0 = hi1 ^ c[1] ^ k0, n2 = hi0 ^ c[3] ^ k1;
    c[0] = n0, c[1] = lo1, c[2] = n2, c[3] = lo0;
}

static float philox_u(int64_t seed, int64_t subseq) {
    uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)((uint64_t)seed >> 32);
    const uint64_t s = (uint64_t)subseq;
    uint32_t c[4] = {0u, 0u, (uint32_t)s, (uint32_t)(s >> 32)};
    for (int r = 0; r < 10; r++) {
        philox_round(c, k0, k1);
        if (r < 9) k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
    }
    return ((float)c[0] + 0.5f) * 2.3283064365386963e-10f;
}

static float kth_largest(const float *x, int n, int k, float *heap) {
    int h = 0;
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        if (h < k) {
            int j = h++;
            while (j > 0 && heap[(j - 1) / 2] > v) heap[j] = heap[(j - 1) / 2], j = (j - 1) / 2;
            heap[j] = v;
        } else if (v > heap[0]) {
            int j = 0;
            for (;;) {
                const int l = 2 * j + 1, r = l + 1;
                int m = j;
                float mv = v;
                if (l < k && heap[l] < mv) m = l, mv = heap[l];
                if (r < k && heap[r] < mv) m = r;
                if (m == j) break;
                heap[j] = heap[m], j = m;
            }
            heap[j] = v;
        }
    }
    return heap[0];
}

static int sample_c0(float *lg, int V, const int32_t *hist, int nh, int64_t seed, int64_t subseq, float *scratch, unsigned char *seen) {
    memset(seen, 0, (size_t)V);
    for (int h = 0; h < nh; h++) {
        const int t = hist[h];
        if (t < 0 || t >= V || seen[t]) continue;
        seen[t] = 1;
        lg[t] = lg[t] < 0.0f ? lg[t] * Q_REP : lg[t] / Q_REP;
    }
    const float inv = 1.0f / Q_TEMP;
    for (int i = 0; i < V; i++) lg[i] *= inv;
    if (Q_TOP_K > 0 && Q_TOP_K < V) {
        const float th = kth_largest(lg, V, Q_TOP_K, scratch);
        for (int i = 0; i < V; i++)
            if (lg[i] < th) lg[i] = -INFINITY;
    }
    float mx = -INFINITY;
    for (int i = 0; i < V; i++)
        if (lg[i] > mx) mx = lg[i];
    float sum = 0.0f;
    for (int i = 0; i < V; i++) lg[i] = expf(lg[i] - mx), sum += lg[i];
    const float r = philox_u(seed, subseq) * sum;
    float acc = 0.0f;
    for (int i = 0; i < V; i++) {
        acc += lg[i];
        if (acc >= r) return i;
    }
    return V - 1;
}

static struct ggml_tensor *causal_conv(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b, struct ggml_tensor *x, int k, int d) {
    const int OC = (int)w->ne[2], pad = (k - 1) * d;
    struct ggml_tensor *y = pad > 0 ? ggml_pad_ext(c, x, pad, 0, 0, 0, 0, 0, 0, 0) : x;
    y = ggml_reshape_3d(c, y, y->ne[0], y->ne[1], 1);
    y = ggml_conv_1d(c, w, y, 1, 0, d);
    y = ggml_reshape_2d(c, y, y->ne[0], y->ne[1]);
    return b ? ggml_add(c, y, ggml_reshape_2d(c, b, 1, OC)) : y;
}

static struct ggml_tensor *causal_trans_conv(struct ggml_context *c, struct ggml_tensor *wp, struct ggml_tensor *b, struct ggml_tensor *x, int stride, int kernel, int oc) {
    const int T = (int)x->ne[0], trim = kernel - stride;
    struct ggml_tensor *col = ggml_mul_mat(c, wp, ggml_cont(c, ggml_transpose(c, x)));
    struct ggml_tensor *y = ggml_col2im_1d(c, ggml_reshape_2d(c, col, col->ne[0], T), stride, oc, 0);
    if (ggml_n_dims(x) > 2) y = ggml_reshape_3d(c, y, y->ne[0], oc, 1);
    if (trim > 0) y = ggml_view_3d(c, y, y->ne[0] - trim, y->ne[1], y->ne[2], y->nb[1], y->nb[2], 0);
    return b ? ggml_add(c, y, ggml_reshape_2d(c, b, 1, b->ne[0])) : y;
}

static struct ggml_tensor *snake(struct ggml_context *c, struct ggml_tensor *x, const snake_t *s) {
    struct ggml_tensor *t = ggml_mul(c, ggml_sqr(c, ggml_sin(c, ggml_mul(c, x, s->a))), s->inv_b);
    return ggml_add(c, x, t);
}

static struct ggml_tensor *codec_graph(qtts_t *q, struct ggml_context *c, struct ggml_tensor *codes, struct ggml_tensor *pos, struct ggml_tensor *mask, int T) {
    struct ggml_tensor *hs = NULL, *ha = NULL;
    for (int k = 0; k < Q_GROUPS; k++) {
        struct ggml_tensor *e = ggml_get_rows(c, q->vq_cb[k], ggml_view_1d(c, codes, T, (size_t)k * codes->nb[1]));
        if (k == 0) hs = e;
        else ha = ha ? ggml_add(c, ha, e) : e;
    }
    struct ggml_tensor *h = ggml_add(c, ggml_mul_mat(c, q->vq_first_proj, hs), ggml_mul_mat(c, q->vq_rest_proj, ha));
    h = ggml_cont(c, ggml_transpose(c, h));
    h = causal_conv(c, q->pre_conv_w, q->pre_conv_b, h, 3, 1);
    h = ggml_cont(c, ggml_transpose(c, h));
    h = ggml_add(c, ggml_mul_mat(c, q->tr_in_w, h), q->tr_in_b);
    const int nh = q->c_heads, hd = q->c_hd;
    for (int l = 0; l < q->c_layers; l++) {
        const clayer_t *L = &q->C[l];
        struct ggml_tensor *a = rms(c, h, L->attn_norm, q->c_eps);
        struct ggml_tensor *qq = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, a), hd, nh, T);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, a), hd, nh, T);
        struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->v, a), hd, nh, T);
        qq = ggml_rope_ext(c, qq, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, q->c_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, q->c_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        struct ggml_tensor *qp = ggml_cont(c, ggml_permute(c, qq, 0, 2, 1, 3)), *kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
        struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
        struct ggml_tensor *sc = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), mask, 1.0f / sqrtf((float)hd), 0.0f);
        struct ggml_tensor *at = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, vp, sc), 0, 2, 1, 3)), nh * hd, T);
        h = ggml_add(c, h, ggml_mul(c, ggml_mul_mat(c, L->o, at), L->attn_scale));
        struct ggml_tensor *f = rms(c, h, L->ffn_norm, q->c_eps);
        f = ggml_mul_mat(c, L->down, ggml_swiglu_split(c, ggml_mul_mat(c, L->gate, f), ggml_mul_mat(c, L->up, f)));
        h = ggml_add(c, h, ggml_mul(c, f, L->ffn_scale));
    }
    h = ggml_add(c, ggml_mul_mat(c, q->tr_out_w, rms(c, h, q->tr_norm, q->c_eps)), q->tr_out_b);
    h = ggml_cont(c, ggml_transpose(c, h));
    for (int i = 0; i < 2; i++) {
        h = causal_trans_conv(c, q->up_tcw[i], q->up_tcb[i], h, 2, 2, q->latent);
        const int Tn = (int)h->ne[0], C = (int)h->ne[1];
        struct ggml_tensor *res = h;
        struct ggml_tensor *y = ggml_pad_ext(c, ggml_reshape_3d(c, h, Tn, C, 1), 6, 0, 0, 0, 0, 0, 0, 0);
        y = ggml_reshape_2d(c, ggml_conv_1d_dw(c, q->cn_dw_w[i], y, 1, 0, 1), Tn, C);
        y = ggml_add(c, y, ggml_reshape_2d(c, q->cn_dw_b[i], 1, C));
        y = ggml_cont(c, ggml_transpose(c, y));
        y = ggml_add(c, ggml_mul(c, ggml_norm(c, y, 1e-6f), q->cn_norm_w[i]), q->cn_norm_b[i]);
        y = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, q->cn_pw1_w[i], y), q->cn_pw1_b[i]));
        y = ggml_mul(c, ggml_add(c, ggml_mul_mat(c, q->cn_pw2_w[i], y), q->cn_pw2_b[i]), q->cn_gamma[i]);
        h = ggml_add(c, ggml_cont(c, ggml_transpose(c, y)), res);
    }
    h = causal_conv(c, q->dac_pre_w, q->dac_pre_b, h, 7, 1);
    for (int i = 0; i < 4; i++) {
        const dacblock_t *b = &q->dac[i];
        h = causal_trans_conv(c, b->tcw, b->tcb, snake(c, h, &b->snake), b->stride, b->kernel, b->out_ch);
        for (int r = 0; r < 3; r++) {
            const resunit_t *u = &b->ru[r];
            struct ggml_tensor *y = causal_conv(c, u->c1w, u->c1b, snake(c, h, &u->act1), 7, u->dil);
            y = causal_conv(c, u->c2w, u->c2b, snake(c, y, &u->act2), 1, 1);
            h = ggml_add(c, h, y);
        }
    }
    h = causal_conv(c, q->dac_post_w, q->dac_post_b, snake(c, h, &q->dac_snake_post), 7, 1);
    return ggml_clamp(c, h, -1.0f, 1.0f);
}

static int codec_decode(qtts_t *q, const int32_t *codes_tk, int T, float *out) {
    struct ggml_context *c = gctx_new(4096);
    qin_t in = {0};
    int32_t *cd = malloc(sizeof(int32_t) * (size_t)T * Q_GROUPS), *pos = malloc(sizeof(int32_t) * (size_t)T);
    float *mk = malloc(sizeof(float) * (size_t)T * T);
    for (int k = 0; k < Q_GROUPS; k++)
        for (int t = 0; t < T; t++) cd[(size_t)k * T + t] = codes_tk[(size_t)t * Q_GROUPS + k];
    for (int t = 0; t < T; t++) pos[t] = t;
    for (int qi = 0; qi < T; qi++)
        for (int k = 0; k < T; k++) mk[(size_t)qi * T + k] = k <= qi && k >= qi - q->c_window + 1 ? 0.0f : -INFINITY;
    const int64_t ne_c[2] = {T, Q_GROUPS}, ne_p[1] = {T}, ne_m[2] = {T, T};
    struct ggml_tensor *tc = qinput(c, &in, GGML_TYPE_I32, 2, ne_c, cd, sizeof(int32_t) * (size_t)T * Q_GROUPS);
    struct ggml_tensor *tp = qinput(c, &in, GGML_TYPE_I32, 1, ne_p, pos, sizeof(int32_t) * (size_t)T);
    struct ggml_tensor *tm = qinput(c, &in, GGML_TYPE_F32, 2, ne_m, mk, sizeof(float) * (size_t)T * T);
    struct ggml_tensor *y = codec_graph(q, c, tc, tp, tm, T);
    ggml_set_output(y);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
    ggml_build_forward_expand(gf, y);
    const int rc = qrun(q, gf, &in);
    if (rc == 0) ggml_backend_tensor_get(y, out, 0, sizeof(float) * (size_t)T * Q_HOP);
    ggml_backend_sched_reset(q->sched);
    ggml_free(c);
    free(cd), free(pos), free(mk);
    return rc;
}

static int q_speak_text(void *p, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    qtts_t *q = p;
    memset(out, 0, sizeof(*out));
    const double t0 = now_ms();
    t_prefill = t_talker = t_pred = t_codec = t_host = 0, n_frames_made = 0;
    if (ask->speed != 0.0f && fabsf(ask->speed - 1.0f) > 1e-6f) {
        say(why, why_len, "Qwen3 TTS speaks at its own pace; it takes speed 1 only (asked %g)", (double)ask->speed);
        return -1;
    }
    const int spk = ask->voice[0] ? spk_index(q, ask->voice) : 0;
    if (spk < 0) { say(why, why_len, "the voice %s is not one of this Qwen3 TTS's", ask->voice); return -1; }
    int64_t seed = (int64_t)ask->seed;
    if (seed == 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        seed = (int64_t)(((uint64_t)ts.tv_nsec << 20) ^ (uint64_t)ts.tv_sec) & INT64_MAX;
    }
    int T_ctx = 0, n_ids = 0;
    int32_t *ids = NULL;
    double th = now_ms();
    float *prompt = prompt_build(q, text, "auto", spk, &T_ctx, &ids, &n_ids, why, why_len);
    if (!prompt) return -1;
    if (ask->dump) {
        float *fi = malloc(sizeof(float) * (size_t)n_ids);
        for (int i = 0; i < n_ids; i++) fi[i] = (float)ids[i];
        ag_speak_dump(ask->dump, "prompt-ids", fi, (size_t)n_ids);
        ag_speak_dump(ask->dump, "talker-input-embed", prompt, (size_t)T_ctx * q->hidden);
        free(fi);
    }
    free(ids);
    if (T_ctx + 1 > Q_KV_MAX) { free(prompt); say(why, why_len, "the text is too long for one saying (%d of %d positions)", T_ctx, Q_KV_MAX); return -1; }
    t_host += now_ms() - th;
    if (pred_graph(q) != 0) { free(prompt); say(why, why_len, "the card has no room for the code predictor's graph"); return -1; }
    float *logits = malloc(sizeof(float) * (size_t)q->vocab), *scratch = malloc(sizeof(float) * (size_t)q->vocab);
    unsigned char *seen = malloc((size_t)q->vocab);
    int32_t *frames = malloc(sizeof(int32_t) * Q_GROUPS * Q_MAX_NEW), *hist = malloc(sizeof(int32_t) * Q_MAX_NEW);
    int n = 0, rc = 0, n_past = T_ctx;
    int64_t subseq = 0;
    double ts = now_ms();
    if (talker_prefill(q, prompt, T_ctx, logits) != 0) rc = -1, say(why, why_len, "the talker's prefill failed on the card");
    t_prefill = now_ms() - ts;
    free(prompt);
    for (int step = 0; rc == 0 && step < Q_MAX_NEW; step++) {
        if (step > 0) {
            ts = now_ms();
            if (talker_step(q, frames + (size_t)(n - 1) * Q_GROUPS, q->tts_pad, n_past, logits) != 0) { rc = -1; say(why, why_len, "the talker's step failed on the card"); break; }
            n_past++;
            t_talker += now_ms() - ts;
        }
        ts = now_ms();
        for (int i = q->vocab - 1024; i < q->vocab; i++)
            if (i != q->c_eos) logits[i] = -INFINITY;
        const int c0 = sample_c0(logits, q->vocab, hist, n, seed, subseq, scratch, seen);
        subseq++;
        t_host += now_ms() - ts;
        if (c0 == q->c_eos) break;
        ts = now_ms();
        float st[3 * (Q_GROUPS - 1)];
        for (int g = 0; g < Q_GROUPS - 1; g++) st[3 * g] = Q_SUB_TEMP, st[3 * g + 1] = philox_u(seed, subseq - 1 + 1 + g), st[3 * g + 2] = 2.0f;
        const int32_t c0v = c0;
        ggml_backend_tensor_set(q->s_codes, &c0v, 0, sizeof(int32_t));
        ggml_backend_tensor_set(q->s_state, st, 0, sizeof(st));
        if (ggml_backend_graph_compute(q->card, q->pgf) != GGML_STATUS_SUCCESS) { rc = -1; say(why, why_len, "the code predictor failed on the card"); break; }
        ggml_backend_tensor_get(q->s_codes, frames + (size_t)n * Q_GROUPS, 0, sizeof(int32_t) * Q_GROUPS);
        t_pred += now_ms() - ts;
        subseq += Q_GROUPS - 1;
        hist[n] = c0;
        n++;
    }
    free(logits), free(scratch), free(seen), free(hist);
    n_frames_made = n;
    if (rc == 0 && n > 0) {
        ts = now_ms();
        out->rate = Q_RATE;
        out->pcm = malloc(sizeof(float) * (size_t)n * Q_HOP);
        float *wav = malloc(sizeof(float) * (size_t)(Q_CHUNK + Q_LEFT) * Q_HOP);
        for (int start = 0; start < n && rc == 0; start += Q_CHUNK) {
            const int end = start + Q_CHUNK < n ? start + Q_CHUNK : n, ctx = start - Q_LEFT > 0 ? Q_LEFT : start, from = start - ctx, len = end - from;
            if (codec_decode(q, frames + (size_t)from * Q_GROUPS, len, wav) != 0) { rc = -1; say(why, why_len, "the codec's decoder failed on the card"); break; }
            memcpy(out->pcm + (size_t)out->n, wav + (size_t)ctx * Q_HOP, sizeof(float) * (size_t)(end - start) * Q_HOP);
            out->n += (end - start) * Q_HOP;
        }
        free(wav);
        t_codec = now_ms() - ts;
    }
    if (ask->dump && n > 0) {
        float *fc = malloc(sizeof(float) * (size_t)n * Q_GROUPS);
        for (int i = 0; i < n * Q_GROUPS; i++) fc[i] = (float)frames[i];
        ag_speak_dump(ask->dump, "codes", fc, (size_t)n * Q_GROUPS);
        free(fc);
    }
    free(frames);
    if (rc != 0) { ag_spoken_free(out); return -1; }
    if (getenv("AG_SPEAK_TIMES"))
        fprintf(stderr, "AG_SPEAK_TIMES whole %.1f ms: %d frames (%.2f s of speech), prompt and draws %.1f, prefill %.1f, talker steps %.1f, predictor %.1f, codec %.1f\n",
                now_ms() - t0, n_frames_made, n_frames_made * (double)Q_HOP / Q_RATE, t_host, t_prefill, t_talker, t_pred, t_codec);
    return 0;
}

static char *q_voices(const void *p) {
    const qtts_t *q = p;
    size_t len = 1;
    for (int i = 0; i < q->n_spk; i++) len += strlen(q->spk_name[i]) + 1;
    char *s = calloc(len, 1);
    for (int i = 0; i < q->n_spk; i++) {
        if (i) strcat(s, ",");
        strcat(s, q->spk_name[i]);
    }
    return s;
}

static char *q_voices_in(const char *path, const char *companions) {
    (void)companions;
    struct gguf_init_params gp = {true, NULL};
    struct gguf_context *g = path ? gguf_init_from_file(path, gp) : NULL;
    if (!g) return NULL;
    const int64_t k = gguf_find_key(g, "qwen3-tts.codec.speaker_names");
    char *s = NULL;
    if (k >= 0) {
        size_t len = 1;
        const int n = (int)gguf_get_arr_n(g, k);
        for (int i = 0; i < n; i++) len += strlen(gguf_get_arr_str(g, k, i)) + 1;
        s = calloc(len, 1);
        for (int i = 0; i < n; i++) {
            if (i) strcat(s, ",");
            strcat(s, gguf_get_arr_str(g, k, i));
        }
    }
    gguf_free(g);
    return s;
}

static const char *q_voice_language(const void *p, const char *voice) {
    const qtts_t *q = p;
    if (!q) return "auto";
    const int i = voice && *voice ? spk_index(q, voice) : 0;
    return i < 0 ? NULL : q->spk_dialect[i][0] ? q->spk_dialect[i] : "auto";
}

static const char Q_TEST_TEXT[] =
    "This is a test of the speaking engine, long enough to reach the most memory it will ever need. The quick brown fox jumps over the "
    "lazy dog, and the lazy dog does not mind at all, because it is a warm afternoon and nobody is in a hurry. Meanwhile, at the station, "
    "the last train of the evening was already twenty minutes late, and the passengers on the platform had started to talk among "
    "themselves about the weather, the timetable, and the price of coffee. Nobody expected the announcement that followed: the train would "
    "not come at all tonight, and everyone was asked to find another way home before midnight. Some called a taxi, some walked, and a few "
    "simply sat down on the benches and waited for the morning, telling each other stories about other evenings and other trains.";

const ag_speak_family ag_speak_qwen3tts = {"qwen3-tts", is_qwen3tts, q_open, NULL, q_speak_text, q_voices, q_voices_in, q_voice_language, q_card_bytes, q_close, Q_TEST_TEXT, NULL, NULL, NULL, NULL,
                                          "Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish and Italian, "
                                          "the language found in the words", "zh en ja ko de fr ru pt es it", NULL, NULL, NULL};
