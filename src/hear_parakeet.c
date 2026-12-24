#define _GNU_SOURCE
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "card_ram.h"
#include "hear_internal.h"
#include "model_internal.h"

#define P_MAX_NODES 16384
#define P_MAX_LAYERS 64
#define P_MAX_PRED 4
#define P_MAX_DUR 16
#define P_LOCAL_THRESHOLD 8192
#define P_LOCAL_WINDOW 128
#define P_MEL_BLOCK 32768
#define P_WHOLE_FRAMES 4096
#ifndef P_QUERY_BLOCK
#define P_QUERY_BLOCK 1024
#endif
#define P_SUB_TILE 4096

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
    int rate, n_mels, n_fft, n_bins, win, hop, per_feature;
    float preemph, guard;
    int d, n_layers, n_heads, ff, conv_k, sub_ch, sub_factor, xscaling, conv_layer_norm;
    int pred_h, pred_layers, joint_h, vocab, blank, max_symbols, n_dur, dur[P_MAX_DUR];
} php_t;

typedef struct {
    struct ggml_tensor *ff1_nw, *ff1_nb, *ff1_w1, *ff1_b1, *ff1_w2, *ff1_b2;
    struct ggml_tensor *att_nw, *att_nb, *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b, *pos_w, *bias_u, *bias_v;
    struct ggml_tensor *conv_nw, *conv_nb, *pw1_w, *pw1_b, *dw_w, *dw_b, *bn_w, *bn_b, *pw2_w, *pw2_b;
    struct ggml_tensor *ff2_nw, *ff2_nb, *ff2_w1, *ff2_b1, *ff2_w2, *ff2_b2;
    struct ggml_tensor *out_nw, *out_nb;
    struct ggml_tensor *bn_scale, *bn_shift;
} player_t;

typedef struct {
    struct ggml_tensor *t;
    const void *data;
    size_t n;
} pin_t;

typedef struct {
    int id, frame, span;
    float conf;
} ptok_t;

typedef struct {
    char *text;
    float start, end, conf;
    int tok_first, tok_last;
} pword_t;

typedef struct parakeet {
    php_t hp;
    char **piece;
    int n_pieces;
    unsigned char punct[256];
    float *window;
    struct ggml_context *wctx;
    ggml_backend_buffer_t wbuf;
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    struct ggml_tensor *fb, *win_t;
    struct ggml_tensor *c0_w, *c0_b, *c2_w, *c2_b, *c3_w, *c3_b, *c5_w, *c5_b, *c6_w, *c6_b, *sub_out_w, *sub_out_b;
    float *sub_bias;
    player_t L[P_MAX_LAYERS];
    struct ggml_tensor *embed, *wih[P_MAX_PRED], *whh[P_MAX_PRED], *bih[P_MAX_PRED], *bhh[P_MAX_PRED];
    struct ggml_tensor *j_pred_w, *j_pred_b, *j_enc_w, *j_enc_b, *j_out_w, *j_out_b;
    struct ggml_context *dctx;
    ggml_backend_buffer_t dbuf;
    struct ggml_tensor *cosb, *sinb, *guard_t;
    struct ggml_context *ectx;
    ggml_backend_buffer_t ebuf;
    struct ggml_tensor *ep;
    int ep_cap;
    struct ggml_context *sctx;
    ggml_backend_buffer_t sbuf;
    struct ggml_tensor *idx, *h[2][P_MAX_PRED], *c[2][P_MAX_PRED];
    struct ggml_cgraph *gp[2], *gj[2];
    struct ggml_tensor *lp[2], *lj[2];
} parakeet_t;

static uint64_t rd64(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = v << 8 | p[i];
    return v;
}

static int is_parakeet(const unsigned char *h, size_t n) {
    if (n < 24 || memcmp(h, "GGUF", 4)) return 0;
    size_t at = 24;
    if (at + 8 > n) return 0;
    const uint64_t kl = rd64(h + at);
    at += 8;
    if (kl != 20 || at + kl + 4 + 8 > n || memcmp(h + at, "general.architecture", 20)) return 0;
    at += kl;
    if (h[at] != 8 || h[at + 1] || h[at + 2] || h[at + 3]) return 0;
    at += 4;
    const uint64_t vl = rd64(h + at);
    at += 8;
    return vl == 8 && at + 8 <= n && !memcmp(h + at, "parakeet", 8);
}

static int kv_int(const struct gguf_context *g, const char *key, long long *v) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return -1;
    switch (gguf_get_kv_type(g, id)) {
    case GGUF_TYPE_UINT8: *v = gguf_get_val_u8(g, id); return 0;
    case GGUF_TYPE_INT8: *v = gguf_get_val_i8(g, id); return 0;
    case GGUF_TYPE_UINT16: *v = gguf_get_val_u16(g, id); return 0;
    case GGUF_TYPE_INT16: *v = gguf_get_val_i16(g, id); return 0;
    case GGUF_TYPE_UINT32: *v = gguf_get_val_u32(g, id); return 0;
    case GGUF_TYPE_INT32: *v = gguf_get_val_i32(g, id); return 0;
    case GGUF_TYPE_UINT64: *v = (long long)gguf_get_val_u64(g, id); return 0;
    case GGUF_TYPE_INT64: *v = gguf_get_val_i64(g, id); return 0;
    case GGUF_TYPE_BOOL: *v = gguf_get_val_bool(g, id); return 0;
    default: return -1;
    }
}

static long long kv_int_or(const struct gguf_context *g, const char *key, long long dflt) {
    long long v;
    return kv_int(g, key, &v) == 0 ? v : dflt;
}

static double kv_float_or(const struct gguf_context *g, const char *key, double dflt) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return dflt;
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(g, id);
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT64) return gguf_get_val_f64(g, id);
    long long v;
    return kv_int(g, key, &v) == 0 ? (double)v : dflt;
}

static const char *kv_str_or(const struct gguf_context *g, const char *key, const char *dflt) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, id) : dflt;
}

static void p_close(void *p);

static struct ggml_tensor *need(parakeet_t *p, const char *name, int *missing) {
    struct ggml_tensor *t = ggml_get_tensor(p->wctx, name);
    if (!t && !*missing) *missing = 1, fprintf(stderr, "aigearbox: the Parakeet file lacks %s\n", name);
    return t;
}

static struct ggml_tensor *maybe(parakeet_t *p, const char *name) { return ggml_get_tensor(p->wctx, name); }

static int place_rank(const char *name) {
    if (!strncmp(name, "decoder.", 8) || !strncmp(name, "joint.", 6) || !strncmp(name, "preprocessor.", 13)) return 0;
    if (!strncmp(name, "encoder.pre_encode.", 19)) return 1;
    return 2;
}

static int is_ascii_punct(unsigned char c) { return c && strchr("!\"#%&'()*,-./:;?@[\\]_{}", c) != NULL; }

static int starts_meta(const char *s) { return (unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x96 && (unsigned char)s[2] == 0x81; }

static int is_special_token(const char *t) {
    const size_t n = strlen(t);
    if (!n) return 1;
    if ((t[0] == '[' && t[n - 1] == ']') || (t[0] == '<' && t[n - 1] == '>')) return 1;
    if (n >= 2 && t[0] == '#' && t[1] == '#') return 1;
    if (n >= 3 && starts_meta(t)) return 1;
    for (size_t i = 0; i < n; i++)
        if (!strchr(" \t\n\v\f\r", t[i])) return 0;
    return 1;
}

static int is_special_piece(const char *t) {
    const size_t n = strlen(t);
    return n && ((t[0] == '<' && t[n - 1] == '>') || (t[0] == '[' && t[n - 1] == ']'));
}

static void *p_open(const char *path, int card, char *why, size_t why_len) {
    struct ggml_context *meta = NULL;
    struct gguf_init_params gp = {true, &meta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); return NULL; }
    parakeet_t *p = calloc(1, sizeof(*p));
    php_t *hp = &p->hp;
    FILE *f = NULL;
    char nm[160];
    {
        static const char *const refused[][2] = {
            {"parakeet.encoder.causal_downsampling", "a streaming model's causal subsampling"},
            {"parakeet.encoder.conv_causal", "a streaming model's causal convolutions"},
            {"parakeet.unified.present", "a unified model's chunked contexts"},
            {"parakeet.prompt.present", "a prompted (multilingual Nemotron) model"},
            {"parakeet.ternary.present", "packed ternary weights"},
            {"parakeet.fivevalue.present", "five-value packed weights"},
            {"parakeet.speechlm.present", "a speech language model"},
        };
        for (size_t i = 0; i < sizeof(refused) / sizeof(refused[0]); i++)
            if (kv_int_or(g, refused[i][0], 0)) { say(why, why_len, "%s is %s; AIGearbox hears Parakeet's offline TDT models", path, refused[i][1]); goto fail; }
        const char *style = kv_str_or(g, "parakeet.encoder.att_context_style", "regular");
        const char *attn = kv_str_or(g, "parakeet.encoder.self_attention_model", "");
        if (strcmp(style, "regular") || (attn[0] && strcmp(attn, "rel_pos"))) {
            say(why, why_len, "%s's attention (%s, %s) is not the relative-position attention AIGearbox hears with", path, style, attn[0] ? attn : "rel_pos");
            goto fail;
        }
    }
    {
        long long v[17];
        static const char *const keys[17] = {"parakeet.preprocessor.n_mels", "parakeet.preprocessor.n_fft", "parakeet.preprocessor.win_length",
                                             "parakeet.preprocessor.hop_length", "parakeet.encoder.d_model", "parakeet.encoder.n_layers",
                                             "parakeet.encoder.n_heads", "parakeet.encoder.ff_dim", "parakeet.encoder.conv_kernel",
                                             "parakeet.encoder.subsampling_conv_channels", "parakeet.encoder.subsampling_factor",
                                             "parakeet.decoder.pred_hidden", "parakeet.decoder.pred_rnn_layers", "parakeet.joint.joint_hidden",
                                             "parakeet.vocab_size", "parakeet.blank_id", "parakeet.encoder.feat_in"};
        for (int i = 0; i < 17; i++)
            if (kv_int(g, keys[i], &v[i]) != 0) { say(why, why_len, "%s lacks %s", path, keys[i]); goto fail; }
        hp->n_mels = (int)v[0], hp->n_fft = (int)v[1], hp->win = (int)v[2], hp->hop = (int)v[3], hp->d = (int)v[4], hp->n_layers = (int)v[5];
        hp->n_heads = (int)v[6], hp->ff = (int)v[7], hp->conv_k = (int)v[8], hp->sub_ch = (int)v[9], hp->sub_factor = (int)v[10];
        hp->pred_h = (int)v[11], hp->pred_layers = v[12] > 0 ? (int)v[12] : 1, hp->joint_h = (int)v[13], hp->vocab = (int)v[14], hp->blank = (int)v[15];
        if (v[16] != v[0]) { say(why, why_len, "%s's encoder takes %lld features, its spectrum gives %lld", path, v[16], v[0]); goto fail; }
    }
    hp->rate = (int)kv_int_or(g, "parakeet.preprocessor.sample_rate", 16000);
    hp->preemph = (float)kv_float_or(g, "parakeet.preprocessor.preemph", 0.0);
    hp->guard = (float)kv_float_or(g, "parakeet.preprocessor.log_zero_guard", 0.0);
    hp->per_feature = !strcmp(kv_str_or(g, "parakeet.preprocessor.normalize", "per_feature"), "per_feature");
    hp->xscaling = (int)kv_int_or(g, "parakeet.encoder.xscaling", 1);
    hp->max_symbols = (int)kv_int_or(g, "parakeet.decoding.max_symbols", 10);
    hp->n_bins = hp->n_fft / 2 + 1;
    {
        const char *cn = kv_str_or(g, "parakeet.encoder.conv_norm_type", "batch_norm");
        if (strcmp(cn, "batch_norm") && strcmp(cn, "layer_norm")) { say(why, why_len, "%s's convolution norm (%s) is not batch_norm or layer_norm", path, cn); goto fail; }
        hp->conv_layer_norm = !strcmp(cn, "layer_norm");
    }
    if (hp->rate != AG_HEAR_RATE || kv_float_or(g, "parakeet.preprocessor.mag_power", 2.0) != 2.0 || hp->win > hp->n_fft || hp->hop <= 0 || hp->n_layers > P_MAX_LAYERS ||
        hp->pred_layers > P_MAX_PRED || hp->n_heads <= 0 || hp->d % hp->n_heads || hp->d % 2 || (hp->conv_k - 1) % 2 || hp->sub_factor != 8) {
        say(why, why_len, "%s is a Parakeet of a shape AIGearbox does not hear (%d Hz, window %d of %d, %d layers, subsampling by %d)", path, hp->rate, hp->win, hp->n_fft,
            hp->n_layers, hp->sub_factor);
        goto fail;
    }
    if (strcmp(kv_str_or(g, "parakeet.joint.activation", "relu"), "relu")) { say(why, why_len, "%s's joint is not a ReLU's", path); goto fail; }
    {
        const int64_t id = gguf_find_key(g, "parakeet.tdt.durations");
        const int n = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY ? (int)gguf_get_arr_n(g, id) : 0;
        if (n <= 0 || n > P_MAX_DUR) { say(why, why_len, "%s has no TDT durations: AIGearbox hears Parakeet's TDT models (RNNT and CTC alone are not ported)", path); goto fail; }
        const enum gguf_type at = gguf_get_arr_type(g, id);
        const void *d = gguf_get_arr_data(g, id);
        for (int i = 0; i < n; i++) {
            long long v = at == GGUF_TYPE_INT32 ? ((const int32_t *)d)[i] : at == GGUF_TYPE_UINT32 ? ((const uint32_t *)d)[i] : at == GGUF_TYPE_INT64 ? ((const int64_t *)d)[i] : -1;
            if (v < 0) { say(why, why_len, "%s's TDT durations are not whole numbers", path); goto fail; }
            hp->dur[i] = (int)v;
        }
        hp->n_dur = n;
    }
    {
        const int64_t id = gguf_find_key(g, "parakeet.tokenizer.pieces");
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_STRING) { say(why, why_len, "%s lacks its tokenizer's pieces", path); goto fail; }
        p->n_pieces = (int)gguf_get_arr_n(g, id);
        p->piece = calloc((size_t)p->n_pieces, sizeof(char *));
        for (int i = 0; i < p->n_pieces; i++) p->piece[i] = strdup(gguf_get_arr_str(g, id, i));
        for (int i = 0; i < p->n_pieces; i++) {
            if (is_special_token(p->piece[i])) continue;
            for (const unsigned char *s = (const unsigned char *)p->piece[i]; *s; s++)
                if (is_ascii_punct(*s)) p->punct[*s] = 1;
        }
    }
    {
        const int64_t n = gguf_get_n_tensors(g);
        struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(n + 1), NULL, true};
        p->wctx = ggml_init(ip);
        for (int rank = 0; rank < 3; rank++)
            for (int64_t i = 0; i < n; i++) {
                const char *name = gguf_get_tensor_name(g, i);
                if (place_rank(name) != rank) continue;
                struct ggml_tensor *t = ggml_dup_tensor(p->wctx, ggml_get_tensor(meta, name));
                ggml_set_name(t, name);
            }
    }
    int missing = 0;
    p->fb = need(p, "preprocessor.featurizer.fb", &missing), p->win_t = maybe(p, "preprocessor.featurizer.window");
    p->c0_w = need(p, "encoder.pre_encode.conv.0.weight", &missing), p->c0_b = need(p, "encoder.pre_encode.conv.0.bias", &missing);
    p->c2_w = need(p, "encoder.pre_encode.conv.2.weight", &missing), p->c2_b = need(p, "encoder.pre_encode.conv.2.bias", &missing);
    p->c3_w = need(p, "encoder.pre_encode.conv.3.weight", &missing), p->c3_b = need(p, "encoder.pre_encode.conv.3.bias", &missing);
    p->c5_w = need(p, "encoder.pre_encode.conv.5.weight", &missing), p->c5_b = need(p, "encoder.pre_encode.conv.5.bias", &missing);
    p->c6_w = need(p, "encoder.pre_encode.conv.6.weight", &missing), p->c6_b = need(p, "encoder.pre_encode.conv.6.bias", &missing);
    p->sub_out_w = need(p, "encoder.pre_encode.out.weight", &missing), p->sub_out_b = need(p, "encoder.pre_encode.out.bias", &missing);
    for (int il = 0; il < hp->n_layers && !missing; il++) {
        player_t *L = &p->L[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "encoder.layers.%d.%s", il, suffix), L->field = need(p, nm, &missing))
#define M(field, suffix) (snprintf(nm, sizeof(nm), "encoder.layers.%d.%s", il, suffix), L->field = maybe(p, nm))
        T(ff1_nw, "norm_feed_forward1.weight"), T(ff1_nb, "norm_feed_forward1.bias"), T(ff1_w1, "feed_forward1.linear1.weight"), M(ff1_b1, "feed_forward1.linear1.bias");
        T(ff1_w2, "feed_forward1.linear2.weight"), M(ff1_b2, "feed_forward1.linear2.bias");
        T(att_nw, "norm_self_att.weight"), T(att_nb, "norm_self_att.bias");
        T(q_w, "self_attn.linear_q.weight"), M(q_b, "self_attn.linear_q.bias"), T(k_w, "self_attn.linear_k.weight"), M(k_b, "self_attn.linear_k.bias");
        T(v_w, "self_attn.linear_v.weight"), M(v_b, "self_attn.linear_v.bias"), T(o_w, "self_attn.linear_out.weight"), M(o_b, "self_attn.linear_out.bias");
        T(pos_w, "self_attn.linear_pos.weight"), T(bias_u, "self_attn.pos_bias_u"), T(bias_v, "self_attn.pos_bias_v");
        T(conv_nw, "norm_conv.weight"), T(conv_nb, "norm_conv.bias"), T(pw1_w, "conv.pointwise_conv1.weight"), M(pw1_b, "conv.pointwise_conv1.bias");
        T(dw_w, "conv.depthwise_conv.weight"), M(dw_b, "conv.depthwise_conv.bias"), T(bn_w, "conv.batch_norm.weight"), T(bn_b, "conv.batch_norm.bias");
        T(pw2_w, "conv.pointwise_conv2.weight"), M(pw2_b, "conv.pointwise_conv2.bias");
        T(ff2_nw, "norm_feed_forward2.weight"), T(ff2_nb, "norm_feed_forward2.bias"), T(ff2_w1, "feed_forward2.linear1.weight"), M(ff2_b1, "feed_forward2.linear1.bias");
        T(ff2_w2, "feed_forward2.linear2.weight"), M(ff2_b2, "feed_forward2.linear2.bias");
        T(out_nw, "norm_out.weight"), T(out_nb, "norm_out.bias");
        if (!hp->conv_layer_norm) {
            snprintf(nm, sizeof(nm), "encoder.layers.%d.conv.batch_norm.running_mean", il), need(p, nm, &missing);
            snprintf(nm, sizeof(nm), "encoder.layers.%d.conv.batch_norm.running_var", il), need(p, nm, &missing);
        }
#undef T
#undef M
    }
    p->embed = need(p, "decoder.prediction.embed.weight", &missing);
    for (int l = 0; l < hp->pred_layers && !missing; l++) {
        snprintf(nm, sizeof(nm), "decoder.prediction.dec_rnn.lstm.weight_ih_l%d", l), p->wih[l] = need(p, nm, &missing);
        snprintf(nm, sizeof(nm), "decoder.prediction.dec_rnn.lstm.weight_hh_l%d", l), p->whh[l] = need(p, nm, &missing);
        snprintf(nm, sizeof(nm), "decoder.prediction.dec_rnn.lstm.bias_ih_l%d", l), p->bih[l] = need(p, nm, &missing);
        snprintf(nm, sizeof(nm), "decoder.prediction.dec_rnn.lstm.bias_hh_l%d", l), p->bhh[l] = need(p, nm, &missing);
    }
    p->j_pred_w = need(p, "joint.pred.weight", &missing), p->j_pred_b = need(p, "joint.pred.bias", &missing);
    p->j_enc_w = need(p, "joint.enc.weight", &missing), p->j_enc_b = need(p, "joint.enc.bias", &missing);
    p->j_out_w = need(p, "joint.joint_net.2.weight", &missing), p->j_out_b = need(p, "joint.joint_net.2.bias", &missing);
    if (missing) { say(why, why_len, "%s lacks a tensor Parakeet's kind needs", path); goto fail; }
    if (p->fb->ne[0] != hp->n_bins || p->fb->ne[1] != hp->n_mels || p->embed->ne[0] != hp->pred_h || p->embed->ne[1] <= hp->blank ||
        p->j_enc_w->ne[0] != hp->d || p->j_enc_w->ne[1] != hp->joint_h || p->j_out_w->ne[1] != hp->vocab + 1 + hp->n_dur || hp->blank != hp->vocab ||
        p->n_pieces < hp->vocab) {
        say(why, why_len, "%s's tensors are not the shapes its settings say", path);
        goto fail;
    }
    {
        ggml_backend_dev_t dev = ag_card_dev(card);
        if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
        p->card = ggml_backend_dev_init(dev, NULL);
        p->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        if (!p->card || !p->cpu) { say(why, why_len, "the card could not be started"); goto fail; }
    }
    p->wbuf = ag_alloc_weights(p->wctx, p->card);
    if (!p->wbuf) { say(why, why_len, "the card has no room for the model (%s)", path); goto fail; }
    ggml_backend_buffer_set_usage(p->wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    f = fopen(path, "rb");
    if (!f) { say(why, why_len, "%s could not be opened", path); goto fail; }
    {
        const size_t base = gguf_get_data_offset(g);
        size_t cap = 0;
        char *buf = NULL;
        for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
            struct ggml_tensor *t = ggml_get_tensor(p->wctx, gguf_get_tensor_name(g, i));
            const size_t nb = ggml_nbytes(t);
            if (nb > cap) { free(buf); cap = nb; buf = malloc(cap); }
            if (!buf || fseeko(f, (off_t)(base + gguf_get_tensor_offset(g, i)), SEEK_SET) != 0 || fread(buf, 1, nb, f) != nb) { free(buf); say(why, why_len, "%s is cut short", path); goto fail; }
            ggml_backend_tensor_set(t, buf, 0, nb);
        }
        free(buf);
    }
    fclose(f), f = NULL;
    if (p->sub_out_b->type != GGML_TYPE_F32 || ggml_nelements(p->sub_out_b) != hp->d) { say(why, why_len, "%s's subsampling bias is not F32 of %d", path, hp->d); goto fail; }
    p->sub_bias = malloc(sizeof(float) * (size_t)hp->d);
    ggml_backend_tensor_get(p->sub_out_b, p->sub_bias, 0, sizeof(float) * (size_t)hp->d);
    p->window = calloc((size_t)hp->n_fft, sizeof(float));
    if (p->win_t) {
        const int wl = (int)p->win_t->ne[0];
        if (p->win_t->type != GGML_TYPE_F32 || wl > hp->n_fft) { say(why, why_len, "%s's window is not one", path); goto fail; }
        float *w = malloc(sizeof(float) * (size_t)wl);
        ggml_backend_tensor_get(p->win_t, w, 0, sizeof(float) * (size_t)wl);
        const int left = (hp->n_fft - wl) / 2;
        for (int i = 0; i < wl; i++) p->window[left + i] = w[i];
        free(w);
    }
    {
        float *row = calloc((size_t)hp->pred_h, sizeof(float));
        if (p->embed->type != GGML_TYPE_F32) { free(row); say(why, why_len, "%s's prediction embedding is not F32", path); goto fail; }
        ggml_backend_tensor_set(p->embed, row, (size_t)hp->blank * p->embed->nb[1], sizeof(float) * (size_t)hp->pred_h);
        free(row);
    }
    {
        struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(3 + 2 * hp->n_layers + 1), NULL, true};
        p->dctx = ggml_init(ip);
        p->cosb = ggml_new_tensor_2d(p->dctx, GGML_TYPE_F32, hp->n_fft, hp->n_bins);
        p->sinb = ggml_new_tensor_2d(p->dctx, GGML_TYPE_F32, hp->n_fft, hp->n_bins);
        p->guard_t = ggml_new_tensor_1d(p->dctx, GGML_TYPE_F32, 1);
        if (!hp->conv_layer_norm)
            for (int il = 0; il < hp->n_layers; il++) {
                p->L[il].bn_scale = ggml_new_tensor_1d(p->dctx, GGML_TYPE_F32, hp->d);
                p->L[il].bn_shift = ggml_new_tensor_1d(p->dctx, GGML_TYPE_F32, hp->d);
            }
        p->dbuf = ggml_backend_alloc_ctx_tensors(p->dctx, p->card);
        if (!p->dbuf) { say(why, why_len, "the card has no room for the spectrum's basis"); goto fail; }
        const int N = hp->n_fft, B = hp->n_bins;
        float *cb = malloc(sizeof(float) * (size_t)N * B), *sb = malloc(sizeof(float) * (size_t)N * B);
        for (int b = 0; b < B; b++)
            for (int n = 0; n < N; n++) {
                const double ang = 2.0 * M_PI * (double)b * (double)n / (double)N;
                cb[(size_t)b * N + n] = (float)cos(ang);
                sb[(size_t)b * N + n] = (float)(-sin(ang));
            }
        ggml_backend_tensor_set(p->cosb, cb, 0, sizeof(float) * (size_t)N * B);
        ggml_backend_tensor_set(p->sinb, sb, 0, sizeof(float) * (size_t)N * B);
        free(cb), free(sb);
        ggml_backend_tensor_set(p->guard_t, &hp->guard, 0, sizeof(float));
        if (!hp->conv_layer_norm) {
            const int D = hp->d;
            float *gm = malloc(sizeof(float) * 6 * (size_t)D);
            float *bb = gm + D, *mean = gm + 2 * D, *var = gm + 3 * D, *sc = gm + 4 * D, *sh = gm + 5 * D;
            for (int il = 0; il < hp->n_layers; il++) {
                struct ggml_tensor *tm, *tv;
                snprintf(nm, sizeof(nm), "encoder.layers.%d.conv.batch_norm.running_mean", il), tm = ggml_get_tensor(p->wctx, nm);
                snprintf(nm, sizeof(nm), "encoder.layers.%d.conv.batch_norm.running_var", il), tv = ggml_get_tensor(p->wctx, nm);
                struct ggml_tensor *src[4] = {p->L[il].bn_w, p->L[il].bn_b, tm, tv};
                float *dst[4] = {gm, bb, mean, var};
                for (int k = 0; k < 4; k++) {
                    if (src[k]->type != GGML_TYPE_F32 || ggml_nelements(src[k]) != D) { free(gm); say(why, why_len, "%s's batch norm is not F32 of %d", path, D); goto fail; }
                    ggml_backend_tensor_get(src[k], dst[k], 0, sizeof(float) * (size_t)D);
                }
                for (int cc = 0; cc < D; cc++) {
                    sc[cc] = gm[cc] / sqrtf(var[cc] + 1e-5f);
                    sh[cc] = bb[cc] - mean[cc] * sc[cc];
                }
                ggml_backend_tensor_set(p->L[il].bn_scale, sc, 0, sizeof(float) * (size_t)D);
                ggml_backend_tensor_set(p->L[il].bn_shift, sh, 0, sizeof(float) * (size_t)D);
            }
            free(gm);
        }
    }
    {
        ggml_backend_t backends[2] = {p->card, p->cpu};
        p->sched = ggml_backend_sched_new(backends, NULL, 2, P_MAX_NODES, false, true);
    }
    gguf_free(g), g = NULL;
    ggml_free(meta), meta = NULL;
    return p;
fail:
    if (f) fclose(f);
    if (g) gguf_free(g);
    if (meta) ggml_free(meta);
    p_close(p);
    return NULL;
}

static void steps_free(parakeet_t *p) {
    if (p->sbuf) ggml_backend_buffer_free(p->sbuf);
    if (p->sctx) ggml_free(p->sctx);
    p->sbuf = NULL, p->sctx = NULL;
    if (p->ebuf) ggml_backend_buffer_free(p->ebuf);
    if (p->ectx) ggml_free(p->ectx);
    p->ebuf = NULL, p->ectx = NULL, p->ep = NULL, p->ep_cap = 0;
}

static void p_close(void *pp) {
    parakeet_t *p = pp;
    if (!p) return;
    steps_free(p);
    if (p->sched) ggml_backend_sched_free(p->sched);
    if (p->dbuf) ggml_backend_buffer_free(p->dbuf);
    if (p->dctx) ggml_free(p->dctx);
    if (p->wbuf) ggml_backend_buffer_free(p->wbuf);
    if (p->wctx) ggml_free(p->wctx);
    if (p->card) ggml_backend_free(p->card);
    if (p->cpu) ggml_backend_free(p->cpu);
    for (int i = 0; p->piece && i < p->n_pieces; i++) free(p->piece[i]);
    free(p->piece), free(p->window), free(p->sub_bias);
    free(p);
}

static size_t p_card_bytes(const void *pp) {
    const parakeet_t *p = pp;
    return ggml_backend_buffer_get_size(p->wbuf) + ggml_backend_buffer_get_size(p->dbuf) + (p->ebuf ? ggml_backend_buffer_get_size(p->ebuf) : 0) +
           (p->sbuf ? ggml_backend_buffer_get_size(p->sbuf) : 0);
}

typedef struct {
    pin_t in[32];
    int n_in;
    float *host[16];
    int n_host;
} pins_t;

static struct ggml_tensor *input(struct ggml_context *c, pins_t *ps, enum ggml_type type, int nd, const int64_t *ne, const void *data, size_t n) {
    struct ggml_tensor *t = ggml_new_tensor(c, type, nd, ne);
    ggml_set_input(t);
    ps->in[ps->n_in++] = (pin_t){t, data, n};
    return t;
}

static float *host_f32(pins_t *ps, size_t n) {
    float *h = malloc(sizeof(float) * (n ? n : 1));
    ps->host[ps->n_host++] = h;
    return h;
}

static void pins_free(pins_t *ps) {
    for (int i = 0; i < ps->n_host; i++) free(ps->host[i]);
    ps->n_host = ps->n_in = 0;
}

static double t_plan, t_set, t_comp;

static int run(parakeet_t *p, struct ggml_cgraph *gf, pins_t *ps, struct ggml_tensor *out, void *dst, size_t dst_n) {
    double t0 = now_ms();
    ggml_backend_sched_reset(p->sched);
    if (!ggml_backend_sched_alloc_graph(p->sched, gf)) return -1;
    t_plan += now_ms() - t0, t0 = now_ms();
    if (getenv("AG_HEAR_TIMES")) fprintf(stderr, "AG_HEAR_TIMES a graph of %d nodes: the card's compute buffer %.1f MB\n", ggml_graph_n_nodes(gf),
                                         ggml_backend_sched_get_buffer_size(p->sched, p->card) / 1e6);
    for (int i = 0; i < ps->n_in; i++) ggml_backend_tensor_set(ps->in[i].t, ps->in[i].data, 0, ps->in[i].n);
    t_set += now_ms() - t0, t0 = now_ms();
    if (ggml_backend_sched_graph_compute(p->sched, gf) != GGML_STATUS_SUCCESS) return -1;
    if (out && dst) ggml_backend_tensor_get(out, dst, 0, dst_n);
    ggml_backend_sched_reset(p->sched);
    t_comp += now_ms() - t0;
    return 0;
}

static struct ggml_context *graph_ctx(void) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * P_MAX_NODES + ggml_graph_overhead_custom(P_MAX_NODES, false), NULL, true};
    return ggml_init(ip);
}

static int log_mel(parakeet_t *p, const float *s, int S, float **feats, int *T_out, char *why, size_t why_len) {
    const php_t *hp = &p->hp;
    const int N = hp->n_fft, hop = hp->hop, M = hp->n_mels, pad = N / 2;
    const int padded_len = S + 2 * pad;
    const int T = padded_len >= N ? 1 + (padded_len - N) / hop : 0;
    const int seq_len = S > 0 ? S / hop : 0;
    *T_out = T, *feats = NULL;
    if (S <= 0 || T <= 0) { *T_out = 0; return 0; }
    float *out = malloc(sizeof(float) * (size_t)T * M);
    if (!out) { say(why, why_len, "no memory for the spectrum"); return -1; }
    const double pe = hp->preemph;
    for (int t0 = 0; t0 < T; t0 += P_MEL_BLOCK) {
        const int Tb = T - t0 < P_MEL_BLOCK ? T - t0 : P_MEL_BLOCK;
        pins_t ps = {0};
        float *xw = host_f32(&ps, (size_t)Tb * N);
        for (int t = 0; t < Tb; t++) {
            const int start = (t0 + t) * hop;
            float *row = xw + (size_t)t * N;
            for (int i = 0; i < N; i++) {
                const int j = start + i - pad;
                double x = 0.0;
                if (j >= 0 && j < S) x = pe > 0.0 && j > 0 ? (double)s[j] - pe * (double)s[j - 1] : (double)s[j];
                row[i] = (float)(x * (double)p->window[i]);
            }
        }
        struct ggml_context *c = graph_ctx();
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, P_MAX_NODES, false);
        const int64_t ne[2] = {N, Tb};
        struct ggml_tensor *x = input(c, &ps, GGML_TYPE_F32, 2, ne, xw, sizeof(float) * (size_t)Tb * N);
        struct ggml_tensor *re = ggml_mul_mat(c, p->cosb, x), *im = ggml_mul_mat(c, p->sinb, x);
        struct ggml_tensor *power = ggml_add(c, ggml_mul(c, re, re), ggml_mul(c, im, im));
        struct ggml_tensor *mel = ggml_mul_mat(c, ggml_reshape_2d(c, p->fb, hp->n_bins, M), power);
        mel = ggml_log(c, ggml_add(c, mel, p->guard_t));
        ggml_set_output(mel);
        ggml_build_forward_expand(gf, mel);
        const int rc = run(p, gf, &ps, mel, out + (size_t)t0 * M, sizeof(float) * (size_t)Tb * M);
        ggml_free(c);
        pins_free(&ps);
        if (rc) { free(out); say(why, why_len, "the spectrum's pass failed on the card"); return -1; }
    }
    if (hp->per_feature) {
        const int valid = seq_len < T ? seq_len : T;
        for (int m = 0; m < M; m++) {
            double mean = 0.0;
            if (valid > 0) {
                for (int t = 0; t < valid; t++) mean += out[(size_t)t * M + m];
                mean /= (double)valid;
            }
            double var = 0.0;
            if (valid > 1) {
                for (int t = 0; t < valid; t++) {
                    const double d = (double)out[(size_t)t * M + m] - mean;
                    var += d * d;
                }
                var /= (double)(valid - 1);
            }
            const double sd = sqrt(var) + 1e-5;
            for (int t = 0; t < T; t++) out[(size_t)t * M + m] = t < valid ? (float)(((double)out[(size_t)t * M + m] - mean) / sd) : 0.0f;
        }
    }
    *feats = out;
    return 0;
}

static int subsample_len(int T) {
    for (int s = 0; s < 3; s++) T = (T + 2 - 3) / 2 + 1;
    return T;
}

static int valid_out_len(int in_valid) {
    for (int s = 0; s < 3; s++) in_valid = (in_valid + 2 - 3) / 2 + 1;
    return in_valid;
}

static void rel_pos(int left, int right, int d, float *out) {
    const int P = left + right + 1, half = d / 2;
    const double factor = -(log(10000.0) / (double)d);
    double *div = malloc(sizeof(double) * (size_t)half);
    for (int i = 0; i < half; i++) div[i] = exp((double)(2 * i) * factor);
    for (int q = 0; q < P; q++) {
        const double pos = (double)(left - q);
        float *row = out + (size_t)q * d;
        for (int i = 0; i < half; i++) {
            const double arg = pos * div[i];
            row[2 * i] = (float)sin(arg);
            row[2 * i + 1] = (float)cos(arg);
        }
    }
    free(div);
}

static struct ggml_tensor *linear(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b, struct ggml_tensor *x) {
    struct ggml_tensor *y = ggml_mul_mat(c, w, x);
    return b ? ggml_add(c, y, b) : y;
}

static struct ggml_tensor *layer_norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *g, struct ggml_tensor *b) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), g), b);
}

static struct ggml_tensor *subsampling(parakeet_t *p, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *outmask) {
    const int C = p->hp.sub_ch;
    x = ggml_conv_2d(c, p->c0_w, x, 2, 2, 1, 1, 1, 1);
    x = ggml_relu(c, ggml_add(c, x, ggml_reshape_4d(c, p->c0_b, 1, 1, C, 1)));
    struct ggml_tensor *const st[2][4] = {{p->c2_w, p->c2_b, p->c3_w, p->c3_b}, {p->c5_w, p->c5_b, p->c6_w, p->c6_b}};
    for (int si = 0; si < 2; si++) {
        x = ggml_conv_2d_dw_direct(c, st[si][0], x, 2, 2, 1, 1, 1, 1);
        x = ggml_cont(c, x);
        x = ggml_add(c, x, ggml_reshape_4d(c, st[si][1], 1, 1, C, 1));
        x = ggml_conv_2d(c, st[si][2], x, 1, 1, 0, 0, 1, 1);
        x = ggml_relu(c, ggml_add(c, x, ggml_reshape_4d(c, st[si][3], 1, 1, C, 1)));
    }
    const int64_t Fp = x->ne[0], Tp = x->ne[1];
    struct ggml_tensor *flat = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)), (int64_t)C * Fp, Tp);
    if (outmask) flat = ggml_mul(c, flat, outmask);
    return ggml_add(c, ggml_mul_mat(c, p->sub_out_w, flat), p->sub_out_b);
}

static struct ggml_tensor *to_heads(struct ggml_context *c, struct ggml_tensor *t, int dk, int H, int n) {
    return ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, t, dk, H, n), 0, 2, 1, 3));
}

static struct ggml_tensor *attention_full(parakeet_t *p, struct ggml_context *c, const player_t *L, struct ggml_tensor *xt, int T, struct ggml_tensor *pe,
                                          struct ggml_tensor *mask, struct ggml_tensor *const *mask_blocks, struct ggml_tensor *qmask) {
    const int D = p->hp.d, H = p->hp.n_heads, dk = D / H, P = 2 * T - 1;
    const float scale = 1.0f / sqrtf((float)dk);
    struct ggml_tensor *q = linear(c, L->q_w, L->q_b, xt), *k = linear(c, L->k_w, L->k_b, xt), *v = linear(c, L->v_w, L->v_b, xt);
    struct ggml_tensor *pp = ggml_mul_mat(c, L->pos_w, pe);
    struct ggml_tensor *qh = to_heads(c, q, dk, H, T), *kh = to_heads(c, k, dk, H, T), *vh = to_heads(c, v, dk, H, T), *ph = to_heads(c, pp, dk, H, P);
    struct ggml_tensor *qu = ggml_add(c, qh, ggml_reshape_3d(c, L->bias_u, dk, 1, H)), *qv = ggml_add(c, qh, ggml_reshape_3d(c, L->bias_v, dk, 1, H));
    struct ggml_tensor *vtk = ggml_cont(c, ggml_permute(c, vh, 1, 0, 2, 3));
    struct ggml_tensor *ctxh = NULL;
    if (T <= P_WHOLE_FRAMES) {
        struct ggml_tensor *ac = ggml_mul_mat(c, kh, qu);
        struct ggml_tensor *bd = ggml_mul_mat(c, ph, qv);
        bd = ggml_pad_ext(c, bd, 1, 0, 0, 0, 0, 0, 0, 0);
        bd = ggml_reshape_3d(c, bd, T, 2 * T, H);
        bd = ggml_cont(c, ggml_view_3d(c, bd, T, 2 * T - 1, H, bd->nb[1], bd->nb[2], bd->nb[1]));
        bd = ggml_reshape_3d(c, bd, 2 * T - 1, T, H);
        bd = ggml_cont(c, ggml_view_3d(c, bd, T, T, H, bd->nb[1], bd->nb[2], 0));
        struct ggml_tensor *attn = ggml_soft_max_ext(c, ggml_add(c, ac, bd), mask, scale, 0.0f);
        ctxh = ggml_mul_mat(c, vtk, attn);
    } else
        for (int q0 = 0; q0 < T; q0 += P_QUERY_BLOCK) {
            const int Q = T - q0 < P_QUERY_BLOCK ? T - q0 : P_QUERY_BLOCK, W = T + Q - 1;
            struct ggml_tensor *qub = ggml_cont(c, ggml_view_3d(c, qu, dk, Q, H, qu->nb[1], qu->nb[2], (size_t)q0 * qu->nb[1]));
            struct ggml_tensor *qvb = ggml_cont(c, ggml_view_3d(c, qv, dk, Q, H, qv->nb[1], qv->nb[2], (size_t)q0 * qv->nb[1]));
            struct ggml_tensor *phb = ggml_cont(c, ggml_view_3d(c, ph, dk, W, H, ph->nb[1], ph->nb[2], (size_t)(T - q0 - Q) * ph->nb[1]));
            struct ggml_tensor *ac = ggml_mul_mat(c, kh, qub);
            struct ggml_tensor *bd = ggml_mul_mat(c, phb, qvb);
            bd = ggml_cont(c, ggml_view_3d(c, bd, T, Q, H, (size_t)(W - 1) * bd->nb[0], bd->nb[2], (size_t)(Q - 1) * bd->nb[0]));
            struct ggml_tensor *attn = ggml_soft_max_ext(c, ggml_add(c, ac, bd), mask_blocks[q0 / P_QUERY_BLOCK], scale, 0.0f);
            struct ggml_tensor *cb = ggml_mul_mat(c, vtk, attn);
            ctxh = ctxh ? ggml_concat(c, ctxh, cb, 1) : cb;
        }
    struct ggml_tensor *merged = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, ctxh, 0, 2, 1, 3)), D, T);
    if (qmask) merged = ggml_mul(c, merged, qmask);
    return linear(c, L->o_w, L->o_b, merged);
}

static struct ggml_tensor *attention_local(parakeet_t *p, struct ggml_context *c, const player_t *L, struct ggml_tensor *xt, int T, struct ggml_tensor *pe,
                                           int W, struct ggml_tensor *mask, struct ggml_tensor *band01, struct ggml_tensor *qmask) {
    const int D = p->hp.d, H = p->hp.n_heads, dk = D / H, P = 2 * W + 1, al = W, ar = W;
    const float scale = 1.0f / sqrtf((float)dk);
    const int C = al + ar < 1 ? 1 : al + ar, G = (T + C - 1) / C, Tp = G * C, Lk = (C + P - 1) * G;
    struct ggml_tensor *q = linear(c, L->q_w, L->q_b, xt), *k = linear(c, L->k_w, L->k_b, xt), *v = linear(c, L->v_w, L->v_b, xt);
    struct ggml_tensor *pp = ggml_mul_mat(c, L->pos_w, pe);
    struct ggml_tensor *qh = to_heads(c, q, dk, H, T), *kh = to_heads(c, k, dk, H, T), *vh = to_heads(c, v, dk, H, T), *php = to_heads(c, pp, dk, H, P);
    struct ggml_tensor *qu = ggml_add(c, qh, ggml_reshape_3d(c, L->bias_u, dk, 1, H)), *qv = ggml_add(c, qh, ggml_reshape_3d(c, L->bias_v, dk, 1, H));
    struct ggml_tensor *qu_p = Tp > T ? ggml_pad_ext(c, qu, 0, 0, 0, Tp - T, 0, 0, 0, 0) : qu;
    struct ggml_tensor *qu_c = ggml_reshape_4d(c, qu_p, dk, C, G, H);
    struct ggml_tensor *kpad = ggml_pad_ext(c, kh, 0, 0, al, ar, 0, 0, 0, 0);
    if (Lk > (int)kpad->ne[1]) kpad = ggml_pad_ext(c, kpad, 0, 0, 0, Lk - (int)kpad->ne[1], 0, 0, 0, 0);
    struct ggml_tensor *kchunk = ggml_cont(c, ggml_view_4d(c, kpad, dk, C + P - 1, G, H, kpad->nb[1], (size_t)C * kpad->nb[1], kpad->nb[2], 0));
    struct ggml_tensor *sc = ggml_mul_mat(c, kchunk, qu_c);
    struct ggml_tensor *acb = ggml_cont(c, ggml_view_4d(c, sc, P, C, G, H, (size_t)(C + P) * sc->nb[0], sc->nb[2], sc->nb[3], 0));
    acb = ggml_reshape_3d(c, acb, P, Tp, H);
    struct ggml_tensor *ac = Tp > T ? ggml_view_3d(c, acb, P, T, H, acb->nb[1], acb->nb[2], 0) : acb;
    struct ggml_tensor *bd = ggml_mul_mat(c, php, qv);
    struct ggml_tensor *prob = ggml_soft_max_ext(c, ggml_add(c, ac, bd), mask, scale, 0.0f);
    struct ggml_tensor *prob_p = Tp > T ? ggml_pad_ext(c, prob, 0, 0, 0, Tp - T, 0, 0, 0, 0) : prob;
    struct ggml_tensor *prob_c = ggml_reshape_4d(c, prob_p, P, C, G, H);
    struct ggml_tensor *probpad = ggml_pad_ext(c, prob_c, 0, C, 0, 0, 0, 0, 0, 0);
    struct ggml_tensor *pfull = ggml_cont(c, ggml_view_4d(c, probpad, C + P - 1, C, G, H, (size_t)(C + P - 1) * probpad->nb[0], probpad->nb[2], probpad->nb[3], 0));
    pfull = ggml_mul(c, pfull, band01);
    struct ggml_tensor *vpad = ggml_pad_ext(c, vh, 0, 0, al, ar, 0, 0, 0, 0);
    if (Lk > (int)vpad->ne[1]) vpad = ggml_pad_ext(c, vpad, 0, 0, 0, Lk - (int)vpad->ne[1], 0, 0, 0, 0);
    struct ggml_tensor *vpt = ggml_cont(c, ggml_permute(c, vpad, 1, 0, 2, 3));
    struct ggml_tensor *vchunk = ggml_cont(c, ggml_view_4d(c, vpt, C + P - 1, dk, G, H, vpt->nb[1], (size_t)C * vpt->nb[0], vpt->nb[2], 0));
    struct ggml_tensor *cc = ggml_reshape_3d(c, ggml_mul_mat(c, vchunk, pfull), dk, Tp, H);
    struct ggml_tensor *context = Tp > T ? ggml_view_3d(c, cc, dk, T, H, cc->nb[1], cc->nb[2], 0) : cc;
    struct ggml_tensor *merged = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, context, 0, 2, 1, 3)), D, T);
    if (qmask) merged = ggml_mul(c, merged, qmask);
    return linear(c, L->o_w, L->o_b, merged);
}

static struct ggml_tensor *conv_module(parakeet_t *p, struct ggml_context *c, const player_t *L, struct ggml_tensor *x, int T, struct ggml_tensor *tmask) {
    const int D = p->hp.d, pad = (p->hp.conv_k - 1) / 2;
    struct ggml_tensor *y = linear(c, ggml_reshape_2d(c, L->pw1_w, D, 2 * D), L->pw1_b, x);
    struct ggml_tensor *a = ggml_view_2d(c, y, D, T, y->nb[1], 0), *b = ggml_view_2d(c, y, D, T, y->nb[1], (size_t)D * y->nb[0]);
    struct ggml_tensor *glu = ggml_mul(c, ggml_cont(c, a), ggml_sigmoid(c, ggml_cont(c, b)));
    if (tmask) glu = ggml_mul(c, glu, tmask);
    struct ggml_tensor *glu_tc = ggml_cont(c, ggml_transpose(c, glu));
    struct ggml_tensor *nb4 = ggml_reshape_4d(c, glu_tc, glu_tc->ne[0], 1, glu_tc->ne[1], 1);
    struct ggml_tensor *ic = ggml_im2col(c, L->dw_w, nb4, 1, 0, pad, 0, 1, 0, false, GGML_TYPE_F32);
    struct ggml_tensor *r2 = ggml_mul_mat(c, ic, L->dw_w);
    struct ggml_tensor *dw = ggml_reshape_2d(c, ggml_reshape_3d(c, r2, r2->ne[0], r2->ne[2], 1), T, D);
    struct ggml_tensor *dwt = ggml_cont(c, ggml_transpose(c, dw));
    if (L->dw_b) dwt = ggml_add(c, dwt, L->dw_b);
    struct ggml_tensor *normed = p->hp.conv_layer_norm ? layer_norm(c, dwt, L->bn_w, L->bn_b) : ggml_add(c, ggml_mul(c, dwt, L->bn_scale), L->bn_shift);
    normed = ggml_silu(c, normed);
    return linear(c, ggml_reshape_2d(c, L->pw2_w, D, D), L->pw2_b, normed);
}

static struct ggml_tensor *feed_forward(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w1, struct ggml_tensor *b1, struct ggml_tensor *w2,
                                        struct ggml_tensor *b2) {
    return linear(c, w2, b2, ggml_silu(c, linear(c, w1, b1, x)));
}

static struct ggml_tensor *conformer(parakeet_t *p, struct ggml_context *c, const player_t *L, struct ggml_tensor *x, int T, struct ggml_tensor *pe, int W,
                                     struct ggml_tensor *mask, struct ggml_tensor *const *mask_blocks, struct ggml_tensor *band01, struct ggml_tensor *tmask) {
    struct ggml_tensor *h = feed_forward(c, layer_norm(c, x, L->ff1_nw, L->ff1_nb), L->ff1_w1, L->ff1_b1, L->ff1_w2, L->ff1_b2);
    struct ggml_tensor *r = ggml_add(c, x, ggml_scale(c, h, 0.5f));
    struct ggml_tensor *ai = layer_norm(c, r, L->att_nw, L->att_nb);
    r = ggml_add(c, r, W > 0 ? attention_local(p, c, L, ai, T, pe, W, mask, band01, tmask) : attention_full(p, c, L, ai, T, pe, mask, mask_blocks, tmask));
    r = ggml_add(c, r, conv_module(p, c, L, layer_norm(c, r, L->conv_nw, L->conv_nb), T, tmask));
    h = feed_forward(c, layer_norm(c, r, L->ff2_nw, L->ff2_nb), L->ff2_w1, L->ff2_b1, L->ff2_w2, L->ff2_b2);
    r = ggml_add(c, r, ggml_scale(c, h, 0.5f));
    return layer_norm(c, r, L->out_nw, L->out_nb);
}

static int ep_room(parakeet_t *p, int frames, char *why, size_t why_len) {
    if (p->ep && frames <= p->ep_cap) return 0;
    steps_free(p);
    int cap = 4096;
    while (cap < frames) cap *= 2;
    struct ggml_init_params ip = {ggml_tensor_overhead() * 2, NULL, true};
    p->ectx = ggml_init(ip);
    p->ep = ggml_new_tensor_2d(p->ectx, GGML_TYPE_F32, p->hp.joint_h, cap);
    p->ebuf = ggml_backend_alloc_ctx_tensors(p->ectx, p->card);
    if (!p->ebuf) { say(why, why_len, "the card has no room for the joint's %d frames", frames); return -1; }
    p->ep_cap = cap;
    return 0;
}

static int encode(parakeet_t *p, const float *feats, int T, int *Tp_out, char *why, size_t why_len) {
    const php_t *hp = &p->hp;
    const int D = hp->d, M = hp->n_mels;
    const int Tp = subsample_len(T), vo = valid_out_len(T - 1), valid = vo > Tp ? Tp : vo;
    *Tp_out = Tp;
    if (ep_room(p, Tp, why, why_len) != 0) return -1;
    float *x0 = NULL;
    if (Tp > P_WHOLE_FRAMES) {
        const int tile = P_SUB_TILE, halo = 64;
        x0 = malloc(sizeof(float) * (size_t)D * Tp);
        if (!x0) { say(why, why_len, "no memory for the subsampling's frames"); return -1; }
        for (int os = 0; os < Tp; os += tile) {
            const int oe = os + tile < Tp ? os + tile : Tp;
            int ws = 8 * os - halo, we = 8 * oe + halo;
            if (ws < 0) ws = 0;
            if (we > T) we = T;
            const int Lw = we - ws, Tpw = subsample_len(Lw);
            pins_t ps = {0};
            struct ggml_context *c = graph_ctx();
            struct ggml_cgraph *gf = ggml_new_graph_custom(c, P_MAX_NODES, false);
            const int64_t ne[4] = {M, Lw, 1, 1};
            struct ggml_tensor *x = input(c, &ps, GGML_TYPE_F32, 4, ne, feats + (size_t)ws * M, sizeof(float) * (size_t)Lw * M);
            struct ggml_tensor *y = subsampling(p, c, x, NULL);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
            float *wo = host_f32(&ps, (size_t)D * Tpw);
            const int rc = run(p, gf, &ps, y, wo, sizeof(float) * (size_t)D * Tpw);
            if (rc == 0)
                for (int o = os; o < oe; o++) memcpy(x0 + (size_t)o * D, o < valid ? wo + (size_t)(o - ws / 8) * D : p->sub_bias, sizeof(float) * (size_t)D);
            ggml_free(c);
            pins_free(&ps);
            if (rc) { free(x0); say(why, why_len, "the subsampling's pass failed on the card"); return -1; }
        }
    }
    const int W = Tp > P_LOCAL_THRESHOLD ? P_LOCAL_WINDOW : -1, P = W > 0 ? 2 * W + 1 : 2 * Tp - 1;
    pins_t ps = {0};
    struct ggml_context *c = graph_ctx();
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, P_MAX_NODES, false);
    struct ggml_tensor *tmask = NULL, *x;
    if (valid < Tp) {
        float *m = host_f32(&ps, (size_t)Tp);
        for (int t = 0; t < Tp; t++) m[t] = t < valid ? 1.0f : 0.0f;
        const int64_t ne[2] = {1, Tp};
        tmask = input(c, &ps, GGML_TYPE_F32, 2, ne, m, sizeof(float) * (size_t)Tp);
    }
    if (x0) {
        ps.host[ps.n_host++] = x0;
        const int64_t ne[2] = {D, Tp};
        x = input(c, &ps, GGML_TYPE_F32, 2, ne, x0, sizeof(float) * (size_t)D * Tp);
    } else {
        const int64_t ne[4] = {M, T, 1, 1};
        x = input(c, &ps, GGML_TYPE_F32, 4, ne, feats, sizeof(float) * (size_t)T * M);
        x = subsampling(p, c, x, tmask);
        if (x->ne[1] != Tp) { ggml_free(c), pins_free(&ps); say(why, why_len, "the subsampling gave %lld frames, not %d", (long long)x->ne[1], Tp); return -1; }
    }
    if (hp->xscaling) x = ggml_scale(c, x, sqrtf((float)D));
    float *pe_h = host_f32(&ps, (size_t)P * D);
    if (W > 0) rel_pos(W, W, D, pe_h);
    else rel_pos(Tp - 1, Tp - 1, D, pe_h);
    const int64_t pe_ne[2] = {D, P};
    struct ggml_tensor *pe = input(c, &ps, GGML_TYPE_F32, 2, pe_ne, pe_h, sizeof(float) * (size_t)P * D);
    struct ggml_tensor *mask = NULL, *band01 = NULL, *mask_blocks[(P_LOCAL_THRESHOLD + P_QUERY_BLOCK - 1) / P_QUERY_BLOCK] = {0};
    if (W > 0) {
        float *mh = host_f32(&ps, (size_t)P * Tp);
        for (int t = 0; t < Tp; t++) {
            const int dead = t - W >= valid;
            for (int q = 0; q < P; q++) {
                const int key = t - W + q;
                mh[(size_t)t * P + q] = dead || (key >= 0 && key < valid) ? 0.0f : -INFINITY;
            }
        }
        const int64_t mne[2] = {P, Tp};
        mask = input(c, &ps, GGML_TYPE_F32, 2, mne, mh, sizeof(float) * (size_t)P * Tp);
        const int C = 2 * W;
        float *b01 = host_f32(&ps, (size_t)(C + P - 1) * C);
        for (int i = 0; i < C; i++)
            for (int j = 0; j < C + P - 1; j++) b01[(size_t)i * (C + P - 1) + j] = j - i >= 0 && j - i < P ? 1.0f : 0.0f;
        const int64_t bne[2] = {C + P - 1, C};
        band01 = input(c, &ps, GGML_TYPE_F32, 2, bne, b01, sizeof(float) * (size_t)(C + P - 1) * C);
    } else {
        float *mh = host_f32(&ps, (size_t)Tp * Tp);
        for (int qi = 0; qi < Tp; qi++)
            for (int kj = 0; kj < Tp; kj++) mh[(size_t)qi * Tp + kj] = qi >= valid || kj < valid ? 0.0f : -INFINITY;
        if (Tp <= P_WHOLE_FRAMES) {
            const int64_t mne[2] = {Tp, Tp};
            mask = input(c, &ps, GGML_TYPE_F32, 2, mne, mh, sizeof(float) * (size_t)Tp * Tp);
        } else
            for (int q0 = 0; q0 < Tp; q0 += P_QUERY_BLOCK) {
                const int Q = Tp - q0 < P_QUERY_BLOCK ? Tp - q0 : P_QUERY_BLOCK;
                const int64_t mne[2] = {Tp, Q};
                mask_blocks[q0 / P_QUERY_BLOCK] = input(c, &ps, GGML_TYPE_F32, 2, mne, mh + (size_t)q0 * Tp, sizeof(float) * (size_t)Q * Tp);
            }
    }
    for (int il = 0; il < hp->n_layers; il++) x = conformer(p, c, &p->L[il], x, Tp, pe, W, mask, mask_blocks, band01, tmask);
    struct ggml_tensor *ep = ggml_add(c, ggml_mul_mat(c, p->j_enc_w, x), p->j_enc_b);
    ggml_build_forward_expand(gf, ggml_cpy(c, ep, ggml_view_2d(c, p->ep, hp->joint_h, Tp, p->ep->nb[1], 0)));
    const int rc = run(p, gf, &ps, NULL, NULL, 0);
    ggml_free(c);
    pins_free(&ps);
    if (rc) { say(why, why_len, "the encoder's pass failed on the card (%d frames)", Tp); return -1; }
    return 0;
}

static struct ggml_tensor *joint(parakeet_t *p, struct ggml_context *c, struct ggml_tensor *g, struct ggml_tensor *t_idx) {
    struct ggml_tensor *ep = ggml_get_rows(c, p->ep, t_idx);
    struct ggml_tensor *pp = ggml_add(c, ggml_mul_mat(c, p->j_pred_w, g), p->j_pred_b);
    struct ggml_tensor *f = ggml_relu(c, ggml_add(c, ep, pp));
    return ggml_add(c, ggml_mul_mat(c, p->j_out_w, f), p->j_out_b);
}

static int steps_make(parakeet_t *p, char *why, size_t why_len) {
    if (p->sctx) return 0;
    const php_t *hp = &p->hp;
    const int H = hp->pred_h, NL = hp->pred_layers;
    struct ggml_init_params ip = {ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(256, false) * 4, NULL, true};
    p->sctx = ggml_init(ip);
    struct ggml_context *c = p->sctx;
    p->idx = ggml_new_tensor_1d(c, GGML_TYPE_I32, 2);
    ggml_set_input(p->idx);
    for (int s = 0; s < 2; s++)
        for (int l = 0; l < NL; l++) p->h[s][l] = ggml_new_tensor_1d(c, GGML_TYPE_F32, H), p->c[s][l] = ggml_new_tensor_1d(c, GGML_TYPE_F32, H);
    struct ggml_tensor *tok = ggml_view_1d(c, p->idx, 1, 0), *frame = ggml_view_1d(c, p->idx, 1, sizeof(int32_t));
    for (int a = 0; a < 2; a++) {
        const int b = 1 - a;
        p->gp[a] = ggml_new_graph_custom(c, 256, false);
        struct ggml_tensor *layer_in = ggml_get_rows(c, p->embed, tok), *top = NULL;
        for (int l = 0; l < NL; l++) {
            struct ggml_tensor *z = ggml_add(c, ggml_add(c, ggml_mul_mat(c, p->wih[l], layer_in), p->bih[l]),
                                             ggml_add(c, ggml_mul_mat(c, p->whh[l], p->h[a][l]), p->bhh[l]));
            struct ggml_tensor *ig = ggml_sigmoid(c, ggml_cont(c, ggml_view_1d(c, z, H, 0)));
            struct ggml_tensor *fg = ggml_sigmoid(c, ggml_cont(c, ggml_view_1d(c, z, H, (size_t)H * sizeof(float))));
            struct ggml_tensor *gg = ggml_tanh(c, ggml_cont(c, ggml_view_1d(c, z, H, (size_t)2 * H * sizeof(float))));
            struct ggml_tensor *og = ggml_sigmoid(c, ggml_cont(c, ggml_view_1d(c, z, H, (size_t)3 * H * sizeof(float))));
            struct ggml_tensor *c_out = ggml_add(c, ggml_mul(c, fg, p->c[a][l]), ggml_mul(c, ig, gg));
            struct ggml_tensor *h_out = ggml_mul(c, og, ggml_tanh(c, c_out));
            ggml_build_forward_expand(p->gp[a], ggml_cpy(c, c_out, p->c[b][l]));
            ggml_build_forward_expand(p->gp[a], ggml_cpy(c, h_out, p->h[b][l]));
            layer_in = h_out, top = h_out;
        }
        p->lp[a] = joint(p, c, top, frame);
        ggml_build_forward_expand(p->gp[a], p->lp[a]);
        p->gj[a] = ggml_new_graph_custom(c, 256, false);
        p->lj[a] = joint(p, c, p->h[b][NL - 1], frame);
        ggml_build_forward_expand(p->gj[a], p->lj[a]);
    }
    p->sbuf = ggml_backend_alloc_ctx_tensors(c, p->card);
    if (!p->sbuf) { ggml_free(p->sctx), p->sctx = NULL; say(why, why_len, "the card has no room for the decoder's step"); return -1; }
    return 0;
}

static int argmax(const float *a, int n) {
    int best = 0;
    float bv = a[0];
    for (int i = 1; i < n; i++)
        if (a[i] > bv) bv = a[i], best = i;
    return best;
}

static float max_prob_conf(const float *a, int n, int k) {
    float mx = a[0];
    for (int i = 1; i < n; i++)
        if (a[i] > mx) mx = a[i];
    double den = 0.0;
    for (int i = 0; i < n; i++) den += exp((double)a[i] - (double)mx);
    const double pm = exp((double)a[k] - (double)mx) / den, N = (double)n;
    return (float)((N * pm - 1.0) / (N - 1.0));
}

static double t_step;
static int n_steps;

static int tdt_greedy(parakeet_t *p, int Tp, ptok_t **out, int *n_out, char *why, size_t why_len) {
    const php_t *hp = &p->hp;
    const int V = hp->vocab + 1 + hp->n_dur, n_tok = hp->vocab + 1;
    *out = NULL, *n_out = 0;
    if (steps_make(p, why, why_len) != 0) return -1;
    for (int s = 0; s < 2; s++)
        for (int l = 0; l < hp->pred_layers; l++) ggml_backend_tensor_memset(p->h[s][l], 0, 0, ggml_nbytes(p->h[s][l])), ggml_backend_tensor_memset(p->c[s][l], 0, 0, ggml_nbytes(p->c[s][l]));
    float *logits = malloc(sizeof(float) * (size_t)V);
    int cap = 256, n = 0;
    ptok_t *toks = malloc(sizeof(ptok_t) * (size_t)cap);
    int committed = 0, emitted_any = 0, last = hp->blank, g_valid = 0, t = 0, rc = 0;
    const double t0 = now_ms();
    while (t < Tp && rc == 0) {
        int symbols = 0, need_loop = 1, skip = 0, blank_dur0 = 0;
        while (need_loop && symbols < hp->max_symbols) {
            const int32_t idx[2] = {emitted_any ? last : hp->blank, t};
            ggml_backend_tensor_set(p->idx, idx, 0, sizeof(idx));
            struct ggml_cgraph *gf;
            struct ggml_tensor *lt;
            if (!g_valid) gf = p->gp[committed], lt = p->lp[committed], g_valid = 1;
            else gf = p->gj[committed], lt = p->lj[committed];
            if (ggml_backend_graph_compute(p->card, gf) != GGML_STATUS_SUCCESS) { rc = -1; say(why, why_len, "the decoder's step failed on the card"); break; }
            ggml_backend_tensor_get(lt, logits, 0, sizeof(float) * (size_t)V);
            n_steps++;
            const int k = argmax(logits, n_tok), dk = argmax(logits + n_tok, hp->n_dur);
            skip = hp->dur[dk];
            if (k != hp->blank) {
                if (n == cap) cap *= 2, toks = realloc(toks, sizeof(ptok_t) * (size_t)cap);
                toks[n++] = (ptok_t){k, t, skip, max_prob_conf(logits, n_tok, k)};
                last = k, committed = 1 - committed, emitted_any = 1, g_valid = 0;
            }
            symbols++;
            t += skip;
            need_loop = skip == 0;
            if (k == hp->blank && skip == 0) {
                t += 1, blank_dur0 = 1;
                break;
            }
        }
        if (!blank_dur0 && symbols == hp->max_symbols) t += 1;
    }
    t_step += now_ms() - t0;
    free(logits);
    if (rc) { free(toks); return -1; }
    *out = toks, *n_out = n;
    return 0;
}

typedef struct {
    char *s;
    size_t n, cap;
} sb_t;

static void sb_add(sb_t *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) b->cap = (b->n + n + 1) * 2, b->s = realloc(b->s, b->cap);
    memcpy(b->s + b->n, s, n), b->n += n, b->s[b->n] = 0;
}

static char *detok(const parakeet_t *p, const ptok_t *t, const int *ix, int n, int lead) {
    sb_t b = {0};
    sb_add(&b, "", 0);
    for (int i = 0; i < n; i++) {
        const int id = t[ix ? ix[i] : i].id;
        if (id < 0 || id >= p->n_pieces) continue;
        for (const char *s = p->piece[id]; *s;) {
            if (starts_meta(s)) sb_add(&b, " ", 1), s += 3;
            else sb_add(&b, s, 1), s++;
        }
    }
    if (lead && b.s[0] == ' ') memmove(b.s, b.s + 1, b.n--);
    return b.s;
}

static int is_punct_text(const parakeet_t *p, const char *s) { return s[0] && !s[1] && strcmp(s, " ") && p->punct[(unsigned char)s[0]]; }

static void words_free(pword_t *w, int n) {
    for (int i = 0; i < n; i++) free(w[i].text);
    free(w);
}

static int group_words(const parakeet_t *p, const ptok_t *tk, int n, float frame_sec, pword_t **out) {
    *out = NULL;
    if (n == 0) return 0;
    char **text = calloc((size_t)n, sizeof(char *));
    int *start = malloc(sizeof(int) * (size_t)n), *end = malloc(sizeof(int) * (size_t)n), *built = malloc(sizeof(int) * (size_t)n);
    const char **tok = malloc(sizeof(char *) * (size_t)n);
    for (int i = 0; i < n; i++) {
        tok[i] = tk[i].id >= 0 && tk[i].id < p->n_pieces ? p->piece[tk[i].id] : "";
        const int one = i;
        text[i] = detok(p, tk, &one, 1, 1);
        start[i] = tk[i].frame, end[i] = tk[i].frame + tk[i].span;
    }
    for (int i = 1; i < n; i++)
        if (text[i][0]) {
            const char first[2] = {text[i][0], 0};
            if (is_punct_text(p, first)) start[i] = end[i - 1], end[i] = start[i];
        }
    int cap = 16, nw = 0, nb = 0, prev = 0;
    pword_t *w = malloc(sizeof(pword_t) * (size_t)cap);
#define FLUSH(first_start)                                                                                          \
    do {                                                                                                            \
        if (nw == cap) cap *= 2, w = realloc(w, sizeof(pword_t) * (size_t)cap);                                     \
        float mc = 1.0f;                                                                                            \
        for (int q = 0; q < nb; q++) mc = tk[built[q]].conf < mc ? tk[built[q]].conf : mc;                          \
        w[nw++] = (pword_t){detok(p, tk, built, nb, 1), (float)(first_start) * frame_sec, (float)end[built[nb - 1]] * frame_sec, mc, built[0], built[nb - 1]}; \
    } while (0)
    for (int i = 0; i < n; i++) {
        const char *ct = text[i], *tt = tok[i];
        const int curr_punct = is_punct_text(p, ct);
        const char *next = "";
        for (int j = i; !next[0] && j < n - 1;) {
            j++;
            if (strcmp(text[j], " ")) next = text[j];
        }
        const int next_punct = next[0] && is_punct_text(p, next);
        const int word_start = strcmp(tt, ct) || (!strcmp(ct, " ") && !next_punct);
        if (word_start && !curr_punct) {
            if (nb) FLUSH(start[prev]);
            nb = 0;
            if (strcmp(ct, " ")) built[nb++] = i, prev = i;
        } else if (curr_punct && !nb && nw) {
            pword_t *lw = &w[nw - 1];
            lw->end = (float)end[i] * frame_sec;
            size_t ln = strlen(lw->text);
            if (ln && lw->text[ln - 1] == ' ') lw->text[--ln] = 0;
            lw->text = realloc(lw->text, ln + strlen(ct) + 1);
            strcat(lw->text, ct);
            if (tk[i].conf < lw->conf) lw->conf = tk[i].conf;
            lw->tok_last = i;
        } else if (curr_punct && nb) {
            const char *lt = tok[built[nb - 1]];
            if (!strcmp(lt, " ") || !strcmp(lt, "_") || !strcmp(lt, "\xe2\x96\x81")) nb--;
            built[nb++] = i;
        } else {
            if (!nb) prev = i;
            built[nb++] = i;
        }
    }
    if (nw) {
        w[0].start = (float)start[0] * frame_sec;
        if (nb) FLUSH(start[prev]);
    } else if (nb) {
        FLUSH(start[0]);
    }
#undef FLUSH
    for (int i = 0; i < n; i++) free(text[i]);
    free(text), free(start), free(end), free(built), free(tok);
    *out = w;
    return nw;
}

static void add_line(ag_heard *out, int64_t t0, int64_t t1, char *text) {
    out->lines = realloc(out->lines, sizeof(ag_heard_line) * (size_t)(out->n + 1));
    out->lines[out->n++] = (ag_heard_line){t0, t1, text, 0.0f};
}

static int p_hear(void *pp, const float *pcm, int n, const ag_hear_ask *ask, ag_heard *out, char *why, size_t why_len) {
    parakeet_t *p = pp;
    const php_t *hp = &p->hp;
    if (ask->language[0] && strcmp(ask->language, "en")) {
        say(why, why_len, "this Parakeet hears English only, not \"%s\"", ask->language);
        return -1;
    }
    snprintf(out->language, sizeof(out->language), "en");
    const double t_all = now_ms();
    t_step = 0, n_steps = 0, t_plan = t_set = t_comp = 0;
    float *feats = NULL;
    int T = 0, Tp = 0;
    double t_mel = now_ms();
    if (log_mel(p, pcm, n, &feats, &T, why, why_len) != 0) return -1;
    t_mel = now_ms() - t_mel;
    if (T <= 0) return 0;
    double t_enc = now_ms();
    const int rc_enc = encode(p, feats, T, &Tp, why, why_len);
    free(feats);
    if (rc_enc != 0) return -1;
    t_enc = now_ms() - t_enc;
    ptok_t *all = NULL;
    int n_all = 0;
    if (tdt_greedy(p, Tp, &all, &n_all, why, why_len) != 0) return -1;
    ptok_t *tk = malloc(sizeof(ptok_t) * (size_t)(n_all ? n_all : 1));
    int nt = 0;
    for (int i = 0; i < n_all; i++) {
        const int id = all[i].id;
        if (id >= 0 && id < p->n_pieces && is_special_piece(p->piece[id])) {
            if (nt && tk[nt - 1].id >= 0 && tk[nt - 1].id < p->n_pieces && !strcmp(p->piece[tk[nt - 1].id], "\xe2\x96\x81")) nt--;
            continue;
        }
        tk[nt++] = all[i];
    }
    free(all);
    const float frame_sec = (float)hp->hop * (float)hp->sub_factor / (float)hp->rate;
    pword_t *w = NULL;
    const int nw = group_words(p, tk, nt, frame_sec, &w);
    if (getenv("AG_HEAR_WORDS")) {
        for (int i = 0; i < nw; i++) fprintf(stderr, "AG_HEAR_WORDS %s\t%.3f\t%.3f\t%.4f\n", w[i].text, w[i].start, w[i].end, w[i].conf);
        for (int i = 0; i < nt; i++) fprintf(stderr, "AG_HEAR_TOKENS %d\t%.3f\t%.4f\n", tk[i].id, (float)tk[i].frame * frame_sec, tk[i].conf);
    }
    int from = 0;
    for (int i = 0, first = 0; i < nw; i++) {
        const size_t ln = strlen(w[i].text);
        const char last = ln ? w[i].text[ln - 1] : 0;
        if (!(last == '.' || last == '?' || last == '!') && i != nw - 1) continue;
        const int to = i == nw - 1 ? nt - 1 : w[i].tok_last;
        char *text = detok(p, tk + from, NULL, to - from + 1, 0);
        add_line(out, llround((double)w[first].start * 100.0), llround((double)w[i].end * 100.0), text);
        from = to + 1, first = i + 1;
    }
    words_free(w, nw);
    free(tk);
    if (getenv("AG_HEAR_TIMES"))
        fprintf(stderr, "AG_HEAR_TIMES whole %.1f ms: spectrum %.1f, encoder %.1f (%d frames, %d mel), decoder %.1f (%d steps); the card's graphs: planned "
                        "%.1f, inputs %.1f, computed %.1f\n", now_ms() - t_all, t_mel, t_enc, Tp, T, t_step, n_steps, t_plan, t_set, t_comp);
    return 0;
}

static const char *const P_LANGUAGES[] = {"en", NULL};

const ag_hear_family ag_hear_parakeet = {"parakeet", is_parakeet, p_open, p_hear, p_card_bytes, p_close, P_LANGUAGES, (8 * P_WHOLE_FRAMES - 1) * 160};
