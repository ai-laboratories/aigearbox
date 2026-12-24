#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jinja.h"

extern const char ag_g2p_model[], ag_g2p_model_end[];

#define D 128
#define FF 1024
#define V 63
#define MAXLEN 20

static const char *const GRAPHEMES = "____AIOWYbdfhijklmnpstuvwz'-.BCDEFGHJKLMNPQRSTUVXZacegoqrxy";
static const char *const PHONEMES[] = {"_", "_", "_", "_", "A", "I", "O", "W", "Y", "b", "d", "f", "h", "i", "j", "k", "l", "m", "n", "p",
                                       "s", "t", "u", "v", "w", "z", "æ", "ð", "ŋ", "ɑ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɹ", "ɾ", "ʃ", "ʊ",
                                       "ʌ", "ʒ", "ʔ", "ʤ", "ʧ", "ˈ", "ˌ", "θ", "ᵊ", "ᵻ"};
#define N_PHONEMES (int)(sizeof(PHONEMES) / sizeof(PHONEMES[0]))

typedef struct { const float *w, *b; } lin_t;
typedef struct { lin_t q, k, v, o; } att_t;
typedef struct { const float *g, *b; } ln_t;

static struct {
    int ok;
    const float *shared, *bias, *enc_pos, *dec_pos;
    ln_t enc_ln_emb, dec_ln_emb, enc_ln_att, enc_ln_ff, dec_ln_att, dec_ln_x, dec_ln_ff;
    att_t enc_att, dec_att, dec_x;
    lin_t enc_fc1, enc_fc2, dec_fc1, dec_fc2;
} M;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static const float *T(const jv *h, const char *data, const char *name, size_t want) {
    const jv *e = jv_get(h, name);
    const jv *off = e ? jv_get(e, "data_offsets") : NULL;
    if (!off || off->t != J_LIST || off->u.l.n != 2) return NULL;
    const long long a = off->u.l.a[0]->u.i, b = off->u.l.a[1]->u.i;
    if ((size_t)(b - a) != want * sizeof(float)) return NULL;
    return (const float *)(data + a);
}

static void load(void) {
    const char *f = ag_g2p_model;
    const size_t n = (size_t)(ag_g2p_model_end - ag_g2p_model);
    if (n < 8) return;
    uint64_t hl;
    memcpy(&hl, f, 8);
    if (8 + hl > n) return;
    jarena *a = jarena_new();
    char why[128];
    const jv *h = jv_from_json(a, f + 8, hl, why, sizeof(why));
    if (!h || h->t != J_MAP) return;
    const char *data = f + 8 + hl;
#define L(dst, nm, sz) if (!((dst) = T(h, data, nm, sz))) return
    L(M.shared, "model.shared.weight", (size_t)V * D);
    L(M.bias, "final_logits_bias", V);
    L(M.enc_pos, "model.encoder.embed_positions.weight", 66 * D);
    L(M.dec_pos, "model.decoder.embed_positions.weight", 66 * D);
    L(M.enc_ln_emb.g, "model.encoder.layernorm_embedding.weight", D); L(M.enc_ln_emb.b, "model.encoder.layernorm_embedding.bias", D);
    L(M.dec_ln_emb.g, "model.decoder.layernorm_embedding.weight", D); L(M.dec_ln_emb.b, "model.decoder.layernorm_embedding.bias", D);
    const char *pre[3] = {"model.encoder.layers.0.self_attn", "model.decoder.layers.0.self_attn", "model.decoder.layers.0.encoder_attn"};
    att_t *at[3] = {&M.enc_att, &M.dec_att, &M.dec_x};
    for (int i = 0; i < 3; i++) {
        char nm[128];
        lin_t *ls[4] = {&at[i]->q, &at[i]->k, &at[i]->v, &at[i]->o};
        const char *ps[4] = {"q_proj", "k_proj", "v_proj", "out_proj"};
        for (int j = 0; j < 4; j++) {
            snprintf(nm, sizeof(nm), "%s.%s.weight", pre[i], ps[j]); L(ls[j]->w, nm, D * D);
            snprintf(nm, sizeof(nm), "%s.%s.bias", pre[i], ps[j]); L(ls[j]->b, nm, D);
        }
    }
    L(M.enc_ln_att.g, "model.encoder.layers.0.self_attn_layer_norm.weight", D); L(M.enc_ln_att.b, "model.encoder.layers.0.self_attn_layer_norm.bias", D);
    L(M.enc_ln_ff.g, "model.encoder.layers.0.final_layer_norm.weight", D); L(M.enc_ln_ff.b, "model.encoder.layers.0.final_layer_norm.bias", D);
    L(M.dec_ln_att.g, "model.decoder.layers.0.self_attn_layer_norm.weight", D); L(M.dec_ln_att.b, "model.decoder.layers.0.self_attn_layer_norm.bias", D);
    L(M.dec_ln_x.g, "model.decoder.layers.0.encoder_attn_layer_norm.weight", D); L(M.dec_ln_x.b, "model.decoder.layers.0.encoder_attn_layer_norm.bias", D);
    L(M.dec_ln_ff.g, "model.decoder.layers.0.final_layer_norm.weight", D); L(M.dec_ln_ff.b, "model.decoder.layers.0.final_layer_norm.bias", D);
    L(M.enc_fc1.w, "model.encoder.layers.0.fc1.weight", (size_t)FF * D); L(M.enc_fc1.b, "model.encoder.layers.0.fc1.bias", FF);
    L(M.enc_fc2.w, "model.encoder.layers.0.fc2.weight", (size_t)D * FF); L(M.enc_fc2.b, "model.encoder.layers.0.fc2.bias", D);
    L(M.dec_fc1.w, "model.decoder.layers.0.fc1.weight", (size_t)FF * D); L(M.dec_fc1.b, "model.decoder.layers.0.fc1.bias", FF);
    L(M.dec_fc2.w, "model.decoder.layers.0.fc2.weight", (size_t)D * FF); L(M.dec_fc2.b, "model.decoder.layers.0.fc2.bias", D);
#undef L
    M.ok = 1;
}

static void linear(const lin_t *l, const float *x, float *y, int in, int out) {
    for (int o = 0; o < out; o++) {
        float acc = 0;
        const float *w = l->w + (size_t)o * in;
        for (int i = 0; i < in; i++) acc += w[i] * x[i];
        y[o] = acc + l->b[o];
    }
}

static void layernorm(float *x, const ln_t *ln) {
    float m = 0, v = 0;
    for (int i = 0; i < D; i++) m += x[i];
    m /= D;
    for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    v /= D;
    const float inv = 1.0f / sqrtf(v + 1e-5f);
    for (int i = 0; i < D; i++) x[i] = (x[i] - m) * inv * ln->g[i] + ln->b[i];
}

static void attention(const att_t *a, const float *xq, int nq, const float *xkv, int nk, int causal, float *out) {
    float *q = malloc(sizeof(float) * D * (size_t)nq), *k = malloc(sizeof(float) * D * (size_t)nk), *v = malloc(sizeof(float) * D * (size_t)nk);
    float ctx[D], *s = malloc(sizeof(float) * (size_t)nk);
    const float scale = 1.0f / sqrtf((float)D);
    for (int i = 0; i < nq; i++) { linear(&a->q, xq + (size_t)i * D, q + (size_t)i * D, D, D); for (int d = 0; d < D; d++) q[(size_t)i * D + d] *= scale; }
    for (int j = 0; j < nk; j++) linear(&a->k, xkv + (size_t)j * D, k + (size_t)j * D, D, D), linear(&a->v, xkv + (size_t)j * D, v + (size_t)j * D, D, D);
    for (int i = 0; i < nq; i++) {
        const int last = causal ? i : nk - 1;
        float mx = -INFINITY, sum = 0;
        for (int j = 0; j <= last; j++) {
            float acc = 0;
            for (int d = 0; d < D; d++) acc += q[(size_t)i * D + d] * k[(size_t)j * D + d];
            s[j] = acc;
            if (acc > mx) mx = acc;
        }
        for (int j = 0; j <= last; j++) s[j] = expf(s[j] - mx), sum += s[j];
        for (int d = 0; d < D; d++) ctx[d] = 0;
        for (int j = 0; j <= last; j++)
            for (int d = 0; d < D; d++) ctx[d] += (s[j] / sum) * v[(size_t)j * D + d];
        linear(&a->o, ctx, out + (size_t)i * D, D, D);
    }
    free(q), free(k), free(v), free(s);
}

static void ffn(const lin_t *f1, const lin_t *f2, float *x, float *tmp) {
    linear(f1, x, tmp, D, FF);
    for (int i = 0; i < FF; i++) tmp[i] = 0.5f * tmp[i] * (1.0f + erff(tmp[i] * 0.70710678118654752f));
    float y[D];
    linear(f2, tmp, y, FF, D);
    for (int i = 0; i < D; i++) x[i] += y[i];
}

int ag_g2p_word(const char *word, char **out) {
    pthread_once(&g_once, load);
    if (!M.ok) return -1;
    int ids[64], n = 0;
    ids[n++] = 1;
    for (const unsigned char *p = (const unsigned char *)word; *p && n < 62;) {
        int len = *p < 0x80 ? 1 : *p >= 0xF0 ? 4 : *p >= 0xE0 ? 3 : 2;
        int id = 3;
        if (len == 1) {
            const char *f = strchr(GRAPHEMES, *p);
            int last = -1;
            for (int i = 0; GRAPHEMES[i]; i++) if (GRAPHEMES[i] == (char)*p) last = i;
            if (f) id = last;
        }
        ids[n++] = id;
        for (int i = 0; i < len && *p; i++) p++;
    }
    ids[n++] = 2;
    if (n > 64) n = 64;
    float *enc = malloc(sizeof(float) * D * (size_t)n), *att = malloc(sizeof(float) * D * (size_t)n), *tmp = malloc(sizeof(float) * FF);
    for (int t = 0; t < n; t++) {
        for (int d = 0; d < D; d++) enc[(size_t)t * D + d] = M.shared[(size_t)ids[t] * D + d] + M.enc_pos[(size_t)(t + 2) * D + d];
        layernorm(enc + (size_t)t * D, &M.enc_ln_emb);
    }
    attention(&M.enc_att, enc, n, enc, n, 0, att);
    for (int t = 0; t < n; t++) {
        for (int d = 0; d < D; d++) enc[(size_t)t * D + d] += att[(size_t)t * D + d];
        layernorm(enc + (size_t)t * D, &M.enc_ln_att);
        ffn(&M.enc_fc1, &M.enc_fc2, enc + (size_t)t * D, tmp);
        layernorm(enc + (size_t)t * D, &M.enc_ln_ff);
    }
    int dec[MAXLEN], nd = 0;
    dec[nd++] = 1;
    float *h = malloc(sizeof(float) * D * MAXLEN), *a2 = malloc(sizeof(float) * D * MAXLEN), *x2 = malloc(sizeof(float) * D * MAXLEN);
    while (nd < MAXLEN) {
        for (int t = 0; t < nd; t++) {
            for (int d = 0; d < D; d++) h[(size_t)t * D + d] = M.shared[(size_t)dec[t] * D + d] + M.dec_pos[(size_t)(t + 2) * D + d];
            layernorm(h + (size_t)t * D, &M.dec_ln_emb);
        }
        attention(&M.dec_att, h, nd, h, nd, 1, a2);
        for (int t = 0; t < nd; t++) { for (int d = 0; d < D; d++) h[(size_t)t * D + d] += a2[(size_t)t * D + d]; layernorm(h + (size_t)t * D, &M.dec_ln_att); }
        attention(&M.dec_x, h, nd, enc, n, 0, x2);
        float *last = h + (size_t)(nd - 1) * D;
        for (int d = 0; d < D; d++) last[d] += x2[(size_t)(nd - 1) * D + d];
        layernorm(last, &M.dec_ln_x);
        ffn(&M.dec_fc1, &M.dec_fc2, last, tmp);
        layernorm(last, &M.dec_ln_ff);
        int best = 0;
        float bv = -INFINITY;
        for (int tk = 0; tk < V; tk++) {
            float acc = 0;
            for (int d = 0; d < D; d++) acc += last[d] * M.shared[(size_t)tk * D + d];
            acc += M.bias[tk];
            if (acc > bv) bv = acc, best = tk;
        }
        if (nd == MAXLEN - 1) best = 2;
        dec[nd++] = best;
        if (best == 2) break;
    }
    size_t cap = 128, len = 0;
    char *s = malloc(cap);
    s[0] = 0;
    for (int t = 1; t < nd; t++) {
        if (dec[t] <= 3 || dec[t] >= N_PHONEMES) continue;
        const size_t l = strlen(PHONEMES[dec[t]]);
        if (len + l + 1 > cap) cap = (len + l + 1) * 2, s = realloc(s, cap);
        memcpy(s + len, PHONEMES[dec[t]], l + 1), len += l;
    }
    free(enc), free(att), free(tmp), free(h), free(a2), free(x2);
    *out = s;
    return 0;
}
