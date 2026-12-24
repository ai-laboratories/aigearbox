#define _GNU_SOURCE
#include "aigearbox/decide.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "card_ram.h"
#include "model_internal.h"

#define DECIDE_NODES 8192
#define N_TYPES 3

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

typedef struct {
    int conv, n_head_kv, swa;
    struct ggml_tensor *attn_norm, *attn_norm_b, *in_proj, *conv_w, *out_proj, *q, *k, *v, *o, *o_b, *qn, *kn, *qkv, *qkv_b;
    struct ggml_tensor *ffn_norm, *ffn_norm_b, *up, *up_b, *gate, *down, *down_b;
} dlayer_t;

enum { ACT_GEGLU_ERF, ACT_GEGLU, ACT_SWIGLU, ACT_REGLU };

struct ag_decider {
    ag_model *m;
    int bert;
    int n_layer, n_dec, n_embd, n_head, head_dim, n_ctx, n_swa, act;
    float eps_rms, eps, freq_base, freq_base_swa;
    struct ggml_context *ctx;
    ggml_backend_buffer_t buf;
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    int flash;
    struct ggml_tensor *tok, *emb_norm, *out_norm, *types, *cls_norm, *cls_norm_b, *cls, *cls_b, *cls_out, *cls_out_b;
    dlayer_t *L;
};

static int key_at(const struct gguf_context *g, const char *k, int il, int *out) {
    const int64_t i = gguf_find_key(g, k);
    if (i < 0) return -1;
    enum gguf_type t = gguf_get_kv_type(g, i);
    const void *p = NULL;
    if (t == GGUF_TYPE_ARRAY) {
        t = gguf_get_arr_type(g, i);
        if ((size_t)il >= gguf_get_arr_n(g, i)) return -1;
        if (t != GGUF_TYPE_UINT32 && t != GGUF_TYPE_INT32) return -1;
        p = (const char *)gguf_get_arr_data(g, i) + (size_t)il * 4;
    }
    if (t == GGUF_TYPE_UINT32) *out = (int)(p ? *(const uint32_t *)p : gguf_get_val_u32(g, i));
    else if (t == GGUF_TYPE_INT32) *out = p ? *(const int32_t *)p : gguf_get_val_i32(g, i);
    else return -1;
    return 0;
}

static float key_f(const struct gguf_context *g, const char *k, float dflt) {
    const int64_t i = gguf_find_key(g, k);
    return i >= 0 && gguf_get_kv_type(g, i) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, i) : dflt;
}

int ag_decider_is(const ag_model *m) {
    int n = 0;
    if (m && !strcmp(m->arch, "modern-bert")) return key_at(m->gguf, "modern-bert.decision.block_count", 0, &n) == 0 && n > 0;
    if (!m || strcmp(m->arch, "lfm2") != 0) return 0;
    const int64_t kc = gguf_find_key(m->gguf, "lfm2.attention.causal");
    const int causal = !(kc >= 0 && gguf_get_kv_type(m->gguf, kc) == GGUF_TYPE_BOOL && !gguf_get_val_bool(m->gguf, kc));
    return key_at(m->gguf, "lfm2.decision.block_count", 0, &n) == 0 && n > 0 && !causal;
}

static struct ggml_tensor *take(ag_decider *d, const char *name) {
    const struct ggml_tensor *src = ggml_get_tensor(d->m->meta, name);
    if (!src) return NULL;
    struct ggml_tensor *t = ggml_dup_tensor(d->ctx, src);
    ggml_set_name(t, name);
    return t;
}

void ag_decider_close(ag_decider *d) {
    if (!d) return;
    if (d->sched) ggml_backend_sched_free(d->sched);
    if (d->buf) ggml_backend_buffer_free(d->buf);
    if (d->ctx) ggml_free(d->ctx);
    if (d->m && d->m->card == d->card) d->m->card = NULL;
    if (d->card) ggml_backend_free(d->card);
    if (d->cpu) ggml_backend_free(d->cpu);
    free(d->L);
    free(d);
}

size_t ag_decider_card_bytes(const ag_decider *d) { return d->buf ? ggml_backend_buffer_get_size(d->buf) : 0; }
int ag_decider_context(const ag_decider *d) { return d->n_ctx; }
int ag_decider_width(const ag_decider *d) { return d->n_embd; }

ag_decider *ag_decider_open(ag_model *m, int card_index, char *why, size_t why_len) {
    if (!ag_decider_is(m)) { say(why, why_len, "the model is not a decision encoder AIGearbox reads"); return NULL; }
    ag_decider *d = calloc(1, sizeof(*d));
    d->m = m, d->flash = -1, d->bert = !strcmp(m->arch, "modern-bert");
    const struct gguf_context *g = m->gguf;
    char kn[160];
#define K(s) (snprintf(kn, sizeof(kn), "%s.%s", m->arch, s), kn)
    if (key_at(g, K("block_count"), 0, &d->n_layer) || key_at(g, K("embedding_length"), 0, &d->n_embd) ||
        key_at(g, K("attention.head_count"), 0, &d->n_head) || key_at(g, K("decision.block_count"), 0, &d->n_dec) || d->n_head <= 0 ||
        d->n_embd % d->n_head || d->n_dec >= d->n_layer) {
        say(why, why_len, "its settings are not whole (%s's block_count, embedding_length, attention.head_count, decision.block_count)", m->arch);
        goto fail;
    }
    if (!d->bert) {
        int lc = 3;
        key_at(g, "lfm2.shortconv.l_cache", 0, &lc);
        if (lc != 3) { say(why, why_len, "its short convolutions hold %d taps; its decision layers read three", lc); goto fail; }
    }
    d->head_dim = d->n_embd / d->n_head;
    d->n_ctx = 512;
    key_at(g, K("context_length"), 0, &d->n_ctx);
    d->eps_rms = key_f(g, K("attention.layer_norm_rms_epsilon"), 1e-5f), d->eps = key_f(g, K("attention.layer_norm_epsilon"), 1e-5f);
    d->freq_base = key_f(g, K("rope.freq_base"), 10000.0f);
    d->freq_base_swa = key_f(g, K("rope.freq_base_swa"), d->freq_base);
    if (d->bert) {
        key_at(g, K("attention.sliding_window"), 0, &d->n_swa);
        const int64_t ka = gguf_find_key(g, K("hidden_activation"));
        const char *act = ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING ? gguf_get_val_str(g, ka) : "gelu";
        static const char *const erf[] = {"gelu", "gelu_python"}, *const tanh_[] = {"gelu_pytorch_tanh", "gelu_new", "gelu_fast", "gelu_accurate",
                                                                                     "gelu_python_tanh", "geglu"},
                                 *const silu[] = {"silu", "swish", "swiglu"};
        d->act = -1;
        for (int i = 0; i < 2; i++) if (!strcmp(act, erf[i])) d->act = ACT_GEGLU_ERF;
        for (int i = 0; i < 6; i++) if (!strcmp(act, tanh_[i])) d->act = ACT_GEGLU;
        for (int i = 0; i < 3; i++) if (!strcmp(act, silu[i])) d->act = ACT_SWIGLU;
        if (!strcmp(act, "reglu")) d->act = ACT_REGLU;
        if (ka < 0) d->act = ACT_GEGLU_ERF;
        if (d->act < 0) { say(why, why_len, "its feed-forward's activation %s is not a gated one this engine reads", act); goto fail; }
    }
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(24 * d->n_layer + 16), NULL, true};
    d->ctx = ggml_init(ip);
    d->L = calloc((size_t)d->n_layer, sizeof(dlayer_t));
    d->tok = take(d, "token_embd.weight"), d->types = take(d, "token_types.weight");
    if (d->bert) d->emb_norm = take(d, "token_embd_norm.weight"), d->out_norm = take(d, "output_norm.weight");
    else d->out_norm = take(d, "token_embd_norm.weight");
    d->cls_norm = take(d, "cls.norm.weight"), d->cls_norm_b = take(d, "cls.norm.bias"), d->cls = take(d, "cls.weight"), d->cls_b = take(d, "cls.bias");
    d->cls_out = take(d, "cls.output.weight"), d->cls_out_b = take(d, "cls.output.bias");
    int missing = !d->tok || !d->out_norm || (d->bert && !d->emb_norm) || !d->types || d->types->ne[1] != N_TYPES || !d->cls_norm || !d->cls_norm_b || !d->cls || !d->cls_b ||
                  !d->cls_out || !d->cls_out_b;
    char nm[96];
    for (int il = 0; il < d->n_layer && !missing; il++) {
        dlayer_t *L = &d->L[il];
        const int head = il >= d->n_layer - d->n_dec;
        if (key_at(g, K("attention.head_count_kv"), il, &L->n_head_kv)) L->n_head_kv = d->n_head;
#define T(field, s) (snprintf(nm, sizeof(nm), "blk.%d.%s", il, s), L->field = take(d, nm))
        T(attn_norm, "attn_norm.weight"), T(ffn_norm, "ffn_norm.weight"), T(up, "ffn_up.weight"), T(down, "ffn_down.weight");
        if (d->bert && !head) {
            if (d->n_swa > 0) {
                const int64_t kp = gguf_find_key(g, K("attention.sliding_window_pattern"));
                int pat = 3;
                if (kp >= 0 && gguf_get_kv_type(g, kp) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, kp) == GGUF_TYPE_BOOL)
                    L->swa = (size_t)il < gguf_get_arr_n(g, kp) && ((const int8_t *)gguf_get_arr_data(g, kp))[il];
                else {
                    key_at(g, K("attention.sliding_window_pattern"), 0, &pat);
                    L->swa = pat == 0 || il % pat != 0;
                }
            }
            T(qkv, "attn_qkv.weight"), T(o, "attn_output.weight");
            missing |= !L->qkv || !L->o || !L->ffn_norm || !L->up || !L->down || (il > 0 && !L->attn_norm);
            continue;
        }
        if (head) {
            T(attn_norm_b, "attn_norm.bias"), T(qkv, "attn_qkv.weight"), T(qkv_b, "attn_qkv.bias"), T(o, "attn_output.weight");
            T(o_b, "attn_output.bias"), T(ffn_norm_b, "ffn_norm.bias"), T(up_b, "ffn_up.bias"), T(down_b, "ffn_down.bias");
            missing |= !L->attn_norm_b || !L->qkv || !L->qkv_b || !L->o || !L->o_b || !L->ffn_norm_b || !L->up_b || !L->down_b;
        } else {
            T(gate, "ffn_gate.weight");
            L->conv = L->n_head_kv == 0;
            if (L->conv) {
                T(in_proj, "shortconv.in_proj.weight"), T(conv_w, "shortconv.conv.weight"), T(out_proj, "shortconv.out_proj.weight");
                missing |= !L->in_proj || !L->conv_w || !L->out_proj || L->conv_w->ne[0] != 3;
            } else {
                T(q, "attn_q.weight"), T(k, "attn_k.weight"), T(v, "attn_v.weight"), T(o, "attn_output.weight");
                T(qn, "attn_q_norm.weight"), T(kn, "attn_k_norm.weight");
                missing |= !L->q || !L->k || !L->v || !L->o || !L->qn || !L->kn;
            }
            missing |= !L->gate;
        }
#undef T
        missing |= !L->attn_norm || !L->ffn_norm || !L->up || !L->down;
    }
#undef K
    if (missing) { say(why, why_len, "it lacks a tensor a decision encoder needs (its layers, its token types, its scorer)"); goto fail; }
    ggml_backend_dev_t dev = ag_card_dev(card_index);
    if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card_index); goto fail; }
    d->card = ggml_backend_dev_init(dev, NULL);
    d->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    d->buf = ag_alloc_weights(d->ctx, d->card);
    if (!d->buf) { say(why, why_len, "the card has no room for the model (%s)", m->path); goto fail; }
    for (struct ggml_tensor *t = ggml_get_first_tensor(d->ctx); t; t = ggml_get_next_tensor(d->ctx, t)) {
        const struct ggml_tensor *src = ggml_get_tensor(m->meta, ggml_get_name(t));
        ggml_backend_tensor_set(t, src->data, 0, ggml_nbytes(src));
    }
    ggml_backend_t backends[2] = {d->card, d->cpu};
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(d->card), ggml_backend_cpu_buffer_type()};
    d->sched = ggml_backend_sched_new(backends, bufts, 2, DECIDE_NODES, false, true);
    m->card = d->card, m->hp.n_embd = d->n_embd, m->hp.n_deepstack = 0;
    return d;
fail:
    ag_decider_close(d);
    return NULL;
}

static struct ggml_tensor *attend(struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *q, struct ggml_tensor *k, struct ggml_tensor *v,
                                  struct ggml_tensor *mask, float scale, int flash, struct ggml_tensor **fa_node) {
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, v);
    struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *cur;
    if (flash) {
        struct ggml_tensor *vp = ggml_permute(c, v, 0, 2, 1, 3);
        cur = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (fa_node && !*fa_node) *fa_node = cur;
        return ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }
    struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
    struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), mask, scale, 0.0f);
    cur = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
    return ggml_cont_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
}

static struct ggml_tensor *lnorm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, struct ggml_tensor *b, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b);
}

typedef struct { struct ggml_tensor *media, *ids, *pos, *mask_enc, *mask_swa, *mask_head, *left, *right, *out_ids, *fa; } dinputs_t;

static struct ggml_tensor *gated(struct ggml_context *c, struct ggml_tensor *x, int act) {
    return act == ACT_GEGLU ? ggml_geglu(c, x) : act == ACT_SWIGLU ? ggml_swiglu(c, x) : act == ACT_REGLU ? ggml_reglu(c, x) : ggml_geglu_erf(c, x);
}

static struct ggml_tensor *bert_encoder(ag_decider *d, struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *cur, int n, int flash,
                                        dinputs_t *in) {
    const int E = d->n_embd, hd = d->head_dim, n_enc = d->n_layer - d->n_dec;
    const float scale = 1.0f / sqrtf((float)hd);
    cur = ggml_mul(c, ggml_norm(c, cur, d->eps), d->emb_norm);
    for (int il = 0; il < n_enc; il++) {
        const dlayer_t *L = &d->L[il];
        struct ggml_tensor *inpL = cur, *x = L->attn_norm ? ggml_mul(c, ggml_norm(c, cur, d->eps), L->attn_norm) : cur;
        struct ggml_tensor *qkv = ggml_mul_mat(c, L->qkv, x);
        const int nkv = L->n_head_kv;
        const size_t es = ggml_element_size(qkv);
        struct ggml_tensor *q = ggml_view_3d(c, qkv, hd, d->n_head, n, (size_t)hd * es, qkv->nb[1], 0);
        struct ggml_tensor *k = ggml_view_3d(c, qkv, hd, nkv, n, (size_t)hd * es, qkv->nb[1], (size_t)E * es);
        struct ggml_tensor *v = ggml_view_3d(c, qkv, hd, nkv, n, (size_t)hd * es, qkv->nb[1], (size_t)(E + hd * nkv) * es);
        const float base = L->swa ? d->freq_base_swa : d->freq_base;
        q = ggml_rope_ext(c, q, in->pos, NULL, hd, GGML_ROPE_TYPE_NEOX, d->n_ctx, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(c, k, in->pos, NULL, hd, GGML_ROPE_TYPE_NEOX, d->n_ctx, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        x = ggml_mul_mat(c, L->o, attend(c, gf, q, k, v, L->swa ? in->mask_swa : in->mask_enc, scale, flash, &in->fa));
        struct ggml_tensor *ffn_inp = ggml_add(c, x, inpL);
        x = ggml_mul(c, ggml_norm(c, ffn_inp, d->eps), L->ffn_norm);
        x = ggml_mul_mat(c, L->down, gated(c, ggml_mul_mat(c, L->up, x), d->act));
        cur = ggml_format_name(ggml_add(c, x, ffn_inp), "l_out-%d", il);
    }
    return ggml_set_name(ggml_mul(c, ggml_norm(c, cur, d->eps), d->out_norm), "final_norm_out");
}

static struct ggml_tensor *build(ag_decider *d, struct ggml_context *c, struct ggml_cgraph *gf, int n_media, int n_ids, int n_out, int flash, dinputs_t *in) {
    const int n = n_media + n_ids, E = d->n_embd, hd = d->head_dim, n_enc = d->n_layer - d->n_dec;
    memset(in, 0, sizeof(*in));
    struct ggml_tensor *cur = NULL;
    if (n_ids) {
        in->ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_ids);
        ggml_set_input(in->ids);
        cur = ggml_get_rows(c, d->tok, in->ids);
    }
    if (n_media) {
        in->media = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, n_media);
        ggml_set_input(in->media);
        cur = cur ? ggml_concat(c, in->media, cur, 1) : in->media;
    }
    in->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n), in->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_out);
    const enum ggml_type mt = flash ? GGML_TYPE_F16 : GGML_TYPE_F32;
    in->mask_enc = ggml_new_tensor_4d(c, mt, n, n, 1, 1), in->mask_head = ggml_new_tensor_4d(c, mt, n, n, 1, 1);
    struct ggml_tensor *ins[8] = {in->pos, in->out_ids, in->mask_enc, in->mask_head, NULL};
    if (d->bert) in->mask_swa = ggml_new_tensor_4d(c, mt, n, n, 1, 1), ins[4] = in->mask_swa;
    else in->left = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n), in->right = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n), ins[4] = in->left, ins[5] = in->right;
    for (int i = 0; ins[i]; i++) ggml_set_input(ins[i]);
    const float scale = 1.0f / sqrtf((float)hd);
    if (d->bert) cur = bert_encoder(d, c, gf, cur, n, flash, in);
    for (int il = 0; il < n_enc && !d->bert; il++) {
        const dlayer_t *L = &d->L[il];
        struct ggml_tensor *inpL = cur;
        cur = ggml_mul(c, ggml_rms_norm(c, cur, d->eps_rms), L->attn_norm);
        if (L->conv) {
            struct ggml_tensor *bcx = ggml_mul_mat(c, L->in_proj, cur);
            struct ggml_tensor *b = ggml_view_2d(c, bcx, E, n, bcx->nb[1], 0);
            struct ggml_tensor *cc = ggml_view_2d(c, bcx, E, n, bcx->nb[1], (size_t)E * ggml_element_size(bcx));
            struct ggml_tensor *x = ggml_view_2d(c, bcx, E, n, bcx->nb[1], (size_t)2 * E * ggml_element_size(bcx));
            struct ggml_tensor *bx = ggml_mul(c, b, x);
            struct ggml_tensor *bxp = ggml_pad_ext(c, bx, 0, 0, 1, 1, 0, 0, 0, 0);
            struct ggml_tensor *prv = ggml_view_2d(c, bxp, E, n, bxp->nb[1], 0), *nxt = ggml_view_2d(c, bxp, E, n, bxp->nb[1], 2 * bxp->nb[1]);
            struct ggml_tensor *taps = ggml_cont(c, ggml_transpose(c, L->conv_w));
            struct ggml_tensor *t0 = ggml_view_1d(c, taps, E, 0), *t1 = ggml_view_1d(c, taps, E, taps->nb[1]), *t2 = ggml_view_1d(c, taps, E, 2 * taps->nb[1]);
            struct ggml_tensor *y = ggml_mul(c, bx, t1);
            y = ggml_add(c, y, ggml_mul(c, ggml_mul(c, prv, t0), in->left));
            y = ggml_add(c, y, ggml_mul(c, ggml_mul(c, nxt, t2), in->right));
            cur = ggml_mul_mat(c, L->out_proj, ggml_mul(c, cc, y));
        } else {
            struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, cur), hd, d->n_head, n);
            struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, cur), hd, L->n_head_kv, n);
            struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->v, cur), hd, L->n_head_kv, n);
            q = ggml_mul(c, ggml_rms_norm(c, q, d->eps_rms), L->qn), k = ggml_mul(c, ggml_rms_norm(c, k, d->eps_rms), L->kn);
            q = ggml_rope_ext(c, q, in->pos, NULL, hd, GGML_ROPE_TYPE_NEOX, d->n_ctx, d->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_ext(c, k, in->pos, NULL, hd, GGML_ROPE_TYPE_NEOX, d->n_ctx, d->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            cur = ggml_mul_mat(c, L->o, attend(c, gf, q, k, v, in->mask_enc, scale, flash, &in->fa));
        }
        cur = ggml_add(c, cur, inpL);
        struct ggml_tensor *f = ggml_mul(c, ggml_rms_norm(c, cur, d->eps_rms), L->ffn_norm);
        struct ggml_tensor *up = ggml_mul_mat(c, L->up, f);
        f = ggml_mul_mat(c, L->down, ggml_swiglu_split(c, ggml_mul_mat(c, L->gate, f), up));
        cur = ggml_format_name(ggml_add(c, cur, f), "l_out-%d", il);
    }
    if (!d->bert) cur = ggml_set_name(ggml_mul(c, ggml_rms_norm(c, cur, d->eps_rms), d->out_norm), "result_norm");
    struct ggml_tensor *scores = NULL;
    for (int it = 0; it < N_TYPES; it++) {
        struct ggml_tensor *inpL = ggml_add(c, cur, ggml_view_1d(c, d->types, E, (size_t)it * d->types->nb[1]));
        for (int il = n_enc; il < d->n_layer; il++) {
            const dlayer_t *L = &d->L[il];
            struct ggml_tensor *x = lnorm(c, inpL, L->attn_norm, L->attn_norm_b, d->eps);
            struct ggml_tensor *qkv = ggml_add(c, ggml_mul_mat(c, L->qkv, x), L->qkv_b);
            const int nkv = L->n_head_kv;
            struct ggml_tensor *q = ggml_view_3d(c, qkv, hd, d->n_head, n, (size_t)hd * ggml_element_size(qkv), qkv->nb[1], 0);
            struct ggml_tensor *k = ggml_view_3d(c, qkv, hd, nkv, n, (size_t)hd * ggml_element_size(qkv), qkv->nb[1], (size_t)E * ggml_element_size(qkv));
            struct ggml_tensor *v = ggml_view_3d(c, qkv, hd, nkv, n, (size_t)hd * ggml_element_size(qkv), qkv->nb[1],
                                                 (size_t)(E + hd * nkv) * ggml_element_size(qkv));
            x = ggml_add(c, ggml_mul_mat(c, L->o, attend(c, gf, q, k, v, in->mask_head, scale, flash, &in->fa)), L->o_b);
            if (il == d->n_layer - 1) x = ggml_get_rows(c, x, in->out_ids), inpL = ggml_get_rows(c, inpL, in->out_ids);
            struct ggml_tensor *ffn_inp = ggml_add(c, x, inpL);
            x = lnorm(c, ffn_inp, L->ffn_norm, L->ffn_norm_b, d->eps);
            x = ggml_add(c, ggml_mul_mat(c, L->down, ggml_relu(c, ggml_add(c, ggml_mul_mat(c, L->up, x), L->up_b))), L->down_b);
            inpL = ggml_add(c, x, ffn_inp);
        }
        struct ggml_tensor *s = lnorm(c, inpL, d->cls_norm, d->cls_norm_b, d->eps);
        s = ggml_gelu_erf(c, ggml_add(c, ggml_mul_mat(c, d->cls, s), d->cls_b));
        s = ggml_add(c, ggml_mul_mat(c, d->cls_out, s), d->cls_out_b);
        scores = scores ? ggml_concat(c, scores, s, 0) : s;
    }
    ggml_set_name(scores, "decision_scores");
    ggml_set_output(scores);
    ggml_build_forward_expand(gf, scores);
    return scores;
}

int ag_decider_run(ag_decider *d, const float *media, int n_media, const int32_t *ids, int n_ids, const int *markers, int n_markers, int column,
                   float *scores, char *why, size_t why_len) {
    const int n = n_media + n_ids;
    if (n <= 0 || n_markers <= 0 || column < 0 || column >= N_TYPES) { say(why, why_len, "a decision read with nothing to score"); return -1; }
    if (n > d->n_ctx) { say(why, why_len, "the read is %d tokens, the model holds %d", n, d->n_ctx); return -1; }
    for (int i = 0; i < n_markers; i++)
        if (markers[i] < 0 || markers[i] >= n) { say(why, why_len, "an option's mask token lies outside the read"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * DECIDE_NODES + ggml_graph_overhead_custom(DECIDE_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *out = NULL;
    dinputs_t in;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = d->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, DECIDE_NODES, false);
        out = build(d, c, gf, n_media, n_ids, n_markers, flash, &in);
        if (flash && d->flash < 0) d->flash = in.fa && ggml_backend_supports_op(d->card, in.fa) ? 1 : 0;
        if (flash && !d->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(d->sched);
    if (!ggml_backend_sched_alloc_graph(d->sched, gf)) { say(why, why_len, "the card has no room for a read of %d tokens", n); ggml_free(c); return -1; }
    if (n_ids) ggml_backend_tensor_set(in.ids, ids, 0, sizeof(int32_t) * (size_t)n_ids);
    if (n_media) ggml_backend_tensor_set(in.media, media, 0, sizeof(float) * (size_t)d->n_embd * n_media);
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)n);
    for (int i = 0; i < n; i++) pos[i] = i;
    ggml_backend_tensor_set(in.pos, pos, 0, sizeof(int32_t) * (size_t)n);
    free(pos);
    int32_t *oi = malloc(sizeof(int32_t) * (size_t)n_markers);
    for (int i = 0; i < n_markers; i++) oi[i] = markers[i];
    ggml_backend_tensor_set(in.out_ids, oi, 0, sizeof(int32_t) * (size_t)n_markers);
    free(oi);
    float *me = malloc(sizeof(float) * (size_t)n * n), *mh = malloc(sizeof(float) * (size_t)n * n);
    float *ms = d->bert ? malloc(sizeof(float) * (size_t)n * n) : NULL;
    for (int i1 = 0; i1 < n; i1++)
        for (int i0 = 0; i0 < n; i0++) {
            const int q_media = i1 < n_media, k_media = i0 < n_media;
            me[(size_t)i1 * n + i0] = q_media && !k_media ? -INFINITY : 0.0f;
            mh[(size_t)i1 * n + i0] = q_media == k_media ? 0.0f : -INFINITY;
            if (ms) ms[(size_t)i1 * n + i0] = abs(i1 - i0) > d->n_swa / 2 ? -INFINITY : me[(size_t)i1 * n + i0];
        }
    struct ggml_tensor *mts[3] = {in.mask_enc, in.mask_head, in.mask_swa};
    float *mvs[3] = {me, mh, ms};
    for (int k = 0; k < 3 && mts[k]; k++) {
        if (mts[k]->type == GGML_TYPE_F16) {
            ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * (size_t)n * n);
            ggml_fp32_to_fp16_row(mvs[k], h, (int64_t)n * n);
            ggml_backend_tensor_set(mts[k], h, 0, ggml_nbytes(mts[k]));
            free(h);
        } else ggml_backend_tensor_set(mts[k], mvs[k], 0, ggml_nbytes(mts[k]));
    }
    free(me), free(mh), free(ms);
    if (!d->bert) {
    float *lf = calloc((size_t)n, sizeof(float)), *rt = calloc((size_t)n, sizeof(float));
    for (int i = 0; i + 1 < n; i++) lf[i + 1] = 1.0f, rt[i] = (i < n_media && i + 1 >= n_media) ? 0.0f : 1.0f;
    ggml_backend_tensor_set(in.left, lf, 0, sizeof(float) * (size_t)n), ggml_backend_tensor_set(in.right, rt, 0, sizeof(float) * (size_t)n);
    free(lf), free(rt);
    }
    if (ggml_backend_sched_graph_compute(d->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the decision's read failed"); ggml_free(c); return -1; }
    float *all = malloc(sizeof(float) * N_TYPES * (size_t)n_markers);
    ggml_backend_tensor_get(out, all, 0, sizeof(float) * N_TYPES * (size_t)n_markers);
    for (int i = 0; i < n_markers; i++) scores[i] = all[(size_t)i * N_TYPES + column];
    free(all);
    ggml_free(c);
    return 0;
}
