#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

static int64_t find_key(const ag_model *m, const char *key) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    return gguf_find_key(m->gguf, full);
}

static int key_int(const ag_model *m, const char *key, int *out, char *why, size_t len) {
    const int64_t i = find_key(m, key);
    const enum gguf_type t = i >= 0 ? gguf_get_kv_type(m->gguf, i) : GGUF_TYPE_COUNT;
    if (t == GGUF_TYPE_UINT32) { *out = (int)gguf_get_val_u32(m->gguf, i); return 0; }
    if (t == GGUF_TYPE_INT32) { *out = gguf_get_val_i32(m->gguf, i); return 0; }
    if (why) ag_say(why, len, "the model has no %s.%s as a whole number", m->arch, key);
    return -1;
}

static int key_float(const ag_model *m, const char *key, float *out) {
    const int64_t i = find_key(m, key);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_FLOAT32) return -1;
    *out = gguf_get_val_f32(m->gguf, i);
    return 0;
}

static struct ggml_tensor *tensor(ag_model *m, int il, const char *name, int64_t a, int64_t b, int need, char *why, size_t len) {
    char full[96];
    if (il >= 0) snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    else snprintf(full, sizeof(full), "%s", name);
    struct ggml_tensor *t = ggml_get_tensor(m->meta, full);
    if (!t) {
        if (need) ag_say(why, len, "the model has no tensor %s", full);
        return NULL;
    }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != 1 || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld] where %s needs [%lld, %lld, 1]", full, (long long)t->ne[0], (long long)t->ne[1],
               (long long)t->ne[2], m->arch, (long long)a, (long long)b);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b) do { if (!((dst) = tensor(m, il, name, a, b, 1, why, len))) return -1; } while (0)
#define MAYBE(dst, il, name, a, b) do { why[0] = 0; (dst) = tensor(m, il, name, a, b, 0, why, len); if (!(dst) && why[0]) return -1; } while (0)

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    const int c2 = !strcmp(m->arch, "cohere2");
    why[0] = 0;
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", &hp->n_head, why, len) ||
        key_int(m, "feed_forward_length", &hp->n_ff, why, len) || key_float(m, "attention.layer_norm_epsilon", &hp->eps))
        return why[0] ? -1 : (ag_say(why, len, "the model has no %s.attention.layer_norm_epsilon", m->arch), -1);
    hp->n_head_kv = hp->n_head;
    key_int(m, "attention.head_count_kv", &hp->n_head_kv, NULL, 0);
    hp->head_dim = hp->n_embd / hp->n_head;
    key_int(m, "attention.key_length", &hp->head_dim, NULL, 0);
    hp->n_rot = hp->head_dim;
    key_int(m, "rope.dimension_count", &hp->n_rot, NULL, 0);
    hp->freq_base = 10000.0f;
    key_float(m, "rope.freq_base", &hp->freq_base);
    hp->freq_base_swa = hp->freq_base;
    key_float(m, "rope.freq_base_swa", &hp->freq_base_swa);
    float factor = 0.0f;
    if (key_float(m, "rope.scaling.factor", &factor)) key_float(m, "rope.scale_linear", &factor);
    hp->freq_scale = factor == 0.0f ? 1.0f : 1.0f / factor;
    hp->n_ctx_orig = hp->n_ctx_train;
    key_int(m, "rope.scaling.original_context_length", &hp->n_ctx_orig, NULL, 0);
    hp->logit_scale = 0.0f;
    if (key_float(m, "logit_scale", &hp->logit_scale) && c2) {
        ag_say(why, len, "the model has no %s.logit_scale, which Command R7B needs", m->arch);
        return -1;
    }
    if (hp->n_head_kv <= 0 || hp->n_head % hp->n_head_kv || hp->n_rot > hp->head_dim) {
        ag_say(why, len, "the model's heads (%d over %d) and rope (%d of %d) do not fit together", hp->n_head, hp->n_head_kv, hp->n_rot, hp->head_dim);
        return -1;
    }
    hp->n_swa = 0;
    int n_pattern = 4;
    const void *pat = NULL;
    enum gguf_type pat_t = GGUF_TYPE_BOOL;
    if (c2) {
        if (key_int(m, "attention.sliding_window", &hp->n_swa, why, len) || hp->n_swa <= 0) return -1;
        const int64_t pk = find_key(m, "attention.sliding_window_pattern");
        if (pk >= 0 && gguf_get_kv_type(m->gguf, pk) == GGUF_TYPE_ARRAY) {
            pat_t = gguf_get_arr_type(m->gguf, pk);
            if ((pat_t != GGUF_TYPE_BOOL && pat_t != GGUF_TYPE_INT32 && pat_t != GGUF_TYPE_UINT32) || gguf_get_arr_n(m->gguf, pk) < (size_t)hp->n_layer) {
                ag_say(why, len, "the model's %s.attention.sliding_window_pattern is not one truth a layer", m->arch);
                return -1;
            }
            pat = gguf_get_arr_data(m->gguf, pk);
        } else if (pk >= 0) key_int(m, "attention.sliding_window_pattern", &n_pattern, NULL, 0);
    }
    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, F = hp->n_ff;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1);
    m->output = m->tok_embd;
    if (ggml_get_tensor(m->meta, "blk.0.attn_qkv.weight")) {
        ag_say(why, len, "this %s file holds its query, key and value as one weight, which AIGearbox does not read yet", m->arch);
        return -1;
    }
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->swa = c2 && (pat ? (pat_t == GGUF_TYPE_BOOL ? ((const int8_t *)pat)[il] != 0 : ((const int32_t *)pat)[il] != 0)
                            : n_pattern == 0 || il % n_pattern < n_pattern - 1);
        L->nope = c2 && !L->swa;
        L->hd = (int)hd, L->nkv = (int)nkv, L->kv_src = il;
        NEED(L->attn_norm, il, "attn_norm.weight", E, 1);
        NEED(L->wq, il, "attn_q.weight", E, hd * nh);
        NEED(L->wk, il, "attn_k.weight", E, hd * nkv);
        NEED(L->wv, il, "attn_v.weight", E, hd * nkv);
        NEED(L->wo, il, "attn_output.weight", hd * nh, E);
        MAYBE(L->bo, il, "attn_output.bias", E, 1);
        if (!c2) {
            MAYBE(L->q_norm, il, "attn_q_norm.weight", hd, nh);
            MAYBE(L->k_norm, il, "attn_k_norm.weight", hd, nkv);
        }
        NEED(L->ffn_gate, il, "ffn_gate.weight", E, F);
        NEED(L->ffn_up, il, "ffn_up.weight", E, F);
        NEED(L->ffn_down, il, "ffn_down.weight", F, E);
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &s->m->layers[il];
        const int64_t cells = L->swa ? (int64_t)s->swa_cells * s->n_slots : s->n_cells;
        s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, L->hd), (int64_t)L->hd * L->nkv, cells);
        s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, L->hd), (int64_t)L->hd * L->nkv, cells);
    }
}

static struct ggml_tensor *lnorm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_norm(c, x, eps), w);
}

static struct ggml_tensor *rope(const ag_hparams *hp, const ag_layer *L, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos) {
    if (L->nope) return x;
    return ggml_rope_ext(c, x, pos, NULL, hp->n_rot, 0, hp->n_ctx_orig, L->swa ? hp->freq_base_swa : hp->freq_base, hp->freq_scale,
                         0.0f, 1.0f, 32.0f, 1.0f);
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = L->hd, nkv = L->nkv, nh = hp->n_head, n = p->n;
    struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->wq, x), hd, nh, n);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->wk, x), hd, nkv, n);
    struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->wv, x), hd, nkv, n);
    if (L->q_norm) q = lnorm(c, q, L->q_norm, hp->eps);
    q = ggml_format_name(rope(hp, L, c, q, p->pos), "Qcur-%d", il);
    if (L->k_norm) k = lnorm(c, k, L->k_norm, hp->eps);
    k = ggml_format_name(rope(hp, L, c, k, p->pos), "Kcur-%d", il);
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    struct ggml_tensor *idxs = L->swa ? p->kv_idxs_swa : p->kv_idxs;
    ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, ggml_cont(c, k), hd * nkv, n), idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, hd * nkv, n), idxs));
    const int off = L->swa ? p->swa_off : p->kv_off;
    const int64_t n_kv = off >= 0 ? (L->swa ? p->n_kv_swa : p->n_kv_rows) : (L->swa ? p->n_kv_swa : p->n_kv);
    const size_t at = off >= 0 ? (size_t)off * kc->nb[1] : 0, at_v = off >= 0 ? (size_t)off * vc->nb[1] : 0;
    struct ggml_tensor *K = ggml_view_3d(c, kc, hd, nkv, n_kv, ggml_row_size(kc->type, hd), kc->nb[1], at);
    struct ggml_tensor *V = ggml_view_3d(c, vc, hd, nkv, n_kv, ggml_row_size(vc->type, hd), vc->nb[1], at_v);
    const int64_t ns = p->n_seqs, nst = p->n_seq_tokens;
    struct ggml_tensor *qs = ggml_view_4d(c, q, hd, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *qp = ggml_permute(c, qs, 0, 2, 1, 3), *kp = ggml_permute(c, K, 0, 2, 1, 3), *vp = ggml_permute(c, V, 0, 2, 1, 3);
    struct ggml_tensor *mask = L->swa ? p->mask_swa : p->mask, *rows = L->swa ? p->kv_rows_swa : p->kv_rows;
    const float scale = 1.0f / sqrtf((float)hd);
    struct ggml_tensor *o = off >= 0 ? ggml_flash_attn_ext(c, qp, kp, vp, mask, scale, 0.0f, 0.0f)
                                     : ggml_flash_attn_ext_rows(c, qp, kp, vp, mask, rows, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_format_name(ggml_reshape_2d(c, o, hd * nh, n), "kqv_out-%d", il);
    struct ggml_tensor *out = ggml_mul_mat(c, L->wo, o);
    return L->bo ? ggml_add(c, out, L->bo) : out;
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n;
    const int sw = hp->n_swa > 0;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->mask_swa = sw ? ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows_swa, p->n_seq_tokens, 1, p->n_seqs) : NULL;
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_rows_swa = p->swa_off >= 0 || !sw ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->kv_idxs_swa = sw ? ggml_new_tensor_1d(c, GGML_TYPE_I64, n) : NULL;
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *ins[] = {p->tokens, p->embd, p->pos, p->mask, p->mask_swa, p->out_ids, p->kv_rows, p->kv_rows_swa, p->kv_idxs,
                                 p->kv_idxs_swa, p->seq_ids};
    for (size_t i = 0; i < sizeof(ins) / sizeof(*ins); i++)
        if (ins[i]) ggml_set_input(ins[i]);
    struct ggml_tensor *x = p->embd ? p->embd : ggml_get_rows(c, m->tok_embd, p->tokens);
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        struct ggml_tensor *cur = ggml_format_name(lnorm(c, x, L->attn_norm, hp->eps), "attn_norm-%d", il);
        struct ggml_tensor *ffn_inp = cur, *res = x;
        cur = ggml_format_name(attention(s, c, gf, L, il, cur, p), "attn_out-%d", il);
        if (il == hp->n_layer - 1) {
            cur = ggml_get_rows(c, cur, p->out_ids);
            res = ggml_get_rows(c, res, p->out_ids);
            ffn_inp = ggml_get_rows(c, ffn_inp, p->out_ids);
        }
        struct ggml_tensor *attn_out = cur;
        struct ggml_tensor *up = ggml_mul_mat(c, L->ffn_up, ffn_inp), *gt = ggml_mul_mat(c, L->ffn_gate, ffn_inp);
        cur = ggml_format_name(ggml_mul_mat(c, L->ffn_down, ggml_swiglu_split(c, gt, up)), "ffn_out-%d", il);
        cur = ggml_add(c, cur, res);
        x = ggml_format_name(ggml_add(c, cur, attn_out), "l_out-%d", il);
    }
    x = ggml_set_name(lnorm(c, x, m->output_norm, hp->eps), "result_norm");
    struct ggml_tensor *logits = ggml_mul_mat(c, m->output, x);
    if (hp->logit_scale != 0.0f) logits = ggml_scale(c, logits, hp->logit_scale);
    p->logits = ggml_set_name(logits, "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

const ag_family ag_family_command_r = {"command-r", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_cohere2 = {"cohere2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
