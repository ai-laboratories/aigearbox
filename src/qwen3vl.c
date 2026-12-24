#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

static int key_int(const ag_model *m, const char *key, int *out, int need, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    if (i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_UINT32) { *out = (int)gguf_get_val_u32(m->gguf, i); return 0; }
    if (i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_INT32) { *out = gguf_get_val_i32(m->gguf, i); return 0; }
    if (need) ag_say(why, len, "the model has no %s as a whole number", full);
    return -1;
}

static int key_float(const ag_model *m, const char *key, float *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_FLOAT32) { ag_say(why, len, "the model has no %s as a float", full); return -1; }
    *out = gguf_get_val_f32(m->gguf, i);
    return 0;
}

static int key_sections(const ag_model *m, int out[4], char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.rope.dimension_sections", m->arch);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0) {
        snprintf(full, sizeof(full), "%s.rope.mrope_section", m->arch);
        i = gguf_find_key(m->gguf, full);
    }
    const size_t n = i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_ARRAY ? gguf_get_arr_n(m->gguf, i) : 0;
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_ARRAY || (gguf_get_arr_type(m->gguf, i) != GGUF_TYPE_INT32 &&
        gguf_get_arr_type(m->gguf, i) != GGUF_TYPE_UINT32) || n < 3 || n > 4) {
        ag_say(why, len, "the model has no %s.rope.dimension_sections of 4 numbers", m->arch);
        return -1;
    }
    memset(out, 0, 4 * sizeof(int));
    memcpy(out, gguf_get_arr_data(m->gguf, i), n * sizeof(int));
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
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld, %lld] where qwen3vl needs [%lld, %lld, 1, 1]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], (long long)a, (long long)b);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b) do { if (!((dst) = tensor(m, il, name, a, b, 1, why, len))) return -1; } while (0)

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    int v_len = 0;
    const int q2 = strcmp(m->arch, "qwen3vl") != 0;
    hp->rope_mode = q2 ? GGML_ROPE_TYPE_MROPE : GGML_ROPE_TYPE_IMROPE;
    if (key_int(m, "block_count", &hp->n_layer, 1, why, len) || key_int(m, "embedding_length", &hp->n_embd, 1, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, 1, why, len) || key_int(m, "attention.head_count", &hp->n_head, 1, why, len) ||
        key_int(m, "attention.head_count_kv", &hp->n_head_kv, 1, why, len) || key_int(m, "feed_forward_length", &hp->n_ff, 1, why, len) ||
        key_sections(m, hp->sections, why, len) || key_float(m, "rope.freq_base", &hp->freq_base, why, len) ||
        key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len))
        return -1;
    hp->head_dim = hp->n_embd / (hp->n_head > 0 ? hp->n_head : 1);
    key_int(m, "attention.key_length", &hp->head_dim, 0, NULL, 0);
    v_len = hp->head_dim;
    key_int(m, "attention.value_length", &v_len, 0, NULL, 0);
    hp->n_rot = hp->head_dim;
    key_int(m, "rope.dimension_count", &hp->n_rot, 0, NULL, 0);
    hp->n_deepstack = 0;
    key_int(m, "n_deepstack_layers", &hp->n_deepstack, 0, NULL, 0);
    if (v_len != hp->head_dim || hp->n_rot != hp->head_dim || hp->n_head <= 0 || hp->n_head_kv <= 0 || hp->n_head % hp->n_head_kv != 0 ||
        hp->n_deepstack < 0 || hp->n_deepstack >= hp->n_layer) {
        ag_say(why, len, "the model's settings do not fit together as qwen3vl needs (heads %d over %d of %d, values %d, rope %d, deepstack %d)",
               hp->n_head, hp->n_head_kv, hp->head_dim, v_len, hp->n_rot, hp->n_deepstack);
        return -1;
    }
    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, ff = hp->n_ff;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab);
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->hd = (int)hd, L->nkv = (int)nkv, L->kv_src = il;
        NEED(L->attn_norm, il, "attn_norm.weight", E, 1);
        NEED(L->wq, il, "attn_q.weight", E, hd * nh);
        NEED(L->wk, il, "attn_k.weight", E, hd * nkv);
        NEED(L->wv, il, "attn_v.weight", E, hd * nkv);
        NEED(L->wo, il, "attn_output.weight", hd * nh, E);
        if (q2) {
            NEED(L->bq, il, "attn_q.bias", hd * nh, 1);
            NEED(L->bk, il, "attn_k.bias", hd * nkv, 1);
            NEED(L->bv, il, "attn_v.bias", hd * nkv, 1);
        } else {
            NEED(L->q_norm, il, "attn_q_norm.weight", hd, 1);
            NEED(L->k_norm, il, "attn_k_norm.weight", hd, 1);
        }
        NEED(L->ffn_norm, il, "ffn_norm.weight", E, 1);
        NEED(L->ffn_gate, il, "ffn_gate.weight", E, ff);
        NEED(L->ffn_up, il, "ffn_up.weight", E, ff);
        NEED(L->ffn_down, il, "ffn_down.weight", ff, E);
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    for (int il = 0; il < hp->n_layer; il++) {
        s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
    }
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *rope(const ag_hparams *hp, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos) {
    int sections[4];
    memcpy(sections, hp->sections, sizeof(sections));
    return ggml_rope_multi(c, x, pos, NULL, hp->n_rot, sections, hp->rope_mode, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f,
                           32.0f, 1.0f);
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n = p->n;
    struct ggml_tensor *q = ggml_mul_mat(c, L->wq, x), *k = ggml_mul_mat(c, L->wk, x), *v = ggml_mul_mat(c, L->wv, x);
    if (L->bq) q = ggml_add(c, q, L->bq), k = ggml_add(c, k, L->bk), v = ggml_add(c, v, L->bv);
    q = ggml_reshape_3d(c, q, hd, nh, n), k = ggml_reshape_3d(c, k, hd, nkv, n), v = ggml_reshape_3d(c, v, hd, nkv, n);
    ggml_format_name(q, "Qcur_raw-%d", il), ggml_format_name(k, "Kcur_raw-%d", il);
    if (L->q_norm) q = ggml_format_name(norm(c, q, L->q_norm, hp->eps), "Qcur_normed-%d", il);
    q = ggml_format_name(rope(hp, c, q, p->pos), "Qcur-%d", il);
    if (L->k_norm) k = ggml_format_name(norm(c, k, L->k_norm, hp->eps), "Kcur_normed-%d", il);
    k = ggml_format_name(rope(hp, c, k, p->pos), "Kcur-%d", il);
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, k, hd * nkv, n), p->kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, hd * nkv, n), p->kv_idxs));
    const int off = p->kv_off;
    const int64_t n_kv = off >= 0 ? p->n_kv_rows : p->n_kv;
    const size_t at = off >= 0 ? (size_t)off * kc->nb[1] : 0, at_v = off >= 0 ? (size_t)off * vc->nb[1] : 0;
    struct ggml_tensor *K = ggml_view_3d(c, kc, hd, nkv, n_kv, ggml_row_size(kc->type, hd), kc->nb[1], at);
    struct ggml_tensor *V = ggml_view_3d(c, vc, hd, nkv, n_kv, ggml_row_size(vc->type, hd), vc->nb[1], at_v);
    const int64_t ns = p->n_seqs, nst = p->n_seq_tokens;
    struct ggml_tensor *qs = ggml_view_4d(c, q, hd, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *qp = ggml_permute(c, qs, 0, 2, 1, 3), *kp = ggml_permute(c, K, 0, 2, 1, 3), *vp = ggml_permute(c, V, 0, 2, 1, 3);
    const float scale = 1.0f / sqrtf((float)hd);
    struct ggml_tensor *o = off >= 0 ? ggml_flash_attn_ext(c, qp, kp, vp, p->mask, scale, 0.0f, 0.0f)
                                     : ggml_flash_attn_ext_rows(c, qp, kp, vp, p->mask, p->kv_rows, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_format_name(ggml_reshape_2d(c, o, hd * nh, n), "kqv_out-%d", il);
    return ggml_mul_mat(c, L->wo, o);
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n, E = hp->n_embd, nds = hp->n_deepstack;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, E * (1 + nds), n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *inputs[] = {p->tokens, p->embd, p->pos, p->mask, p->out_ids, p->kv_rows, p->kv_idxs, p->seq_ids};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); i++)
        if (inputs[i]) ggml_set_input(inputs[i]);

    struct ggml_tensor *x = p->embd ? ggml_view_2d(c, p->embd, E, n, p->embd->nb[1], 0) : ggml_get_rows(c, m->tok_embd, p->tokens);
    ggml_set_name(x, "inp_embd");
    ggml_build_forward_expand(gf, x);
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        struct ggml_tensor *res = x;
        struct ggml_tensor *cur = ggml_format_name(norm(c, x, L->attn_norm, hp->eps), "attn_norm-%d", il);
        cur = ggml_format_name(attention(s, c, gf, L, il, cur, p), "attn_out-%d", il);
        if (il == hp->n_layer - 1) {
            cur = ggml_get_rows(c, cur, p->out_ids);
            res = ggml_get_rows(c, res, p->out_ids);
        }
        struct ggml_tensor *ffn_inp = ggml_format_name(ggml_add(c, cur, res), "ffn_inp-%d", il);
        cur = ggml_format_name(norm(c, ffn_inp, L->ffn_norm, hp->eps), "ffn_norm-%d", il);
        struct ggml_tensor *up = ggml_mul_mat(c, L->ffn_up, cur);
        struct ggml_tensor *gt = ggml_mul_mat(c, L->ffn_gate, cur);
        cur = ggml_format_name(ggml_mul_mat(c, L->ffn_down, ggml_swiglu_split(c, gt, up)), "ffn_out-%d", il);
        cur = ggml_format_name(ggml_add(c, cur, ffn_inp), "l_out-%d", il);
        if (p->embd && il < nds) {
            struct ggml_tensor *ds = ggml_view_2d(c, p->embd, E, n, p->embd->nb[1], (size_t)(il + 1) * E * sizeof(float));
            cur = ggml_format_name(ggml_add(c, cur, ds), "deepstack_out-%d", il);
        }
        x = cur;
    }
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    p->logits = ggml_set_name(ggml_mul_mat(c, m->output, x), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

const ag_family ag_family_qwen3vl = {"qwen3vl", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_qwen2vl = {"qwen2vl", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_qwen25vl = {"qwen25vl", bind, state, graph, NULL, NULL, 1, NULL, NULL};
