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

static struct ggml_tensor *tensor(ag_model *m, int il, const char *name, int64_t a, int64_t b, int64_t c, int need, char *why, size_t len) {
    char full[96];
    if (il >= 0) snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    else snprintf(full, sizeof(full), "%s", name);
    struct ggml_tensor *t = ggml_get_tensor(m->meta, full);
    if (!t) {
        if (need) ag_say(why, len, "the model has no tensor %s", full);
        return NULL;
    }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld] where gpt-oss needs [%lld, %lld, %lld]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)a, (long long)b, (long long)c);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b, c) do { if (!((dst) = tensor(m, il, name, a, b, c, 1, why, len))) return -1; } while (0)

static float mscale_of(float scale, float mscale) { return scale <= 1.0f ? 1.0f : 0.1f * mscale * logf(scale) + 1.0f; }

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    int v_len = 0;
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", &hp->n_head, why, len) ||
        key_int(m, "attention.head_count_kv", &hp->n_head_kv, why, len) || key_int(m, "expert_count", &hp->n_expert, why, len) ||
        key_int(m, "expert_used_count", &hp->n_expert_used, why, len) || key_int(m, "expert_feed_forward_length", &hp->n_ff_exp, why, len) ||
        key_int(m, "attention.sliding_window", &hp->n_swa, why, len))
        return -1;
    hp->head_dim = v_len = hp->n_embd / hp->n_head;
    key_int(m, "attention.key_length", &hp->head_dim, NULL, 0);
    key_int(m, "attention.value_length", &v_len, NULL, 0);
    hp->n_rot = hp->head_dim;
    key_int(m, "rope.dimension_count", &hp->n_rot, NULL, 0);
    hp->eps = 1e-5f;
    key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps);
    hp->freq_base = 10000.0f;
    key_float(m, "rope.freq_base", &hp->freq_base);
    hp->freq_base_swa = hp->freq_base;
    key_float(m, "rope.freq_base_swa", &hp->freq_base_swa);
    if (v_len != hp->head_dim || hp->n_rot > hp->head_dim || hp->n_head_kv <= 0 || hp->n_head % hp->n_head_kv || hp->n_expert_used <= 0 ||
        hp->n_expert_used > hp->n_expert || hp->n_expert_used > 64 || hp->n_swa <= 0) {
        ag_say(why, len, "the model's settings do not fit together as gpt-oss needs (key %d, value %d, rope %d, heads %d over %d, experts %d "
               "of %d, window %d)", hp->head_dim, v_len, hp->n_rot, hp->n_head, hp->n_head_kv, hp->n_expert_used, hp->n_expert, hp->n_swa);
        return -1;
    }
    const int64_t ks = find_key(m, "rope.scaling.type");
    const char *st = ks >= 0 && gguf_get_kv_type(m->gguf, ks) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, ks) : "linear";
    float factor = 0.0f, log_mul = 0.0f, attn = 1.0f;
    key_float(m, "rope.scaling.factor", &factor);
    if (strcmp(st, "yarn") && strcmp(st, "linear") && strcmp(st, "none")) {
        ag_say(why, len, "the model's rope is stretched the %s way, which AIGearbox does not take for gpt-oss", st);
        return -1;
    }
    hp->freq_scale = !strcmp(st, "none") || factor == 0.0f ? 1.0f : 1.0f / factor;
    hp->n_ctx_orig = hp->n_ctx_train;
    key_int(m, "rope.scaling.original_context_length", &hp->n_ctx_orig, NULL, 0);
    hp->yarn_ext = !strcmp(st, "yarn") ? 1.0f : 0.0f;
    key_float(m, "rope.scaling.yarn_ext_factor", &hp->yarn_ext);
    hp->yarn_beta_fast = 32.0f, hp->yarn_beta_slow = 1.0f;
    key_float(m, "rope.scaling.yarn_beta_fast", &hp->yarn_beta_fast);
    key_float(m, "rope.scaling.yarn_beta_slow", &hp->yarn_beta_slow);
    key_float(m, "rope.scaling.yarn_attn_factor", &attn);
    key_float(m, "rope.scaling.yarn_log_multiplier", &log_mul);
    if (hp->yarn_ext != 0.0f) {
        const float f = 1.0f / hp->freq_scale;
        attn = log_mul != 0.0f ? mscale_of(f, 1.0f) / mscale_of(f, log_mul) : mscale_of(f, 1.0f);
        attn *= 1.0f / (1.0f + 0.1f * logf(f));
    }
    hp->rope_attn = 1.0f;
    key_float(m, "rope.scaling.attn_factor", &hp->rope_attn);
    hp->rope_attn *= attn;

    int n_pattern = 2;
    const int64_t pk = find_key(m, "attention.sliding_window_pattern");
    const void *pat = NULL;
    enum gguf_type pat_t = GGUF_TYPE_BOOL;
    if (pk >= 0 && gguf_get_kv_type(m->gguf, pk) == GGUF_TYPE_ARRAY) {
        pat_t = gguf_get_arr_type(m->gguf, pk);
        if ((pat_t != GGUF_TYPE_BOOL && pat_t != GGUF_TYPE_INT32 && pat_t != GGUF_TYPE_UINT32) || gguf_get_arr_n(m->gguf, pk) < (size_t)hp->n_layer) {
            ag_say(why, len, "the model's %s.attention.sliding_window_pattern is not one truth a layer", m->arch);
            return -1;
        }
        pat = gguf_get_arr_data(m->gguf, pk);
    } else if (pk >= 0) key_int(m, "attention.sliding_window_pattern", &n_pattern, NULL, 0);

    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, F = hp->n_ff_exp, X = hp->n_expert;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab, 1);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1, 1);
    NEED(m->output, -1, "output.weight", E, hp->n_vocab, 1);
    if (ggml_get_tensor(m->meta, "blk.0.attn_qkv.weight")) {
        ag_say(why, len, "this gpt-oss file holds its query, key and value as one weight, which AIGearbox does not read yet");
        return -1;
    }
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->swa = pat ? (pat_t == GGUF_TYPE_BOOL ? ((const int8_t *)pat)[il] != 0 : ((const int32_t *)pat)[il] != 0)
                     : n_pattern == 0 || il % n_pattern < n_pattern - 1;
        L->hd = (int)hd, L->nkv = (int)nkv, L->kv_src = il;
        NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
        NEED(L->post_norm, il, "post_attention_norm.weight", E, 1, 1);
        NEED(L->wq, il, "attn_q.weight", E, hd * nh, 1);
        NEED(L->wk, il, "attn_k.weight", E, hd * nkv, 1);
        NEED(L->wv, il, "attn_v.weight", E, hd * nkv, 1);
        NEED(L->bq, il, "attn_q.bias", hd * nh, 1, 1);
        NEED(L->bk, il, "attn_k.bias", hd * nkv, 1, 1);
        NEED(L->bv, il, "attn_v.bias", hd * nkv, 1, 1);
        NEED(L->wo, il, "attn_output.weight", hd * nh, E, 1);
        NEED(L->bo, il, "attn_output.bias", E, 1, 1);
        NEED(L->sinks, il, "attn_sinks.weight", nh, 1, 1);
        NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, X, 1);
        NEED(L->gate_inp_b, il, "ffn_gate_inp.bias", X, 1, 1);
        NEED(L->gate_exps, il, "ffn_gate_exps.weight", E, F, X);
        NEED(L->up_exps, il, "ffn_up_exps.weight", E, F, X);
        NEED(L->down_exps, il, "ffn_down_exps.weight", F, E, X);
        NEED(L->gate_exps_b, il, "ffn_gate_exps.bias", F, X, 1);
        NEED(L->up_exps_b, il, "ffn_up_exps.bias", F, X, 1);
        NEED(L->down_exps_b, il, "ffn_down_exps.bias", E, X, 1);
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

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *rope(const ag_hparams *hp, const ag_layer *L, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos) {
    return ggml_rope_ext(c, x, pos, NULL, hp->n_rot, GGML_ROPE_TYPE_NEOX, hp->n_ctx_orig, L->swa ? hp->freq_base_swa : hp->freq_base,
                         hp->freq_scale, hp->yarn_ext, hp->rope_attn, hp->yarn_beta_fast, hp->yarn_beta_slow);
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = L->hd, nkv = L->nkv, nh = hp->n_head, n = p->n;
    struct ggml_tensor *q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->wq, x), L->bq), hd, nh, n);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->wk, x), L->bk), hd, nkv, n);
    struct ggml_tensor *v = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->wv, x), L->bv), hd, nkv, n);
    q = ggml_format_name(rope(hp, L, c, q, p->pos), "Qcur-%d", il);
    k = ggml_format_name(rope(hp, L, c, k, p->pos), "Kcur-%d", il);
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    struct ggml_tensor *idxs = L->swa ? p->kv_idxs_swa : p->kv_idxs;
    ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, k, hd * nkv, n), idxs));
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
    const float scale = 1.0f / sqrtf((float)hp->n_rot);
    struct ggml_tensor *o = off >= 0 ? ggml_flash_attn_ext(c, qp, kp, vp, mask, scale, 0.0f, 0.0f)
                                     : ggml_flash_attn_ext_rows(c, qp, kp, vp, mask, rows, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(o, L->sinks);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_format_name(ggml_reshape_2d(c, o, hd * nh, n), "kqv_out-%d", il);
    return ggml_add(c, ggml_mul_mat(c, L->wo, o), L->bo);
}

static struct ggml_tensor *experts(struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, const ag_hparams *hp, struct ggml_tensor *x, int il) {
    const int64_t n = x->ne[1], ne = hp->n_expert, nu = hp->n_expert_used;
    struct ggml_tensor *logits = ggml_add(c, ggml_mul_mat(c, L->gate_inp, x), L->gate_inp_b);
    struct ggml_tensor *sel = ggml_argsort_top_k(c, logits, (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    struct ggml_tensor *w = ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, ne, n), sel);
    w = ggml_reshape_3d(c, ggml_soft_max(c, ggml_reshape_2d(c, w, nu, n)), 1, nu, n);
    ggml_build_forward_expand(gf, w);
    ggml_build_forward_expand(gf, x);
    struct ggml_tensor *x3 = ggml_reshape_3d(c, x, x->ne[0], 1, n);
    struct ggml_tensor *up = ggml_add_id(c, ggml_mul_mat_id(c, L->up_exps, x3, sel), L->up_exps_b, sel);
    struct ggml_tensor *gt = ggml_add_id(c, ggml_mul_mat_id(c, L->gate_exps, x3, sel), L->gate_exps_b, sel);
    struct ggml_tensor *act = ggml_swiglu_oai(c, gt, up, 1.702f, 7.0f);
    struct ggml_tensor *down = ggml_add_id(c, ggml_mul_mat_id(c, L->down_exps, act, sel), L->down_exps_b, sel);
    struct ggml_tensor *e = ggml_mul(c, down, w);
    ggml_build_forward_expand(gf, e);
    struct ggml_tensor *views[64] = {0};
    for (int64_t i = 0; i < nu && i < 64; i++) {
        views[i] = ggml_view_2d(c, e, e->ne[0], n, e->nb[2], (size_t)i * e->nb[1]);
        ggml_build_forward_expand(gf, views[i]);
    }
    struct ggml_tensor *moe = views[0];
    for (int64_t i = 1; i < nu && i < 64; i++) {
        moe = ggml_add(c, moe, views[i]);
        ggml_build_forward_expand(gf, moe);
    }
    return nu == 1 ? ggml_cont(c, moe) : moe;
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->mask_swa = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows_swa, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_rows_swa = p->swa_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->kv_idxs_swa = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *ins[] = {p->tokens, p->embd, p->pos, p->mask, p->mask_swa, p->out_ids, p->kv_rows, p->kv_rows_swa, p->kv_idxs,
                                 p->kv_idxs_swa, p->seq_ids};
    for (size_t i = 0; i < sizeof(ins) / sizeof(*ins); i++)
        if (ins[i]) ggml_set_input(ins[i]);
    struct ggml_tensor *x = p->embd ? p->embd : ggml_get_rows(c, m->tok_embd, p->tokens);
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
        cur = ggml_format_name(norm(c, ffn_inp, L->post_norm, hp->eps), "attn_post_norm-%d", il);
        cur = ggml_format_name(experts(c, gf, L, hp, cur, il), "ffn_moe_out-%d", il);
        x = ggml_format_name(ggml_add(c, cur, ffn_inp), "l_out-%d", il);
    }
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    p->logits = ggml_set_name(ggml_mul_mat(c, m->output, x), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

const ag_family ag_family_gptoss = {"gpt-oss", bind, state, graph, NULL, NULL, 1, NULL, NULL};
