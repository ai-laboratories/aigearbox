#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

static int64_t find(const ag_model *m, const char *key) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    return gguf_find_key(m->gguf, full);
}

static int num_at(const ag_model *m, int64_t i, int at, int *out) {
    const enum gguf_type t = gguf_get_kv_type(m->gguf, i);
    if (t == GGUF_TYPE_UINT32) { *out = (int)gguf_get_val_u32(m->gguf, i); return 0; }
    if (t == GGUF_TYPE_INT32) { *out = gguf_get_val_i32(m->gguf, i); return 0; }
    if (t != GGUF_TYPE_ARRAY || at < 0 || (size_t)at >= gguf_get_arr_n(m->gguf, i)) return -1;
    const enum gguf_type at_t = gguf_get_arr_type(m->gguf, i);
    if (at_t == GGUF_TYPE_UINT32 || at_t == GGUF_TYPE_INT32) { *out = ((const int32_t *)gguf_get_arr_data(m->gguf, i))[at]; return 0; }
    return -1;
}

static int key_int(const ag_model *m, const char *key, int il, int *out, char *why, size_t len) {
    const int64_t i = find(m, key);
    if (i < 0 || num_at(m, i, il, out) != 0) {
        if (why) ag_say(why, len, "the model has no %s.%s as a whole number%s", m->arch, key, il >= 0 ? " or a list of one a layer" : "");
        return -1;
    }
    return 0;
}

static int key_float(const ag_model *m, const char *key, float *out, char *why, size_t len) {
    const int64_t i = find(m, key);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_FLOAT32) {
        if (why) ag_say(why, len, "the model has no %s.%s as a float", m->arch, key);
        return -1;
    }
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
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld, %lld] where %s needs [%lld, %lld, 1, 1]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], m->arch, (long long)a, (long long)b);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b) do { if (!((dst) = tensor(m, il, name, a, b, 1, why, len))) return -1; } while (0)
#define MAYBE(dst, il, name, a, b) do { why[0] = 0; (dst) = tensor(m, il, name, a, b, 0, why, len); if (!(dst) && why[0]) return -1; } while (0)

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    int hd_full = 0, hv_full = 0, hv_swa = 0, shared = 0, n_expert = 0;
    if (key_int(m, "block_count", -1, &hp->n_layer, why, len) || key_int(m, "embedding_length", -1, &hp->n_embd, why, len) ||
        key_int(m, "context_length", -1, &hp->n_ctx_train, why, len) || key_int(m, "attention.key_length", -1, &hd_full, why, len) ||
        key_int(m, "attention.value_length", -1, &hv_full, why, len) || key_int(m, "attention.key_length_swa", -1, &hp->head_dim_swa, why, len) ||
        key_int(m, "attention.value_length_swa", -1, &hv_swa, why, len) || key_int(m, "attention.sliding_window", -1, &hp->n_swa, why, len) ||
        key_int(m, "rope.dimension_count", -1, &hp->n_rot, why, len) || key_int(m, "rope.dimension_count_swa", -1, &hp->n_rot_swa, why, len) ||
        key_int(m, "embedding_length_per_layer_input", -1, &hp->n_embd_per_layer, why, len) ||
        key_float(m, "rope.freq_base", &hp->freq_base, why, len) || key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len))
        return -1;
    hp->head_dim = hd_full;
    hp->freq_scale = hp->freq_scale_swa = 1.0f, hp->n_ctx_orig = hp->n_ctx_train, hp->v_norm = 1;
    hp->freq_base_swa = hp->freq_base;
    key_float(m, "rope.freq_base_swa", &hp->freq_base_swa, NULL, 0);
    hp->softcap = 0;
    key_float(m, "final_logit_softcapping", &hp->softcap, NULL, 0);
    key_int(m, "attention.shared_kv_layers", -1, &shared, NULL, 0);
    key_int(m, "expert_count", -1, &n_expert, NULL, 0);
    if (n_expert > 0) {
        ag_say(why, len, "this Gemma 4 is its MoE (%d experts); AIGearbox runs Gemma 4's dense models (12B, E2B, E4B, 31B) so far", n_expert);
        return -1;
    }
    hp->n_layer_kv = hp->n_layer - shared;
    if (hd_full != hv_full || hp->head_dim_swa != hv_swa || hp->n_layer_kv < 2 || hp->n_rot > hd_full || hp->n_rot_swa > hp->head_dim_swa ||
        hp->n_swa <= 0) {
        ag_say(why, len, "the model's settings do not fit together as gemma4 needs (keys %d and %d, values %d and %d, %d layers keeping their "
               "own keys and values of %d, window %d)", hd_full, hp->head_dim_swa, hv_full, hv_swa, hp->n_layer_kv, hp->n_layer, hp->n_swa);
        return -1;
    }
    const int64_t pk = find(m, "attention.sliding_window_pattern");
    if (pk < 0 || gguf_get_kv_type(m->gguf, pk) != GGUF_TYPE_ARRAY || gguf_get_arr_type(m->gguf, pk) != GGUF_TYPE_BOOL ||
        gguf_get_arr_n(m->gguf, pk) < (size_t)hp->n_layer) {
        ag_say(why, len, "the model has no %s.attention.sliding_window_pattern of one truth a layer", m->arch);
        return -1;
    }
    const int8_t *pattern = gguf_get_arr_data(m->gguf, pk);

    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, P = hp->n_embd_per_layer, L = hp->n_layer;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab);
    if (P > 0) {
        NEED(m->ple_embd, -1, "per_layer_token_embd.weight", P * L, hp->n_vocab);
        NEED(m->ple_model_proj, -1, "per_layer_model_proj.weight", E, P * L);
        NEED(m->ple_proj_norm, -1, "per_layer_proj_norm.weight", P, 1);
    }
    struct ggml_tensor *rope_freqs = NULL;

    m->layers = calloc((size_t)L, sizeof(*m->layers));
    for (int il = 0; il < L; il++) {
        ag_layer *Ly = &m->layers[il];
        int nh = 0, ff = 0;
        Ly->swa = pattern[il] != 0;
        Ly->hd = Ly->swa ? hp->head_dim_swa : hd_full;
        if (key_int(m, "attention.head_count", il, &nh, why, len) || key_int(m, "attention.head_count_kv", il, &Ly->nkv, why, len) ||
            key_int(m, "feed_forward_length", il, &ff, why, len))
            return -1;
        if (il == 0) hp->n_head = nh, hp->n_head_kv = Ly->nkv, hp->n_ff = ff;
        if (nh <= 0 || Ly->nkv <= 0 || nh % Ly->nkv != 0) {
            ag_say(why, len, "layer %d's heads (%d over %d key-value heads) do not fit together", il, nh, Ly->nkv);
            return -1;
        }
        Ly->kv_src = il < hp->n_layer_kv ? il : hp->n_layer_kv - (Ly->swa ? 2 : 1);
        if (Ly->kv_src != il && (m->layers[Ly->kv_src].swa != Ly->swa)) {
            ag_say(why, len, "layer %d reads layer %d's keys and values, which is not a layer of its kind", il, Ly->kv_src);
            return -1;
        }
        const int64_t hd = Ly->hd, nkv = Ly->nkv;
        NEED(Ly->attn_norm, il, "attn_norm.weight", E, 1);
        NEED(Ly->wq, il, "attn_q.weight", E, hd * nh);
        NEED(Ly->wo, il, "attn_output.weight", hd * nh, E);
        NEED(Ly->q_norm, il, "attn_q_norm.weight", hd, 1);
        if (Ly->kv_src == il) {
            NEED(Ly->wk, il, "attn_k.weight", E, hd * nkv);
            MAYBE(Ly->wv, il, "attn_v.weight", E, hd * nkv);
            NEED(Ly->k_norm, il, "attn_k_norm.weight", hd, 1);
        }
        NEED(Ly->post_norm, il, "post_attention_norm.weight", E, 1);
        MAYBE(Ly->out_scale, il, "layer_output_scale.weight", 1, 1);
        if (!Ly->swa) {
            if (!rope_freqs) NEED(rope_freqs, -1, "rope_freqs.weight", hd / 2, 1);
            Ly->rope_freqs = rope_freqs;
        }
        NEED(Ly->ffn_norm, il, "ffn_norm.weight", E, 1);
        NEED(Ly->ffn_gate, il, "ffn_gate.weight", E, ff);
        NEED(Ly->ffn_up, il, "ffn_up.weight", E, ff);
        NEED(Ly->ffn_down, il, "ffn_down.weight", ff, E);
        NEED(Ly->ffn_post_norm, il, "post_ffw_norm.weight", E, 1);
        if (P > 0) {
            NEED(Ly->ple_gate, il, "inp_gate.weight", E, P);
            NEED(Ly->ple_proj, il, "proj.weight", P, E);
            NEED(Ly->ple_norm, il, "post_norm.weight", E, 1);
        }
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &s->m->layers[il];
        if (L->kv_src != il) continue;
        const int64_t cells = L->swa ? (int64_t)s->swa_cells * s->n_slots : s->n_cells;
        s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, L->hd), (int64_t)L->hd * L->nkv, cells);
        s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, L->hd), (int64_t)L->hd * L->nkv, cells);
    }
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *rope(const ag_hparams *hp, const ag_layer *L, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos) {
    return ggml_rope_ext(c, x, pos, L->swa ? NULL : L->rope_freqs, L->swa ? hp->n_rot_swa : hp->n_rot, GGML_ROPE_TYPE_NEOX, hp->n_ctx_orig,
                         L->swa ? hp->freq_base_swa : hp->freq_base, L->swa ? hp->freq_scale_swa : hp->freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);
}

typedef struct {
    int64_t n, nst;
    struct ggml_tensor *pos, *mask, *mask_swa;
} rows_t;

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p, const rows_t *rw) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t hd = L->hd, nkv = L->nkv, nh = L->wq->ne[1] / hd, n = rw->n;
    struct ggml_tensor *q = ggml_format_name(ggml_mul_mat(c, L->wq, x), "Qcur-%d", il);
    q = ggml_reshape_3d(c, q, hd, nh, n);
    if (L->q_norm) q = norm(c, q, L->q_norm, hp->eps);
    q = ggml_format_name(rope(hp, L, c, q, rw->pos), "Qcur_pos-%d", il);
    if (hp->q_scale > 0) q = ggml_format_name(ggml_scale(c, q, hp->q_scale), "Qcur_scaled-%d", il);
    const int src = L->kv_src;
    struct ggml_tensor *kc = s->k[src], *vc = s->v[src];
    struct ggml_tensor *rows = L->swa ? p->kv_rows_swa : p->kv_rows, *mask = L->swa ? rw->mask_swa : rw->mask;
    ggml_build_forward_expand(gf, q);
    if (src == il) {
        struct ggml_tensor *k = ggml_mul_mat(c, L->wk, x);
        struct ggml_tensor *v = L->wv ? ggml_mul_mat(c, L->wv, x) : k;
        k = ggml_reshape_3d(c, k, hd, nkv, n);
        if (L->k_norm) k = norm(c, k, L->k_norm, hp->eps);
        v = ggml_reshape_3d(c, v, hd, nkv, n);
        if (hp->v_norm) v = ggml_rms_norm(c, v, hp->eps);
        k = ggml_format_name(rope(hp, L, c, k, p->pos), "Kcur_pos-%d", il);
        ggml_build_forward_expand(gf, v);
        ggml_build_forward_expand(gf, k);
        struct ggml_tensor *idxs = L->swa ? p->kv_idxs_swa : p->kv_idxs;
        ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, k, hd * nkv, n), idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, hd * nkv, n), idxs));
    }
    const int off = L->swa ? p->swa_off : p->kv_off;
    const int64_t n_kv = off >= 0 ? (L->swa ? p->n_kv_swa : p->n_kv_rows) : (L->swa ? p->n_kv_swa : p->n_kv);
    const size_t at = off >= 0 ? (size_t)off * kc->nb[1] : 0, at_v = off >= 0 ? (size_t)off * vc->nb[1] : 0;
    struct ggml_tensor *K = ggml_view_3d(c, kc, hd, nkv, n_kv, ggml_row_size(kc->type, hd), kc->nb[1], at);
    struct ggml_tensor *V = ggml_view_3d(c, vc, hd, nkv, n_kv, ggml_row_size(vc->type, hd), vc->nb[1], at_v);
    const int64_t ns = p->n_seqs, nst = rw->nst;
    struct ggml_tensor *qs = ggml_view_4d(c, q, hd, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *qp = ggml_permute(c, qs, 0, 2, 1, 3), *kp = ggml_permute(c, K, 0, 2, 1, 3), *vp = ggml_permute(c, V, 0, 2, 1, 3);
    struct ggml_tensor *o = off >= 0 ? ggml_flash_attn_ext(c, qp, kp, vp, mask, 1.0f, 0.0f, hp->attn_softcap)
                                     : ggml_flash_attn_ext_rows(c, qp, kp, vp, mask, rows, 1.0f, 0.0f, hp->attn_softcap);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_format_name(ggml_reshape_2d(c, o, hd * nh, n), "kqv_out-%d", il);
    return ggml_mul_mat(c, L->wo, o);
}

static struct ggml_tensor *per_layer_inputs(ag_session *s, struct ggml_context *c, ag_pass *p, struct ggml_tensor *x) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t P = hp->n_embd_per_layer, L = hp->n_layer, n = p->n;
    struct ggml_tensor *rows = ggml_get_rows(c, m->ple_embd, p->tokens ? p->tokens : p->ple_pad);
    rows = ggml_scale(c, rows, sqrtf((float)P) / sqrtf(2.0f));
    rows = ggml_reshape_3d(c, rows, P, L, rows->ne[1]);
    struct ggml_tensor *norm_w = ggml_scale(c, m->ple_proj_norm, 1.0f / sqrtf(2.0f));
    struct ggml_tensor *proj = ggml_reshape_3d(c, ggml_mul_mat(c, m->ple_model_proj, x), P, L, n);
    const float proj_scale = 1.0f / sqrtf((float)hp->n_embd);
    proj = ggml_mul(c, ggml_rms_norm(c, proj, hp->eps / (proj_scale * proj_scale)), norm_w);
    return ggml_permute(c, ggml_add(c, proj, rows), 0, 2, 1, 3);
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n, E = hp->n_embd;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, E, n) : NULL;
    p->ple_pad = p->embd_in && m->ple_embd ? ggml_new_tensor_1d(c, GGML_TYPE_I32, 1) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    const int sw = hp->n_swa > 0;
    p->mask_swa = sw ? ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows_swa, p->n_seq_tokens, 1, p->n_seqs) : NULL;
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_rows_swa = p->swa_off >= 0 || !sw ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->kv_idxs_swa = sw ? ggml_new_tensor_1d(c, GGML_TYPE_I64, n) : NULL;
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *inputs[] = {p->tokens, p->embd, p->ple_pad, p->pos, p->mask, p->mask_swa, p->out_ids, p->kv_rows, p->kv_rows_swa,
                                    p->kv_idxs, p->kv_idxs_swa, p->seq_ids};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); i++)
        if (inputs[i]) ggml_set_input(inputs[i]);

    struct ggml_tensor *x = p->embd ? p->embd : ggml_scale(c, ggml_get_rows(c, m->tok_embd, p->tokens), sqrtf((float)E));
    ggml_set_name(x, "inp_scaled");
    struct ggml_tensor *ple = m->ple_embd ? per_layer_inputs(s, c, p, x) : NULL;
    const int prune = hp->n_layer_kv > 0 && hp->n_layer_kv < hp->n_layer;
    rows_t rw = {n, p->n_seq_tokens, p->pos, p->mask, p->mask_swa};
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        if (prune && il == hp->n_layer_kv) {
            const int64_t nso = p->n_slice_out, nr = (int64_t)p->n_seqs * nso;
            p->prune_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, nr);
            p->prune_keep = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
            p->out_mask = ggml_new_tensor_4d(c, p->mask->type, p->mask->ne[0], nso, 1, p->n_seqs);
            p->out_mask_swa = ggml_new_tensor_4d(c, p->mask_swa->type, p->mask_swa->ne[0], nso, 1, p->n_seqs);
            ggml_set_input(p->prune_ids), ggml_set_input(p->prune_keep), ggml_set_input(p->out_mask), ggml_set_input(p->out_mask_swa);
            x = ggml_get_rows(c, x, p->prune_ids);
            rw.pos = ggml_reshape_1d(c, ggml_get_rows(c, ggml_reshape_2d(c, p->pos, 1, n), p->prune_ids), nr);
            rw.n = nr, rw.nst = nso, rw.mask = p->out_mask, rw.mask_swa = p->out_mask_swa;
        }
        struct ggml_tensor *res = x;
        struct ggml_tensor *cur = ggml_format_name(norm(c, x, L->attn_norm, hp->eps), "attn_norm-%d", il);
        cur = ggml_format_name(attention(s, c, gf, L, il, cur, p, &rw), "attn_out_proj-%d", il);
        const int last = il == hp->n_layer - 1 && !prune;
        if (last) {
            cur = ggml_get_rows(c, cur, p->out_ids);
            res = ggml_get_rows(c, res, p->out_ids);
        }
        if (L->post_norm) cur = ggml_format_name(norm(c, cur, L->post_norm, hp->eps), "attn_post_norm-%d", il);
        struct ggml_tensor *attn_out = ggml_format_name(ggml_add(c, cur, res), "attn_out-%d", il);
        cur = ggml_format_name(norm(c, attn_out, L->ffn_norm, hp->eps), "ffn_norm-%d", il);
        struct ggml_tensor *up = ggml_mul_mat(c, L->ffn_up, cur);
        struct ggml_tensor *gt = ggml_mul_mat(c, L->ffn_gate, cur);
        cur = ggml_format_name(ggml_mul_mat(c, L->ffn_down, ggml_geglu_split(c, gt, up)), "ffn_out-%d", il);
        if (L->ffn_post_norm) cur = ggml_format_name(norm(c, cur, L->ffn_post_norm, hp->eps), "ffn_post_norm-%d", il);
        cur = ggml_add(c, cur, attn_out);
        if (ple) {
            struct ggml_tensor *g = ggml_gelu(c, ggml_mul_mat(c, L->ple_gate, cur));
            struct ggml_tensor *mine = ggml_view_2d(c, ple, ple->ne[0], ple->ne[1], ple->nb[1], (size_t)il * ple->nb[2]);
            if (prune && il >= hp->n_layer_kv) mine = ggml_get_rows(c, mine, p->prune_ids);
            else if (last) mine = ggml_get_rows(c, mine, p->out_ids);
            g = ggml_mul_mat(c, L->ple_proj, ggml_mul(c, g, mine));
            cur = ggml_add(c, cur, norm(c, g, L->ple_norm, hp->eps));
        }
        if (L->out_scale) cur = ggml_mul(c, cur, L->out_scale);
        x = ggml_format_name(cur, "l_out-%d", il);
    }
    if (prune) x = ggml_get_rows(c, x, p->prune_keep);
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    struct ggml_tensor *logits = ggml_mul_mat(c, m->output, x);
    if (hp->softcap > 0) logits = ggml_scale(c, ggml_tanh(c, ggml_scale(c, logits, 1.0f / hp->softcap)), hp->softcap);
    p->logits = ggml_set_name(logits, "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

static int bind_gemma(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    const int g = !strcmp(m->arch, "gemma3") ? 3 : !strcmp(m->arch, "gemma2") ? 2 : 1;
    int nh = 0, nkv = 0, hd = 0, hv = 0;
    if (key_int(m, "block_count", -1, &hp->n_layer, why, len) || key_int(m, "embedding_length", -1, &hp->n_embd, why, len) ||
        key_int(m, "context_length", -1, &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", 0, &nh, why, len) ||
        key_int(m, "feed_forward_length", 0, &hp->n_ff, why, len) || key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len))
        return -1;
    nkv = nh;
    key_int(m, "attention.head_count_kv", 0, &nkv, NULL, 0);
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0 || hp->n_layer <= 0) {
        ag_say(why, len, "the model's %d heads over %d key-value heads do not fit together", nh, nkv);
        return -1;
    }
    hd = hv = hp->n_embd / nh;
    key_int(m, "attention.key_length", -1, &hd, NULL, 0);
    key_int(m, "attention.value_length", -1, &hv, NULL, 0);
    hp->n_rot = hd;
    key_int(m, "rope.dimension_count", -1, &hp->n_rot, NULL, 0);
    if (hv != hd || hp->n_rot > hd) {
        ag_say(why, len, "the model's keys (%d), values (%d) and rope (%d) do not fit together as %s needs", hd, hv, hp->n_rot, m->arch);
        return -1;
    }
    hp->n_head = nh, hp->n_head_kv = nkv, hp->head_dim = hp->head_dim_swa = hd, hp->n_rot_swa = hp->n_rot, hp->n_layer_kv = hp->n_layer;
    hp->freq_base = 10000.0f;
    key_float(m, "rope.freq_base", &hp->freq_base, NULL, 0);
    const int64_t ks = find(m, "rope.scaling.type");
    const char *st = ks >= 0 && gguf_get_kv_type(m->gguf, ks) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, ks) : "linear";
    float f = 0.0f;
    if (key_float(m, "rope.scaling.factor", &f, NULL, 0)) key_float(m, "rope.scale_linear", &f, NULL, 0);
    if (strcmp(st, "linear") && strcmp(st, "none")) {
        ag_say(why, len, "the model's rope is scaled by %s; AIGearbox scales %s's linearly, so far", st, m->arch);
        return -1;
    }
    hp->freq_scale = !strcmp(st, "none") || f == 0.0f ? 1.0f : 1.0f / f;
    hp->n_ctx_orig = hp->n_ctx_train;
    key_int(m, "rope.scaling.original_context_length", -1, &hp->n_ctx_orig, NULL, 0);
    int n_pattern = 0;
    hp->n_swa = 0;
    if (g == 2) {
        hp->n_swa = 4096, n_pattern = 2, hp->freq_base_swa = hp->freq_base, hp->freq_scale_swa = hp->freq_scale;
        key_int(m, "attention.sliding_window", -1, &hp->n_swa, NULL, 0);
    } else if (g == 3 && !key_int(m, "attention.sliding_window", -1, &hp->n_swa, NULL, 0) && hp->n_swa > 0) {
        n_pattern = 6, hp->freq_base_swa = 10000.0f, hp->freq_scale_swa = 1.0f;
    } else hp->n_swa = 0;
    if (hp->n_swa > 0) key_float(m, "rope.freq_base_swa", &hp->freq_base_swa, NULL, 0);
    const int64_t pk = hp->n_swa > 0 ? find(m, "attention.sliding_window_pattern") : -1;
    const void *pat = NULL;
    enum gguf_type pat_t = GGUF_TYPE_BOOL;
    if (pk >= 0 && gguf_get_kv_type(m->gguf, pk) == GGUF_TYPE_ARRAY) {
        pat_t = gguf_get_arr_type(m->gguf, pk);
        if ((pat_t != GGUF_TYPE_BOOL && pat_t != GGUF_TYPE_INT32 && pat_t != GGUF_TYPE_UINT32) || gguf_get_arr_n(m->gguf, pk) < (size_t)hp->n_layer) {
            ag_say(why, len, "the model's %s.attention.sliding_window_pattern is not one truth a layer", m->arch);
            return -1;
        }
        pat = gguf_get_arr_data(m->gguf, pk);
    } else if (pk >= 0) key_int(m, "attention.sliding_window_pattern", -1, &n_pattern, NULL, 0);
    const int big = (g == 2 && hp->n_layer == 46) || (g == 3 && hp->n_layer == 62);
    hp->q_scale = big ? 1.0f / sqrtf((float)(hp->n_embd / nh)) : 1.0f / sqrtf((float)hd);
    hp->attn_softcap = 0.0f, hp->softcap = 0.0f, hp->v_norm = 0;
    if (g == 2) {
        hp->attn_softcap = 50.0f, hp->softcap = 30.0f;
        key_float(m, "attn_logit_softcapping", &hp->attn_softcap, NULL, 0);
    }
    if (g >= 2) key_float(m, "final_logit_softcapping", &hp->softcap, NULL, 0);

    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, L = hp->n_layer, ff = hp->n_ff;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1);
    m->output = m->tok_embd;
    if (g == 3 && ggml_get_tensor(m->meta, "output.weight")) NEED(m->output, -1, "output.weight", E, hp->n_vocab);
    m->layers = calloc((size_t)L, sizeof(*m->layers));
    for (int il = 0; il < L; il++) {
        ag_layer *Ly = &m->layers[il];
        Ly->swa = hp->n_swa > 0 && (pat ? (pat_t == GGUF_TYPE_BOOL ? ((const int8_t *)pat)[il] != 0 : ((const int32_t *)pat)[il] != 0)
                                        : n_pattern == 0 || il % n_pattern < n_pattern - 1);
        Ly->hd = (int)hd, Ly->nkv = nkv, Ly->kv_src = il;
        NEED(Ly->attn_norm, il, "attn_norm.weight", E, 1);
        NEED(Ly->wq, il, "attn_q.weight", E, hd * nh);
        NEED(Ly->wk, il, "attn_k.weight", E, hd * nkv);
        NEED(Ly->wv, il, "attn_v.weight", E, hd * nkv);
        NEED(Ly->wo, il, "attn_output.weight", hd * nh, E);
        if (g == 3) {
            NEED(Ly->q_norm, il, "attn_q_norm.weight", hd, 1);
            NEED(Ly->k_norm, il, "attn_k_norm.weight", hd, 1);
        }
        if (g >= 2) {
            NEED(Ly->post_norm, il, "post_attention_norm.weight", E, 1);
            NEED(Ly->ffn_post_norm, il, "post_ffw_norm.weight", E, 1);
        }
        NEED(Ly->ffn_norm, il, "ffn_norm.weight", E, 1);
        NEED(Ly->ffn_gate, il, "ffn_gate.weight", E, ff);
        NEED(Ly->ffn_up, il, "ffn_up.weight", E, ff);
        NEED(Ly->ffn_down, il, "ffn_down.weight", ff, E);
    }
    return 0;
}

static struct ggml_tensor *tensor3(ag_model *m, const char *name, int64_t a, int64_t b, int64_t d, char *why, size_t len) {
    struct ggml_tensor *t = ggml_get_tensor(m->meta, name);
    if (!t) { ag_say(why, len, "the model has no tensor %s", name); return NULL; }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != d || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld, %lld] where gemma3n needs [%lld, %lld, %lld, 1]", name, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], (long long)a, (long long)b, (long long)d);
        return NULL;
    }
    return t;
}

static int bind_gemma3n(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    int nh = 0, nkv = 0, hd = 0, shared = 0;
    if (key_int(m, "block_count", -1, &hp->n_layer, why, len) || key_int(m, "embedding_length", -1, &hp->n_embd, why, len) ||
        key_int(m, "context_length", -1, &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", 0, &nh, why, len) ||
        key_int(m, "attention.head_count_kv", 0, &nkv, why, len) || key_int(m, "attention.sliding_window", -1, &hp->n_swa, why, len) ||
        key_float(m, "rope.freq_base", &hp->freq_base, why, len) || key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len))
        return -1;
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0) { ag_say(why, len, "the model's %d heads over %d key-value heads do not fit together", nh, nkv); return -1; }
    hd = hp->n_embd / nh;
    if (key_int(m, "attention.key_length", -1, &hd, NULL, 0)) key_int(m, "head_dim", -1, &hd, NULL, 0);
    hp->n_head = nh, hp->n_head_kv = nkv, hp->head_dim = hp->head_dim_swa = hd, hp->n_rot = hp->n_rot_swa = hd;
    hp->freq_base_swa = 10000.0f;
    if (key_float(m, "rope.freq_base_swa", &hp->freq_base_swa, NULL, 0)) key_float(m, "rope.freq_base_local", &hp->freq_base_swa, NULL, 0);
    hp->freq_scale = hp->freq_scale_swa = 1.0f, hp->n_ctx_orig = hp->n_ctx_train;
    hp->q_scale = 0.0f, hp->attn_softcap = 0.0f, hp->v_norm = 1;
    hp->softcap = 30.0f;
    hp->n_layer_kv = 20;
    if (!key_int(m, "attention.shared_kv_layers", -1, &shared, NULL, 0)) hp->n_layer_kv = hp->n_layer - shared;
    hp->gemma3n = 1, hp->n_altup = 4, hp->i_altup_act = 0;
    key_int(m, "altup.num_inputs", -1, &hp->n_altup, NULL, 0);
    key_int(m, "altup.active_idx", -1, &hp->i_altup_act, NULL, 0);
    hp->n_layer_sparsity = 10, hp->sparsity_mul = 1.6448533535003662f;
    hp->n_embd_per_layer = 256;
    key_int(m, "embedding_length_per_layer_input", -1, &hp->n_embd_per_layer, NULL, 0);
    if (hp->n_altup < 2 || hp->i_altup_act != 0 || hp->n_layer_kv < 2 || hp->n_layer_kv > hp->n_layer || hp->n_swa <= 0) {
        ag_say(why, len, "the model's settings do not fit together as gemma3n needs (%d streams, the active %d, %d layers keeping their own "
               "keys and values of %d, window %d)", hp->n_altup, hp->i_altup_act, hp->n_layer_kv, hp->n_layer, hp->n_swa);
        return -1;
    }
    const int64_t pk = find(m, "attention.sliding_window_pattern");
    const int8_t *pattern = pk >= 0 && gguf_get_kv_type(m->gguf, pk) == GGUF_TYPE_ARRAY && gguf_get_arr_type(m->gguf, pk) == GGUF_TYPE_BOOL &&
                            gguf_get_arr_n(m->gguf, pk) >= (size_t)hp->n_layer ? gguf_get_arr_data(m->gguf, pk) : NULL;

    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, P = hp->n_embd_per_layer, L = hp->n_layer, A = hp->n_altup;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab);
    if (!(m->altup_proj = tensor3(m, "altup_proj.weight", E, E, A - 1, why, len)) ||
        !(m->altup_unembd = tensor3(m, "altup_unembd_proj.weight", E, E, A - 1, why, len)))
        return -1;
    NEED(m->ple_embd, -1, "per_layer_token_embd.weight", P * L, hp->n_vocab);
    NEED(m->ple_model_proj, -1, "per_layer_model_proj.weight", E, P * L);
    NEED(m->ple_proj_norm, -1, "per_layer_proj_norm.weight", P, 1);
    m->layers = calloc((size_t)L, sizeof(*m->layers));
    for (int il = 0; il < L; il++) {
        ag_layer *Ly = &m->layers[il];
        int ff = 0;
        if (key_int(m, "feed_forward_length", il, &ff, why, len)) return -1;
        if (il == 0) hp->n_ff = ff;
        Ly->swa = pattern ? pattern[il] != 0 : il % 5 < 4;
        Ly->hd = hd, Ly->nkv = nkv;
        Ly->kv_src = il < hp->n_layer_kv ? il : hp->n_layer_kv - (Ly->swa ? 2 : 1);
        if (Ly->kv_src != il && m->layers[Ly->kv_src].swa != Ly->swa) {
            ag_say(why, len, "layer %d reads layer %d's keys and values, which is not a layer of its kind", il, Ly->kv_src);
            return -1;
        }
        NEED(Ly->attn_norm, il, "attn_norm.weight", E, 1);
        NEED(Ly->wq, il, "attn_q.weight", E, (int64_t)hd * nh);
        NEED(Ly->wo, il, "attn_output.weight", (int64_t)hd * nh, E);
        NEED(Ly->q_norm, il, "attn_q_norm.weight", hd, 1);
        if (Ly->kv_src == il) {
            NEED(Ly->wk, il, "attn_k.weight", E, (int64_t)hd * nkv);
            NEED(Ly->wv, il, "attn_v.weight", E, (int64_t)hd * nkv);
            NEED(Ly->k_norm, il, "attn_k_norm.weight", hd, 1);
        }
        NEED(Ly->post_norm, il, "post_attention_norm.weight", E, 1);
        NEED(Ly->ffn_norm, il, "ffn_norm.weight", E, 1);
        NEED(Ly->ffn_gate, il, "ffn_gate.weight", E, ff);
        NEED(Ly->ffn_up, il, "ffn_up.weight", E, ff);
        NEED(Ly->ffn_down, il, "ffn_down.weight", ff, E);
        NEED(Ly->ffn_post_norm, il, "post_ffw_norm.weight", E, 1);
        NEED(Ly->ple_gate, il, "inp_gate.weight", E, P);
        NEED(Ly->ple_proj, il, "proj.weight", P, E);
        NEED(Ly->ple_norm, il, "post_norm.weight", E, 1);
        NEED(Ly->altup_correct, il, "altup_correct_coef.weight", A, A);
        NEED(Ly->altup_scale, il, "altup_correct_scale.weight", E, 1);
        NEED(Ly->altup_predict, il, "altup_predict_coef.weight", A, A * A);
        NEED(Ly->altup_router, il, "altup_router.weight", E, A);
        NEED(Ly->altup_router_norm, il, "altup_router_norm.weight", E, 1);
        struct ggml_tensor *ll = ggml_get_tensor(m->meta, "blk.0.laurel_l.weight");
        const int64_t rank = ll ? ll->ne[1] : 64;
        NEED(Ly->laurel_l, il, "laurel_l.weight", E, rank);
        NEED(Ly->laurel_r, il, "laurel_r.weight", rank, E);
        NEED(Ly->laurel_norm, il, "laurel_post_norm.weight", E, 1);
    }
    return 0;
}

static struct ggml_tensor *slice3n(struct ggml_context *c, struct ggml_tensor *x, int i) {
    return ggml_view_2d(c, x, x->ne[0], x->ne[1], ggml_row_size(x->type, x->ne[0]), (size_t)i * x->ne[0] * x->ne[1] * ggml_element_size(x));
}
static struct ggml_tensor *magnitude(struct ggml_context *c, struct ggml_tensor *x) {
    return ggml_sqrt(c, ggml_sum_rows(c, ggml_sqr(c, x)));
}
static struct ggml_tensor *modalities(struct ggml_context *c, const ag_hparams *hp, const ag_layer *L, struct ggml_tensor *x) {
    struct ggml_tensor *r = ggml_scale(c, norm(c, x, L->altup_router_norm, hp->eps), 1.0f / (float)hp->n_embd);
    return ggml_tanh(c, ggml_mul_mat(c, L->altup_router, r));
}

static void graph_gemma3n(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n, E = hp->n_embd, P = hp->n_embd_per_layer, NL = hp->n_layer, A = hp->n_altup;
    const int act = hp->i_altup_act;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, E, n) : NULL;
    p->ple_pad = p->embd_in ? ggml_new_tensor_1d(c, GGML_TYPE_I32, 1) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->mask_swa = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows_swa, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_rows_swa = p->swa_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->kv_idxs_swa = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *inputs[] = {p->tokens, p->embd, p->ple_pad, p->pos, p->mask, p->mask_swa, p->out_ids, p->kv_rows, p->kv_rows_swa,
                                    p->kv_idxs, p->kv_idxs_swa, p->seq_ids};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); i++)
        if (inputs[i]) ggml_set_input(inputs[i]);

    struct ggml_tensor *x = p->embd ? p->embd : ggml_scale(c, ggml_get_rows(c, m->tok_embd, p->tokens), sqrtf((float)E));
    ggml_set_name(x, "inp_scaled");
    struct ggml_tensor *ple = ggml_get_rows(c, m->ple_embd, p->tokens ? p->tokens : p->ple_pad);
    ple = ggml_scale(c, ggml_reshape_3d(c, ple, P, NL, ple->ne[1]), sqrtf((float)P));
    struct ggml_tensor *proj = ggml_scale(c, ggml_mul_mat(c, m->ple_model_proj, x), 1.0f / sqrtf((float)E));
    proj = norm(c, ggml_reshape_3d(c, proj, P, NL, n), m->ple_proj_norm, hp->eps);
    ple = ggml_scale(c, ggml_add(c, proj, ple), 1.0f / sqrtf(2.0f));
    ple = ggml_set_name(ggml_cont(c, ggml_permute(c, ple, 0, 2, 1, 3)), "inp_per_layer");
    {
        struct ggml_tensor *target = magnitude(c, x);
        struct ggml_tensor *added = ggml_mul_mat(c, m->altup_proj, ggml_repeat_4d(c, x, E, n, A - 1, 1));
        added = ggml_div(c, ggml_mul(c, added, target), magnitude(c, added));
        x = ggml_set_name(ggml_concat(c, x, added, 2), "inp_stacked");
    }
    rows_t rw = {n, p->n_seq_tokens, p->pos, p->mask, p->mask_swa};
    for (int il = 0; il < NL; il++) {
        const ag_layer *L = &m->layers[il];
        struct ggml_tensor *pred;
        {
            struct ggml_tensor *coefs = ggml_mul_mat(c, L->altup_predict, modalities(c, hp, L, slice3n(c, x, act)));
            coefs = ggml_reshape_3d(c, coefs, A, A, n);
            struct ggml_tensor *xp = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
            pred = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, xp, coefs), 0, 2, 1, 3));
            pred = ggml_format_name(ggml_add(c, pred, x), "predictions-%d", il);
        }
        struct ggml_tensor *active = slice3n(c, pred, act);
        struct ggml_tensor *cur = ggml_format_name(norm(c, active, L->attn_norm, hp->eps), "attn_norm-%d", il);
        struct ggml_tensor *laurel = ggml_mul_mat(c, L->laurel_r, ggml_mul_mat(c, L->laurel_l, cur));
        laurel = ggml_format_name(ggml_add(c, norm(c, laurel, L->laurel_norm, hp->eps), cur), "laurel_out-%d", il);
        cur = attention(s, c, gf, L, il, cur, p, &rw);
        cur = ggml_format_name(ggml_add(c, norm(c, cur, L->post_norm, hp->eps), active), "attn_gated-%d", il);
        struct ggml_tensor *attn_laurel = ggml_format_name(ggml_scale(c, ggml_add(c, cur, laurel), 1.0f / sqrtf(2.0f)), "attn_laurel-%d", il);
        cur = norm(c, attn_laurel, L->ffn_norm, hp->eps);
        struct ggml_tensor *up = ggml_mul_mat(c, L->ffn_up, cur), *gt = ggml_mul_mat(c, L->ffn_gate, cur);
        if (il < hp->n_layer_sparsity) {
            struct ggml_tensor *mean = ggml_mean(c, gt);
            struct ggml_tensor *sd = ggml_sqrt(c, ggml_scale(c, ggml_sum_rows(c, ggml_sqr(c, ggml_sub(c, gt, mean))), 1.0f / (float)(gt->ne[0] - 1)));
            gt = ggml_relu(c, ggml_sub(c, gt, ggml_add(c, mean, ggml_scale(c, sd, hp->sparsity_mul))));
        }
        cur = ggml_format_name(ggml_mul_mat(c, L->ffn_down, ggml_mul(c, up, ggml_gelu(c, gt))), "ffn_out-%d", il);
        cur = ggml_format_name(norm(c, cur, L->ffn_post_norm, hp->eps), "ffn_post_norm-%d", il);
        cur = ggml_format_name(ggml_add(c, cur, attn_laurel), "attn_ffw_laurel_gated-%d", il);
        struct ggml_tensor *corr;
        {
            struct ggml_tensor *innov = ggml_sub(c, cur, slice3n(c, pred, act));
            struct ggml_tensor *coefs = ggml_scale_bias(c, ggml_mul_mat(c, L->altup_correct, modalities(c, hp, L, cur)), 1.0f, 1.0f);
            coefs = ggml_cont_3d(c, ggml_transpose(c, coefs), 1, n, A);
            corr = ggml_format_name(ggml_add(c, ggml_mul(c, ggml_repeat_4d(c, innov, E, n, A, 1), coefs), pred), "corrected-%d", il);
        }
        struct ggml_tensor *first = ggml_mul(c, slice3n(c, corr, act), L->altup_scale);
        first = ggml_gelu(c, ggml_mul_mat(c, L->ple_gate, first));
        first = ggml_mul(c, first, slice3n(c, ple, il));
        first = ggml_format_name(norm(c, ggml_mul_mat(c, L->ple_proj, first), L->ple_norm, hp->eps), "first_prediction_out-%d", il);
        struct ggml_tensor *rest = ggml_view_3d(c, corr, E, n, A - 1, ggml_row_size(corr->type, E), ggml_row_size(corr->type, E * n),
                                                (size_t)E * n * ggml_element_size(corr));
        x = ggml_format_name(ggml_concat(c, slice3n(c, corr, 0), ggml_add(c, rest, first), 2), "l_out-%d", il);
    }
    {
        struct ggml_tensor *target = magnitude(c, slice3n(c, x, act));
        struct ggml_tensor *alt = ggml_view_3d(c, x, E, n, A - 1, ggml_row_size(x->type, E), ggml_row_size(x->type, E * n),
                                               (size_t)E * n * ggml_element_size(x));
        struct ggml_tensor *un = ggml_mul_mat(c, m->altup_unembd, alt);
        un = ggml_div(c, ggml_mul(c, un, target), magnitude(c, un));
        struct ggml_tensor *cur = slice3n(c, x, 0);
        for (int i = 0; i < A - 1; i++) cur = ggml_add(c, cur, slice3n(c, un, i));
        x = ggml_set_name(ggml_scale(c, cur, 1.0f / (float)A), "unembd_merged");
    }
    x = ggml_get_rows(c, x, p->out_ids);
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    struct ggml_tensor *logits = ggml_mul_mat(c, m->output, x);
    logits = ggml_scale(c, ggml_tanh(c, ggml_scale(c, logits, 1.0f / hp->softcap)), hp->softcap);
    p->logits = ggml_set_name(logits, "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

const ag_family ag_family_gemma3n = {"gemma3n", bind_gemma3n, state, graph_gemma3n, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_gemma4 = {"gemma4", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_gemma = {"gemma", bind_gemma, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_gemma2 = {"gemma2", bind_gemma, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_gemma3 = {"gemma3", bind_gemma, state, graph, NULL, NULL, 1, NULL, NULL};
