#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

enum { CTRL_Q, CTRL_K, CTRL_V, CTRL_FFN, N_CTRL };

typedef struct {
    struct ggml_tensor *gate, *q_clip, *sink_proj, *rel, *rel_bias, *rel_clip;
    struct ggml_tensor *k_conv, *v_conv, *post_conv, *ffn_post_conv;
    struct ggml_tensor *q_inp_norm, *k_inp_norm, *v_inp_norm, *k_conv_proj, *v_conv_proj;
    struct ggml_tensor *attn_res_query, *ffn_res_query, *gate_up_exps;
    struct ggml_tensor *msg_query, *ctrl_down[N_CTRL], *ctrl_gain[N_CTRL], *ctrl_forget[N_CTRL];
} ink_layer;

typedef struct {
    int loop, n_phys, core_start, core_end, n_passes, gate_rank;
    int n_rel, n_conv, block, n_vocab_padded, n_ff_exp;
    float qk_clip, rel_clip, log_floor, log_alpha, situ_beta, situ_lb, w_scale, softcap;
    int64_t conv_ch;
    struct ggml_tensor *tok_norm, *out_res_query;
    ink_layer L[];
} ink_t;

static int64_t find_key(const ag_model *m, const char *key) {
    char full[160];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    return gguf_find_key(m->gguf, full);
}

static int key_int_at(const ag_model *m, const char *key, int il, int *out) {
    const int64_t i = find_key(m, key);
    if (i < 0) return -1;
    enum gguf_type t = gguf_get_kv_type(m->gguf, i);
    const void *d = NULL;
    if (t == GGUF_TYPE_ARRAY) {
        t = gguf_get_arr_type(m->gguf, i);
        if (il < 0 || (size_t)il >= gguf_get_arr_n(m->gguf, i)) return -1;
        d = (const char *)gguf_get_arr_data(m->gguf, i) + (size_t)il * (t == GGUF_TYPE_UINT8 || t == GGUF_TYPE_INT8 || t == GGUF_TYPE_BOOL ? 1 : 4);
    }
    switch (t) {
        case GGUF_TYPE_UINT32: *out = (int)(d ? *(const uint32_t *)d : gguf_get_val_u32(m->gguf, i)); return 0;
        case GGUF_TYPE_INT32: *out = d ? *(const int32_t *)d : gguf_get_val_i32(m->gguf, i); return 0;
        case GGUF_TYPE_BOOL: *out = d ? *(const int8_t *)d != 0 : gguf_get_val_bool(m->gguf, i); return 0;
        default: return -1;
    }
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
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld] where Inkling 2 needs [%lld, %lld, %lld]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)a, (long long)b, (long long)c);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b, c) do { if (!((dst) = tensor(m, il, name, a, b, c, 1, why, len))) return -1; } while (0)
#define MAYBE(dst, il, name, a, b, c) do { (dst) = tensor(m, il, name, a, b, c, 0, why, len); if (!(dst) && why && *why) return -1; } while (0)

static int phys_of(const ink_t *k, int il) {
    return il < k->n_phys ? il : k->core_start + (il - k->n_phys) % (k->core_end - k->core_start);
}

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    if (why && len) why[0] = 0;
    const int loop = !strcmp(m->arch, "inkling2_loop");
    int n_phys = 0, extent = 0, n_rel = 0, n_conv = 0, block = 0, vp = 0, vu = 0, floor_ = 0;
    if (key_int_at(m, "block_count", -1, &n_phys) || key_int_at(m, "embedding_length", -1, &hp->n_embd) ||
        key_int_at(m, "context_length", -1, &hp->n_ctx_train) || key_int_at(m, "expert_count", -1, &hp->n_expert) ||
        key_int_at(m, "expert_used_count", -1, &hp->n_expert_used) || key_int_at(m, "attention.sliding_window", -1, &hp->n_swa) ||
        key_int_at(m, "attention.relative_length", -1, &n_rel) || key_int_at(m, "attention.relative_extent", -1, &extent) ||
        key_int_at(m, "shortconv.l_cache", -1, &n_conv) || key_int_at(m, "attn_res.block_size", -1, &block) ||
        key_int_at(m, "vocab_size", -1, &vp) || key_int_at(m, "vocab_size_unpadded", -1, &vu) ||
        key_int_at(m, "attention.log_scale_floor", -1, &floor_) || key_int_at(m, "attention.head_count", 0, &hp->n_head) ||
        key_int_at(m, "attention.head_count_kv", 0, &hp->n_head_kv) || key_int_at(m, "attention.key_length", -1, &hp->head_dim)) {
        ag_say(why, len, "the model lacks one of Inkling 2's settings (its layers, width, experts, window, relative bias, convolutions, "
               "blocks, vocabulary or heads)");
        return -1;
    }
    int n_ff_exp = 0;
    if (key_int_at(m, "expert_feed_forward_length", -1, &n_ff_exp) && key_int_at(m, "expert_feed_forward_length", 0, &n_ff_exp)) {
        ag_say(why, len, "the model has no expert_feed_forward_length");
        return -1;
    }
    int core_start = 0, core_end = 0, n_passes = 1, gate_rank = 0, varying = 0;
    if (loop && (key_int_at(m, "loop.start", -1, &core_start) || key_int_at(m, "loop.end", -1, &core_end) ||
                 key_int_at(m, "loop.count", -1, &n_passes) || key_int_at(m, "loop.gate_rank", -1, &gate_rank))) {
        ag_say(why, len, "the model names no loop (its start, end, count and gate rank)");
        return -1;
    }
    if (loop) key_int_at(m, "loop.varying", -1, &varying);
    if (loop && varying) {
        ag_say(why, len, "the model's loop varies its passes, which AIGearbox does not run yet");
        return -1;
    }
    const int E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, X = hp->n_expert;
    if (n_phys <= 0 || n_phys > 512 || nkv <= 0 || nh % nkv || hp->n_expert_used <= 0 || hp->n_expert_used > X || n_conv < 2 || n_conv > 64 ||
        block <= 0 || n_rel <= 0 || extent <= 0 || hp->n_swa <= 0 || vu <= 0 || vu > vp || floor_ <= 0 ||
        (loop && (n_passes < 2 || gate_rank <= 0 || core_start <= 0 || core_start >= core_end || core_end > n_phys || core_start % block ||
                  core_end % block))) {
        ag_say(why, len, "the model's settings do not fit together as Inkling 2 needs");
        return -1;
    }
    const int n_slot = loop ? n_phys + (n_passes - 1) * (core_end - core_start) : n_phys;
    ink_t *k = calloc(1, sizeof(*k) + sizeof(ink_layer) * (size_t)n_phys);
    m->own = k;
    k->loop = loop, k->n_phys = n_phys, k->core_start = core_start, k->core_end = core_end, k->n_passes = n_passes, k->gate_rank = gate_rank;
    k->n_rel = n_rel, k->n_conv = n_conv, k->block = block, k->n_vocab_padded = vp, k->n_ff_exp = n_ff_exp;
    k->log_floor = (float)floor_;
    k->softcap = 0.0f;
    if (key_float(m, "attention.qk_clip", &k->qk_clip) || key_float(m, "attention.relative_clip", &k->rel_clip) ||
        key_float(m, "attention.log_scale_alpha", &k->log_alpha) || key_float(m, "activation.situ_beta", &k->situ_beta) ||
        key_float(m, "activation.situ_linear_beta", &k->situ_lb) || key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps)) {
        ag_say(why, len, "the model lacks one of Inkling 2's scales (its clips, log scale, SiTU's betas or its norm's epsilon)");
        return -1;
    }
    k->w_scale = 0.0f;
    key_float(m, "expert_weights_scale", &k->w_scale);
    key_float(m, "final_logit_softcapping", &k->softcap);
    if (!(k->qk_clip > 0) || !(k->rel_clip > 0) || !(k->situ_beta > 0) || !(k->situ_lb > 0) || !(hp->eps > 0) || !(k->log_alpha >= 0)) {
        ag_say(why, len, "the model's clips and scales must be finite and positive, as llama.cpp's inkling2 asks");
        return -1;
    }
    hp->n_layer = n_slot;
    hp->n_ff_exp = n_ff_exp;
    hp->rel_extent = extent;
    hp->n_rot = 0;
    hp->swa_chunked = 0;
    k->conv_ch = 2 * (int64_t)hd * nkv + 2 * (int64_t)E;
    m->layers = calloc((size_t)n_slot, sizeof(ag_layer));
    NEED(m->tok_embd, -1, "token_embd.weight", E, vp, 1);
    NEED(k->tok_norm, -1, "token_embd_norm.weight", E, 1, 1);
    NEED(m->output, -1, "output.weight", E, vp, 1);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1, 1);
    NEED(k->out_res_query, -1, "output_res_query.weight", E, 1, 1);
    hp->n_vocab = vu;
    for (int il = 0; il < n_phys; il++) {
        ag_layer *L = &m->layers[il];
        ink_layer *K = &k->L[il];
        int swa = 0, lh = nh, lkv = nkv;
        key_int_at(m, "attention.sliding_window_pattern", il, &swa);
        key_int_at(m, "attention.head_count", il, &lh);
        key_int_at(m, "attention.head_count_kv", il, &lkv);
        if (lh != nh || lkv != nkv) {
            ag_say(why, len, "layer %d has %d heads over %d where the others have %d over %d, which AIGearbox does not run yet", il, lh, lkv, nh, nkv);
            return -1;
        }
        L->swa = swa, L->hd = hd, L->nkv = nkv;
        const int ext = swa ? hp->n_swa : extent, F = n_ff_exp;
        NEED(L->wq, il, "attn_q.weight", E, hd * nh, 1);
        NEED(L->wk, il, "attn_k.weight", E, hd * nkv, 1);
        NEED(L->wv, il, "attn_v.weight", E, hd * nkv, 1);
        NEED(L->wo, il, "attn_output.weight", hd * nh, E, 1);
        NEED(K->gate, il, "attn_gate.weight", E, hd * nh, 1);
        NEED(K->q_clip, il, "attn_q_clip.weight", hd, nh, 1);
        NEED(K->sink_proj, il, "attn_sink_proj.weight", E, nh, 1);
        NEED(K->rel, il, "attn_rel.weight", E, n_rel * nh, 1);
        NEED(K->rel_bias, il, "attn_rel_bias.weight", n_rel, ext, 1);
        NEED(K->rel_clip, il, "attn_rel_clip.weight", n_rel, nh, 1);
        NEED(K->k_conv, il, "attn_k_conv.weight", n_conv, hd * nkv, 1);
        NEED(K->v_conv, il, "attn_v_conv.weight", n_conv, hd * nkv, 1);
        NEED(K->post_conv, il, "attn_post_conv.weight", n_conv, E, 1);
        NEED(K->ffn_post_conv, il, "ffn_post_conv.weight", n_conv, E, 1);
        if (swa) NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
        else {
            NEED(K->q_inp_norm, il, "attn_q_inp_norm.weight", E, 1, 1);
            NEED(K->k_inp_norm, il, "attn_k_inp_norm.weight", E, 1, 1);
            NEED(K->v_inp_norm, il, "attn_v_inp_norm.weight", E, 1, 1);
            NEED(K->k_conv_proj, il, "attn_k_conv_proj.weight", E, n_conv * nkv, 1);
            NEED(K->v_conv_proj, il, "attn_v_conv_proj.weight", E, n_conv * nkv, 1);
        }
        if (il > 0) NEED(K->attn_res_query, il, "attn_res_query.weight", E, swa ? 1 : 3, 1);
        NEED(K->ffn_res_query, il, "ffn_res_query.weight", E, 1, 1);
        NEED(L->ffn_norm, il, "ffn_norm.weight", E, 1, 1);
        NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, X, 1);
        MAYBE(L->exp_probs_b, il, "exp_probs_b.bias", X, 1, 1);
        NEED(K->gate_up_exps, il, "ffn_gate_up_exps.weight", E, 2 * F, X);
        NEED(L->down_exps, il, "ffn_down_exps.weight", F, E, X);
        if (loop && il >= core_start && il < core_end) {
            static const char *const names[N_CTRL] = {"q", "k", "v", "ffn"};
            NEED(K->msg_query, il, "loop_msg_query.weight", E, N_CTRL, 1);
            for (int c = 0; c < N_CTRL; c++) {
                char nm[64];
                snprintf(nm, sizeof(nm), "loop_%s_ctrl_down.weight", names[c]);
                NEED(K->ctrl_down[c], il, nm, 2 * E, gate_rank, 1);
                snprintf(nm, sizeof(nm), "loop_%s_ctrl_gain.weight", names[c]);
                NEED(K->ctrl_gain[c], il, nm, gate_rank, E, 1);
                snprintf(nm, sizeof(nm), "loop_%s_ctrl_forget.weight", names[c]);
                NEED(K->ctrl_forget[c], il, nm, gate_rank, E, 1);
            }
        }
    }
    for (int il = n_phys; il < n_slot; il++) m->layers[il] = m->layers[phys_of(k, il)];
    if (loop) {
        m->expert_rank = calloc((size_t)n_slot, sizeof(int));
        int r = 0;
        for (int il = 0; il < n_phys; il++) if (il < core_start || il >= core_end) m->expert_rank[il] = r++;
        for (int il = core_start; il < core_end; il++) m->expert_rank[il] = r++;
        for (int il = n_phys; il < n_slot; il++) m->expert_rank[il] = r++;
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    const ink_t *k = s->m->own;
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &s->m->layers[il];
        const int64_t cells = L->swa ? (int64_t)s->swa_cells * s->n_slots : s->n_cells;
        s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, L->hd), (int64_t)L->hd * L->nkv, cells);
        s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, L->hd), (int64_t)L->hd * L->nkv, cells);
        s->conv[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (int64_t)(k->n_conv - 1) * k->conv_ch, s->n_slots);
    }
}

static struct ggml_tensor *rms(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *clip(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *scale, float t) {
    if (scale) x = ggml_mul(c, x, scale);
    return ggml_scale(c, ggml_l2_norm(c, x, t), t);
}

#define MAX_STACKS 256
typedef struct {
    ag_session *s;
    struct ggml_context *c;
    struct ggml_cgraph *gf;
    ag_pass *p;
    const ink_t *k;
    struct ggml_tensor *tau, *zero_sinks;
    struct ggml_tensor *hist, *keep[4];
    int n_stacks;
    struct { struct ggml_tensor *list[64]; int n; struct ggml_tensor *res; } stacks[MAX_STACKS];
} gctx;

static struct ggml_tensor *mix_stack(gctx *g, struct ggml_tensor *const *list, int n) {
    for (int i = 0; i < g->n_stacks; i++)
        if (g->stacks[i].n == n && !memcmp(g->stacks[i].list, list, sizeof(*list) * (size_t)n)) return g->stacks[i].res;
    const int64_t E = g->s->m->hp.n_embd, nt = g->p->n;
    struct ggml_tensor *res = ggml_rms_norm(g->c, ggml_reshape_3d(g->c, list[n - 1], E, 1, nt), 1e-6f);
    if (n > 1) res = ggml_concat(g->c, res, mix_stack(g, list, n - 1), 1);
    if (g->n_stacks < MAX_STACKS && n <= 64) {
        memcpy(g->stacks[g->n_stacks].list, list, sizeof(*list) * (size_t)n);
        g->stacks[g->n_stacks].n = n, g->stacks[g->n_stacks].res = res;
        g->n_stacks++;
    }
    return res;
}

static struct ggml_tensor *mix(gctx *g, struct ggml_tensor *const *blocks, int nb, struct ggml_tensor *cur, struct ggml_tensor *query) {
    struct ggml_context *c = g->c;
    const int64_t E = g->s->m->hp.n_embd, nt = g->p->n;
    struct ggml_tensor *states = mix_stack(g, &cur, 1);
    if (nb > 0) states = ggml_concat(c, mix_stack(g, blocks, nb), states, 1);
    struct ggml_tensor *queries = nt == 1 ? query : ggml_repeat(c, query, ggml_new_tensor_3d(c, GGML_TYPE_F32, E, query->ne[1], nt));
    struct ggml_tensor *scores = ggml_soft_max_ext(c, ggml_mul_mat(c, states, queries), NULL, 1.0f / sqrtf((float)E), 0.0f);
    return ggml_mul_mat(c, scores, ggml_cont(c, ggml_transpose(c, states)));
}

static struct ggml_tensor *row_of(gctx *g, struct ggml_tensor *mixed, int j) {
    const int64_t E = g->s->m->hp.n_embd, nt = g->p->n;
    return ggml_reshape_2d(g->c, ggml_cont(g->c, ggml_view_3d(g->c, mixed, 1, E, nt, mixed->nb[1], mixed->nb[2], (size_t)j * mixed->nb[0])), E, nt);
}

static struct ggml_tensor *convolve(gctx *g, struct ggml_tensor *cur, struct ggml_tensor *w, struct ggml_tensor *dyn, int64_t off, int part) {
    struct ggml_context *c = g->c;
    const int64_t nconv = g->k->n_conv, ch = cur->ne[0], nst = g->p->n_seq_tokens, ns = g->p->n_seqs, nt = g->p->n;
    if (dyn) ggml_build_forward_expand(g->gf, dyn);
    struct ggml_tensor *past = ggml_view_3d(c, g->hist, nconv - 1, ch, ns, g->hist->nb[1], g->hist->nb[2], (size_t)off * g->hist->nb[1]);
    struct ggml_tensor *x = ggml_transpose(c, ggml_reshape_3d(c, cur, ch, nst, ns));
    x = ggml_concat(c, past, x, 0);
    g->keep[part] = ggml_view_3d(c, x, nconv - 1, ch, ns, x->nb[1], x->nb[2], ggml_row_size(x->type, nst));
    struct ggml_tensor *out = ggml_reshape_2d(c, ggml_ssm_conv(c, x, w), ch, nt);
    if (dyn) {
        const int64_t nh = dyn->ne[0] / nconv;
        dyn = ggml_reshape_3d(c, dyn, nconv, nh, nt);
        for (int64_t lag = 0; lag < nconv; lag++) {
            struct ggml_tensor *tap = ggml_view_3d(c, dyn, 1, nh, nt, dyn->nb[1], dyn->nb[2], (size_t)lag * dyn->nb[0]);
            struct ggml_tensor *win = ggml_view_3d(c, x, nst, ch, ns, x->nb[1], x->nb[2], (size_t)(nconv - 1 - lag) * x->nb[0]);
            win = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, win)), ch / nh, nh, nt);
            out = ggml_add(c, out, ggml_reshape_2d(c, ggml_mul(c, win, tap), ch, nt));
        }
    }
    out = ggml_scale(c, ggml_add(c, cur, out), 1.0f / sqrtf((float)((dyn ? 2 : 1) * nconv + 1)));
    ggml_build_forward_expand(g->gf, out);
    return out;
}

static struct ggml_tensor *control(gctx *g, struct ggml_tensor *cur, struct ggml_tensor *msg, const ink_layer *K, int ctrl) {
    struct ggml_context *c = g->c;
    const int64_t E = g->s->m->hp.n_embd, nt = g->p->n;
    struct ggml_tensor *gate = ggml_concat(c, ggml_reshape_3d(c, cur, E, 1, nt), ggml_reshape_3d(c, msg, E, 1, nt), 1);
    gate = ggml_mul_mat(c, K->ctrl_down[ctrl], ggml_reshape_2d(c, ggml_rms_norm(c, gate, 1e-6f), 2 * E, nt));
    struct ggml_tensor *gain = ggml_tanh(c, ggml_mul_mat(c, K->ctrl_gain[ctrl], gate));
    struct ggml_tensor *forget = ggml_tanh(c, ggml_mul_mat(c, K->ctrl_forget[ctrl], gate));
    return ggml_add(c, ggml_sub(c, cur, ggml_mul(c, forget, cur)), ggml_mul(c, gain, msg));
}

static struct ggml_tensor *attend(gctx *g, const ag_layer *L, int il, struct ggml_tensor *q, struct ggml_tensor *kk, struct ggml_tensor *v,
                                  struct ggml_tensor *table) {
    ag_session *s = g->s;
    struct ggml_context *c = g->c;
    const ag_pass *p = g->p;
    const int64_t hd = L->hd, nkv = L->nkv, nh = s->m->hp.n_head, n = p->n;
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    struct ggml_tensor *idxs = L->swa ? p->kv_idxs_swa : p->kv_idxs;
    ggml_build_forward_expand(g->gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, kk, hd * nkv, n), idxs));
    ggml_build_forward_expand(g->gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, hd * nkv, n), idxs));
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
    ggml_flash_attn_ext_add_sinks(o, g->zero_sinks);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    ggml_flash_attn_ext_add_indexed_bias(o, table, L->swa ? p->rel_pos_swa : p->rel_pos);
    return ggml_format_name(ggml_reshape_2d(c, o, hd * nh, n), "kqv_out-%d", il);
}

static struct ggml_tensor *experts(gctx *g, const ag_layer *L, const ink_layer *K, struct ggml_tensor *x, int il) {
    struct ggml_context *c = g->c;
    const ag_hparams *hp = &g->s->m->hp;
    const ink_t *k = g->k;
    const int64_t n = x->ne[1], ne = hp->n_expert, nu = hp->n_expert_used, E = hp->n_embd;
    struct ggml_tensor *logits = ggml_mul_mat(c, L->gate_inp, x);
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    struct ggml_tensor *probs = ggml_sigmoid(c, logits);
    struct ggml_tensor *sel = ggml_argsort_top_k(c, L->exp_probs_b ? ggml_add(c, probs, L->exp_probs_b) : probs, (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    struct ggml_tensor *w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, ne, n), sel);
    w = ggml_reshape_2d(c, w, nu, n);
    w = ggml_div(c, w, ggml_scale_bias(c, ggml_sum_rows(c, w), 1.0f, 1e-20f));
    w = ggml_reshape_3d(c, w, 1, nu, n);
    if (k->w_scale != 0.0f && k->w_scale != 1.0f) w = ggml_scale(c, w, k->w_scale);
    ggml_build_forward_expand(g->gf, w);
    ggml_build_forward_expand(g->gf, x);
    struct ggml_tensor *x3 = ggml_reshape_3d(c, x, E, 1, n);
    struct ggml_tensor *gu = ggml_mul_mat_id(c, K->gate_up_exps, x3, sel);
    const int64_t F = gu->ne[0] / 2;
    struct ggml_tensor *gate = ggml_view_3d(c, gu, F, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
    struct ggml_tensor *up = ggml_view_3d(c, gu, F, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], (size_t)F * gu->nb[0]);
    struct ggml_tensor *act = ggml_scale(c, ggml_tanh(c, ggml_scale(c, gate, 1.0f / k->situ_beta)), k->situ_beta);
    act = ggml_mul(c, act, ggml_sigmoid(c, gate));
    if (k->situ_lb > 0.0f) up = ggml_scale(c, ggml_tanh(c, ggml_scale(c, up, 1.0f / k->situ_lb)), k->situ_lb);
    struct ggml_tensor *h = ggml_mul(c, act, up);
    struct ggml_tensor *e = ggml_mul(c, ggml_mul_mat_id(c, L->down_exps, h, sel), w);
    ggml_build_forward_expand(g->gf, e);
    struct ggml_tensor *moe = NULL;
    for (int64_t i = 0; i < nu; i++) {
        struct ggml_tensor *vi = ggml_view_2d(c, e, e->ne[0], n, e->nb[2], (size_t)i * e->nb[1]);
        ggml_build_forward_expand(g->gf, vi);
        moe = moe ? ggml_add(c, moe, vi) : vi;
        if (i) ggml_build_forward_expand(g->gf, moe);
    }
    return nu == 1 ? ggml_cont(c, moe) : moe;
}

static struct ggml_tensor *layer(gctx *g, int il, int ip, struct ggml_tensor *cur, struct ggml_tensor **blocks, int *nb, struct ggml_tensor *messages) {
    ag_session *s = g->s;
    struct ggml_context *c = g->c;
    const ag_hparams *hp = &s->m->hp;
    const ink_t *k = g->k;
    const ag_layer *L = &s->m->layers[il];
    const ink_layer *K = &k->L[ip];
    const ag_pass *p = g->p;
    const int swa = L->swa;
    const int64_t nh = hp->n_head, nkv = L->nkv, hd = L->hd, nt = p->n, E = hp->n_embd, kgqa = hd * nkv;
    const int64_t W = s->conv[il]->ne[0], ns = p->n_seqs;
    struct ggml_tensor *rows = p->seq_run >= 0 ? ggml_view_2d(c, s->conv[il], W, ns, s->conv[il]->nb[1], (size_t)p->seq_run * s->conv[il]->nb[1]) : NULL;
    g->hist = ggml_reshape_3d(c, rows ? ggml_cont(c, rows) : ggml_get_rows(c, s->conv[il], p->seq_ids), k->n_conv - 1, k->conv_ch, ns);
    struct ggml_tensor *inp_sa = cur, *in[3] = {cur, cur, cur};
    if (K->attn_res_query) {
        struct ggml_tensor *mixed = mix(g, blocks, *nb, cur, K->attn_res_query);
        for (int j = 0; j < 3; j++) in[j] = row_of(g, mixed, swa ? 0 : j);
    }
    if (messages)
        for (int j = 0; j < 3; j++) in[j] = control(g, in[j], row_of(g, messages, CTRL_Q + j), K, CTRL_Q + j);
    if (swa && messages) for (int j = 0; j < 3; j++) in[j] = rms(c, in[j], L->attn_norm, hp->eps);
    else if (swa) in[0] = in[1] = in[2] = rms(c, in[0], L->attn_norm, hp->eps);
    else {
        in[0] = rms(c, in[0], K->q_inp_norm, hp->eps);
        in[1] = rms(c, in[1], K->k_inp_norm, hp->eps);
        in[2] = rms(c, in[2], K->v_inp_norm, hp->eps);
    }
    struct ggml_tensor *q = ggml_mul_mat(c, L->wq, in[0]);
    struct ggml_tensor *kk = convolve(g, ggml_mul_mat(c, L->wk, in[1]), K->k_conv, swa ? NULL : ggml_mul_mat(c, K->k_conv_proj, in[1]), 0, 0);
    struct ggml_tensor *v = convolve(g, ggml_mul_mat(c, L->wv, in[2]), K->v_conv, swa ? NULL : ggml_mul_mat(c, K->v_conv_proj, in[2]), kgqa, 1);
    struct ggml_tensor *r = ggml_mul_mat(c, K->rel, in[0]);
    q = clip(c, ggml_reshape_3d(c, q, hd, nh, nt), K->q_clip, k->qk_clip);
    kk = clip(c, ggml_reshape_3d(c, kk, hd, nkv, nt), NULL, k->qk_clip);
    v = ggml_rms_norm(c, ggml_reshape_3d(c, v, hd, nkv, nt), hp->eps);
    r = clip(c, ggml_reshape_3d(c, r, k->n_rel, nh, nt), K->rel_clip, k->rel_clip);
    if (!swa) {
        q = ggml_mul(c, q, g->tau);
        r = ggml_mul(c, r, g->tau);
    }
    ggml_format_name(q, "Qcur-%d", il), ggml_format_name(kk, "Kcur-%d", il), ggml_format_name(v, "Vcur-%d", il);
    struct ggml_tensor *sinks = ggml_mul_mat(c, K->sink_proj, in[0]);
    struct ggml_tensor *table = ggml_mul_mat(c, ggml_pad(c, K->rel_bias, 0, 1, 0, 0), r);
    table = ggml_sub(c, table, ggml_reshape_3d(c, sinks, 1, nh, nt));
    struct ggml_tensor *o = attend(g, L, il, q, kk, v, table);
    o = ggml_mul(c, o, ggml_sigmoid(c, ggml_mul_mat(c, K->gate, in[0])));
    o = ggml_format_name(convolve(g, ggml_mul_mat(c, L->wo, o), K->post_conv, NULL, 2 * kgqa, 2), "attn_out-%d", il);
    if (ip % k->block == 0) blocks[(*nb)++] = inp_sa;
    else {
        o = ggml_add(c, inp_sa, o);
        ggml_build_forward_expand(g->gf, o);
    }
    struct ggml_tensor *ffn_inp = o;
    struct ggml_tensor *x = ggml_reshape_2d(c, mix(g, blocks, *nb, o, K->ffn_res_query), E, nt);
    if (messages) x = control(g, x, row_of(g, messages, CTRL_FFN), K, CTRL_FFN);
    x = rms(c, x, L->ffn_norm, hp->eps);
    x = convolve(g, experts(g, L, K, x, il), K->ffn_post_conv, NULL, 2 * kgqa + E, 3);
    x = ggml_format_name(ggml_add(c, ffn_inp, x), "l_out-%d", il);
    ggml_build_forward_expand(g->gf, x);
    struct ggml_tensor *keep = ggml_concat(c, ggml_concat(c, g->keep[0], g->keep[1], 1), ggml_concat(c, g->keep[2], g->keep[3], 1), 1);
    keep = ggml_reshape_2d(c, ggml_cont(c, keep), W, ns);
    if (rows) ggml_build_forward_expand(g->gf, ggml_cpy(c, keep, rows));
    else ggml_build_forward_expand(g->gf, ggml_set_rows(c, s->conv[il], keep, p->seq_ids));
    return x;
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const ink_t *k = m->own;
    const int64_t n = p->n;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->mask_swa = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows_swa, p->n_seq_tokens, 1, p->n_seqs);
    p->rel_pos = ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, n);
    p->rel_pos_swa = ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, n);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_rows_swa = p->swa_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->kv_idxs_swa = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *ins[] = {p->tokens, p->embd, p->pos, p->mask, p->mask_swa, p->rel_pos, p->rel_pos_swa, p->out_ids, p->kv_rows,
                                 p->kv_rows_swa, p->kv_idxs, p->kv_idxs_swa, p->seq_ids};
    for (size_t i = 0; i < sizeof(ins) / sizeof(*ins); i++)
        if (ins[i]) ggml_set_input(ins[i]);
    gctx *g = calloc(1, sizeof(*g));
    g->s = s, g->c = c, g->gf = gf, g->p = p, g->k = k;
    struct ggml_tensor *tau = ggml_scale_bias(c, ggml_cast(c, p->pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(c, ggml_clamp(c, ggml_scale(c, tau, 1.0f / k->log_floor), 1.0f, INFINITY));
    g->tau = ggml_reshape_3d(c, ggml_scale_bias(c, tau, k->log_alpha, 1.0f), 1, 1, n);
    ggml_build_forward_expand(gf, g->tau);
    g->zero_sinks = ggml_fill(c, ggml_new_tensor_1d(c, GGML_TYPE_F32, hp->n_head), 0.0f);
    struct ggml_tensor *x = p->embd ? p->embd : rms(c, ggml_get_rows(c, m->tok_embd, p->tokens), k->tok_norm, hp->eps);
    struct ggml_tensor *blocks[64];
    int nb = 0;
    if (!k->loop) {
        for (int il = 0; il < k->n_phys; il++) x = layer(g, il, il, x, blocks, &nb, NULL);
    } else {
        const int start = k->core_start, end = k->core_end;
        for (int il = 0; il < start; il++) x = layer(g, il, il, x, blocks, &nb, NULL);
        struct ggml_tensor *prelude = x, *pre_blocks[64];
        const int n_pre = nb;
        memcpy(pre_blocks, blocks, sizeof(*blocks) * (size_t)nb);
        for (int pass = 0; pass < k->n_passes; pass++) {
            struct ggml_tensor *bank[64], *bank_out = NULL;
            int n_bank = 0;
            if (pass > 0) {
                for (int i = n_pre + 1; i < nb; i++) bank[n_bank++] = blocks[i];
                bank_out = x;
                x = prelude;
                memcpy(blocks, pre_blocks, sizeof(*blocks) * (size_t)n_pre);
                nb = n_pre;
            }
            for (int ip = start; ip < end; ip++) {
                const int il = pass == 0 ? ip : k->n_phys + (pass - 1) * (end - start) + (ip - start);
                if (pass == 0) { x = layer(g, il, ip, x, blocks, &nb, NULL); continue; }
                struct ggml_tensor *msgs = mix(g, bank, n_bank, bank_out, k->L[ip].msg_query);
                x = layer(g, il, ip, x, blocks, &nb, msgs);
            }
        }
        for (int il = end; il < k->n_phys; il++) x = layer(g, il, il, x, blocks, &nb, NULL);
    }
    x = ggml_reshape_2d(c, mix(g, blocks, nb, x, k->out_res_query), hp->n_embd, n);
    x = rms(c, x, m->output_norm, hp->eps);
    x = ggml_set_name(ggml_get_rows(c, x, p->out_ids), "result_norm");
    struct ggml_tensor *logits = ggml_mul_mat(c, m->output, x);
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    if (k->softcap != 0.0f) logits = ggml_scale(c, ggml_tanh(c, ggml_scale(c, logits, 1.0f / k->softcap)), k->softcap);
    p->logits = ggml_set_name(ggml_cont(c, ggml_view_2d(c, logits, hp->n_vocab, logits->ne[1], logits->nb[1], 0)), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
    free(g);
}

const ag_family ag_family_inkling2 = {"inkling2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_inkling2_loop = {"inkling2_loop", bind, state, graph, NULL, NULL, 1, NULL, NULL};
