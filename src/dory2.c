#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

typedef struct {
    struct ggml_tensor *w, *b;
} lin_t;

typedef struct {
    lin_t gamma, beta, gate, adapter_gate;
    struct ggml_tensor *adapter_up, *adapter_down;
} cond_t;

typedef struct {
    int n_in, n_rec, n_out, n_phys, loops, max_loops, n_cond, rank, mixing, hh;
    int nt, draft;
    char kind[256];
    lin_t cond_up, cond_down, entry_gamma, entry_beta, exit_gate, input_mix, state_update;
    struct ggml_tensor *entry_norm, *state_alpha;
    cond_t *cond;
} dory_t;

#define DORY(m) ((dory_t *)(m)->own)

static int key_int(const ag_model *m, const char *key, int *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0) { ag_say(why, len, "the model has no %s", full); return -1; }
    const enum gguf_type t = gguf_get_kv_type(m->gguf, i);
    if (t == GGUF_TYPE_UINT32) *out = (int)gguf_get_val_u32(m->gguf, i);
    else if (t == GGUF_TYPE_INT32) *out = gguf_get_val_i32(m->gguf, i);
    else { ag_say(why, len, "%s is a %s, not a whole number", full, gguf_type_name(t)); return -1; }
    return 0;
}

static int key_float(const ag_model *m, const char *key, float *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_FLOAT32) { ag_say(why, len, "the model has no %s as a float", full); return -1; }
    *out = gguf_get_val_f32(m->gguf, i);
    return 0;
}

static int key_bool(const ag_model *m, const char *key, int *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_BOOL) { ag_say(why, len, "the model has no %s as true or false", full); return -1; }
    *out = gguf_get_val_bool(m->gguf, i) ? 1 : 0;
    return 0;
}

static const char *key_str(const ag_model *m, const char *key) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    return i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, i) : NULL;
}

#define DORY2_LOOPS 2

static struct ggml_tensor *need(ag_model *m, int il, const char *name, int64_t a, int64_t b, char *why, size_t len) {
    char full[96];
    if (il >= 0) snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    else snprintf(full, sizeof(full), "%s", name);
    struct ggml_tensor *t = ggml_get_tensor(m->meta, full);
    if (!t) { ag_say(why, len, "the model has no tensor %s", full); return NULL; }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != 1 || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld, %lld] where %s needs [%lld, %lld, 1, 1]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], m->arch, (long long)a, (long long)b);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b) do { if (!((dst) = need(m, il, name, a, b, why, len))) return -1; } while (0)
#define NEED_LIN(dst, il, name, in, out) do { NEED((dst).w, il, name ".weight", in, out); NEED((dst).b, il, name ".bias", out, 1); } while (0)

static int phys_of(const dory_t *d, int il) {
    if (d->draft && il >= d->nt) return il - d->nt;
    if (il < d->n_in) return il;
    if (il < d->n_in + d->n_rec * d->loops) return d->n_in + (il - d->n_in) % d->n_rec;
    return il - d->n_rec * (d->loops - 1);
}

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    int n_phys = 0, v_len = 0, n_in = 0, n_rec = 0, n_out = 0, file_loops = 0, max_loops = 0, n_cond = 0, rank = 0, mixing = 0, hh = 0;
    if (key_int(m, "block_count", &n_phys, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "feed_forward_length", &hp->n_ff, why, len) ||
        key_int(m, "attention.head_count", &hp->n_head, why, len) || key_int(m, "attention.head_count_kv", &hp->n_head_kv, why, len) ||
        key_int(m, "attention.key_length", &hp->head_dim, why, len) || key_int(m, "attention.value_length", &v_len, why, len) ||
        key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len) || key_int(m, "input_layer_count", &n_in, why, len) ||
        key_int(m, "recurrent_layer_count", &n_rec, why, len) || key_int(m, "output_layer_count", &n_out, why, len) ||
        key_int(m, "num_loops", &file_loops, why, len) || key_int(m, "loop_conditioning.hidden_size", &n_cond, why, len) ||
        key_int(m, "loop_conditioning.max_loops", &max_loops, why, len) || key_int(m, "loop_adapter_rank", &rank, why, len) ||
        key_bool(m, "loop_input_mixing", &mixing, why, len) || key_int(m, "ssm.conv_kernel", &hp->ssm_d_conv, why, len) ||
        key_int(m, "ssm.inner_size", &hp->ssm_d_inner, why, len) || key_int(m, "ssm.state_size", &hp->ssm_d_state, why, len) ||
        key_int(m, "ssm.time_step_rank", &hp->ssm_dt_rank, why, len) || key_int(m, "ssm.group_count", &hp->ssm_n_group, why, len) ||
        key_int(m, "ssm.householder_count", &hh, why, len))
        return -1;
    const char *pat = key_str(m, "layer_pattern"), *mode = key_str(m, "recurrent_kv_cache_mode");
    if (!pat || (int)strlen(pat) != n_phys || n_phys != n_in + n_rec + n_out || n_phys >= 256 || !n_rec || !max_loops ||
        strspn(pat, "M*-") != strlen(pat) || !n_cond || n_cond % 2 || n_cond > hp->n_embd || rank < 0 || rank > hp->n_embd) {
        ag_say(why, len, "the model's loop (%d + %d + %d layers, pattern of %d) is not one AIGearbox runs", n_in, n_rec, n_out,
               pat ? (int)strlen(pat) : 0);
        return -1;
    }
    if (!mode || strcmp(mode, "per_loop") != 0) {
        ag_say(why, len, "the model's recurrent_kv_cache_mode is %s; AIGearbox runs per_loop", mode ? mode : "not given");
        return -1;
    }
    if (hp->n_head_kv <= 0 || hp->n_head % hp->n_head_kv || v_len != hp->head_dim || hp->ssm_dt_rank <= 0 || hp->ssm_n_group <= 0 ||
        hp->ssm_dt_rank % hp->ssm_n_group || hp->ssm_d_inner % hp->ssm_dt_rank || hh < 1 || hh > 16 || hp->ssm_d_conv < 2) {
        ag_say(why, len, "the model's settings do not fit together as %s needs (heads %d over %d, value %d, inner %d, %d value heads, %d key "
               "heads, %d steps a token)", m->arch, hp->n_head, hp->n_head_kv, v_len, hp->ssm_d_inner, hp->ssm_dt_rank, hp->ssm_n_group, hh);
        return -1;
    }
    const char *e = getenv("AG_LOOPS");
    const int loops = e && *e ? atoi(e) : DORY2_LOOPS;
    if (loops < 1 || loops > max_loops) { ag_say(why, len, "%s runs 1 to %d loops, not %d", m->arch, max_loops, loops); return -1; }

    dory_t *d = calloc(1, sizeof(*d) + (size_t)n_phys * sizeof(cond_t));
    if (!d) { ag_say(why, len, "no memory for the model's own"); return -1; }
    m->own = d;
    d->cond = (cond_t *)(d + 1);
    d->n_in = n_in, d->n_rec = n_rec, d->n_out = n_out, d->n_phys = n_phys, d->loops = loops, d->max_loops = max_loops;
    d->n_cond = n_cond, d->rank = rank, d->mixing = mixing, d->hh = hh;
    memcpy(d->kind, pat, (size_t)n_phys + 1);
    d->nt = n_in + n_rec * loops + n_out;
    const char *ld = getenv("AG_LOOP_DRAFT");
    d->draft = loops > 1 && ld && *ld == '1';
    hp->n_layer = d->nt + (d->draft ? n_phys : 0);
    m->draft_from = d->draft ? d->nt : 0;

    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, C = n_cond, H = hh;
    const int64_t kd = (int64_t)hp->ssm_d_state * hp->ssm_n_group, vd = hp->ssm_d_inner, hv = hp->ssm_dt_rank;
    const int64_t conv_dim = H * vd + (H + 1) * kd;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab);
    NEED_LIN(d->cond_up, -1, "loop_cond_up", 2 * C, C);
    NEED_LIN(d->cond_down, -1, "loop_cond_down", C, C);
    NEED_LIN(d->entry_gamma, -1, "loop_entry_gamma", C, E);
    NEED_LIN(d->entry_beta, -1, "loop_entry_beta", C, E);
    NEED_LIN(d->exit_gate, -1, "loop_exit_gate", C, E);
    if (mixing) NEED_LIN(d->input_mix, -1, "loop_input_mix", C, E);
    NEED_LIN(d->state_update, -1, "state_update", E, E);
    NEED(d->entry_norm, -1, "loop_entry_norm.weight", E, 1);
    NEED(d->state_alpha, -1, "state_alpha.weight", E, 1);

    for (int p = n_in; p < n_phys; p++) {
        cond_t *c = &d->cond[p];
        NEED_LIN(c->gamma, p, "loop_gamma", C, E);
        NEED_LIN(c->beta, p, "loop_beta", C, E);
        NEED_LIN(c->gate, p, "loop_gate", C, E);
        if (rank) {
            NEED_LIN(c->adapter_gate, p, "loop_adapter_gate", C, rank);
            NEED(c->adapter_up, p, "loop_adapter_up.weight", rank, E);
            NEED(c->adapter_down, p, "loop_adapter_down.weight", E, rank);
        }
    }
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        const int p = phys_of(d, il);
        L->phys = p;
        L->recurrent = pat[p] == 'M';
        L->ffn_only = pat[p] == '-';
        NEED(L->attn_norm, p, "attn_norm.weight", E, 1);
        if (pat[p] == '-') {
            NEED(L->ffn_up, p, "ffn_up.weight", E, hp->n_ff);
            NEED(L->ffn_down, p, "ffn_down.weight", hp->n_ff, E);
        } else if (pat[p] == '*') {
            NEED(L->wq, p, "attn_q.weight", E, hd * nh);
            NEED(L->wk, p, "attn_k.weight", E, hd * nkv);
            NEED(L->wv, p, "attn_v.weight", E, hd * nkv);
            NEED(L->wo, p, "attn_output.weight", hd * nh, E);
        } else {
            NEED(L->wq, p, "attn_q.weight", E, kd);
            NEED(L->wk, p, "attn_k.weight", E, H * kd);
            NEED(L->wv, p, "attn_v.weight", E, H * vd);
            NEED(L->wgate, p, "attn_gate.weight", E, vd);
            NEED(L->w_alpha, p, "ssm_alpha.weight", E, hv);
            NEED(L->w_beta, p, "ssm_beta.weight", E, H * hv);
            NEED(L->ssm_a, p, "ssm_a", hv, 1);
            NEED(L->dt_bias, p, "ssm_dt.bias", hv, 1);
            NEED(L->conv1d, p, "ssm_conv1d.weight", hp->ssm_d_conv, conv_dim);
            NEED(L->ssm_norm, p, "ssm_norm.weight", vd, 1);
            NEED(L->ssm_out, p, "ssm_out.weight", vd, E);
        }
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const dory_t *d = DORY(m);
    const int64_t kd = (int64_t)hp->ssm_d_state * hp->ssm_n_group, vd = hp->ssm_d_inner;
    const int64_t conv_dim = (int64_t)d->hh * vd + (int64_t)(d->hh + 1) * kd;
    const int64_t dv = hp->ssm_d_inner / hp->ssm_dt_rank;
    int64_t keep = 0;
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        if (L->recurrent) {
            s->conv[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (hp->ssm_d_conv - 1) * conv_dim, s->n_slots);
            s->ssm[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (int64_t)hp->ssm_d_state * dv * hp->ssm_dt_rank, s->n_slots);
            if (d->draft && il >= d->nt) keep += s->conv[il]->ne[0] + s->ssm[il]->ne[0];
            else if (d->draft && s->ssm_snap) {
                s->ssm_snap[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, s->ssm[il]->ne[0], (int64_t)AG_SNAP_MOST * d->hh);
                s->conv_snap[il] = ggml_new_tensor_1d(s->state_ctx, GGML_TYPE_F32, (hp->ssm_d_conv - 1 + AG_SNAP_MOST) * conv_dim);
            }
        } else if (!L->ffn_only) {
            s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
            s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        }
    }
    if (d->draft) {
        s->draft_keep = keep ? ggml_new_tensor_1d(s->state_ctx, GGML_TYPE_F32, keep) : NULL;
        s->snap_steps = d->hh, s->snap_conv_ch = conv_dim;
    }
}

static struct ggml_tensor *lin(struct ggml_context *c, const lin_t *l, struct ggml_tensor *x) {
    return ggml_add(c, ggml_mul_mat(c, l->w, x), l->b);
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *l2_norm(struct ggml_context *c, struct ggml_tensor *x, float eps) {
    const float n = (float)x->ne[0];
    return ggml_scale(c, ggml_rms_norm(c, x, eps / n), 1.0f / sqrtf(n));
}

static struct ggml_tensor *condition(struct ggml_context *c, const dory_t *d, float progress, float budget) {
    const int half = d->n_cond / 2;
    struct ggml_tensor *freq = ggml_exp(c, ggml_scale(c, ggml_arange(c, 0.0f, (float)half, 1.0f), -logf(100.0f) / (float)half));
    struct ggml_tensor *a = ggml_scale(c, freq, 100.0f * progress), *b = ggml_scale(c, freq, 100.0f * budget);
    struct ggml_tensor *x = ggml_concat(c, ggml_concat(c, ggml_cos(c, a), ggml_sin(c, a), 0), ggml_concat(c, ggml_cos(c, b), ggml_sin(c, b), 0), 0);
    return lin(c, &d->cond_down, ggml_silu(c, lin(c, &d->cond_up, x)));
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n = p->n;
    struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->wq, x), hd, nh, n);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->wk, x), hd, nkv, n);
    struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->wv, x), hd, nkv, n);
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    const int64_t ns = p->n_seqs, nst = p->n_seq_tokens;
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, k, hd * nkv, n), p->kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, hd * nkv, n), p->kv_idxs));
    struct ggml_tensor *K = ggml_view_3d(c, kc, hd, nkv, p->n_kv, ggml_row_size(kc->type, hd), kc->nb[1], 0);
    struct ggml_tensor *V = ggml_view_3d(c, vc, hd, nkv, p->n_kv, ggml_row_size(vc->type, hd), vc->nb[1], 0);
    struct ggml_tensor *qs = ggml_view_4d(c, q, hd, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *o = ggml_flash_attn_ext_rows(c, ggml_permute(c, qs, 0, 2, 1, 3), ggml_permute(c, K, 0, 2, 1, 3),
                                                     ggml_permute(c, V, 0, 2, 1, 3), p->mask, p->kv_rows, 1.0f / sqrtf((float)hd), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    return ggml_mul_mat(c, L->wo, ggml_reshape_2d(c, o, hd * nh, n));
}

static struct ggml_tensor *gdp(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                               struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const dory_t *d = DORY(s->m);
    const int64_t n = p->n, ns = p->n_seqs, nt = p->n_seq_tokens, m = d->hh;
    const int64_t sk = hp->ssm_d_state, hk = hp->ssm_n_group, hv = hp->ssm_dt_rank, sv = hp->ssm_d_inner / hv;
    const int64_t kd = sk * hk, vd = sv * hv, cd = m * vd + (m + 1) * kd, d_conv = hp->ssm_d_conv;

    struct ggml_tensor *q = ggml_mul_mat(c, L->wq, x);
    struct ggml_tensor *k = ggml_mul_mat(c, L->wk, x);
    struct ggml_tensor *v = ggml_mul_mat(c, L->wv, x);
    struct ggml_tensor *z = ggml_mul_mat(c, L->wgate, x);
    struct ggml_tensor *mixed = ggml_reshape_3d(c, ggml_concat(c, ggml_concat(c, v, k, 0), q, 0), cd, nt, ns);

    const int64_t W = s->conv[il]->ne[0];
    struct ggml_tensor *conv_rows = p->seq_run >= 0 ? ggml_view_2d(c, s->conv[il], W, ns, s->conv[il]->nb[1], (size_t)p->seq_run * s->conv[il]->nb[1]) : NULL;
    struct ggml_tensor *ssm_rows = p->seq_run >= 0 ? ggml_view_2d(c, s->ssm[il], s->ssm[il]->ne[0], ns, s->ssm[il]->nb[1], (size_t)p->seq_run * s->ssm[il]->nb[1]) : NULL;
    struct ggml_tensor *window = ggml_reshape_3d(c, conv_rows ? conv_rows : ggml_get_rows(c, s->conv[il], p->seq_ids), d_conv - 1, cd, ns);
    struct ggml_tensor *cin = ggml_concat(c, window, ggml_transpose(c, mixed), 0);
    struct ggml_tensor *keep = ggml_view_3d(c, cin, d_conv - 1, cd, ns, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, nt));
    if (conv_rows)
        ggml_build_forward_expand(gf, ggml_cpy(c, keep, conv_rows));
    else
        ggml_build_forward_expand(gf, ggml_set_rows(c, s->conv[il], ggml_reshape_2d(c, ggml_cont(c, keep), W, ns), p->seq_ids));
    struct ggml_tensor *co = ggml_silu(c, ggml_ssm_conv(c, cin, L->conv1d));

    const size_t es = ggml_element_size(co);
#define SECTION(dim, count, off) ggml_cont(c, ggml_view_4d(c, co, dim, count, nt, ns, (size_t)(dim) * es, co->nb[1], co->nb[2], (size_t)(off) * es))
    v = ggml_reshape_4d(c, SECTION(vd, m, 0), sv, hv, m * nt, ns);
    k = ggml_reshape_4d(c, SECTION(kd, m, m * vd), sk, hk, m * nt, ns);
    q = ggml_reshape_4d(c, SECTION(kd, 1, m * (vd + kd)), sk, hk, nt, ns);
#undef SECTION
    k = l2_norm(c, k, 1e-6f);
    q = l2_norm(c, q, 1e-6f);
    q = ggml_reshape_4d(c, q, kd, 1, nt, ns);
    q = ggml_reshape_4d(c, ggml_repeat_4d(c, q, kd, m, nt, ns), sk, hk, m * nt, ns);
    q = ggml_reshape_4d(c, ggml_repeat_4d(c, ggml_reshape_4d(c, q, sk, 1, hk, m * nt * ns), sk, hv / hk, hk, m * nt * ns), sk, hv, m * nt, ns);
    k = ggml_reshape_4d(c, ggml_repeat_4d(c, ggml_reshape_4d(c, k, sk, 1, hk, m * nt * ns), sk, hv / hk, hk, m * nt * ns), sk, hv, m * nt, ns);

    struct ggml_tensor *g = ggml_mul(c, ggml_softplus(c, ggml_add(c, ggml_mul_mat(c, L->w_alpha, x), L->dt_bias)), L->ssm_a);
    g = ggml_reshape_4d(c, ggml_pad(c, ggml_reshape_4d(c, g, hv, 1, nt, ns), 0, (int)(m - 1), 0, 0), 1, hv, m * nt, ns);
    struct ggml_tensor *b = ggml_reshape_4d(c, ggml_sigmoid(c, ggml_mul_mat(c, L->w_beta, x)), 1, hv, m * nt, ns);
    struct ggml_tensor *st = ggml_reshape_4d(c, ssm_rows ? ssm_rows : ggml_get_rows(c, s->ssm[il], p->seq_ids), sk, sv, hv, ns);

    const int K = p->snap > 1 && ns == 1 && nt == p->snap && s->ssm_snap && s->ssm_snap[il] ? (int)(p->snap * m) : 0;
    struct ggml_tensor *r;
    if (K) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        r = ggml_gated_delta_net(c, q, k, v, g, b, st, K);
#pragma GCC diagnostic pop
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, r, sk * sv * hv * K, ggml_row_size(r->type, sv * hv * m * nt * ns)),
                                               ggml_view_1d(c, s->ssm_snap[il], sk * sv * hv * K, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, cin, ggml_nelements(cin), 0), ggml_view_1d(c, s->conv_snap[il], ggml_nelements(cin), 0)));
    } else {
        r = ggml_gated_delta_net_ext(c, q, k, v, g, b, st, NULL, NULL, NULL, NULL, false);
    }
    struct ggml_tensor *out = ggml_view_4d(c, r, sv, hv, nt, ns, ggml_row_size(r->type, sv), ggml_row_size(r->type, sv * hv) * (size_t)m,
                                           ggml_row_size(r->type, sv * hv * m * nt), ggml_row_size(r->type, sv * hv) * (size_t)(m - 1));
    struct ggml_tensor *next = ggml_view_4d(c, r, sk, sv, hv, ns, ggml_row_size(r->type, sk), ggml_row_size(r->type, sk * sv),
                                            ggml_row_size(r->type, sk * sv * hv), ggml_row_size(r->type, sv * hv * m * nt * ns));
    if (ssm_rows)
        ggml_build_forward_expand(gf, ggml_cpy(c, next, ssm_rows));
    else
        ggml_build_forward_expand(gf, ggml_set_rows(c, s->ssm[il], ggml_reshape_2d(c, next, sk * sv * hv, ns), p->seq_ids));

    struct ggml_tensor *o = ggml_mul(c, ggml_cont_2d(c, out, vd, n), ggml_silu(c, z));
    o = ggml_rms_norm(c, ggml_reshape_3d(c, o, vd / hk, hk, n), hp->eps);
    o = ggml_mul(c, ggml_reshape_2d(c, o, vd, n), L->ssm_norm);
    return ggml_mul_mat(c, L->ssm_out, o);
}

static struct ggml_tensor *layer(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, int il, struct ggml_tensor *x,
                                 struct ggml_tensor *cond, const ag_pass *p) {
    const ag_model *m = s->m;
    const ag_layer *L = &m->layers[il];
    const dory_t *d = DORY(m);
    const cond_t *cd = &d->cond[L->phys];
    struct ggml_tensor *cur = ggml_format_name(norm(c, x, L->attn_norm, m->hp.eps), "attn_norm-%d", il), *gate = NULL;
    if (cond) {
        cur = ggml_add(c, ggml_mul(c, cur, ggml_scale_bias(c, lin(c, &cd->gamma, cond), 1.0f, 1.0f)), lin(c, &cd->beta, cond));
        gate = ggml_scale_bias(c, lin(c, &cd->gate, cond), 1.0f, 1.0f);
        if (cd->adapter_down) {
            struct ggml_tensor *a = ggml_mul(c, ggml_mul_mat(c, cd->adapter_down, cur), lin(c, &cd->adapter_gate, cond));
            cur = ggml_add(c, cur, ggml_mul_mat(c, cd->adapter_up, a));
        }
    }
    const char kind = d->kind[L->phys];
    if (kind == '-') cur = ggml_mul_mat(c, L->ffn_down, ggml_sqr(c, ggml_relu(c, ggml_mul_mat(c, L->ffn_up, cur))));
    else if (kind == '*') cur = attention(s, c, gf, L, il, cur, p);
    else cur = gdp(s, c, gf, L, il, cur, p);
    if (gate) cur = ggml_mul(c, cur, gate);
    return ggml_format_name(ggml_add(c, x, cur), "l_out-%d", il);
}

static struct ggml_tensor *visits(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p, struct ggml_tensor *x, int il,
                                  int loops) {
    const ag_hparams *hp = &s->m->hp;
    const dory_t *d = DORY(s->m);
    struct ggml_tensor *conds[16];
    const float budget = (float)(loops < d->max_loops ? loops : d->max_loops) / (float)d->max_loops;
    for (int i = 0; i < loops && i < 16; i++) conds[i] = condition(c, d, (float)(i + 1) / (float)loops, budget);
    struct ggml_tensor *alpha = ggml_softplus(c, d->state_alpha);
    for (int i = 0; i < d->n_in; i++) x = layer(s, c, gf, il++, x, NULL, p);
    struct ggml_tensor *input_h = x, *st = x;
    for (int k = 0; k < loops; k++) {
        struct ggml_tensor *cnd = conds[k];
        struct ggml_tensor *loop_input = ggml_add(c, st, input_h), *cur = loop_input;
        if (k > 0) {
            cur = norm(c, cur, d->entry_norm, hp->eps);
            cur = ggml_add(c, ggml_mul(c, cur, ggml_scale_bias(c, lin(c, &d->entry_gamma, cnd), 1.0f, 1.0f)), lin(c, &d->entry_beta, cnd));
            if (d->mixing) cur = ggml_add(c, cur, ggml_mul(c, input_h, lin(c, &d->input_mix, cnd)));
        }
        for (int i = 0; i < d->n_rec; i++) cur = layer(s, c, gf, il++, cur, cnd, p);
        struct ggml_tensor *beta = ggml_mul(c, ggml_sigmoid(c, lin(c, &d->state_update, loop_input)), alpha);
        struct ggml_tensor *moved = ggml_add(c, st, ggml_mul(c, beta, ggml_sub(c, cur, st)));
        struct ggml_tensor *gate = ggml_scale_bias(c, lin(c, &d->exit_gate, cnd), 1.0f, k == 0 ? 1.0f : 0.0f);
        st = ggml_format_name(ggml_add(c, st, ggml_mul(c, ggml_sub(c, moved, st), gate)), "loop_state-%d", k);
    }
    x = st;
    for (int i = 0; i < d->n_out; i++) x = layer(s, c, gf, il++, x, conds[loops - 1], p);
    return x;
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const dory_t *d = DORY(m);
    const int64_t n = p->n;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    ggml_set_input(p->kv_rows);
    ggml_set_input(p->kv_idxs);
    ggml_set_input(p->seq_ids);
    if (p->tokens) ggml_set_input(p->tokens);
    if (p->embd) ggml_set_input(p->embd);
    ggml_set_input(p->pos);
    ggml_set_input(p->mask);
    ggml_set_input(p->out_ids);

    struct ggml_tensor *x = p->embd ? p->embd : ggml_get_rows(c, m->tok_embd, p->tokens);
    x = visits(s, c, gf, p, x, p->draft && d->draft ? d->nt : 0, p->draft && d->draft ? 1 : d->loops);
    x = ggml_get_rows(c, x, p->out_ids);
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    p->logits = ggml_set_name(ggml_mul_mat(c, m->output, x), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

const ag_family ag_family_dory2 = {"dory2", bind, state, graph, NULL, NULL, 0, NULL, NULL};
