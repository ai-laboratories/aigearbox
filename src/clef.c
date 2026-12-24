#define _GNU_SOURCE
#include "aigearbox/clef.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "model_internal.h"
#include "part_load.h"

#define CLEF_NODES 8192

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

typedef struct { struct ggml_tensor *w, *b; } cnorm_t;
typedef struct { struct ggml_tensor *wq, *bq, *wk, *bk, *wv, *bv, *wo, *bo; } cattn_t;
typedef struct {
    cnorm_t cross_norm_kv, self_norm, cross_norm, ffn_norm;
    cattn_t self_attn, cross_attn;
    struct ggml_tensor *up, *up_b, *down, *down_b;
} clayer_t;

struct ag_clef {
    ag_model *m;
    struct ggml_context *wctx;
    ggml_backend_buffer_t buf;
    ggml_backend_t cpu;
    ggml_backend_sched_t sched;
    int n_routing, n_joint, n_head, n_embd, n_embd_h;
    float eps;
    clayer_t *L;
    cnorm_t hidden_norm, option_summary_norm, field_norm, option_norm;
    struct ggml_tensor *proj_memory, *proj_question, *proj_option_question, *proj_global, *proj_option_context, *proj_option_lexical;
    struct ggml_tensor *scales, *type_embd, *scorer, *scorer_b, *scorer_out, *scorer_out_b;
};

int ag_clef_is(const ag_model *m) { return m && !strcmp(m->arch, "clef"); }

static int key_u32(const struct gguf_context *g, const char *arch, const char *k, int *out) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", arch, k);
    const int64_t i = gguf_find_key(g, full);
    if (i < 0) return -1;
    const enum gguf_type t = gguf_get_kv_type(g, i);
    if (t == GGUF_TYPE_UINT32) *out = (int)gguf_get_val_u32(g, i);
    else if (t == GGUF_TYPE_INT32) *out = gguf_get_val_i32(g, i);
    else return -1;
    return 0;
}

void ag_clef_close(ag_clef *c) {
    if (!c) return;
    if (c->sched) ggml_backend_sched_free(c->sched);
    if (c->cpu) ggml_backend_free(c->cpu);
    if (c->buf) ggml_backend_buffer_free(c->buf);
    if (c->wctx) ggml_free(c->wctx);
    free(c->L);
    free(c);
}

size_t ag_clef_card_bytes(const ag_clef *c) { return c && c->buf ? ggml_backend_buffer_get_size(c->buf) : 0; }

ag_clef *ag_clef_open(ag_model *m, char *why, size_t why_len) {
    if (!ag_clef_is(m)) { say(why, why_len, "the model is not clef"); return NULL; }
    if (!m->card || !m->output) { say(why, why_len, "the model is not placed on a card, so its decision head cannot be"); return NULL; }
    ag_clef *c = calloc(1, sizeof(*c));
    c->m = m, c->n_embd = m->hp.n_embd;
    if (key_u32(m->gguf, m->arch, "decision.routing_block_count", &c->n_routing) || key_u32(m->gguf, m->arch, "decision.block_count", &c->n_joint) ||
        key_u32(m->gguf, m->arch, "decision.head_count", &c->n_head) || c->n_head <= 0 || c->n_routing < 0 || c->n_joint < 0) {
        say(why, why_len, "its decision head's settings are not whole (routing blocks, blocks, heads)");
        goto fail;
    }
    c->eps = 1e-5f;
    {
        char k[128];
        snprintf(k, sizeof(k), "%s.attention.layer_norm_epsilon", m->arch);
        const int64_t i = gguf_find_key(m->gguf, k);
        if (i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_FLOAT32) c->eps = gguf_get_val_f32(m->gguf, i);
    }
    static const char *const own[3] = {"dec.", "decision.", "token_types."};
    if (ag_part_load(m->path, m->gguf, m->meta, own, 3, 1, m->card, &c->wctx, &c->buf, why, why_len) != 0) goto fail;
    int missing = 0;
#define NEED(dst, name) ((dst) = ggml_get_tensor(c->wctx, name), missing |= !(dst))
    char nm[96];
#define NORM(dst, stem) (snprintf(nm, sizeof(nm), "%s.weight", stem), NEED((dst).w, nm), snprintf(nm, sizeof(nm), "%s.bias", stem), NEED((dst).b, nm))
    NORM(c->hidden_norm, "decision.hidden_norm"), NORM(c->option_summary_norm, "decision.option_summary_norm");
    NORM(c->field_norm, "decision.field_norm"), NORM(c->option_norm, "decision.option_norm");
    NEED(c->proj_memory, "decision.proj_memory.weight"), NEED(c->proj_question, "decision.proj_question.weight");
    NEED(c->proj_option_question, "decision.proj_option_question.weight"), NEED(c->proj_global, "decision.proj_global.weight");
    NEED(c->proj_option_context, "decision.proj_option_context.weight"), NEED(c->proj_option_lexical, "decision.proj_option_lexical.weight");
    NEED(c->scales, "decision.scales"), NEED(c->type_embd, "token_types.weight");
    NEED(c->scorer, "decision.scorer.weight"), NEED(c->scorer_b, "decision.scorer.bias");
    NEED(c->scorer_out, "decision.scorer_out.weight"), NEED(c->scorer_out_b, "decision.scorer_out.bias");
    if (!missing) c->n_embd_h = (int)c->proj_memory->ne[1];
    const int nl = c->n_routing + c->n_joint;
    c->L = calloc((size_t)(nl > 0 ? nl : 1), sizeof(clayer_t));
    for (int il = 0; il < nl && !missing; il++) {
        clayer_t *L = &c->L[il];
        char stem[64];
#define STEM(s) (snprintf(stem, sizeof(stem), "dec.blk.%d.%s", il, s), stem)
#define ATTN(dst, kind) (snprintf(nm, sizeof(nm), "dec.blk.%d.%s_q.weight", il, kind), NEED((dst).wq, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_q.bias", il, kind), NEED((dst).bq, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_k.weight", il, kind), NEED((dst).wk, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_k.bias", il, kind), NEED((dst).bk, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_v.weight", il, kind), NEED((dst).wv, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_v.bias", il, kind), NEED((dst).bv, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_o.weight", il, kind), NEED((dst).wo, nm), \
                         snprintf(nm, sizeof(nm), "dec.blk.%d.%s_o.bias", il, kind), NEED((dst).bo, nm))
        if (il < c->n_routing) NORM(L->cross_norm_kv, STEM("cross_attn_norm_kv"));
        else NORM(L->self_norm, STEM("attn_norm")), ATTN(L->self_attn, "attn");
        NORM(L->cross_norm, STEM("cross_attn_norm")), ATTN(L->cross_attn, "cross_attn");
        NORM(L->ffn_norm, STEM("ffn_norm"));
        snprintf(nm, sizeof(nm), "dec.blk.%d.ffn_up.weight", il), NEED(L->up, nm);
        snprintf(nm, sizeof(nm), "dec.blk.%d.ffn_up.bias", il), NEED(L->up_b, nm);
        snprintf(nm, sizeof(nm), "dec.blk.%d.ffn_down.weight", il), NEED(L->down, nm);
        snprintf(nm, sizeof(nm), "dec.blk.%d.ffn_down.bias", il), NEED(L->down_b, nm);
#undef ATTN
#undef STEM
    }
#undef NORM
#undef NEED
    if (missing || c->n_embd_h % c->n_head) { say(why, why_len, "its decision head lacks a tensor it needs, or its width does not divide into its heads"); goto fail; }
    c->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_t backends[2] = {m->card, c->cpu};
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), ggml_backend_cpu_buffer_type()};
    c->sched = ggml_backend_sched_new(backends, bufts, 2, CLEF_NODES, false, true);
    return c;
fail:
    ag_clef_close(c);
    return NULL;
}

static struct ggml_tensor *hnorm(ag_clef *c, struct ggml_context *x, struct ggml_tensor *t, const cnorm_t *n) {
    return ggml_add(x, ggml_mul(x, ggml_norm(x, t, c->eps), n->w), n->b);
}

static struct ggml_tensor *hattn(ag_clef *c, struct ggml_context *x, struct ggml_tensor *q, struct ggml_tensor *kv, const cattn_t *a,
                                 struct ggml_tensor *mask) {
    const int64_t Eh = q->ne[0], nh = c->n_head, dh = Eh / nh, nq = q->ne[1], nkv = kv->ne[1];
    struct ggml_tensor *Q = ggml_add(x, ggml_mul_mat(x, a->wq, q), a->bq), *K = ggml_add(x, ggml_mul_mat(x, a->wk, kv), a->bk);
    struct ggml_tensor *V = ggml_add(x, ggml_mul_mat(x, a->wv, kv), a->bv);
    Q = ggml_permute(x, ggml_reshape_3d(x, Q, dh, nh, nq), 0, 2, 1, 3);
    K = ggml_permute(x, ggml_reshape_3d(x, K, dh, nh, nkv), 0, 2, 1, 3);
    V = ggml_cont(x, ggml_permute(x, ggml_reshape_3d(x, V, dh, nh, nkv), 1, 2, 0, 3));
    struct ggml_tensor *kq = ggml_soft_max_ext(x, ggml_mul_mat(x, K, Q), mask, 1.0f / sqrtf((float)dh), 0.0f);
    struct ggml_tensor *cur = ggml_cont_2d(x, ggml_permute(x, ggml_mul_mat(x, V, kq), 0, 2, 1, 3), Eh, nq);
    return ggml_add(x, ggml_mul_mat(x, a->wo, cur), a->bo);
}

static struct ggml_tensor *hffn(ag_clef *c, struct ggml_context *x, struct ggml_tensor *t, const clayer_t *L) {
    t = hnorm(c, x, t, &L->ffn_norm);
    t = ggml_gelu_erf(x, ggml_add(x, ggml_mul_mat(x, L->up, t), L->up_b));
    return ggml_add(x, ggml_mul_mat(x, L->down, t), L->down_b);
}

typedef struct { struct ggml_tensor *hidden, *tokens, *pool_q, *pool_o, *qtype, *oq, *omask, *qmask; } cinputs_t;

static struct ggml_tensor *build(ag_clef *c, struct ggml_context *x, int n, int nq, int no, cinputs_t *in) {
    const int E = c->n_embd;
    in->hidden = ggml_new_tensor_2d(x, GGML_TYPE_F32, E, n), in->tokens = ggml_new_tensor_1d(x, GGML_TYPE_I32, n);
    in->pool_q = ggml_new_tensor_2d(x, GGML_TYPE_F32, n, nq), in->pool_o = ggml_new_tensor_2d(x, GGML_TYPE_F32, n, no);
    in->qtype = ggml_new_tensor_1d(x, GGML_TYPE_I32, nq), in->oq = ggml_new_tensor_1d(x, GGML_TYPE_I32, no);
    in->omask = ggml_new_tensor_2d(x, GGML_TYPE_F32, no, nq), in->qmask = ggml_new_tensor_2d(x, GGML_TYPE_F32, nq, nq);
    struct ggml_tensor *ins[8] = {in->hidden, in->tokens, in->pool_q, in->pool_o, in->qtype, in->oq, in->omask, in->qmask};
    for (int i = 0; i < 8; i++) ggml_set_input(ins[i]);
    struct ggml_tensor *hidden = hnorm(c, x, in->hidden, &c->hidden_norm);
    struct ggml_tensor *memory = ggml_mul_mat(x, c->proj_memory, hidden);
    const int64_t Eh = memory->ne[0];
    struct ggml_tensor *global = ggml_view_2d(x, hidden, E, 1, hidden->nb[1], (size_t)(n - 1) * hidden->nb[1]);
    struct ggml_tensor *hidden_t = ggml_cont(x, ggml_transpose(x, hidden));
    struct ggml_tensor *question = ggml_mul_mat(x, hidden_t, in->pool_q), *opt_ctx = ggml_mul_mat(x, hidden_t, in->pool_o);
    struct ggml_tensor *lexical = ggml_get_rows(x, c->m->output, in->tokens);
    lexical = ggml_mul_mat(x, ggml_cont(x, ggml_transpose(x, lexical)), in->pool_o);
    struct ggml_tensor *options = ggml_mul_mat(x, c->proj_option_context, opt_ctx);
    options = ggml_add(x, options, ggml_mul_mat(x, c->proj_option_lexical, lexical));
    options = ggml_add(x, options, ggml_get_rows(x, ggml_mul_mat(x, c->proj_option_question, question), in->oq));
    for (int il = 0; il < c->n_routing; il++) {
        const clayer_t *L = &c->L[il];
        options = ggml_add(x, options, hattn(c, x, hnorm(c, x, options, &L->cross_norm), hnorm(c, x, memory, &L->cross_norm_kv), &L->cross_attn, NULL));
        options = ggml_add(x, options, hffn(c, x, options, L));
    }
    struct ggml_tensor *fields = ggml_mul_mat(x, c->proj_question, question);
    {
        struct ggml_tensor *w = ggml_scale(x, ggml_mul_mat(x, options, fields), 1.0f / sqrtf((float)Eh));
        w = ggml_soft_max(x, ggml_add(x, w, in->omask));
        struct ggml_tensor *summary = ggml_mul_mat(x, ggml_cont(x, ggml_transpose(x, options)), w);
        fields = ggml_add(x, fields, hnorm(c, x, summary, &c->option_summary_norm));
        fields = ggml_add(x, fields, ggml_mul_mat(x, c->proj_global, global));
        fields = ggml_add(x, fields, ggml_get_rows(x, c->type_embd, in->qtype));
    }
    for (int il = c->n_routing; il < c->n_routing + c->n_joint; il++) {
        const clayer_t *L = &c->L[il];
        struct ggml_tensor *cur = hnorm(c, x, fields, &L->self_norm);
        fields = ggml_add(x, fields, hattn(c, x, cur, cur, &L->self_attn, in->qmask));
        cur = hnorm(c, x, fields, &L->cross_norm);
        fields = ggml_add(x, fields, hattn(c, x, cur, memory, &L->cross_attn, NULL));
        fields = ggml_add(x, fields, hffn(c, x, fields, L));
    }
    fields = hnorm(c, x, fields, &c->field_norm);
    const float eps = 1e-12f;
    struct ggml_tensor *anchor = ggml_get_rows(x, ggml_l2_norm(x, ggml_add(x, question, global), eps), in->oq);
    struct ggml_tensor *prior = ggml_sum_rows(x, ggml_mul(x, ggml_l2_norm(x, lexical, eps), anchor));
    options = hnorm(c, x, options, &c->option_norm);
    struct ggml_tensor *field = ggml_get_rows(x, fields, in->oq);
    struct ggml_tensor *cosine = ggml_sum_rows(x, ggml_mul(x, ggml_l2_norm(x, field, eps), ggml_l2_norm(x, options, eps)));
    struct ggml_tensor *feat = ggml_concat(x, field, options, 0);
    feat = ggml_concat(x, feat, ggml_mul(x, field, options), 0);
    feat = ggml_concat(x, feat, ggml_abs(x, ggml_sub(x, field, options)), 0);
    struct ggml_tensor *res = ggml_gelu_erf(x, ggml_add(x, ggml_mul_mat(x, c->scorer, feat), c->scorer_b));
    res = ggml_add(x, ggml_mul_mat(x, c->scorer_out, res), c->scorer_out_b);
    const size_t es = ggml_element_size(c->scales);
    struct ggml_tensor *s0 = ggml_view_1d(x, c->scales, 1, 0), *s1 = ggml_view_1d(x, c->scales, 1, es), *s2 = ggml_view_1d(x, c->scales, 1, 2 * es);
    struct ggml_tensor *joint = ggml_add(x, ggml_mul(x, cosine, s1), res);
    struct ggml_tensor *out = ggml_add(x, ggml_mul(x, prior, s0), ggml_mul(x, joint, s2));
    ggml_set_name(out, "decision_scores");
    ggml_set_output(out);
    return out;
}

int ag_clef_run(ag_clef *c, const float *hidden, const int32_t *ids, const int32_t *order, int n, float *scores, int max, int *n_scores,
                char *why, size_t why_len) {
    *n_scores = 0;
    if (n < 2) { say(why, why_len, "a decision prompt of %d tokens holds no question", n); return -1; }
    typedef struct { int type, start, end; } span_t;
    span_t *qs = calloc((size_t)n, sizeof(span_t)), *os = calloc((size_t)n, sizeof(span_t));
    int nq_used = 0, no_used = 0, ok = 1;
    for (int i = 0; i < n && ok;) {
        int e = i + 1;
        while (e < n && order[e] == order[i]) e++;
        if (order[i] >= AG_CLEF_NOUL && order[i] <= AG_CLEF_SCORE) qs[nq_used++] = (span_t){order[i] - AG_CLEF_NOUL, i, e};
        else if (order[i] == AG_CLEF_OPTION) { if (!nq_used) ok = 0; else os[no_used++] = (span_t){nq_used - 1, i, e}; }
        else if (order[i] != AG_CLEF_NONE) ok = 0;
        i = e;
    }
    for (int q = 0; q < nq_used && ok; q++) {
        int has = 0;
        for (int o = 0; o < no_used; o++) has |= os[o].type == q;
        ok = has;
    }
    if (!ok || !nq_used) { free(qs), free(os); say(why, why_len, "unexpected layout of the decision prompt"); return -1; }
    const int nq = n / 2 + 1, no = n - 1 > 1 ? n - 1 : 1;
    if (no_used > max || nq_used >= nq || no_used > no) { free(qs), free(os); say(why, why_len, "too many options for the decision's scores"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * CLEF_NODES + ggml_graph_overhead_custom(CLEF_NODES, false), NULL, true};
    struct ggml_context *x = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(x, CLEF_NODES, false);
    cinputs_t in;
    struct ggml_tensor *out = build(c, x, n, nq, no, &in);
    ggml_build_forward_expand(gf, out);
    ggml_backend_sched_reset(c->sched);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) { say(why, why_len, "the card has no room for the decision head over %d tokens", n); ggml_free(x); free(qs), free(os); return -1; }
    ggml_backend_tensor_set(in.hidden, hidden, 0, sizeof(float) * (size_t)c->n_embd * n);
    ggml_backend_tensor_set(in.tokens, ids, 0, sizeof(int32_t) * (size_t)n);
    float *pq = calloc((size_t)n * nq, sizeof(float)), *po = calloc((size_t)n * no, sizeof(float));
    float *om = malloc(sizeof(float) * (size_t)no * nq), *qm = calloc((size_t)nq * nq, sizeof(float));
    int32_t *qt = calloc((size_t)nq, sizeof(int32_t)), *owner = malloc(sizeof(int32_t) * (size_t)no);
    for (int i = 0; i < nq; i++)
        for (int j = nq_used; j < nq; j++) qm[(size_t)i * nq + j] = -INFINITY;
    for (int i = 0; i < nq_used; i++) {
        for (int j = qs[i].start; j < qs[i].end; j++) pq[(size_t)i * n + j] = 1.0f / (float)(qs[i].end - qs[i].start);
        qt[i] = qs[i].type;
    }
    for (size_t i = 0; i < (size_t)no * nq; i++) om[i] = -INFINITY;
    for (int i = 0; i < no; i++) {
        const span_t o = i < no_used ? os[i] : (span_t){nq_used, 0, 0};
        for (int j = o.start; j < o.end; j++) po[(size_t)i * n + j] = 1.0f / (float)(o.end - o.start);
        owner[i] = o.type;
        om[(size_t)o.type * no + i] = 0.0f;
    }
    for (size_t i = (size_t)nq_used * no; i < (size_t)no * nq; i++) om[i] = 0.0f;
    ggml_backend_tensor_set(in.pool_q, pq, 0, ggml_nbytes(in.pool_q)), ggml_backend_tensor_set(in.pool_o, po, 0, ggml_nbytes(in.pool_o));
    ggml_backend_tensor_set(in.qtype, qt, 0, ggml_nbytes(in.qtype)), ggml_backend_tensor_set(in.oq, owner, 0, ggml_nbytes(in.oq));
    ggml_backend_tensor_set(in.omask, om, 0, ggml_nbytes(in.omask)), ggml_backend_tensor_set(in.qmask, qm, 0, ggml_nbytes(in.qmask));
    free(pq), free(po), free(om), free(qm), free(qt), free(owner), free(qs), free(os);
    if (ggml_backend_sched_graph_compute(c->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the decision head's pass failed"); ggml_free(x); return -1; }
    ggml_backend_tensor_get(out, scores, 0, sizeof(float) * (size_t)no_used);
    *n_scores = no_used;
    ggml_free(x);
    return 0;
}
