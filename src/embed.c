#define _GNU_SOURCE
#include "aigearbox/embed.h"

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

#define EMBED_GRAPH_NODES 8192

enum { FAM_BERT, FAM_NOMIC, FAM_QWEN3, FAM_NOMIC_MOE, FAM_GEMMA, FAM_GEMMA2 };
enum { POOL_NONE = 0, POOL_MEAN = 1, POOL_CLS = 2, POOL_LAST = 3 };

typedef struct {
    struct ggml_tensor *q, *q_b, *k, *k_b, *v, *v_b, *qkv, *qkv_b, *o, *o_b;
    struct ggml_tensor *attn_norm, *attn_norm_b, *q_norm, *k_norm;
    struct ggml_tensor *up, *up_b, *gate, *down, *down_b, *out_norm, *out_norm_b;
    struct ggml_tensor *gate_inp, *up_exps, *down_exps;
    struct ggml_tensor *post_attn_norm, *post_ffn_norm;
    int swa;
    int hd, hkv, n_rot;
    struct ggml_tensor *inp_gate, *ple_proj, *ple_norm, *out_scale;
} elayer_t;

struct ag_embedder {
    ag_model *m;
    int fam, pool, n_layer, n_embd, n_head, n_head_kv, head_dim, n_ctx;
    int moe_every, n_expert, n_expert_used;
    int n_swa;
    float freq_base_swa;
    float eps, freq_base;
    struct ggml_context *ctx;
    ggml_backend_buffer_t buf;
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    int flash;
    struct ggml_tensor *tok, *types, *pos, *tok_norm, *tok_norm_b, *out_norm;
    const struct ggml_tensor *dense2, *dense2_b, *dense3;
    struct ggml_tensor *ple_model, *ple_norm, *output;
    int n_ple, n_out;
    elayer_t *L;
};

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static int key_num(const struct gguf_context *g, const char *arch, const char *k, double *out) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", arch, k);
    const int64_t i = gguf_find_key(g, full);
    if (i < 0) return -1;
    switch (gguf_get_kv_type(g, i)) {
        case GGUF_TYPE_UINT32: *out = gguf_get_val_u32(g, i); return 0;
        case GGUF_TYPE_INT32: *out = gguf_get_val_i32(g, i); return 0;
        case GGUF_TYPE_FLOAT32: *out = gguf_get_val_f32(g, i); return 0;
        case GGUF_TYPE_UINT64: *out = (double)gguf_get_val_u64(g, i); return 0;
        default: return -1;
    }
}

static int key_layer(const struct gguf_context *g, const char *arch, const char *k, int il, int dflt) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", arch, k);
    const int64_t i = gguf_find_key(g, full);
    if (i < 0) return dflt;
    if (gguf_get_kv_type(g, i) == GGUF_TYPE_ARRAY) {
        const enum gguf_type t = gguf_get_arr_type(g, i);
        if ((size_t)il >= gguf_get_arr_n(g, i) || (t != GGUF_TYPE_INT32 && t != GGUF_TYPE_UINT32)) return dflt;
        return ((const int32_t *)gguf_get_arr_data(g, i))[il];
    }
    double v;
    return key_num(g, arch, k, &v) == 0 ? (int)v : dflt;
}

int ag_embedding_arch(const struct gguf_context *g, const char *arch) {
    if (!strcmp(arch, "bert") || !strcmp(arch, "nomic-bert") || !strcmp(arch, "nomic-bert-moe") || !strcmp(arch, "gemma-embedding") ||
        !strcmp(arch, "gemma-embedding2"))
        return 1;
    double p;
    if (!strcmp(arch, "gemma3")) return key_num(g, arch, "pooling_type", &p) == 0 && p > 0;
    return !strcmp(arch, "qwen3") && key_num(g, arch, "pooling_type", &p) == 0 && p > 0;
}

static struct ggml_tensor *take(ag_embedder *e, const char *name) {
    struct ggml_tensor *src = ggml_get_tensor(e->m->meta, name);
    if (!src) return NULL;
    struct ggml_tensor *t = ggml_dup_tensor(e->ctx, src);
    ggml_set_name(t, name);
    return t;
}

ag_embedder *ag_embedder_open(ag_model *m, int card_index, char *why, size_t why_len) {
    ag_embedder *e = calloc(1, sizeof(*e));
    e->flash = -1;
    e->m = m;
    const char *arch = m->arch;
    e->fam = !strcmp(arch, "nomic-bert") ? FAM_NOMIC : !strcmp(arch, "nomic-bert-moe") ? FAM_NOMIC_MOE : !strcmp(arch, "qwen3") ? FAM_QWEN3
           : !strcmp(arch, "gemma3") || !strcmp(arch, "gemma-embedding") ? FAM_GEMMA : !strcmp(arch, "gemma-embedding2") ? FAM_GEMMA2 : FAM_BERT;
    double v;
    struct gguf_context *g = m->gguf;
    if (key_num(g, arch, "block_count", &v)) goto bad;
    e->n_layer = (int)v;
    if (key_num(g, arch, "embedding_length", &v)) goto bad;
    e->n_embd = (int)v;
    if (key_num(g, arch, "attention.head_count", &v)) goto bad;
    e->n_head = (int)v;
    e->n_head_kv = key_num(g, arch, "attention.head_count_kv", &v) == 0 ? (int)v : e->n_head;
    e->head_dim = key_num(g, arch, "attention.key_length", &v) == 0 ? (int)v : e->n_embd / e->n_head;
    e->n_ctx = key_num(g, arch, "context_length", &v) == 0 ? (int)v : 512;
    const int rms = e->fam == FAM_QWEN3 || e->fam == FAM_GEMMA || e->fam == FAM_GEMMA2;
    e->eps = key_num(g, arch, rms ? "attention.layer_norm_rms_epsilon" : "attention.layer_norm_epsilon", &v) == 0 ? (float)v : 1e-12f;
    e->freq_base_swa = key_num(g, arch, "rope.freq_base_swa", &v) == 0 ? (float)v : 10000.0f;
    e->n_swa = key_num(g, arch, "attention.sliding_window", &v) == 0 ? (int)v : 0;
    e->freq_base = key_num(g, arch, "rope.freq_base", &v) == 0 ? (float)v : 10000.0f;
    e->pool = key_num(g, arch, "pooling_type", &v) == 0 ? (int)v : POOL_MEAN;
    if (e->fam == FAM_NOMIC_MOE) {
        e->moe_every = key_num(g, arch, "moe_every_n_layers", &v) == 0 ? (int)v : 0;
        e->n_expert = key_num(g, arch, "expert_count", &v) == 0 ? (int)v : 0;
        e->n_expert_used = key_num(g, arch, "expert_used_count", &v) == 0 ? (int)v : 0;
        if (e->moe_every > 0 && (e->n_expert < 1 || e->n_expert_used < 1 || e->n_expert_used > e->n_expert)) {
            say(why, why_len, "its experts do not fit together (%d used of %d)", e->n_expert_used, e->n_expert);
            goto fail;
        }
    }
    if (e->pool < POOL_MEAN || e->pool > POOL_LAST) { say(why, why_len, "its pooling (%d) is not one AIGearbox makes a vector by", e->pool); goto fail; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(20 * e->n_layer + 16), NULL, true};
    e->ctx = ggml_init(ip);
    e->L = calloc((size_t)e->n_layer, sizeof(elayer_t));
    e->tok = take(e, "token_embd.weight");
    e->types = take(e, "token_types.weight");
    e->pos = take(e, "position_embd.weight");
    e->tok_norm = take(e, "token_embd_norm.weight");
    e->tok_norm_b = take(e, "token_embd_norm.bias");
    e->out_norm = take(e, "output_norm.weight");
    e->ple_model = take(e, "per_layer_model_proj.weight"), e->ple_norm = take(e, "per_layer_proj_norm.weight"), e->output = take(e, "output.weight");
    e->n_ple = key_num(g, arch, "embedding_length_per_layer_input", &v) == 0 ? (int)v : 0;
    e->n_out = e->fam == FAM_GEMMA2 && e->output ? (int)e->output->ne[1] : e->n_embd;
    if (e->fam == FAM_GEMMA2 && (!e->ple_model || !e->ple_norm || !e->output || e->n_ple <= 0 || e->output->ne[0] != e->n_embd ||
                                 e->ple_model->ne[1] != (int64_t)e->n_ple * e->n_layer)) {
        say(why, why_len, "it lacks a tensor its family (%s) needs, or its layers' inputs do not fit (%d a layer)", arch, e->n_ple);
        goto fail;
    }
    e->dense2 = ggml_get_tensor(m->meta, "dense_2.weight") ? ggml_get_tensor(m->meta, "dense_2.weight") : ggml_get_tensor(m->meta, "dense.0.weight");
    e->dense2_b = ggml_get_tensor(m->meta, "dense_2.bias");
    e->dense3 = ggml_get_tensor(m->meta, "dense_3.weight") ? ggml_get_tensor(m->meta, "dense_3.weight") : ggml_get_tensor(m->meta, "dense.1.weight");
    if ((e->dense2 && (e->dense2->ne[0] != e->n_embd || (e->dense2->type != GGML_TYPE_F32 && e->dense2->type != GGML_TYPE_F16 && e->dense2->type != GGML_TYPE_BF16))) ||
        (e->dense3 && (!e->dense2 || e->dense3->ne[0] != e->dense2->ne[1] || e->dense3->ne[1] != e->n_embd ||
                       (e->dense3->type != GGML_TYPE_F32 && e->dense3->type != GGML_TYPE_F16 && e->dense3->type != GGML_TYPE_BF16)))) {
        say(why, why_len, "its Dense layers do not fit its width (%d)", e->n_embd);
        goto fail;
    }
    char nm[96];
    for (int il = 0; il < e->n_layer; il++) {
        elayer_t *L = &e->L[il];
#define T(field, s) (snprintf(nm, sizeof(nm), "blk.%d.%s", il, s), L->field = take(e, nm))
        T(q, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v, "attn_v.weight"), T(v_b, "attn_v.bias");
        T(qkv, "attn_qkv.weight"), T(qkv_b, "attn_qkv.bias"), T(o, "attn_output.weight"), T(o_b, "attn_output.bias");
        T(up, "ffn_up.weight"), T(up_b, "ffn_up.bias"), T(gate, "ffn_gate.weight"), T(down, "ffn_down.weight"), T(down_b, "ffn_down.bias");
        const int moe = e->fam == FAM_NOMIC_MOE && e->moe_every > 0 && il % e->moe_every == 1;
        if (moe) T(gate_inp, "ffn_gate_inp.weight"), T(up_exps, "ffn_up_exps.weight"), T(down_exps, "ffn_down_exps.weight");
        if (e->fam == FAM_QWEN3 || e->fam == FAM_GEMMA || e->fam == FAM_GEMMA2) {
            T(attn_norm, "attn_norm.weight"), T(q_norm, "attn_q_norm.weight"), T(k_norm, "attn_k_norm.weight"), T(out_norm, "ffn_norm.weight");
            if (e->fam != FAM_QWEN3) T(post_attn_norm, "post_attention_norm.weight"), T(post_ffn_norm, "post_ffw_norm.weight");
            if (e->fam == FAM_GEMMA2) T(inp_gate, "inp_gate.weight"), T(ple_proj, "proj.weight"), T(ple_norm, "post_norm.weight"), T(out_scale, "layer_output_scale.weight");
        } else {
            T(attn_norm, "attn_output_norm.weight"), T(attn_norm_b, "attn_output_norm.bias");
            T(out_norm, "layer_output_norm.weight"), T(out_norm_b, "layer_output_norm.bias");
        }
#undef T
        if (e->fam == FAM_GEMMA || e->fam == FAM_GEMMA2) {
            char pk[128];
            snprintf(pk, sizeof(pk), "%s.attention.sliding_window_pattern", arch);
            const int64_t pi = gguf_find_key(g, pk);
            L->swa = pi >= 0 && gguf_get_kv_type(g, pi) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, pi) == GGUF_TYPE_BOOL &&
                             gguf_get_arr_n(g, pi) > (size_t)il ? ((const int8_t *)gguf_get_arr_data(g, pi))[il] != 0 : il % 6 < 5;
            if (!L->post_attn_norm || !L->post_ffn_norm || !L->gate || !L->q_norm || !L->k_norm ||
                (e->fam == FAM_GEMMA2 && (!L->inp_gate || !L->ple_proj || !L->ple_norm || !L->out_scale))) {
                say(why, why_len, "its layer %d lacks a tensor its family (%s) needs", il, arch);
                goto fail;
            }
        }
        if (e->fam == FAM_GEMMA2) {
            L->hd = key_layer(g, arch, L->swa ? "attention.key_length_swa" : "attention.key_length", il, e->head_dim);
            L->hkv = key_layer(g, arch, "attention.head_count_kv", il, e->n_head);
            L->n_rot = key_layer(g, arch, L->swa ? "rope.dimension_count_swa" : "rope.dimension_count", il, L->hd);
            if (L->hd <= 0 || L->hkv <= 0 || !L->q || L->q->ne[1] != (int64_t)L->hd * e->n_head || !L->k || L->k->ne[1] != (int64_t)L->hd * L->hkv) {
                say(why, why_len, "its layer %d's heads do not fit its tensors (%d wide, %d key heads)", il, L->hd, L->hkv);
                goto fail;
            }
        }
        if (!L->o || (moe ? !L->gate_inp || !L->up_exps || !L->down_exps : !L->up || !L->down) || !L->attn_norm || !L->out_norm ||
            (!L->qkv && (!L->q || !L->k || !L->v))) {
            say(why, why_len, "its layer %d lacks a tensor its family (%s) needs", il, arch);
            goto fail;
        }
    }
    if (!e->tok || (!rms && !e->tok_norm) || (e->fam == FAM_BERT && !e->pos) || (rms && !e->out_norm)) {
        say(why, why_len, "it lacks a tensor its family (%s) needs", arch);
        goto fail;
    }
    ggml_backend_dev_t dev = ag_card_dev(card_index);
    if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card_index); goto fail; }
    e->card = ggml_backend_dev_init(dev, NULL);
    e->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    e->buf = ag_alloc_weights(e->ctx, e->card);
    if (!e->buf) { say(why, why_len, "the card has no room for the model (%s)", m->path); goto fail; }
    for (struct ggml_tensor *t = ggml_get_first_tensor(e->ctx); t; t = ggml_get_next_tensor(e->ctx, t)) {
        const struct ggml_tensor *src = ggml_get_tensor(m->meta, ggml_get_name(t));
        ggml_backend_tensor_set(t, src->data, 0, ggml_nbytes(src));
    }
    ggml_backend_t backends[2] = {e->card, e->cpu};
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(e->card), ggml_backend_cpu_buffer_type()};
    e->sched = ggml_backend_sched_new(backends, bufts, 2, EMBED_GRAPH_NODES, false, true);
    if (e->fam == FAM_GEMMA2) m->card = e->card, m->hp.n_embd = e->n_embd, m->hp.n_deepstack = 0;
    return e;
bad:
    say(why, why_len, "its settings are not whole (%s's block_count, embedding_length, attention.head_count)", arch);
fail:
    ag_embedder_close(e);
    return NULL;
}

void ag_embedder_close(ag_embedder *e) {
    if (!e) return;
    if (e->sched) ggml_backend_sched_free(e->sched);
    if (e->buf) ggml_backend_buffer_free(e->buf);
    if (e->ctx) ggml_free(e->ctx);
    if (e->m && e->m->card == e->card) e->m->card = NULL;
    if (e->card) ggml_backend_free(e->card);
    if (e->cpu) ggml_backend_free(e->cpu);
    free(e->L);
    free(e);
}

int ag_embedder_dim(const ag_embedder *e) { return e->n_out; }
int ag_embedder_context(const ag_embedder *e) { return e->n_ctx; }
size_t ag_embedder_card_bytes(const ag_embedder *e) { return e->buf ? ggml_backend_buffer_get_size(e->buf) : 0; }

static struct ggml_tensor *lnorm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, struct ggml_tensor *b, float eps) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

static struct ggml_tensor *lin(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b, struct ggml_tensor *x) {
    x = ggml_mul_mat(c, w, x);
    return b ? ggml_add(c, x, b) : x;
}

static struct ggml_tensor *build_gemma2(ag_embedder *e, struct ggml_context *c, struct ggml_cgraph *gf, int n, int flash, struct ggml_tensor **ids_out,
                                        struct ggml_tensor **pos_out, int media) {
    const int E = e->n_embd, H = e->n_head, P = e->n_ple, NL = e->n_layer;
    struct ggml_tensor *ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    ggml_set_input(ids);
    ggml_set_input(pos);
    *ids_out = ids, *pos_out = pos;
    struct ggml_tensor *x = ggml_get_rows(c, e->tok, ids);
    if (media) {
        struct ggml_tensor *sr = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n), *mr = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, n);
        ggml_set_name(sr, "row_scale"), ggml_set_name(mr, "media_rows");
        ggml_set_input(sr), ggml_set_input(mr);
        x = ggml_add(c, ggml_mul(c, x, sr), mr);
    } else x = ggml_scale(c, x, sqrtf((float)E));
    struct ggml_tensor *ple = ggml_scale(c, ggml_mul_mat(c, e->ple_model, x), 1.0f / sqrtf((float)E));
    ple = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, ple, P, NL, n), e->eps), e->ple_norm);
    ple = ggml_cont(c, ggml_permute(c, ple, 0, 2, 1, 3));
    struct ggml_tensor *mask_swa = NULL;
    if (e->n_swa > 0) {
        mask_swa = ggml_new_tensor_2d(c, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, n, n);
        ggml_set_name(mask_swa, "symmetric");
        ggml_set_input(mask_swa);
    }
    for (int il = 0; il < NL; il++) {
        const elayer_t *L = &e->L[il];
        const int D = L->hd, HK = L->hkv;
        struct ggml_tensor *in = x, *cur = ggml_mul(c, ggml_rms_norm(c, x, e->eps), L->attn_norm);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, cur), D, H, n);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, cur), D, HK, n);
        struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->v, cur), D, HK, n);
        q = ggml_mul(c, ggml_rms_norm(c, q, e->eps), L->q_norm);
        k = ggml_mul(c, ggml_rms_norm(c, k, e->eps), L->k_norm);
        v = ggml_rms_norm(c, v, e->eps);
        const float fb = L->swa ? e->freq_base_swa : e->freq_base;
        q = ggml_rope_ext(c, q, pos, NULL, L->n_rot, GGML_ROPE_TYPE_NEOX, e->n_ctx, fb, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(c, k, pos, NULL, L->n_rot, GGML_ROPE_TYPE_NEOX, e->n_ctx, fb, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        struct ggml_tensor *lmask = L->swa ? mask_swa : NULL;
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
        if (flash) {
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, ggml_permute(c, v, 0, 2, 1, 3), GGML_TYPE_F16), lmask, 1.0f, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            att = ggml_reshape_2d(c, att, H * D, n);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), lmask, 1.0f, 0.0f);
            att = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3), H * D, n);
        }
        att = ggml_mul_mat(c, L->o, att);
        struct ggml_tensor *sa = ggml_add(c, ggml_mul(c, ggml_rms_norm(c, att, e->eps), L->post_attn_norm), in);
        cur = ggml_mul(c, ggml_rms_norm(c, sa, e->eps), L->out_norm);
        cur = ggml_mul_mat(c, L->down, ggml_geglu_split(c, ggml_mul_mat(c, L->gate, cur), ggml_mul_mat(c, L->up, cur)));
        cur = ggml_add(c, ggml_mul(c, ggml_rms_norm(c, cur, e->eps), L->post_ffn_norm), sa);
        struct ggml_tensor *g = ggml_gelu(c, ggml_mul_mat(c, L->inp_gate, cur));
        g = ggml_mul(c, g, ggml_view_2d(c, ple, P, n, ple->nb[1], (size_t)il * ple->nb[2]));
        g = ggml_mul(c, ggml_rms_norm(c, ggml_mul_mat(c, L->ple_proj, g), e->eps), L->ple_norm);
        x = ggml_mul(c, ggml_add(c, cur, g), L->out_scale);
    }
    x = ggml_mul(c, ggml_rms_norm(c, x, e->eps), e->out_norm);
    x = ggml_mul_mat(c, e->output, x);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static struct ggml_tensor *build(ag_embedder *e, struct ggml_context *c, struct ggml_cgraph *gf, int n, int flash, struct ggml_tensor **ids_out,
                                 struct ggml_tensor **pos_out, struct ggml_tensor **fa_node) {
    const int E = e->n_embd, H = e->n_head, HK = e->n_head_kv, D = e->head_dim;
    struct ggml_tensor *ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    ggml_set_input(ids);
    ggml_set_input(pos);
    *ids_out = ids, *pos_out = pos;
    struct ggml_tensor *x = ggml_get_rows(c, e->tok, ids);
    if (e->fam == FAM_GEMMA) x = ggml_scale(c, x, sqrtf((float)E));
    else if (e->fam != FAM_QWEN3) {
        if (e->types) x = ggml_add(c, x, ggml_view_1d(c, e->types, E, 0));
        if (e->fam == FAM_BERT) x = ggml_add(c, ggml_get_rows(c, e->pos, pos), x);
        x = lnorm(c, x, e->tok_norm, e->tok_norm_b, e->eps);
    }
    const float scale = 1.0f / sqrtf((float)D);
    struct ggml_tensor *mask = NULL, *mask_swa = NULL;
    if (e->fam == FAM_QWEN3) {
        mask = ggml_new_tensor_2d(c, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, n, n);
        ggml_set_name(mask, "causal");
        ggml_set_input(mask);
    }
    if (e->fam == FAM_GEMMA && e->n_swa > 0) {
        mask_swa = ggml_new_tensor_2d(c, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, n, n);
        ggml_set_name(mask_swa, "symmetric");
        ggml_set_input(mask_swa);
    }
    for (int il = 0; il < e->n_layer; il++) {
        const elayer_t *L = &e->L[il];
        const int rmsf = e->fam == FAM_QWEN3 || e->fam == FAM_GEMMA;
        struct ggml_tensor *in = x, *cur = rmsf ? ggml_rms_norm(c, x, e->eps) : x;
        if (rmsf) cur = ggml_mul(c, cur, L->attn_norm);
        struct ggml_tensor *q, *k, *v;
        if (L->qkv) {
            struct ggml_tensor *qkv = lin(c, L->qkv, L->qkv_b, cur);
            q = ggml_cont(c, ggml_view_2d(c, qkv, H * D, n, qkv->nb[1], 0));
            k = ggml_cont(c, ggml_view_2d(c, qkv, HK * D, n, qkv->nb[1], ggml_row_size(qkv->type, H * D)));
            v = ggml_cont(c, ggml_view_2d(c, qkv, HK * D, n, qkv->nb[1], ggml_row_size(qkv->type, (H + HK) * D)));
        } else {
            q = lin(c, L->q, L->q_b, cur), k = lin(c, L->k, L->k_b, cur), v = lin(c, L->v, L->v_b, cur);
        }
        q = ggml_reshape_3d(c, q, D, H, n), k = ggml_reshape_3d(c, k, D, HK, n), v = ggml_reshape_3d(c, v, D, HK, n);
        if (rmsf) {
            q = ggml_mul(c, ggml_rms_norm(c, q, e->eps), L->q_norm);
            k = ggml_mul(c, ggml_rms_norm(c, k, e->eps), L->k_norm);
        }
        if (e->fam != FAM_BERT) {
            const float fb = L->swa ? e->freq_base_swa : e->freq_base;
            const float bf = e->fam == FAM_GEMMA ? 32.0f : 0.0f, bs = e->fam == FAM_GEMMA ? 1.0f : 0.0f;
            q = ggml_rope_ext(c, q, pos, NULL, D, GGML_ROPE_TYPE_NEOX, e->n_ctx, fb, 1.0f, 0.0f, 1.0f, bf, bs);
            k = ggml_rope_ext(c, k, pos, NULL, D, GGML_ROPE_TYPE_NEOX, e->n_ctx, fb, 1.0f, 0.0f, 1.0f, bf, bs);
        }
        if (e->fam == FAM_GEMMA) q = ggml_scale(c, q, scale);
        const float kq_scale = e->fam == FAM_GEMMA ? 1.0f : scale;
        struct ggml_tensor *lmask = L->swa ? mask_swa : mask;
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
        if (flash) {
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, ggml_permute(c, v, 0, 2, 1, 3), GGML_TYPE_F16),
                                      lmask, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            if (!*fa_node) *fa_node = att;
            att = ggml_reshape_2d(c, att, H * D, n);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), lmask, kq_scale, 0.0f);
            att = ggml_cont_2d(c, ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3), H * D, n);
        }
        att = lin(c, L->o, L->o_b, att);
        if (e->fam == FAM_GEMMA) {
            struct ggml_tensor *sa = ggml_add(c, ggml_mul(c, ggml_rms_norm(c, att, e->eps), L->post_attn_norm), in);
            cur = ggml_mul(c, ggml_rms_norm(c, sa, e->eps), L->out_norm);
            cur = ggml_mul_mat(c, L->down, ggml_geglu_split(c, ggml_mul_mat(c, L->gate, cur), ggml_mul_mat(c, L->up, cur)));
            x = ggml_add(c, ggml_mul(c, ggml_rms_norm(c, cur, e->eps), L->post_ffn_norm), sa);
        } else if (e->fam == FAM_QWEN3) {
            struct ggml_tensor *ffn_in = ggml_add(c, att, in);
            cur = ggml_mul(c, ggml_rms_norm(c, ffn_in, e->eps), L->out_norm);
            cur = ggml_mul_mat(c, L->down, ggml_swiglu_split(c, ggml_mul_mat(c, L->gate, cur), ggml_mul_mat(c, L->up, cur)));
            x = ggml_add(c, cur, ffn_in);
        } else {
            cur = lnorm(c, ggml_add(c, att, in), L->attn_norm, L->attn_norm_b, e->eps);
            struct ggml_tensor *ffn_in = cur;
            if (L->gate_inp) {
                const int K = e->n_expert_used, NE = e->n_expert;
                struct ggml_tensor *probs = ggml_soft_max(c, ggml_mul_mat(c, L->gate_inp, cur));
                struct ggml_tensor *sel = ggml_argsort_top_k(c, probs, K);
                struct ggml_tensor *w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, NE, n), sel);
                struct ggml_tensor *xs = ggml_reshape_3d(c, cur, E, 1, n);
                struct ggml_tensor *up = ggml_gelu(c, ggml_mul_mat_id(c, L->up_exps, xs, sel));
                struct ggml_tensor *ex = ggml_mul(c, ggml_mul_mat_id(c, L->down_exps, up, sel), w);
                cur = ggml_view_2d(c, ex, E, n, ex->nb[2], 0);
                for (int i = 1; i < K; i++) cur = ggml_add(c, cur, ggml_view_2d(c, ex, E, n, ex->nb[2], (size_t)i * ex->nb[1]));
                if (K == 1) cur = ggml_cont(c, cur);
            } else if (e->fam == FAM_NOMIC)
                cur = ggml_mul_mat(c, L->down, ggml_swiglu_split(c, ggml_mul_mat(c, L->gate, cur), ggml_mul_mat(c, L->up, cur)));
            else cur = lin(c, L->down, L->down_b, ggml_gelu(c, lin(c, L->up, L->up_b, cur)));
            x = lnorm(c, ggml_add(c, cur, ffn_in), L->out_norm, L->out_norm_b, e->eps);
        }
    }
    if (e->fam == FAM_QWEN3 || e->fam == FAM_GEMMA) x = ggml_mul(c, ggml_rms_norm(c, x, e->eps), e->out_norm);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

int ag_embedder_takes_media(const ag_embedder *e) { return e->fam == FAM_GEMMA2; }
int ag_embedder_width(const ag_embedder *e) { return e->n_embd; }

int ag_embedder_run(ag_embedder *e, const int32_t *ids, int n, float *out, char *why, size_t why_len) {
    return ag_embedder_run_media(e, ids, n, NULL, NULL, 0, out, why, why_len);
}

int ag_embedder_run_media(ag_embedder *e, const int32_t *ids, int n, const float *rows, const int *row_at, int n_rows, float *out, char *why,
                          size_t why_len) {
    if (n < 1) { say(why, why_len, "an empty input has no embedding"); return -1; }
    if (n_rows > 0 && e->fam != FAM_GEMMA2) { say(why, why_len, "this model embeds text alone"); return -1; }
    for (int i = 0; i < n_rows; i++)
        if (row_at[i] < 0 || row_at[i] >= n) { say(why, why_len, "a picture's or a sound's row lies outside the input"); return -1; }
    if (n > e->n_ctx) { say(why, why_len, "the input is %d tokens, past the model's %d", n, e->n_ctx); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * EMBED_GRAPH_NODES + ggml_graph_overhead_custom(EMBED_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *tid = NULL, *tpos = NULL, *x = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = e->flash != 0;
        struct ggml_tensor *fa = NULL;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, EMBED_GRAPH_NODES, false);
        x = e->fam == FAM_GEMMA2 ? build_gemma2(e, c, gf, n, flash, &tid, &tpos, n_rows > 0) : build(e, c, gf, n, flash, &tid, &tpos, &fa);
        if (flash && e->flash < 0) {
            int any = 0, ok = 1;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                struct ggml_tensor *t = ggml_graph_node(gf, i);
                if (t->op == GGML_OP_FLASH_ATTN_EXT) any = 1, ok &= ggml_backend_supports_op(e->card, t) ? 1 : 0;
            }
            e->flash = any && ok;
        }
        if (flash && !e->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(e->sched);
    if (!ggml_backend_sched_alloc_graph(e->sched, gf)) { say(why, why_len, "the card has no room for an input of %d tokens", n); ggml_free(c); return -1; }
    if (n_rows > 0) {
        int32_t *own = malloc(sizeof(int32_t) * (size_t)n);
        memcpy(own, ids, sizeof(int32_t) * (size_t)n);
        for (int i = 0; i < n_rows; i++) own[row_at[i]] = 0;
        ggml_backend_tensor_set(tid, own, 0, sizeof(int32_t) * (size_t)n);
        free(own);
    } else ggml_backend_tensor_set(tid, ids, 0, sizeof(int32_t) * (size_t)n);
    int32_t *p = malloc(sizeof(int32_t) * (size_t)n);
    for (int i = 0; i < n; i++) p[i] = i;
    ggml_backend_tensor_set(tpos, p, 0, sizeof(int32_t) * (size_t)n);
    free(p);
    struct ggml_tensor *rsc = ggml_graph_get_tensor(gf, "row_scale"), *mrw = ggml_graph_get_tensor(gf, "media_rows");
    if (rsc && mrw) {
        const int E = e->n_embd;
        float *sc = malloc(sizeof(float) * (size_t)n), *mv = calloc((size_t)E * n, sizeof(float));
        for (int i = 0; i < n; i++) sc[i] = sqrtf((float)E);
        for (int i = 0; i < n_rows; i++) sc[row_at[i]] = 0.0f, memcpy(mv + (size_t)row_at[i] * E, rows + (size_t)i * E, sizeof(float) * (size_t)E);
        ggml_backend_tensor_set(rsc, sc, 0, sizeof(float) * (size_t)n), ggml_backend_tensor_set(mrw, mv, 0, sizeof(float) * (size_t)E * n);
        free(sc), free(mv);
    }
    struct ggml_tensor *sym = ggml_graph_get_tensor(gf, "symmetric");
    if (sym) {
        const int half = e->n_swa / 2;
        const size_t nn = (size_t)n * n;
        float *mk = malloc(sizeof(float) * nn);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) mk[(size_t)i * n + j] = j - i < -half || j - i > half ? -INFINITY : 0.0f;
        if (sym->type == GGML_TYPE_F16) {
            ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * nn);
            for (size_t q = 0; q < nn; q++) h[q] = ggml_fp32_to_fp16(mk[q]);
            ggml_backend_tensor_set(sym, h, 0, sizeof(ggml_fp16_t) * nn);
            free(h);
        } else ggml_backend_tensor_set(sym, mk, 0, sizeof(float) * nn);
        free(mk);
    }
    struct ggml_tensor *mask = ggml_graph_get_tensor(gf, "causal");
    if (mask) {
        const size_t nn = (size_t)n * n;
        if (mask->type == GGML_TYPE_F16) {
            ggml_fp16_t *mk = malloc(sizeof(ggml_fp16_t) * nn);
            const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), never = ggml_fp32_to_fp16(-INFINITY);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) mk[(size_t)i * n + j] = j <= i ? zero : never;
            ggml_backend_tensor_set(mask, mk, 0, sizeof(ggml_fp16_t) * nn);
            free(mk);
        } else {
            float *mk = malloc(sizeof(float) * nn);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) mk[(size_t)i * n + j] = j <= i ? 0.0f : -INFINITY;
            ggml_backend_tensor_set(mask, mk, 0, sizeof(float) * nn);
            free(mk);
        }
    }
    if (ggml_backend_sched_graph_compute(e->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the pass failed"); ggml_free(c); return -1; }
    const int E = e->n_out;
    float *all = malloc(sizeof(float) * (size_t)E * n);
    ggml_backend_tensor_get(x, all, 0, sizeof(float) * (size_t)E * n);
    ggml_free(c);
    for (int d = 0; d < E; d++) out[d] = 0;
    if (e->pool == POOL_MEAN) {
        for (int i = 0; i < n; i++)
            for (int d = 0; d < E; d++) out[d] += all[(size_t)i * E + d];
        for (int d = 0; d < E; d++) out[d] /= (float)n;
    } else {
        memcpy(out, all + (size_t)(e->pool == POOL_CLS ? 0 : n - 1) * E, sizeof(float) * (size_t)E);
    }
    free(all);
    if (e->dense2) {
        const struct ggml_tensor *ws[2] = {e->dense2, e->dense3};
        float *cur = malloc(sizeof(float) * (size_t)E), *nxt = NULL;
        memcpy(cur, out, sizeof(float) * (size_t)E);
        int64_t width = E;
        for (int l = 0; l < 2 && ws[l]; l++) {
            const struct ggml_tensor *w = ws[l];
            const int64_t in = w->ne[0], o = w->ne[1];
            nxt = malloc(sizeof(float) * (size_t)o);
            for (int64_t r = 0; r < o; r++) {
                double acc = 0;
                const char *row = (const char *)w->data + (size_t)r * w->nb[1];
                for (int64_t i = 0; i < in; i++) {
                    const float wv = w->type == GGML_TYPE_F32 ? ((const float *)row)[i] : w->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *)row)[i])
                                                                                    : ggml_bf16_to_fp32(((const ggml_bf16_t *)row)[i]);
                    acc += (double)wv * cur[i];
                }
                nxt[r] = (float)acc;
            }
            if (l == 0 && e->dense2_b)
                for (int64_t r = 0; r < o; r++) nxt[r] += ((const float *)e->dense2_b->data)[r];
            free(cur), cur = nxt, width = o;
        }
        if (width == E) memcpy(out, cur, sizeof(float) * (size_t)E);
        free(cur);
    }
    double sum = 0;
    for (int d = 0; d < E; d++) sum += (double)out[d] * out[d];
    const float norm = sum > 0 ? (float)(1.0 / sqrt(sum)) : 0.0f;
    for (int d = 0; d < E; d++) out[d] *= norm;
    return 0;
}
