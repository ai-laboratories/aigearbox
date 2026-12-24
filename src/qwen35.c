#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/loader.h"
#include "model_internal.h"

static int key_int(const ag_model *m, const char *key, int *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0) { ag_say(why, len, "the model has no %s", full); return -1; }
    enum gguf_type t = gguf_get_kv_type(m->gguf, i);
    if (t == GGUF_TYPE_UINT32) *out = (int)gguf_get_val_u32(m->gguf, i);
    else if (t == GGUF_TYPE_INT32) *out = gguf_get_val_i32(m->gguf, i);
    else { ag_say(why, len, "%s is a %s, not a whole number", full, gguf_type_name(t)); return -1; }
    return 0;
}

static int key_float(const ag_model *m, const char *key, float *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_FLOAT32) { ag_say(why, len, "the model has no %s as a float", full); return -1; }
    *out = gguf_get_val_f32(m->gguf, i);
    return 0;
}

static int key_int_max(const ag_model *m, const char *key, int *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    const int64_t i = gguf_find_key(m->gguf, full);
    if (i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_ARRAY &&
        (gguf_get_arr_type(m->gguf, i) == GGUF_TYPE_INT32 || gguf_get_arr_type(m->gguf, i) == GGUF_TYPE_UINT32)) {
        int best = 0;
        for (size_t k = 0; k < gguf_get_arr_n(m->gguf, i); k++) {
            const int v = ((const int32_t *)gguf_get_arr_data(m->gguf, i))[k];
            if (v > best) best = v;
        }
        *out = best;
        return 0;
    }
    return key_int(m, key, out, why, len);
}

static int key_sections(const ag_model *m, int out[4], char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.rope.dimension_sections", m->arch);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_ARRAY || gguf_get_arr_type(m->gguf, i) != GGUF_TYPE_INT32 ||
        gguf_get_arr_n(m->gguf, i) != 4) {
        ag_say(why, len, "the model has no %s of 4 numbers", full);
        return -1;
    }
    memcpy(out, gguf_get_arr_data(m->gguf, i), 4 * sizeof(int));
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

static int loop_phys(const ag_hparams *hp, int il) {
    const int width = hp->loop_end - hp->loop_start, extra = (hp->loop_count - 1) * width;
    if (il < hp->loop_start) return il;
    if (il < hp->loop_end + extra) return hp->loop_start + (il - hp->loop_start) % width;
    return il - extra;
}

static int loop_block(const ag_hparams *hp, int il) {
    const int ph = loop_phys(hp, il);
    return ph < hp->loop_end ? ph : il;
}

static int loop_settings(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    int streams = 0;
    if (key_int(m, "loop.start", &hp->loop_start, why, len) || key_int(m, "loop.end", &hp->loop_end, why, len) ||
        key_int(m, "loop.count", &hp->loop_count, why, len) || key_int(m, "hyper_connection.start", &hp->mhc_start, why, len) ||
        key_int(m, "hyper_connection.end", &hp->mhc_end, why, len) || key_int(m, "hyper_connection.count", &streams, why, len) ||
        key_int(m, "hyper_connection.sinkhorn_iterations", &hp->mhc_iters, why, len) ||
        key_bool(m, "hyper_connection.fixed_identity", &hp->mhc_fixed, why, len))
        return -1;
    hp->mhc_pre_scale = 1.0f;
    key_float(m, "hyper_connection.pre_scale", &hp->mhc_pre_scale, NULL, 0);
    const int extra = (hp->loop_count - 1) * (hp->loop_end - hp->loop_start), n_phys = hp->n_layer - extra;
    if (hp->loop_count < 1 || hp->loop_start < 0 || hp->loop_start >= hp->loop_end || extra < 0 || hp->loop_end > n_phys) {
        ag_say(why, len, "the model's loop (layers %d to %d, %d times, %d visits) does not fit its layers", hp->loop_start, hp->loop_end,
               hp->loop_count, hp->n_layer);
        return -1;
    }
    if (streams != 2 || hp->mhc_iters < 1 || hp->mhc_iters > 20 || hp->mhc_start < 0 || hp->mhc_start >= hp->mhc_end ||
        hp->mhc_end > n_phys || !(hp->mhc_pre_scale > 0.0f) || !isfinite(hp->mhc_pre_scale) ||
        !(hp->mhc_end <= hp->loop_start || (hp->mhc_start >= hp->loop_start && hp->mhc_end <= hp->loop_end) || hp->mhc_start >= hp->loop_end) ||
        (loop_phys(hp, hp->n_layer - 1) >= hp->mhc_start && loop_phys(hp, hp->n_layer - 1) < hp->mhc_end)) {
        ag_say(why, len, "the model's mHC (%d streams over layers %d to %d, %d Sinkhorn steps) is not one AIGearbox runs", streams,
               hp->mhc_start, hp->mhc_end, hp->mhc_iters);
        return -1;
    }
    const char *st = key_str(m, "rope.scaling.type");
    const int yarn = st && !strcmp(st, "yarn");
    if (st && strcmp(st, "none") && !yarn) { ag_say(why, len, "the model's rope is scaled the %s way, which AIGearbox does not take for %s", st, m->arch); return -1; }
    float factor = 0.0f;
    key_float(m, "rope.scaling.factor", &factor, NULL, 0);
    hp->freq_scale = yarn && factor > 0.0f ? 1.0f / factor : 1.0f;
    hp->n_ctx_orig = hp->n_ctx_train;
    key_int(m, "rope.scaling.original_context_length", &hp->n_ctx_orig, NULL, 0);
    hp->yarn_ext = -1.0f;
    key_float(m, "rope.scaling.yarn_ext_factor", &hp->yarn_ext, NULL, 0);
    if (hp->yarn_ext < 0.0f) hp->yarn_ext = yarn ? 1.0f : 0.0f;
    hp->yarn_beta_fast = 32.0f, hp->yarn_beta_slow = 1.0f;
    key_float(m, "rope.scaling.yarn_beta_fast", &hp->yarn_beta_fast, NULL, 0);
    key_float(m, "rope.scaling.yarn_beta_slow", &hp->yarn_beta_slow, NULL, 0);
    float yattn = 1.0f, attn_factor = 1.0f;
    key_float(m, "rope.scaling.yarn_attn_factor", &yattn, NULL, 0);
    if (hp->yarn_ext != 0.0f) {
        const float f = 1.0f / hp->freq_scale, ms = f <= 1.0f ? 1.0f : 0.1f * logf(f) + 1.0f;
        yattn = ms / (1.0f + 0.1f * logf(f));
    }
    key_float(m, "rope.scaling.attn_factor", &attn_factor, NULL, 0);
    hp->rope_attn = yattn * attn_factor;
    return 0;
}

static int mtp_from_file(ag_model *m, char *why, size_t len);

static struct ggml_tensor *need(ag_model *m, int il, const char *name, int64_t a, int64_t b, int64_t c, char *why, size_t len) {
    char full[96];
    if (il >= 0) snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    else snprintf(full, sizeof(full), "%s", name);
    struct ggml_tensor *t = ggml_get_tensor(m->meta, full);
    if (!t) { ag_say(why, len, "the model has no tensor %s", full); return NULL; }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld, %lld] where %s needs [%lld, %lld, %lld, 1]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], m->arch, (long long)a, (long long)b, (long long)c);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b, c) do { if (!((dst) = need(m, il, name, a, b, c, why, len))) return -1; } while (0)

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    const int next = !strcmp(m->arch, "qwen3next"), loop = !strcmp(m->arch, "sensenova_loop");
    const int moe = !strcmp(m->arch, "qwen35moe") || next;
    hp->qwen3next = next;
    hp->sensenova = loop;
    memset(hp->sections, 0, sizeof(hp->sections));
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", &hp->n_head, why, len) ||
        key_int_max(m, "attention.head_count_kv", &hp->n_head_kv, why, len) || key_int(m, "attention.key_length", &hp->head_dim, why, len) ||
        key_int(m, "rope.dimension_count", &hp->n_rot, why, len) || (!next && key_sections(m, hp->sections, why, len)) ||
        key_float(m, "rope.freq_base", &hp->freq_base, why, len) || key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len) ||
        (moe && (key_int(m, "expert_count", &hp->n_expert, why, len) || key_int(m, "expert_used_count", &hp->n_expert_used, why, len) ||
                 key_int(m, "expert_feed_forward_length", &hp->n_ff_exp, why, len) ||
                 key_int(m, "expert_shared_feed_forward_length", &hp->n_ff_shexp, why, len))) ||
        (!moe && key_int(m, "feed_forward_length", &hp->n_ff, why, len)) || key_int(m, "ssm.conv_kernel", &hp->ssm_d_conv, why, len) ||
        key_int(m, "ssm.state_size", &hp->ssm_d_state, why, len) || key_int(m, "ssm.group_count", &hp->ssm_n_group, why, len) ||
        key_int(m, "ssm.time_step_rank", &hp->ssm_dt_rank, why, len) || key_int(m, "ssm.inner_size", &hp->ssm_d_inner, why, len))
        return -1;
    hp->full_attn_interval = 4;
    key_int(m, "full_attention_interval", &hp->full_attn_interval, NULL, 0);
    int nextn = 0;
    key_int(m, "nextn_predict_layers", &nextn, NULL, 0);
    if (nextn < 0 || nextn >= hp->n_layer) { ag_say(why, len, "the model's nextn_predict_layers (%d) leaves no layer to run", nextn); return -1; }
    hp->n_layer -= nextn;
    if (loop && loop_settings(m, why, len)) return -1;
    const int has_nextn = nextn == 1;
    char rk[128];
    snprintf(rk, sizeof(rk), "%s.attention.recurrent_layers", m->arch);
    const int64_t rki = gguf_find_key(m->gguf, rk);
    const int8_t *rec = NULL;
    if (rki >= 0 && gguf_get_kv_type(m->gguf, rki) == GGUF_TYPE_ARRAY && gguf_get_arr_type(m->gguf, rki) == GGUF_TYPE_BOOL &&
        gguf_get_arr_n(m->gguf, rki) >= (size_t)hp->n_layer)
        rec = gguf_get_arr_data(m->gguf, rki);

    int v_len = 0;
    if (key_int(m, "attention.value_length", &v_len, why, len)) return -1;
    if (v_len != hp->head_dim || hp->n_head % hp->n_head_kv != 0 || hp->n_rot > hp->head_dim || hp->full_attn_interval <= 0 ||
        hp->ssm_d_inner != hp->ssm_d_state * hp->ssm_dt_rank || hp->ssm_dt_rank % hp->ssm_n_group != 0 || hp->n_expert_used > hp->n_expert) {
        ag_say(why, len, "the model's settings do not fit together as %s needs (key %d, value %d, heads %d over %d, inner %d, state %d x %d)",
               m->arch, hp->head_dim, v_len, hp->n_head, hp->n_head_kv, hp->ssm_d_inner, hp->ssm_d_state, hp->ssm_dt_rank);
        return -1;
    }

    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv;
    const int64_t key_dim = (int64_t)hp->ssm_d_state * hp->ssm_n_group, value_dim = hp->ssm_d_inner, conv_dim = 2 * key_dim + value_dim;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab, 1);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab, 1);

    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        const int bl = loop ? loop_block(hp, il) : il;
        L->phys = loop ? loop_phys(hp, il) : il;
        L->recurrent = rec ? rec[il] != 0 : (il + 1) % hp->full_attn_interval != 0;
        if (loop && rec && rec[il] != rec[bl]) { ag_say(why, len, "the model's visit %d and its layer %d differ in their attention", il, bl); return -1; }
        NEED(L->attn_norm, bl, "attn_norm.weight", E, 1, 1);
        NEED(L->post_norm, bl, "post_attention_norm.weight", E, 1, 1);
        if (!L->recurrent) {
            NEED(L->wq, bl, "attn_q.weight", E, hd * nh * 2, 1);
            NEED(L->wk, bl, "attn_k.weight", E, hd * nkv, 1);
            NEED(L->wv, bl, "attn_v.weight", E, hd * nkv, 1);
            NEED(L->wo, bl, "attn_output.weight", hd * nh, E, 1);
            NEED(L->q_norm, bl, "attn_q_norm.weight", hd, 1, 1);
            NEED(L->k_norm, bl, "attn_k_norm.weight", hd, 1, 1);
        } else {
            if (next && !ggml_get_tensor(m->meta, "blk.0.attn_qkv.weight")) {
                ag_say(why, len, "this Qwen3-Next holds its older joined ssm_in, which AIGearbox does not read yet");
                return -1;
            }
            char nm[64];
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", bl);
            if (!next && ggml_get_tensor(m->meta, nm)) NEED(L->wqkvz, bl, "attn_qkv_gate.weight", E, conv_dim + value_dim, 1);
            else {
                NEED(L->wqkv, bl, "attn_qkv.weight", E, conv_dim, 1);
                NEED(L->wgate, bl, "attn_gate.weight", E, value_dim, 1);
            }
            NEED(L->conv1d, bl, "ssm_conv1d.weight", hp->ssm_d_conv, conv_dim, 1);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", bl);
            NEED(L->dt_bias, bl, ggml_get_tensor(m->meta, nm) ? "ssm_dt.bias" : "ssm_dt", hp->ssm_dt_rank, 1, 1);
            NEED(L->ssm_a, bl, "ssm_a", hp->ssm_dt_rank, 1, 1);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", bl);
            if (next) NEED(L->w_ba, bl, "ssm_ba.weight", E, 2 * hp->ssm_dt_rank, 1);
            else if (ggml_get_tensor(m->meta, nm)) NEED(L->w_ba, bl, "ssm_beta_alpha.weight", E, 2 * hp->ssm_dt_rank, 1);
            else {
                NEED(L->w_beta, bl, "ssm_beta.weight", E, hp->ssm_dt_rank, 1);
                NEED(L->w_alpha, bl, "ssm_alpha.weight", E, hp->ssm_dt_rank, 1);
            }
            NEED(L->ssm_norm, bl, "ssm_norm.weight", hp->ssm_d_state, 1, 1);
            NEED(L->ssm_out, bl, "ssm_out.weight", value_dim, E, 1);
        }
        if (loop && L->phys >= hp->mhc_start && L->phys < hp->mhc_end) {
            const int64_t n_route = hp->mhc_fixed ? 4 : 8;
            NEED(L->mhc_attn_w, bl, "hc_attn_fn.weight", 2 * E, n_route, 1);
            NEED(L->mhc_attn_b, bl, "hc_attn_fn.bias", n_route, 1, 1);
            NEED(L->mhc_ffn_w, bl, "hc_ffn_fn.weight", 2 * E, n_route, 1);
            NEED(L->mhc_ffn_b, bl, "hc_ffn_fn.bias", n_route, 1, 1);
            if (L->mhc_attn_w->type != GGML_TYPE_F32 || L->mhc_attn_b->type != GGML_TYPE_F32 || L->mhc_ffn_w->type != GGML_TYPE_F32 ||
                L->mhc_ffn_b->type != GGML_TYPE_F32) {
                ag_say(why, len, "the model's mHC routers of layer %d are not float32, as SenseNova-Loop keeps them", bl);
                return -1;
            }
        }
        if (!moe) {
            NEED(L->ffn_gate, bl, "ffn_gate.weight", E, hp->n_ff, 1);
            NEED(L->ffn_up, bl, "ffn_up.weight", E, hp->n_ff, 1);
            NEED(L->ffn_down, bl, "ffn_down.weight", hp->n_ff, E, 1);
            continue;
        }
        NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, hp->n_expert, 1);
        NEED(L->gate_exps, il, "ffn_gate_exps.weight", E, hp->n_ff_exp, hp->n_expert);
        NEED(L->up_exps, il, "ffn_up_exps.weight", E, hp->n_ff_exp, hp->n_expert);
        NEED(L->down_exps, il, "ffn_down_exps.weight", hp->n_ff_exp, E, hp->n_expert);
        NEED(L->gate_inp_shexp, il, "ffn_gate_inp_shexp.weight", E, 1, 1);
        NEED(L->gate_shexp, il, "ffn_gate_shexp.weight", E, hp->n_ff_shexp, 1);
        NEED(L->up_shexp, il, "ffn_up_shexp.weight", E, hp->n_ff_shexp, 1);
        NEED(L->down_shexp, il, "ffn_down_shexp.weight", hp->n_ff_shexp, E, 1);
    }
    if (loop && has_nextn && !getenv("AG_NO_MTP")) {
        char ew[256];
        if (mtp_from_file(m, ew, sizeof(ew)) != 0) fprintf(stderr, "aigearbox: %s's MTP layer left out: %s\n", m->arch, ew);
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    if (s->m->mtp) {
        s->k[hp->n_layer] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        s->v[hp->n_layer] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        s->hid = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, hp->n_embd, s->ubatch > 0 ? s->ubatch : AG_UBATCH);
        s->mtp_hid = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, hp->n_embd, 1);
    }
    const int64_t conv_dim = 2 * (int64_t)hp->ssm_d_state * hp->ssm_n_group + hp->ssm_d_inner;
    const int64_t dv = hp->ssm_d_inner / hp->ssm_dt_rank;
    for (int il = 0; il < hp->n_layer; il++) {
        if (s->m->layers[il].recurrent) {
            s->conv[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (hp->ssm_d_conv - 1) * conv_dim, s->n_slots);
            s->ssm[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, dv * dv * hp->ssm_dt_rank, s->n_slots);
            if (s->m->mtp && s->ssm_snap) {
                s->ssm_snap[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, dv * dv * hp->ssm_dt_rank, AG_SNAP_MOST);
                s->conv_snap[il] = ggml_new_tensor_1d(s->state_ctx, GGML_TYPE_F32, (hp->ssm_d_conv - 1 + AG_SNAP_MOST) * conv_dim);
            }
        } else {
            s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
            s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        }
    }
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *l2_norm(struct ggml_context *c, struct ggml_tensor *x, float eps) {
    const float n = (float)x->ne[0];
    return ggml_scale(c, ggml_rms_norm(c, x, eps / n), 1.0f / sqrtf(n));
}

struct ggml_tensor *ag_qwen35_attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                        struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n = p->n;
    struct ggml_tensor *qg = ggml_mul_mat(c, L->wq, x);
    struct ggml_tensor *k = ggml_mul_mat(c, L->wk, x);
    struct ggml_tensor *v = ggml_mul_mat(c, L->wv, x);
    const size_t es = ggml_element_size(qg);
    struct ggml_tensor *q = ggml_view_3d(c, qg, hd, nh, n, es * hd * 2, es * hd * 2 * nh, 0);
    q = norm(c, q, L->q_norm, hp->eps);
    k = norm(c, ggml_reshape_3d(c, k, hd, nkv, n), L->k_norm, hp->eps);
    struct ggml_tensor *gate = ggml_cont_2d(c, ggml_view_3d(c, qg, hd, nh, n, es * hd * 2, es * hd * 2 * nh, es * hd), hd * nh, n);
    v = ggml_reshape_3d(c, v, hd, nkv, n);
    int sections[4];
    memcpy(sections, hp->sections, sizeof(sections));
    if (hp->sensenova) {
        q = ggml_rope_multi(c, q, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_orig, hp->freq_base, hp->freq_scale,
                            hp->yarn_ext, hp->rope_attn, hp->yarn_beta_fast, hp->yarn_beta_slow);
        k = ggml_rope_multi(c, k, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_orig, hp->freq_base, hp->freq_scale,
                            hp->yarn_ext, hp->rope_attn, hp->yarn_beta_fast, hp->yarn_beta_slow);
    } else if (hp->qwen3next) {
        struct ggml_tensor *pos = ggml_view_1d(c, p->pos, n, 0);
        q = ggml_rope_ext(c, q, pos, NULL, hp->n_rot, GGML_ROPE_TYPE_NEOX, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(c, k, pos, NULL, hp->n_rot, GGML_ROPE_TYPE_NEOX, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    } else {
        q = ggml_rope_multi(c, q, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_multi(c, k, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    }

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
    o = ggml_reshape_2d(c, o, hd * nh, n);
    o = ggml_mul(c, o, ggml_sigmoid(c, gate));
    return ggml_mul_mat(c, L->wo, o);
}

static struct ggml_tensor *delta_net(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t n = p->n, ns = p->n_seqs, nst = p->n_seq_tokens;
    const int64_t dk = hp->ssm_d_state, hk = hp->ssm_n_group, hv = hp->ssm_dt_rank, dv = hp->ssm_d_inner / hv;
    const int64_t conv_dim = hp->ssm_d_inner + 2 * hk * dk, d_conv = hp->ssm_d_conv;

    struct ggml_tensor *qkv, *z;
    if (L->wqkvz) {
        struct ggml_tensor *qkvz = ggml_mul_mat(c, L->wqkvz, x);
        qkv = ggml_view_3d(c, qkvz, conv_dim, nst, ns, qkvz->nb[1], qkvz->nb[1] * nst, 0);
        z = ggml_view_2d(c, qkvz, hp->ssm_d_inner, n, qkvz->nb[1], ggml_row_size(qkvz->type, conv_dim));
    } else {
        qkv = ggml_reshape_3d(c, ggml_mul_mat(c, L->wqkv, x), conv_dim, nst, ns);
        z = ggml_mul_mat(c, L->wgate, x);
    }
    struct ggml_tensor *beta, *alpha;
    if (L->w_ba && !hp->qwen3next) {
        struct ggml_tensor *ba = ggml_mul_mat(c, L->w_ba, x);
        beta = ggml_sigmoid(c, ggml_view_4d(c, ba, 1, hv, nst, ns, ggml_element_size(ba), ba->nb[1], ba->nb[1] * nst, 0));
        alpha = ggml_view_3d(c, ba, hv, nst, ns, ba->nb[1], ba->nb[1] * nst, ggml_row_size(ba->type, hv));
    } else if (hp->qwen3next) {
        const int64_t r = hv / hk;
        struct ggml_tensor *ba = ggml_reshape_4d(c, ggml_mul_mat(c, L->w_ba, x), 2 * r, hk, nst, ns);
        struct ggml_tensor *b = ggml_view_4d(c, ba, r, hk, nst, ns, ba->nb[1], ba->nb[2], ba->nb[3], 0);
        struct ggml_tensor *a = ggml_view_4d(c, ba, r, hk, nst, ns, ba->nb[1], ba->nb[2], ba->nb[3], (size_t)r * ggml_element_size(ba));
        beta = ggml_reshape_4d(c, ggml_sigmoid(c, b), 1, hv, nst, ns);
        alpha = ggml_cont_3d(c, a, hv, nst, ns);
    } else {
        beta = ggml_sigmoid(c, ggml_reshape_4d(c, ggml_mul_mat(c, L->w_beta, x), 1, hv, nst, ns));
        alpha = ggml_reshape_3d(c, ggml_mul_mat(c, L->w_alpha, x), hv, nst, ns);
    }
    struct ggml_tensor *g = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, L->dt_bias)), L->ssm_a);
    g = ggml_reshape_4d(c, g, 1, hv, nst, ns);

    const int64_t W = s->conv[il]->ne[0];
    struct ggml_tensor *conv_rows = p->seq_run >= 0 ? ggml_view_2d(c, s->conv[il], W, ns, s->conv[il]->nb[1], (size_t)p->seq_run * s->conv[il]->nb[1]) : NULL;
    struct ggml_tensor *ssm_rows = p->seq_run >= 0 ? ggml_view_2d(c, s->ssm[il], s->ssm[il]->ne[0], ns, s->ssm[il]->nb[1], (size_t)p->seq_run * s->ssm[il]->nb[1]) : NULL;
    struct ggml_tensor *window = ggml_reshape_3d(c, conv_rows ? conv_rows : ggml_get_rows(c, s->conv[il], p->seq_ids), d_conv - 1, conv_dim, ns);
    struct ggml_tensor *cin = ggml_concat(c, window, ggml_transpose(c, qkv), 0);
    struct ggml_tensor *keep = ggml_view_3d(c, cin, d_conv - 1, conv_dim, ns, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, nst));
    if (conv_rows)
        ggml_build_forward_expand(gf, ggml_cpy(c, keep, conv_rows));
    else
        ggml_build_forward_expand(gf, ggml_set_rows(c, s->conv[il], ggml_reshape_2d(c, ggml_cont(c, keep), W, ns), p->seq_ids));

    struct ggml_tensor *st = ggml_reshape_4d(c, ssm_rows ? ssm_rows : ggml_get_rows(c, s->ssm[il], p->seq_ids), dv, dv, hv, ns);
    struct ggml_tensor *co = ggml_silu(c, ggml_ssm_conv(c, cin, L->conv1d));
    const size_t row = ggml_row_size(co->type, conv_dim);
    struct ggml_tensor *q = ggml_view_4d(c, co, dk, hk, nst, ns, ggml_row_size(co->type, dk), row, row * nst, 0);
    struct ggml_tensor *k = ggml_view_4d(c, co, dk, hk, nst, ns, ggml_row_size(co->type, dk), row, row * nst, ggml_row_size(co->type, dk * hk));
    struct ggml_tensor *v = ggml_view_4d(c, co, dv, hv, nst, ns, ggml_row_size(co->type, dv), row, row * nst, ggml_row_size(co->type, 2 * dk * hk));
    q = l2_norm(c, q, hp->eps);
    k = l2_norm(c, k, hp->eps);
    if (hp->qwen3next && hk != hv) {
        const int64_t r = hv / hk;
        q = ggml_reshape_4d(c, ggml_repeat_4d(c, ggml_reshape_4d(c, q, dk, 1, hk, nst * ns), dk, r, hk, nst * ns), dk, hv, nst, ns);
        k = ggml_reshape_4d(c, ggml_repeat_4d(c, ggml_reshape_4d(c, k, dk, 1, hk, nst * ns), dk, r, hk, nst * ns), dk, hv, nst, ns);
    }

    const int K = p->snap > 1 && ns == 1 && nst == p->snap && s->ssm_snap && s->ssm_snap[il] ? p->snap : 0;
    struct ggml_tensor *r;
    if (K) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        r = ggml_gated_delta_net(c, q, k, v, g, beta, st, K);
#pragma GCC diagnostic pop
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, r, dv * dv * hv * K, ggml_row_size(r->type, dv * hv * nst * ns)),
                                               ggml_view_1d(c, s->ssm_snap[il], dv * dv * hv * K, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, cin, ggml_nelements(cin), 0),
                                               ggml_view_1d(c, s->conv_snap[il], ggml_nelements(cin), 0)));
    } else {
        r = ggml_gated_delta_net_ext(c, q, k, v, g, beta, st, NULL, NULL, NULL, NULL, false);
    }
    struct ggml_tensor *out = ggml_view_4d(c, r, dv, hv, nst, ns, ggml_row_size(r->type, dv), ggml_row_size(r->type, dv * hv),
                                           ggml_row_size(r->type, dv * hv * nst), 0);
    struct ggml_tensor *next = ggml_view_4d(c, r, dv, dv, hv, ns, ggml_row_size(r->type, dv), ggml_row_size(r->type, dv * dv),
                                            ggml_row_size(r->type, dv * dv * hv), ggml_row_size(r->type, dv * hv * nst * ns));
    if (ssm_rows)
        ggml_build_forward_expand(gf, ggml_cpy(c, next, ssm_rows));
    else
        ggml_build_forward_expand(gf, ggml_set_rows(c, s->ssm[il], ggml_reshape_2d(c, next, dv * dv * hv, ns), p->seq_ids));

    struct ggml_tensor *z4 = ggml_view_4d(c, z, dv, hv, nst, ns, ggml_row_size(z->type, dv), z->nb[1], z->nb[1] * nst, 0);
    struct ggml_tensor *o = ggml_mul(c, norm(c, out, L->ssm_norm, hp->eps), ggml_silu(c, z4));
    return ggml_mul_mat(c, L->ssm_out, ggml_reshape_2d(c, o, dv * hv, n));
}

struct ggml_tensor *ag_qwen35_experts(struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, const ag_hparams *hp,
                                      struct ggml_tensor *x, int il) {
    const int64_t n = x->ne[1], ne = hp->n_expert, nu = hp->n_expert_used;
    struct ggml_tensor *probs = ggml_format_name(ggml_soft_max(c, ggml_format_name(ggml_mul_mat(c, L->gate_inp, x), "ffn_moe_logits-%d", il)), "ffn_moe_probs-%d", il);
    struct ggml_tensor *sel = ggml_argsort_top_k(c, probs, (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    struct ggml_tensor *w = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, ne, n), sel), nu, n);
    w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
    w = ggml_reshape_3d(c, w, 1, nu, n);
    ggml_build_forward_expand(gf, w);

    struct ggml_tensor *x3 = ggml_reshape_3d(c, x, x->ne[0], 1, n);
    struct ggml_tensor *up = ggml_mul_mat_id(c, L->up_exps, x3, sel);
    ggml_format_name(up, "ffn_moe_up-%d", il);
    struct ggml_tensor *gt = ggml_mul_mat_id(c, L->gate_exps, x3, sel);
    struct ggml_tensor *down = ggml_format_name(ggml_mul_mat_id(c, L->down_exps, ggml_swiglu_split(c, gt, up), sel), "ffn_moe_down-%d", il);
    struct ggml_tensor *e = ggml_format_name(ggml_mul(c, down, w), "ffn_moe_weighted-%d", il);
    ggml_build_forward_expand(gf, e);
    struct ggml_tensor *moe = ggml_view_2d(c, e, e->ne[0], n, e->nb[2], 0);
    for (int64_t i = 1; i < nu; i++)
        moe = ggml_format_name(ggml_add(c, moe, ggml_view_2d(c, e, e->ne[0], n, e->nb[2], (size_t)i * e->nb[1])), "ffn_moe_sum-%d", il);
    ggml_format_name(moe, "ffn_moe_out-%d", il);

    struct ggml_tensor *su = ggml_mul_mat(c, L->up_shexp, x);
    struct ggml_tensor *sg = ggml_mul_mat(c, L->gate_shexp, x);
    struct ggml_tensor *sh = ggml_mul_mat(c, L->down_shexp, ggml_swiglu_split(c, sg, su));
    sh = ggml_mul(c, sh, ggml_sigmoid(c, ggml_mul_mat(c, L->gate_inp_shexp, x)));
    ggml_format_name(sh, "ffn_shexp_gated-%d", il);
    return ggml_format_name(ggml_add(c, moe, sh), "ffn_out-%d", il);
}

typedef struct { struct ggml_tensor *input, *post, *mix, *coef; } mhc_route_t;

static int mhc_unfused(void) {
    static int u = -1;
    if (u < 0) u = getenv("AG_MHC_UNFUSED") != NULL;
    return u;
}

static void mhc_sinkhorn(struct ggml_context *c, struct ggml_tensor *mix[4], int iterations) {
    struct ggml_tensor *d0 = ggml_sub(c, mix[0], mix[1]), *d1 = ggml_sub(c, mix[2], mix[3]);
    struct ggml_tensor *a = ggml_sub(c, ggml_softplus(c, ggml_neg(c, d1)), ggml_softplus(c, ggml_neg(c, d0)));
    struct ggml_tensor *b = ggml_sub(c, ggml_softplus(c, d1), ggml_softplus(c, d0));
    if (iterations > 1) {
        struct ggml_tensor *hi = ggml_add(c, ggml_relu(c, a), ggml_relu(c, b));
        struct ggml_tensor *lo = ggml_neg(c, ggml_add(c, ggml_relu(c, ggml_neg(c, a)), ggml_relu(c, ggml_neg(c, b))));
        struct ggml_tensor *range = ggml_sub(c, hi, lo);
        const float log_two = logf(2.0f);
        struct ggml_tensor *power = ggml_scale_bias(c, ggml_neg(c, ggml_softplus(c, ggml_neg(c, range))), 1.0f, log_two), *sum = NULL;
        for (unsigned n = (unsigned)iterations - 1; n; n >>= 1) {
            if (n & 1)
                sum = sum ? ggml_sub(c, ggml_add(c, sum, ggml_softplus(c, ggml_sub(c, power, sum))),
                                     ggml_softplus(c, ggml_sub(c, ggml_add(c, sum, power), range)))
                          : power;
            if (n > 1)
                power = ggml_scale_bias(c, ggml_sub(c, power, ggml_softplus(c, ggml_sub(c, ggml_scale(c, power, 2.0f), range))), 1.0f, log_two);
        }
        struct ggml_tensor *shift = ggml_sub(c, ggml_softplus(c, ggml_sub(c, sum, hi)), ggml_softplus(c, ggml_add(c, sum, lo)));
        a = ggml_add(c, a, shift);
        b = ggml_add(c, b, shift);
    }
    mix[0] = ggml_sigmoid(c, a);
    mix[1] = ggml_sigmoid(c, b);
    mix[2] = ggml_sigmoid(c, ggml_neg(c, a));
    mix[3] = ggml_sigmoid(c, ggml_neg(c, b));
}

static mhc_route_t mhc_route(struct ggml_context *c, const ag_hparams *hp, struct ggml_tensor *streams, struct ggml_tensor *w,
                             struct ggml_tensor *bias) {
    const int64_t E = hp->n_embd, nt = streams->ne[2];
    struct ggml_tensor *flat = ggml_rms_norm(c, ggml_reshape_2d(c, streams, 2 * E, nt), 1e-6f);
    struct ggml_tensor *logits = ggml_mul_mat(c, w, flat);
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    logits = ggml_add(c, logits, bias);
    if (!mhc_unfused()) {
        mhc_route_t f = {0};
        f.coef = ggml_mhc_coef(c, logits, hp->mhc_iters, hp->mhc_fixed != 0, logf(2.0f));
        f.input = ggml_mhc_mix(c, streams, f.coef, NULL, hp->mhc_pre_scale, !hp->mhc_fixed);
        return f;
    }
#define ROW(i) ggml_view_2d(c, logits, 1, nt, logits->nb[1], (size_t)(i) * logits->nb[0])
    mhc_route_t r = {0};
    struct ggml_tensor *a = ggml_view_2d(c, streams, E, nt, streams->nb[2], 0);
    struct ggml_tensor *b = ggml_view_2d(c, streams, E, nt, streams->nb[2], streams->nb[1]);
    r.input = ggml_add(c, ggml_mul(c, a, ggml_sigmoid(c, ROW(0))), ggml_mul(c, b, ggml_sigmoid(c, ROW(1))));
    if (hp->mhc_pre_scale != 1.0f) r.input = ggml_scale(c, r.input, hp->mhc_pre_scale);
    r.post = ggml_scale(c, ggml_sigmoid(c, ggml_view_2d(c, logits, 2, nt, logits->nb[1], 2 * sizeof(float))), 2.0f);
    if (!hp->mhc_fixed) {
        struct ggml_tensor *mix[4] = {ROW(4), ROW(5), ROW(6), ROW(7)};
        mhc_sinkhorn(c, mix, hp->mhc_iters);
        r.mix = ggml_concat(c, ggml_concat(c, mix[0], mix[1], 0), ggml_concat(c, mix[2], mix[3], 0), 0);
    }
#undef ROW
    return r;
}

static struct ggml_tensor *mhc_merge(struct ggml_context *c, const ag_hparams *hp, struct ggml_tensor *streams, struct ggml_tensor *branch,
                                     const mhc_route_t *r) {
    if (r->coef) return ggml_mhc_mix(c, streams, r->coef, branch, 1.0f, !hp->mhc_fixed);
    const int64_t E = hp->n_embd, nt = branch->ne[1];
    struct ggml_tensor *a = ggml_view_2d(c, streams, E, nt, streams->nb[2], 0);
    struct ggml_tensor *b = ggml_view_2d(c, streams, E, nt, streams->nb[2], streams->nb[1]);
    struct ggml_tensor *na = a, *nb = b;
    if (r->mix) {
#define MIX(i) ggml_view_2d(c, r->mix, 1, nt, r->mix->nb[1], (size_t)(i) * sizeof(float))
        na = ggml_add(c, ggml_mul(c, a, MIX(0)), ggml_mul(c, b, MIX(1)));
        nb = ggml_add(c, ggml_mul(c, a, MIX(2)), ggml_mul(c, b, MIX(3)));
#undef MIX
    }
    struct ggml_tensor *pa = ggml_view_2d(c, r->post, 1, nt, r->post->nb[1], 0);
    struct ggml_tensor *pb = ggml_view_2d(c, r->post, 1, nt, r->post->nb[1], sizeof(float));
    a = ggml_add(c, na, ggml_mul(c, branch, pa));
    b = ggml_add(c, nb, ggml_mul(c, branch, pb));
    return ggml_reshape_3d(c, ggml_concat(c, a, b, 0), E, 2, nt);
}

static struct ggml_tensor *dense(struct ggml_context *c, const ag_layer *L, struct ggml_tensor *x, int il) {
    struct ggml_tensor *up = ggml_mul_mat(c, L->ffn_up, x);
    struct ggml_tensor *gt = ggml_mul_mat(c, L->ffn_gate, x);
    return ggml_format_name(ggml_mul_mat(c, L->ffn_down, ggml_swiglu_split(c, gt, up)), "ffn_out-%d", il);
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n);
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

    if (p->mtp) {
        const int64_t E = hp->n_embd;
        struct ggml_tensor *e = norm(c, ggml_get_rows(c, m->tok_embd, p->tokens), m->mtp_enorm, hp->eps);
        struct ggml_tensor *hsrc = p->mtp_chain ? ggml_view_2d(c, s->mtp_hid, E, n, s->mtp_hid->nb[1], 0)
                                                : ggml_view_2d(c, s->hid, E, n, s->hid->nb[1], (size_t)p->hid_row0 * s->hid->nb[1]);
        struct ggml_tensor *h = norm(c, hsrc, m->mtp_hnorm, hp->eps);
        struct ggml_tensor *xm = ggml_mul_mat(c, m->mtp_fc, ggml_concat(c, e, h, 0));
        const ag_layer *L = m->mtp;
        struct ggml_tensor *res = xm;
        struct ggml_tensor *cur = ag_qwen35_attention(s, c, gf, L, hp->n_layer, norm(c, xm, L->attn_norm, hp->eps), p);
        cur = ggml_add(c, ggml_get_rows(c, cur, p->out_ids), ggml_get_rows(c, res, p->out_ids));
        struct ggml_tensor *post = norm(c, cur, L->post_norm, hp->eps);
        cur = ggml_add(c, L->ffn_down ? dense(c, L, post, hp->n_layer) : ag_qwen35_experts(c, gf, L, hp, post, hp->n_layer), cur);
        struct ggml_tensor *hn = norm(c, cur, m->mtp_norm, hp->eps);
        if (s->mtp_hid)
            ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_2d(c, hn, E, 1, hn->nb[1], (size_t)(hn->ne[1] - 1) * hn->nb[1]),
                                                   ggml_view_2d(c, s->mtp_hid, E, 1, s->mtp_hid->nb[1], 0)));
        p->logits = ggml_mul_mat(c, m->output, hn);
        ggml_set_output(p->logits);
        ggml_build_forward_expand(gf, p->logits);
        return;
    }
    struct ggml_tensor *x = p->embd ? p->embd : ggml_get_rows(c, m->tok_embd, p->tokens);
    struct ggml_tensor *streams = NULL;
    static int mhc_skip = -1;
    if (mhc_skip < 0) mhc_skip = getenv("AG_MHC_SKIP") != NULL;
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        struct ggml_tensor *res = x, *in = x;
        mhc_route_t ra = {0};
        const int mhc = L->mhc_attn_w && !mhc_skip;
        if (mhc) {
            if (L->phys == hp->mhc_start) streams = ggml_reshape_3d(c, ggml_concat(c, x, x, 0), hp->n_embd, 2, x->ne[1]);
            ra = mhc_route(c, hp, streams, L->mhc_attn_w, L->mhc_attn_b);
            in = ggml_format_name(ra.input, "mhc_input-%d", il);
        }
        struct ggml_tensor *cur = ggml_format_name(norm(c, in, L->attn_norm, hp->eps), "attn_norm-%d", il);
        ggml_build_forward_expand(gf, cur);
        cur = L->recurrent ? ggml_format_name(delta_net(s, c, gf, L, il, cur, p), "linear_attn_out-%d", il)
                           : ggml_format_name(ag_qwen35_attention(s, c, gf, L, il, cur, p), "attn_output-%d", il);
        if (il == hp->n_layer - 1 && !s->hid) {
            cur = ggml_get_rows(c, cur, p->out_ids);
            res = ggml_get_rows(c, res, p->out_ids);
        }
        if (mhc) {
            streams = mhc_merge(c, hp, streams, cur, &ra);
            const mhc_route_t rf = mhc_route(c, hp, streams, L->mhc_ffn_w, L->mhc_ffn_b);
            cur = dense(c, L, ggml_format_name(norm(c, rf.input, L->post_norm, hp->eps), "attn_post_norm-%d", il), il);
            streams = mhc_merge(c, hp, streams, cur, &rf);
            struct ggml_tensor *a = ggml_view_2d(c, streams, hp->n_embd, streams->ne[2], streams->nb[2], 0);
            struct ggml_tensor *b = ggml_view_2d(c, streams, hp->n_embd, streams->ne[2], streams->nb[2], streams->nb[1]);
            x = ggml_format_name(ggml_scale(c, ggml_add(c, a, b), 0.5f), "l_out-%d", il);
            continue;
        }
        cur = ggml_format_name(ggml_add(c, cur, res), "attn_residual-%d", il);
        struct ggml_tensor *ffn_res = cur;
        struct ggml_tensor *post = ggml_format_name(norm(c, cur, L->post_norm, hp->eps), "attn_post_norm-%d", il);
        cur = L->ffn_down ? dense(c, L, post, il) : ag_qwen35_experts(c, gf, L, hp, post, il);
        x = ggml_format_name(ggml_add(c, cur, ffn_res), "l_out-%d", il);
    }
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    if (s->hid) {
        ggml_build_forward_expand(gf, ggml_cpy(c, x, ggml_view_2d(c, s->hid, hp->n_embd, n, s->hid->nb[1], 0)));
        x = ggml_get_rows(c, x, p->out_ids);
    }
    p->logits = ggml_set_name(ggml_mul_mat(c, m->output, x), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

static void values_f32(const struct ggml_tensor *t, size_t from, size_t n, float *f) {
    for (size_t k = 0; k < n; k++)
        f[k] = t->type == GGML_TYPE_BF16 ? ggml_bf16_to_fp32(((const ggml_bf16_t *)t->data)[from + k])
               : t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *)t->data)[from + k]) : ((const float *)t->data)[from + k];
}

static int mtp_from_file(ag_model *m, char *why, size_t len) {
    const ag_hparams *hp = &m->hp;
    const int mb = hp->n_layer;
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv;
    if (hp->n_expert > 0) { ag_say(why, len, "a MoE model's MTP layer kept in its own file is not read yet"); return -1; }
    struct ggml_tensor *fc, *en, *hn;
    ag_layer *L = calloc(1, sizeof(*L));
#define MTP_NEED(dst, name, a, b) do { if (!((dst) = need(m, mb, name, a, b, 1, why, len))) { free(L); return -1; } } while (0)
    MTP_NEED(fc, "nextn.eh_proj.weight", 2 * E, E);
    MTP_NEED(en, "nextn.enorm.weight", E, 1);
    MTP_NEED(hn, "nextn.hnorm.weight", E, 1);
    MTP_NEED(L->attn_norm, "attn_norm.weight", E, 1);
    MTP_NEED(L->post_norm, "post_attention_norm.weight", E, 1);
    MTP_NEED(L->wq, "attn_q.weight", E, hd * nh * 2);
    MTP_NEED(L->wk, "attn_k.weight", E, hd * nkv);
    MTP_NEED(L->wv, "attn_v.weight", E, hd * nkv);
    MTP_NEED(L->wo, "attn_output.weight", hd * nh, E);
    MTP_NEED(L->q_norm, "attn_q_norm.weight", hd, 1);
    MTP_NEED(L->k_norm, "attn_k_norm.weight", hd, 1);
    MTP_NEED(L->ffn_gate, "ffn_gate.weight", E, hp->n_ff);
    MTP_NEED(L->ffn_up, "ffn_up.weight", E, hp->n_ff);
    MTP_NEED(L->ffn_down, "ffn_down.weight", hp->n_ff, E);
#undef MTP_NEED
    char nm[64];
    snprintf(nm, sizeof(nm), "blk.%d.nextn.shared_head_norm.weight", mb);
    struct ggml_tensor *head = ggml_get_tensor(m->meta, nm);
    m->mtp_fc = fc, m->mtp_enorm = en, m->mtp_hnorm = hn, m->mtp_norm = head ? head : m->output_norm;
    m->mtp = L;
    return 0;
}

int ag_qwen35_mtp_load(ag_model *m, const char *path, char *why, size_t len) {
    if (!path || !*path) return mtp_from_file(m, why, len);
    const ag_hparams *hp = &m->hp;
    const int moe = hp->n_expert > 0;
    ag_tensors tt;
    if (ag_load_safetensors(path, &tt, why, len) != 0) return -1;
    static const struct { const char *name; int kind; } A[] = {
        {"mtp.fc.weight", 0}, {"mtp.pre_fc_norm_embedding.weight", 1}, {"mtp.pre_fc_norm_hidden.weight", 1}, {"mtp.norm.weight", 1},
        {"mtp.layers.0.input_layernorm.weight", 1}, {"mtp.layers.0.post_attention_layernorm.weight", 1}, {"mtp.layers.0.self_attn.q_proj.weight", 0},
        {"mtp.layers.0.self_attn.k_proj.weight", 0}, {"mtp.layers.0.self_attn.v_proj.weight", 0}, {"mtp.layers.0.self_attn.o_proj.weight", 0},
        {"mtp.layers.0.self_attn.q_norm.weight", 1}, {"mtp.layers.0.self_attn.k_norm.weight", 1}},
        D[] = {{"mtp.layers.0.mlp.gate_proj.weight", 0}, {"mtp.layers.0.mlp.up_proj.weight", 0}, {"mtp.layers.0.mlp.down_proj.weight", 0}},
        X[] = {{"mtp.layers.0.mlp.gate.weight", 0}, {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", 0},
               {"mtp.layers.0.mlp.shared_expert.up_proj.weight", 0}, {"mtp.layers.0.mlp.shared_expert.down_proj.weight", 0},
               {"mtp.layers.0.mlp.shared_expert_gate.weight", 0}, {"mtp.layers.0.mlp.experts.gate_proj.weight", 2},
               {"mtp.layers.0.mlp.experts.up_proj.weight", 2}, {"mtp.layers.0.mlp.experts.down_proj.weight", 2}};
    enum { NA = sizeof(A) / sizeof(*A), NMAX = NA + sizeof(X) / sizeof(*X) };
    const char *name[NMAX];
    int kind[NMAX], nw = 0;
    for (int i = 0; i < NA; i++) name[nw] = A[i].name, kind[nw++] = A[i].kind;
    if (moe)
        for (size_t i = 0; i < sizeof(X) / sizeof(*X); i++) name[nw] = X[i].name, kind[nw++] = X[i].kind;
    else
        for (size_t i = 0; i < sizeof(D) / sizeof(*D); i++) name[nw] = D[i].name, kind[nw++] = D[i].kind;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (NMAX + 2), NULL, true};
    m->mtp_ctx = ggml_init(ip);
    struct ggml_tensor *src[NMAX], *dst[NMAX];
    for (int i = 0; i < nw; i++) {
        src[i] = ag_tensor(&tt, name[i]);
        if (!src[i]) { ag_say(why, len, "%s has no %s", path, name[i]); ag_tensors_free(&tt); return -1; }
        dst[i] = kind[i] == 1   ? ggml_new_tensor_1d(m->mtp_ctx, GGML_TYPE_F32, src[i]->ne[0])
                 : kind[i] == 2 ? ggml_new_tensor_3d(m->mtp_ctx, GGML_TYPE_Q8_0, src[i]->ne[0], src[i]->ne[1], src[i]->ne[2])
                                : ggml_new_tensor_2d(m->mtp_ctx, src[i]->type, src[i]->ne[0], src[i]->ne[1]);
    }
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv;
    if (dst[0]->ne[0] != 2 * E || dst[0]->ne[1] != E || dst[6]->ne[1] != hd * nh * 2 || dst[7]->ne[1] != hd * nkv || dst[10]->ne[0] != hd ||
        (moe && (dst[12]->ne[0] != E || dst[12]->ne[1] != hp->n_expert || dst[13]->ne[1] != hp->n_ff_shexp || dst[17]->ne[0] != E ||
                 dst[17]->ne[1] != hp->n_ff_exp || dst[17]->ne[2] != hp->n_expert || dst[19]->ne[0] != hp->n_ff_exp || dst[19]->ne[1] != E ||
                 dst[19]->ne[2] != hp->n_expert))) {
        ag_say(why, len, "%s's MTP layer does not fit this model (fc %lld x %lld, q %lld)", path, (long long)dst[0]->ne[0], (long long)dst[0]->ne[1],
               (long long)dst[6]->ne[1]);
        ag_tensors_free(&tt);
        return -1;
    }
    ggml_backend_buffer_type_t bt[2] = {ggml_backend_get_default_buffer_type(m->card), m->card_dev ? ggml_backend_dev_host_buffer_type(m->card_dev) : NULL};
    if (!bt[1]) bt[1] = ggml_backend_cpu_buffer_type();
    size_t need[2] = {ggml_backend_buft_get_alignment(bt[0]), ggml_backend_buft_get_alignment(bt[1])};
    for (int i = 0; i < nw; i++) {
        const int b = kind[i] == 2;
        need[b] += GGML_PAD(ggml_backend_buft_get_alloc_size(bt[b], dst[i]), ggml_backend_buft_get_alignment(bt[b]));
    }
    m->mtp_buf = ggml_backend_buft_alloc_buffer(bt[0], need[0]);
    if (!m->mtp_buf) { ag_say(why, len, "the card has no room for the MTP layer"); ag_tensors_free(&tt); return -1; }
    ggml_backend_buffer_set_usage(m->mtp_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    struct ggml_tallocr ta[2];
    ta[0] = ggml_tallocr_new(m->mtp_buf);
    if (moe) {
        m->mtp_mem_buf = ggml_backend_buft_alloc_buffer(bt[1], need[1]);
        if (!m->mtp_mem_buf) { ag_say(why, len, "the machine's memory refused %.2f GiB for the MTP layer's experts", need[1] / 1073741824.0); ag_tensors_free(&tt); return -1; }
        ggml_backend_buffer_set_usage(m->mtp_mem_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ta[1] = ggml_tallocr_new(m->mtp_mem_buf);
    }
    for (int i = 0; i < nw; i++)
        if (ggml_tallocr_alloc(&ta[kind[i] == 2], dst[i]) != GGML_STATUS_SUCCESS) {
            ag_say(why, len, "the MTP layer's %s found no room in its buffer", name[i]);
            ag_tensors_free(&tt);
            return -1;
        }
    float *f = NULL;
    void *q = NULL;
    for (int i = 0; i < nw; i++) {
        if (kind[i] == 0) { ggml_backend_tensor_set(dst[i], src[i]->data, 0, ggml_nbytes(src[i])); continue; }
        if (kind[i] == 1) {
            const int64_t ne = src[i]->ne[0];
            f = realloc(f, sizeof(float) * (size_t)ne);
            values_f32(src[i], 0, (size_t)ne, f);
            for (int64_t k = 0; k < ne; k++) f[k] += 1.0f;
            ggml_backend_tensor_set(dst[i], f, 0, sizeof(float) * (size_t)ne);
            continue;
        }
        const int64_t ne0 = src[i]->ne[0], ne1 = src[i]->ne[1], n_e = src[i]->ne[2];
        const size_t per = (size_t)ne0 * (size_t)ne1, qbytes = ggml_row_size(GGML_TYPE_Q8_0, ne0) * (size_t)ne1;
        f = realloc(f, sizeof(float) * per);
        q = realloc(q, qbytes);
        for (int64_t e = 0; e < n_e; e++) {
            values_f32(src[i], (size_t)e * per, per, f);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f, q, 0, ne1, ne0, NULL);
            ggml_backend_tensor_set(dst[i], q, (size_t)e * qbytes, qbytes);
        }
    }
    free(f), free(q);
    ag_tensors_free(&tt);
    m->mtp_fc = dst[0], m->mtp_enorm = dst[1], m->mtp_hnorm = dst[2], m->mtp_norm = dst[3];
    ag_layer *L = m->mtp = calloc(1, sizeof(*m->mtp));
    L->attn_norm = dst[4], L->post_norm = dst[5], L->wq = dst[6], L->wk = dst[7], L->wv = dst[8], L->wo = dst[9];
    L->q_norm = dst[10], L->k_norm = dst[11];
    if (moe)
        L->gate_inp = dst[12], L->gate_shexp = dst[13], L->up_shexp = dst[14], L->down_shexp = dst[15], L->gate_inp_shexp = dst[16],
        L->gate_exps = dst[17], L->up_exps = dst[18], L->down_exps = dst[19];
    else
        L->ffn_gate = dst[12], L->ffn_up = dst[13], L->ffn_down = dst[14];
    return 0;
}

const ag_family ag_family_qwen35moe = {"qwen35moe", bind, state, graph, NULL, NULL, 0, NULL, NULL};
const ag_family ag_family_qwen35 = {"qwen35", bind, state, graph, NULL, NULL, 0, NULL, NULL};
const ag_family ag_family_clef = {"clef", bind, state, graph, NULL, NULL, 0, NULL, NULL};
const ag_family ag_family_qwen3next = {"qwen3next", bind, state, graph, NULL, NULL, 0, NULL, NULL};
const ag_family ag_family_sensenova_loop = {"sensenova_loop", bind, state, graph, NULL, NULL, 0, NULL, NULL};
