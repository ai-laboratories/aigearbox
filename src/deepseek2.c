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
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld] where deepseek2 needs [%lld, %lld, %lld]", full, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)a, (long long)b, (long long)c);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b, c) do { if (!((dst) = tensor(m, il, name, a, b, c, 1, why, len))) return -1; } while (0)
#define MAYBE(dst, il, name, a, b, c) do { why[0] = 0; (dst) = tensor(m, il, name, a, b, c, 0, why, len); if (!(dst) && why[0]) return -1; } while (0)

static float mscale_of(float s, float ms) { return s <= 1.0f ? 1.0f : 0.1f * ms * logf(s) + 1.0f; }

static int bind_ocr(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    why[0] = 0;
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", &hp->n_head, why, len) ||
        key_int(m, "expert_count", &hp->n_expert, why, len) || key_int(m, "expert_used_count", &hp->n_expert_used, why, len))
        return -1;
    hp->n_head_kv = hp->n_head;
    key_int(m, "attention.head_count_kv", &hp->n_head_kv, NULL, 0);
    hp->n_ff = 0, hp->n_dense_lead = 0, hp->n_lora_q = 0, hp->n_lora_kv = 0, hp->mla = 0;
    key_int(m, "feed_forward_length", &hp->n_ff, NULL, 0);
    key_int(m, "leading_dense_block_count", &hp->n_dense_lead, NULL, 0);
    hp->eps = 1e-6f;
    key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps);
    if (hp->n_head <= 0 || hp->n_embd % hp->n_head || hp->n_head_kv != hp->n_head || hp->n_dense_lead >= hp->n_layer) {
        ag_say(why, len, "the model's settings do not fit together as DeepSeek-OCR needs (%d heads, %d key heads)", hp->n_head, hp->n_head_kv);
        return -1;
    }
    const int hd = hp->n_embd / hp->n_head;
    hp->hk_mla = hp->hv_mla = hp->head_dim = hp->n_rot = hd;
    char nm[64];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", hp->n_dense_lead);
    const struct ggml_tensor *ge = ggml_get_tensor(m->meta, nm);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", hp->n_dense_lead);
    const struct ggml_tensor *gs = ggml_get_tensor(m->meta, nm);
    hp->n_ff_exp = ge ? (int)ge->ne[1] : 0, hp->n_expert_shared = 0;
    key_int(m, "expert_feed_forward_length", &hp->n_ff_exp, NULL, 0);
    if (key_int(m, "expert_shared_count", &hp->n_expert_shared, NULL, 0) && gs && hp->n_ff_exp > 0) hp->n_expert_shared = (int)(gs->ne[1] / hp->n_ff_exp);
    hp->n_expert_groups = hp->n_group_used = 0;
    hp->expert_scale = 0.0f;
    key_float(m, "expert_weights_scale", &hp->expert_scale);
    const int64_t kn = find_key(m, "expert_weights_norm");
    hp->expert_norm = kn >= 0 && gguf_get_kv_type(m->gguf, kn) == GGUF_TYPE_BOOL && gguf_get_val_bool(m->gguf, kn);
    int gating = 0;
    key_int(m, "expert_gating_func", &gating, NULL, 0);
    if (gating != 0 && gating != 1 && gating != 2) { ag_say(why, len, "this DeepSeek-OCR gates its experts the way %d", gating); return -1; }
    hp->expert_sigmoid = gating == 2;
    hp->rope_mode = GGML_ROPE_TYPE_NEOX, hp->freq_base = 10000.0f;
    key_float(m, "rope.freq_base", &hp->freq_base);
    hp->freq_scale = 1.0f, hp->n_ctx_orig = 0, hp->yarn_ext = 0.0f, hp->rope_attn = 1.0f, hp->yarn_beta_fast = 0.0f, hp->yarn_beta_slow = 0.0f;
    hp->yarn_log_mul = 0.0f;
    hp->kq_scale = 1.0f / sqrtf((float)hd);
    if (hp->n_expert_used > hp->n_expert || hp->n_expert_used > 64 || hp->n_expert_used <= 0 || hp->n_ff_exp <= 0 || hp->n_expert_shared <= 0) {
        ag_say(why, len, "the model's experts do not fit together as DeepSeek-OCR needs (%d of %d, %d wide, %d shared)", hp->n_expert_used, hp->n_expert,
               hp->n_ff_exp, hp->n_expert_shared);
        return -1;
    }
    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, F = hp->n_ff_exp, X = hp->n_expert, SH = (int64_t)hp->n_ff_exp * hp->n_expert_shared;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab, 1);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab, 1);
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->hd = hd, L->kv_src = il;
        NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
        NEED(L->wq, il, "attn_q.weight", E, E, 1);
        NEED(L->wk, il, "attn_k.weight", E, E, 1);
        NEED(L->wv, il, "attn_v.weight", E, E, 1);
        NEED(L->wo, il, "attn_output.weight", E, E, 1);
        NEED(L->ffn_norm, il, "ffn_norm.weight", E, 1, 1);
        if (il < hp->n_dense_lead) {
            NEED(L->ffn_gate, il, "ffn_gate.weight", E, hp->n_ff, 1);
            NEED(L->ffn_up, il, "ffn_up.weight", E, hp->n_ff, 1);
            NEED(L->ffn_down, il, "ffn_down.weight", hp->n_ff, E, 1);
            continue;
        }
        NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, X, 1);
        MAYBE(L->exp_probs_b, il, "exp_probs_b.bias", X, 1, 1);
        NEED(L->gate_exps, il, "ffn_gate_exps.weight", E, F, X);
        NEED(L->up_exps, il, "ffn_up_exps.weight", E, F, X);
        NEED(L->down_exps, il, "ffn_down_exps.weight", F, E, X);
        NEED(L->gate_shexp, il, "ffn_gate_shexp.weight", E, SH, 1);
        NEED(L->up_shexp, il, "ffn_up_shexp.weight", E, SH, 1);
        NEED(L->down_shexp, il, "ffn_down_shexp.weight", SH, E, 1);
    }
    return 0;
}

static int bind(ag_model *m, char *why, size_t len) {
    if (!strcmp(m->arch, "deepseekocr") || !strcmp(m->arch, "deepseek2-ocr")) return bind_ocr(m, why, len);
    ag_hparams *hp = &m->hp;
    why[0] = 0;
    int hk = 0, hv = 0, groups = 0, gating = 0;
    hp->rope_mode = 0;
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", &hp->n_head, why, len) ||
        key_int(m, "attention.kv_lora_rank", &hp->n_lora_kv, why, len) || key_int(m, "rope.dimension_count", &hp->n_rot, why, len) ||
        key_int(m, "expert_count", &hp->n_expert, why, len) || key_int(m, "expert_used_count", &hp->n_expert_used, why, len) ||
        key_int(m, "expert_feed_forward_length", &hp->n_ff_exp, why, len) || key_int(m, "expert_shared_count", &hp->n_expert_shared, why, len))
        return -1;
    hp->n_head_kv = hp->n_head;
    key_int(m, "attention.head_count_kv", &hp->n_head_kv, NULL, 0);
    hp->n_ff = 0;
    key_int(m, "feed_forward_length", &hp->n_ff, NULL, 0);
    hp->n_lora_q = 0;
    key_int(m, "attention.q_lora_rank", &hp->n_lora_q, NULL, 0);
    hp->n_dense_lead = 0;
    key_int(m, "leading_dense_block_count", &hp->n_dense_lead, NULL, 0);
    hp->eps = 1e-6f;
    key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps);
    const int has_k_mla = key_int(m, "attention.key_length_mla", &hk, NULL, 0) == 0, has_v_mla = key_int(m, "attention.value_length_mla", &hv, NULL, 0) == 0;
    hp->mla = has_k_mla && has_v_mla && ggml_get_tensor(m->meta, "blk.0.attn_k_b.weight") != NULL;
    if (!hp->mla) {
        hk = hp->n_embd / hp->n_head, hv = hk;
        key_int(m, "attention.key_length", &hk, NULL, 0);
        key_int(m, "attention.value_length", &hv, NULL, 0);
    }
    if (hp->mla) {
        const struct ggml_tensor *kb = ggml_get_tensor(m->meta, "blk.0.attn_k_b.weight"), *vb = ggml_get_tensor(m->meta, "blk.0.attn_v_b.weight");
        if (kb && vb) hk = (int)kb->ne[0] + hp->n_rot, hv = (int)vb->ne[1];
    }
    hp->hk_mla = hk, hp->hv_mla = hv, hp->head_dim = hk;
    key_int(m, "expert_group_count", &groups, NULL, 0);
    hp->n_expert_groups = hp->n_group_used = 0;
    if (groups > 1) {
        int used = 0;
        if (key_int(m, "expert_group_used_count", &used, why, len)) return -1;
        hp->n_expert_groups = groups, hp->n_group_used = used;
    }
    float temp = 0.0f;
    if (key_float(m, "attention.temperature_scale", &temp) == 0 && temp != 0.0f) {
        ag_say(why, len, "this DeepSeek scales its attention by place, which AIGearbox does not run for it yet");
        return -1;
    }
    hp->expert_scale = 0.0f;
    key_float(m, "expert_weights_scale", &hp->expert_scale);
    const int64_t kn = find_key(m, "expert_weights_norm");
    hp->expert_norm = kn >= 0 && gguf_get_kv_type(m->gguf, kn) == GGUF_TYPE_BOOL && gguf_get_val_bool(m->gguf, kn);
    key_int(m, "expert_gating_func", &gating, NULL, 0);
    if (gating == 0) {
        const struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
        gating = emb && emb->ne[1] == 154880 && (hp->n_layer == 47 || hp->n_layer == 48) ? 2 : 1;
    }
    if (gating != 1 && gating != 2) {
        ag_say(why, len, "this DeepSeek gates its experts the way %d, which AIGearbox does not run yet", gating);
        return -1;
    }
    hp->expert_sigmoid = gating == 2;
    hp->freq_base = 10000.0f;
    key_float(m, "rope.freq_base", &hp->freq_base);
    const int64_t ks = find_key(m, "rope.scaling.type");
    const char *st = ks >= 0 && gguf_get_kv_type(m->gguf, ks) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, ks) : "linear";
    if (strcmp(st, "yarn") && strcmp(st, "linear") && strcmp(st, "none")) {
        ag_say(why, len, "the model's rope is stretched the %s way, which AIGearbox does not take for DeepSeek 2", st);
        return -1;
    }
    float factor = 0.0f;
    key_float(m, "rope.scaling.factor", &factor);
    hp->freq_scale = !strcmp(st, "none") || factor == 0.0f ? 1.0f : 1.0f / factor;
    hp->n_ctx_orig = hp->n_ctx_train;
    key_int(m, "rope.scaling.original_context_length", &hp->n_ctx_orig, NULL, 0);
    hp->yarn_ext = -1.0f;
    key_float(m, "rope.scaling.yarn_ext_factor", &hp->yarn_ext);
    if (hp->yarn_ext < 0.0f) hp->yarn_ext = !strcmp(st, "yarn") ? 1.0f : 0.0f;
    hp->yarn_beta_fast = 32.0f, hp->yarn_beta_slow = 1.0f;
    key_float(m, "rope.scaling.yarn_beta_fast", &hp->yarn_beta_fast);
    key_float(m, "rope.scaling.yarn_beta_slow", &hp->yarn_beta_slow);
    hp->yarn_log_mul = 0.0f;
    if (key_float(m, "rope.scaling.yarn_log_multiplier", &hp->yarn_log_mul) == 0) hp->yarn_log_mul /= 0.1f;
    float yattn = 1.0f, attn_factor = 1.0f;
    key_float(m, "rope.scaling.yarn_attn_factor", &yattn);
    if (hp->yarn_ext != 0.0f) {
        const float f = 1.0f / hp->freq_scale;
        if (hp->yarn_log_mul != 0.0f) {
            const float mall = hp->yarn_log_mul, ms = mall != 1.0f ? mall : 1.0f;
            yattn = mscale_of(f, ms) / mscale_of(f, mall);
        } else yattn = mscale_of(f, 1.0f);
        yattn *= 1.0f / (1.0f + 0.1f * logf(f));
    }
    key_float(m, "rope.scaling.attn_factor", &attn_factor);
    hp->rope_attn = yattn * attn_factor;
    const float attn_org = hp->rope_attn * (1.0f + 0.1f * logf(1.0f / hp->freq_scale));
    const float msc = attn_org * (1.0f + 0.1f * hp->yarn_log_mul * logf(1.0f / hp->freq_scale));
    hp->kq_scale = msc * msc / sqrtf((float)hk);
    const int nope = hk - hp->n_rot;
    if (nope < 1 || hp->n_expert_used > hp->n_expert || hp->n_expert_used > 64 || hp->n_expert_used <= 0) {
        ag_say(why, len, "the model's settings do not fit together as DeepSeek 2 needs (key %d, rope %d, experts %d of %d)", hk, hp->n_rot,
               hp->n_expert_used, hp->n_expert);
        return -1;
    }
    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, nh = hp->n_head, R = hp->n_rot, KV = hp->n_lora_kv, QL = hp->n_lora_q, F = hp->n_ff_exp, X = hp->n_expert;
    const int64_t SH = (int64_t)hp->n_ff_exp * hp->n_expert_shared;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab, 1);
    NEED(m->output_norm, -1, "output_norm.weight", E, 1, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab, 1);
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->hd = hk, L->kv_src = il;
        NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
        if (QL > 0) {
            NEED(L->q_a_norm, il, "attn_q_a_norm.weight", QL, 1, 1);
            NEED(L->wq_a, il, "attn_q_a.weight", E, QL, 1);
            NEED(L->wq_b, il, "attn_q_b.weight", QL, nh * hk, 1);
        } else NEED(L->wq, il, "attn_q.weight", E, nh * hk, 1);
        NEED(L->kv_a_norm, il, "attn_kv_a_norm.weight", KV, 1, 1);
        NEED(L->wkv_a_mqa, il, "attn_kv_a_mqa.weight", E, KV + R, 1);
        if (hp->mla) {
            NEED(L->wk_b, il, "attn_k_b.weight", nope, KV, nh);
            NEED(L->wv_b, il, "attn_v_b.weight", KV, hv, nh);
        } else NEED(L->wkv_b, il, "attn_kv_b.weight", KV, nh * (nope + hv), 1);
        NEED(L->wo, il, "attn_output.weight", nh * hv, E, 1);
        NEED(L->ffn_norm, il, "ffn_norm.weight", E, 1, 1);
        if (il < hp->n_dense_lead) {
            NEED(L->ffn_gate, il, "ffn_gate.weight", E, hp->n_ff, 1);
            NEED(L->ffn_up, il, "ffn_up.weight", E, hp->n_ff, 1);
            NEED(L->ffn_down, il, "ffn_down.weight", hp->n_ff, E, 1);
            continue;
        }
        if (ggml_get_tensor(m->meta, "blk.0.ffn_gate_up_exps.weight") || !ggml_get_tensor(m->meta, "blk.1.ffn_gate_exps.weight")) {
            if (ggml_get_tensor(m->meta, "blk.0.ffn_gate_up_exps.weight")) {
                ag_say(why, len, "this DeepSeek holds its experts' gate and up as one weight, which AIGearbox does not read yet");
                return -1;
            }
        }
        NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, X, 1);
        MAYBE(L->exp_probs_b, il, "exp_probs_b.bias", X, 1, 1);
        NEED(L->gate_exps, il, "ffn_gate_exps.weight", E, F, X);
        NEED(L->up_exps, il, "ffn_up_exps.weight", E, F, X);
        NEED(L->down_exps, il, "ffn_down_exps.weight", F, E, X);
        NEED(L->gate_shexp, il, "ffn_gate_shexp.weight", E, SH, 1);
        NEED(L->up_shexp, il, "ffn_up_shexp.weight", E, SH, 1);
        NEED(L->down_shexp, il, "ffn_down_shexp.weight", SH, E, 1);
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    for (int il = 0; il < hp->n_layer; il++) {
        if (hp->mla) {
            const enum ggml_type t = ag_kv_type(s, hp->n_lora_kv) == GGML_TYPE_F16 ? GGML_TYPE_F16 : ag_kv_type(s, hp->n_rot);
            s->k[il] = ggml_new_tensor_2d(s->state_ctx, t, (int64_t)hp->n_lora_kv + hp->n_rot, s->n_cells);
            s->v[il] = ggml_view_2d(s->state_ctx, s->k[il], hp->n_lora_kv, s->n_cells, s->k[il]->nb[1], 0);
        } else {
            const enum ggml_type t = hp->hk_mla != hp->hv_mla ? GGML_TYPE_F16
                                   : ag_kv_type(s, hp->hk_mla) == GGML_TYPE_F16 ? GGML_TYPE_F16 : ag_kv_type(s, hp->hv_mla);
            s->k[il] = ggml_new_tensor_2d(s->state_ctx, t, (int64_t)hp->hk_mla * hp->n_head, s->n_cells);
            s->v[il] = ggml_new_tensor_2d(s->state_ctx, t, (int64_t)hp->hv_mla * hp->n_head, s->n_cells);
        }
    }
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *rope(const ag_hparams *hp, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos) {
    return ggml_rope_ext(c, x, pos, NULL, hp->n_rot, hp->rope_mode, hp->n_ctx_orig, hp->freq_base, hp->freq_scale, hp->yarn_ext, hp->rope_attn,
                         hp->yarn_beta_fast, hp->yarn_beta_slow);
}

static struct ggml_tensor *attend(ag_session *s, struct ggml_context *c, const ag_pass *p, int il, struct ggml_tensor *q, int64_t D,
                                  int64_t Dv, int64_t nkv, struct ggml_tensor *v_b) {
    const ag_hparams *hp = &s->m->hp;
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    const int off = p->kv_off;
    const int64_t n_kv = off >= 0 ? p->n_kv_rows : p->n_kv, nh = q->ne[1], ns = p->n_seqs, nst = p->n_seq_tokens;
    struct ggml_tensor *K = ggml_view_3d(c, kc, D, nkv, n_kv, ggml_row_size(kc->type, D), kc->nb[1], off >= 0 ? (size_t)off * kc->nb[1] : 0);
    struct ggml_tensor *V = hp->mla ? ggml_view_3d(c, kc, Dv, nkv, n_kv, K->nb[1], K->nb[2], off >= 0 ? (size_t)off * kc->nb[1] : 0)
                                    : ggml_view_3d(c, vc, Dv, nkv, n_kv, ggml_row_size(vc->type, Dv), vc->nb[1], off >= 0 ? (size_t)off * vc->nb[1] : 0);
    struct ggml_tensor *qs = ggml_view_4d(c, q, D, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *qp = ggml_permute(c, qs, 0, 2, 1, 3), *kp = ggml_permute(c, K, 0, 2, 1, 3), *vp = ggml_permute(c, V, 0, 2, 1, 3);
    struct ggml_tensor *o = off >= 0 ? ggml_flash_attn_ext(c, qp, kp, vp, p->mask, hp->kq_scale, 0.0f, 0.0f)
                                     : ggml_flash_attn_ext_rows(c, qp, kp, vp, p->mask, p->kv_rows, hp->kq_scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    if (off >= 0 && s->m->card && !ggml_backend_supports_op(s->m->card, o)) {
        struct ggml_tensor *kq = ggml_mul_mat(c, kp, qp);
        ggml_prec_set_acc(kq, GGML_PREC_BF16);
        kq = ggml_soft_max_ext(c, kq, p->mask, hp->kq_scale, 0.0f);
        struct ggml_tensor *kqv = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, vp)), kq);
        if (v_b) kqv = ggml_mul_mat(c, v_b, kqv);
        o = ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), kqv->ne[0] * kqv->ne[2], kqv->ne[1] * kqv->ne[3]);
        return ggml_format_name(o, "kqv_out-%d", il);
    }
    if (v_b) {
        o = ggml_permute(c, o, 0, 2, 1, 3);
        o = ggml_mul_mat(c, v_b, o);
        o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    }
    return ggml_format_name(ggml_reshape_2d(c, o, o->ne[0] * o->ne[1], o->ne[2] * o->ne[3]), "kqv_out-%d", il);
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t n = p->n, nh = hp->n_head, hk = hp->hk_mla, hv = hp->hv_mla, R = hp->n_rot, KV = hp->n_lora_kv, nope = hk - R;
    if (L->wk) {
        struct ggml_tensor *Q = rope(hp, c, ggml_reshape_3d(c, ggml_mul_mat(c, L->wq, x), hk, nh, n), p->pos);
        struct ggml_tensor *Kc = rope(hp, c, ggml_reshape_3d(c, ggml_mul_mat(c, L->wk, x), hk, nh, n), p->pos);
        struct ggml_tensor *Vc = ggml_reshape_3d(c, ggml_mul_mat(c, L->wv, x), hv, nh, n);
        ggml_format_name(Q, "Qcur-%d", il), ggml_format_name(Kc, "Kcur-%d", il);
        ggml_build_forward_expand(gf, Q);
        ggml_build_forward_expand(gf, Vc);
        ggml_build_forward_expand(gf, Kc);
        ggml_build_forward_expand(gf, ggml_set_rows(c, s->k[il], ggml_reshape_2d(c, Kc, hk * nh, n), p->kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(c, s->v[il], ggml_reshape_2d(c, Vc, hv * nh, n), p->kv_idxs));
        return ggml_mul_mat(c, L->wo, attend(s, c, p, il, Q, hk, hv, nh, NULL));
    }
    struct ggml_tensor *q = L->wq ? ggml_mul_mat(c, L->wq, x) : ggml_mul_mat(c, L->wq_b, norm(c, ggml_mul_mat(c, L->wq_a, x), L->q_a_norm, hp->eps));
    q = ggml_reshape_3d(c, q, hk, nh, n);
    struct ggml_tensor *kv_pe = ggml_mul_mat(c, L->wkv_a_mqa, x);
    const size_t row = ggml_row_size(kv_pe->type, KV + R);
    struct ggml_tensor *kv_cmpr = ggml_view_2d(c, kv_pe, KV, n, row, 0);
    struct ggml_tensor *k_pe = ggml_view_3d(c, kv_pe, R, 1, n, row, row, ggml_row_size(kv_pe->type, KV));
    k_pe = ggml_format_name(rope(hp, c, k_pe, p->pos), "k_pe-%d", il);
    kv_cmpr = ggml_format_name(norm(c, kv_cmpr, L->kv_a_norm, hp->eps), "kv_cmpr-%d", il);
    struct ggml_tensor *Q, *Kc, *Vc;
    if (hp->mla) {
        struct ggml_tensor *q_nope = ggml_view_3d(c, q, nope, nh, n, q->nb[1], q->nb[2], 0);
        struct ggml_tensor *q_pe = ggml_view_3d(c, q, R, nh, n, q->nb[1], q->nb[2], ggml_row_size(q->type, nope));
        q_pe = rope(hp, c, q_pe, p->pos);
        q_nope = ggml_permute(c, q_nope, 0, 2, 1, 3);
        struct ggml_tensor *q_abs = ggml_permute(c, ggml_mul_mat(c, L->wk_b, q_nope), 0, 2, 1, 3);
        Q = ggml_concat(c, q_abs, q_pe, 0);
        kv_cmpr = ggml_reshape_3d(c, kv_cmpr, KV, 1, n);
        Kc = ggml_concat(c, kv_cmpr, k_pe, 0);
        Vc = kv_cmpr;
    } else {
        struct ggml_tensor *kv = ggml_format_name(ggml_mul_mat(c, L->wkv_b, kv_cmpr), "kv-%d", il);
        const size_t r2 = ggml_row_size(kv->type, nope + hv);
        struct ggml_tensor *k_nope = ggml_view_3d(c, kv, nope, nh, n, r2, r2 * (size_t)nh, 0);
        Vc = ggml_cont(c, ggml_view_3d(c, kv, hv, nh, n, r2, r2 * (size_t)nh, ggml_row_size(kv->type, nope)));
        Q = ggml_rope_set_offset(rope(hp, c, q, p->pos), (int)nope);
        Kc = ggml_concat(c, k_nope, ggml_repeat_4d(c, k_pe, R, nh, n, 1), 0);
    }
    ggml_format_name(Q, "Qcur-%d", il);
    ggml_format_name(Kc, "Kcur-%d", il);
    ggml_build_forward_expand(gf, Q);
    ggml_build_forward_expand(gf, Vc);
    ggml_build_forward_expand(gf, Kc);
    const int64_t D = Kc->ne[0], nkv = Kc->ne[1];
    ggml_build_forward_expand(gf, ggml_set_rows(c, s->k[il], ggml_reshape_2d(c, Kc, D * nkv, n), p->kv_idxs));
    if (!hp->mla) ggml_build_forward_expand(gf, ggml_set_rows(c, s->v[il], ggml_reshape_2d(c, Vc, hv * nh, n), p->kv_idxs));
    struct ggml_tensor *o = attend(s, c, p, il, Q, D, hp->mla ? KV : hv, nkv, hp->mla ? L->wv_b : NULL);
    return ggml_mul_mat(c, L->wo, o);
}

static struct ggml_tensor *experts(struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, const ag_hparams *hp, struct ggml_tensor *x, int il) {
    const int64_t n = x->ne[1], ne = hp->n_expert, nu = hp->n_expert_used;
    struct ggml_tensor *logits = ggml_mul_mat(c, L->gate_inp, x);
    struct ggml_tensor *probs = hp->expert_sigmoid ? ggml_sigmoid(c, logits) : ggml_soft_max(c, logits);
    struct ggml_tensor *selection = L->exp_probs_b ? ggml_add(c, probs, L->exp_probs_b) : probs;
    if (hp->n_expert_groups > 1 && n > 0) {
        const int64_t per = ne / hp->n_expert_groups;
        struct ggml_tensor *groups = ggml_reshape_3d(c, selection, per, hp->n_expert_groups, n);
        struct ggml_tensor *gs = ggml_argsort_top_k(c, groups, 2);
        gs = ggml_get_rows(c, ggml_reshape_4d(c, groups, 1, groups->ne[0], groups->ne[1], groups->ne[2]), gs);
        gs = ggml_sum_rows(c, ggml_reshape_3d(c, gs, gs->ne[1], gs->ne[2], gs->ne[3]));
        gs = ggml_reshape_2d(c, gs, gs->ne[1], gs->ne[2]);
        struct ggml_tensor *keep = ggml_argsort_top_k(c, gs, hp->n_group_used);
        ggml_format_name(keep, "ffn_moe_group_topk-%d", il);
        selection = ggml_set_rows(c, ggml_fill(c, groups, -INFINITY), ggml_get_rows(c, groups, keep), keep);
        selection = ggml_format_name(ggml_reshape_2d(c, selection, ne, n), "ffn_moe_probs_masked-%d", il);
    }
    struct ggml_tensor *sel = ggml_argsort_top_k(c, selection, (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    struct ggml_tensor *w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, ne, n), sel);
    if (hp->expert_norm) {
        w = ggml_reshape_2d(c, w, nu, n);
        w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
        w = ggml_reshape_3d(c, w, 1, nu, n);
    }
    if (hp->expert_scale != 0.0f && hp->expert_scale != 1.0f) w = ggml_scale(c, w, hp->expert_scale);
    ggml_build_forward_expand(gf, w);
    ggml_build_forward_expand(gf, x);
    struct ggml_tensor *x3 = ggml_reshape_3d(c, x, x->ne[0], 1, n);
    struct ggml_tensor *up = ggml_mul_mat_id(c, L->up_exps, x3, sel), *gt = ggml_mul_mat_id(c, L->gate_exps, x3, sel);
    struct ggml_tensor *e = ggml_mul(c, ggml_mul_mat_id(c, L->down_exps, ggml_swiglu_split(c, gt, up), sel), w);
    ggml_build_forward_expand(gf, e);
    struct ggml_tensor *views[64] = {0};
    for (int64_t i = 0; i < nu; i++) {
        views[i] = ggml_view_2d(c, e, e->ne[0], n, e->nb[2], (size_t)i * e->nb[1]);
        ggml_build_forward_expand(gf, views[i]);
    }
    struct ggml_tensor *moe = views[0];
    for (int64_t i = 1; i < nu; i++) {
        moe = ggml_add(c, moe, views[i]);
        ggml_build_forward_expand(gf, moe);
    }
    return nu == 1 ? ggml_cont(c, moe) : moe;
}

static struct ggml_tensor *swiglu(struct ggml_context *c, struct ggml_tensor *up_w, struct ggml_tensor *gate_w, struct ggml_tensor *down_w, struct ggml_tensor *x) {
    struct ggml_tensor *up = ggml_mul_mat(c, up_w, x), *gt = ggml_mul_mat(c, gate_w, x);
    return ggml_mul_mat(c, down_w, ggml_swiglu_split(c, gt, up));
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    struct ggml_tensor *ins[] = {p->kv_rows, p->kv_idxs, p->seq_ids, p->tokens, p->embd, p->pos, p->mask, p->out_ids};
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
        struct ggml_tensor *h = ggml_format_name(norm(c, ffn_inp, L->ffn_norm, hp->eps), "ffn_norm-%d", il);
        if (il < hp->n_dense_lead) cur = swiglu(c, L->ffn_up, L->ffn_gate, L->ffn_down, h);
        else {
            struct ggml_tensor *moe = experts(c, gf, L, hp, h, il);
            cur = ggml_add(c, moe, swiglu(c, L->up_shexp, L->gate_shexp, L->down_shexp, h));
        }
        x = ggml_format_name(ggml_add(c, cur, ffn_inp), "l_out-%d", il);
    }
    x = ggml_set_name(norm(c, x, m->output_norm, hp->eps), "result_norm");
    p->logits = ggml_set_name(ggml_mul_mat(c, m->output, x), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

const ag_family ag_family_deepseek2 = {"deepseek2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_glm4moelite = {"glm4moelite", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_deepseekocr = {"deepseekocr", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_deepseek2ocr = {"deepseek2-ocr", bind, state, graph, NULL, NULL, 1, NULL, NULL};
