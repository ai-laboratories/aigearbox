#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

static struct ggml_tensor *mms(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *s, struct ggml_tensor *x);

static int key_int(const ag_model *m, const char *key, int *out, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0) { if (why) ag_say(why, len, "the model has no %s", full); return -1; }
    enum gguf_type t = gguf_get_kv_type(m->gguf, i);
    if (t == GGUF_TYPE_UINT32) *out = (int)gguf_get_val_u32(m->gguf, i);
    else if (t == GGUF_TYPE_INT32) *out = gguf_get_val_i32(m->gguf, i);
    else { if (why) ag_say(why, len, "%s is a %s, not a whole number", full, gguf_type_name(t)); return -1; }
    return 0;
}

static int key_int_at(const ag_model *m, const char *key, int il, int *out) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0) return -1;
    enum gguf_type t = gguf_get_kv_type(m->gguf, i);
    if (t == GGUF_TYPE_UINT32) { *out = (int)gguf_get_val_u32(m->gguf, i); return 0; }
    if (t == GGUF_TYPE_INT32) { *out = gguf_get_val_i32(m->gguf, i); return 0; }
    if (t != GGUF_TYPE_ARRAY || il < 0 || (size_t)il >= gguf_get_arr_n(m->gguf, i)) return -1;
    enum gguf_type at = gguf_get_arr_type(m->gguf, i);
    if (at != GGUF_TYPE_UINT32 && at != GGUF_TYPE_INT32) return -1;
    *out = ((const int32_t *)gguf_get_arr_data(m->gguf, i))[il];
    return 0;
}

static int key_float(const ag_model *m, const char *key, float *out) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_FLOAT32) return -1;
    *out = gguf_get_val_f32(m->gguf, i);
    return 0;
}

static const char *key_str(const ag_model *m, const char *key) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    return i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, i) : NULL;
}

static int swa_layer(const ag_model *m, int il) {
    char full[160];
    snprintf(full, sizeof(full), "%s.attention.sliding_window_pattern", m->arch);
    const int64_t i = gguf_find_key(m->gguf, full);
    int period = 4;
    if (i >= 0 && gguf_get_kv_type(m->gguf, i) == GGUF_TYPE_ARRAY) {
        const enum gguf_type at = gguf_get_arr_type(m->gguf, i);
        if (il < 0 || (size_t)il >= gguf_get_arr_n(m->gguf, i)) return 0;
        if (at == GGUF_TYPE_BOOL || at == GGUF_TYPE_INT8 || at == GGUF_TYPE_UINT8) return ((const int8_t *)gguf_get_arr_data(m->gguf, i))[il] != 0;
        if (at == GGUF_TYPE_INT32 || at == GGUF_TYPE_UINT32) return ((const int32_t *)gguf_get_arr_data(m->gguf, i))[il] != 0;
        return 0;
    }
    if (i >= 0) key_int(m, "attention.sliding_window_pattern", &period, NULL, 0);
    return period == 0 || il % period < period - 1;
}

static struct ggml_tensor *find(ag_model *m, int il, const char *name) {
    char full[96];
    if (il >= 0) snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    else snprintf(full, sizeof(full), "%s", name);
    return ggml_get_tensor(m->meta, full);
}

static struct ggml_tensor *need(ag_model *m, int il, const char *name, int64_t a, int64_t b, int64_t c, int optional, char *why, size_t len) {
    struct ggml_tensor *t = find(m, il, name);
    if (!t) {
        if (!optional) ag_say(why, len, "the model has no tensor %s%s", il >= 0 ? "blk.N." : "", name);
        return NULL;
    }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld] where Llama needs [%lld, %lld, %lld]", t->name, (long long)t->ne[0], (long long)t->ne[1],
               (long long)t->ne[2], (long long)a, (long long)b, (long long)c);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b, c) do { if (!((dst) = need(m, il, name, a, b, c, 0, why, len))) return -1; } while (0)
#define MAYBE(dst, il, name, a, b, c) do { (dst) = need(m, il, name, a, b, c, 1, why, len); if (!(dst) && why && *why) return -1; } while (0)

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    if (why && len) why[0] = 0;
    hp->rope_mode = !strcmp(m->arch, "llama") || !strcmp(m->arch, "llama4") || !strncmp(m->arch, "granite", 7) || !strcmp(m->arch, "mistral3") || !strcmp(m->arch, "smollm3") ||
                    !strcmp(m->arch, "glm4") || !strcmp(m->arch, "internlm2") || !strcmp(m->arch, "chatglm")
                    ? 0 : GGML_ROPE_TYPE_NEOX;
    const int phi3 = !strcmp(m->arch, "phi3"), hybrid = !strcmp(m->arch, "granitehybrid");
    const int granite = !strcmp(m->arch, "granite") || !strcmp(m->arch, "granitemoe") || hybrid;
    const int mistral3 = !strcmp(m->arch, "mistral3"), olmo2 = !strcmp(m->arch, "olmo2") || !strcmp(m->arch, "olmo3"), starcoder2 = !strcmp(m->arch, "starcoder2");
    const int olmoe = !strcmp(m->arch, "olmoe"), glm4 = !strcmp(m->arch, "glm4"), phi2 = !strcmp(m->arch, "phi2");
    const int chatglm = !strcmp(m->arch, "chatglm");
    const int starcoder = !strcmp(m->arch, "starcoder");
    const int stablelm = !strcmp(m->arch, "stablelm"), falcon = !strcmp(m->arch, "falcon"), lfm2moe = !strcmp(m->arch, "lfm2moe");
    const int nemotron = !strcmp(m->arch, "nemotron");
    const int lfm3 = !strcmp(m->arch, "lfm3");
    const int lfm2 = !strcmp(m->arch, "lfm2") || lfm2moe || lfm3;
    const int nemo = !strcmp(m->arch, "nemotron_h") || !strcmp(m->arch, "nemotron_h_moe") || !strcmp(m->arch, "nemotron_h_omni");
    const int llama4 = !strcmp(m->arch, "llama4");
    hp->llama4 = llama4;
    hp->lfm2 = lfm2;
    hp->expert_norm = !olmoe && !llama4;
    hp->layer_norm = starcoder2 || phi2 || stablelm || falcon || starcoder || nemotron;
    hp->ffn_gelu = starcoder2 || phi2 || falcon || starcoder;
    hp->ffn_relu2 = nemotron;
    hp->parallel = phi2 || falcon ? 1 : stablelm && !find(m, 0, "ffn_norm.weight") ? 2 : 0;
    hp->qk_norm_full = olmo2 || olmoe;
    hp->n_swa = 0, hp->swa_chunked = 0, hp->qk_l2 = 0;
    int nope_step = 0;
    if (llama4) {
        int sw = -1;
        key_int(m, "attention.sliding_window", &sw, NULL, 0);
        if (sw == 0) nope_step = 0;
        else hp->n_swa = 8192, hp->swa_chunked = 1, nope_step = 4;
    }
    if (olmo2) {
        key_int(m, "attention.sliding_window", &hp->n_swa, NULL, 0);
        if (hp->n_swa < 0) hp->n_swa = 0;
    }
    if (lfm3) {
        key_int(m, "attention.sliding_window", &hp->n_swa, NULL, 0);
        if (hp->n_swa < 0) hp->n_swa = 0;
    }
    hp->embd_scale = hp->residual_scale = hp->logit_scale = 0.0f, hp->no_rope = starcoder;
    if (granite) {
        key_float(m, "embedding_scale", &hp->embd_scale);
        key_float(m, "residual_scale", &hp->residual_scale);
        if (key_float(m, "logit_scale", &hp->logit_scale) || hp->logit_scale == 0.0f) {
            ag_say(why, len, "the model has no %s.logit_scale, which Granite needs", m->arch);
            return -1;
        }
        char fk[96];
        snprintf(fk, sizeof(fk), "%s.rope.scaling.finetuned", m->arch);
        const int64_t fi = gguf_find_key(m->gguf, fk);
        hp->no_rope = fi >= 0 && gguf_get_kv_type(m->gguf, fi) == GGUF_TYPE_BOOL && !gguf_get_val_bool(m->gguf, fi);
    }
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        (key_int_at(m, "attention.head_count", 0, &hp->n_head) && key_int(m, "attention.head_count", &hp->n_head, why, len)))
        return -1;
    {
        int nextn = 0;
        key_int(m, "nextn_predict_layers", &nextn, NULL, 0);
        if (nextn > 0 && nextn < hp->n_layer) hp->n_layer -= nextn;
    }
    hp->n_head_kv = hp->n_head;
    key_int(m, "attention.head_count_kv", &hp->n_head_kv, NULL, 0);
    if (hybrid || lfm2 || nemo) {
        hp->n_head_kv = 0;
        for (int il = 0, k = 0; il < hp->n_layer; il++)
            if (key_int_at(m, "attention.head_count_kv", il, &k) == 0 && k > 0 && !hp->n_head_kv) hp->n_head_kv = k;
    }
    if (lfm2 && key_int(m, "shortconv.l_cache", &hp->ssm_d_conv, why, len)) return -1;
    if (hybrid || nemo) {
        if (key_int(m, "ssm.conv_kernel", &hp->ssm_d_conv, why, len) || key_int(m, "ssm.inner_size", &hp->ssm_d_inner, why, len) ||
            key_int(m, "ssm.state_size", &hp->ssm_d_state, why, len) || key_int(m, "ssm.time_step_rank", &hp->ssm_dt_rank, why, len) ||
            key_int(m, "ssm.group_count", &hp->ssm_n_group, why, len))
            return -1;
        if (!hp->n_head_kv || hp->ssm_dt_rank <= 0 || hp->ssm_n_group <= 0 || hp->ssm_d_inner % hp->ssm_dt_rank || hp->ssm_d_inner % hp->ssm_n_group) {
            ag_say(why, len, "the model's Mamba-2 settings do not fit together (inner %d, heads %d, groups %d)", hp->ssm_d_inner, hp->ssm_dt_rank, hp->ssm_n_group);
            return -1;
        }
    }
    hp->head_dim = hp->n_embd / hp->n_head;
    key_int(m, "attention.key_length", &hp->head_dim, NULL, 0);
    int v_len = hp->head_dim;
    key_int(m, "attention.value_length", &v_len, NULL, 0);
    hp->n_rot = hp->head_dim;
    key_int(m, "rope.dimension_count", &hp->n_rot, NULL, 0);
    if (glm4) {
        char full[96];
        snprintf(full, sizeof(full), "%s.rope.dimension_sections", m->arch);
        const int64_t ks = gguf_find_key(m->gguf, full);
        if (ks >= 0 && gguf_get_kv_type(m->gguf, ks) == GGUF_TYPE_ARRAY && gguf_get_arr_n(m->gguf, ks) == 4 &&
            (gguf_get_arr_type(m->gguf, ks) == GGUF_TYPE_INT32 || gguf_get_arr_type(m->gguf, ks) == GGUF_TYPE_UINT32)) {
            memcpy(hp->sections, gguf_get_arr_data(m->gguf, ks), 4 * sizeof(int));
            hp->rope_mode = GGML_ROPE_TYPE_MROPE;
        }
    }
    hp->n_ctx_train = 2048;
    key_int(m, "context_length", &hp->n_ctx_train, NULL, 0);
    hp->eps = 1e-5f;
    if (key_float(m, hp->layer_norm ? "attention.layer_norm_epsilon" : "attention.layer_norm_rms_epsilon", &hp->eps) && nemo)
        key_float(m, "attention.layer_norm_epsilon", &hp->eps);
    hp->freq_base = 10000.0f;
    key_float(m, "rope.freq_base", &hp->freq_base);
    const char *st = key_str(m, "rope.scaling.type");
    if (!st) st = "linear";
    const int yarn = !strcmp(st, "yarn");
    if (strcmp(st, "none") && strcmp(st, "linear") && !yarn && !(phi3 && !strcmp(st, "longrope"))) {
        ag_say(why, len, "the model's rope is scaled the %s way, which AIGearbox does not take yet for %s", st, m->arch);
        return -1;
    }
    float factor = 0;
    if (key_float(m, "rope.scaling.factor", &factor)) key_float(m, "rope.scale_linear", &factor);
    hp->freq_scale = !strcmp(st, "none") || factor == 0.0f ? 1.0f : 1.0f / factor;
    hp->n_ctx_orig = hp->n_ctx_train;
    key_int(m, "rope.scaling.original_context_length", &hp->n_ctx_orig, NULL, 0);
    hp->kq_scale = 0;
    key_float(m, "attention.scale", &hp->kq_scale);
    hp->yarn_ext = -1.0f;
    key_float(m, "rope.scaling.yarn_ext_factor", &hp->yarn_ext);
    if (hp->yarn_ext < 0.0f) hp->yarn_ext = yarn ? 1.0f : 0.0f;
    hp->yarn_beta_fast = 32.0f, hp->yarn_beta_slow = 1.0f;
    key_float(m, "rope.scaling.yarn_beta_fast", &hp->yarn_beta_fast);
    key_float(m, "rope.scaling.yarn_beta_slow", &hp->yarn_beta_slow);
    float yattn = 1.0f, log_mul = 0.0f, attn_factor = 1.0f;
    key_float(m, "rope.scaling.yarn_attn_factor", &yattn);
    if (mistral3) key_float(m, "rope.scaling.yarn_log_multiplier", &log_mul);
    if (hp->yarn_ext != 0.0f) {
        const float f = 1.0f / hp->freq_scale;
#define MSCALE(s, ms) ((s) <= 1.0f ? 1.0f : 0.1f * (ms) * logf(s) + 1.0f)
        yattn = log_mul != 0.0f ? MSCALE(f, 1.0f) / MSCALE(f, log_mul) : MSCALE(f, 1.0f);
#undef MSCALE
        yattn *= 1.0f / (1.0f + 0.1f * logf(f));
    }
    key_float(m, "rope.scaling.attn_factor", &attn_factor);
    hp->rope_attn = yattn * attn_factor;
    hp->attn_temp_scale = 0.0f, hp->attn_temp_floor = hp->n_ctx_orig, hp->attn_temp_offset = 0.0f;
    if (mistral3) key_float(m, "attention.temperature_scale", &hp->attn_temp_scale);
    if (llama4 && hp->swa_chunked) hp->attn_temp_scale = 0.1f, hp->attn_temp_floor = 8192, hp->attn_temp_offset = 1.0f;
    hp->freq_base_swa = hp->freq_base;
    if (llama4 || lfm3) key_float(m, "rope.freq_base_swa", &hp->freq_base_swa);
    hp->q_scale = phi3 || phi2 ? 1.0f / sqrtf((float)hp->head_dim) : 0.0f;
    hp->n_expert = hp->n_expert_used = hp->n_ff_shexp = 0;
    key_int(m, "expert_count", &hp->n_expert, NULL, 0);
    key_int(m, "expert_used_count", &hp->n_expert_used, NULL, 0);
    key_int(m, "expert_shared_feed_forward_length", &hp->n_ff_shexp, NULL, 0);
    int moe_step = 1;
    if (llama4) {
        key_int(m, "interleave_moe_layer_step", &moe_step, NULL, 0);
        if (moe_step < 1) moe_step = 1;
        hp->expert_sigmoid = 1, hp->qk_l2 = hp->n_expert != 128;
    }
    hp->n_ff = 0;
    if (nemo) {
        for (int il = 0, k = 0; il < hp->n_layer && !hp->n_ff; il++)
            if (key_int_at(m, "feed_forward_length", il, &k) == 0 && k > 0) hp->n_ff = k;
    } else if (key_int(m, "feed_forward_length", &hp->n_ff, hp->n_expert || lfm2 ? NULL : why, len) && !hp->n_expert && !lfm2) return -1;
    if (lfm2) {
        const struct ggml_tensor *g0 = ggml_get_tensor(m->meta, "blk.0.ffn_gate.weight");
        if (g0) hp->n_ff = (int)g0->ne[1];
    }
    hp->n_ff_exp = hp->n_ff;
    key_int(m, "expert_feed_forward_length", &hp->n_ff_exp, NULL, 0);
    hp->n_dense_lead = 0, hp->expert_sigmoid = llama4, hp->expert_scale = 0.0f, hp->nemotron_h = nemo, hp->moe_latent = 0;
    if (llama4) hp->n_ff_shexp = hp->n_ff_exp;
    if (nemo && hp->n_expert) {
        char bk[128];
        snprintf(bk, sizeof(bk), "%s.expert_weights_norm", m->arch);
        const int64_t bi = gguf_find_key(m->gguf, bk);
        hp->expert_sigmoid = 1;
        hp->expert_norm = bi >= 0 && gguf_get_kv_type(m->gguf, bi) == GGUF_TYPE_BOOL && gguf_get_val_bool(m->gguf, bi);
        key_float(m, "expert_weights_scale", &hp->expert_scale);
        key_int(m, "moe_latent_size", &hp->moe_latent, NULL, 0);
    }
    if (lfm2moe) {
        int gating = 0;
        key_int(m, "leading_dense_block_count", &hp->n_dense_lead, NULL, 0);
        if (key_int(m, "expert_gating_func", &gating, why, len)) return -1;
        if (gating != 1 && gating != 2) {
            ag_say(why, len, "this LFM2-MoE gates its experts the way %d, which AIGearbox does not run yet", gating);
            return -1;
        }
        hp->expert_sigmoid = gating == 2;
        char gk[64];
        snprintf(gk, sizeof(gk), "blk.%d.ffn_gate_exps.weight", hp->n_dense_lead);
        const struct ggml_tensor *ge = ggml_get_tensor(m->meta, gk);
        if (!hp->n_expert || !ge) { ag_say(why, len, "the model has no experts after its %d dense layers, which LFM2-MoE needs", hp->n_dense_lead); return -1; }
        hp->n_ff_exp = (int)ge->ne[1];
    }
    const int rot_ok = !strcmp(m->arch, "llama") ? hp->n_rot == hp->head_dim : hp->n_rot > 0 && hp->n_rot <= hp->head_dim && hp->n_rot % 2 == 0;
    if (v_len != hp->head_dim || !rot_ok || hp->n_head_kv <= 0 || hp->n_head % hp->n_head_kv || hp->n_expert_used > hp->n_expert) {
        ag_say(why, len, "the model's settings do not fit together as Llama needs (key %d, value %d, rope %d, heads %d over %d)", hp->head_dim,
               v_len, hp->n_rot, hp->n_head, hp->n_head_kv);
        return -1;
    }
    struct ggml_tensor *emb = ggml_get_tensor(m->meta, "token_embd.weight");
    if (!emb) { ag_say(why, len, "the model has no tensor token_embd.weight"); return -1; }
    hp->n_vocab = (int)emb->ne[1];
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, F = hp->n_ff;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab, 1);
    NEED(m->output_norm, -1, lfm2 && ggml_get_tensor(m->meta, "token_embd_norm.weight") ? "token_embd_norm.weight" : "output_norm.weight", E, 1, 1);
    if (hp->layer_norm) NEED(m->output_norm_b, -1, "output_norm.bias", E, 1, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab, 1);
    if (phi2) NEED(m->output_b, -1, "output.bias", hp->n_vocab, 1, 1);
    if (starcoder) NEED(m->pos_embd, -1, "position_embd.weight", E, hp->n_ctx_train, 1);
    struct ggml_tensor *rope_freqs = NULL;
    MAYBE(rope_freqs, -1, "rope_freqs.weight", hp->n_rot / 2, 1, 1);
    struct ggml_tensor *rope_long = NULL, *rope_short = NULL;
    if (phi3) {
        MAYBE(rope_long, -1, "rope_factors_long.weight", hp->n_rot / 2, 1, 1);
        MAYBE(rope_short, -1, "rope_factors_short.weight", hp->n_rot / 2, 1, 1);
    }
    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->rope_freqs = rope_freqs, L->rope_long = rope_long, L->rope_short = rope_short;
        int nemo_ff = 0;
        if (hybrid || lfm2 || nemo) {
            int k = 0;
            key_int_at(m, "attention.head_count_kv", il, &k);
            if (nemo) key_int_at(m, "feed_forward_length", il, &nemo_ff);
            L->recurrent = k == 0 && nemo_ff == 0;
        }
        if (L->recurrent && lfm2) {
            NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
            NEED(L->conv1d, il, "shortconv.conv.weight", hp->ssm_d_conv, E, 1);
            NEED(L->ssm_in, il, "shortconv.in_proj.weight", E, 3 * E, 1);
            NEED(L->ssm_out, il, "shortconv.out_proj.weight", E, E, 1);
            goto ffn_of_layer;
        }
        if (L->recurrent) {
            const int64_t di = hp->ssm_d_inner, ds = hp->ssm_d_state, ng = hp->ssm_n_group, nhs = hp->ssm_dt_rank, cd = di + 2 * ng * ds;
            NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
            NEED(L->ssm_in, il, "ssm_in.weight", E, 2 * di + 2 * ng * ds + nhs, 1);
            NEED(L->conv1d, il, "ssm_conv1d.weight", hp->ssm_d_conv, cd, 1);
            MAYBE(L->conv1d_b, il, "ssm_conv1d.bias", cd, 1, 1);
            NEED(L->dt_bias, il, "ssm_dt.bias", nhs, 1, 1);
            NEED(L->ssm_a, il, "ssm_a", 1, nhs, 1);
            NEED(L->ssm_d, il, "ssm_d", 1, nhs, 1);
            NEED(L->ssm_norm, il, "ssm_norm.weight", di / ng, ng, 1);
            NEED(L->ssm_out, il, "ssm_out.weight", di, E, 1);
            for (int k = 0; k < 2; k++) {
                struct ggml_tensor *w = k ? L->ssm_out : L->ssm_in, *s = find(m, il, k ? "ssm_out.scale" : "ssm_in.scale");
                if (!s) continue;
                if (s->type != GGML_TYPE_F32 || (ggml_nelements(s) != 1 && !(s->ne[0] == w->ne[1] && ggml_nelements(s) == w->ne[1]))) {
                    ag_say(why, len, "the model's %s is not a scale AIGearbox reads (F32, one number or one an output row)", s->name);
                    return -1;
                }
                *(k ? &L->ssm_out_s : &L->ssm_in_s) = s;
                m->n_scales_bound++;
            }
            if (nemo) continue;
            goto ffn_of_layer;
        }
        if (nemo) {
            NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
            if (!nemo_ff) {
                L->nope = 1;
                NEED(L->wq, il, "attn_q.weight", E, hd * nh, 1);
                NEED(L->wk, il, "attn_k.weight", E, hd * nkv, 1);
                NEED(L->wv, il, "attn_v.weight", E, hd * nkv, 1);
                MAYBE(L->bq, il, "attn_q.bias", hd * nh, 1, 1);
                MAYBE(L->bk, il, "attn_k.bias", hd * nkv, 1, 1);
                MAYBE(L->bv, il, "attn_v.bias", hd * nkv, 1, 1);
                NEED(L->wo, il, "attn_output.weight", hd * nh, E, 1);
                MAYBE(L->bo, il, "attn_output.bias", E, 1, 1);
                continue;
            }
            L->ffn_only = 1;
            if (!hp->n_expert) {
                NEED(L->ffn_up, il, "ffn_up.weight", E, nemo_ff, 1);
                NEED(L->ffn_down, il, "ffn_down.weight", nemo_ff, E, 1);
                MAYBE(L->ffn_up_b, il, "ffn_up.bias", nemo_ff, 1, 1);
                MAYBE(L->ffn_down_b, il, "ffn_down.bias", E, 1, 1);
                continue;
            }
            const int ollama_latent = find(m, il, "ffn_latent_in.weight") != NULL;
            const struct ggml_tensor *ld = find(m, il, ollama_latent ? "ffn_latent_in.weight" : "ffn_latent_down.weight");
            const int64_t X = ld ? ld->ne[1] : hp->moe_latent > 0 ? hp->moe_latent : E;
            int nu = 0, fe = 0;
            key_int_at(m, "expert_used_count", il, &nu);
            if (key_int_at(m, "expert_feed_forward_length", il, &fe) || fe <= 0) fe = nu > 0 ? nemo_ff / nu : 0;
            const struct ggml_tensor *router = find(m, il, "ffn_gate_inp.weight");
            const int ne = router ? (int)router->ne[1] : hp->n_expert;
            if (nu <= 0 || fe <= 0 || ne < nu || ne > hp->n_expert) {
                ag_say(why, len, "the model's layer %d chooses %d of %d experts, %d wide, which do not fit together", il, nu, ne, fe);
                return -1;
            }
            L->n_used = nu, L->n_exp = ne;
            if (nu > hp->n_expert_used) hp->n_expert_used = nu;
            NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, ne, 1);
            NEED(L->exp_probs_b, il, "exp_probs_b.bias", ne, 1, 1);
            MAYBE(L->latent_down, il, ollama_latent ? "ffn_latent_in.weight" : "ffn_latent_down.weight", E, X, 1);
            MAYBE(L->latent_up, il, ollama_latent ? "ffn_latent_out.weight" : "ffn_latent_up.weight", X, E, 1);
            NEED(L->up_exps, il, "ffn_up_exps.weight", X, fe, ne);
            NEED(L->down_exps, il, "ffn_down_exps.weight", fe, X, ne);
            NEED(L->up_shexp, il, "ffn_up_shexp.weight", E, hp->n_ff_shexp, 1);
            NEED(L->down_shexp, il, "ffn_down_shexp.weight", hp->n_ff_shexp, E, 1);
            continue;
        }
        L->nope = (!strcmp(m->arch, "smollm3") && (il + 1) % 4 == 0) || (nope_step > 0 && (il + 1) % nope_step == 0);
        L->swa = hp->n_swa > 0 && swa_layer(m, il);
        if (lfm3 && L->swa) L->rope_freqs = NULL;
        if (!olmo2) NEED(L->attn_norm, il, "attn_norm.weight", E, 1, 1);
        if (hp->layer_norm) {
            NEED(L->attn_norm_b, il, "attn_norm.bias", E, 1, 1);
            if (!hp->parallel) NEED(L->ffn_norm_b, il, "ffn_norm.bias", E, 1, 1);
            if (falcon) {
                MAYBE(L->attn_norm_2, il, "attn_norm_2.weight", E, 1, 1);
                if (L->attn_norm_2) NEED(L->attn_norm_2_b, il, "attn_norm_2.bias", E, 1, 1);
            }
        }
        if (find(m, il, "attn_qkv.weight")) {
            NEED(L->wqkv, il, "attn_qkv.weight", E, hd * nh + 2 * hd * nkv, 1);
            MAYBE(L->bqkv, il, "attn_qkv.bias", hd * nh + 2 * hd * nkv, 1, 1);
        } else {
            NEED(L->wq, il, "attn_q.weight", E, hd * nh, 1);
            NEED(L->wk, il, "attn_k.weight", E, hd * nkv, 1);
            NEED(L->wv, il, "attn_v.weight", E, hd * nkv, 1);
            MAYBE(L->bq, il, "attn_q.bias", hd * nh, 1, 1);
            MAYBE(L->bk, il, "attn_k.bias", hd * nkv, 1, 1);
            MAYBE(L->bv, il, "attn_v.bias", hd * nkv, 1, 1);
        }
        NEED(L->wo, il, "attn_output.weight", hd * nh, E, 1);
        if (lfm3) NEED(L->attn_gate, il, "attn_gate.weight", E, nh, 1);
    ffn_of_layer:;
        MAYBE(L->bo, il, "attn_output.bias", E, 1, 1);
        if (hp->qk_norm_full) {
            NEED(L->q_norm, il, "attn_q_norm.weight", hd * nh, 1, 1);
            NEED(L->k_norm, il, "attn_k_norm.weight", hd * nkv, 1, 1);
            if (olmo2) {
                NEED(L->post_norm, il, "post_attention_norm.weight", E, 1, 1);
                NEED(L->ffn_post_norm, il, "post_ffw_norm.weight", E, 1, 1);
            } else NEED(L->ffn_norm, il, "ffn_norm.weight", E, 1, 1);
        } else {
            MAYBE(L->q_norm, il, "attn_q_norm.weight", hd, stablelm ? nh : 1, 1);
            MAYBE(L->k_norm, il, "attn_k_norm.weight", hd, stablelm ? nkv : 1, 1);
            if (!hp->parallel) NEED(L->ffn_norm, il, "ffn_norm.weight", E, 1, 1);
        }
        if (hp->ffn_gelu || hp->ffn_relu2) {
            NEED(L->ffn_up, il, "ffn_up.weight", E, F, 1);
            NEED(L->ffn_down, il, "ffn_down.weight", F, E, 1);
            if (nemotron) {
                MAYBE(L->ffn_up_b, il, "ffn_up.bias", F, 1, 1);
                MAYBE(L->ffn_down_b, il, "ffn_down.bias", E, 1, 1);
            } else if (!falcon) {
                NEED(L->ffn_up_b, il, "ffn_up.bias", F, 1, 1);
                NEED(L->ffn_down_b, il, "ffn_down.bias", E, 1, 1);
            }
            continue;
        }
        if (lfm3) {
            NEED(L->post_norm, il, "post_attention_norm.weight", E, 1, 1);
            NEED(L->ffn_post_norm, il, "post_ffw_norm.weight", E, 1, 1);
        }
        if (glm4) {
            NEED(L->post_norm, il, "post_attention_norm.weight", E, 1, 1);
            NEED(L->ffn_post_norm, il, "post_ffw_norm.weight", E, 1, 1);
        }
        if (phi3 || glm4 || chatglm) {
            NEED(L->ffn_up, il, "ffn_up.weight", E, 2 * F, 1);
            NEED(L->ffn_down, il, "ffn_down.weight", F, E, 1);
            continue;
        }
        if (!hp->n_expert || il < hp->n_dense_lead || (llama4 && (il + 1) % moe_step != 0)) {
            NEED(L->ffn_gate, il, "ffn_gate.weight", E, F, 1);
            NEED(L->ffn_up, il, "ffn_up.weight", E, F, 1);
            NEED(L->ffn_down, il, "ffn_down.weight", F, E, 1);
            MAYBE(L->ffn_gate_b, il, "ffn_gate.bias", F, 1, 1);
            MAYBE(L->ffn_up_b, il, "ffn_up.bias", F, 1, 1);
            MAYBE(L->ffn_down_b, il, "ffn_down.bias", E, 1, 1);
            continue;
        }
        NEED(L->gate_inp, il, "ffn_gate_inp.weight", E, hp->n_expert, 1);
        NEED(L->gate_exps, il, "ffn_gate_exps.weight", E, hp->n_ff_exp, hp->n_expert);
        NEED(L->up_exps, il, "ffn_up_exps.weight", E, hp->n_ff_exp, hp->n_expert);
        NEED(L->down_exps, il, "ffn_down_exps.weight", hp->n_ff_exp, E, hp->n_expert);
        if (lfm2moe) NEED(L->exp_probs_b, il, "exp_probs_b.bias", hp->n_expert, 1, 1);
        if (hp->n_ff_shexp > 0) {
            NEED(L->gate_shexp, il, "ffn_gate_shexp.weight", E, hp->n_ff_shexp, 1);
            NEED(L->up_shexp, il, "ffn_up_shexp.weight", E, hp->n_ff_shexp, 1);
            NEED(L->down_shexp, il, "ffn_down_shexp.weight", hp->n_ff_shexp, E, 1);
        }
    }
    return 0;
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    for (int il = 0; il < hp->n_layer; il++) {
        if (s->m->layers[il].recurrent && hp->lfm2) {
            s->conv[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (int64_t)(hp->ssm_d_conv - 1) * hp->n_embd, s->n_slots);
            continue;
        }
        if (s->m->layers[il].recurrent) {
            const int64_t cd = hp->ssm_d_inner + 2 * (int64_t)hp->ssm_n_group * hp->ssm_d_state;
            s->conv[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (hp->ssm_d_conv - 1) * cd, s->n_slots);
            s->ssm[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (int64_t)hp->ssm_d_state * hp->ssm_d_inner, s->n_slots);
            continue;
        }
        if (s->m->layers[il].ffn_only) continue;
        const int64_t cells = s->m->layers[il].swa ? (int64_t)s->swa_cells * s->n_slots : s->n_cells;
        s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, cells);
        s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, cells);
    }
}

static struct ggml_tensor *mamba2(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il, struct ggml_tensor *x,
                                  const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t ns = p->n_seqs, nst = p->n_seq_tokens, d_conv = hp->ssm_d_conv, di = hp->ssm_d_inner, ds = hp->ssm_d_state;
    const int64_t nhs = hp->ssm_dt_rank, hd = di / nhs, ng = hp->ssm_n_group, cd = di + 2 * ng * ds;
    struct ggml_tensor *zx = mms(c, L->ssm_in, L->ssm_in_s, x);
    zx = ggml_reshape_3d(c, zx, zx->ne[0], nst, ns);
    const size_t es = ggml_element_size(zx);
    struct ggml_tensor *z = ggml_view_4d(c, zx, hd, nhs, nst, ns, hd * es, zx->nb[1], zx->nb[2], 0);
    struct ggml_tensor *xBC = ggml_view_3d(c, zx, cd, nst, ns, zx->nb[1], zx->nb[2], di * es);
    struct ggml_tensor *dt = ggml_view_3d(c, zx, nhs, nst, ns, zx->nb[1], zx->nb[2], (2 * di + 2 * ng * ds) * es);
    const int64_t W = s->conv[il]->ne[0];
    struct ggml_tensor *conv_rows = p->seq_run >= 0 ? ggml_view_2d(c, s->conv[il], W, ns, s->conv[il]->nb[1], (size_t)p->seq_run * s->conv[il]->nb[1]) : NULL;
    struct ggml_tensor *window = ggml_reshape_3d(c, conv_rows ? conv_rows : ggml_get_rows(c, s->conv[il], p->seq_ids), d_conv - 1, cd, ns);
    struct ggml_tensor *cin = ggml_concat(c, window, ggml_transpose(c, xBC), 0);
    struct ggml_tensor *keep = ggml_view_3d(c, cin, d_conv - 1, cd, ns, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, nst));
    if (conv_rows) ggml_build_forward_expand(gf, ggml_cpy(c, keep, conv_rows));
    else ggml_build_forward_expand(gf, ggml_set_rows(c, s->conv[il], ggml_reshape_2d(c, ggml_cont(c, keep), W, ns), p->seq_ids));
    xBC = ggml_ssm_conv(c, cin, L->conv1d);
    if (L->conv1d_b) xBC = ggml_add(c, xBC, L->conv1d_b);
    xBC = ggml_silu(c, xBC);
    const size_t e2 = ggml_element_size(xBC);
    struct ggml_tensor *xs = ggml_view_4d(c, xBC, hd, nhs, nst, ns, hd * e2, xBC->nb[1], xBC->nb[2], 0);
    struct ggml_tensor *B = ggml_view_4d(c, xBC, ds, ng, nst, ns, ds * e2, xBC->nb[1], xBC->nb[2], di * e2);
    struct ggml_tensor *C = ggml_view_4d(c, xBC, ds, ng, nst, ns, ds * e2, xBC->nb[1], xBC->nb[2], (di + ng * ds) * e2);
    dt = ggml_add(c, ggml_cont(c, dt), L->dt_bias);
    struct ggml_tensor *states = ggml_reshape_4d(c, s->ssm[il], ds, hd, nhs, s->ssm[il]->ne[1]);
    struct ggml_tensor *y_ssm = ggml_ssm_scan(c, states, xs, dt, L->ssm_a, B, C, p->seq_ids, 1);
    const int64_t D = ds * di;
    struct ggml_tensor *last = ggml_view_2d(c, y_ssm, D, ns, ggml_row_size(y_ssm->type, D), ggml_nelements(xs) * ggml_element_size(xs));
    if (p->seq_run >= 0)
        ggml_build_forward_expand(gf, ggml_cpy(c, last, ggml_view_2d(c, s->ssm[il], D, ns, s->ssm[il]->nb[1], (size_t)p->seq_run * s->ssm[il]->nb[1])));
    else ggml_build_forward_expand(gf, ggml_set_rows(c, s->ssm[il], last, p->seq_ids));
    struct ggml_tensor *y = ggml_view_4d(c, y_ssm, hd, nhs, nst, ns, xs->nb[1], nhs * xs->nb[1], nst * nhs * xs->nb[1], 0);
    y = ggml_format_name(ggml_add(c, y, ggml_mul(c, xs, L->ssm_d)), "mamba2_y_add_d-%d", il);
    y = ggml_format_name(ggml_swiglu_split(c, ggml_cont(c, z), y), "ssm_gated-%d", il);
    y = ggml_reshape_4d(c, y, di / ng, ng, nst, ns);
    y = ggml_mul(c, ggml_format_name(ggml_rms_norm(c, y, hp->eps), "ssm_rms-%d", il), L->ssm_norm);
    return ggml_format_name(mms(c, L->ssm_out, L->ssm_out_s, ggml_reshape_2d(c, y, di, nst * ns)), "mamba_out-%d", il);
}

static struct ggml_tensor *shortconv(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il, struct ggml_tensor *x,
                                     const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t ns = p->n_seqs, nst = p->n_seq_tokens, E = hp->n_embd, d = hp->ssm_d_conv - 1;
    struct ggml_tensor *bcx = ggml_format_name(ggml_mul_mat(c, L->ssm_in, x), "model.layers.{}.conv.in_proj-%d", il);
    bcx = ggml_reshape_3d(c, bcx, bcx->ne[0], nst, ns);
    const size_t es = ggml_element_size(bcx);
    struct ggml_tensor *b = ggml_view_3d(c, bcx, E, nst, ns, bcx->nb[1], bcx->nb[2], 0);
    struct ggml_tensor *g = ggml_view_3d(c, bcx, E, nst, ns, bcx->nb[1], bcx->nb[2], (size_t)E * es);
    struct ggml_tensor *xv = ggml_view_3d(c, bcx, E, nst, ns, bcx->nb[1], bcx->nb[2], 2 * (size_t)E * es);
    struct ggml_tensor *bx = ggml_transpose(c, ggml_mul(c, b, xv));
    const int64_t W = s->conv[il]->ne[0];
    struct ggml_tensor *rows = p->seq_run >= 0 ? ggml_view_2d(c, s->conv[il], W, ns, s->conv[il]->nb[1], (size_t)p->seq_run * s->conv[il]->nb[1]) : NULL;
    struct ggml_tensor *window = ggml_reshape_3d(c, rows ? rows : ggml_get_rows(c, s->conv[il], p->seq_ids), d, E, ns);
    struct ggml_tensor *cin = ggml_concat(c, window, bx, 0);
    struct ggml_tensor *keep = ggml_view_3d(c, cin, d, E, ns, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, nst));
    if (rows) ggml_build_forward_expand(gf, ggml_cpy(c, keep, rows));
    else ggml_build_forward_expand(gf, ggml_set_rows(c, s->conv[il], ggml_reshape_2d(c, ggml_cont(c, keep), W, ns), p->seq_ids));
    struct ggml_tensor *conv = ggml_format_name(ggml_ssm_conv(c, cin, L->conv1d), "model.layers.{}.conv.conv-%d", il);
    struct ggml_tensor *y = ggml_reshape_2d(c, ggml_mul(c, g, conv), E, nst * ns);
    return ggml_format_name(ggml_mul_mat(c, L->ssm_out, y), "model.layers.{}.conv.out_proj-%d", il);
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *norm_b(struct ggml_context *c, const ag_hparams *hp, struct ggml_tensor *x, struct ggml_tensor *w, struct ggml_tensor *b) {
    struct ggml_tensor *y = ggml_mul(c, hp->layer_norm ? ggml_norm(c, x, hp->eps) : ggml_rms_norm(c, x, hp->eps), w);
    return b ? ggml_add(c, y, b) : y;
}

static struct ggml_tensor *mms(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *s, struct ggml_tensor *x) {
    struct ggml_tensor *y = s ? ggml_mul_mat_ext(c, w, x, s, NULL) : ggml_mul_mat(c, w, x);
    if (w->type == GGML_TYPE_NVFP4) ggml_prec_set_acc(y, GGML_PREC_BF16);
    return y;
}
static struct ggml_tensor *mm(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b, struct ggml_tensor *x) {
    struct ggml_tensor *y = mms(c, w, NULL, x);
    return b ? ggml_add(c, y, b) : y;
}

static struct ggml_tensor *rope(const ag_session *s, const ag_layer *L, struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos) {
    const ag_hparams *hp = &s->m->hp;
    if (hp->no_rope || L->nope) return x;
    struct ggml_tensor *f = L->rope_freqs ? L->rope_freqs : s->n_ctx > hp->n_ctx_orig ? L->rope_long : L->rope_short;
    if (hp->rope_mode == GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, hp->sections, sizeof(sections));
        return ggml_rope_multi(c, x, pos, f, hp->n_rot, sections, hp->rope_mode, hp->n_ctx_orig, hp->freq_base, hp->freq_scale, hp->yarn_ext,
                               hp->rope_attn, hp->yarn_beta_fast, hp->yarn_beta_slow);
    }
    if (L->swa)
        return ggml_rope_ext(c, x, pos, f, hp->n_rot, hp->rope_mode, hp->n_ctx_orig, hp->freq_base_swa, 1.0f, 0.0f, 1.0f, hp->yarn_beta_fast,
                             hp->yarn_beta_slow);
    return ggml_rope_ext(c, x, pos, f, hp->n_rot, hp->rope_mode, hp->n_ctx_orig, hp->freq_base, hp->freq_scale, hp->yarn_ext, hp->rope_attn,
                         hp->yarn_beta_fast, hp->yarn_beta_slow);
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il, struct ggml_tensor *x,
                                     const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n = p->n;
    struct ggml_tensor *q, *k, *v;
    if (L->wqkv) {
        struct ggml_tensor *qkv = mm(c, L->wqkv, L->bqkv, x);
        const size_t es = ggml_element_size(qkv);
        q = ggml_view_3d(c, qkv, hd, nh, n, es * hd, qkv->nb[1], 0);
        k = ggml_view_3d(c, qkv, hd, nkv, n, es * hd, qkv->nb[1], es * hd * nh);
        v = ggml_view_3d(c, qkv, hd, nkv, n, es * hd, qkv->nb[1], es * hd * (nh + nkv));
    } else {
        struct ggml_tensor *q2 = mm(c, L->wq, L->bq, x), *k2 = mm(c, L->wk, L->bk, x), *v2 = mm(c, L->wv, L->bv, x);
        if (hp->qk_norm_full) q2 = norm(c, q2, L->q_norm, hp->eps), k2 = norm(c, k2, L->k_norm, hp->eps);
        q = ggml_reshape_3d(c, q2, hd, nh, n);
        k = ggml_reshape_3d(c, k2, hd, nkv, n);
        v = ggml_reshape_3d(c, v2, hd, nkv, n);
    }
    if (L->q_norm && !hp->qk_norm_full) {
        q = hp->layer_norm ? norm_b(c, hp, q, L->q_norm, NULL) : norm(c, q, L->q_norm, hp->eps);
        k = hp->layer_norm ? norm_b(c, hp, k, L->k_norm, NULL) : norm(c, k, L->k_norm, hp->eps);
    }
    q = ggml_format_name(rope(s, L, c, q, p->pos), "Qcur-%d", il);
    k = ggml_format_name(rope(s, L, c, k, p->pos), "Kcur-%d", il);
    if (hp->q_scale > 0) q = ggml_scale(c, q, hp->q_scale);
    if (p->attn_scale && (!hp->llama4 || L->nope)) q = ggml_mul(c, q, p->attn_scale);
    if (hp->llama4 && hp->qk_l2 && !L->nope) q = ggml_rms_norm(c, q, hp->eps), k = ggml_rms_norm(c, k, hp->eps);
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    struct ggml_tensor *idxs = L->swa ? p->kv_idxs_swa : p->kv_idxs, *rows = L->swa ? p->kv_rows_swa : p->kv_rows;
    struct ggml_tensor *mask = L->swa ? p->mask_swa : p->mask;
    ggml_build_forward_expand(gf, ggml_set_rows(c, kc, ggml_reshape_2d(c, ggml_cont(c, k), hd * nkv, n), idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, ggml_cont(c, v), hd * nkv, n), idxs));
    const int off = L->swa ? p->swa_off : p->kv_off;
    const int64_t n_kv = L->swa ? p->n_kv_swa : off >= 0 ? p->n_kv_rows : p->n_kv, ns = p->n_seqs, nst = p->n_seq_tokens;
    struct ggml_tensor *K = ggml_view_3d(c, kc, hd, nkv, n_kv, ggml_row_size(kc->type, hd), kc->nb[1], off >= 0 ? (size_t)off * kc->nb[1] : 0);
    struct ggml_tensor *V = ggml_view_3d(c, vc, hd, nkv, n_kv, ggml_row_size(vc->type, hd), vc->nb[1], off >= 0 ? (size_t)off * vc->nb[1] : 0);
    struct ggml_tensor *qs = ggml_view_4d(c, q, hd, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *qp = ggml_permute(c, qs, 0, 2, 1, 3), *kp = ggml_permute(c, K, 0, 2, 1, 3), *vp = ggml_permute(c, V, 0, 2, 1, 3);
    const float scale = hp->q_scale > 0 ? 1.0f : hp->kq_scale != 0.0f ? hp->kq_scale : 1.0f / sqrtf((float)hd);
    struct ggml_tensor *o = off >= 0 ? ggml_flash_attn_ext(c, qp, kp, vp, mask, scale, 0.0f, 0.0f)
                                     : ggml_flash_attn_ext_rows(c, qp, kp, vp, mask, rows, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    if (L->attn_gate) {
        ggml_format_name(o, "kqv_out-%d", il);
        struct ggml_tensor *g = ggml_reshape_3d(c, ggml_format_name(ggml_sigmoid(c, ggml_mul_mat(c, L->attn_gate, x)), "attn_gate-%d", il), 1, nh, n);
        o = ggml_reshape_2d(c, ggml_format_name(ggml_mul(c, ggml_reshape_3d(c, o, hd, nh, n), g), "attn_gated-%d", il), hd * nh, n);
        return mm(c, L->wo, L->bo, o);
    }
    return mm(c, L->wo, L->bo, ggml_reshape_2d(c, o, hd * nh, n));
}

static struct ggml_tensor *ffn(struct ggml_context *c, const ag_hparams *hp, const ag_layer *L, struct ggml_tensor *x) {
    if (hp->ffn_gelu) return mm(c, L->ffn_down, L->ffn_down_b, ggml_gelu(c, mm(c, L->ffn_up, L->ffn_up_b, x)));
    if (hp->ffn_relu2) return mm(c, L->ffn_down, L->ffn_down_b, ggml_sqr(c, ggml_relu(c, mm(c, L->ffn_up, L->ffn_up_b, x))));
    if (!L->ffn_gate) return ggml_mul_mat(c, L->ffn_down, ggml_swiglu(c, ggml_mul_mat(c, L->ffn_up, x)));
    struct ggml_tensor *up = mm(c, L->ffn_up, L->ffn_up_b, x), *gt = mm(c, L->ffn_gate, L->ffn_gate_b, x);
    return mm(c, L->ffn_down, L->ffn_down_b, ggml_swiglu_split(c, gt, up));
}

static struct ggml_tensor *experts(struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, const ag_hparams *hp, struct ggml_tensor *x, int il) {
    const int64_t n = x->ne[1], ne = hp->n_expert, nu = hp->n_expert_used;
    struct ggml_tensor *logits = ggml_mul_mat(c, L->gate_inp, x);
    struct ggml_tensor *probs = hp->expert_sigmoid ? ggml_sigmoid(c, logits) : ggml_soft_max(c, logits);
    struct ggml_tensor *sel = ggml_argsort_top_k(c, hp->llama4 ? logits : L->exp_probs_b ? ggml_add(c, probs, L->exp_probs_b) : probs, (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    struct ggml_tensor *w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, ne, n), sel);
    if (hp->expert_norm) {
        w = ggml_reshape_2d(c, w, nu, n);
        w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
        w = ggml_reshape_3d(c, w, 1, nu, n);
    }
    ggml_build_forward_expand(gf, w);
    struct ggml_tensor *x3 = ggml_reshape_3d(c, x, x->ne[0], 1, n);
    if (hp->llama4) x3 = ggml_mul(c, ggml_repeat_4d(c, x3, x->ne[0], nu, n, 1), w);
    struct ggml_tensor *up = ggml_format_name(ggml_mul_mat_id(c, L->up_exps, x3, sel), "ffn_moe_up-%d", il);
    struct ggml_tensor *gt = ggml_mul_mat_id(c, L->gate_exps, x3, sel);
    struct ggml_tensor *down = ggml_format_name(ggml_mul_mat_id(c, L->down_exps, ggml_swiglu_split(c, gt, up), sel), "ffn_moe_down-%d", il);
    struct ggml_tensor *e = hp->llama4 ? down : ggml_mul(c, down, w);
    ggml_build_forward_expand(gf, e);
    struct ggml_tensor *moe = ggml_view_2d(c, e, e->ne[0], n, e->nb[2], 0);
    for (int64_t i = 1; i < nu; i++) moe = ggml_add(c, moe, ggml_view_2d(c, e, e->ne[0], n, e->nb[2], (size_t)i * e->nb[1]));
    if (L->up_shexp) {
        struct ggml_tensor *su = ggml_mul_mat(c, L->up_shexp, x), *sg = ggml_mul_mat(c, L->gate_shexp, x);
        moe = ggml_add(c, moe, ggml_mul_mat(c, L->down_shexp, ggml_swiglu_split(c, sg, su)));
    }
    return moe;
}

static struct ggml_tensor *relu2(struct ggml_context *c, struct ggml_tensor *x) { return ggml_sqr(c, ggml_relu(c, x)); }
static struct ggml_tensor *nemo_ffn(struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, const ag_hparams *hp, struct ggml_tensor *x, int il) {
    if (!L->gate_inp) return mm(c, L->ffn_down, L->ffn_down_b, relu2(c, mm(c, L->ffn_up, L->ffn_up_b, x)));
    const int64_t n = x->ne[1], ne = L->n_exp, nu = L->n_used;
    struct ggml_tensor *lat = L->latent_down ? ggml_mul_mat(c, L->latent_down, x) : x;
    struct ggml_tensor *probs = ggml_sigmoid(c, ggml_mul_mat(c, L->gate_inp, x));
    struct ggml_tensor *sel = ggml_argsort_top_k(c, ggml_add(c, probs, L->exp_probs_b), (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    struct ggml_tensor *w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, ne, n), sel);
    if (hp->expert_norm) {
        w = ggml_reshape_2d(c, w, nu, n);
        w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
        w = ggml_reshape_3d(c, w, 1, nu, n);
    }
    if (hp->expert_scale != 0.0f && hp->expert_scale != 1.0f) w = ggml_scale(c, w, hp->expert_scale);
    ggml_build_forward_expand(gf, w);
    struct ggml_tensor *x3 = ggml_reshape_3d(c, lat, lat->ne[0], 1, n);
    struct ggml_tensor *up = ggml_format_name(ggml_mul_mat_id(c, L->up_exps, x3, sel), "ffn_moe_up-%d", il);
    struct ggml_tensor *down = ggml_format_name(ggml_mul_mat_id(c, L->down_exps, relu2(c, up), sel), "ffn_moe_down-%d", il);
    struct ggml_tensor *e = ggml_mul(c, down, w);
    ggml_build_forward_expand(gf, e);
    struct ggml_tensor *moe = ggml_view_2d(c, e, e->ne[0], n, e->nb[2], 0);
    for (int64_t i = 1; i < nu; i++) moe = ggml_add(c, moe, ggml_view_2d(c, e, e->ne[0], n, e->nb[2], (size_t)i * e->nb[1]));
    if (L->latent_up) moe = ggml_mul_mat(c, L->latent_up, moe);
    return ggml_add(c, moe, ggml_mul_mat(c, L->down_shexp, relu2(c, ggml_mul_mat(c, L->up_shexp, x))));
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->n_embd, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, hp->rope_mode == GGML_ROPE_TYPE_MROPE ? 4 * n : n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    p->attn_scale = hp->attn_temp_scale != 0.0f ? ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 1, n) : NULL;
    const int sw = hp->n_swa > 0;
    p->mask_swa = sw ? ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows_swa, p->n_seq_tokens, 1, p->n_seqs) : NULL;
    p->kv_rows_swa = sw && p->swa_off < 0 ? ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows_swa, p->n_seqs) : NULL;
    p->kv_idxs_swa = sw ? ggml_new_tensor_1d(c, GGML_TYPE_I64, n) : NULL;
    struct ggml_tensor *ins[] = {p->kv_rows, p->kv_idxs, p->seq_ids, p->tokens, p->embd, p->pos, p->mask, p->out_ids, p->attn_scale,
                                 p->mask_swa, p->kv_rows_swa, p->kv_idxs_swa};
    for (size_t i = 0; i < sizeof(ins) / sizeof(*ins); i++)
        if (ins[i]) ggml_set_input(ins[i]);
    struct ggml_tensor *x = p->embd ? p->embd : ggml_get_rows(c, m->tok_embd, p->tokens);
    if (hp->embd_scale != 0.0f) x = ggml_scale(c, x, hp->embd_scale);
    if (m->pos_embd) x = ggml_set_name(ggml_add(c, x, ggml_get_rows(c, m->pos_embd, p->pos)), "inpL");
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        struct ggml_tensor *res = x;
        struct ggml_tensor *cur = L->attn_norm ? ggml_format_name(norm_b(c, hp, x, L->attn_norm, L->attn_norm_b), "attn_norm-%d", il) : x;
        struct ggml_tensor *normed = cur;
        if (L->attn_norm_2) cur = ggml_format_name(norm_b(c, hp, x, L->attn_norm_2, L->attn_norm_2_b), "attn_norm_2-%d", il);
        if (hp->nemotron_h) {
            cur = L->recurrent ? mamba2(s, c, gf, L, il, cur, p) : L->ffn_only ? nemo_ffn(c, gf, L, hp, cur, il) : attention(s, c, gf, L, il, cur, p);
            if (il == hp->n_layer - 1) cur = ggml_get_rows(c, cur, p->out_ids), res = ggml_get_rows(c, res, p->out_ids);
            x = ggml_format_name(ggml_add(c, cur, res), "l_out-%d", il);
            continue;
        }
        cur = ggml_format_name(L->recurrent ? (hp->lfm2 ? shortconv(s, c, gf, L, il, cur, p) : mamba2(s, c, gf, L, il, cur, p))
                               : attention(s, c, gf, L, il, cur, p), "attn_out-%d", il);
        if (il == hp->n_layer - 1) {
            cur = ggml_get_rows(c, cur, p->out_ids);
            res = ggml_get_rows(c, res, p->out_ids);
            if (hp->parallel) normed = ggml_get_rows(c, normed, p->out_ids);
        }
        if (hp->parallel) {
            struct ggml_tensor *f = ggml_format_name(ffn(c, hp, L, normed), "ffn_out-%d", il);
            x = hp->parallel == 1 ? ggml_add(c, ggml_add(c, cur, f), res) : ggml_add(c, f, ggml_format_name(ggml_add(c, cur, res), "ffn_inp-%d", il));
            x = ggml_format_name(x, "l_out-%d", il);
            continue;
        }
        if (hp->residual_scale != 0.0f) cur = ggml_scale(c, cur, hp->residual_scale);
        if (L->post_norm) cur = ggml_format_name(norm(c, cur, L->post_norm, hp->eps), "attn_post_norm-%d", il);
        struct ggml_tensor *ffn_inp = ggml_format_name(ggml_add(c, cur, res), "ffn_inp-%d", il);
        struct ggml_tensor *h = L->ffn_norm ? ggml_format_name(norm_b(c, hp, ffn_inp, L->ffn_norm, L->ffn_norm_b), "ffn_norm-%d", il) : ffn_inp;
        cur = L->gate_inp ? experts(c, gf, L, hp, h, il) : ffn(c, hp, L, h);
        if (L->ffn_post_norm) cur = norm(c, cur, L->ffn_post_norm, hp->eps);
        if (hp->residual_scale != 0.0f) cur = ggml_scale(c, cur, hp->residual_scale);
        x = ggml_format_name(ggml_add(c, cur, ffn_inp), "l_out-%d", il);
    }
    x = ggml_set_name(norm_b(c, hp, x, m->output_norm, m->output_norm_b), "result_norm");
    struct ggml_tensor *logits = ggml_mul_mat(c, m->output, x);
    if (hp->logit_scale != 0.0f) logits = ggml_scale(c, logits, 1.0f / hp->logit_scale);
    if (m->output_b) logits = ggml_add(c, logits, m->output_b);
    p->logits = ggml_set_name(logits, "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

static void inputs(ag_session *s, ag_pass *p, const int32_t *tokens) {
    (void)tokens;
    if (!p->attn_scale) return;
    const ag_hparams *hp = &s->m->hp;
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)p->n);
    float *sc = malloc(sizeof(float) * (size_t)p->n);
    ggml_backend_tensor_get(p->pos, pos, 0, sizeof(int32_t) * (size_t)p->n);
    for (int i = 0; i < p->n; i++) {
        const float at = (float)pos[i];
        sc[i] = (float)(log(floor((at + hp->attn_temp_offset) / (float)(uint32_t)hp->attn_temp_floor) + 1.0) * hp->attn_temp_scale + 1.0);
    }
    ggml_backend_tensor_set(p->attn_scale, sc, 0, sizeof(float) * (size_t)p->n);
    free(pos), free(sc);
}

const ag_family ag_family_llama = {"llama", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_mistral3 = {"mistral3", bind, state, graph, inputs, NULL, 1, NULL, NULL};
const ag_family ag_family_llama4 = {"llama4", bind, state, graph, inputs, NULL, 1, NULL, NULL};
const ag_family ag_family_olmo2 = {"olmo2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_olmo3 = {"olmo3", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_smollm3 = {"smollm3", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_starcoder2 = {"starcoder2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_olmoe = {"olmoe", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_granitehybrid = {"granitehybrid", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_glm4 = {"glm4", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_chatglm = {"chatglm", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_starcoder = {"starcoder", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_exaone = {"exaone", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_phi2 = {"phi2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_stablelm = {"stablelm", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_falcon = {"falcon", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_nemotron = {"nemotron", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_internlm2 = {"internlm2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_lfm2 = {"lfm2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_lfm2moe = {"lfm2moe", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_lfm3 = {"lfm3", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_nemotron_h = {"nemotron_h", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_nemotron_h_moe = {"nemotron_h_moe", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_nemotron_h_omni = {"nemotron_h_omni", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_qwen2 = {"qwen2", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_qwen3 = {"qwen3", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_qwen3moe = {"qwen3moe", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_phi3 = {"phi3", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_granite = {"granite", bind, state, graph, NULL, NULL, 1, NULL, NULL};
const ag_family ag_family_granitemoe = {"granitemoe", bind, state, graph, NULL, NULL, 1, NULL, NULL};
