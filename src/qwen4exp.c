#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int key_arr(const ag_model *m, const char *key, uint64_t *out, int max, char *why, size_t len) {
    char full[128];
    snprintf(full, sizeof(full), "%s.%s", m->arch, key);
    int64_t i = gguf_find_key(m->gguf, full);
    if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_ARRAY) { ag_say(why, len, "the model has no %s", full); return -1; }
    const enum gguf_type t = gguf_get_arr_type(m->gguf, i);
    const int n = (int)gguf_get_arr_n(m->gguf, i);
    if (n > max) { ag_say(why, len, "%s has %d values, more than %d", full, n, max); return -1; }
    const void *d = gguf_get_arr_data(m->gguf, i);
    for (int k = 0; k < n; k++)
        switch (t) {
            case GGUF_TYPE_UINT64: out[k] = ((const uint64_t *)d)[k]; break;
            case GGUF_TYPE_INT64: out[k] = (uint64_t)((const int64_t *)d)[k]; break;
            case GGUF_TYPE_UINT32: out[k] = ((const uint32_t *)d)[k]; break;
            case GGUF_TYPE_INT32: out[k] = (uint64_t)(int64_t)((const int32_t *)d)[k]; break;
            case GGUF_TYPE_BOOL: out[k] = ((const int8_t *)d)[k] != 0; break;
            default: ag_say(why, len, "%s holds %s, not whole numbers", full, gguf_type_name(t)); return -1;
        }
    return n;
}

static int key_sections(const ag_model *m, int out[4], char *why, size_t len) {
    uint64_t v[4] = {0};
    if (key_arr(m, "rope.dimension_sections", v, 4, why, len) != 4) { ag_say(why, len, "the model has no rope.dimension_sections of 4 numbers"); return -1; }
    for (int k = 0; k < 4; k++) out[k] = (int)v[k];
    return 0;
}

static struct ggml_tensor *find(ag_model *m, int il, const char *name) {
    char full[96];
    if (il >= 0) snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    else snprintf(full, sizeof(full), "%s", name);
    return ggml_get_tensor(m->meta, full);
}

static struct ggml_tensor *need(ag_model *m, int il, const char *name, int64_t a, int64_t b, int64_t c, char *why, size_t len) {
    struct ggml_tensor *t = find(m, il, name);
    if (!t) { ag_say(why, len, "the model has no tensor %s%s%s", il >= 0 ? "blk.N." : "", name, il >= 0 ? " in a layer" : ""); return NULL; }
    if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1) {
        ag_say(why, len, "tensor %s is [%lld, %lld, %lld, %lld] where %s needs [%lld, %lld, %lld, 1]", t->name, (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], m->arch, (long long)a, (long long)b, (long long)c);
        return NULL;
    }
    return t;
}

#define NEED(dst, il, name, a, b, c) do { if (!((dst) = need(m, il, name, a, b, c, why, len))) return -1; } while (0)
#define MERGED(merged, a, b, il, nm, na, nb_, n_in, n_a, n_b)                                                                      \
    do {                                                                                                                         \
        if (find(m, il, nm)) { NEED(merged, il, nm, n_in, (n_a) + (n_b), 1); }                                                   \
        else { NEED(a, il, na, n_in, n_a, 1); NEED(b, il, nb_, n_in, n_b, 1); }                                                  \
    } while (0)

static int bind(ag_model *m, char *why, size_t len) {
    ag_hparams *hp = &m->hp;
    if (key_int(m, "block_count", &hp->n_layer, why, len) || key_int(m, "embedding_length", &hp->n_embd, why, len) ||
        key_int(m, "context_length", &hp->n_ctx_train, why, len) || key_int(m, "attention.head_count", &hp->n_head, why, len) ||
        key_int(m, "attention.head_count_kv", &hp->n_head_kv, why, len) || key_int(m, "attention.key_length", &hp->head_dim, why, len) ||
        key_int(m, "rope.dimension_count", &hp->n_rot, why, len) || key_sections(m, hp->sections, why, len) ||
        key_float(m, "rope.freq_base", &hp->freq_base, why, len) || key_float(m, "attention.layer_norm_rms_epsilon", &hp->eps, why, len) ||
        key_int(m, "ssm.conv_kernel", &hp->ssm_d_conv, why, len) || key_int(m, "ssm.state_size", &hp->ssm_d_state, why, len) ||
        key_int(m, "ssm.group_count", &hp->ssm_n_group, why, len) || key_int(m, "ssm.time_step_rank", &hp->ssm_dt_rank, why, len) ||
        key_int(m, "ssm.inner_size", &hp->ssm_d_inner, why, len) || key_int(m, "hyper_connection.count", &hp->hc, why, len) ||
        key_int(m, "hyper_connection.low_rank", &hp->hc_lr, why, len))
        return -1;
    hp->n_expert = hp->n_expert_used = hp->n_ff_exp = hp->n_ff_shexp = hp->n_ff = 0;
    if (key_int(m, "expert_count", &hp->n_expert, NULL, 0) == 0 && hp->n_expert > 0) {
        if (key_int(m, "expert_used_count", &hp->n_expert_used, why, len) || key_int(m, "expert_feed_forward_length", &hp->n_ff_exp, why, len) ||
            key_int(m, "expert_shared_feed_forward_length", &hp->n_ff_shexp, why, len))
            return -1;
    } else if (key_int(m, "feed_forward_length", &hp->n_ff, why, len))
        return -1;
    if (hp->hc <= 1 || hp->hc_lr <= 0) { ag_say(why, len, "the model's hyper-connections are %d streams of rank %d; Qwen 4 has more than one", hp->hc, hp->hc_lr); return -1; }
    hp->full_attn_interval = 4;
    key_int(m, "full_attention_interval", &hp->full_attn_interval, NULL, 0);
    int nextn = 0;
    key_int(m, "nextn_predict_layers", &nextn, NULL, 0);
    if (nextn < 0 || nextn >= hp->n_layer) { ag_say(why, len, "the model's nextn_predict_layers (%d) leaves no layer to run", nextn); return -1; }
    hp->n_layer -= nextn;
    uint64_t rec[512], ratios[512];
    const int nrec = key_arr(m, "attention.recurrent_layers", rec, 512, NULL, 0);
    hp->idx_heads = hp->idx_dim = hp->idx_topk = hp->kpool = 0;
    if (key_int(m, "attention.indexer.head_count", &hp->idx_heads, NULL, 0) == 0 &&
        (key_int(m, "attention.indexer.key_length", &hp->idx_dim, why, len) || key_int(m, "attention.indexer.top_k", &hp->idx_topk, why, len)))
        return -1;
    const int nrat = key_arr(m, "attention.compress_ratios", ratios, 512, NULL, 0);
    for (int il = 0; il < nrat && il < hp->n_layer; il++) {
        if (!ratios[il]) continue;
        if (hp->kpool && (int)ratios[il] != hp->kpool) { ag_say(why, len, "the model's QSA layers pool over blocks of %d and %d; one block size is taken", hp->kpool, (int)ratios[il]); return -1; }
        hp->kpool = (int)ratios[il];
    }
    if (hp->kpool == 1 || (hp->kpool > 0 && hp->idx_topk % hp->kpool)) { ag_say(why, len, "the model's QSA block (%d) must be above 1 and divide its budget (%d)", hp->kpool, hp->idx_topk); return -1; }
    hp->ple_layer = -1;
    hp->ple_heads = 0;
    uint64_t pl[4];
    if (key_arr(m, "ple.layers", pl, 4, NULL, 0) == 1) {
        uint64_t mult[4], off[16], voc[16];
        hp->ple_layer = (int)pl[0];
        if (key_int(m, "ple.ngram_size", &hp->ple_ngram, why, len) || key_int(m, "ple.heads_per_ngram", &hp->ple_per_gram, why, len) ||
            key_int(m, "ple.conv_kernel", &hp->ple_conv, why, len) || key_int(m, "ple.eos_token_id", &hp->ple_eos, why, len) ||
            key_int(m, "embedding_length_per_layer_input", &hp->ple_dim, why, len))
            return -1;
        hp->ple_img = 0;
        key_int(m, "ple.image_token_id", &hp->ple_img, NULL, 0);
        if (!hp->ple_img) hp->ple_img = hp->ple_eos;
        hp->ple_heads = (hp->ple_ngram - 1) * hp->ple_per_gram;
        if (hp->ple_ngram < 2 || hp->ple_ngram > 4 || hp->ple_heads <= 0 || hp->ple_heads > 16 || hp->ple_conv <= 0 || hp->ple_layer >= hp->n_layer) {
            ag_say(why, len, "the model's n-gram table (n %d, %d heads, kernel %d, layer %d) is not one AIGearbox takes", hp->ple_ngram, hp->ple_heads, hp->ple_conv, hp->ple_layer);
            return -1;
        }
        if (key_arr(m, "ple.layer_multipliers", mult, 4, why, len) != hp->ple_ngram || key_arr(m, "ple.head_offsets", off, 16, why, len) != hp->ple_heads ||
            key_arr(m, "ple.head_vocab_sizes", voc, 16, why, len) != hp->ple_heads) {
            if (!why || !*why) ag_say(why, len, "the model's n-gram table's multipliers or head ranges are not one a head");
            return -1;
        }
        for (int k = 0; k < hp->ple_ngram; k++) hp->ple_mult[k] = mult[k];
        for (int h = 0; h < hp->ple_heads; h++) {
            if (!voc[h] || off[h] + voc[h] > INT32_MAX) { ag_say(why, len, "the model's n-gram head %d's rows do not fit a 32-bit row number", h); return -1; }
            hp->ple_off[h] = (uint32_t)off[h], hp->ple_voc[h] = (uint32_t)voc[h];
        }
    }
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
    const int64_t E = hp->n_embd, hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, H = hp->hc, HE = H * E, R = hp->hc_lr;
    const int64_t key_dim = (int64_t)hp->ssm_d_state * hp->ssm_n_group, value_dim = hp->ssm_d_inner, conv_dim = 2 * key_dim + value_dim;
    NEED(m->tok_embd, -1, "token_embd.weight", E, hp->n_vocab, 1);
    m->output = ggml_get_tensor(m->meta, "output.weight") ? NULL : m->tok_embd;
    if (!m->output) NEED(m->output, -1, "output.weight", E, hp->n_vocab, 1);
    m->output_norm = NULL;
    NEED(m->hc_head_norm, -1, "output_hc_norm.weight", HE, 1, 1);
    NEED(m->hc_head_dn, -1, "output_hc_down.weight", HE, R, 1);
    NEED(m->hc_head_up, -1, "output_hc_up.weight", R, HE, 1);
    m->ple_table = NULL;
    if (hp->ple_heads) {
        int64_t rows = 0;
        for (int h = 0; h < hp->ple_heads; h++) rows = rows > (int64_t)hp->ple_off[h] + hp->ple_voc[h] ? rows : (int64_t)hp->ple_off[h] + hp->ple_voc[h];
        struct ggml_tensor *t = ggml_get_tensor(m->meta, "per_layer_token_embd.weight");
        if (!t || t->ne[0] != hp->ple_dim || t->ne[1] < rows || t->ne[2] != 1) {
            ag_say(why, len, "the model's n-gram table per_layer_token_embd.weight is missing or has too few rows (%lld, %lld needed)", t ? (long long)t->ne[1] : 0LL, (long long)rows);
            return -1;
        }
        m->ple_table = t;
        if (ggml_get_tensor(m->meta, "per_layer_token_embd.scale")) { ag_say(why, len, "the model's n-gram table is FP8 with a scale; AIGearbox reads its GGUF quantisations"); return -1; }
    }

    m->layers = calloc((size_t)hp->n_layer, sizeof(*m->layers));
    for (int il = 0; il < hp->n_layer; il++) {
        ag_layer *L = &m->layers[il];
        L->recurrent = nrec > il ? rec[il] != 0 : (il + 1) % hp->full_attn_interval != 0;
        NEED(L->hc_attn_norm, il, "hc_attn_norm.weight", HE, 1, 1);
        NEED(L->hc_attn_up, il, "hc_attn_up.weight", R, HE, 1);
        MERGED(L->hc_attn_dn, L->hc_attn_down, L->hc_attn_inj, il, "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", HE, R, H);
        NEED(L->hc_ffn_norm, il, "hc_ffn_norm.weight", HE, 1, 1);
        NEED(L->hc_ffn_up, il, "hc_ffn_up.weight", R, HE, 1);
        MERGED(L->hc_ffn_dn, L->hc_ffn_down, L->hc_ffn_inj, il, "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", HE, R, H);
        if (!L->recurrent) {
            NEED(L->wq, il, "attn_q.weight", E, hd * nh * 2, 1);
            NEED(L->wk, il, "attn_k.weight", E, hd * nkv, 1);
            NEED(L->wv, il, "attn_v.weight", E, hd * nkv, 1);
            NEED(L->wo, il, "attn_output.weight", hd * nh, E, 1);
            NEED(L->q_norm, il, "attn_q_norm.weight", hd, 1, 1);
            NEED(L->k_norm, il, "attn_k_norm.weight", hd, 1, 1);
            if (hp->idx_heads) {
                NEED(L->idx_q, il, "indexer.q_proj.weight", E, (int64_t)hp->idx_heads * hp->idx_dim, 1);
                NEED(L->idx_k, il, "indexer.k_proj.weight", E, hp->idx_dim, 1);
                NEED(L->idx_qn, il, "indexer.q_norm.weight", hp->idx_dim, 1, 1);
                NEED(L->idx_kn, il, "indexer.k_norm.weight", hp->idx_dim, 1, 1);
            }
        } else {
            MERGED(L->wqkvz, L->wqkv, L->wgate, il, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", E, conv_dim, value_dim);
            NEED(L->conv1d, il, "ssm_conv1d.weight", hp->ssm_d_conv, conv_dim, 1);
            NEED(L->dt_bias, il, "ssm_dt.bias", hp->ssm_dt_rank, 1, 1);
            NEED(L->ssm_a, il, "ssm_a", hp->ssm_dt_rank, 1, 1);
            MERGED(L->w_ba, L->w_beta, L->w_alpha, il, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", E, hp->ssm_dt_rank, hp->ssm_dt_rank);
            NEED(L->ssm_norm, il, "ssm_norm.weight", hp->ssm_d_state, 1, 1);
            NEED(L->ssm_out, il, "ssm_out.weight", value_dim, E, 1);
        }
        if (il == hp->ple_layer) {
            if (!L->recurrent) { ag_say(why, len, "the model's n-gram layer %d is not a delta-net layer, which holds its state", il); return -1; }
            const int64_t PE = (int64_t)hp->ple_dim * hp->ple_heads;
            NEED(L->ple_key, il, "ple_key.weight", PE, HE, 1);
            NEED(L->ple_value, il, "ple_value.weight", PE, E, 1);
            NEED(L->ple_nk, il, "ple_norm_key.weight", HE, 1, 1);
            NEED(L->ple_nq, il, "ple_norm_query.weight", HE, 1, 1);
            NEED(L->ple_nc, il, "ple_norm_conv.weight", HE, 1, 1);
            NEED(L->ple_cw, il, "ple_conv1d.weight", hp->ple_conv, HE, 1);
        }
        if (!hp->n_expert) {
            NEED(L->ffn_gate, il, "ffn_gate.weight", E, hp->n_ff, 1);
            NEED(L->ffn_up, il, "ffn_up.weight", E, hp->n_ff, 1);
            NEED(L->ffn_down, il, "ffn_down.weight", hp->n_ff, E, 1);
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
    return 0;
}

static int qsa_on(const ag_model *m, int il) { return il < m->hp.n_layer && m->hp.kpool > 0 && m->layers[il].idx_q != NULL; }

static int n_pool_of(const ag_session *s, const ag_pass *p) {
    const int kp = s->m->hp.kpool;
    if (kp <= 0) return 0;
    int most = p->n_kv_rows / kp;
    for (int q = 0; q < p->n_seqs; q++) {
        const int b = (s->past[p->seqs[q]] + p->n_seq_tokens) / kp;
        if (b > most) most = b;
    }
    const int padded = (most + 1 + 63) / 64 * 64;
    return padded > 64 ? padded : 64;
}
static int gather_on(const ag_session *s, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    if (hp->kpool <= 0 || p->n_seq_tokens != 1) return 0;
    const char *g = getenv("AG_QSA_GATHER");
    if (g && strcmp(g, "0") == 0) return 0;
    if (p->kv_off < 0 && p->n_kv_rows % hp->kpool) return 0;
    for (int q = 0; q < p->n_seqs; q++)
        if ((s->past[p->seqs[q]] + 1) / hp->kpool < hp->idx_topk / hp->kpool) return 0;
    return 1;
}
static int shape(const ag_session *s, const ag_pass *p) { return 2 * n_pool_of(s, p) + gather_on(s, p); }

static int64_t conv_dim_of(const ag_hparams *hp) { return 2 * (int64_t)hp->ssm_d_state * hp->ssm_n_group + hp->ssm_d_inner; }
static int64_t ple_hist(const ag_hparams *hp) { return (int64_t)(hp->ple_conv - 1) * hp->ple_ngram; }

static int qsa_host(const ag_session *s) {
    const char *h = getenv("AG_QSA_HOST");
    return s->kv_ram_ctx && h && !strcmp(h, "1");
}

static int pool_blocks(const ag_session *s) {
    const char *e = getenv("AG_QSA_POOL");
    const long mib = e ? atol(e) : 768;
    if (!qsa_host(s) || mib <= 0) return 0;
    const ag_hparams *hp = &s->m->hp;
    const size_t block = (size_t)hp->kpool * 2 * ggml_row_size(ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv);
    return (int)(((size_t)mib << 20) / block);
}

#define AG_ADM_BLOCKS 256
#define AG_UPD (2 * AG_ADM_BLOCKS)

struct ag_qsa_pool {
    int n, nsp, nblk, kp, nsl;
    int *layer_of;
    int *own_s, *own_o, *own_b;
    int *prev, *next, head, tail, *stamp, step;
    int *slot;
    int *adm_s, *adm_b, *adm_x, *n_adm;
    int64_t *upd_i; float *upd_v; int *n_upd;
    unsigned long long hits, misses, admitted, steps;
};

void ag_qsa_pool_free(struct ag_qsa_pool *q) {
    if (!q) return;
    if (getenv("AG_SAY_POOL") || q->steps)
        fprintf(stderr, "qsa pool: %d blocks, %llu steps, hits %.1f%% (%llu of %llu), copied in %llu\n", q->n, q->steps,
                q->hits + q->misses ? 100.0 * (double)q->hits / (double)(q->hits + q->misses) : 0.0, q->hits, q->hits + q->misses, q->admitted);
    free(q->layer_of), free(q->own_s), free(q->own_o), free(q->own_b), free(q->prev), free(q->next), free(q->stamp), free(q->slot);
    free(q->adm_s), free(q->adm_b), free(q->adm_x), free(q->n_adm), free(q->upd_i), free(q->upd_v), free(q->n_upd);
    free(q);
}

static void lru_unlink(struct ag_qsa_pool *q, int x) {
    if (q->prev[x] >= 0) q->next[q->prev[x]] = q->next[x]; else q->head = q->next[x];
    if (q->next[x] >= 0) q->prev[q->next[x]] = q->prev[x]; else q->tail = q->prev[x];
}
static void lru_front(struct ag_qsa_pool *q, int x) {
    lru_unlink(q, x);
    q->prev[x] = -1, q->next[x] = q->head;
    if (q->head >= 0) q->prev[q->head] = x;
    q->head = x;
    if (q->tail < 0) q->tail = x;
}

static void planes_cleared(ag_session *s, struct ag_qsa_pool *q, int sl) {
    float *none = malloc(sizeof(float) * (size_t)q->nblk);
    if (!none) return;
    for (int b = 0; b < q->nblk; b++) none[b] = -1.0f;
    for (int o = 0; o < q->nsp; o++)
        ggml_backend_tensor_set(s->tab[q->layer_of[o]], none, (size_t)sl * q->nblk * sizeof(float), (size_t)q->nblk * sizeof(float));
    free(none);
}

static struct ag_qsa_pool *pool_new(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    struct ag_qsa_pool *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    q->n = (int)(s->pool_k->ne[1] / hp->kpool) - 1, q->kp = hp->kpool, q->nblk = s->n_ctx / hp->kpool + 1, q->nsl = s->n_slots;
    q->layer_of = malloc(sizeof(int) * (size_t)hp->n_layer);
    for (int il = 0; il < hp->n_layer; il++)
        if (s->tab[il]) q->layer_of[q->nsp++] = il;
    q->own_s = malloc(sizeof(int) * (size_t)q->n), q->own_o = malloc(sizeof(int) * (size_t)q->n), q->own_b = malloc(sizeof(int) * (size_t)q->n);
    q->prev = malloc(sizeof(int) * (size_t)q->n), q->next = malloc(sizeof(int) * (size_t)q->n), q->stamp = calloc((size_t)q->n, sizeof(int));
    q->slot = malloc(sizeof(int) * (size_t)q->nsl * q->nsp * q->nblk);
    q->adm_s = malloc(sizeof(int) * (size_t)q->nsp * AG_ADM_BLOCKS), q->adm_b = malloc(sizeof(int) * (size_t)q->nsp * AG_ADM_BLOCKS);
    q->adm_x = malloc(sizeof(int) * (size_t)q->nsp * AG_ADM_BLOCKS), q->n_adm = calloc((size_t)q->nsp, sizeof(int));
    q->upd_i = malloc(sizeof(int64_t) * (size_t)q->nsp * AG_UPD), q->upd_v = malloc(sizeof(float) * (size_t)q->nsp * AG_UPD);
    q->n_upd = calloc((size_t)q->nsp, sizeof(int));
    if (!q->own_s || !q->own_o || !q->own_b || !q->prev || !q->next || !q->stamp || !q->slot || !q->adm_s || !q->adm_b || !q->adm_x ||
        !q->n_adm || !q->upd_i || !q->upd_v || !q->n_upd) { ag_qsa_pool_free(q); return NULL; }
    for (int x = 0; x < q->n; x++) q->own_s[x] = q->own_o[x] = q->own_b[x] = -1, q->prev[x] = x - 1, q->next[x] = x + 1 < q->n ? x + 1 : -1;
    q->head = q->n ? 0 : -1, q->tail = q->n - 1;
    for (size_t i = 0; i < (size_t)q->nsl * q->nsp * q->nblk; i++) q->slot[i] = -1;
    for (int sl = 0; sl < q->nsl; sl++) planes_cleared(s, q, sl);
    return q;
}

void ag_qsa_pool_forget(ag_session *s, int sl) {
    struct ag_qsa_pool *q = s->qpool;
    if (!q || sl < 0 || sl >= q->nsl) return;
    for (int x = 0; x < q->n; x++)
        if (q->own_s[x] == sl) q->own_s[x] = q->own_o[x] = q->own_b[x] = -1, q->stamp[x] = 0;
    for (size_t i = 0; i < (size_t)q->nsp * q->nblk; i++) q->slot[(size_t)sl * q->nsp * q->nblk + i] = -1;
    for (int o = 0; o < q->nsp; o++) {
        int k = 0;
        for (int i = 0; i < q->n_adm[o]; i++)
            if (q->adm_s[o * AG_ADM_BLOCKS + i] != sl)
                q->adm_s[o * AG_ADM_BLOCKS + k] = q->adm_s[o * AG_ADM_BLOCKS + i], q->adm_b[o * AG_ADM_BLOCKS + k] = q->adm_b[o * AG_ADM_BLOCKS + i],
                q->adm_x[o * AG_ADM_BLOCKS + k] = q->adm_x[o * AG_ADM_BLOCKS + i], k++;
        q->n_adm[o] = k, k = 0;
        for (int i = 0; i < q->n_upd[o]; i++)
            if (q->upd_i[o * AG_UPD + i] / q->nblk != sl)
                q->upd_i[o * AG_UPD + k] = q->upd_i[o * AG_UPD + i], q->upd_v[o * AG_UPD + k] = q->upd_v[o * AG_UPD + i], k++;
        q->n_upd[o] = k;
    }
    planes_cleared(s, q, sl);
}

static int32_t pick_at(const char *raw, const struct ggml_tensor *t, int64_t i, int64_t q) {
    return *(const int32_t *)(raw + i * t->nb[0] + q * t->nb[3]);
}

static void qsa_after(ag_session *s, const ag_pass *p) {
    struct ag_qsa_pool *q = s->qpool;
    if (!q || !p->q_gather || !s->qsa_top) return;
    const int n_top = s->m->hp.idx_topk / q->kp, ns = p->n_seqs;
    q->step++, q->steps++;
    char **raw = calloc((size_t)q->nsp, sizeof(char *));
    if (!raw) return;
    for (int o = 0; o < q->nsp; o++) {
        struct ggml_tensor *t = s->qsa_top[q->layer_of[o]];
        if (!t || !t->buffer || t->ne[0] != n_top || t->ne[3] != ns || !(raw[o] = malloc(ggml_nbytes(t)))) continue;
        ggml_backend_tensor_get(t, raw[o], 0, ggml_nbytes(t));
        for (int qq = 0; qq < ns; qq++)
            for (int i = 0; i < n_top; i++) {
                const int b = pick_at(raw[o], t, i, qq), sl = p->seqs[qq];
                if (b < 0 || b >= q->nblk || sl < 0 || sl >= q->nsl) continue;
                const int x = q->slot[((size_t)sl * q->nsp + o) * q->nblk + b];
                if (x >= 0) lru_front(q, x), q->stamp[x] = q->step, q->hits++;
            }
    }
    for (int o = 0; o < q->nsp; o++) {
        struct ggml_tensor *t = s->qsa_top[q->layer_of[o]];
        if (!raw[o]) continue;
        for (int qq = 0; qq < ns; qq++)
            for (int i = 0; i < n_top; i++) {
                const int b = pick_at(raw[o], t, i, qq), sl = p->seqs[qq];
                if (b < 0 || b >= q->nblk || sl < 0 || sl >= q->nsl || q->slot[((size_t)sl * q->nsp + o) * q->nblk + b] >= 0) continue;
                q->misses++;
                const int x = q->tail, oo = x >= 0 ? q->own_o[x] : -1;
                if (x < 0 || q->stamp[x] == q->step || q->n_adm[o] >= AG_ADM_BLOCKS || q->n_upd[o] >= AG_UPD || (oo >= 0 && q->n_upd[oo] >= AG_UPD - (oo == o)))
                    continue;
                if (oo >= 0) {
                    q->slot[((size_t)q->own_s[x] * q->nsp + oo) * q->nblk + q->own_b[x]] = -1;
                    q->upd_i[oo * AG_UPD + q->n_upd[oo]] = (int64_t)q->own_s[x] * q->nblk + q->own_b[x], q->upd_v[oo * AG_UPD + q->n_upd[oo]] = -1.0f, q->n_upd[oo]++;
                }
                q->own_s[x] = sl, q->own_o[x] = o, q->own_b[x] = b, q->slot[((size_t)sl * q->nsp + o) * q->nblk + b] = x;
                q->upd_i[o * AG_UPD + q->n_upd[o]] = (int64_t)sl * q->nblk + b, q->upd_v[o * AG_UPD + q->n_upd[o]] = (float)x, q->n_upd[o]++;
                q->adm_s[o * AG_ADM_BLOCKS + q->n_adm[o]] = sl, q->adm_b[o * AG_ADM_BLOCKS + q->n_adm[o]] = b, q->adm_x[o * AG_ADM_BLOCKS + q->n_adm[o]] = x, q->n_adm[o]++;
                lru_front(q, x), q->stamp[x] = q->step, q->admitted++;
            }
    }
    for (int o = 0; o < q->nsp; o++) free(raw[o]);
    free(raw);
}

static int expert_pool_slots(const ag_session *s) {
    const char *e = getenv("AG_EXPERT_POOL");
    if (!e || atol(e) <= 0 || !s->kv_ram_ctx) return 0;
    const ag_layer *L0 = NULL;
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        const ag_layer *L = &s->m->layers[il];
        if (!L->up_exps) continue;
        if (!L->gate_exps || !L->down_exps) return 0;
        if (!L0) { L0 = L; continue; }
        if (L->up_exps->type != L0->up_exps->type || L->gate_exps->type != L0->gate_exps->type || L->down_exps->type != L0->down_exps->type ||
            L->up_exps->nb[2] != L0->up_exps->nb[2] || L->down_exps->nb[2] != L0->down_exps->nb[2]) return 0;
    }
    if (!L0) return 0;
    const size_t expert = L0->up_exps->nb[2] + L0->gate_exps->nb[2] + L0->down_exps->nb[2];
    return (int)(((size_t)atol(e) << 20) / expert);
}

#define AG_EXP_ADM 64

struct ag_expert_pool {
    int n, nl, ne;
    int *own_l, *own_e, *prev, *next, head, tail, *stamp, step;
    int *slot;
    unsigned *count;
    int *missed;
    int warm, second;
    unsigned long long hits, misses, copied, words, warmed;
};

void ag_expert_pool_free(struct ag_expert_pool *q) {
    if (!q) return;
    if (q->words)
        fprintf(stderr, "expert pool: %d experts, %llu words, hits %.1f%% (%llu of %llu), copied in %llu\n", q->n, q->words,
                q->hits + q->misses ? 100.0 * (double)q->hits / (double)(q->hits + q->misses) : 0.0, q->hits, q->hits + q->misses, q->copied);
    free(q->own_l), free(q->own_e), free(q->prev), free(q->next), free(q->stamp), free(q->slot), free(q->count), free(q->missed);
    free(q);
}

static void ep_unlink(struct ag_expert_pool *q, int x) {
    if (q->prev[x] >= 0) q->next[q->prev[x]] = q->next[x]; else q->head = q->next[x];
    if (q->next[x] >= 0) q->prev[q->next[x]] = q->prev[x]; else q->tail = q->prev[x];
}
static void ep_front(struct ag_expert_pool *q, int x) {
    ep_unlink(q, x);
    q->prev[x] = -1, q->next[x] = q->head;
    if (q->head >= 0) q->prev[q->head] = x;
    q->head = x;
    if (q->tail < 0) q->tail = x;
}

static void etab_put(const ag_session *s, int il, int e, int x) {
    ((int32_t *)s->etab[il]->data)[e] = x >= 0 ? x : -e - 1;
}

static int layer_pooled(const ag_session *s, const ag_layer *L, int il) {
    return s->epool_up && s->etab && s->etab[il] && L->up_exps && s->m->experts_ram && L->up_exps->buffer == s->m->experts_ram &&
           L->gate_exps->buffer == s->m->experts_ram && L->down_exps->buffer == s->m->experts_ram;
}

static struct ag_expert_pool *expert_pool_new(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    struct ag_expert_pool *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    q->n = (int)s->epool_up->ne[2], q->nl = hp->n_layer, q->ne = hp->n_expert;
    q->own_l = malloc(sizeof(int) * (size_t)q->n), q->own_e = malloc(sizeof(int) * (size_t)q->n);
    q->prev = malloc(sizeof(int) * (size_t)q->n), q->next = malloc(sizeof(int) * (size_t)q->n), q->stamp = calloc((size_t)q->n, sizeof(int));
    q->slot = malloc(sizeof(int) * (size_t)q->nl * (size_t)q->ne);
    q->count = calloc((size_t)q->nl * (size_t)q->ne, sizeof(unsigned));
    q->missed = calloc((size_t)q->nl * (size_t)q->ne, sizeof(int));
    q->second = getenv("AG_EXPERT_SECOND") ? atoi(getenv("AG_EXPERT_SECOND")) : 0;
    if (!q->own_l || !q->own_e || !q->prev || !q->next || !q->stamp || !q->slot || !q->count || !q->missed) { ag_expert_pool_free(q); return NULL; }
    for (int x = 0; x < q->n; x++) q->own_l[x] = q->own_e[x] = -1, q->prev[x] = x - 1, q->next[x] = x + 1 < q->n ? x + 1 : -1;
    q->head = q->n ? 0 : -1, q->tail = q->n - 1;
    for (size_t i = 0; i < (size_t)q->nl * (size_t)q->ne; i++) q->slot[i] = -1;
    for (int il = 0; il < hp->n_layer; il++)
        if (s->etab[il]) for (int e = 0; e < q->ne; e++) etab_put(s, il, e, -1);
    return q;
}

static void expert_after(ag_session *s, const ag_pass *p) {
    struct ag_expert_pool *q = s->epool;
    if (!q || !s->esel) return;
    const ag_hparams *hp = &s->m->hp;
    if (p->n > 1) {
        if (q->warm) return;
        for (int il = 0; il < hp->n_layer; il++) {
            struct ggml_tensor *t = s->esel[il];
            if (!t || !t->buffer || t->ne[1] != p->n || t->nb[0] != sizeof(int32_t)) continue;
            const size_t span = ggml_nbytes(t);
            char *raw = malloc(span);
            if (!raw) continue;
            ggml_backend_tensor_get(t, raw, 0, span);
            for (int64_t r = 0; r < t->ne[1]; r++)
                for (int64_t i = 0; i < t->ne[0]; i++) {
                    const int32_t e = ((const int32_t *)(raw + r * t->nb[1]))[i];
                    if (e >= 0 && e < q->ne) q->count[(size_t)il * q->ne + e]++;
                }
            free(raw);
        }
        return;
    }
    const int nu = hp->n_expert_used;
    int32_t picks[128][16];
    int layers[128], n_l = 0;
    q->step++, q->words++;
    for (int il = 0; il < hp->n_layer && n_l < 128; il++) {
        struct ggml_tensor *t = s->esel[il];
        if (!t || !t->buffer || nu > 16) continue;
        ggml_backend_tensor_get(t, picks[n_l], 0, sizeof(int32_t) * (size_t)nu);
        layers[n_l++] = il;
    }
    for (int k = 0; k < n_l; k++)
        for (int i = 0; i < nu; i++) {
            const int e = picks[k][i], il = layers[k];
            if (e < 0 || e >= q->ne) continue;
            const int x = q->slot[(size_t)il * q->ne + e];
            if (x >= 0) { ep_front(q, x); q->stamp[x] = q->step; q->hits++; picks[k][i] = -1; }
        }
    int copied = 0;
    for (int k = 0; k < n_l; k++)
        for (int i = 0; i < nu; i++) {
            const int e = picks[k][i], il = layers[k];
            if (e < 0 || e >= q->ne) continue;
            q->misses++;
            if (q->second > 0) {
                int *last = &q->missed[(size_t)il * q->ne + e];
                const int again = *last > 0 && q->step - *last <= q->second;
                *last = q->step;
                if (!again) continue;
            }
            const int x = q->tail;
            if (copied >= AG_EXP_ADM || x < 0 || q->stamp[x] == q->step) continue;
            if (q->own_l[x] >= 0) {
                q->slot[(size_t)q->own_l[x] * q->ne + q->own_e[x]] = -1;
                etab_put(s, q->own_l[x], q->own_e[x], -1);
            }
            const ag_layer *L = &s->m->layers[il];
            struct ggml_tensor *src[3] = {L->up_exps, L->gate_exps, L->down_exps}, *dst[3] = {s->epool_up, s->epool_gate, s->epool_down};
            for (int j = 0; j < 3; j++)
                ggml_backend_tensor_set_async(s->m->card, dst[j], (const char *)src[j]->data + (size_t)e * src[j]->nb[2], (size_t)x * dst[j]->nb[2], src[j]->nb[2]);
            q->own_l[x] = il, q->own_e[x] = e, q->slot[(size_t)il * q->ne + e] = x;
            etab_put(s, il, e, x);
            ep_front(q, x);
            q->stamp[x] = q->step;
            copied++, q->copied++;
        }
}

static void after(ag_session *s, const ag_pass *p) {
    if (p->mtp) return;
    qsa_after(s, p);
    expert_after(s, p);
}

static int by_count(const void *a, const void *b) {
    const unsigned x = ((const unsigned *)a)[0], y = ((const unsigned *)b)[0];
    return x < y ? 1 : x > y ? -1 : 0;
}

static void expert_pool_warm(ag_session *s) {
    struct ag_expert_pool *q = s->epool;
    if (!q || q->warm) return;
    q->warm = 1;
    const ag_hparams *hp = &s->m->hp;
    size_t n = 0;
    unsigned (*all)[3] = malloc(sizeof(*all) * (size_t)q->nl * (size_t)q->ne);
    if (!all) return;
    for (int il = 0; il < hp->n_layer; il++) {
        if (!layer_pooled(s, &s->m->layers[il], il)) continue;
        for (int e = 0; e < q->ne; e++) {
            const unsigned c = q->count[(size_t)il * q->ne + e];
            if (c) { all[n][0] = c, all[n][1] = (unsigned)il, all[n][2] = (unsigned)e; n++; }
        }
    }
    qsort(all, n, sizeof(*all), by_count);
    const size_t take = n < (size_t)q->n ? n : (size_t)q->n;
    for (size_t k = take; k-- > 0;) {
        const int il = (int)all[k][1], e = (int)all[k][2], x = q->tail;
        if (x < 0) break;
        const ag_layer *L = &s->m->layers[il];
        struct ggml_tensor *src[3] = {L->up_exps, L->gate_exps, L->down_exps}, *dst[3] = {s->epool_up, s->epool_gate, s->epool_down};
        for (int j = 0; j < 3; j++)
            ggml_backend_tensor_set_async(s->m->card, dst[j], (const char *)src[j]->data + (size_t)e * src[j]->nb[2], (size_t)x * dst[j]->nb[2], src[j]->nb[2]);
        q->own_l[x] = il, q->own_e[x] = e, q->slot[(size_t)il * q->ne + e] = x;
        etab_put(s, il, e, x);
        ep_front(q, x);
        q->warmed++;
    }
    free(all);
    if (getenv("AG_SAY_POOL")) fprintf(stderr, "expert pool: warmed with %llu experts the prompt picked most\n", q->warmed);
}

static void keep_picks(ag_session *s, struct ggml_cgraph *gf, int il) {
    char name[64];
    snprintf(name, sizeof name, "ffn_moe_topk-%d", il);
    struct ggml_tensor *sel = ggml_graph_get_tensor(gf, name);
    if (!sel) return;
    if (!s->esel) s->esel = calloc((size_t)s->m->hp.n_layer, sizeof(*s->esel));
    if (s->esel) { ggml_set_output(sel); s->esel[il] = sel; }
}

static void state(ag_session *s) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t conv_dim = conv_dim_of(hp), dv = hp->ssm_d_inner / hp->ssm_dt_rank;
    for (int il = 0; il < hp->n_layer; il++) {
        if (s->m->layers[il].recurrent) {
            const int64_t w = (hp->ssm_d_conv - 1) * conv_dim + (il == hp->ple_layer ? ple_hist(hp) * hp->hc * hp->n_embd + (hp->ple_ngram - 1) : 0);
            s->conv[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, w, s->n_slots);
            s->ssm[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, dv * dv * hp->ssm_dt_rank, s->n_slots);
            if (s->m->mtp && s->ssm_snap) {
                s->ssm_snap[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, dv * dv * hp->ssm_dt_rank, AG_SNAP_MOST);
                s->conv_snap[il] = ggml_new_tensor_1d(s->state_ctx, GGML_TYPE_F32, (hp->ssm_d_conv - 1 + AG_SNAP_MOST) * conv_dim);
                if (il == hp->ple_layer && hp->ple_heads)
                    s->ple_snap = ggml_new_tensor_1d(s->state_ctx, GGML_TYPE_F32, (ple_hist(hp) + AG_SNAP_MOST) * hp->hc * hp->n_embd);
            }
        } else {
            const int qsa = qsa_on(s->m, il);
            if (qsa && qsa_host(s)) {
                if (!s->ki) s->ki = calloc((size_t)hp->n_layer, sizeof(*s->ki));
                s->k[il] = ggml_new_tensor_2d(s->kv_ram_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
                s->v[il] = ggml_new_tensor_2d(s->kv_ram_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
                if (s->ki) s->ki[il] = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F16, 2 * hp->idx_dim, s->n_cells + 1);
                const int pool = pool_blocks(s);
                if (pool > 0) {
                    if (!s->tab) s->tab = calloc((size_t)hp->n_layer, sizeof(*s->tab));
                    if (s->tab) s->tab[il] = ggml_new_tensor_1d(s->state_ctx, GGML_TYPE_F32, (int64_t)(s->n_ctx / hp->kpool + 1) * s->n_slots + 1);
                    if (!s->pool_k) {
                        const int64_t rows = (int64_t)hp->kpool * (pool + 1);
                        s->pool_k = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, rows);
                        s->pool_v = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, rows);
                    }
                }
                continue;
            }
            s->k[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv + (qsa ? 2 * hp->idx_dim : 0), s->n_cells + qsa);
            s->v[il] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        }
    }
    if (s->m->mtp) {
        const int nl = hp->n_layer;
        s->k[nl] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        s->v[nl] = ggml_new_tensor_2d(s->state_ctx, ag_kv_type(s, hp->head_dim), (int64_t)hp->head_dim * hp->n_head_kv, s->n_cells);
        s->hid = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (int64_t)hp->hc * hp->n_embd, s->ubatch > 0 ? s->ubatch : AG_UBATCH);
        s->mtp_hid = ggml_new_tensor_2d(s->state_ctx, GGML_TYPE_F32, (int64_t)hp->hc * hp->n_embd, 1);
    }
    const int ep = expert_pool_slots(s);
    if (ep > 0) {
        const ag_layer *L0 = NULL;
        for (int il = 0; il < hp->n_layer && !L0; il++) if (s->m->layers[il].up_exps) L0 = &s->m->layers[il];
        s->etab = calloc((size_t)hp->n_layer, sizeof(*s->etab));
        s->epool_up = ggml_new_tensor_3d(s->state_ctx, L0->up_exps->type, L0->up_exps->ne[0], L0->up_exps->ne[1], ep);
        s->epool_gate = ggml_new_tensor_3d(s->state_ctx, L0->gate_exps->type, L0->gate_exps->ne[0], L0->gate_exps->ne[1], ep);
        s->epool_down = ggml_new_tensor_3d(s->state_ctx, L0->down_exps->type, L0->down_exps->ne[0], L0->down_exps->ne[1], ep);
        for (int il = 0; il < hp->n_layer && s->etab; il++)
            if (s->m->layers[il].up_exps) s->etab[il] = ggml_new_tensor_2d(s->kv_ram_ctx, GGML_TYPE_I32, 1, hp->n_expert);
    }
}

static struct ggml_tensor *norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *l2_norm(struct ggml_context *c, struct ggml_tensor *x, float eps) {
    const float n = (float)x->ne[0];
    return ggml_scale(c, ggml_rms_norm(c, x, eps / n), 1.0f / sqrtf(n));
}

typedef struct { struct ggml_tensor *cur, *inject; } mix_t;

static mix_t hc_mix(struct ggml_context *c, const ag_hparams *hp, struct ggml_tensor *x, struct ggml_tensor *w_norm, struct ggml_tensor *w_dn,
                    struct ggml_tensor *w_up, struct ggml_tensor *w_down, struct ggml_tensor *w_inject, int fused, int il) {
    const int64_t E = hp->n_embd, H = hp->hc, n = x->ne[2], R = hp->hc_lr;
    struct ggml_tensor *xn = ggml_mul(c, ggml_rms_norm(c, x, hp->eps), ggml_reshape_2d(c, w_norm, E, H));
    xn = ggml_format_name(ggml_reshape_2d(c, xn, H * E, n), "hc_norm-%d", il);
    struct ggml_tensor *lo, *inject = NULL;
    if (w_dn && w_dn->ne[1] > R) {
        struct ggml_tensor *li = ggml_scale(c, ggml_mul_mat(c, w_dn, xn), 1.0f / (float)H);
        lo = ggml_view_2d(c, li, R, n, li->nb[1], 0);
        inject = ggml_format_name(ggml_view_2d(c, li, H, n, li->nb[1], ggml_row_size(li->type, R)), "hc_inject-%d", il);
    } else
        lo = ggml_scale(c, ggml_mul_mat(c, w_dn ? w_dn : w_down, xn), 1.0f / (float)H);
    lo = ggml_silu(c, lo);
    struct ggml_tensor *gate = ggml_format_name(ggml_mul_mat(c, w_up, lo), "hc_gate-%d", il), *mixed;
    if (fused)
        mixed = ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, E, H, n), ggml_reshape_3d(c, gate, E, H, n), 1.0f / (float)H);
    else {
        struct ggml_tensor *gated = ggml_reshape_3d(c, ggml_mul(c, xn, ggml_sigmoid(c, gate)), E, H, n);
        mixed = ggml_cont(c, ggml_view_2d(c, gated, E, n, ggml_row_size(gated->type, E) * H, 0));
        for (int64_t k = 1; k < H; k++) mixed = ggml_add(c, mixed, ggml_view_2d(c, gated, E, n, ggml_row_size(gated->type, E) * H, ggml_row_size(gated->type, E) * k));
        mixed = ggml_scale(c, mixed, 1.0f / (float)H);
    }
    if (!inject && w_inject) inject = ggml_scale(c, ggml_mul_mat(c, w_inject, xn), 1.0f / (float)H);
    return (mix_t){mixed, inject};
}

static struct ggml_tensor *hc_combine(struct ggml_context *c, const ag_hparams *hp, struct ggml_tensor *res, struct ggml_tensor *out, struct ggml_tensor *inject) {
    (void)hp;
    return ggml_dsv4_hc_post(c, out, res, ggml_scale(c, ggml_sigmoid(c, inject), 2.0f), NULL);
}

static struct ggml_tensor *rows_of(ag_session *s, struct ggml_context *c, const ag_pass *p, int il) {
    struct ggml_tensor *cv = s->conv[il];
    return p->seq_run >= 0 ? ggml_view_2d(c, cv, cv->ne[0], p->n_seqs, cv->nb[1], (size_t)p->seq_run * cv->nb[1]) : ggml_get_rows(c, cv, p->seq_ids);
}

static void row_store(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_pass *p, int il, struct ggml_tensor *x, int64_t at) {
    struct ggml_tensor *cv = s->conv[il];
    const int64_t w = x->ne[0], h = x->ne[1], ns = p->n_seqs;
    const size_t es = ggml_element_size(cv);
    if (p->seq_run >= 0)
        ggml_build_forward_expand(gf, ggml_cpy(c, x, ggml_view_3d(c, cv, w, h, ns, es * (size_t)w, cv->nb[1], (size_t)p->seq_run * cv->nb[1] + es * (size_t)at)));
    else
        ggml_build_forward_expand(gf, ggml_set_rows(c, ggml_view_2d(c, cv, w * h, s->n_slots, cv->nb[1], es * (size_t)at),
                                                    ggml_reshape_2d(c, ggml_cont(c, x), w * h, ns), p->seq_ids));
}

static struct ggml_tensor *delta_net(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p, struct ggml_tensor *rows) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t n = p->n, ns = p->n_seqs, nst = p->n_seq_tokens;
    const int64_t dk = hp->ssm_d_state, hk = hp->ssm_n_group, nv = hp->ssm_dt_rank, dv = hp->ssm_d_inner / nv;
    const int64_t conv_dim = conv_dim_of(hp), d_conv = hp->ssm_d_conv, n_z = dv * nv;
    struct ggml_tensor *qkv, *z, *beta, *alpha;
    if (L->wqkvz) {
        struct ggml_tensor *qz = ggml_format_name(ggml_mul_mat(c, L->wqkvz, x), "linear_attn_qkvz-%d", il);
        qkv = ggml_view_3d(c, qz, conv_dim, nst, ns, qz->nb[1], qz->nb[1] * (size_t)nst, 0);
        z = ggml_view_4d(c, qz, dv, nv, nst, ns, ggml_row_size(qz->type, dv), qz->nb[1], qz->nb[1] * (size_t)nst, ggml_row_size(qz->type, conv_dim));
    } else {
        qkv = ggml_reshape_3d(c, ggml_mul_mat(c, L->wqkv, x), conv_dim, nst, ns);
        z = ggml_reshape_4d(c, ggml_mul_mat(c, L->wgate, x), dv, nv, nst, ns);
    }
    (void)n_z;
    if (L->w_ba) {
        struct ggml_tensor *ba = ggml_format_name(ggml_mul_mat(c, L->w_ba, x), "beta_alpha-%d", il);
        beta = ggml_view_4d(c, ba, 1, nv, nst, ns, ggml_element_size(ba), ba->nb[1], ba->nb[1] * (size_t)nst, 0);
        alpha = ggml_view_3d(c, ba, nv, nst, ns, ba->nb[1], ba->nb[1] * (size_t)nst, ggml_row_size(ba->type, nv));
    } else {
        beta = ggml_reshape_4d(c, ggml_mul_mat(c, L->w_beta, x), 1, nv, nst, ns);
        alpha = ggml_reshape_3d(c, ggml_mul_mat(c, L->w_alpha, x), nv, nst, ns);
    }
    beta = ggml_format_name(ggml_sigmoid(c, beta), "beta_sigmoid-%d", il);
    struct ggml_tensor *g = ggml_reshape_4d(c, ggml_format_name(ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, L->dt_bias)), L->ssm_a), "gate-%d", il), 1, nv, nst, ns);

    const size_t es = ggml_element_size(rows);
    struct ggml_tensor *window = ggml_view_3d(c, rows, d_conv - 1, conv_dim, ns, es * (size_t)(d_conv - 1), rows->nb[1], 0);
    struct ggml_tensor *cin = ggml_concat(c, window, ggml_transpose(c, qkv), 0);
    row_store(s, c, gf, p, il, ggml_view_3d(c, cin, d_conv - 1, conv_dim, ns, cin->nb[1], cin->nb[2], ggml_row_size(cin->type, nst)), 0);

    struct ggml_tensor *sr = p->seq_run >= 0 ? ggml_view_2d(c, s->ssm[il], s->ssm[il]->ne[0], ns, s->ssm[il]->nb[1], (size_t)p->seq_run * s->ssm[il]->nb[1]) : NULL;
    struct ggml_tensor *st = ggml_reshape_4d(c, sr ? sr : ggml_get_rows(c, s->ssm[il], p->seq_ids), dv, dv, nv, ns);
    struct ggml_tensor *co = ggml_format_name(ggml_silu(c, ggml_format_name(ggml_ssm_conv(c, cin, L->conv1d), "conv_output_raw-%d", il)), "conv_output_silu-%d", il);
    const size_t row = ggml_row_size(co->type, conv_dim);
    struct ggml_tensor *q = ggml_view_4d(c, co, dk, hk, nst, ns, ggml_row_size(co->type, dk), row, row * nst, 0);
    struct ggml_tensor *k = ggml_view_4d(c, co, dk, hk, nst, ns, ggml_row_size(co->type, dk), row, row * nst, ggml_row_size(co->type, dk * hk));
    struct ggml_tensor *v = ggml_view_4d(c, co, dv, nv, nst, ns, ggml_row_size(co->type, dv), row, row * nst, ggml_row_size(co->type, 2 * dk * hk));
    q = l2_norm(c, q, hp->eps);
    k = l2_norm(c, k, hp->eps);
    const int K = p->snap > 1 && ns == 1 && nst == p->snap && s->ssm_snap && s->ssm_snap[il] ? p->snap : 0;
    struct ggml_tensor *r;
    if (K) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        r = ggml_gated_delta_net(c, q, k, v, g, beta, st, K);
#pragma GCC diagnostic pop
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, r, dv * dv * nv * K, ggml_row_size(r->type, dv * nv * nst * ns)),
                                               ggml_view_1d(c, s->ssm_snap[il], dv * dv * nv * K, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, cin, ggml_nelements(cin), 0), ggml_view_1d(c, s->conv_snap[il], ggml_nelements(cin), 0)));
    } else {
        r = ggml_gated_delta_net_ext(c, q, k, v, g, beta, st, NULL, NULL, NULL, NULL, false);
    }
    struct ggml_tensor *out = ggml_view_4d(c, r, dv, nv, nst, ns, ggml_row_size(r->type, dv), ggml_row_size(r->type, dv * nv), ggml_row_size(r->type, dv * nv * nst), 0);
    struct ggml_tensor *next = ggml_view_4d(c, r, dv, dv, nv, ns, ggml_row_size(r->type, dv), ggml_row_size(r->type, dv * dv), ggml_row_size(r->type, dv * dv * nv),
                                            ggml_row_size(r->type, dv * nv * nst * ns));
    if (sr) ggml_build_forward_expand(gf, ggml_cpy(c, next, sr));
    else ggml_build_forward_expand(gf, ggml_set_rows(c, s->ssm[il], ggml_reshape_2d(c, next, dv * dv * nv, ns), p->seq_ids));
    struct ggml_tensor *o = ggml_mul(c, ggml_format_name(norm(c, out, L->ssm_norm, hp->eps), "norm-%d", il), ggml_sigmoid(c, z));
    return ggml_mul_mat(c, L->ssm_out, ggml_format_name(ggml_reshape_2d(c, o, dv * nv, n), "final_output-%d", il));
}

static struct ggml_tensor *ple(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il, struct ggml_tensor *res,
                               struct ggml_tensor *emb, const ag_pass *p, struct ggml_tensor *rows) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t E = hp->n_embd, H = hp->hc, HE = H * E, n = p->n, ns = p->n_seqs, nst = p->n_seq_tokens;
    struct ggml_tensor *key = ggml_mul_mat(c, L->ple_key, emb), *value = ggml_mul_mat(c, L->ple_value, emb);
#define GNORM(x, w) ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, (x), E, H, n), hp->eps), ggml_reshape_2d(c, (w), E, H))
    key = GNORM(key, L->ple_nk);
    struct ggml_tensor *query = GNORM(res, L->ple_nq);
    struct ggml_tensor *sc = ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, key, query)), 1.0f / sqrtf((float)E));
    struct ggml_tensor *mag = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, sc), 1e-6f, INFINITY));
    struct ggml_tensor *gate = ggml_format_name(ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, sc), mag)), "ple_gate-%d", il);
    struct ggml_tensor *gated = ggml_format_name(ggml_mul(c, ggml_repeat_4d(c, ggml_reshape_3d(c, value, E, 1, n), E, H, n, 1), gate), "ple_gated_value-%d", il);
    struct ggml_tensor *normalized = ggml_reshape_2d(c, GNORM(ggml_reshape_2d(c, gated, HE, n), L->ple_nc), HE, n);
#undef GNORM
    const int64_t kern = hp->ple_conv, dil = hp->ple_ngram, hist = ple_hist(hp);
    const int64_t at = (hp->ssm_d_conv - 1) * conv_dim_of(hp);
    const size_t es = ggml_element_size(rows);
    struct ggml_tensor *state = ggml_view_3d(c, rows, hist, HE, ns, es * (size_t)hist, rows->nb[1], es * (size_t)at);
    struct ggml_tensor *padded = ggml_concat(c, state, ggml_transpose(c, ggml_reshape_3d(c, normalized, HE, nst, ns)), 0);
    if (p->snap > 1 && ns == 1 && nst == p->snap && s->ple_snap)
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, padded, ggml_nelements(padded), 0), ggml_view_1d(c, s->ple_snap, ggml_nelements(padded), 0)));
    row_store(s, c, gf, p, il, ggml_view_3d(c, padded, hist, HE, ns, padded->nb[1], padded->nb[2], ggml_row_size(padded->type, nst)), at);
    row_store(s, c, gf, p, il, ggml_reshape_3d(c, p->ple_prev, hp->ple_ngram - 1, 1, ns), at + hist * HE);
    struct ggml_tensor *acc = NULL;
    for (int64_t k = 0; k < kern; k++) {
        const int64_t start = hist - (kern - 1 - k) * dil;
        struct ggml_tensor *shifted = ggml_cont(c, ggml_transpose(c, ggml_view_3d(c, padded, nst, HE, ns, padded->nb[1], padded->nb[2], ggml_row_size(padded->type, start))));
        struct ggml_tensor *wk = ggml_reshape_1d(c, ggml_cont(c, ggml_view_2d(c, L->ple_cw, 1, HE, L->ple_cw->nb[1], (size_t)k * L->ple_cw->nb[0])), HE);
        if (wk->type != GGML_TYPE_F32) wk = ggml_cast(c, wk, GGML_TYPE_F32);
        struct ggml_tensor *term = ggml_mul(c, shifted, wk);
        acc = acc ? ggml_add(c, acc, term) : term;
    }
    struct ggml_tensor *conv = ggml_format_name(ggml_reshape_3d(c, ggml_cont(c, ggml_silu(c, acc)), E, H, n), "ple_conv_out-%d", il);
    return ggml_add(c, res, ggml_add(c, gated, conv));
}

static struct ggml_tensor *qsa_select(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, int il, struct ggml_tensor *x, const ag_pass *p,
                                      struct ggml_tensor **picks) {
    const ag_hparams *hp = &s->m->hp;
    const ag_layer *L = &s->m->layers[il];
    const int64_t D = hp->idx_dim, NH = hp->idx_heads, kp = hp->kpool, n = p->n, ns = p->n_seqs, nst = p->n_seq_tokens;
    const int64_t n_pool = p->q_n_pool, n_new = p->q_n_new, n_rows = p->n_kv_rows, rows_all = s->n_cells + 1;
    struct ggml_tensor *kc = s->ki ? s->ki[il] : s->k[il];
    const size_t at_raw = s->ki ? 0 : ggml_row_size(kc->type, (int64_t)hp->head_dim * hp->n_head_kv), at_pool = at_raw + ggml_row_size(kc->type, D);
    struct ggml_tensor *raw_v = ggml_view_2d(c, kc, D, rows_all, kc->nb[1], at_raw), *pool_v = ggml_view_2d(c, kc, D, rows_all, kc->nb[1], at_pool);
    int sections[4];
    memcpy(sections, hp->sections, sizeof(sections));
    ggml_build_forward_expand(gf, ggml_set_rows(c, ggml_view_2d(c, kc, D, s->n_cells, kc->nb[1], at_raw), ggml_mul_mat(c, L->idx_k, x), p->kv_idxs));
    struct ggml_tensor *rows = ggml_reshape_3d(c, ggml_get_rows(c, raw_v, p->q_new_idxs), D, kp, n_new);
    struct ggml_tensor *pooled_new = NULL;
    for (int64_t i = 0; i < kp; i++) {
        struct ggml_tensor *slice = ggml_view_2d(c, rows, D, n_new, rows->nb[2], (size_t)i * rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(c, pooled_new, slice) : ggml_cont(c, slice);
    }
    pooled_new = norm(c, ggml_scale(c, pooled_new, 1.0f / (float)kp), L->idx_kn, hp->eps);
    pooled_new = ggml_rope_multi(c, ggml_reshape_3d(c, pooled_new, D, 1, n_new), p->q_new_pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_train,
                                 hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_build_forward_expand(gf, ggml_set_rows(c, pool_v, ggml_reshape_2d(c, pooled_new, D, n_new), p->q_new_rep));
    struct ggml_tensor *pooled = ggml_reshape_4d(c, ggml_get_rows(c, pool_v, p->q_pool_cells), D, 1, n_pool, ns);
    struct ggml_tensor *q = norm(c, ggml_reshape_3d(c, ggml_mul_mat(c, L->idx_q, x), D, NH, n), L->idx_qn, hp->eps);
    q = ggml_rope_multi(c, q, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    q = ggml_reshape_4d(c, q, D, NH, nst, ns);
    struct ggml_tensor *w = ggml_fill(c, ggml_new_tensor_4d(c, GGML_TYPE_F32, NH, nst, 1, ns), 1.0f / sqrtf((float)D));
    struct ggml_tensor *score = ggml_format_name(ggml_lightning_indexer(c, q, pooled, w, p->q_pool_mask), "indexer_score-%d", il);
    const int64_t n_top = n_pool < hp->idx_topk / kp ? n_pool : hp->idx_topk / kp;
    struct ggml_tensor *top = ggml_format_name(ggml_top_k(c, score, (int)n_top), "indexer_top-%d", il);
    if (picks) {
        const int64_t nt = top->ne[0], B = ggml_nelements(top) / nt;
        struct ggml_tensor *t3 = ggml_reshape_3d(c, ggml_is_contiguous(top) ? top : ggml_cont(c, top), 1, nt, B);
        struct ggml_tensor *ord = ggml_argsort(c, ggml_cast(c, ggml_reshape_2d(c, t3, nt, B), GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
        top = ggml_format_name(ggml_reshape_4d(c, ggml_get_rows(c, t3, ord), nt, top->ne[1], top->ne[2], top->ne[3]), "indexer_picks-%d", il);
    }
    if (getenv("AG_QSA_TRACE") || s->pool_k) {
        if (!s->qsa_top) s->qsa_top = calloc((size_t)hp->n_layer, sizeof *s->qsa_top);
        if (s->qsa_top) { ggml_set_output(top); s->qsa_top[il] = top; }
    }
    (void)n_rows;
    if (picks) { *picks = top; return NULL; }
    return ggml_format_name(ggml_top_k_mask(c, p->mask, top, score, p->q_pool_idxs, p->q_tail), "indexer_sel-%d", il);
}

static struct ggml_tensor *attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                     struct ggml_tensor *x, const ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t hd = hp->head_dim, nh = hp->n_head, nkv = hp->n_head_kv, n = p->n;
    struct ggml_tensor *qg = ggml_mul_mat(c, L->wq, x);
    struct ggml_tensor *k = ggml_mul_mat(c, L->wk, x), *v = ggml_mul_mat(c, L->wv, x);
    const size_t es = ggml_element_size(qg);
    struct ggml_tensor *q = norm(c, ggml_view_3d(c, qg, hd, nh, n, es * hd * 2, es * hd * 2 * nh, 0), L->q_norm, hp->eps);
    k = norm(c, ggml_reshape_3d(c, k, hd, nkv, n), L->k_norm, hp->eps);
    struct ggml_tensor *gate = ggml_cont_2d(c, ggml_view_3d(c, qg, hd, nh, n, es * hd * 2, es * hd * 2 * nh, es * hd), hd * nh, n);
    v = ggml_reshape_3d(c, v, hd, nkv, n);
    int sections[4];
    memcpy(sections, hp->sections, sizeof(sections));
    q = ggml_rope_multi(c, q, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_multi(c, k, p->pos, NULL, hp->n_rot, sections, GGML_ROPE_TYPE_IMROPE, hp->n_ctx_train, hp->freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    struct ggml_tensor *kc = s->k[il], *vc = s->v[il];
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ggml_view_2d(c, kc, hd * nkv, s->n_cells, kc->nb[1], 0), ggml_reshape_2d(c, k, hd * nkv, n), p->kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, hd * nkv, n), p->kv_idxs));
    const int gather = p->q_gather && qsa_on(s->m, il);
    struct ggml_tensor *top = NULL;
    struct ggml_tensor *mask = qsa_on(s->m, il) ? qsa_select(s, c, gf, il, x, p, gather ? &top : NULL) : p->mask;
    const int off = p->kv_off;
    const int64_t n_kv = off >= 0 ? p->n_kv_rows : p->n_kv, ns = p->n_seqs, nst = p->n_seq_tokens;
    struct ggml_tensor *K = ggml_view_3d(c, kc, hd, nkv, n_kv, ggml_row_size(kc->type, hd), kc->nb[1], off >= 0 ? (size_t)off * kc->nb[1] : 0);
    struct ggml_tensor *V = ggml_view_3d(c, vc, hd, nkv, n_kv, ggml_row_size(vc->type, hd), vc->nb[1], off >= 0 ? (size_t)off * vc->nb[1] : 0);
    if (!gather && off >= 0 && s->ki && qsa_on(s->m, il)) {
        K = ggml_cont(c, K), V = ggml_cont(c, V);
    }
    const int stage = !gather && off < 0 && s->ki && qsa_on(s->m, il);
    if (stage) {
        struct ggml_tensor *r1 = ggml_reshape_1d(c, p->kv_rows, (int64_t)p->n_kv_rows * p->n_seqs);
        struct ggml_tensor *Kf = ggml_view_2d(c, kc, hd * nkv, n_kv, kc->nb[1], 0), *Vf = ggml_view_2d(c, vc, hd * nkv, n_kv, vc->nb[1], 0);
        K = ggml_reshape_4d(c, ggml_get_rows_or(c, Kf, Kf, r1), hd, nkv, p->n_kv_rows, p->n_seqs);
        V = ggml_reshape_4d(c, ggml_get_rows_or(c, Vf, Vf, r1), hd, nkv, p->n_kv_rows, p->n_seqs);
    }
    struct ggml_tensor *qs = ggml_view_4d(c, q, hd, nh, nst, ns, q->nb[1], q->nb[2], q->nb[2] * (size_t)nst, 0);
    struct ggml_tensor *qp = ggml_permute(c, qs, 0, 2, 1, 3), *kp = ggml_permute(c, K, 0, 2, 1, 3), *vp = ggml_permute(c, V, 0, 2, 1, 3);
    const float scale = 1.0f / sqrtf((float)hd);
    if (gather) {
        const int pooled = s->pool_k && p->q_adm_src && p->q_upd_idx && s->tab && s->tab[il];
        struct ggml_tensor *Kr = ggml_view_2d(c, kc, hd * nkv, n_kv, kc->nb[1], off >= 0 ? (size_t)off * kc->nb[1] : 0);
        struct ggml_tensor *Vr = ggml_view_2d(c, vc, hd * nkv, n_kv, vc->nb[1], off >= 0 ? (size_t)off * vc->nb[1] : 0);
        struct ggml_tensor *Ks, *Vs;
        if (off < 0) {
            const int64_t ns = p->n_seqs, nt = top->ne[0], kq = hp->kpool;
            struct ggml_tensor *t2 = ggml_reshape_2d(c, ggml_is_contiguous(top) ? top : ggml_cont(c, top), nt, ns);
            if (pooled) {
                const int64_t A = p->q_n_adm, U = p->q_n_upd, nblk = s->n_ctx / kq + 1, nsl = s->n_slots;
                int o = 0;
                for (int l = 0; l < il; l++) o += s->tab[l] != NULL;
                struct ggml_tensor *tab = ggml_set_rows(c, ggml_view_2d(c, s->tab[il], 1, s->tab[il]->ne[0], sizeof(float), 0),
                                                        ggml_view_2d(c, p->q_upd_val, 1, U, sizeof(float), (size_t)o * U * sizeof(float)),
                                                        ggml_view_1d(c, p->q_upd_idx, U, (size_t)o * U * sizeof(int64_t)));
                struct ggml_tensor *planes = ggml_get_rows(c, ggml_view_2d(c, tab, nblk, nsl, (size_t)nblk * sizeof(float), 0), p->seq_ids);
                struct ggml_tensor *pb = ggml_get_rows(c, ggml_reshape_3d(c, planes, 1, nblk, ns), t2);
                struct ggml_tensor *cellf = ggml_get_rows(c, ggml_reshape_3d(c, ggml_cast(c, p->kv_rows, GGML_TYPE_F32), kq, p->n_kv_rows / kq, ns), t2);
                struct ggml_tensor *far = ggml_scale_bias(c, cellf, -1.0f, -1.0f);
                struct ggml_tensor *near = ggml_add(c, ggml_repeat(c, ggml_scale(c, pb, (float)kq), cellf), ggml_arange(c, 0.0f, (float)kq, 1.0f));
                struct ggml_tensor *in = ggml_repeat(c, ggml_step(c, ggml_scale_bias(c, pb, 1.0f, 0.5f)), cellf);
                struct ggml_tensor *codes = ggml_add(c, far, ggml_mul(c, in, ggml_sub(c, near, far)));
                codes = ggml_concat(c, ggml_reshape_2d(c, codes, kq * nt, ns), p->q_sel_more, 0);
                codes = ggml_reshape_1d(c, codes, (int64_t)p->q_n_sel * ns);
                struct ggml_tensor *src = ggml_view_1d(c, p->q_adm_src, A, (size_t)o * A * sizeof(int32_t));
                struct ggml_tensor *dst = ggml_view_1d(c, p->q_adm_dst, A, (size_t)o * A * sizeof(int64_t));
                struct ggml_tensor *pk = ggml_set_rows(c, s->pool_k, ggml_get_rows_or(c, s->pool_k, Kr, src), dst);
                struct ggml_tensor *pv = ggml_set_rows(c, s->pool_v, ggml_get_rows_or(c, s->pool_v, Vr, src), dst);
                Ks = ggml_reshape_4d(c, ggml_get_rows_or(c, pk, Kr, codes), hd, nkv, p->q_n_sel, ns);
                Vs = ggml_reshape_4d(c, ggml_get_rows_or(c, pv, Vr, codes), hd, nkv, p->q_n_sel, ns);
            } else {
                struct ggml_tensor *cells = ggml_get_rows(c, ggml_reshape_3d(c, p->kv_rows, kq, p->n_kv_rows / kq, ns), t2);
                cells = ggml_concat(c, ggml_reshape_2d(c, cells, kq * nt, ns), p->q_sel_more, 0);
                cells = ggml_reshape_1d(c, cells, (int64_t)p->q_n_sel * ns);
                ggml_format_name(cells, "qsa_cells-%d", il);
                Ks = ggml_reshape_4d(c, ggml_format_name(ggml_get_rows_or(c, Kr, Kr, cells), "qsa_k-%d", il), hd, nkv, p->q_n_sel, ns);
                Vs = ggml_reshape_4d(c, ggml_format_name(ggml_get_rows_or(c, Vr, Vr, cells), "qsa_v-%d", il), hd, nkv, p->q_n_sel, ns);
            }
        } else {
            struct ggml_tensor *rows = ggml_concat(c, ggml_reshape_1d(c, ggml_get_rows(c, p->q_pool_idxs, top), hp->kpool * top->ne[0]), p->q_sel_more, 0);
            Ks = ggml_reshape_3d(c, ggml_get_rows_or(c, Kr, Kr, rows), hd, nkv, p->q_n_sel);
            Vs = ggml_reshape_3d(c, ggml_get_rows_or(c, Vr, Vr, rows), hd, nkv, p->q_n_sel);
        }
        kp = ggml_permute(c, Ks, 0, 2, 1, 3), vp = ggml_permute(c, Vs, 0, 2, 1, 3), mask = p->q_sel_mask;
    }
    struct ggml_tensor *o = off >= 0 || gather || stage ? ggml_flash_attn_ext(c, qp, kp, vp, mask, scale, 0.0f, 0.0f)
                                                       : ggml_flash_attn_ext_rows(c, qp, kp, vp, mask, p->kv_rows, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    ggml_format_name(o, "qsa_out-%d", il);
    o = ggml_mul(c, ggml_reshape_2d(c, o, hd * nh, n), ggml_sigmoid(c, gate));
    return ggml_mul_mat(c, L->wo, o);
}

static struct ggml_tensor *dense(struct ggml_context *c, const ag_layer *L, struct ggml_tensor *x, int il) {
    struct ggml_tensor *up = ggml_mul_mat(c, L->ffn_up, x), *gt = ggml_mul_mat(c, L->ffn_gate, x);
    return ggml_format_name(ggml_mul_mat(c, L->ffn_down, ggml_swiglu_split(c, gt, up)), "ffn_out-%d", il);
}

static struct ggml_tensor *experts_pooled(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, struct ggml_tensor *x, int il) {
    const ag_hparams *hp = &s->m->hp;
    const int64_t n = x->ne[1], ne = hp->n_expert, nu = hp->n_expert_used;
    struct ggml_tensor *probs = ggml_format_name(ggml_soft_max(c, ggml_format_name(ggml_mul_mat(c, L->gate_inp, x), "ffn_moe_logits-%d", il)), "ffn_moe_probs-%d", il);
    struct ggml_tensor *sel = ggml_argsort_top_k(c, probs, (int)nu);
    ggml_format_name(sel, "ffn_moe_topk-%d", il);
    if (!s->esel) s->esel = calloc((size_t)hp->n_layer, sizeof(*s->esel));
    if (s->esel) { ggml_set_output(sel); s->esel[il] = sel; }
    struct ggml_tensor *w = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, ne, n), sel), nu, n);
    w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
    w = ggml_reshape_3d(c, w, 1, nu, n);
    ggml_build_forward_expand(gf, w);
    struct ggml_tensor *codes = ggml_reshape_2d(c, ggml_get_rows(c, s->etab[il], sel), nu, n);
    struct ggml_tensor *x3 = ggml_reshape_3d(c, x, x->ne[0], 1, n);
    struct ggml_tensor *up = ggml_format_name(ggml_mul_mat_id_or(c, s->epool_up, L->up_exps, x3, codes), "ffn_moe_up-%d", il);
    struct ggml_tensor *gt = ggml_mul_mat_id_or(c, s->epool_gate, L->gate_exps, x3, codes);
    struct ggml_tensor *down = ggml_format_name(ggml_mul_mat_id_or(c, s->epool_down, L->down_exps, ggml_swiglu_split(c, gt, up), codes), "ffn_moe_down-%d", il);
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

static void prompt_experts_on_cpu(ag_session *s, struct ggml_cgraph *gf, int il) {
    const char *pc = getenv("AG_EXPERT_PROMPT_CPU");
    if (!pc || strcmp(pc, "1") != 0 || !s->m->cpu || s->n_cpu_pin + 4 > (int)(sizeof(s->cpu_pin) / sizeof(*s->cpu_pin))) return;
    char name[64];
    snprintf(name, sizeof name, "ffn_moe_down-%d", il);
    struct ggml_tensor *down = ggml_graph_get_tensor(gf, name), *glu = down ? down->src[1] : NULL;
    if (!down || !glu || down->op != GGML_OP_MUL_MAT_ID || !glu->src[0] || !glu->src[1]) return;
    s->cpu_pin[s->n_cpu_pin++] = glu->src[0];
    s->cpu_pin[s->n_cpu_pin++] = glu->src[1];
    s->cpu_pin[s->n_cpu_pin++] = glu;
    s->cpu_pin[s->n_cpu_pin++] = down;
}

static void mtp_graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    const ag_hparams *hp = &m->hp;
    const ag_layer *L = m->mtp;
    const int il = hp->n_layer;
    const int64_t n = p->n, E = hp->n_embd, H = hp->hc, HE = E * H;
    p->ple_rows = p->ple_prev = NULL;
    p->q_n_pool = p->q_n_new = p->q_gather = p->q_n_sel = p->q_n_adm = p->q_n_upd = 0;
    p->q_pool_cells = p->q_pool_idxs = p->q_pool_mask = p->q_tail = p->q_new_idxs = p->q_new_rep = p->q_new_pos = NULL;
    p->q_sel_more = p->q_sel_mask = p->q_adm_src = p->q_adm_dst = p->q_upd_idx = p->q_upd_val = NULL;
    struct ggml_tensor *ins[] = {p->kv_rows, p->kv_idxs, p->seq_ids, p->tokens, p->pos, p->mask, p->out_ids};
    for (size_t i = 0; i < sizeof(ins) / sizeof(*ins); i++)
        if (ins[i]) ggml_set_input(ins[i]);
    struct ggml_tensor *e = norm(c, ggml_get_rows(c, m->tok_embd, p->tokens), m->mtp_enorm, hp->eps);
    e = ggml_repeat_4d(c, ggml_reshape_3d(c, e, E, 1, n), E, H, n, 1);
    struct ggml_tensor *hsrc = p->mtp_chain ? ggml_view_2d(c, s->mtp_hid, HE, n, s->mtp_hid->nb[1], 0)
                                            : ggml_view_2d(c, s->hid, HE, n, s->hid->nb[1], (size_t)p->hid_row0 * s->hid->nb[1]);
    struct ggml_tensor *h = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, ggml_cont(c, hsrc), E, H, n), hp->eps), ggml_reshape_2d(c, m->mtp_hnorm, E, H));
    struct ggml_tensor *res = ggml_mul_mat(c, m->mtp_fc, ggml_concat(c, e, h, 0));
    mix_t am = hc_mix(c, hp, res, L->hc_attn_norm, L->hc_attn_dn, L->hc_attn_up, L->hc_attn_down, L->hc_attn_inj, 1, il);
    struct ggml_tensor *cur = attention(s, c, gf, L, il, am.cur, p);
    res = hc_combine(c, hp, res, cur, am.inject);
    mix_t fm = hc_mix(c, hp, res, L->hc_ffn_norm, L->hc_ffn_dn, L->hc_ffn_up, L->hc_ffn_down, L->hc_ffn_inj, 1, il);
    cur = L->ffn_down ? dense(c, L, fm.cur, il) : ag_qwen35_experts(c, gf, L, hp, fm.cur, il);
    res = hc_combine(c, hp, res, cur, fm.inject);
    struct ggml_tensor *flat = ggml_get_rows(c, ggml_reshape_2d(c, res, HE, n), p->out_ids);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_2d(c, flat, HE, 1, flat->nb[1], (size_t)(flat->ne[1] - 1) * flat->nb[1]),
                                           ggml_view_2d(c, s->mtp_hid, HE, 1, s->mtp_hid->nb[1], 0)));
    mix_t hm = hc_mix(c, hp, ggml_reshape_3d(c, flat, E, H, flat->ne[1]), m->mtp_head_norm, m->mtp_head_dn, m->mtp_head_up, NULL, NULL, 0, -1);
    p->logits = ggml_mul_mat(c, m->output, hm.cur);
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

static void graph(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p) {
    const ag_model *m = s->m;
    s->n_cpu_pin = 0;
    const ag_hparams *hp = &m->hp;
    const int64_t n = p->n, E = hp->n_embd, H = hp->hc;
    p->tokens = p->embd_in ? NULL : ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    p->embd = p->embd_in ? ggml_new_tensor_2d(c, GGML_TYPE_F32, E, n) : NULL;
    p->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n);
    p->mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->n_kv_rows, p->n_seq_tokens, 1, p->n_seqs);
    p->out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_out);
    p->kv_rows = p->kv_off >= 0 ? NULL : ggml_new_tensor_2d(c, GGML_TYPE_I32, p->n_kv_rows, p->n_seqs);
    p->kv_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    p->seq_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, p->n_seqs);
    if (p->mtp) { mtp_graph(s, c, gf, p); return; }
    p->ple_rows = hp->ple_heads ? ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)hp->ple_heads * n) : NULL;
    p->ple_prev = hp->ple_heads ? ggml_new_tensor_2d(c, GGML_TYPE_F32, hp->ple_ngram - 1, p->n_seqs) : NULL;
    p->q_n_pool = hp->kpool > 0 ? n_pool_of(s, p) : 0;
    p->q_n_new = hp->kpool > 0 ? p->n_seqs * (p->n_seq_tokens / hp->kpool + 1) : 0;
    if (p->q_n_pool) {
        const int64_t kp = hp->kpool, nst = p->n_seq_tokens, ns = p->n_seqs;
        p->q_pool_cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)p->q_n_pool * ns);
        p->q_pool_idxs = ggml_new_tensor_2d(c, GGML_TYPE_I32, kp, p->q_n_pool);
        p->q_pool_mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->q_n_pool, nst, 1, ns);
        p->q_tail = ggml_new_tensor_4d(c, GGML_TYPE_I32, kp - 1, nst, 1, ns);
        p->q_new_idxs = ggml_new_tensor_1d(c, GGML_TYPE_I32, kp * p->q_n_new);
        p->q_new_rep = ggml_new_tensor_1d(c, GGML_TYPE_I64, p->q_n_new);
        p->q_new_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * (int64_t)p->q_n_new);
    }
    p->q_gather = p->q_n_pool ? gather_on(s, p) : 0;
    p->q_sel_more = p->q_sel_mask = NULL;
    p->q_n_sel = 0;
    p->q_adm_src = p->q_adm_dst = NULL;
    p->q_n_adm = 0;
    p->q_upd_idx = p->q_upd_val = NULL;
    p->q_n_upd = 0;
    if (p->q_gather) {
        const int pooled = s->pool_k && s->tab && p->kv_off < 0;
        p->q_n_sel = (int)GGML_PAD(hp->idx_topk + hp->kpool - 1, 256);
        p->q_sel_more = ggml_new_tensor_2d(c, pooled ? GGML_TYPE_F32 : GGML_TYPE_I32, p->q_n_sel - hp->idx_topk, p->n_seqs);
        p->q_sel_mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, p->q_n_sel, 1, 1, p->n_seqs);
        if (pooled) {
            int nsp = 0;
            for (int l = 0; l < hp->n_layer; l++) nsp += s->tab[l] != NULL;
            p->q_n_adm = hp->kpool * AG_ADM_BLOCKS;
            p->q_adm_src = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)p->q_n_adm * nsp);
            p->q_adm_dst = ggml_new_tensor_1d(c, GGML_TYPE_I64, (int64_t)p->q_n_adm * nsp);
            p->q_n_upd = AG_UPD;
            p->q_upd_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, (int64_t)p->q_n_upd * nsp);
            p->q_upd_val = ggml_new_tensor_1d(c, GGML_TYPE_F32, (int64_t)p->q_n_upd * nsp);
        }
    }
    struct ggml_tensor *ins[] = {p->kv_rows, p->kv_idxs, p->seq_ids, p->tokens, p->embd, p->pos, p->mask, p->out_ids, p->ple_rows, p->ple_prev,
                                 p->q_pool_cells, p->q_pool_idxs, p->q_pool_mask, p->q_tail, p->q_new_idxs, p->q_new_rep, p->q_new_pos,
                                 p->q_sel_more, p->q_sel_mask, p->q_adm_src, p->q_adm_dst, p->q_upd_idx, p->q_upd_val};
    for (size_t i = 0; i < sizeof(ins) / sizeof(*ins); i++)
        if (ins[i]) ggml_set_input(ins[i]);

    struct ggml_tensor *emb = NULL;
    if (p->ple_rows) {
        emb = ggml_set_name(ggml_reshape_2d(c, ggml_get_rows(c, m->ple_table, p->ple_rows), (int64_t)hp->ple_dim * hp->ple_heads, n), "ple_embd");
        ggml_build_forward_expand(gf, emb);
    }
    struct ggml_tensor *x = p->embd ? p->embd : ggml_get_rows(c, m->tok_embd, p->tokens);
    ggml_build_forward_expand(gf, x);
    struct ggml_tensor *res = ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n), E, H, n, 1);
    ggml_build_forward_expand(gf, res);
    for (int il = 0; il < hp->n_layer; il++) {
        const ag_layer *L = &m->layers[il];
        struct ggml_tensor *rows = L->recurrent ? rows_of(s, c, p, il) : NULL;
        if (il == hp->ple_layer) res = ggml_format_name(ple(s, c, gf, L, il, res, emb, p, rows), "ple_out-%d", il);
        mix_t am = hc_mix(c, hp, res, L->hc_attn_norm, L->hc_attn_dn, L->hc_attn_up, L->hc_attn_down, L->hc_attn_inj, 1, il);
        ggml_format_name(am.cur, "hc_mixed-%d", il);
        ggml_build_forward_expand(gf, am.cur);
        struct ggml_tensor *cur = L->recurrent ? ggml_format_name(delta_net(s, c, gf, L, il, am.cur, p, rows), "linear_attn_out-%d", il)
                                               : ggml_format_name(attention(s, c, gf, L, il, am.cur, p), "attn_output-%d", il);
        if (il == hp->n_layer - 1 && !s->hid) {
            cur = ggml_get_rows(c, cur, p->out_ids);
            am.inject = ggml_get_rows(c, am.inject, p->out_ids);
            res = ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_2d(c, res, E * H, res->ne[2]), p->out_ids), E, H, p->n_out);
        }
        res = ggml_format_name(hc_combine(c, hp, res, cur, am.inject), "hc_combine-%d", il);
        mix_t fm = hc_mix(c, hp, res, L->hc_ffn_norm, L->hc_ffn_dn, L->hc_ffn_up, L->hc_ffn_down, L->hc_ffn_inj, 1, il);
        ggml_format_name(fm.cur, "hc_mixed-%d", il);
        cur = L->ffn_down ? dense(c, L, fm.cur, il)
            : p->n == 1 && layer_pooled(s, L, il) ? experts_pooled(s, c, gf, L, fm.cur, il)
            : ag_qwen35_experts(c, gf, L, hp, fm.cur, il);
        if (p->n > 1 && !L->ffn_down && layer_pooled(s, L, il)) {
            keep_picks(s, gf, il);
            prompt_experts_on_cpu(s, gf, il);
        }
        res = ggml_format_name(hc_combine(c, hp, res, cur, fm.inject), "l_last-%d", il);
    }
    if (s->hid) {
        struct ggml_tensor *flat = ggml_reshape_2d(c, res, E * H, n);
        ggml_build_forward_expand(gf, ggml_cpy(c, flat, ggml_view_2d(c, s->hid, E * H, n, s->hid->nb[1], 0)));
        res = ggml_reshape_3d(c, ggml_get_rows(c, flat, p->out_ids), E, H, p->n_out);
    }
    mix_t hm = hc_mix(c, hp, res, m->hc_head_norm, m->hc_head_dn, m->hc_head_up, NULL, NULL, 0, -1);
    p->logits = ggml_set_name(ggml_mul_mat(c, m->output, ggml_set_name(hm.cur, "result_norm")), "result_output");
    ggml_set_output(p->logits);
    ggml_build_forward_expand(gf, p->logits);
}

static int64_t cell_at(const ag_session *s, const ag_pass *p, int slot, int pos) {
    return p->kv_off >= 0 ? (int64_t)p->kv_off + pos : (int64_t)s->blocks[slot * s->n_blocks + pos / AG_BLOCK] * AG_BLOCK + pos % AG_BLOCK;
}

static void qsa_inputs(ag_session *s, ag_pass *p) {
    const ag_hparams *hp = &s->m->hp;
    const int kp = hp->kpool, NP = p->q_n_pool, ns = p->n_seqs, nst = p->n_seq_tokens, NN = p->q_n_new, rows = p->n_kv_rows;
    int32_t *pcell = malloc(sizeof(int32_t) * (size_t)NP * ns), *pidx = malloc(sizeof(int32_t) * (size_t)kp * NP);
    ggml_fp16_t *pmask = malloc(sizeof(ggml_fp16_t) * (size_t)NP * nst * ns);
    int32_t *tail = malloc(sizeof(int32_t) * (size_t)(kp - 1) * nst * ns), *nidx = malloc(sizeof(int32_t) * (size_t)kp * NN), *npos = calloc((size_t)4 * NN, sizeof(int32_t));
    int64_t *nrep = malloc(sizeof(int64_t) * (size_t)NN);
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
    for (int j = 0; j < NP; j++)
        for (int k = 0; k < kp; k++) pidx[(size_t)j * kp + k] = j * kp + kp - 1 < rows ? j * kp + k : rows;
    int i_new = 0;
    const int64_t dummy = cell_at(s, p, p->seqs[0], s->past[p->seqs[0]]);
    for (int q = 0; q < ns; q++) {
        const int sl = p->seqs[q], past = s->past[sl], used = past + nst, nb = used / kp;
        for (int j = 0; j < NP; j++) pcell[(size_t)q * NP + j] = (int32_t)(j < nb ? cell_at(s, p, sl, j * kp + kp - 1) : dummy);
        for (int j = past / kp; j < nb; j++)
            if (j * kp + kp - 1 >= past) {
                for (int k = 0; k < kp; k++) nidx[(size_t)i_new * kp + k] = (int32_t)cell_at(s, p, sl, j * kp + k);
                nrep[i_new] = cell_at(s, p, sl, j * kp + kp - 1);
                npos[0 * NN + i_new] = npos[3 * NN + i_new] = j * kp;
                i_new++;
            }
        for (int t = 0; t < nst; t++) {
            const int pos = past + t, nv = (pos + 1) / kp < nb ? (pos + 1) / kp : nb, n_tail = (pos + 1) % kp;
            ggml_fp16_t *row = pmask + ((size_t)q * nst + t) * NP;
            for (int j = 0; j < NP; j++) row[j] = j < nv ? keep : drop;
            int32_t *tr = tail + ((size_t)q * nst + t) * (kp - 1);
            for (int k = 0; k < kp - 1; k++) tr[k] = k < n_tail ? pos - k : rows;
        }
    }
    for (; i_new < NN; i_new++) {
        for (int k = 0; k < kp; k++) nidx[(size_t)i_new * kp + k] = (int32_t)dummy;
        nrep[i_new] = s->n_cells;
    }
    if (p->q_gather && p->q_sel_more && p->q_sel_more->buffer) {
        const int n_more = p->q_n_sel - hp->idx_topk;
        int32_t *more = calloc((size_t)n_more * ns, sizeof(int32_t));
        ggml_fp16_t *smask = malloc(sizeof(ggml_fp16_t) * (size_t)p->q_n_sel * ns);
        for (int q = 0; q < ns; q++) {
            const int sl = p->seqs[q], pos = s->past[sl], n_tail = (pos + 1) % kp;
            int32_t *mq = more + (size_t)q * n_more;
            ggml_fp16_t *kq = smask + (size_t)q * p->q_n_sel;
            for (int i = 0; i < p->q_n_sel; i++) kq[i] = i < hp->idx_topk ? keep : drop;
            const int32_t pad = p->kv_off >= 0 ? 0 : (int32_t)cell_at(s, p, sl, pos);
            for (int k = 0; k < n_more; k++) mq[k] = pad;
            for (int k = 0; k < n_tail && k < n_more; k++)
                mq[k] = (int32_t)(p->kv_off >= 0 ? pos - k : cell_at(s, p, sl, pos - k)), kq[hp->idx_topk + k] = keep;
            if (p->q_adm_src)
                for (int k = 0; k < n_more; k++) mq[k] = k < n_tail ? -mq[k] - 1 : 0;
        }
        if (p->q_sel_more->type == GGML_TYPE_F32) {
            float *f = (float *)more;
            for (size_t i = 0; i < (size_t)n_more * ns; i++) f[i] = (float)more[i];
        }
        ggml_backend_tensor_set(p->q_sel_more, more, 0, ggml_nbytes(p->q_sel_more));
        ggml_backend_tensor_set(p->q_sel_mask, smask, 0, ggml_nbytes(p->q_sel_mask));
        free(more), free(smask);
    }
    if (p->q_gather && p->q_adm_src && p->q_adm_src->buffer) {
        if (!s->qpool) s->qpool = pool_new(s);
        struct ag_qsa_pool *q = s->qpool;
        const int A = p->q_n_adm, nsp = (int)(p->q_adm_src->ne[0] / A);
        int32_t *src = malloc(sizeof(int32_t) * (size_t)A * nsp);
        int64_t *dst = malloc(sizeof(int64_t) * (size_t)A * nsp);
        const int dump = q ? q->n * kp : 0;
        for (int i = 0; i < A * nsp; i++) src[i] = dump + i % kp, dst[i] = dump + i % kp;
        const int U = p->q_n_upd;
        int64_t *ui = malloc(sizeof(int64_t) * (size_t)U * nsp);
        float *uv = malloc(sizeof(float) * (size_t)U * nsp);
        const int64_t udump = q ? (int64_t)q->nblk * q->nsl : 0;
        for (int i = 0; ui && uv && i < U * nsp; i++) ui[i] = udump, uv[i] = -1.0f;
        for (int o = 0; q && o < nsp && o < q->nsp; o++) {
            for (int j = 0; j < q->n_adm[o]; j++)
                for (int k = 0; k < kp; k++) {
                    const int sl = q->adm_s[o * AG_ADM_BLOCKS + j], pos = q->adm_b[o * AG_ADM_BLOCKS + j] * kp + k;
                    src[(size_t)o * A + j * kp + k] = (int32_t)(-((int64_t)s->blocks[sl * s->n_blocks + pos / AG_BLOCK] * AG_BLOCK + pos % AG_BLOCK) - 1);
                    dst[(size_t)o * A + j * kp + k] = (int64_t)q->adm_x[o * AG_ADM_BLOCKS + j] * kp + k;
                }
            for (int j = 0; ui && uv && j < q->n_upd[o]; j++) ui[(size_t)o * U + j] = q->upd_i[o * AG_UPD + j], uv[(size_t)o * U + j] = q->upd_v[o * AG_UPD + j];
            q->n_adm[o] = q->n_upd[o] = 0;
        }
        ggml_backend_tensor_set(p->q_adm_src, src, 0, ggml_nbytes(p->q_adm_src));
        ggml_backend_tensor_set(p->q_adm_dst, dst, 0, ggml_nbytes(p->q_adm_dst));
        if (ui && uv && p->q_upd_idx->buffer) {
            ggml_backend_tensor_set(p->q_upd_idx, ui, 0, ggml_nbytes(p->q_upd_idx));
            ggml_backend_tensor_set(p->q_upd_val, uv, 0, ggml_nbytes(p->q_upd_val));
        }
        free(src), free(dst), free(ui), free(uv);
    }
    struct ggml_tensor *const ts[] = {p->q_pool_cells, p->q_pool_idxs, p->q_pool_mask, p->q_tail, p->q_new_idxs, p->q_new_rep, p->q_new_pos};
    const void *const ds[] = {pcell, pidx, pmask, tail, nidx, nrep, npos};
    static const char *const names[] = {"pool_cells", "pool_idxs", "pool_mask", "tail", "new_idxs", "new_rep", "new_pos"};
    for (int i = 0; i < 7; i++) {
        if (ts[i]->buffer) ggml_backend_tensor_set(ts[i], ds[i], 0, ggml_nbytes(ts[i]));
        else if (getenv("AG_SAY_PASSES")) fprintf(stderr, "qsa: its %s is read by no op of this pass\n", names[i]);
    }
    free(pcell), free(pidx), free(pmask), free(tail), free(nidx), free(npos), free(nrep);
}

static void inputs(ag_session *s, ag_pass *p, const int32_t *tokens) {
    const ag_hparams *hp = &s->m->hp;
    if (s->epool_up && s->etab && !s->epool) s->epool = expert_pool_new(s);
    if (p->n == 1 && s->epool && !s->epool->warm) expert_pool_warm(s);
    if (p->q_n_pool && p->q_pool_cells) qsa_inputs(s, p);
    if (!p->ple_rows) return;
    const int ns = p->n_seqs, nst = p->n_seq_tokens, NH = hp->ple_heads, G = hp->ple_per_gram, NG = hp->ple_ngram, NP = NG - 1;
    const int64_t eos = hp->ple_eos;
    struct ggml_tensor *cv = s->conv[hp->ple_layer];
    const size_t at = sizeof(float) * (size_t)((hp->ssm_d_conv - 1) * conv_dim_of(hp) + ple_hist(hp) * hp->hc * hp->n_embd);
    int32_t *rows = malloc(sizeof(int32_t) * (size_t)NH * (size_t)p->n);
    float *prev_out = malloc(sizeof(float) * (size_t)NP * (size_t)ns);
    for (int q = 0; q < ns; q++) {
        float pf[3] = {0};
        ggml_backend_tensor_get(cv, pf, (size_t)p->seqs[q] * cv->nb[1] + at, sizeof(float) * (size_t)NP);
        int64_t stored[3];
        for (int k = 0; k < NP; k++) stored[k] = pf[k] > 0.5f ? (int64_t)lroundf(pf[k]) - 1 : -1;
        if (p->snap && ns == 1)
            for (int k = 0; k < NP && k < 8; k++) s->ple_prev_keep[k] = pf[k];
        const int32_t *tq = tokens ? tokens + (size_t)q * nst : NULL;
#define TOK(j) (tq ? (int64_t)tq[j] : (int64_t)hp->ple_img)
        for (int j = 0; j < nst; j++) {
            int64_t ctx[4];
            ctx[0] = TOK(j);
            int cut = 0;
            for (int b = 1; b < NG; b++) {
                const int64_t t = cut ? -1 : j - b >= 0 ? TOK(j - b) : stored[NP - (b - j)];
                cut = cut || t < 0 || t == eos;
                ctx[b] = cut ? eos : t;
            }
            for (int k = 2; k <= NG; k++) {
                uint64_t mixed = (uint64_t)ctx[0] * hp->ple_mult[0];
                for (int b = 1; b < k; b++) mixed ^= (uint64_t)ctx[b] * hp->ple_mult[b];
                for (int g = 0; g < G; g++) {
                    const int h = (k - 2) * G + g;
                    rows[((size_t)q * nst + j) * NH + h] = (int32_t)(mixed % hp->ple_voc[h] + hp->ple_off[h]);
                }
            }
        }
        for (int k = 0; k < NP; k++) {
            const int j = nst - NP + k;
            const int64_t t = j >= 0 ? TOK(j) : stored[NP + j];
            prev_out[(size_t)q * NP + k] = t >= 0 ? (float)(t + 1) : 0.0f;
        }
#undef TOK
    }
    ggml_backend_tensor_set(p->ple_rows, rows, 0, sizeof(int32_t) * (size_t)NH * (size_t)p->n);
    ggml_backend_tensor_set(p->ple_prev, prev_out, 0, sizeof(float) * (size_t)NP * (size_t)ns);
    free(rows), free(prev_out);
}

static int keep(ag_session *s, int slot, int n, int keep_n) {
    const ag_hparams *hp = &s->m->hp;
    if (!hp->ple_heads || !s->ple_snap) return 0;
    const int il = hp->ple_layer, NP = hp->ple_ngram - 1;
    const int64_t HE = (int64_t)hp->hc * hp->n_embd, hist = ple_hist(hp), at = (hp->ssm_d_conv - 1) * conv_dim_of(hp);
    struct ggml_tensor *cv = s->conv[il];
    struct ggml_context *c = ggml_init((struct ggml_init_params){ggml_tensor_overhead() * 8 + ggml_graph_overhead(), NULL, true});
    struct ggml_cgraph *gf = ggml_new_graph(c);
    struct ggml_tensor *a = ggml_view_2d(c, s->ple_snap, hist, HE, ggml_row_size(s->ple_snap->type, hist + n), ggml_row_size(s->ple_snap->type, keep_n));
    struct ggml_tensor *b = ggml_view_2d(c, cv, hist, HE, ggml_row_size(cv->type, hist), (size_t)slot * cv->nb[1] + ggml_row_size(cv->type, at));
    ggml_backend_view_init(a);
    ggml_backend_view_init(b);
    struct ggml_tensor *cp = ggml_cpy(c, a, b);
    ggml_backend_view_init(cp);
    ggml_build_forward_expand(gf, cp);
    const enum ggml_status st = ggml_backend_graph_compute(s->m->card, gf);
    ggml_free(c);
    if (st != GGML_STATUS_SUCCESS) return -1;
    float seq[8 + AG_SNAP_MOST], last[8];
    int ns = 0;
    for (int k = 0; k < NP && k < 8; k++) seq[ns++] = s->ple_prev_keep[k];
    for (int k = 0; k < keep_n; k++) seq[ns++] = (float)(s->check_tok[k] + 1);
    for (int k = 0; k < NP && k < 8; k++) last[k] = seq[ns - NP + k];
    ggml_backend_tensor_set(cv, last, (size_t)slot * cv->nb[1] + ggml_row_size(cv->type, at + hist * HE), sizeof(float) * (size_t)NP);
    return 0;
}

int ag_qwen4exp_mtp_load(ag_model *m, const char *path, char *why, size_t len) {
    const ag_hparams *hp = &m->hp;
    const int mb = hp->n_layer;
    struct ggml_context *meta = NULL;
    struct gguf_init_params gp = {true, &meta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { ag_say(why, len, "%s could not be read as a GGUF file", path); return -1; }
    const int64_t ak = gguf_find_key(g, "general.architecture");
    if (ak < 0 || strcmp(gguf_get_val_str(g, ak), "qwen4exp")) { ag_say(why, len, "%s is not Qwen 4's MTP layer", path); gguf_free(g); ggml_free(meta); return -1; }
    char pre[32];
    snprintf(pre, sizeof(pre), "blk.%d.", mb);
    const int64_t nt = gguf_get_n_tensors(g);
    m->mtp_ctx = ggml_init((struct ggml_init_params){ggml_tensor_overhead() * (size_t)(nt + 2), NULL, true});
    int nw = 0;
    for (int64_t i = 0; i < nt; i++)
        if (!strncmp(gguf_get_tensor_name(g, i), pre, strlen(pre))) {
            struct ggml_tensor *d = ggml_dup_tensor(m->mtp_ctx, ggml_get_tensor(meta, gguf_get_tensor_name(g, i)));
            ggml_set_name(d, gguf_get_tensor_name(g, i));
            nw++;
        }
    if (!nw) { ag_say(why, len, "%s holds no block %d", path, mb); gguf_free(g); ggml_free(meta); return -1; }
    ggml_backend_buffer_type_t bt[2] = {ggml_backend_get_default_buffer_type(m->card), m->card_dev ? ggml_backend_dev_host_buffer_type(m->card_dev) : NULL};
    if (!bt[1]) bt[1] = ggml_backend_cpu_buffer_type();
    size_t need[2] = {ggml_backend_buft_get_alignment(bt[0]), ggml_backend_buft_get_alignment(bt[1])};
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->mtp_ctx); t; t = ggml_get_next_tensor(m->mtp_ctx, t)) {
        const int b = strstr(t->name, "_exps.") != NULL;
        need[b] += GGML_PAD(ggml_backend_buft_get_alloc_size(bt[b], t), ggml_backend_buft_get_alignment(bt[b]));
    }
    m->mtp_buf = ggml_backend_buft_alloc_buffer(bt[0], need[0]);
    m->mtp_mem_buf = ggml_backend_buft_alloc_buffer(bt[1], need[1]);
    if (!m->mtp_buf || !m->mtp_mem_buf) { ag_say(why, len, "no room for the MTP layer (%.2f GiB on the card, %.2f GiB in memory)", need[0] / 1073741824.0, need[1] / 1073741824.0); gguf_free(g); ggml_free(meta); return -1; }
    ggml_backend_buffer_set_usage(m->mtp_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(m->mtp_mem_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    struct ggml_tallocr ta[2] = {ggml_tallocr_new(m->mtp_buf), ggml_tallocr_new(m->mtp_mem_buf)};
    FILE *f = fopen(path, "rb");
    void *tmp = NULL;
    size_t tmp_n = 0;
    int rc = f ? 0 : -1;
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->mtp_ctx); t && rc == 0; t = ggml_get_next_tensor(m->mtp_ctx, t)) {
        if (ggml_tallocr_alloc(&ta[strstr(t->name, "_exps.") != NULL], t) != GGML_STATUS_SUCCESS) { rc = -1; break; }
        const int64_t ti = gguf_find_tensor(g, t->name);
        const size_t nb = ggml_nbytes(t);
        if (nb > tmp_n) { free(tmp); tmp = malloc(nb); tmp_n = nb; }
        if (!tmp || fseeko(f, (off_t)(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti)), SEEK_SET) != 0 || fread(tmp, 1, nb, f) != nb) { rc = -1; break; }
        ggml_backend_tensor_set(t, tmp, 0, nb);
    }
    free(tmp);
    if (f) fclose(f);
    gguf_free(g);
    ggml_free(meta);
    if (rc != 0) { ag_say(why, len, "%s's MTP layer could not be read into its buffers", path); return -1; }
#define MT(name) ({ char _n[96]; snprintf(_n, sizeof(_n), "blk.%d.%s", mb, name); ggml_get_tensor(m->mtp_ctx, _n); })
    ag_layer *L = calloc(1, sizeof(*L));
    L->hc_attn_norm = MT("hc_attn_norm.weight"), L->hc_attn_up = MT("hc_attn_up.weight"), L->hc_attn_dn = MT("hc_attn_down_inject.weight");
    L->hc_ffn_norm = MT("hc_ffn_norm.weight"), L->hc_ffn_up = MT("hc_ffn_up.weight"), L->hc_ffn_dn = MT("hc_ffn_down_inject.weight");
    L->wq = MT("attn_q.weight"), L->wk = MT("attn_k.weight"), L->wv = MT("attn_v.weight"), L->wo = MT("attn_output.weight");
    L->q_norm = MT("attn_q_norm.weight"), L->k_norm = MT("attn_k_norm.weight");
    L->gate_inp = MT("ffn_gate_inp.weight"), L->gate_exps = MT("ffn_gate_exps.weight"), L->up_exps = MT("ffn_up_exps.weight");
    L->down_exps = MT("ffn_down_exps.weight"), L->gate_inp_shexp = MT("ffn_gate_inp_shexp.weight"), L->gate_shexp = MT("ffn_gate_shexp.weight");
    L->up_shexp = MT("ffn_up_shexp.weight"), L->down_shexp = MT("ffn_down_shexp.weight");
    m->mtp_fc = MT("nextn.eh_proj.weight"), m->mtp_enorm = MT("nextn.enorm.weight"), m->mtp_hnorm = MT("nextn.hnorm.weight");
    m->mtp_head_norm = MT("nextn.hc_head_norm.weight"), m->mtp_head_dn = MT("nextn.hc_head_down.weight"), m->mtp_head_up = MT("nextn.hc_head_up.weight");
#undef MT
    const int64_t E = hp->n_embd, HE = (int64_t)hp->hc * E;
    if (!L->hc_attn_dn || !L->hc_ffn_dn || !L->wq || !L->wo || !L->gate_exps || !L->down_shexp || !m->mtp_fc || !m->mtp_head_up ||
        m->mtp_fc->ne[0] != 2 * E || m->mtp_fc->ne[1] != E || m->mtp_hnorm->ne[0] != HE || L->gate_exps->ne[2] != hp->n_expert) {
        ag_say(why, len, "%s's MTP layer does not fit this Qwen 4 (its parts or its sizes)", path);
        free(L);
        return -1;
    }
    m->mtp = L;
    return 0;
}

const ag_family ag_family_qwen4exp = {"qwen4exp", bind, state, graph, inputs, shape, 1, after, keep};
