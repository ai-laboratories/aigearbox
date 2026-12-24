#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "ggml.h"
#include "gguf.h"
#include "quantize.h"

enum { FT_Q4_0 = 2, FT_Q4_1 = 3, FT_Q8_0 = 7, FT_Q5_0 = 8, FT_Q5_1 = 9, FT_Q4_K_S = 14, FT_Q4_K_M = 15, FT_Q5_K_S = 16, FT_Q5_K_M = 17,
       FT_Q6_K = 18 };

static const struct { const char *name; int ftype; enum ggml_type type; } KINDS[] = {
    {"Q4_0", FT_Q4_0, GGML_TYPE_Q4_0},       {"Q4_1", FT_Q4_1, GGML_TYPE_Q4_1},     {"Q5_0", FT_Q5_0, GGML_TYPE_Q5_0},
    {"Q5_1", FT_Q5_1, GGML_TYPE_Q5_1},       {"Q8_0", FT_Q8_0, GGML_TYPE_Q8_0},     {"Q4_K", FT_Q4_K_M, GGML_TYPE_Q4_K},
    {"Q4_K_S", FT_Q4_K_S, GGML_TYPE_Q4_K},   {"Q4_K_M", FT_Q4_K_M, GGML_TYPE_Q4_K}, {"Q5_K", FT_Q5_K_M, GGML_TYPE_Q5_K},
    {"Q5_K_S", FT_Q5_K_S, GGML_TYPE_Q5_K},   {"Q5_K_M", FT_Q5_K_M, GGML_TYPE_Q5_K}, {"Q6_K", FT_Q6_K, GGML_TYPE_Q6_K}};

enum { CAT_TOKEN_EMBD, CAT_ATTN_Q, CAT_ATTN_V, CAT_ATTN_K, CAT_ATTN_QKV, CAT_ATTN_KV_B, CAT_ATTN_OUTPUT, CAT_ATTN_GATE, CAT_FFN_UP,
       CAT_FFN_GATE, CAT_FFN_DOWN, CAT_FFN_LATENT, CAT_OUTPUT, CAT_OTHER };

typedef struct {
    struct ggml_tensor *t;
    size_t offs;
    int layer;
    int cat;
    int allows;
    enum ggml_type to;
} qtensor;

typedef struct {
    char arch[64];
    int ftype;
    int n_layer_all;
    int n_expert;
    int is_70b;
    int tied;
    int n_attention_wv, i_attention_wv, n_ffn_down, i_ffn_down, n_ffn_gate, i_ffn_gate, n_ffn_up, i_ffn_up, n_fallback;
} qstate;

static int has(const char *s, const char *sub) { return strstr(s, sub) != NULL; }
static int starts(const char *s, const char *p) { return strncmp(s, p, strlen(p)) == 0; }
static int arch_is(const qstate *qs, const char *a) { return strcmp(qs->arch, a) == 0; }

static size_t rfind(const char *s, const char *sub) {
    const size_t n = strlen(s), m = strlen(sub);
    if (m > n) return SIZE_MAX;
    for (size_t i = n - m + 1; i-- > 0;)
        if (!memcmp(s + i, sub, m)) return i;
    return SIZE_MAX;
}

static int64_t kv_int(const struct gguf_context *g, const char *key, int64_t def) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    enum gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_ARRAY) {
        t = gguf_get_arr_type(g, id);
        if (!gguf_get_arr_n(g, id) || t == GGUF_TYPE_STRING || t == GGUF_TYPE_ARRAY) return def;
        const void *p = gguf_get_arr_data(g, id);
        switch (t) {
            case GGUF_TYPE_UINT8: return *(const uint8_t *)p;
            case GGUF_TYPE_INT8: return *(const int8_t *)p;
            case GGUF_TYPE_UINT16: return *(const uint16_t *)p;
            case GGUF_TYPE_INT16: return *(const int16_t *)p;
            case GGUF_TYPE_UINT32: return *(const uint32_t *)p;
            case GGUF_TYPE_INT32: return *(const int32_t *)p;
            case GGUF_TYPE_UINT64: return (int64_t)*(const uint64_t *)p;
            case GGUF_TYPE_INT64: return *(const int64_t *)p;
            default: return def;
        }
    }
    switch (t) {
        case GGUF_TYPE_UINT8: return gguf_get_val_u8(g, id);
        case GGUF_TYPE_INT8: return gguf_get_val_i8(g, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, id);
        case GGUF_TYPE_INT16: return gguf_get_val_i16(g, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32: return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return (int64_t)gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64: return gguf_get_val_i64(g, id);
        default: return def;
    }
}

static int category(const char *n) {
    if (!strcmp(n, "output.weight")) return CAT_OUTPUT;
    if (!strcmp(n, "token_embd.weight") || !strcmp(n, "per_layer_token_embd.weight")) return CAT_TOKEN_EMBD;
    if (has(n, "attn_qkv.weight") || has(n, "attn_qkv_gate.weight")) return CAT_ATTN_QKV;
    if (has(n, "attn_kv_b.weight")) return CAT_ATTN_KV_B;
    if (has(n, "attn_v.weight")) return CAT_ATTN_V;
    if (has(n, "attn_k.weight")) return CAT_ATTN_K;
    if (has(n, "attn_q.weight")) return CAT_ATTN_Q;
    if (has(n, "attn_output.weight")) return CAT_ATTN_OUTPUT;
    if (has(n, "ffn_up")) return CAT_FFN_UP;
    if (has(n, "ffn_gate")) return CAT_FFN_GATE;
    if (has(n, "ffn_latent")) return CAT_FFN_LATENT;
    if (has(n, "attn_gate.weight")) return CAT_ATTN_GATE;
    if (has(n, "ffn_down")) return CAT_FFN_DOWN;
    return CAT_OTHER;
}

static int is_attn_v(int cat) { return cat == CAT_ATTN_V || cat == CAT_ATTN_QKV || cat == CAT_ATTN_KV_B; }

static int any_in(const char *name, const char *const *parts) {
    for (; *parts; parts++)
        if (has(name, *parts)) return 1;
    return 0;
}

static int allows(const qstate *qs, const struct ggml_tensor *t) {
    static const char *const NEVER[] = {"_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight", "engram_gate.weight", "altup",
        "laurel", "per_layer_model_proj", "ssm_conv1d", "shortconv.conv.weight", "conv2d_spatial.weight", "conv_dw", "indexer.k_proj.weight",
        "indexer.q_proj.weight", "time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight", "time_mix_w2.weight",
        "time_mix_v0.weight", "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_a0.weight", "time_mix_a1.weight", "time_mix_a2.weight",
        "time_mix_g1.weight", "time_mix_g2.weight", "time_mix_decay_w1.weight", "time_mix_decay_w2.weight", "time_mix_lerp_fused.weight",
        "attn_rel_b.weight", ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_", ".rel_pos", ".patch_embd", ".patch_merger",
        "a.rvq.codebook", "mm.a.code_embd", NULL};
    static const char *const HY_V4_FLASH[] = {"engram_kv_b.weight", "engram_hc_scale.weight", "indexer_compressor_ape.weight", NULL};
    static const char *const LIMITE[] = {"attn_gate.weight", "attn_ve_gate.weight", "mudd_", NULL};
    static const char *const INKLING2[] = {"_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight", ".loop_", NULL};
    static const char *const ZAYA1[] = {"ffn_router_", "cca_conv_grp", NULL};
    static const char *const METIS16[] = {"stream_embd", "attn_pass_lora", "ffn_exp_embd", "hc_", NULL};
    static const char *const KIMI_K31[] = {"indexer.attn_q_b", "indexer.attn_k", "indexer.proj", NULL};
    static const char *const GLM5_NEXT[] = {"hc_", "indexer.attn_q_b", "indexer.attn_k", "indexer.proj", "indexer_compressor_gate",
        "indexer_compressor_ape", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_g_a.weight", "ssm_g_b.weight", "ssm_beta.weight",
        "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight", NULL};
    static const char *const RAON1[] = {"hc_", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_beta.weight", "ssm_rda.weight", NULL};
    if (ggml_n_dims(t) < 2) return 0;
    const char *n = t->name;
    if (rfind(n, "weight") != strlen(n) - 6) return 0;
    if (any_in(n, NEVER)) return 0;
    if (!strcmp(n, "position_embd.weight") || !strcmp(n, "token_types.weight")) return 0;
    if (starts(n, "a.conv1d.") || starts(n, "a.gen.wav.quant.")) return 0;
    if (arch_is(qs, "hy_v4_flash") && any_in(n, HY_V4_FLASH)) return 0;
    if (arch_is(qs, "limite") && any_in(n, LIMITE)) return 0;
    if ((arch_is(qs, "inkling2") || arch_is(qs, "inkling2_loop")) && any_in(n, INKLING2)) return 0;
    if (arch_is(qs, "zaya1") && any_in(n, ZAYA1)) return 0;
    if (arch_is(qs, "metis16") && (starts(n, "depth_mem_") || starts(n, "cont_") || any_in(n, METIS16))) return 0;
    if (arch_is(qs, "kimi-k31") && any_in(n, KIMI_K31)) return 0;
    if (arch_is(qs, "glm5-next") && any_in(n, GLM5_NEXT)) return 0;
    if (arch_is(qs, "xing4_0") && has(n, "hc_")) return 0;
    if (arch_is(qs, "raon1") && any_in(n, RAON1)) return 0;
    if (arch_is(qs, "vllm-decision2") && starts(n, "decision.")) return 0;
    return 1;
}

static double bits_per_weight(enum ggml_type t) { return 8.0 * ggml_type_size(t) / ggml_blck_size(t); }

static int use_more_bits(int i_layer, int n_layers) {
    return i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2;
}

static int layer_info(const qstate *qs, int i_layer, int n_layer, const char *name) {
    if (qs->n_expert > 1) {
        if (sscanf(name, "blk.%d.", &i_layer) != 1) { fprintf(stderr, "Error: the layer of tensor %s cannot be read from its name\n", name); return -1; }
        if (i_layer < 0 || i_layer >= n_layer) { fprintf(stderr, "Error: tensor %s names layer %d, past the model's %d\n", name, i_layer, n_layer); return -1; }
    }
    return i_layer;
}

static enum ggml_type type_for(qstate *qs, enum ggml_type new_type, const struct ggml_tensor *t, int cat) {
    const char *name = t->name;
    const int ftype = qs->ftype, falcon = arch_is(qs, "falcon");
    if (arch_is(qs, "glm5-next") && (has(name, "attn_q_a") || has(name, "attn_q_b") || has(name, "nextn.eh_proj")) &&
        new_type != GGML_TYPE_F32 && new_type != GGML_TYPE_BF16 && new_type != GGML_TYPE_F16)
        return GGML_TYPE_Q8_0;
    if (arch_is(qs, "raon1") && (ftype == FT_Q6_K || ftype == FT_Q8_0) &&
        (has(name, "attn_kv_a_mqa.weight") || has(name, "attn_k_b.weight") || has(name, "attn_v_b.weight")))
        return t->type;
    if (arch_is(qs, "muse-spark") && (cat == CAT_FFN_LATENT || cat == CAT_ATTN_GATE) && ggml_is_quantized(new_type) &&
        bits_per_weight(new_type) < bits_per_weight(GGML_TYPE_Q8_0))
        new_type = GGML_TYPE_Q8_0;

    if (cat == CAT_OUTPUT || (qs->tied && cat == CAT_TOKEN_EMBD)) {
        if (falcon || t->ne[0] % ggml_blck_size(new_type) != 0) new_type = GGML_TYPE_Q8_0;
        else if (new_type != GGML_TYPE_Q8_0) new_type = GGML_TYPE_Q6_K;
    } else if (cat == CAT_TOKEN_EMBD) {
    } else if (is_attn_v(cat)) {
        if ((ftype == FT_Q4_K_M || ftype == FT_Q5_K_M) && use_more_bits(qs->i_attention_wv, qs->n_attention_wv)) new_type = GGML_TYPE_Q6_K;
        else if (ftype == FT_Q4_K_S && qs->i_attention_wv < 4) new_type = GGML_TYPE_Q5_K;
        if (qs->is_70b && (new_type == GGML_TYPE_Q3_K || new_type == GGML_TYPE_Q4_K)) new_type = GGML_TYPE_Q5_K;
        if (qs->n_expert == 8) new_type = GGML_TYPE_Q8_0;
        ++qs->i_attention_wv;
    } else if (cat == CAT_ATTN_K) {
        if (qs->n_expert == 8) new_type = GGML_TYPE_Q8_0;
    } else if (cat == CAT_ATTN_Q) {
    } else if (cat == CAT_FFN_DOWN) {
        const int i_layer = layer_info(qs, qs->i_ffn_down, qs->n_ffn_down, name), n_layer = qs->n_ffn_down;
        if (i_layer < 0) return GGML_TYPE_COUNT;
        if (ftype == FT_Q4_K_M) {
            if (falcon) new_type = i_layer < n_layer / 16 ? GGML_TYPE_Q6_K : use_more_bits(i_layer, n_layer) ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
            else if (use_more_bits(i_layer, n_layer)) new_type = GGML_TYPE_Q6_K;
        } else if (ftype == FT_Q5_K_M && use_more_bits(i_layer, n_layer)) new_type = GGML_TYPE_Q6_K;
        else if (ftype == FT_Q4_K_S && !falcon && i_layer < n_layer / 8) new_type = GGML_TYPE_Q5_K;
        ++qs->i_ffn_down;
    } else if (cat == CAT_ATTN_OUTPUT) {
        if (!falcon && qs->n_expert == 8 && (ftype == FT_Q4_K_S || ftype == FT_Q4_K_M)) new_type = GGML_TYPE_Q5_K;
    } else if (cat == CAT_ATTN_QKV) {
        if (ftype == FT_Q4_K_M) new_type = GGML_TYPE_Q5_K;
        else if (ftype == FT_Q5_K_M) new_type = GGML_TYPE_Q6_K;
    } else if (cat == CAT_FFN_GATE) {
        if (layer_info(qs, qs->i_ffn_gate, qs->n_ffn_gate, name) < 0) return GGML_TYPE_COUNT;
        ++qs->i_ffn_gate;
    } else if (cat == CAT_FFN_UP) {
        if (layer_info(qs, qs->i_ffn_up, qs->n_ffn_up, name) < 0) return GGML_TYPE_COUNT;
        ++qs->i_ffn_up;
    }

    if (arch_is(qs, "raon1") && ggml_is_quantized(new_type)) {
        const int k_4_5 = ftype == FT_Q4_K_S || ftype == FT_Q4_K_M || ftype == FT_Q5_K_S || ftype == FT_Q5_K_M;
        enum ggml_type floor_type = GGML_TYPE_COUNT;
        if (cat == CAT_ATTN_OUTPUT || cat == CAT_ATTN_GATE) floor_type = k_4_5 ? GGML_TYPE_Q8_0 : GGML_TYPE_COUNT;
        else if (has(name, "attn_q_a.weight") || has(name, "attn_q_b.weight") || has(name, "attn_k_b.weight") ||
                 has(name, "attn_kv_a_mqa.weight") || has(name, "attn_v_b.weight") || has(name, "_shexp.weight"))
            floor_type = k_4_5 ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        else if (cat == CAT_ATTN_Q || cat == CAT_ATTN_K || cat == CAT_ATTN_V || has(name, "ssm_g.weight"))
            floor_type = k_4_5 ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        if (floor_type != GGML_TYPE_COUNT && bits_per_weight(new_type) < bits_per_weight(floor_type)) new_type = floor_type;
    }
    return new_type;
}

static enum ggml_type fallback_for(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS: return GGML_TYPE_IQ4_NL;
        case GGML_TYPE_Q2_0: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_TQ1_0: case GGML_TYPE_TQ2_0: return GGML_TYPE_Q4_0;
        case GGML_TYPE_Q4_K: return GGML_TYPE_Q5_0;
        case GGML_TYPE_Q5_K: return GGML_TYPE_Q5_1;
        case GGML_TYPE_Q6_K: return GGML_TYPE_Q8_0;
        default: return GGML_TYPE_COUNT;
    }
}

static enum ggml_type fall_back(qstate *qs, const struct ggml_tensor *t, enum ggml_type to) {
    const int64_t ncols = t->ne[0];
    if (ncols % ggml_blck_size(to) == 0) return to;
    ++qs->n_fallback;
    enum ggml_type fb = fallback_for(to);
    if (fb == GGML_TYPE_COUNT || ncols % ggml_blck_size(fb) != 0) fb = GGML_TYPE_F16;
    printf("  %s: its %lld columns are not whole blocks of %s, so %s\n", t->name, (long long)ncols, ggml_type_name(to), ggml_type_name(fb));
    return fb;
}

static enum ggml_type type_of(qstate *qs, const struct ggml_tensor *t, enum ggml_type default_type, int cat) {
    if (!allows(qs, t)) return t->type;
    enum ggml_type to = default_type;
    if (ggml_is_quantized(default_type)) {
        to = type_for(qs, to, t, cat);
        if (to == GGML_TYPE_COUNT) return to;
        to = fall_back(qs, t, to);
    }
    return to;
}

static int by_layer_then_name(const void *a, const void *b) {
    const qtensor *x = a, *y = b;
    if (x->layer != y->layer) return x->layer < y->layer ? -1 : 1;
    return strcmp(x->t->name, y->t->name);
}

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    enum ggml_type from, to;
    int64_t n_per_row, nrows, rows_per_chunk;
    size_t row_src, row_dst;
    atomic_llong next;
    atomic_int bad;
    atomic_size_t made;
} slab_job;

static void *slab_worker(void *p) {
    slab_job *j = p;
    float *f32 = j->from == GGML_TYPE_F32 ? NULL : malloc((size_t)(j->rows_per_chunk * j->n_per_row) * sizeof(float));
    if (j->from != GGML_TYPE_F32 && !f32) { atomic_store(&j->bad, 2); return NULL; }
    for (;;) {
        const int64_t r = atomic_fetch_add(&j->next, j->rows_per_chunk);
        if (r >= j->nrows) break;
        const int64_t n = j->nrows - r < j->rows_per_chunk ? j->nrows - r : j->rows_per_chunk;
        const uint8_t *in = j->src + (size_t)r * j->row_src;
        const float *x = f32;
        if (j->from == GGML_TYPE_F32) x = (const float *)in;
        else if (j->from == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *)in, f32, n * j->n_per_row);
        else ggml_bf16_to_fp32_row((const ggml_bf16_t *)in, f32, n * j->n_per_row);
        uint8_t *out = j->dst + (size_t)r * j->row_dst;
        const size_t size = ggml_quantize_chunk(j->to, x, out, 0, n, j->n_per_row, NULL);
        if (!ggml_validate_row_data(j->to, out, size)) atomic_store(&j->bad, 1);
        atomic_fetch_add(&j->made, size);
    }
    free(f32);
    return NULL;
}

static int write_all(FILE *f, const void *p, size_t n) { return n == 0 || fwrite(p, 1, n, f) == n ? 0 : -1; }

static int write_zeros(FILE *f, size_t n) {
    static const uint8_t z[4096];
    while (n) {
        const size_t k = n < sizeof(z) ? n : sizeof(z);
        if (write_all(f, z, k)) return -1;
        n -= k;
    }
    return 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static int usage_line(void) {
    fprintf(stderr, "usage: aigearbox quantize <in.gguf> <out.gguf> <type> [--threads N]\n"
                    "  type: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K_S, Q4_K_M (Q4_K), Q5_K_S, Q5_K_M (Q5_K), Q6_K\n");
    return 2;
}

int ag_cli_quantize(int argc, char **argv) {
    if (argc < 5) return usage_line();
    const char *in = argv[2], *out = argv[3];
    long n_threads = 0;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atol(argv[++i]);
        else return usage_line();
    }
    if (n_threads <= 0) n_threads = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_threads <= 0) n_threads = 1;
    int k = -1;
    for (size_t i = 0; i < sizeof(KINDS) / sizeof(*KINDS); i++)
        if (!strcasecmp(argv[4], KINDS[i].name)) k = (int)i;
    if (k < 0) {
        fprintf(stderr, "Error: %s is not a type aigearbox quantize makes\n", argv[4]);
        return usage_line();
    }
    const enum ggml_type default_type = KINDS[k].type;
    struct stat si, so;
    if (stat(in, &si) != 0) { fprintf(stderr, "Error: %s cannot be read: %s\n", in, strerror(errno)); return 1; }
    if (stat(out, &so) == 0 && si.st_dev == so.st_dev && si.st_ino == so.st_ino) {
        fprintf(stderr, "Error: the file to make is the model's own file (%s)\n", in);
        return 1;
    }

    struct ggml_context *meta = NULL;
    struct gguf_init_params gp = {true, &meta};
    struct gguf_context *g = gguf_init_from_file(in, gp);
    if (!g) { fprintf(stderr, "Error: %s is not a GGUF file ggml can read\n", in); return 1; }
    if (kv_int(g, "split.count", 1) > 1) {
        fprintf(stderr, "Error: %s is one part of a split model; join its parts first (llama-gguf-split --merge)\n", in);
        gguf_free(g), ggml_free(meta);
        return 1;
    }

    qstate qs;
    memset(&qs, 0, sizeof(qs));
    qs.ftype = KINDS[k].ftype;
    const int64_t arch_id = gguf_find_key(g, "general.architecture");
    if (arch_id >= 0 && gguf_get_kv_type(g, arch_id) == GGUF_TYPE_STRING) snprintf(qs.arch, sizeof(qs.arch), "%s", gguf_get_val_str(g, arch_id));
    char key[160];
#define ARCH_KEY(s) (snprintf(key, sizeof(key), "%s." s, qs.arch), key)
    const int64_t n_block = kv_int(g, ARCH_KEY("block_count"), 0);
    if (!qs.arch[0] || n_block <= 0) {
        fprintf(stderr, "Error: %s says no architecture or no block count, so its tensors cannot be told apart\n", in);
        gguf_free(g), ggml_free(meta);
        return 1;
    }
    qs.n_layer_all = (int)n_block;
    qs.n_expert = (int)kv_int(g, ARCH_KEY("expert_count"), 0);
    const int64_t n_nextn = kv_int(g, ARCH_KEY("nextn_predict_layers"), 0);
    const int64_t n_head = kv_int(g, ARCH_KEY("attention.head_count"), 0), n_head_kv = kv_int(g, ARCH_KEY("attention.head_count_kv"), n_head);
    const int64_t n_layer = n_block - n_nextn;
    qs.is_70b = (arch_is(&qs, "llama") && qs.n_expert != 8 && n_layer == 80 && n_head != n_head_kv) ||
                ((arch_is(&qs, "qwen2") || arch_is(&qs, "olmo") || arch_is(&qs, "deci")) && n_layer == 80) || (arch_is(&qs, "jais2") && n_layer == 68);
    if (arch_is(&qs, "dory2")) {
        const int64_t n_in = kv_int(g, ARCH_KEY("input_layer_count"), -1), n_rec = kv_int(g, ARCH_KEY("recurrent_layer_count"), -1),
                      n_out = kv_int(g, ARCH_KEY("output_layer_count"), -1), n_loops = kv_int(g, ARCH_KEY("num_loops"), -1);
        if (n_in < 0 || n_rec <= 0 || n_out < 0 || n_loops <= 0 || n_in + n_rec + n_out != n_block) {
            fprintf(stderr, "Error: %s is a Dory 2.0 model whose layer counts do not add up\n", in);
            gguf_free(g), ggml_free(meta);
            return 1;
        }
        qs.n_layer_all = (int)(n_in + n_rec * n_loops + n_out);
    }
    const int64_t n_shared = kv_int(g, ARCH_KEY("attention.shared_kv_layers"), 0);
    const int n_unused_kv_from = n_shared > 0 && n_shared <= n_block ? (int)(n_block - n_shared) : -1;
#undef ARCH_KEY

    const int64_t n_t = gguf_get_n_tensors(g);
    qtensor *ts = calloc(n_t ? (size_t)n_t : 1, sizeof(*ts));
    if (!ts) { fprintf(stderr, "Error: out of memory\n"); gguf_free(g), ggml_free(meta); return 1; }
    const size_t data_offs = gguf_get_data_offset(g);
    for (int64_t i = 0; i < n_t; i++) {
        ts[i].t = ggml_get_tensor(meta, gguf_get_tensor_name(g, i));
        ts[i].offs = data_offs + gguf_get_tensor_offset(g, i);
        ts[i].layer = -1;
        sscanf(ts[i].t->name, "blk.%d.", &ts[i].layer);
        if (ts[i].offs + ggml_nbytes(ts[i].t) > (size_t)si.st_size) {
            fprintf(stderr, "Error: %s ends before tensor %s does (is it still being fetched?)\n", in, ts[i].t->name);
            free(ts), gguf_free(g), ggml_free(meta);
            return 1;
        }
    }
    qsort(ts, (size_t)n_t, sizeof(*ts), by_layer_then_name);

    qs.tied = 1;
    for (int64_t i = 0; i < n_t; i++) {
        ts[i].cat = category(ts[i].t->name);
        if (is_attn_v(ts[i].cat)) qs.n_attention_wv++;
        if (ts[i].cat == CAT_OUTPUT) qs.tied = 0;
    }
    qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = qs.n_layer_all;
    int bad = 0;
    for (int64_t i = 0; i < n_t && !bad; i++) {
        struct ggml_tensor *t = ts[i].t;
        ts[i].allows = allows(&qs, t);
        ts[i].to = ts[i].allows ? type_of(&qs, t, default_type, ts[i].cat) : t->type;
        if (ts[i].to == GGML_TYPE_COUNT) { bad = 1; break; }
        int blk = -1;
        if (ts[i].allows && n_unused_kv_from >= 0 && sscanf(t->name, "blk.%d.", &blk) == 1 && blk >= n_unused_kv_from) {
            char tail[GGML_MAX_NAME];
            snprintf(tail, sizeof(tail), "blk.%d.attn_k.weight", blk);
            const int is_k = !strcmp(t->name, tail);
            snprintf(tail, sizeof(tail), "blk.%d.attn_v.weight", blk);
            if (is_k || !strcmp(t->name, tail)) ts[i].to = fall_back(&qs, t, GGML_TYPE_Q4_0);
        }
        if (ts[i].allows && ts[i].to != t->type) {
            if (ggml_quantize_requires_imatrix(ts[i].to)) {
                fprintf(stderr, "Error: tensor %s would be %s, which wants an importance matrix\n", t->name, ggml_type_name(ts[i].to));
                bad = 1;
            } else if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
                fprintf(stderr, "Error: tensor %s is %s already; a quantized model is not quantized again, start from its F16, BF16 or F32 file\n",
                        t->name, ggml_type_name(t->type));
                bad = 1;
            }
        }
    }
    if (bad) { free(ts), gguf_free(g), ggml_free(meta); return 1; }

    struct gguf_context *o = gguf_init_empty();
    gguf_set_kv(o, g);
    gguf_set_val_u32(o, "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(o, "general.file_type", (uint32_t)qs.ftype);
    gguf_remove_key(o, "split.no");
    gguf_remove_key(o, "split.count");
    gguf_remove_key(o, "split.tensors.count");
    for (int64_t i = 0; i < n_t; i++) gguf_add_tensor(o, ts[i].t);

    const int fd = open(in, O_RDONLY);
    const uint8_t *map = fd >= 0 ? mmap(NULL, (size_t)si.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    FILE *f = map != MAP_FAILED ? fopen(out, "wb") : NULL;
    if (!f) {
        fprintf(stderr, "Error: %s: %s\n", map == MAP_FAILED ? in : out, strerror(errno));
        if (map != MAP_FAILED) munmap((void *)map, (size_t)si.st_size);
        if (fd >= 0) close(fd);
        gguf_free(o), free(ts), gguf_free(g), ggml_free(meta);
        return 1;
    }
    madvise((void *)map, (size_t)si.st_size, MADV_SEQUENTIAL);
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    static char fbuf[1 << 22];
    setvbuf(f, fbuf, _IOFBF, sizeof(fbuf));
    printf("Quantizing %s to %s as %s, %lld tensors, %ld threads\n", in, out, KINDS[k].name, (long long)n_t, n_threads);

    const double t0 = now_s();
    const size_t meta_size = gguf_get_meta_size(o);
    int rc = write_zeros(f, meta_size);
    size_t size_in = 0, size_out = 0;
    int64_t n_elements = 0;
    const size_t slab_bytes = (size_t)128 << 20;
    uint8_t *work = NULL;
    size_t work_n = 0;
    pthread_t *th = calloc((size_t)n_threads, sizeof(*th));
    for (int64_t i = 0; i < n_t && rc == 0; i++) {
        struct ggml_tensor *t = ts[i].t;
        const size_t nbytes = ggml_nbytes(t);
        const uint8_t *src = map + ts[i].offs;
        size_t made = 0;
        n_elements += ggml_nelements(t);
        if (ts[i].to == t->type) {
            rc = write_all(f, src, nbytes);
            made = nbytes;
        } else {
            const int64_t n_per_row = t->ne[0], nrows = ggml_nrows(t);
            const size_t row_src = ggml_row_size(t->type, n_per_row), row_dst = ggml_row_size(ts[i].to, n_per_row);
            int64_t rows_slab = (int64_t)(slab_bytes / row_dst);
            if (rows_slab < 1) rows_slab = 1;
            if (rows_slab > nrows) rows_slab = nrows;
            if (work_n < (size_t)rows_slab * row_dst) {
                free(work);
                work_n = (size_t)rows_slab * row_dst;
                work = malloc(work_n);
                if (!work) { fprintf(stderr, "Error: out of memory\n"); rc = -1; break; }
            }
            const int64_t rows_per_chunk = n_per_row >= 16384 ? 1 : (16384 + n_per_row - 1) / n_per_row;
            for (int64_t r = 0; r < nrows && rc == 0; r += rows_slab) {
                slab_job j;
                memset(&j, 0, sizeof(j));
                j.src = src + (size_t)r * row_src, j.dst = work, j.from = t->type, j.to = ts[i].to, j.n_per_row = n_per_row;
                j.nrows = nrows - r < rows_slab ? nrows - r : rows_slab, j.rows_per_chunk = rows_per_chunk, j.row_src = row_src, j.row_dst = row_dst;
                atomic_init(&j.next, 0), atomic_init(&j.bad, 0), atomic_init(&j.made, 0);
                int64_t chunks = (j.nrows + rows_per_chunk - 1) / rows_per_chunk;
                const long n_use = chunks < n_threads ? (long)chunks : n_threads;
                long started = 0;
                for (long w = 1; w < n_use; w++, started++)
                    if (pthread_create(&th[w], NULL, slab_worker, &j) != 0) break;
                slab_worker(&j);
                for (long w = 1; w <= started; w++) pthread_join(th[w], NULL);
                if (atomic_load(&j.bad)) {
                    fprintf(stderr, "Error: tensor %s: %s\n", t->name, atomic_load(&j.bad) == 2 ? "out of memory" : "its quantized rows did not check (a NaN or an infinity)");
                    rc = -1;
                    break;
                }
                const size_t m = atomic_load(&j.made);
                rc = write_all(f, work, m);
                made += m;
            }
        }
        if (rc) break;
        gguf_set_tensor_type(o, t->name, ts[i].to);
        if (gguf_get_tensor_size(o, gguf_find_tensor(o, t->name)) != made) {
            fprintf(stderr, "Error: tensor %s came out %zu bytes, not the %zu its header says\n", t->name, made,
                    gguf_get_tensor_size(o, gguf_find_tensor(o, t->name)));
            rc = -1;
            break;
        }
        rc = write_zeros(f, GGML_PAD(made, GGUF_DEFAULT_ALIGNMENT) - made);
        size_in += nbytes, size_out += made;
        char shape[96];
        int sl = snprintf(shape, sizeof(shape), "%lld", (long long)t->ne[0]);
        for (int d = 1; d < ggml_n_dims(t) && sl < (int)sizeof(shape); d++) sl += snprintf(shape + sl, sizeof(shape) - sl, ", %lld", (long long)t->ne[d]);
        printf("[%4lld/%4lld] %-40s [%s] %s", (long long)i + 1, (long long)n_t, t->name, shape, ggml_type_name(t->type));
        if (ts[i].to != t->type) printf(" to %s, %.2f MiB to %.2f MiB\n", ggml_type_name(ts[i].to), nbytes / 1048576.0, made / 1048576.0);
        else printf(", %.2f MiB kept\n", nbytes / 1048576.0);
        fflush(stdout);
        madvise((void *)(map + ts[i].offs / page * page), nbytes + ts[i].offs % page, MADV_DONTNEED);
    }
    free(th);
    free(work);
    if (rc == 0) {
        void *head = malloc(meta_size);
        if (!head) rc = -1;
        else {
            gguf_get_meta_data(o, head);
            rc = fseeko(f, 0, SEEK_SET) != 0 || write_all(f, head, meta_size) ? -1 : 0;
            free(head);
        }
    }
    if (fclose(f) != 0) rc = -1;
    munmap((void *)map, (size_t)si.st_size);
    close(fd);
    gguf_free(o), free(ts), gguf_free(g), ggml_free(meta);
    if (rc) {
        fprintf(stderr, "Error: %s was not written whole (%s); it is removed\n", out, errno ? strerror(errno) : "see above");
        unlink(out);
        return 1;
    }
    printf("Done in %.1f s: %.2f MiB (%.4f bits a weight) to %.2f MiB (%.4f bits a weight)%s\n", now_s() - t0, size_in / 1048576.0,
           n_elements ? size_in * 8.0 / n_elements : 0.0, size_out / 1048576.0, n_elements ? size_out * 8.0 / n_elements : 0.0,
           qs.n_fallback ? ", some tensors in a fallback type (above)" : "");
    return 0;
}
