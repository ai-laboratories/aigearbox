#ifndef AIGEARBOX_MODEL_INTERNAL_H
#define AIGEARBOX_MODEL_INTERNAL_H

#include <stdio.h>
#include "aigearbox/model.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

ggml_backend_dev_t ag_card_dev(int index);
int ag_file_is_gguf(const char *path);

typedef struct ag_hparams {
    int n_layer, n_embd, n_vocab, n_ctx_train;
    int n_head, n_head_kv, head_dim;
    int n_rot, sections[4];
    float freq_base, eps;
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int n_ff;
    int ssm_d_conv, ssm_d_state, ssm_n_group, ssm_dt_rank, ssm_d_inner, full_attn_interval;
    int n_swa, head_dim_swa, n_rot_swa, n_embd_per_layer, n_layer_kv;
    float freq_base_swa, softcap;
    float freq_scale_swa, q_scale, attn_softcap;
    int v_norm;
    int gemma3n, n_altup, i_altup_act, n_layer_sparsity;
    float sparsity_mul;
    int n_deepstack;
    int hc, hc_lr, idx_heads, idx_dim, idx_topk, kpool;
    int ple_layer, ple_ngram, ple_per_gram, ple_heads, ple_dim, ple_conv, ple_eos, ple_img;
    uint64_t ple_mult[4];
    uint32_t ple_off[16], ple_voc[16];
    float freq_scale, kq_scale;
    int n_ctx_orig, rope_mode;
    float rope_attn;
    float embd_scale, residual_scale, logit_scale;
    int no_rope;
    float yarn_ext, yarn_beta_fast, yarn_beta_slow;
    float attn_temp_scale;
    int qk_norm_full;
    int layer_norm, ffn_gelu;
    int ffn_relu2;
    int rel_extent;
    int parallel;
    int lfm2;
    int nemotron_h, moe_latent;
    int qwen3next;
    int swa_chunked, attn_temp_floor, llama4, qk_l2;
    float attn_temp_offset;
    int n_lora_q, n_lora_kv, hk_mla, hv_mla, mla, n_dense_lead, n_expert_shared, expert_norm, expert_sigmoid;
    int n_expert_groups, n_group_used;
    float expert_scale, yarn_log_mul;
    int sensenova, loop_start, loop_end, loop_count, mhc_start, mhc_end, mhc_iters, mhc_fixed;
    float mhc_pre_scale;
} ag_hparams;

#define AG_UBATCH 512
#define AG_UBATCH_MOE 4096
#define AG_MTP_DRAFT_MOST 3
#define AG_SNAP_MOST (AG_MTP_DRAFT_MOST + 1)
#define AG_UBATCH_MOST 8192
int ag_ubatch_for(const ag_model *m, int n_mem);
#define AG_PARTS 64

typedef struct ag_layer {
    int recurrent;
    struct ggml_tensor *attn_norm, *post_norm;
    struct ggml_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;
    struct ggml_tensor *attn_gate;
    struct ggml_tensor *wqkv, *wgate, *conv1d, *dt_bias, *ssm_a, *w_beta, *w_alpha, *ssm_norm, *ssm_out;
    struct ggml_tensor *gate_inp, *gate_exps, *up_exps, *down_exps;
    struct ggml_tensor *gate_inp_shexp, *gate_shexp, *up_shexp, *down_shexp;
    struct ggml_tensor *ffn_gate, *ffn_up, *ffn_down;
    int swa, hd, nkv, kv_src;
    struct ggml_tensor *ffn_norm, *ffn_post_norm, *out_scale, *rope_freqs, *ple_gate, *ple_proj, *ple_norm;
    struct ggml_tensor *hc_attn_norm, *hc_attn_up, *hc_attn_dn, *hc_ffn_norm, *hc_ffn_up, *hc_ffn_dn;
    struct ggml_tensor *hc_attn_down, *hc_attn_inj, *hc_ffn_down, *hc_ffn_inj;
    struct ggml_tensor *wqkvz, *w_ba, *idx_q, *idx_k, *idx_qn, *idx_kn;
    struct ggml_tensor *ple_key, *ple_value, *ple_nk, *ple_nq, *ple_nc, *ple_cw;
    struct ggml_tensor *bq, *bk, *bv, *bo, *ffn_gate_b, *ffn_up_b, *ffn_down_b;
    struct ggml_tensor *rope_long, *rope_short;
    int nope;
    int ffn_only;
    int n_used, n_exp;
    struct ggml_tensor *altup_router, *altup_router_norm, *altup_predict, *altup_correct, *altup_scale, *laurel_l, *laurel_r, *laurel_norm;
    struct ggml_tensor *latent_down, *latent_up;
    struct ggml_tensor *attn_norm_b, *ffn_norm_b;
    struct ggml_tensor *attn_norm_2, *attn_norm_2_b;
    struct ggml_tensor *wq_a, *wq_b, *q_a_norm, *wkv_a_mqa, *kv_a_norm, *wk_b, *wv_b, *wkv_b, *exp_probs_b;
    struct ggml_tensor *ssm_in, *conv1d_b, *ssm_d;
    struct ggml_tensor *ssm_in_s, *ssm_out_s;
    struct ggml_tensor *bqkv;
    struct ggml_tensor *sinks, *gate_inp_b, *gate_exps_b, *up_exps_b, *down_exps_b;
    int phys;
    struct ggml_tensor *mhc_attn_w, *mhc_attn_b, *mhc_ffn_w, *mhc_ffn_b;
} ag_layer;

typedef struct ag_pass {
    int n, n_kv, n_kv_rows, n_seqs, n_seq_tokens;
    const int *seqs;
    struct ggml_tensor *seq_ids;
    int seq_run;
    int n_out;
    int embd_in;
    struct ggml_tensor *embd;
    struct ggml_tensor *tokens, *pos, *mask, *out_ids;
    struct ggml_tensor *kv_rows;
    struct ggml_tensor *kv_idxs;
    struct ggml_tensor *logits;
    int n_cand;
    struct ggml_tensor *cand_ids, *cand_vals;
    int mtp;
    int hid_row0;
    int mtp_chain;
    int draft;
    int snap;
    int n_kv_rows_swa, n_kv_swa;
    struct ggml_tensor *kv_rows_swa, *mask_swa, *kv_idxs_swa;
    int kv_off, swa_off;
    struct ggml_tensor *ple_pad;
    struct ggml_tensor *ple_rows, *ple_prev;
    struct ggml_tensor *q_pool_cells, *q_pool_idxs, *q_pool_mask, *q_tail, *q_new_idxs, *q_new_rep, *q_new_pos;
    int q_n_pool, q_n_new, fam_shape;
    struct ggml_tensor *q_sel_more, *q_sel_mask;
    int q_gather, q_n_sel;
    struct ggml_tensor *q_adm_src, *q_adm_dst;
    int q_n_adm;
    struct ggml_tensor *q_upd_idx, *q_upd_val;
    int q_n_upd;
    int n_slice_out;
    struct ggml_tensor *prune_ids, *prune_keep, *out_mask, *out_mask_swa;
    int hidden_on;
    struct ggml_tensor *hidden;
    struct ggml_tensor *attn_scale;
    struct ggml_tensor *rel_pos, *rel_pos_swa;
} ag_pass;

typedef struct ag_family {
    const char *arch;
    int (*bind)(ag_model *m, char *why, size_t why_len);
    void (*state)(ag_session *s);
    void (*graph)(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, ag_pass *p);
    void (*inputs)(ag_session *s, ag_pass *p, const int32_t *tokens);
    int (*shape)(const ag_session *s, const ag_pass *p);
    int one_slot_dense;
    void (*after)(ag_session *s, const ag_pass *p);
    int (*keep)(ag_session *s, int slot, int n, int keep);
} ag_family;

typedef struct ag_vocab ag_vocab;
int ag_vocab_load(ag_model *m, char *why, size_t why_len);
void ag_vocab_free(ag_vocab *v);
ag_vocab *ag_vocab_spiece(const char *path, char *why, size_t why_len);
ag_vocab *ag_vocab_spiece_bytes(const void *data, size_t n, const char *name, char *why, size_t why_len);
int ag_vocab_tokenize(const ag_vocab *v, const char *text, size_t len, int special, int32_t *out, int max);
int32_t ag_vocab_eos(const ag_vocab *v);

struct ag_model {
    const ag_family *fam;
    ag_vocab *vocab;
    const char *vocab_pre;
    const char *const *vocab_specials;
    char arch[64], path[4096];
    int embedding;
    int n_scales_bound;
    struct gguf_context *gguf;
    struct ggml_context *meta;
    void *map;
    size_t map_len;
    ggml_backend_buffer_t weights;
    int n_parts;
    void *part_map[AG_PARTS];
    size_t part_len[AG_PARTS];
    ggml_backend_buffer_t part_weights[AG_PARTS];
    ag_hparams hp;
    ag_layer *layers;
    void *own;
    int *expert_rank;
    struct ggml_tensor *tok_embd, *output_norm, *output, *output_norm_b;
    struct ggml_tensor *output_b;
    struct ggml_tensor *pos_embd;
    struct ggml_tensor *ple_embd, *ple_model_proj, *ple_proj_norm;
    struct ggml_tensor *altup_proj, *altup_unembd;
    struct ggml_tensor *ple_table, *hc_head_norm, *hc_head_up, *hc_head_dn;
    ggml_backend_dev_t card_dev;
    ggml_backend_t card, cpu;
    struct ggml_threadpool *threads;
    void (*threads_free)(struct ggml_threadpool *);
    ggml_backend_buffer_t card_weights;
    ggml_backend_buffer_t memory_weights;
    ggml_backend_buffer_t ram_weights;
    ggml_backend_buffer_t experts_ram;
    ag_place place;
    int kv_bits;
    ag_layer *mtp;
    struct ggml_tensor *mtp_fc, *mtp_enorm, *mtp_hnorm, *mtp_norm;
    struct ggml_tensor *mtp_head_norm, *mtp_head_dn, *mtp_head_up;
    struct ggml_context *mtp_ctx;
    ggml_backend_buffer_t mtp_buf;
    ggml_backend_buffer_t mtp_mem_buf;
    int draft_from;
    int n_refill;
    struct ggml_tensor **refill_t;
    const void **refill_src;
};

size_t ag_card_room(void);

struct ag_session {
    ag_model *m;
    float *check_logits;
    struct ggml_tensor *last_logits;
    int last_n_out;
    int n_ctx, n_slots;
    int ubatch;
    int swa_cells;
    int *swa_pos, *swa_head;
    int *swa_cell_of;
    int n_cells, n_blocks;
    int *past;
    int *shift;
    int *blocks, *n_blocks_of;
    int *block_used;
    struct ggml_context *state_ctx;
    ggml_backend_buffer_t state_buf;
    struct ggml_tensor **k, **v;
    struct ggml_context *kv_ram_ctx;
    ggml_backend_buffer_t kv_ram_buf;
    struct ggml_tensor **ki;
    struct ggml_tensor *pool_k, *pool_v, **tab;
    struct ag_qsa_pool *qpool;
    struct ggml_tensor *epool_up, *epool_gate, *epool_down, **etab, **esel;
    struct ag_expert_pool *epool;
    struct ggml_tensor *cpu_pin[256];
    int n_cpu_pin;
    struct ggml_tensor **qsa_top;
    FILE *qsa_trace;
    struct ggml_tensor **conv, **ssm;
    struct ggml_tensor *hid;
    int mtp_next;
    int mtp_row0;
    int mtp_chain;
    int draft_next;
    struct ggml_tensor *draft_keep;
    int snap_steps;
    int64_t snap_conv_ch;
    struct ggml_tensor *mtp_hid;
    int check_next;
    struct ggml_tensor **ssm_snap, **conv_snap;
    struct ggml_tensor *ple_snap;
    int32_t check_tok[AG_SNAP_MOST];
    float ple_prev_keep[8];
    float *hidden_to;
    int noncausal_swa;
    ggml_backend_sched_t mtp_sched;
    void *mtp_meta;
    struct ggml_context *mtp_g_ctx;
    struct ggml_cgraph *mtp_g_gf;
    ag_pass mtp_g_pass;
    int mtp_g_ok;
    ggml_backend_sched_t sched;
    void *meta;
    struct ggml_context *g_ctx;
    struct ggml_cgraph *g_gf;
    ag_pass g_pass;
    int g_ok;
};

extern const ag_family ag_family_qwen35moe, ag_family_qwen35, ag_family_clef, ag_family_qwen3next, ag_family_sensenova_loop, ag_family_gemma4, ag_family_qwen3vl, ag_family_qwen2vl, ag_family_qwen25vl, ag_family_qwen4exp, ag_family_llama, ag_family_qwen2, ag_family_qwen3, ag_family_qwen3moe, ag_family_gemma, ag_family_gemma2, ag_family_gemma3, ag_family_gemma3n, ag_family_phi3, ag_family_granite, ag_family_granitemoe, ag_family_gptoss, ag_family_mistral3, ag_family_llama4, ag_family_olmo2, ag_family_smollm3, ag_family_starcoder2, ag_family_command_r, ag_family_cohere2, ag_family_deepseek2, ag_family_deepseekocr, ag_family_deepseek2ocr, ag_family_glm4moelite, ag_family_olmoe, ag_family_granitehybrid, ag_family_glm4, ag_family_chatglm, ag_family_starcoder, ag_family_exaone, ag_family_phi2, ag_family_stablelm, ag_family_falcon, ag_family_internlm2, ag_family_lfm2, ag_family_lfm2moe, ag_family_lfm3, ag_family_nemotron_h, ag_family_nemotron_h_moe, ag_family_nemotron_h_omni, ag_family_olmo3, ag_family_nemotron, ag_family_inkling2, ag_family_inkling2_loop, ag_family_dory2;
struct ggml_tensor *ag_qwen35_attention(ag_session *s, struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, int il,
                                        struct ggml_tensor *x, const ag_pass *p);
struct ggml_tensor *ag_qwen35_experts(struct ggml_context *c, struct ggml_cgraph *gf, const ag_layer *L, const ag_hparams *hp,
                                      struct ggml_tensor *x, int il);
int ag_swa_cells(const ag_model *m, int n_ctx);
enum ggml_type ag_kv_type(const ag_session *s, int64_t head_dim);
int ag_layer_ring(const ag_session *s, int il);
void ag_qsa_pool_free(struct ag_qsa_pool *q);
void ag_qsa_pool_forget(ag_session *s, int slot);
void ag_expert_pool_free(struct ag_expert_pool *q);
int ag_qwen35_mtp_load(ag_model *m, const char *path, char *why, size_t why_len);
int ag_qwen4exp_mtp_load(ag_model *m, const char *path, char *why, size_t why_len);

void ag_say(char *why, size_t why_len, const char *fmt, ...);

int ag_prompt_fill(int n, const int *user_starts, int n_starts, int start, int room, int *checkpoint);
#define AG_SCHED_BATCH 2048
#define AG_BLOCK 256

#endif
