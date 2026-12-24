#ifndef AIGEARBOX_MODEL_H
#define AIGEARBOX_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_model ag_model;
typedef struct ag_session ag_session;

ag_model *ag_model_open(const char *path, char *why, size_t why_len);
void ag_model_close(ag_model *m);

const char *ag_model_family(const ag_model *m);
int ag_model_n_vocab(const ag_model *m);
int ag_model_eos(const ag_model *m);

int ag_tokenize(const ag_model *m, const char *text, size_t len, int special, int32_t *out, int max, char *why, size_t why_len);
int ag_tokenize_add(const ag_model *m, const char *text, size_t len, int32_t *out, int max, char *why, size_t why_len);

int32_t ag_token_bos_added(const ag_model *m);
int32_t ag_token_eos_added(const ag_model *m);

int ag_token_is_eog(const ag_model *m, int32_t id);

int ag_token_piece(const ag_model *m, int32_t id, int special, char *buf, size_t len);
int ag_token_type(const ag_model *m, int32_t id, const char **text, size_t *len);

extern size_t ag_check_card_extra;
extern size_t ag_check_memory_extra;
extern int ag_check_on_nvme;
extern size_t ag_card_others;
int ag_card_on_wsl(void);

typedef struct ag_card {
    char name[64], description[128];
    size_t memory_total, memory_free;
    int compute_major, compute_minor;
    int sms, sm_step;
    char driver[16];
} ag_card;

int ag_cards(ag_card *out, int max);

int ag_card_tops(int card, double *tops);

int ag_memory(size_t *total, size_t *available);

int ag_on_nvme(const char *path);
int ag_model_meta_number(const ag_model *m, const char *key, double *out);
const char *ag_model_meta_str(const ag_model *m, const char *key);

typedef enum {
    AG_PLACE_CARD = 0,
    AG_PLACE_CARD_MEMORY = 1,
    AG_PLACE_CARD_MEMORY_NVME = 2,
} ag_placement;

typedef struct ag_place {
    int card;
    ag_placement placement;
    int n_ctx;
    int n_slots;
    int n_threads;
    int keep_split;
    int check_only;
    size_t card_reserve;
    int ram_ok;
    int cache_bits;
    int n_layers_experts_in_memory;
    size_t card_bytes, memory_bytes, card_free;
    size_t work_bytes;
    size_t card_short;
    char card_bus[32];
    size_t ram_bytes;
    size_t card_weights;
    size_t card_held;
    int on_nvme;
} ag_place;

int ag_model_place(ag_model *m, ag_place *place, char *why, size_t why_len);

ag_session *ag_session_new(ag_model *m, char *why, size_t why_len);
ag_session *ag_session_new_slots(ag_model *m, int n_slots, char *why, size_t why_len);
int ag_session_slots(const ag_session *s);
int ag_session_ubatch(const ag_session *s);
int ag_session_slot_past(const ag_session *s, int slot);
void ag_session_reset_slot(ag_session *s, int slot);
void ag_session_set_shift(ag_session *s, int slot, int shift);
int ag_session_shift(const ag_session *s, int slot);
int ag_session_pass_embd(ag_session *s, int slot, int n, const float *embd, const int32_t *pos4, int noncausal_swa, char *why, size_t why_len);
int ag_session_pass_hidden(ag_session *s, int slot, int n, const int32_t *tokens, const float *embd, float *hidden, float *logits, char *why,
                           size_t why_len);
int ag_session_pass_hidden_rows(ag_session *s, int slot, int n, const int32_t *tokens, float *hidden, char *why, size_t why_len);
int ag_session_pass_embd_hidden_rows(ag_session *s, int slot, int n, const float *embd, const int32_t *pos4, int noncausal_swa, float *hidden,
                                     char *why, size_t why_len);
int ag_session_free_blocks(const ag_session *s);
int ag_session_blocks_needed(const ag_session *s, int slot, int n_more);
int ag_session_slot_spare(const ag_session *s, int slot);
int ag_session_pool_cells(const ag_session *s);
size_t ag_session_slot_state_size(const ag_session *s);
size_t ag_session_slot_state_used(const ag_session *s, int slot);
size_t ag_session_state_bytes(const ag_session *s, const void *state);
void ag_session_save_slot(const ag_session *s, int slot, void *buf);
void ag_session_load_slot(ag_session *s, int slot, const void *buf);
int ag_session_window(const ag_session *s);
int ag_session_slot_pos_min(const ag_session *s, int slot);
int ag_session_state_pos_min(const ag_session *s, const void *state);
size_t ag_session_slot_full_size(const ag_session *s, int slot);
size_t ag_session_full_size_for(const ag_session *s, int n_tokens);
void ag_session_save_slot_full(const ag_session *s, int slot, void *buf);
int ag_session_load_slot_full(ag_session *s, int slot, const void *buf, int n_tokens);
void *ag_session_pinned_new(ag_session *s, size_t n, void **base);
void ag_session_pinned_free(void *h);
int ag_session_share_start(ag_session *s, int dst, int src, int n);
void ag_session_truncate_slot(ag_session *s, int slot, int n);
int ag_session_pass(ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, float *logits, char *why,
                    size_t why_len);
int ag_session_pass_out(ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, const int *outs, int n_outs,
                        float *logits, char *why, size_t why_len);
const float *ag_session_check_logits(const ag_session *s);
int ag_session_last_logits(const ag_session *s, int o, float *out, char *why, size_t why_len);
int ag_session_pass_cand(ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, const int *outs, int n_outs,
                         int n_cand, int32_t *cand_ids, float *cand_vals, char *why, size_t why_len);
int ag_session_pass_greedy_all(ag_session *s, int slot, int n, const int32_t *tokens, int32_t *best, char *why, size_t why_len);
int ag_session_copy_state(ag_session *s, int from, int to, char *why, size_t why_len);
int ag_model_add_mtp(ag_model *m, const char *path, char *why, size_t why_len);
int ag_session_pass_mtp(ag_session *s, int slot, int n, const int32_t *next, int32_t *best, char *why, size_t why_len);
int ag_session_pass_mtp_at(ag_session *s, int slot, int n, int row0, const int32_t *next, int32_t *best, char *why, size_t why_len);
void ag_session_check_next(ag_session *s, int n);
int ag_session_pass_mtp_ahead(ag_session *s, int slot, int k, int32_t token, int32_t *best, char *why, size_t why_len);
int ag_session_check_keep(ag_session *s, int slot, int n, int keep, char *why, size_t why_len);
int ag_model_has_mtp(const ag_model *m);
int ag_model_has_draft(const ag_model *m);
int ag_session_pass_draft(ag_session *s, int slot, int n, const int32_t *next, int32_t *best, char *why, size_t why_len);
int ag_session_draft_ahead(ag_session *s, int slot, int32_t first, int n, int32_t *out, char *why, size_t why_len);
int ag_session_warm_parts(const ag_session *s, size_t *off, size_t *len, int most);

typedef struct ag_split {
    int s0, n_seqs, n_seq_tokens;
    int seqs[512];
    int *idx;
} ag_split;
int ag_split_equal(const int *slot, int n, int n_ubatch, int sequential, ag_split *out, int max, int *order);
void ag_session_free(ag_session *s);
void ag_session_reset(ag_session *s);
int ag_session_n_past(const ag_session *s);

int ag_session_eval(ag_session *s, const int32_t *tokens, int n, float *logits, char *why, size_t why_len);

int ag_prompt_batches(int n, const int *user_starts, int n_starts, int *ends, int max_ends);
int ag_session_read_prompt(ag_session *s, const int32_t *tokens, int n, const int *user_starts, int n_starts, float *logits, char *why,
                           size_t why_len);

#ifdef __cplusplus
}
#endif

#endif
