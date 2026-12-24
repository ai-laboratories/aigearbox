#ifndef AIGEARBOX_PICTURE_PARTS_H
#define AIGEARBOX_PICTURE_PARTS_H

#include <stddef.h>
#include <stdint.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "model_internal.h"

typedef struct ggml_tensor pp_T;
typedef struct ggml_context pp_C;

void pp_say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
double pp_now_ms(void);

pp_C *pp_g_begin(size_t nodes);

void pp_graph_note(ggml_backend_sched_t sched, const char *what);

int pp_prof_on(ggml_backend_sched_t sched, ggml_backend_t card);
void pp_prof_mark(ggml_backend_t card);
void pp_prof_done(ggml_backend_sched_t sched);

typedef struct {
    struct gguf_context *g;
    pp_C *meta;
    pp_C *ctx;
    ggml_backend_buffer_t buf;
} pp_gfile;

typedef void (*pp_gfix)(const char *name, const pp_T *t, char *data);
typedef int (*pp_gwide)(const char *name, const pp_T *t);

int pp_gfile_open(pp_gfile *f, const char *path, ggml_backend_t card, const char *keep_off, pp_gwide wide, pp_gfix fix, char *why,
                  size_t why_len);
void pp_gfile_free(pp_gfile *f);

void pp_philox_randn(uint64_t seed, uint32_t offset, float *out, uint32_t n);

typedef struct { char *text; float w; } pp_seg;

int pp_parse_attention(const char *s, pp_seg **out);

typedef struct {
    pp_gfile te;
    ag_model *tm;
    char path[4096];
    int64_t tok_embd_off;
    enum ggml_type tok_embd_type;
    int layers, embd, heads, kv, hd, vocab;
    float eps, base;
} pp_qwen3;

int pp_qwen3_open(pp_qwen3 *q, const char *path, ggml_backend_t card, char *why, size_t why_len);
void pp_qwen3_close(pp_qwen3 *q);

int pp_qwen3_encode(pp_qwen3 *q, ggml_backend_sched_t sched, const char *prompt, const char *head, const char *tail, int min_len, int pad_id,
                    const int *layers, int n_layers, int flash, const char *dump, float **out, int *n_out, char *why, size_t why_len);

typedef struct {
    pp_C *ctx;
    ggml_backend_buffer_t buf;
    int z_channels;
    int post_quant;
    int encodes;
} pp_vae;

int pp_vae_open(pp_vae *v, const char *path, ggml_backend_t card, int encoder, char *why, size_t why_len);
void pp_vae_close(pp_vae *v);
size_t pp_vae_bytes(const pp_vae *v);

pp_T *pp_vae_decode_graph(pp_vae *v, pp_C *c, pp_T *lat);

pp_T *pp_vae_encode_graph(pp_vae *v, pp_C *c, pp_T *px);

int pp_companions_find(const char *dir, char *te, size_t te_len, char *vae, size_t vae_len);

#endif
