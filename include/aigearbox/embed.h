#ifndef AIGEARBOX_EMBED_H
#define AIGEARBOX_EMBED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct gguf_context;
struct ag_model;
typedef struct ag_embedder ag_embedder;

int ag_embedding_arch(const struct gguf_context *g, const char *arch);

ag_embedder *ag_embedder_open(struct ag_model *m, int card, char *why, size_t why_len);
void ag_embedder_close(ag_embedder *e);
int ag_embedder_dim(const ag_embedder *e);
int ag_embedder_context(const ag_embedder *e);
size_t ag_embedder_card_bytes(const ag_embedder *e);
int ag_embedder_run(ag_embedder *e, const int32_t *ids, int n, float *out, char *why, size_t why_len);
int ag_embedder_run_media(ag_embedder *e, const int32_t *ids, int n, const float *rows, const int *row_at, int n_rows, float *out, char *why,
                          size_t why_len);
int ag_embedder_takes_media(const ag_embedder *e);
int ag_embedder_width(const ag_embedder *e);

#ifdef __cplusplus
}
#endif
#endif
