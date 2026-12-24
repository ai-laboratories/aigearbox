#ifndef AIGEARBOX_PART_LOAD_H
#define AIGEARBOX_PART_LOAD_H

#include <stddef.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

int ag_part_load(const char *path, struct gguf_context *g, struct ggml_context *meta, const char *const *prefixes, int n_prefixes, int take,
                 ggml_backend_t card, struct ggml_context **ctx, ggml_backend_buffer_t *buf, char *why, size_t why_len);

#endif
