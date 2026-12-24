#ifndef AIGEARBOX_LOADER_H
#define AIGEARBOX_LOADER_H

#include <stddef.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_tensors {
    struct ggml_context *ctx;
    int n;
    struct ggml_tensor **list;
} ag_tensors;

int ag_load_safetensors(const char *path, ag_tensors *out, char *why, size_t why_len);
int ag_load_gguf(const char *path, ag_tensors *out, char *why, size_t why_len);

struct ggml_tensor *ag_tensor(const ag_tensors *t, const char *name);

void ag_tensors_free(ag_tensors *t);

ggml_fp16_t ag_e4m3_to_f16(unsigned char b);

#ifdef __cplusplus
}
#endif

#endif
