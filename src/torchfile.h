#ifndef AIGEARBOX_TORCHFILE_H
#define AIGEARBOX_TORCHFILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ag_torch_dtype { AG_TORCH_F32, AG_TORCH_F16, AG_TORCH_BF16 } ag_torch_dtype;

typedef struct ag_torch_tensor {
    char name[192];
    ag_torch_dtype type;
    int n_dims;
    int64_t ne[4];
    const void *data;
    size_t nbytes;
    int turned;
} ag_torch_tensor;

typedef struct ag_torch_file {
    void *map;
    size_t map_len;
    ag_torch_tensor *t;
    int n;
} ag_torch_file;

int ag_torch_open(const char *path, ag_torch_file *f, char *why, size_t why_len);
int ag_torch_open_turned(const char *path, ag_torch_file *f, char *why, size_t why_len);
void ag_torch_close(ag_torch_file *f);
const ag_torch_tensor *ag_torch_find(const ag_torch_file *f, const char *name);

#ifdef __cplusplus
}
#endif

#endif
