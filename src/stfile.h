#ifndef AIGEARBOX_STFILE_H
#define AIGEARBOX_STFILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ag_st_kind { AG_ST_F32, AG_ST_F16, AG_ST_BF16, AG_ST_F8_E4M3, AG_ST_U8, AG_ST_I64, AG_ST_BOOL, AG_ST_I8 } ag_st_kind;

typedef struct ag_st_tensor {
    char name[256];
    ag_st_kind kind;
    int n_dims;
    int64_t shape[8];
    const void *data;
    size_t nbytes;
} ag_st_tensor;

typedef struct ag_st_file {
    void *map;
    size_t map_len;
    ag_st_tensor *t;
    int n;
} ag_st_file;

int ag_st_open(const char *path, ag_st_file *f, char *why, size_t why_len);
void ag_st_close(ag_st_file *f);
const ag_st_tensor *ag_st_find(const ag_st_file *f, const char *name);

#ifdef __cplusplus
}
#endif

#endif
