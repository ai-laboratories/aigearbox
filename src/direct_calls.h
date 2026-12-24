#ifndef AIGEARBOX_DIRECT_CALLS_H
#define AIGEARBOX_DIRECT_CALLS_H

#include <stddef.h>
#include <stdint.h>

#include "chat_reader.h"

struct ag_model;
struct jarena;

int ag_direct_markers(const struct ag_model *m, struct jarena *a, const char ***text, size_t **len, int32_t **id);

typedef struct ag_direct ag_direct;
ag_direct *ag_direct_new(const char *const *names, const size_t *name_len, int n_names, const char *const *markers,
                         const size_t *marker_len, int n_markers);
int ag_direct_add(ag_direct *d, const char *s, size_t n, int done, ag_reader_emit emit, void *ud);
const pc_str *ag_direct_content(const ag_direct *d);
int ag_direct_calls(const ag_direct *d, const pc_call **calls);
void ag_direct_free(ag_direct *d);

#endif
