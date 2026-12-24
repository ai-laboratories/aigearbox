#ifndef AIGEARBOX_STORE_H
#define AIGEARBOX_STORE_H

#include <stddef.h>
#include <stdint.h>

#define AG_STORE_MAX_CK 32

typedef struct ag_store ag_store;

typedef struct {
    uint64_t seq;
    int n, n_ck;
    int32_t *tokens;
    int ck_pos[AG_STORE_MAX_CK];
    size_t ck_size[AG_STORE_MAX_CK];
    size_t data_size;
} ag_store_entry;

ag_store *ag_store_open(const char *dir, size_t limit, size_t state_size, ag_store_entry **found, int *n_found);

void ag_store_write(ag_store *st, uint64_t seq, const int32_t *tokens, int n, const int *ck_pos, void *const *ck_states,
                    const size_t *ck_sizes, int n_ck, const void *data, size_t data_size, void (*release)(void *ctx), void *ctx);

void ag_store_delete(ag_store *st, uint64_t seq);

int ag_store_read(ag_store *st, uint64_t seq, void *data, size_t data_size, void *const *ck_states, const size_t *ck_sizes, int n_ck);

int ag_store_poll(ag_store *st, uint64_t *seq);

void ag_store_close(ag_store *st);

#endif
