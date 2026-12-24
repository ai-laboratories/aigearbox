#include "card_ram.h"

#include <stdio.h>
#include <stdlib.h>

#include "ggml-alloc.h"

size_t ag_ram_budget, ag_ram_placed;

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t *buffers, size_t n_buffers);

static ggml_backend_buffer_type_t ram_buft_named(ggml_backend_t card, const char *name) {
    ggml_backend_dev_t dev = card ? ggml_backend_get_device(card) : NULL;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    if (!reg) return NULL;
    ggml_backend_buffer_type_t (*of)(int) = (ggml_backend_buffer_type_t(*)(int))ggml_backend_reg_get_proc_address(reg, name);
    if (!of) return NULL;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++)
        if (ggml_backend_reg_dev_get(reg, i) == dev) return of((int)i);
    return NULL;
}

ggml_backend_buffer_type_t ag_ram_buft(ggml_backend_t card) { return ram_buft_named(card, "ggml_backend_cuda_ram_buffer_type"); }
ggml_backend_buffer_type_t ag_ram_host_buft(ggml_backend_t card) { return ram_buft_named(card, "ggml_backend_cuda_ram_host_buffer_type"); }

ggml_backend_buffer_t ag_alloc_weights(struct ggml_context *ctx, ggml_backend_t card) {
    ggml_backend_buffer_type_t ram = ag_ram_budget ? ag_ram_buft(card) : NULL;
    if (!ram) return ggml_backend_alloc_ctx_tensors(ctx, card);
    ggml_backend_buffer_type_t cb = ggml_backend_get_default_buffer_type(card);
    const size_t align = ggml_backend_buft_get_alignment(cb);
    size_t n = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) n++;
    struct ggml_tensor **list = malloc(sizeof(*list) * (n ? n : 1));
    char *to_ram = calloc(n ? n : 1, 1);
    if (!list || !to_ram) { free(list), free(to_ram); return NULL; }
    n = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) list[n++] = t;
    size_t card_size = align, ram_size = align, taken = 0;
    for (size_t i = n; i-- > 0;) {
        struct ggml_tensor *t = list[i];
        if (t->data || t->view_src) continue;
        const size_t sz = GGML_PAD(ggml_backend_buft_get_alloc_size(cb, t), align);
        if (taken < ag_ram_budget) to_ram[i] = 1, ram_size += sz, taken += sz;
        else card_size += sz;
    }
    ggml_backend_buffer_t bufs[2] = {ggml_backend_buft_alloc_buffer(cb, card_size), ggml_backend_buft_alloc_buffer(ram, ram_size)};
    if (!bufs[0] || !bufs[1]) {
        if (bufs[0]) ggml_backend_buffer_free(bufs[0]);
        if (bufs[1]) ggml_backend_buffer_free(bufs[1]);
        if (!bufs[1]) fprintf(stderr, "aigearbox: the computer's memory refused %.2f GiB pinned for the card to read\n", (double)ram_size / (1 << 30));
        free(list), free(to_ram);
        return NULL;
    }
    struct ggml_tallocr on_card = ggml_tallocr_new(bufs[0]), in_ram = ggml_tallocr_new(bufs[1]);
    for (size_t i = 0; i < n; i++) {
        struct ggml_tensor *t = list[i];
        if (t->data || t->view_src) continue;
        if (ggml_tallocr_alloc(to_ram[i] ? &in_ram : &on_card, t) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(bufs[0]), ggml_backend_buffer_free(bufs[1]);
            free(list), free(to_ram);
            return NULL;
        }
    }
    for (size_t i = 0; i < n; i++)
        if (list[i]->view_src && !list[i]->data && list[i]->view_src->buffer) ggml_backend_view_init(list[i]);
    free(list), free(to_ram);
    ag_ram_budget = taken >= ag_ram_budget ? 0 : ag_ram_budget - taken;
    ag_ram_placed += taken;
    return ggml_backend_multi_buffer_alloc_buffer(bufs, 2);
}
