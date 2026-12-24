#ifndef AG_CARD_RAM_H
#define AG_CARD_RAM_H

#include <stddef.h>

#include "ggml-backend.h"
#include "ggml.h"

extern size_t ag_ram_budget;
extern size_t ag_ram_placed;

ggml_backend_buffer_type_t ag_ram_buft(ggml_backend_t card);
ggml_backend_buffer_type_t ag_ram_host_buft(ggml_backend_t card);

ggml_backend_buffer_t ag_alloc_weights(struct ggml_context *ctx, ggml_backend_t card);

#endif
