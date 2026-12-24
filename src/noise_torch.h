#ifndef AIGEARBOX_NOISE_TORCH_H
#define AIGEARBOX_NOISE_TORCH_H

#include <stddef.h>
#include <stdint.h>

int ag_torch_randn_card(int card, int *sms, int *threads_per_sm);

uint64_t ag_torch_randn_blocks(uint64_t n, int sms, int threads_per_sm);

int ag_torch_randn(uint64_t seed, uint64_t offset_blocks, int sms, int threads_per_sm, float *out, size_t n, char *why, size_t why_len);

#endif
