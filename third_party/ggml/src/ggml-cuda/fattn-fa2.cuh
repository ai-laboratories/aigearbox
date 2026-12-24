// AIGearbox (GOLDEN-RULES/AIGEARBOX-FINAL step 7.5): FlashAttention 2 as stable-diffusion.cpp runs it (fattn-fa2.cu), chosen
// before ggml's own kernels for a long unmasked attention in half precision on an Ampere card or newer, when the attention asks
// for it (ggml_flash_attn_ext_set_fa2: Z-Image's; the families proved against llama.cpp never do).
#pragma once

#include "common.cuh"

bool ggml_cuda_flash_attn_ext_fa2_applies(int cc, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_fa2(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
