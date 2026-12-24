#include "common.cuh"

// AIGearbox (AIGEARBOX-FINAL step 16 item 9): SenseNova-Loop's mHC router's coefficients and its streams' input or merge, each step
// computed as the op that would compute it alone computes it (unary.cu's sigmoid and softplus, binbcast.cu's add, sub and mul,
// scale.cu's scale), so the values are those of the ops one by one
void ggml_cuda_op_mhc_coef(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mhc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
