#include "mhc.cuh"

// AIGearbox (AIGEARBOX-FINAL step 16 item 9): SenseNova-Loop's mHC, the ops its graph builds one by one done in two kernels. Each
// product and sum is rounded on its own (__fmul_rn, __fadd_rn, __fsub_rn: never contracted into one fused multiply-add), sigmoid and
// softplus are unary.cu's own expressions, and a scale by s with bias b is scale.cu's s * x + b, so every value is the one the ops give
// computed apart (the same flags: this file is built with the rest of ggml-cuda).

static __device__ __forceinline__ float mhc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float mhc_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float mhc_relu(float x) {
    return fmaxf(x, 0);
}

// scale.cu's kernel: scale * x + bias
static __device__ __forceinline__ float mhc_scale(float x, float scale, float bias) {
    return scale * x + bias;
}

// one token's 8 coefficients from its logits (SenseNova's llama.cpp build_route and build_sinkhorn, op by op)
static __global__ void mhc_coef_f32(const float * logits, float * dst, const int n, const int n_route, const int iters, const int fixed,
                                    const float log_two) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) {
        return;
    }
    const float * l = logits + (size_t) t * n_route;
    float * c = dst + (size_t) t * 8;
    c[0] = mhc_sigmoid(l[0]);
    c[1] = mhc_sigmoid(l[1]);
    c[2] = mhc_scale(mhc_sigmoid(l[2]), 2.0f, 0.0f);
    c[3] = mhc_scale(mhc_sigmoid(l[3]), 2.0f, 0.0f);
    if (fixed) {
        c[4] = 1.0f, c[5] = 0.0f, c[6] = 0.0f, c[7] = 1.0f;
        return;
    }
    const float d0 = __fsub_rn(l[4], l[5]);
    const float d1 = __fsub_rn(l[6], l[7]);
    float a = __fsub_rn(mhc_softplus(-d1), mhc_softplus(-d0));
    float b = __fsub_rn(mhc_softplus(d1), mhc_softplus(d0));
    if (iters > 1) {
        const float hi    = __fadd_rn(mhc_relu(a), mhc_relu(b));
        const float lo    = -__fadd_rn(mhc_relu(-a), mhc_relu(-b));
        const float range = __fsub_rn(hi, lo);
        float power = mhc_scale(-mhc_softplus(-range), 1.0f, log_two);
        float sum   = 0.0f;
        bool  have  = false;
        for (unsigned k = (unsigned) iters - 1; k; k >>= 1) {
            if (k & 1) {
                if (have) {
                    const float up   = __fadd_rn(sum, mhc_softplus(__fsub_rn(power, sum)));
                    const float down = mhc_softplus(__fsub_rn(__fadd_rn(sum, power), range));
                    sum = __fsub_rn(up, down);
                } else {
                    sum = power, have = true;
                }
            }
            if (k > 1) {
                const float twice = mhc_scale(power, 2.0f, 0.0f);
                power = mhc_scale(__fsub_rn(power, mhc_softplus(__fsub_rn(twice, range))), 1.0f, log_two);
            }
        }
        const float shift = __fsub_rn(mhc_softplus(__fsub_rn(sum, hi)), mhc_softplus(__fadd_rn(sum, lo)));
        a = __fadd_rn(a, shift);
        b = __fadd_rn(b, shift);
    }
    c[4] = mhc_sigmoid(a);
    c[5] = mhc_sigmoid(b);
    c[6] = mhc_sigmoid(-a);
    c[7] = mhc_sigmoid(-b);
}

// the branch's input (branch NULL): a * pre0 + b * pre1 (times pre_scale when it is not 1); else the merge: a and b mixed by the 2 x 2
// (when mix), each with the branch times its post gate added
static __global__ void mhc_mix_f32(const float * streams, const float * coef, const float * branch, float * dst, const int ne0,
                                   const int n, const float pre_scale, const int mix) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) ne0 * n) {
        return;
    }
    const int64_t t = i / ne0, e = i - t * ne0;
    const float * c = coef + t * 8;
    const float a = streams[t * 2 * ne0 + e], b = streams[t * 2 * ne0 + ne0 + e];
    if (!branch) {
        float x = __fadd_rn(__fmul_rn(a, c[0]), __fmul_rn(b, c[1]));
        if (pre_scale != 1.0f) {
            x = mhc_scale(x, pre_scale, 0.0f);
        }
        dst[t * ne0 + e] = x;
        return;
    }
    float na = a, nb = b;
    if (mix) {
        na = __fadd_rn(__fmul_rn(a, c[4]), __fmul_rn(b, c[5]));
        nb = __fadd_rn(__fmul_rn(a, c[6]), __fmul_rn(b, c[7]));
    }
    const float br = branch[t * ne0 + e];
    dst[t * 2 * ne0 + e]       = __fadd_rn(na, __fmul_rn(br, c[2]));
    dst[t * 2 * ne0 + ne0 + e] = __fadd_rn(nb, __fmul_rn(br, c[3]));
}

void ggml_cuda_op_mhc_coef(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const int n = (int) logits->ne[1], n_route = (int) logits->ne[0];
    const int iters = ggml_get_op_params_i32(dst, 0), fixed = ggml_get_op_params_i32(dst, 1);
    const float log_two = ggml_get_op_params_f32(dst, 2);
    const int block = 128;
    mhc_coef_f32<<<(n + block - 1) / block, block, 0, ctx.stream()>>>((const float *) logits->data, (float *) dst->data, n, n_route, iters,
                                                                       fixed, log_two);
}

void ggml_cuda_op_mhc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * streams = dst->src[0];
    const ggml_tensor * coef    = dst->src[1];
    const ggml_tensor * branch  = dst->src[2];
    const int ne0 = (int) streams->ne[0], n = (int) streams->ne[2];
    const float pre_scale = ggml_get_op_params_f32(dst, 0);
    const int mix = ggml_get_op_params_i32(dst, 1);
    const int64_t total = (int64_t) ne0 * n;
    const int block = 256;
    mhc_mix_f32<<<(unsigned) ((total + block - 1) / block), block, 0, ctx.stream()>>>(
        (const float *) streams->data, (const float *) coef->data, branch ? (const float *) branch->data : nullptr, (float *) dst->data, ne0,
        n, pre_scale, mix);
}
