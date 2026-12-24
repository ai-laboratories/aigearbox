#include <stdint.h>

#define M0 0xD2511F53U
#define M1 0xCD9E8D57U
#define W0 0x9E3779B9U
#define W1 0xBB67AE85U

static __device__ __forceinline__ void box_muller(uint32_t u0, uint32_t u1, float &n0, float &n1) {
    const float inv32 = 2.3283064365386963e-10F, inv32_2pi = 1.4629180792671596e-09F;
    const float radius_input = static_cast<float>(u0) * inv32 + (inv32 * 0.5F);
    const float angle = static_cast<float>(u1) * inv32_2pi + (inv32_2pi * 0.5F);
    const float radius = sqrtf(-2.0F * logf(radius_input));
    sincosf(angle, &n0, &n1);
    n0 *= radius;
    n1 *= radius;
}

extern "C" __global__ void ag_torch_randn(float *out, uint64_t total, uint64_t seed, uint64_t offset_blocks, uint64_t stride, uint64_t loops) {
    const uint64_t seq = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (seq >= stride) return;
    for (uint64_t l = 0; l < loops; ++l) {
        const uint64_t first = l * 4 * stride + seq;
        if (first >= total) continue;
        uint32_t x = static_cast<uint32_t>(offset_blocks + l), y = static_cast<uint32_t>((offset_blocks + l) >> 32U);
        uint32_t z = static_cast<uint32_t>(seq), w = static_cast<uint32_t>(seq >> 32U);
        uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32U);
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = static_cast<uint64_t>(M0) * x, p1 = static_cast<uint64_t>(M1) * z;
            const uint32_t nx = static_cast<uint32_t>(p1 >> 32U) ^ y ^ k0, nz = static_cast<uint32_t>(p0 >> 32U) ^ w ^ k1;
            y = static_cast<uint32_t>(p1), w = static_cast<uint32_t>(p0), x = nx, z = nz;
            k0 += W0, k1 += W1;
        }
        float n0, n1, n2, n3;
        box_muller(x, y, n0, n1);
        box_muller(z, w, n2, n3);
        out[first] = n0;
        if (first + stride < total) out[first + stride] = n1;
        if (first + 2 * stride < total) out[first + 2 * stride] = n2;
        if (first + 3 * stride < total) out[first + 3 * stride] = n3;
    }
}
