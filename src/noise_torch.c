#include "noise_torch.h"

#include <stdio.h>

uint64_t ag_torch_randn_blocks(uint64_t n, int sms, int threads_per_sm) {
    if (!n) return 0;
    uint64_t grid = (n + 255) / 256, per_sm = (uint64_t)threads_per_sm / 256;
    if (!per_sm) per_sm = 1;
    const uint64_t cap = (uint64_t)sms * per_sm;
    if (grid > cap) grid = cap;
    if (!grid) grid = 1;
    return (n - 1) / (256 * grid * 4) + 1;
}

#ifdef AG_WITH_CUDA
#include <cuda.h>

extern const unsigned char ag_noise_fatbin[];

int ag_torch_randn_card(int card, int *sms, int *threads_per_sm) {
    CUdevice dev;
    return cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&dev, card) == CUDA_SUCCESS &&
                   cuDeviceGetAttribute(sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS &&
                   cuDeviceGetAttribute(threads_per_sm, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev) == CUDA_SUCCESS && *sms > 0 &&
                   *threads_per_sm > 0
               ? 0
               : -1;
}

static CUcontext loaded_in;
static CUmodule mod;
static CUfunction fn;

static int cu(CUresult r, const char *what, char *why, size_t why_len) {
    if (r == CUDA_SUCCESS) return 1;
    const char *s = NULL;
    cuGetErrorString(r, &s);
    snprintf(why, why_len, "the noise could not be drawn on the card (%s: %s)", what, s ? s : "unknown");
    return 0;
}

int ag_torch_randn(uint64_t seed, uint64_t offset_blocks, int sms, int threads_per_sm, float *out, size_t n, char *why, size_t why_len) {
    if (!n) return 0;
    CUcontext ctx = NULL;
    if (!cu(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent", why, why_len)) return -1;
    if (!ctx) { snprintf(why, why_len, "the noise is drawn on a card this thread has not started"); return -1; }
    if (loaded_in != ctx) {
        if (!cu(cuModuleLoadData(&mod, ag_noise_fatbin), "cuModuleLoadData", why, why_len) ||
            !cu(cuModuleGetFunction(&fn, mod, "ag_torch_randn"), "cuModuleGetFunction", why, why_len))
            return -1;
        loaded_in = ctx;
    }
    uint64_t grid = (n + 255) / 256, per_sm = (uint64_t)threads_per_sm / 256;
    if (!per_sm) per_sm = 1;
    if (grid > (uint64_t)sms * per_sm) grid = (uint64_t)sms * per_sm;
    if (!grid) grid = 1;
    uint64_t total = n, stride = 256 * grid, loops = (total + stride * 4 - 1) / (stride * 4);
    CUdeviceptr d = 0;
    if (!cu(cuMemAlloc(&d, n * sizeof(float)), "cuMemAlloc", why, why_len)) return -1;
    void *args[] = {&d, &total, &seed, &offset_blocks, &stride, &loops};
    const int ok = cu(cuLaunchKernel(fn, (unsigned)grid, 1, 1, 256, 1, 1, 0, NULL, args, NULL), "cuLaunchKernel", why, why_len) &&
                   cu(cuMemcpyDtoH(out, d, n * sizeof(float)), "cuMemcpyDtoH", why, why_len);
    cuMemFree(d);
    return ok ? 0 : -1;
}
#else
int ag_torch_randn_card(int card, int *sms, int *threads_per_sm) {
    (void)card, (void)sms, (void)threads_per_sm;
    return -1;
}
int ag_torch_randn(uint64_t seed, uint64_t offset_blocks, int sms, int threads_per_sm, float *out, size_t n, char *why, size_t why_len) {
    (void)seed, (void)offset_blocks, (void)sms, (void)threads_per_sm, (void)out, (void)n;
    snprintf(why, why_len, "the noise is drawn on a card, and this engine was built without one");
    return -1;
}
#endif
