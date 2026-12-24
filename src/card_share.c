#include "card_share.h"

#include <stdio.h>

#ifdef AG_WITH_CUDA
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

static int cu_ok(CUresult r, const char *what, char *why, size_t why_len) {
    if (r == CUDA_SUCCESS) return 1;
    const char *s = NULL;
    cuGetErrorString(r, &s);
    snprintf(why, why_len, "the card's share could not be made (%s: %s)", what, s ? s : "unknown");
    return 0;
}

int ag_card_share(int card, int sms, int *given, char *why, size_t why_len) {
    CUdevice dev;
    CUcontext primary;
    CUdevResource all, part, rest;
    unsigned int groups = 1;
    if (!cu_ok(cuInit(0), "cuInit", why, why_len) || !cu_ok(cuDeviceGet(&dev, card), "cuDeviceGet", why, why_len) ||
        !cu_ok(cuDevicePrimaryCtxRetain(&primary, dev), "cuDevicePrimaryCtxRetain", why, why_len) ||
        !cu_ok(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM), "cuDeviceGetDevResource", why, why_len))
        return -1;
    if (sms <= 0 || (unsigned)sms > all.sm.smCount) {
        snprintf(why, why_len, "a share of %d SMs was asked of a card that has %u", sms, all.sm.smCount);
        return -1;
    }
    if (!cu_ok(cuDevSmResourceSplitByCount(&part, &groups, &all, &rest, 0, (unsigned)sms), "cuDevSmResourceSplitByCount", why, why_len))
        return -1;
    if (groups < 1) { snprintf(why, why_len, "the card's SMs could not be split into a share of %d", sms); return -1; }
    CUdevResourceDesc desc;
    CUgreenCtx green;
    CUcontext ctx;
    if (!cu_ok(cuDevResourceGenerateDesc(&desc, &part, 1), "cuDevResourceGenerateDesc", why, why_len) ||
        !cu_ok(cuGreenCtxCreate(&green, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM), "cuGreenCtxCreate", why, why_len) ||
        !cu_ok(cuCtxFromGreenCtx(&ctx, green), "cuCtxFromGreenCtx", why, why_len) || !cu_ok(cuCtxSetCurrent(ctx), "cuCtxSetCurrent", why, why_len))
        return -1;
    if (given) *given = (int)part.sm.smCount;
    return 0;
}

int ag_card_facts(int card, int *cc_major, int *cc_minor, int *sms, int *sm_step, char *driver, size_t driver_len) {
    CUdevice dev;
    int ver = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, card) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS || cuDriverGetVersion(&ver) != CUDA_SUCCESS)
        return -1;
    snprintf(driver, driver_len, "%d.%d", ver / 1000, ver % 1000 / 10);
    *sm_step = 0;
    CUdevResource all, part, rest;
    unsigned int groups = 1;
    if (cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
        cuDevSmResourceSplitByCount(&part, &groups, &all, &rest, 0, 1) == CUDA_SUCCESS && groups >= 1)
        *sm_step = (int)part.sm.smCount;
    return 0;
}

int ag_card_bandwidth(int card, double *bps) {
    CUdevice dev;
    int khz = 0, bits = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, card) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev) != CUDA_SUCCESS || khz <= 0 || bits <= 0)
        return -1;
    *bps = 2.0 * (double)khz * 1000.0 * (double)bits / 8.0;
    return 0;
}

static int nvml_ready(void);
static int (*nv_count)(unsigned int *);
int ag_card_count(void) {
    unsigned int n = 0;
    return nvml_ready() && nv_count && nv_count(&n) == 0 ? (int)n : -1;
}

typedef struct { unsigned long long total, free, used; } nvml_memory;
typedef struct { unsigned int version; unsigned long long total, reserved, free, used; } nvml_memory2;
#define NVML_MEMORY2_VERSION ((unsigned int)(sizeof(nvml_memory2) | (2u << 24)))
static int (*nv_by_bus)(const char *, void **), (*nv_mem)(void *, nvml_memory *), (*nv_count)(unsigned int *);
static int (*nv_mem2)(void *, nvml_memory2 *);
static int nvml_ready(void) {
    static int tried, ok;
    static pid_t opened_in;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (tried && ok && opened_in != getpid()) {
        void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        int (*init)(void) = lib ? (int (*)(void))dlsym(lib, "nvmlInit_v2") : NULL;
        ok = init && init() == 0;
        opened_in = getpid();
    }
    if (!tried) {
        tried = 1;
        opened_in = getpid();
        void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        int (*init)(void) = lib ? (int (*)(void))dlsym(lib, "nvmlInit_v2") : NULL;
        nv_by_bus = lib ? (int (*)(const char *, void **))dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2") : NULL;
        nv_mem = lib ? (int (*)(void *, nvml_memory *))dlsym(lib, "nvmlDeviceGetMemoryInfo") : NULL;
        nv_mem2 = lib ? (int (*)(void *, nvml_memory2 *))dlsym(lib, "nvmlDeviceGetMemoryInfo_v2") : NULL;
        nv_count = lib ? (int (*)(unsigned int *))dlsym(lib, "nvmlDeviceGetCount_v2") : NULL;
        ok = init && nv_by_bus && nv_mem && init() == 0;
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

int ag_card_memory_bus(const char *bus, size_t *total, size_t *used) {
    void *h;
    if (!bus || !*bus || !nvml_ready() || nv_by_bus(bus, &h) != 0) return -1;
    nvml_memory2 m2 = {.version = NVML_MEMORY2_VERSION};
    if (nv_mem2 && nv_mem2(h, &m2) == 0) {
        *used = (size_t)(m2.used > m2.reserved ? m2.used - m2.reserved : 0);
        *total = (size_t)m2.total;
        return 0;
    }
    nvml_memory m;
    if (nv_mem(h, &m) != 0) return -1;
    *used = (size_t)m.used;
    *total = (size_t)m.total;
    return 0;
}

int ag_card_bus(int card, char *bus, size_t n) {
    CUdevice dev;
    return cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&dev, card) == CUDA_SUCCESS && cuDeviceGetPCIBusId(bus, (int)n, dev) == CUDA_SUCCESS ? 0 : -1;
}

int ag_card_memory(int card, size_t *total, size_t *used) {
    char bus[64];
    return ag_card_bus(card, bus, sizeof(bus)) == 0 ? ag_card_memory_bus(bus, total, used) : -1;
}

int ag_card_used(int card, size_t *used) {
    size_t total;
    return ag_card_memory(card, &total, used);
}

typedef int (*rt_int_t)(int);
typedef int (*rt_malloc_t)(void **, size_t);
typedef int (*rt_free_t)(void *);
typedef int (*rt_void_t)(void);
typedef int (*rt_memset_t)(void *, int, size_t);
typedef int (*bl_create_t)(void **);
typedef int (*bl_destroy_t)(void *);
typedef int (*bl_gemm_t)(void *, int, int, int, int, int, const void *, const void *, int, int, const void *, int, int, const void *,
                         void *, int, int, int, int);
enum { OP_N = 0, OP_T = 1, R_8I = 3, R_32I = 10, COMPUTE_32I = 72, GEMM_DEFAULT_TENSOR_OP = 99 };

static void *open_first(const char *const *names, int n) {
    for (int i = 0; i < n; i++) {
        void *h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

int ag_card_tops_int8(int card, double *tops) {
    *tops = 0;
    static const char *const RT[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so"};
    static const char *const BL[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so"};
    void *rt = open_first(RT, 3), *bl = rt ? open_first(BL, 3) : NULL;
    if (!rt || !bl) {
        if (rt) dlclose(rt);
        return -1;
    }
    rt_int_t set_device = (rt_int_t)dlsym(rt, "cudaSetDevice");
    rt_malloc_t dmalloc = (rt_malloc_t)dlsym(rt, "cudaMalloc");
    rt_free_t dfree = (rt_free_t)dlsym(rt, "cudaFree");
    rt_void_t dsync = (rt_void_t)dlsym(rt, "cudaDeviceSynchronize");
    rt_memset_t dmemset = (rt_memset_t)dlsym(rt, "cudaMemset");
    bl_create_t create = (bl_create_t)dlsym(bl, "cublasCreate_v2");
    bl_destroy_t destroy = (bl_destroy_t)dlsym(bl, "cublasDestroy_v2");
    bl_gemm_t gemm = (bl_gemm_t)dlsym(bl, "cublasGemmEx");
    int rc = -1;
    void *h = NULL, *a = NULL, *b = NULL, *c = NULL;
    const int n = 8192;
    const size_t nn = (size_t)n * n;
    if (set_device && dmalloc && dfree && dsync && dmemset && create && destroy && gemm && set_device(card) == 0 && create(&h) == 0 &&
        dmalloc(&a, nn) == 0 && dmalloc(&b, nn) == 0 && dmalloc(&c, nn * 4) == 0 && dmemset(a, 1, nn) == 0 && dmemset(b, 1, nn) == 0) {
        const int one = 1, zero = 0;
        int ok = gemm(h, OP_T, OP_N, n, n, n, &one, a, R_8I, n, b, R_8I, n, &zero, c, R_32I, n, COMPUTE_32I, GEMM_DEFAULT_TENSOR_OP) == 0 &&
                 dsync() == 0;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        long done = 0;
        double el = 0;
        while (ok && el < 0.5) {
            for (int k = 0; ok && k < 4; k++)
                ok = gemm(h, OP_T, OP_N, n, n, n, &one, a, R_8I, n, b, R_8I, n, &zero, c, R_32I, n, COMPUTE_32I, GEMM_DEFAULT_TENSOR_OP) == 0;
            ok = ok && dsync() == 0;
            if (ok) done += 4;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            el = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;
        }
        if (ok && done > 0 && el > 0) *tops = 2.0 * n * (double)n * n * (double)done / el / 1e12, rc = 0;
    }
    if (a) dfree(a);
    if (b) dfree(b);
    if (c) dfree(c);
    if (h) destroy(h);
    dlclose(bl);
    dlclose(rt);
    return rc;
}

#else

int ag_card_share(int card, int sms, int *given, char *why, size_t why_len) {
    (void)card, (void)sms, (void)given;
    snprintf(why, why_len, "a share of a card's SMs needs the engine's CUDA build");
    return -1;
}

int ag_card_used(int card, size_t *used) {
    (void)card, (void)used;
    return -1;
}

int ag_card_memory(int card, size_t *total, size_t *used) {
    (void)card, (void)total, (void)used;
    return -1;
}

int ag_card_memory_bus(const char *bus, size_t *total, size_t *used) {
    (void)bus, (void)total, (void)used;
    return -1;
}

int ag_card_bus(int card, char *bus, size_t n) {
    (void)card, (void)bus, (void)n;
    return -1;
}

int ag_card_facts(int card, int *cc_major, int *cc_minor, int *sms, int *sm_step, char *driver, size_t driver_len) {
    (void)card, (void)cc_major, (void)cc_minor, (void)sms, (void)sm_step, (void)driver, (void)driver_len;
    return -1;
}

int ag_card_bandwidth(int card, double *bps) {
    (void)card, (void)bps;
    return -1;
}

int ag_card_tops_int8(int card, double *tops) {
    (void)card;
    *tops = 0;
    return -1;
}

int ag_card_count(void) { return -1; }

#endif
