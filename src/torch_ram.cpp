#include "torch_ram.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdlib>
#include <map>
#include <mutex>

namespace {

thread_local bool to_ram = false;
std::mutex mu;
std::map<void *, size_t> blocks;
size_t placed = 0;

using malloc_fn = cudaError_t (*)(void **, size_t);
using free_fn = cudaError_t (*)(void *);

malloc_fn cuda_malloc() {
    static const malloc_fn f = reinterpret_cast<malloc_fn>(dlsym(RTLD_NEXT, "cudaMalloc"));
    return f;
}

free_fn cuda_free() {
    static const free_fn f = reinterpret_cast<free_fn>(dlsym(RTLD_NEXT, "cudaFree"));
    return f;
}

}

size_t agt_ram_asked() {
    const char *s = getenv("AG_RAM_BYTES");
    return s && *s ? static_cast<size_t>(strtoull(s, nullptr, 10)) : 0;
}

size_t agt_ram_now() {
    std::lock_guard<std::mutex> g(mu);
    return placed;
}

agt_ram_scope::agt_ram_scope(bool on) : was_(to_ram) { to_ram = on; }
agt_ram_scope::~agt_ram_scope() { to_ram = was_; }

extern "C" __attribute__((visibility("default"))) cudaError_t cudaMalloc(void **ptr, size_t size) {
    if (to_ram) {
        void *host = nullptr, *card = nullptr;
        cudaError_t e = cudaHostAlloc(&host, size ? size : 1, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(&card, host, 0);
        if (e == cudaSuccess && card == host) {
            std::lock_guard<std::mutex> g(mu);
            blocks[host] = size;
            placed += size;
            *ptr = host;
            return cudaSuccess;
        }
        if (host) cudaFreeHost(host);
        (void)cudaGetLastError();
    }
    const malloc_fn f = cuda_malloc();
    return f ? f(ptr, size) : cudaErrorInitializationError;
}

extern "C" __attribute__((visibility("default"))) cudaError_t cudaFree(void *ptr) {
    {
        std::lock_guard<std::mutex> g(mu);
        const auto i = blocks.find(ptr);
        if (i != blocks.end()) {
            placed -= i->second;
            blocks.erase(i);
            return cudaFreeHost(ptr);
        }
    }
    const free_fn f = cuda_free();
    return f ? f(ptr) : cudaErrorInitializationError;
}

extern "C" __attribute__((visibility("default"))) size_t agt_ram_placed(void) { return agt_ram_now(); }
