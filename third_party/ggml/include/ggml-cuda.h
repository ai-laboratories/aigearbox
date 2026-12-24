#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

// AIGearbox (AIGEARBOX-FINAL step 17, Mosaic's warm copy): with GGML_CUDA_WARM=1 set before its buffers are made, a model's card part goes
// down into the computer's memory, its card memory let go and its addresses kept, and comes back up the same. down: the buffers in refill
// not copied (the caller fills them again as they come up: a model's weights from its file's mapping), a buffer named in part_buf only
// its parts copied (part_off[i], part_len[i] bytes; a cache's blocks in use), any other whole; 0 with the bytes copied, the card
// memory let go and the card buffers it could not take (made by cudaMalloc), or -1 with why, nothing changed. need: the card memory its
// coming up takes. up: each buffer mapped again, its copy put back, then the caller's n fills (n_fill[i] bytes from src[i] to dst[i] on
// the card); 0; -1 the card had no room (still down, as it was); -2 a copy up failed (its card part lost).
GGML_BACKEND_API int    ggml_backend_cuda_warm_down(ggml_backend_buffer_t const * refill, int n_refill, ggml_backend_buffer_t const * part_buf,
                                                    const size_t * part_off, const size_t * part_len, int n_part, size_t * copied,
                                                    size_t * let_go, size_t * kept, char * why, size_t why_len);
GGML_BACKEND_API size_t ggml_backend_cuda_warm_need(void);
GGML_BACKEND_API int    ggml_backend_cuda_warm_up(void * const * dst, const void * const * src, const size_t * n_fill, int n, char * why,
                                                  size_t why_len);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
