#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t rk_ctx;
enum { RK_MAX_DIMS = 16, RK_MAX_NAME = 256, RK_INT8_MM_INT8_TO_INT32 = 2, RK_LAYOUT_NATIVE = 1 };
typedef struct {
    char name[RK_MAX_NAME];
    uint32_t n_dims, dims[RK_MAX_DIMS], size;
    int type;
} rk_tensor_attr;
typedef struct { rk_tensor_attr A, B, C; } rk_io_attr;
typedef struct {
    int32_t M, K, N;
    int type;
    int16_t B_layout, B_quant_type, AC_layout, AC_quant_type;
    int32_t iommu_domain_id;
    int16_t group_size;
    int8_t reserved[34];
} rk_matmul_info;
typedef struct {
    void *virt_addr;
    uint64_t phys_addr;
    int32_t fd, offset;
    uint32_t size, flags;
    void *priv_data;
} rk_mem;

static int (*mm_create)(rk_ctx *, rk_matmul_info *, rk_io_attr *);
static int (*mm_set_io_mem)(rk_ctx, rk_mem *, rk_tensor_attr *);
static int (*mm_set_core_mask)(rk_ctx, int);
static int (*mm_run)(rk_ctx);
static int (*mm_destroy)(rk_ctx);
static rk_mem *(*mem_create)(rk_ctx, uint32_t);
static int (*mem_destroy)(rk_ctx, rk_mem *);

typedef struct {
    int core, M, K, N, ok;
    rk_ctx ctx;
    rk_mem *a, *b, *c;
    long runs;
    double seconds;
} core_t;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static int core_open(core_t *c) {
    rk_matmul_info info;
    rk_io_attr io;
    memset(&info, 0, sizeof(info));
    memset(&io, 0, sizeof(io));
    info.M = c->M, info.K = c->K, info.N = c->N, info.type = RK_INT8_MM_INT8_TO_INT32;
    info.B_layout = RK_LAYOUT_NATIVE, info.AC_layout = RK_LAYOUT_NATIVE;
    if (mm_create(&c->ctx, &info, &io) != 0) { c->ctx = 0; return -1; }
    if (mm_set_core_mask(c->ctx, 1 << c->core) != 0) return -1;
    c->a = mem_create(c->ctx, io.A.size), c->b = mem_create(c->ctx, io.B.size), c->c = mem_create(c->ctx, io.C.size);
    if (!c->a || !c->b || !c->c) return -1;
    memset(c->a->virt_addr, 1, io.A.size);
    memset(c->b->virt_addr, 1, io.B.size);
    if (mm_set_io_mem(c->ctx, c->a, &io.A) != 0 || mm_set_io_mem(c->ctx, c->b, &io.B) != 0 || mm_set_io_mem(c->ctx, c->c, &io.C) != 0)
        return -1;
    return mm_run(c->ctx) == 0 ? 0 : -1;
}

static void core_close(core_t *c) {
    if (!c->ctx) return;
    if (c->a) mem_destroy(c->ctx, c->a);
    if (c->b) mem_destroy(c->ctx, c->b);
    if (c->c) mem_destroy(c->ctx, c->c);
    mm_destroy(c->ctx);
    c->ctx = 0, c->a = c->b = c->c = NULL;
}

static void *core_main(void *p) {
    core_t *c = p;
    double t0 = now_s();
    c->runs = 0, c->ok = 1;
    while (now_s() - t0 < 0.3)
        if (mm_run(c->ctx) != 0) { c->ok = 0; return NULL; }
    t0 = now_s();
    do {
        if (mm_run(c->ctx) != 0) { c->ok = 0; break; }
        c->runs++;
    } while (now_s() - t0 < 1.0);
    c->seconds = now_s() - t0;
    return NULL;
}

static double measure(int cores, int M, int K, int N) {
    core_t c[8];
    pthread_t th[8];
    memset(c, 0, sizeof(c));
    int opened = 1;
    for (int i = 0; i < cores; i++) {
        c[i].core = i, c[i].M = M, c[i].K = K, c[i].N = N;
        if (core_open(&c[i]) != 0) { opened = 0; break; }
    }
    double tops = -1;
    if (opened) {
        for (int i = 0; i < cores; i++) pthread_create(&th[i], NULL, core_main, &c[i]);
        for (int i = 0; i < cores; i++) pthread_join(th[i], NULL);
        tops = 0;
        for (int i = 0; i < cores; i++) {
            if (!c[i].ok || c[i].seconds <= 0) { tops = -1; break; }
            tops += 2.0 * M * (double)K * N * (double)c[i].runs / c[i].seconds / 1e12;
        }
    }
    for (int i = 0; i < cores; i++) core_close(&c[i]);
    return tops;
}

int main(int argc, char **argv) {
    const char *lib = NULL;
    int cores = 0, json = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--lib") && i + 1 < argc) lib = argv[++i];
        else if (!strcmp(argv[i], "--cores") && i + 1 < argc) cores = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json")) json = 1;
        else { fprintf(stderr, "npu_tops --lib <librknnrt.so> [--cores N] [--json]\n"); return 2; }
    }
    if (!lib || cores < 0 || cores > 8) { fprintf(stderr, "npu_tops --lib <librknnrt.so> [--cores N] [--json]\n"); return 2; }
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "npu_tops: Rockchip's runtime could not be opened: %s\n", dlerror()); return 1; }
    mm_create = (int (*)(rk_ctx *, rk_matmul_info *, rk_io_attr *))dlsym(h, "rknn_matmul_create");
    mm_set_io_mem = (int (*)(rk_ctx, rk_mem *, rk_tensor_attr *))dlsym(h, "rknn_matmul_set_io_mem");
    mm_set_core_mask = (int (*)(rk_ctx, int))dlsym(h, "rknn_matmul_set_core_mask");
    mm_run = (int (*)(rk_ctx))dlsym(h, "rknn_matmul_run");
    mm_destroy = (int (*)(rk_ctx))dlsym(h, "rknn_matmul_destroy");
    mem_create = (rk_mem * (*)(rk_ctx, uint32_t)) dlsym(h, "rknn_create_mem");
    mem_destroy = (int (*)(rk_ctx, rk_mem *))dlsym(h, "rknn_destroy_mem");
    if (!mm_create || !mm_set_io_mem || !mm_set_core_mask || !mm_run || !mm_destroy || !mem_create || !mem_destroy) {
        fprintf(stderr, "npu_tops: the runtime has no matmul API (librknnrt 1.5 or later is needed)\n");
        return 1;
    }
    for (int n = 3; !cores && n >= 1; n--)
        if (measure(n, 1024, 1024, 1024) > 0) cores = n;
    if (!cores) { fprintf(stderr, "npu_tops: the NPU took no product on any core\n"); return 1; }
    static const int SIZES[][3] = {{4096, 4096, 4096}, {2048, 4096, 4096}, {1024, 4096, 4096}, {2048, 2048, 2048}, {1024, 1024, 1024}};
    double best = -1;
    int bm = 0, bk = 0, bn = 0;
    for (size_t s = 0; s < sizeof(SIZES) / sizeof(*SIZES); s++) {
        const double t = measure(cores, SIZES[s][0], SIZES[s][1], SIZES[s][2]);
        if (!json) fprintf(stderr, "npu_tops: %d×%d×%d on %d cores: %s%.2f TOPS\n", SIZES[s][0], SIZES[s][1], SIZES[s][2], cores,
                           t < 0 ? "refused, " : "", t < 0 ? 0 : t);
        if (t > best) best = t, bm = SIZES[s][0], bk = SIZES[s][1], bn = SIZES[s][2];
    }
    if (best <= 0) { fprintf(stderr, "npu_tops: the NPU took none of the sizes\n"); return 1; }
    if (json) printf("{\"tops\": %.2f, \"cores\": %d, \"M\": %d, \"K\": %d, \"N\": %d, \"precision\": \"int8\"}\n", best, cores, bm, bk, bn);
    else printf("%.2f TOPS at INT8 on %d cores (%d×%d×%d)\n", best, cores, bm, bk, bn);
    return 0;
}
