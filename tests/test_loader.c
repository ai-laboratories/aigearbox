#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/loader.h"
#include "ggml.h"
#include "gguf.h"
#ifdef AG_WITH_CUDA
#include "ggml-alloc.h"
#include "ggml-backend.h"
#endif

static int failures = 0;
#define CHECK(cond, ...) do { if (cond) { printf("PASS "); printf(__VA_ARGS__); printf("\n"); } \
                              else { failures++; printf("FAIL "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int write_st(const char *path, const char *header, const void *data, size_t data_len) {
    size_t hl = strlen(header), padded = (hl + 7) / 8 * 8;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    unsigned char len8[8];
    for (int i = 0; i < 8; i++) len8[i] = (unsigned char)((uint64_t)padded >> (8 * i));
    fwrite(len8, 1, 8, f);
    fwrite(header, 1, hl, f);
    for (size_t i = hl; i < padded; i++) fputc(' ', f);
    fwrite(data, 1, data_len, f);
    fclose(f);
    return 0;
}

static double e4m3_value(unsigned b) {
    int sign = b >> 7, exp = (b >> 3) & 0xF, man = b & 7;
    double v = exp == 0 ? man / 8.0 * pow(2.0, -6) : (1.0 + man / 8.0) * pow(2.0, exp - 7);
    return sign ? -v : v;
}

#ifdef AG_WITH_CUDA
static void through_the_card(const ag_tensors *t, const char *what) {
    ggml_backend_load_all();
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_t card = gpu ? ggml_backend_dev_init(gpu, NULL) : NULL;
    if (!card) { failures++; printf("FAIL %s: the card could not be opened\n", what); return; }
    struct ggml_init_params ip = {(size_t)(t->n + 1) * ggml_tensor_overhead(), NULL, true};
    struct ggml_context *on = ggml_init(ip);
    struct ggml_tensor **dev = calloc((size_t)t->n, sizeof(*dev));
    for (int i = 0; i < t->n; i++) dev[i] = ggml_dup_tensor(on, t->list[i]);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(on, card);
    int same = buf != NULL;
    for (int i = 0; same && i < t->n; i++) {
        size_t nb = ggml_nbytes(t->list[i]);
        void *back = malloc(nb);
        ggml_backend_tensor_set(dev[i], t->list[i]->data, 0, nb);
        ggml_backend_tensor_get(dev[i], back, 0, nb);
        if (memcmp(back, t->list[i]->data, nb) != 0) same = 0;
        free(back);
    }
    CHECK(same, "%s: every tensor to the card (%s) and back, byte for byte", what, ggml_backend_name(card));
    if (buf) ggml_backend_buffer_free(buf);
    free(dev);
    ggml_free(on);
    ggml_backend_free(card);
}
#endif

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    char path[1024], why[512];

    float f32[6] = {1.0f, -2.5f, 3.25f, -0.0f, 1e-30f, 65504.0f};
    uint16_t f16[4] = {0x0001, 0x7bff, 0x8000, 0x3c00};
    uint16_t bf16[4] = {0x3f80, 0xc000, 0x0001, 0x7f7f};
    unsigned char f8[256];
    for (int i = 0; i < 256; i++) f8[i] = (unsigned char)i;
    unsigned char data[24 + 8 + 8 + 256];
    memcpy(data, f32, 24);
    memcpy(data + 24, f16, 8);
    memcpy(data + 32, bf16, 8);
    memcpy(data + 40, f8, 256);
    const char *header =
        "{\"__metadata__\": {\"format\": \"pt\", \"note\": \"a \\\"quoted\\\" word, \\u00e9\"},"
        " \"layer.0.w\": {\"dtype\": \"F32\", \"shape\": [2, 3], \"data_offsets\": [0, 24]},"
        " \"layer.0.h\": {\"shape\": [4], \"data_offsets\": [24, 32], \"dtype\": \"F16\"},"
        " \"layer.0.b\": {\"dtype\": \"BF16\", \"shape\": [2, 2], \"data_offsets\": [32, 40]},"
        " \"layer.0.q\": {\"dtype\": \"F8_E4M3\", \"shape\": [16, 16], \"data_offsets\": [40, 296]}}";
    snprintf(path, sizeof(path), "%s/four.safetensors", dir);
    write_st(path, header, data, sizeof(data));

    ag_tensors t;
    int rc = ag_load_safetensors(path, &t, why, sizeof(why));
    CHECK(rc == 0 && t.n == 4, ".safetensors read: %d tensors (%s)", rc == 0 ? t.n : -1, rc == 0 ? "ok" : why);
    if (rc == 0) {
        struct ggml_tensor *w = ag_tensor(&t, "layer.0.w"), *h = ag_tensor(&t, "layer.0.h"), *b = ag_tensor(&t, "layer.0.b"), *q = ag_tensor(&t, "layer.0.q");
        CHECK(w && w->type == GGML_TYPE_F32 && w->ne[0] == 3 && w->ne[1] == 2 && memcmp(w->data, f32, 24) == 0,
              "F32 [2, 3] held as ne {3, 2}, byte for byte (-0 and a denormal among them)");
        CHECK(h && h->type == GGML_TYPE_F16 && h->ne[0] == 4 && memcmp(h->data, f16, 8) == 0, "F16 byte for byte (its subnormal, its largest, -0)");
        CHECK(b && b->type == GGML_TYPE_BF16 && b->ne[0] == 2 && b->ne[1] == 2 && memcmp(b->data, bf16, 8) == 0, "BF16 held as BF16, byte for byte");
        int exact = q && q->type == GGML_TYPE_F16 && q->ne[0] == 16 && q->ne[1] == 16, nans = 0;
        for (int i = 0; exact && i < 256; i++) {
            float got = ggml_fp16_to_fp32(((ggml_fp16_t *)q->data)[i]);
            if ((i & 0x7f) == 0x7f) { if (isnan(got)) nans++; else exact = 0; continue; }
            if ((double)got != e4m3_value((unsigned)i) || !!signbit(got) != (i >> 7)) exact = 0;
        }
        CHECK(exact && nans == 2, "FP8 E4M3: all 256 values held at F16 exactly, its NaN a NaN (%d NaN)", nans);
#ifdef AG_WITH_CUDA
        through_the_card(&t, ".safetensors");
#endif
        ag_tensors_free(&t);
    }

    snprintf(path, sizeof(path), "%s/i64.safetensors", dir);
    write_st(path, "{\"ids\": {\"dtype\": \"I64\", \"shape\": [3], \"data_offsets\": [0, 24]}}", data, 24);
    rc = ag_load_safetensors(path, &t, why, sizeof(why));
    CHECK(rc != 0 && strstr(why, "I64") && strstr(why, "ids"), "an I64 tensor refused by its name and kind: %s", why);
    snprintf(path, sizeof(path), "%s/short.safetensors", dir);
    write_st(path, "{\"w\": {\"dtype\": \"F32\", \"shape\": [100], \"data_offsets\": [0, 400]}}", data, 24);
    rc = ag_load_safetensors(path, &t, why, sizeof(why));
    CHECK(rc != 0 && strstr(why, "lie past the file"), "a tensor whose bytes lie past the file refused: %s", why);
    snprintf(path, sizeof(path), "%s/shape.safetensors", dir);
    write_st(path, "{\"w\": {\"dtype\": \"F16\", \"shape\": [3], \"data_offsets\": [0, 8]}}", data, 24);
    rc = ag_load_safetensors(path, &t, why, sizeof(why));
    CHECK(rc != 0 && strstr(why, "not its shape"), "a tensor whose bytes are not its shape's refused: %s", why);

    struct ggml_init_params ip = {1 << 20, NULL, false};
    struct ggml_context *src = ggml_init(ip);
    struct ggml_tensor *a = ggml_new_tensor_1d(src, GGML_TYPE_F32, 8);
    ggml_set_name(a, "token_embd.norm");
    for (int i = 0; i < 8; i++) ((float *)a->data)[i] = (float)i * 0.5f - 1.0f;
    float plain[64];
    for (int i = 0; i < 64; i++) plain[i] = sinf((float)i * 0.37f) * 3.0f;
    struct ggml_tensor *k = ggml_new_tensor_2d(src, GGML_TYPE_Q4_0, 32, 2);
    ggml_set_name(k, "blk.0.attn_k.weight");
    ggml_quantize_chunk(GGML_TYPE_Q4_0, plain, k->data, 0, 2, 32, NULL);
    struct gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "test");
    gguf_add_tensor(g, a);
    gguf_add_tensor(g, k);
    snprintf(path, sizeof(path), "%s/two.gguf", dir);
    int wrote = gguf_write_to_file(g, path, false);
    gguf_free(g);
    rc = ag_load_gguf(path, &t, why, sizeof(why));
    CHECK(wrote && rc == 0 && t.n == 2, "GGUF read: %d tensors (%s)", rc == 0 ? t.n : -1, rc == 0 ? "ok" : why);
    if (rc == 0) {
        struct ggml_tensor *ra = ag_tensor(&t, "token_embd.norm"), *rk = ag_tensor(&t, "blk.0.attn_k.weight");
        CHECK(ra && ra->type == GGML_TYPE_F32 && memcmp(ra->data, a->data, ggml_nbytes(a)) == 0, "GGUF F32 byte for byte");
        CHECK(rk && rk->type == GGML_TYPE_Q4_0 && rk->ne[0] == 32 && rk->ne[1] == 2 && memcmp(rk->data, k->data, ggml_nbytes(k)) == 0,
              "GGUF Q4_0 kept quantized, byte for byte (%zu bytes)", ggml_nbytes(k));
#ifdef AG_WITH_CUDA
        through_the_card(&t, "GGUF");
#endif
        ag_tensors_free(&t);
    }
    ggml_free(src);

    printf("== loader %d\n", failures);
    return failures ? 1 : 0;
}
