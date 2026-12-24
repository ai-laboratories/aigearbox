#include <stdio.h>
#include <string.h>

#include "ggml.h"
#include "gguf.h"

static int wanted(const char *name, int argc, char **argv) {
    if (argc <= 2) return 1;
    for (int i = 2; i < argc; i++)
        if (strncmp(name, argv[i], strlen(argv[i])) == 0) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gguf_info <file.gguf> [prefix ...]\n"); return 2; }
    struct ggml_context *ctx = NULL;
    struct gguf_init_params gp = {true, &ctx};
    struct gguf_context *g = gguf_init_from_file(argv[1], gp);
    if (!g) { fprintf(stderr, "%s is not a GGUF file ggml can read\n", argv[1]); return 1; }
    int64_t nkv = gguf_get_n_kv(g);
    for (int64_t i = 0; i < nkv; i++) {
        const char *key = gguf_get_key(g, i);
        enum gguf_type t = gguf_get_kv_type(g, i);
        printf("%s = ", key);
        switch (t) {
            case GGUF_TYPE_STRING: {
                const char *s = gguf_get_val_str(g, i);
                size_t n = strlen(s);
                if (n > 100) printf("[%zu characters]\n", n); else printf("\"%s\"\n", s);
                break;
            }
            case GGUF_TYPE_ARRAY: {
                enum gguf_type at = gguf_get_arr_type(g, i);
                size_t n = gguf_get_arr_n(g, i);
                if (n > 16 || at == GGUF_TYPE_STRING) { printf("[%zu of %s]\n", n, gguf_type_name(at)); break; }
                printf("[");
                for (size_t k = 0; k < n; k++) {
                    const void *d = gguf_get_arr_data(g, i);
                    if (at == GGUF_TYPE_INT32) printf("%s%d", k ? ", " : "", ((const int32_t *)d)[k]);
                    else if (at == GGUF_TYPE_UINT32) printf("%s%u", k ? ", " : "", ((const uint32_t *)d)[k]);
                    else if (at == GGUF_TYPE_BOOL) printf("%s%d", k ? ", " : "", ((const int8_t *)d)[k]);
                    else if (at == GGUF_TYPE_FLOAT32) printf("%s%g", k ? ", " : "", ((const float *)d)[k]);
                    else { printf("%s?", k ? ", " : ""); }
                }
                printf("]\n");
                break;
            }
            case GGUF_TYPE_UINT32: printf("%u\n", gguf_get_val_u32(g, i)); break;
            case GGUF_TYPE_INT32: printf("%d\n", gguf_get_val_i32(g, i)); break;
            case GGUF_TYPE_UINT64: printf("%llu\n", (unsigned long long)gguf_get_val_u64(g, i)); break;
            case GGUF_TYPE_FLOAT32: printf("%g\n", gguf_get_val_f32(g, i)); break;
            case GGUF_TYPE_BOOL: printf("%s\n", gguf_get_val_bool(g, i) ? "true" : "false"); break;
            default: printf("(%s)\n", gguf_type_name(t));
        }
    }
    int64_t nt = gguf_get_n_tensors(g);
    printf("-- %lld tensors\n", (long long)nt);
    for (int64_t i = 0; i < nt; i++) {
        const char *name = gguf_get_tensor_name(g, i);
        if (!wanted(name, argc, argv)) continue;
        struct ggml_tensor *t = ggml_get_tensor(ctx, name);
        printf("%-44s %-6s [%lld, %lld, %lld, %lld] %.1f MiB\n", name, ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1],
               (long long)t->ne[2], (long long)t->ne[3], ggml_nbytes(t) / 1048576.0);
    }
    gguf_free(g);
    ggml_free(ctx);
    return 0;
}
