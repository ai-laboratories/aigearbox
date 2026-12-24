#define _GNU_SOURCE
#include "part_load.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int named(const char *name, const char *const *prefixes, int n) {
    for (int i = 0; i < n; i++)
        if (prefixes[i][0] == '!' && !strncmp(name, prefixes[i] + 1, strlen(prefixes[i] + 1))) return 0;
    for (int i = 0; i < n; i++)
        if (prefixes[i][0] != '!' && !strncmp(name, prefixes[i], strlen(prefixes[i]))) return 1;
    return 0;
}

int ag_part_load(const char *path, struct gguf_context *g, struct ggml_context *meta, const char *const *prefixes, int n_prefixes, int take,
                 ggml_backend_t card, struct ggml_context **ctx, ggml_backend_buffer_t *buf, char *why, size_t why_len) {
    *ctx = NULL, *buf = NULL;
    const int64_t n = gguf_get_n_tensors(g);
    int64_t mine = 0;
    for (int64_t i = 0; i < n; i++) mine += named(gguf_get_tensor_name(g, i), prefixes, n_prefixes) == take;
    if (mine == 0) { snprintf(why, why_len, "%s holds none of this part's tensors", path); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(mine + 1), NULL, true};
    *ctx = ggml_init(ip);
    if (!*ctx) { snprintf(why, why_len, "no memory for the part's tensors"); return -1; }
    for (int64_t i = 0; i < n; i++) {
        const char *name = gguf_get_tensor_name(g, i);
        if (named(name, prefixes, n_prefixes) != take) continue;
        struct ggml_tensor *t = ggml_dup_tensor(*ctx, ggml_get_tensor(meta, name));
        ggml_set_name(t, name);
    }
    *buf = ggml_backend_alloc_ctx_tensors(*ctx, card);
    if (!*buf) { snprintf(why, why_len, "the card has no room for the part's weights (%s)", path); return -1; }
    ggml_backend_buffer_set_usage(*buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    FILE *fp = fopen(path, "rb");
    const size_t base = gguf_get_data_offset(g);
    void *b = NULL;
    size_t cap = 0;
    int ok = fp != NULL;
    for (int64_t i = 0; ok && i < n; i++) {
        struct ggml_tensor *t = ggml_get_tensor(*ctx, gguf_get_tensor_name(g, i));
        if (!t) continue;
        const size_t nb = ggml_nbytes(t);
        if (nb > cap) {
            void *nb2 = realloc(b, nb);
            if (!nb2) { ok = 0; break; }
            b = nb2, cap = nb;
        }
        ok = fseeko(fp, (off_t)(base + gguf_get_tensor_offset(g, i)), SEEK_SET) == 0 && fread(b, 1, nb, fp) == nb;
        if (ok) ggml_backend_tensor_set(t, b, 0, nb);
    }
    free(b);
    if (fp) fclose(fp);
    if (!ok) { snprintf(why, why_len, "%s could not be read whole", path); return -1; }
    return 0;
}
