#include "aigearbox/loader.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "json.h"

#define AG_MAX_NAME 256

static int fail(char *why, size_t why_len, const char *fmt, ...) {
    if (why && why_len) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(why, why_len, fmt, ap);
        va_end(ap);
    }
    return -1;
}

void ag_tensors_free(ag_tensors *t) {
    if (!t) return;
    if (t->ctx) ggml_free(t->ctx);
    free(t->list);
    memset(t, 0, sizeof(*t));
}

struct ggml_tensor *ag_tensor(const ag_tensors *t, const char *name) {
    for (int i = 0; t && i < t->n; i++)
        if (strcmp(ggml_get_name(t->list[i]), name) == 0) return t->list[i];
    return NULL;
}

ggml_fp16_t ag_e4m3_to_f16(unsigned char b) {
    int sign = b >> 7, exp = (b >> 3) & 0xF, man = b & 0x7;
    float v;
    if (exp == 0xF && man == 0x7) return ggml_fp32_to_fp16(sign ? -NAN : NAN);
    if (exp == 0) v = ldexpf((float)man, -9);
    else v = ldexpf((float)(8 + man), exp - 10);
    return ggml_fp32_to_fp16(sign ? -v : v);
}

typedef struct st_entry {
    char name[AG_MAX_NAME];
    char dtype[16];
    int nd;
    int64_t shape[GGML_MAX_DIMS];
    int64_t begin, end;
    int skip;
} st_entry;

static int st_kind(const char *dtype, enum ggml_type *as, size_t *width) {
    if (!strcmp(dtype, "F32")) { *as = GGML_TYPE_F32; *width = 4; return 1; }
    if (!strcmp(dtype, "F16")) { *as = GGML_TYPE_F16; *width = 2; return 1; }
    if (!strcmp(dtype, "BF16")) { *as = GGML_TYPE_BF16; *width = 2; return 1; }
    if (!strcmp(dtype, "F8_E4M3")) { *as = GGML_TYPE_F16; *width = 1; return 1; }
    return 0;
}

static int st_entry_read(ag_json *j, st_entry *e, char *why, size_t why_len) {
    int got_dtype = 0, got_shape = 0, got_offsets = 0;
    char key[32];
    if (!ag_json_take(j, '{')) return fail(why, why_len, "tensor %s: its line is not an object", e->name);
    if (ag_json_take(j, '}')) return fail(why, why_len, "tensor %s: its line is empty", e->name);
    do {
        if (!ag_json_string(j, key, sizeof(key)) || !ag_json_take(j, ':')) return fail(why, why_len, "tensor %s: its line cannot be read", e->name);
        if (!strcmp(key, "dtype")) {
            if (!ag_json_string(j, e->dtype, sizeof(e->dtype))) return fail(why, why_len, "tensor %s: its dtype is not a word", e->name);
            got_dtype = 1;
        } else if (!strcmp(key, "shape")) {
            e->nd = 0;
            if (!ag_json_take(j, '[')) return fail(why, why_len, "tensor %s: its shape is not a list", e->name);
            if (!ag_json_take(j, ']')) {
                do {
                    int64_t d;
                    if (!ag_json_int(j, &d) || d < 0) return fail(why, why_len, "tensor %s: a size of its shape is not a whole number", e->name);
                    if (e->nd == GGML_MAX_DIMS) return fail(why, why_len, "tensor %s has more than %d dimensions", e->name, GGML_MAX_DIMS);
                    e->shape[e->nd++] = d;
                } while (ag_json_take(j, ','));
                if (!ag_json_take(j, ']')) return fail(why, why_len, "tensor %s: its shape does not end", e->name);
            }
            got_shape = 1;
        } else if (!strcmp(key, "data_offsets")) {
            if (!ag_json_take(j, '[') || !ag_json_int(j, &e->begin) || !ag_json_take(j, ',') || !ag_json_int(j, &e->end) || !ag_json_take(j, ']'))
                return fail(why, why_len, "tensor %s: its data_offsets are not two whole numbers", e->name);
            got_offsets = 1;
        } else if (!ag_json_skip(j)) {
            return fail(why, why_len, "tensor %s: its line cannot be read", e->name);
        }
    } while (ag_json_take(j, ','));
    if (!ag_json_take(j, '}')) return fail(why, why_len, "tensor %s: its line does not end", e->name);
    if (!got_dtype || !got_shape || !got_offsets) return fail(why, why_len, "tensor %s lacks its dtype, its shape or its data_offsets", e->name);
    return 0;
}

int ag_load_safetensors(const char *path, ag_tensors *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) return fail(why, why_len, "%s cannot be opened: %s", path, strerror(errno));
    unsigned char len8[8];
    char *head = NULL;
    st_entry *ents = NULL;
    int n = 0, cap = 0, rc = -1;
    if (fread(len8, 1, 8, f) != 8) { fail(why, why_len, "%s is too short to be a .safetensors file", path); goto done; }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--) hlen = (hlen << 8) | len8[i];
    if (fseek(f, 0, SEEK_END) != 0) { fail(why, why_len, "%s cannot be measured", path); goto done; }
    long fsize = ftell(f);
    if (fsize < 0 || hlen == 0 || hlen > (uint64_t)fsize - 8 || hlen > (100u << 20)) {
        fail(why, why_len, "%s: its header's length (%llu) does not fit the file", path, (unsigned long long)hlen);
        goto done;
    }
    uint64_t data_start = 8 + hlen, data_len = (uint64_t)fsize - data_start;
    head = malloc(hlen);
    if (!head || fseek(f, 8, SEEK_SET) != 0 || fread(head, 1, hlen, f) != hlen) { fail(why, why_len, "%s: its header cannot be read", path); goto done; }

    ag_json j = {head, head + hlen, 0};
    if (!ag_json_take(&j, '{')) { fail(why, why_len, "%s: its header is not a JSON object", path); goto done; }
    if (!ag_json_take(&j, '}')) {
        do {
            char name[AG_MAX_NAME];
            if (!ag_json_string(&j, name, sizeof(name)) || !ag_json_take(&j, ':')) { fail(why, why_len, "%s: a name of its header cannot be read", path); goto done; }
            if (!strcmp(name, "__metadata__")) {
                if (!ag_json_skip(&j)) { fail(why, why_len, "%s: its __metadata__ cannot be read", path); goto done; }
                continue;
            }
            if (n == cap) {
                cap = cap ? cap * 2 : 64;
                st_entry *more = realloc(ents, (size_t)cap * sizeof(*ents));
                if (!more) { fail(why, why_len, "no memory for %d tensors' lines", cap); goto done; }
                ents = more;
            }
            st_entry *e = &ents[n];
            memset(e, 0, sizeof(*e));
            snprintf(e->name, sizeof(e->name), "%s", name);
            if (st_entry_read(&j, e, why, why_len) != 0) goto done;
            n++;
        } while (ag_json_take(&j, ','));
        if (!ag_json_take(&j, '}')) { fail(why, why_len, "%s: its header does not end where it says", path); goto done; }
    }
    if (j.bad) { fail(why, why_len, "%s: its header is not JSON", path); goto done; }

    size_t need = 0;
    for (int i = 0; i < n; i++) {
        st_entry *e = &ents[i];
        enum ggml_type as = GGML_TYPE_F32;
        size_t width = 0;
        const size_t nl = strlen(e->name);
        if (!st_kind(e->dtype, &as, &width) && nl > 20 && !strcmp(e->name + nl - 20, ".num_batches_tracked") && e->nd == 0) { e->skip = 1; continue; }
        if (!st_kind(e->dtype, &as, &width)) { fail(why, why_len, "tensor %s is %s, which AIGearbox does not read", e->name, e->dtype); goto done; }
        if (strlen(e->name) >= GGML_MAX_NAME) { fail(why, why_len, "tensor %s: its name is longer than ggml holds (%d)", e->name, GGML_MAX_NAME - 1); goto done; }
        uint64_t count = 1;
        for (int d = 0; d < e->nd; d++) count *= (uint64_t)e->shape[d];
        if (e->begin < 0 || e->end < e->begin || (uint64_t)e->end > data_len || (uint64_t)(e->end - e->begin) != count * width) {
            fail(why, why_len, "tensor %s: its bytes (%lld to %lld) are not its shape's, or lie past the file", e->name, (long long)e->begin, (long long)e->end);
            goto done;
        }
        need += ggml_row_size(as, (int64_t)count) + GGML_MEM_ALIGN;
    }

    struct ggml_init_params ip = {need + (size_t)(n + 1) * ggml_tensor_overhead(), NULL, false};
    out->ctx = ggml_init(ip);
    out->list = calloc((size_t)(n ? n : 1), sizeof(*out->list));
    if (!out->ctx || !out->list) { fail(why, why_len, "no memory for %d tensors", n); goto done; }

    for (int i = 0; i < n; i++) {
        st_entry *e = &ents[i];
        if (e->skip) continue;
        enum ggml_type as = GGML_TYPE_F32;
        size_t width = 0;
        st_kind(e->dtype, &as, &width);
        int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
        for (int d = 0; d < e->nd; d++) ne[d] = e->shape[e->nd - 1 - d];
        struct ggml_tensor *t = ggml_new_tensor(out->ctx, as, e->nd ? e->nd : 1, ne);
        ggml_set_name(t, e->name);
        size_t bytes = (size_t)(e->end - e->begin);
        if (fseek(f, (long)(data_start + (uint64_t)e->begin), SEEK_SET) != 0) { fail(why, why_len, "tensor %s cannot be reached", e->name); goto done; }
        if (!strcmp(e->dtype, "F8_E4M3")) {
            unsigned char *raw = malloc(bytes ? bytes : 1);
            if (!raw || fread(raw, 1, bytes, f) != bytes) { free(raw); fail(why, why_len, "tensor %s cannot be read", e->name); goto done; }
            ggml_fp16_t *to = (ggml_fp16_t *)t->data;
            for (size_t k = 0; k < bytes; k++) to[k] = ag_e4m3_to_f16(raw[k]);
            free(raw);
        } else if (fread(t->data, 1, bytes, f) != bytes) {
            fail(why, why_len, "tensor %s cannot be read", e->name);
            goto done;
        }
        out->list[out->n++] = t;
    }
    rc = 0;
done:
    if (rc != 0) ag_tensors_free(out);
    free(ents);
    free(head);
    fclose(f);
    return rc;
}

int ag_load_gguf(const char *path, ag_tensors *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    struct ggml_context *ctx = NULL;
    struct gguf_init_params gp = {false, &ctx};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) return fail(why, why_len, "%s is not a GGUF file ggml can read", path);
    int64_t n = gguf_get_n_tensors(g);
    out->ctx = ctx;
    out->list = calloc((size_t)(n ? n : 1), sizeof(*out->list));
    if (!out->list) { gguf_free(g); ag_tensors_free(out); return fail(why, why_len, "no memory for %lld tensors", (long long)n); }
    for (int64_t i = 0; i < n; i++) {
        const char *name = gguf_get_tensor_name(g, i);
        struct ggml_tensor *t = ggml_get_tensor(ctx, name);
        if (!t) { gguf_free(g); ag_tensors_free(out); return fail(why, why_len, "tensor %s is listed and not held", name); }
        out->list[out->n++] = t;
    }
    gguf_free(g);
    return 0;
}
