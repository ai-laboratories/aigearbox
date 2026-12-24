#include "stfile.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static int kind_of(const char *dtype, ag_st_kind *k, size_t *width) {
    static const struct { const char *name; ag_st_kind kind; size_t width; } KINDS[] = {
        {"F32", AG_ST_F32, 4}, {"F16", AG_ST_F16, 2}, {"BF16", AG_ST_BF16, 2}, {"F8_E4M3", AG_ST_F8_E4M3, 1},
        {"U8", AG_ST_U8, 1}, {"I64", AG_ST_I64, 8}, {"BOOL", AG_ST_BOOL, 1}, {"I8", AG_ST_I8, 1}};
    for (size_t i = 0; i < sizeof(KINDS) / sizeof(*KINDS); i++)
        if (!strcmp(dtype, KINDS[i].name)) { *k = KINDS[i].kind, *width = KINDS[i].width; return 1; }
    return 0;
}

static int line_read(ag_json *j, ag_st_tensor *t, const unsigned char *data, uint64_t data_len, char *why, size_t why_len) {
    char key[32], dtype[16] = "";
    int64_t b = -1, e = -1;
    int got_shape = 0;
    if (!ag_json_take(j, '{') || ag_json_take(j, '}')) { say(why, why_len, "tensor %s: its line is not an object", t->name); return -1; }
    do {
        if (!ag_json_string(j, key, sizeof(key)) || !ag_json_take(j, ':')) { say(why, why_len, "tensor %s: its line cannot be read", t->name); return -1; }
        if (!strcmp(key, "dtype")) {
            if (!ag_json_string(j, dtype, sizeof(dtype))) { say(why, why_len, "tensor %s: its dtype is not a word", t->name); return -1; }
        } else if (!strcmp(key, "shape")) {
            t->n_dims = 0;
            if (!ag_json_take(j, '[')) { say(why, why_len, "tensor %s: its shape is not a list", t->name); return -1; }
            if (!ag_json_take(j, ']')) {
                do {
                    int64_t d;
                    if (!ag_json_int(j, &d) || d < 0 || t->n_dims == 8) { say(why, why_len, "tensor %s: its shape cannot be read", t->name); return -1; }
                    t->shape[t->n_dims++] = d;
                } while (ag_json_take(j, ','));
                if (!ag_json_take(j, ']')) { say(why, why_len, "tensor %s: its shape does not end", t->name); return -1; }
            }
            got_shape = 1;
        } else if (!strcmp(key, "data_offsets")) {
            if (!ag_json_take(j, '[') || !ag_json_int(j, &b) || !ag_json_take(j, ',') || !ag_json_int(j, &e) || !ag_json_take(j, ']')) {
                say(why, why_len, "tensor %s: its data_offsets are not two whole numbers", t->name);
                return -1;
            }
        } else if (!ag_json_skip(j)) {
            say(why, why_len, "tensor %s: its line cannot be read", t->name);
            return -1;
        }
    } while (ag_json_take(j, ','));
    if (!ag_json_take(j, '}') || !dtype[0] || !got_shape || b < 0) {
        say(why, why_len, "tensor %s lacks its dtype, its shape or its data_offsets", t->name);
        return -1;
    }
    size_t width = 0;
    if (!kind_of(dtype, &t->kind, &width)) { say(why, why_len, "tensor %s is %s, which AIGearbox's PyTorch module does not read", t->name, dtype); return -1; }
    uint64_t count = 1;
    for (int d = 0; d < t->n_dims; d++) count *= (uint64_t)t->shape[d];
    if (e < b || (uint64_t)e > data_len || (uint64_t)(e - b) != count * width) {
        say(why, why_len, "tensor %s: its bytes (%lld to %lld) are not its shape's, or lie past the file", t->name, (long long)b, (long long)e);
        return -1;
    }
    t->data = data + b, t->nbytes = (size_t)(e - b);
    return 0;
}

int ag_st_open(const char *path, ag_st_file *f, char *why, size_t why_len) {
    memset(f, 0, sizeof(*f));
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { say(why, why_len, "%s cannot be opened", path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); say(why, why_len, "%s is too short to be a .safetensors file", path); return -1; }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { say(why, why_len, "%s cannot be mapped", path); return -1; }
    f->map = map, f->map_len = (size_t)st.st_size;
    const unsigned char *b = map;
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--) hlen = (hlen << 8) | b[i];
    if (hlen == 0 || hlen > f->map_len - 8 || hlen > (100u << 20)) {
        say(why, why_len, "%s: its header's length (%llu) does not fit the file", path, (unsigned long long)hlen);
        ag_st_close(f);
        return -1;
    }
    const unsigned char *data = b + 8 + hlen;
    const uint64_t data_len = f->map_len - 8 - hlen;
    ag_json j = {(const char *)b + 8, (const char *)b + 8 + hlen, 0};
    int cap = 0;
    if (!ag_json_take(&j, '{')) { say(why, why_len, "%s: its header is not a JSON object", path); ag_st_close(f); return -1; }
    if (!ag_json_take(&j, '}')) {
        do {
            char name[256];
            if (!ag_json_string(&j, name, sizeof(name)) || !ag_json_take(&j, ':')) { say(why, why_len, "%s: a name of its header cannot be read", path); ag_st_close(f); return -1; }
            if (!strcmp(name, "__metadata__")) {
                if (!ag_json_skip(&j)) { say(why, why_len, "%s: its __metadata__ cannot be read", path); ag_st_close(f); return -1; }
                continue;
            }
            if (f->n == cap) {
                cap = cap ? cap * 2 : 256;
                ag_st_tensor *more = realloc(f->t, sizeof(*more) * (size_t)cap);
                if (!more) { say(why, why_len, "no memory for %d tensors' lines", cap); ag_st_close(f); return -1; }
                f->t = more;
            }
            ag_st_tensor *t = &f->t[f->n];
            memset(t, 0, sizeof(*t));
            snprintf(t->name, sizeof(t->name), "%s", name);
            if (line_read(&j, t, data, data_len, why, why_len) != 0) { ag_st_close(f); return -1; }
            f->n++;
        } while (ag_json_take(&j, ','));
        if (!ag_json_take(&j, '}')) { say(why, why_len, "%s: its header does not end where it says", path); ag_st_close(f); return -1; }
    }
    if (j.bad) { say(why, why_len, "%s: its header is not JSON", path); ag_st_close(f); return -1; }
    return 0;
}

void ag_st_close(ag_st_file *f) {
    if (f->map) munmap(f->map, f->map_len);
    free(f->t);
    memset(f, 0, sizeof(*f));
}

const ag_st_tensor *ag_st_find(const ag_st_file *f, const char *name) {
    for (int i = 0; i < f->n; i++)
        if (!strcmp(f->t[i].name, name)) return &f->t[i];
    return NULL;
}
