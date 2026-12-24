#define _GNU_SOURCE
#include "torchfile.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static uint16_t r16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint32_t r32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t r64(const unsigned char *p) { return (uint64_t)r32(p) | (uint64_t)r32(p + 4) << 32; }

typedef struct { char name[256]; uint64_t at, size; } zentry_t;

static int zip_read(const unsigned char *b, size_t n, zentry_t **out, int *n_out, char *why, size_t why_len) {
    *out = NULL, *n_out = 0;
    if (n < 22) { say(why, why_len, "it is not a zip"); return -1; }
    size_t eocd = 0;
    for (size_t i = n - 22 + 1; i-- > 0 && i + 65536 + 22 >= n;)
        if (r32(b + i) == 0x06054b50) { eocd = i; break; }
    if (!eocd && r32(b) != 0x06054b50) { say(why, why_len, "it is not a zip (no end of its directory)"); return -1; }
    uint64_t count = r16(b + eocd + 10), cd_at = r32(b + eocd + 16);
    if ((count == 0xFFFF || cd_at == 0xFFFFFFFF) && eocd >= 20 && r32(b + eocd - 20) == 0x07064b50) {
        const uint64_t z64 = r64(b + eocd - 20 + 8);
        if (z64 + 56 > n || r32(b + z64) != 0x06064b50) { say(why, why_len, "its ZIP64 directory is not one"); return -1; }
        count = r64(b + z64 + 32), cd_at = r64(b + z64 + 48);
    }
    if (cd_at >= n || count > 1000000) { say(why, why_len, "its zip directory is not one"); return -1; }
    zentry_t *e = calloc(count ? count : 1, sizeof(zentry_t));
    size_t at = cd_at;
    for (uint64_t k = 0; k < count; k++) {
        if (at + 46 > n || r32(b + at) != 0x02014b50) { free(e); say(why, why_len, "its zip directory is cut short"); return -1; }
        const int method = r16(b + at + 10);
        uint64_t csize = r32(b + at + 20), usize = r32(b + at + 24), lho = r32(b + at + 42);
        const size_t nl = r16(b + at + 28), xl = r16(b + at + 30), cl = r16(b + at + 32);
        if (at + 46 + nl + xl + cl > n) { free(e); say(why, why_len, "its zip directory is cut short"); return -1; }
        for (size_t x = at + 46 + nl; x + 4 <= at + 46 + nl + xl;) {
            const int id = r16(b + x), len = r16(b + x + 2);
            if (id == 0x0001) {
                size_t q = x + 4;
                if (usize == 0xFFFFFFFF && q + 8 <= x + 4 + (size_t)len) usize = r64(b + q), q += 8;
                if (csize == 0xFFFFFFFF && q + 8 <= x + 4 + (size_t)len) csize = r64(b + q), q += 8;
                if (lho == 0xFFFFFFFF && q + 8 <= x + 4 + (size_t)len) lho = r64(b + q);
            }
            x += 4 + (size_t)len;
        }
        if (method != 0 || csize != usize) { free(e); say(why, why_len, "its entries are compressed; PyTorch's files are stored"); return -1; }
        if (lho + 30 > n || r32(b + lho) != 0x04034b50) { free(e); say(why, why_len, "a zip entry's header is not one"); return -1; }
        snprintf(e[k].name, sizeof(e[k].name), "%.*s", (int)(nl < 255 ? nl : 255), (const char *)b + at + 46);
        e[k].at = lho + 30 + r16(b + lho + 26) + r16(b + lho + 28);
        e[k].size = usize;
        if (e[k].at + e[k].size > n) { free(e); say(why, why_len, "a zip entry runs past the file's end"); return -1; }
        at += 46 + nl + xl + cl;
    }
    *out = e, *n_out = (int)count;
    return 0;
}

enum { PV_NONE, PV_BOOL, PV_INT, PV_STR, PV_TUPLE, PV_DICT, PV_GLOBAL, PV_STORAGE, PV_TENSOR, PV_MARK };
enum { G_ODICT = 1, G_REBUILD, G_F32, G_F16, G_BF16, G_INERT };

typedef struct pv pv;
struct pv {
    int t;
    int64_t i;
    char *s;
    pv **items;
    int n, cap;
    int nd;
    int64_t off, size[4], stride[4];
    pv *storage;
    pv *next_alloc;
};

typedef struct {
    pv *all;
    pv **stack;
    int sp, cap;
    pv **memo;
    int memo_n;
} vm_t;

static pv *mk(vm_t *vm, int t) {
    pv *v = calloc(1, sizeof(pv));
    v->t = t;
    v->next_alloc = vm->all;
    vm->all = v;
    return v;
}

static void push(vm_t *vm, pv *v) {
    if (vm->sp == vm->cap) vm->cap = vm->cap ? vm->cap * 2 : 256, vm->stack = realloc(vm->stack, sizeof(pv *) * (size_t)vm->cap);
    vm->stack[vm->sp++] = v;
}

static pv *pop(vm_t *vm) { return vm->sp > 0 ? vm->stack[--vm->sp] : NULL; }

static void add_item(pv *c, pv *v) {
    if (c->n == c->cap) c->cap = c->cap ? c->cap * 2 : 8, c->items = realloc(c->items, sizeof(pv *) * (size_t)c->cap);
    c->items[c->n++] = v;
}

static void memo_put(vm_t *vm, uint32_t k, pv *v) {
    if (k >= 10000000) return;
    if ((int)k >= vm->memo_n) {
        const int nn = (int)k + 1 > vm->memo_n * 2 ? (int)k + 1 : vm->memo_n * 2;
        vm->memo = realloc(vm->memo, sizeof(pv *) * (size_t)nn);
        for (int i = vm->memo_n; i < nn; i++) vm->memo[i] = NULL;
        vm->memo_n = nn;
    }
    vm->memo[k] = v;
}

static void vm_free(vm_t *vm) {
    for (pv *v = vm->all, *nx; v; v = nx) {
        nx = v->next_alloc;
        free(v->s), free(v->items), free(v);
    }
    free(vm->stack), free(vm->memo);
}

static pv *to_mark(vm_t *vm) {
    int m = vm->sp - 1;
    while (m >= 0 && vm->stack[m]->t != PV_MARK) m--;
    if (m < 0) return NULL;
    pv *t = mk(vm, PV_TUPLE);
    for (int i = m + 1; i < vm->sp; i++) add_item(t, vm->stack[i]);
    vm->sp = m;
    return t;
}

static int global_kind(const char *mod, const char *name) {
    if (!strcmp(mod, "collections") && !strcmp(name, "OrderedDict")) return G_ODICT;
    if (!strcmp(mod, "torch._utils") && !strcmp(name, "_rebuild_tensor_v2")) return G_REBUILD;
    if (!strcmp(mod, "torch") && !strcmp(name, "FloatStorage")) return G_F32;
    if (!strcmp(mod, "torch") && !strcmp(name, "HalfStorage")) return G_F16;
    if (!strcmp(mod, "torch") && !strcmp(name, "BFloat16Storage")) return G_BF16;
    static const char *const INERT[][2] = {{"demucs.htdemucs", "HTDemucs"}, {"fractions", "Fraction"}, {"numpy", "dtype"},
                                           {"numpy.core.multiarray", "scalar"}, {"_codecs", "encode"}};
    for (size_t i = 0; i < sizeof(INERT) / sizeof(INERT[0]); i++)
        if (!strcmp(mod, INERT[i][0]) && !strcmp(name, INERT[i][1])) return G_INERT;
    return 0;
}

static int64_t tuple_int(const pv *t, int i, int *ok) {
    if (!t || t->t != PV_TUPLE || i >= t->n || t->items[i]->t != PV_INT) { *ok = 0; return 0; }
    return t->items[i]->i;
}

static pv *run(vm_t *vm, const unsigned char *p, size_t n, char *why, size_t why_len) {
    size_t at = 0;
#define NEED(k) do { if (at + (k) > n) { say(why, why_len, "its pickle is cut short"); return NULL; } } while (0)
    while (at < n) {
        const unsigned char op = p[at++];
        switch (op) {
        case 0x80: NEED(1); at += 1; break;
        case 0x95: NEED(8); at += 8; break;
        case '}': push(vm, mk(vm, PV_DICT)); break;
        case ']': case ')': push(vm, mk(vm, PV_TUPLE)); break;
        case '(': push(vm, mk(vm, PV_MARK)); break;
        case 't': case 'l': { pv *t = to_mark(vm); if (!t) goto bad; push(vm, t); break; }
        case 0x85: case 0x86: case 0x87: {
            const int k = op - 0x84;
            if (vm->sp < k) goto bad;
            pv *t = mk(vm, PV_TUPLE);
            for (int i = vm->sp - k; i < vm->sp; i++) add_item(t, vm->stack[i]);
            vm->sp -= k;
            push(vm, t);
            break;
        }
        case 'q': NEED(1); if (!vm->sp) goto bad; memo_put(vm, p[at], vm->stack[vm->sp - 1]); at += 1; break;
        case 'r': NEED(4); if (!vm->sp) goto bad; memo_put(vm, r32(p + at), vm->stack[vm->sp - 1]); at += 4; break;
        case 0x94: if (!vm->sp) goto bad; memo_put(vm, (uint32_t)vm->memo_n, vm->stack[vm->sp - 1]); break;
        case 'h': case 'j': {
            uint32_t k;
            if (op == 'h') { NEED(1); k = p[at]; at += 1; } else { NEED(4); k = r32(p + at); at += 4; }
            if ((int)k >= vm->memo_n || !vm->memo[k]) goto bad;
            push(vm, vm->memo[k]);
            break;
        }
        case 'X': case 0x8c: {
            uint32_t len;
            if (op == 'X') { NEED(4); len = r32(p + at); at += 4; } else { NEED(1); len = p[at]; at += 1; }
            NEED(len);
            pv *v = mk(vm, PV_STR);
            v->s = strndup((const char *)p + at, len);
            at += len;
            push(vm, v);
            break;
        }
        case 'K': { NEED(1); pv *v = mk(vm, PV_INT); v->i = p[at]; at += 1; push(vm, v); break; }
        case 'M': { NEED(2); pv *v = mk(vm, PV_INT); v->i = r16(p + at); at += 2; push(vm, v); break; }
        case 'J': { NEED(4); pv *v = mk(vm, PV_INT); v->i = (int32_t)r32(p + at); at += 4; push(vm, v); break; }
        case 0x8a: {
            NEED(1);
            const int k = p[at++];
            NEED((size_t)k);
            if (k > 8) goto bad;
            uint64_t u = 0;
            for (int i = 0; i < k; i++) u |= (uint64_t)p[at + (size_t)i] << (8 * i);
            if (k > 0 && k < 8 && (p[at + (size_t)k - 1] & 0x80)) u |= ~(uint64_t)0 << (8 * k);
            pv *v = mk(vm, PV_INT);
            v->i = (int64_t)u;
            at += (size_t)k;
            push(vm, v);
            break;
        }
        case 0x88: case 0x89: { pv *v = mk(vm, PV_BOOL); v->i = op == 0x88; push(vm, v); break; }
        case 'N': push(vm, mk(vm, PV_NONE)); break;
        case 'G': NEED(8); at += 8; push(vm, mk(vm, PV_NONE)); break;
        case 'c': {
            const char *a = (const char *)p + at, *nl = memchr(a, '\n', n - at);
            if (!nl) goto bad;
            const char *b = nl + 1, *nl2 = memchr(b, '\n', (size_t)((const char *)p + n - b));
            if (!nl2) goto bad;
            char mod[128], name[128];
            snprintf(mod, sizeof(mod), "%.*s", (int)(nl - a), a);
            snprintf(name, sizeof(name), "%.*s", (int)(nl2 - b), b);
            at = (size_t)((const unsigned char *)nl2 + 1 - p);
            const int g = global_kind(mod, name);
            if (!g) { say(why, why_len, "its pickle names %s.%s, which a tensor file has no need of: not read", mod, name); return NULL; }
            pv *v = mk(vm, PV_GLOBAL);
            v->i = g;
            push(vm, v);
            break;
        }
        case 0x93: {
            pv *name = pop(vm), *mod = pop(vm);
            if (!name || !mod || name->t != PV_STR || mod->t != PV_STR) goto bad;
            const int g = global_kind(mod->s, name->s);
            if (!g) { say(why, why_len, "its pickle names %s.%s, which a tensor file has no need of: not read", mod->s, name->s); return NULL; }
            pv *v = mk(vm, PV_GLOBAL);
            v->i = g;
            push(vm, v);
            break;
        }
        case 'Q': {
            pv *pid = pop(vm);
            if (!pid || pid->t != PV_TUPLE || pid->n < 5 || pid->items[1]->t != PV_GLOBAL || pid->items[2]->t != PV_STR) goto bad;
            const int g = (int)pid->items[1]->i;
            if (g != G_F32 && g != G_F16 && g != G_BF16) goto bad;
            pv *v = mk(vm, PV_STORAGE);
            v->i = g;
            v->s = strdup(pid->items[2]->s);
            push(vm, v);
            break;
        }
        case 'R': {
            pv *args = pop(vm), *fn = pop(vm);
            if (!args || !fn || fn->t != PV_GLOBAL || args->t != PV_TUPLE) goto bad;
            if (fn->i == G_ODICT) { push(vm, mk(vm, PV_DICT)); break; }
            if (fn->i == G_INERT) { push(vm, mk(vm, PV_NONE)); break; }
            if (fn->i != G_REBUILD || args->n < 4 || args->items[0]->t != PV_STORAGE) goto bad;
            pv *t = mk(vm, PV_TENSOR);
            int ok = 1;
            t->storage = args->items[0];
            t->off = tuple_int(args, 1, &ok);
            const pv *sz = args->items[2], *st = args->items[3];
            if (sz->t != PV_TUPLE || st->t != PV_TUPLE || sz->n != st->n || sz->n > 4) goto bad;
            t->nd = sz->n;
            for (int i = 0; i < sz->n; i++) t->size[i] = tuple_int(sz, i, &ok), t->stride[i] = tuple_int(st, i, &ok);
            if (!ok) goto bad;
            push(vm, t);
            break;
        }
        case 'b': pop(vm); break;
        case 's': {
            pv *v = pop(vm), *k = pop(vm);
            if (!v || !k || !vm->sp || vm->stack[vm->sp - 1]->t != PV_DICT) goto bad;
            add_item(vm->stack[vm->sp - 1], k), add_item(vm->stack[vm->sp - 1], v);
            break;
        }
        case 'u': {
            pv *t = to_mark(vm);
            if (!t || (t->n & 1) || !vm->sp || vm->stack[vm->sp - 1]->t != PV_DICT) goto bad;
            for (int i = 0; i < t->n; i++) add_item(vm->stack[vm->sp - 1], t->items[i]);
            break;
        }
        case 'a': { pv *v = pop(vm); if (!v || !vm->sp || vm->stack[vm->sp - 1]->t != PV_TUPLE) goto bad; add_item(vm->stack[vm->sp - 1], v); break; }
        case 'e': {
            pv *t = to_mark(vm);
            if (!t || !vm->sp || vm->stack[vm->sp - 1]->t != PV_TUPLE) goto bad;
            for (int i = 0; i < t->n; i++) add_item(vm->stack[vm->sp - 1], t->items[i]);
            break;
        }
        case '.': return pop(vm);
        default:
            say(why, why_len, "its pickle has an opcode (0x%02x) a tensor file does not use: not read", op);
            return NULL;
        }
    }
    say(why, why_len, "its pickle has no end");
    return NULL;
bad:
    if (!why[0]) say(why, why_len, "its pickle is not one torch.save writes");
    return NULL;
#undef NEED
}

typedef struct {
    ag_torch_file *f;
    const zentry_t *z;
    int nz;
    const char *prefix;
    char *why;
    size_t why_len;
    int failed;
    int turned;
} walk_t;

static void walk(walk_t *w, const pv *d, const char *path) {
    for (int i = 0; i + 1 < d->n && !w->failed; i += 2) {
        const pv *k = d->items[i], *v = d->items[i + 1];
        if (k->t != PV_STR) continue;
        const char *key = !strncmp(k->s, "module.", 7) ? k->s + 7 : k->s;
        char name[192];
        snprintf(name, sizeof(name), "%s%s%s", path, path[0] ? "." : "", key);
        if (v->t == PV_DICT) { walk(w, v, name); continue; }
        if (v->t != PV_TENSOR) continue;
        const int es = v->storage->i == G_F32 ? 4 : 2;
        int64_t want = 1;
        const int side = w->turned && v->nd == 2 && v->size[0] > 1 && v->size[1] > 1 && v->stride[0] == 1 && v->stride[1] == v->size[0];
        if (side) want = v->size[0] * v->size[1];
        else for (int d2 = v->nd - 1; d2 >= 0; d2--) {
            if (v->size[d2] != 1 && v->stride[d2] != want) { say(w->why, w->why_len, "%s is not stored contiguous", name); w->failed = 1; return; }
            want *= v->size[d2];
        }
        char ename[300];
        snprintf(ename, sizeof(ename), "%sdata/%s", w->prefix, v->storage->s);
        const zentry_t *ze = NULL;
        for (int z = 0; z < w->nz && !ze; z++)
            if (!strcmp(w->z[z].name, ename)) ze = &w->z[z];
        const size_t nbytes = (size_t)want * (size_t)es, off = (size_t)v->off * (size_t)es;
        if (!ze || off + nbytes > ze->size) { say(w->why, w->why_len, "%s's bytes are not in the file", name); w->failed = 1; return; }
        ag_torch_file *f = w->f;
        f->t = realloc(f->t, sizeof(ag_torch_tensor) * (size_t)(f->n + 1));
        ag_torch_tensor *t = &f->t[f->n++];
        memset(t, 0, sizeof(*t));
        snprintf(t->name, sizeof(t->name), "%s", name);
        t->type = v->storage->i == G_F32 ? AG_TORCH_F32 : v->storage->i == G_F16 ? AG_TORCH_F16 : AG_TORCH_BF16;
        t->turned = side;
        t->n_dims = v->nd;
        for (int d2 = 0; d2 < 4; d2++) t->ne[d2] = d2 < v->nd ? v->size[v->nd - 1 - d2] : 1;
        t->data = (const char *)f->map + ze->at + off;
        t->nbytes = nbytes;
    }
}

static int open_as(const char *path, ag_torch_file *f, int turned, char *why, size_t why_len) {
    memset(f, 0, sizeof(*f));
    if (why && why_len) why[0] = 0;
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) { if (fd >= 0) close(fd); say(why, why_len, "%s could not be opened", path); return -1; }
    f->map_len = (size_t)sb.st_size;
    f->map = mmap(NULL, f->map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (f->map == MAP_FAILED) { f->map = NULL; say(why, why_len, "%s could not be mapped", path); return -1; }
    zentry_t *z = NULL;
    int nz = 0;
    if (zip_read(f->map, f->map_len, &z, &nz, why, why_len) != 0) { ag_torch_close(f); return -1; }
    const zentry_t *pk = NULL;
    for (int i = 0; i < nz && !pk; i++) {
        const size_t l = strlen(z[i].name);
        if (l >= 8 && !strcmp(z[i].name + l - 8, "data.pkl")) pk = &z[i];
    }
    if (!pk) { free(z); ag_torch_close(f); say(why, why_len, "%s is a zip but not PyTorch's (no data.pkl)", path); return -1; }
    char prefix[256];
    snprintf(prefix, sizeof(prefix), "%.*s", (int)(strlen(pk->name) - 8), pk->name);
    vm_t vm = {0};
    pv *root = run(&vm, (const unsigned char *)f->map + pk->at, pk->size, why, why_len);
    int rc = 0;
    if (!root || (root->t != PV_DICT && root->t != PV_TENSOR)) {
        if (!why[0]) say(why, why_len, "its pickle holds no tensors");
        rc = -1;
    } else if (root->t == PV_TENSOR) {
        pv *d = mk(&vm, PV_DICT), *k = mk(&vm, PV_STR);
        k->s = strdup("");
        add_item(d, k), add_item(d, root);
        walk_t w = {f, z, nz, prefix, why, why_len, 0, turned};
        walk(&w, d, "");
        rc = w.failed ? -1 : 0;
    } else {
        walk_t w = {f, z, nz, prefix, why, why_len, 0, turned};
        walk(&w, root, "");
        rc = w.failed ? -1 : 0;
    }
    vm_free(&vm);
    free(z);
    if (rc != 0) ag_torch_close(f);
    return rc;
}

int ag_torch_open(const char *path, ag_torch_file *f, char *why, size_t why_len) { return open_as(path, f, 0, why, why_len); }

int ag_torch_open_turned(const char *path, ag_torch_file *f, char *why, size_t why_len) { return open_as(path, f, 1, why, why_len); }

void ag_torch_close(ag_torch_file *f) {
    if (f->map) munmap(f->map, f->map_len);
    free(f->t);
    memset(f, 0, sizeof(*f));
}

const ag_torch_tensor *ag_torch_find(const ag_torch_file *f, const char *name) {
    for (int i = 0; i < f->n; i++)
        if (!strcmp(f->t[i].name, name)) return &f->t[i];
    return NULL;
}
