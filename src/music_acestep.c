#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "aigearbox/loader.h"
#include "aigearbox/picture.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "card_ram.h"
#include "model_internal.h"
#include "music_internal.h"

#define AS_NODES 16384
#define AS_FPS 25
#define AS_REPAINT_HELD 0.5f
#define AS_REPAINT_FADE 12
#define AS_REPAINT_WAV_FADE 0.025
#define AS_RATE 48000
#define AS_STEPS 8
#define AS_BASE_STEPS 32
#define AS_BASE_SHIFT 3.0f
#define AS_BASE_GUIDANCE 7.0f
#define AS_MAX_T 15000
#define AS_REF 750
#define AS_WIN 128
#define AS_EOS 151643
#define AS_VAE_CHUNK 256
#define AS_VAE_OVERLAP 64

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

typedef struct ggml_tensor T;
typedef struct ggml_context C;

typedef struct { char *key; int val; } hslot_t;
typedef struct { hslot_t *s; size_t cap; } hmap_t;

static uint64_t fnv(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ull;
    return h;
}
static void hmap_init(hmap_t *m, size_t n) {
    m->cap = 1;
    while (m->cap < n * 2) m->cap <<= 1;
    m->s = calloc(m->cap, sizeof(hslot_t));
}
static void hmap_put(hmap_t *m, const char *k, int v) {
    for (size_t i = fnv(k, strlen(k)) & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) {
        if (!m->s[i].key) { m->s[i].key = strdup(k), m->s[i].val = v; return; }
        if (!strcmp(m->s[i].key, k)) { m->s[i].val = v; return; }
    }
}
static int hmap_get(const hmap_t *m, const char *k, size_t n) {
    for (size_t i = fnv(k, n) & (m->cap - 1); m->s[i].key; i = (i + 1) & (m->cap - 1))
        if (strlen(m->s[i].key) == n && !memcmp(m->s[i].key, k, n)) return m->s[i].val;
    return -1;
}
static void hmap_free(hmap_t *m) {
    for (size_t i = 0; m->s && i < m->cap; i++) free(m->s[i].key);
    free(m->s);
    memset(m, 0, sizeof(*m));
}

typedef struct {
    hmap_t vocab, merges;
    char byte2str[256][4];
} bpe_t;

static void bpe_bytes(bpe_t *b) {
    int bs[256], cs[256], total = 0, n = 0, used[256] = {0};
    for (int x = '!'; x <= '~'; x++) bs[total] = cs[total] = x, total++;
    for (int x = 0xA1; x <= 0xAC; x++) bs[total] = cs[total] = x, total++;
    for (int x = 0xAE; x <= 0xFF; x++) bs[total] = cs[total] = x, total++;
    for (int i = 0; i < total; i++) used[bs[i]] = 1;
    for (int x = 0; x < 256; x++)
        if (!used[x]) bs[total] = x, cs[total] = 256 + n++, total++;
    for (int i = 0; i < 256; i++) {
        const int cp = cs[i];
        char *o = b->byte2str[bs[i]];
        memset(o, 0, 4);
        if (cp < 0x80) o[0] = (char)cp;
        else if (cp < 0x800) o[0] = (char)(0xC0 | (cp >> 6)), o[1] = (char)(0x80 | (cp & 0x3F));
        else o[0] = (char)(0xE0 | (cp >> 12)), o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)), o[2] = (char)(0x80 | (cp & 0x3F));
    }
}

static int utf8_cp(const char *s, int *adv) {
    const unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *adv = 1; return c; }
    if ((c & 0xE0) == 0xC0) { *adv = 2; return ((c & 0x1F) << 6) | (s[1] & 0x3F); }
    if ((c & 0xF0) == 0xE0) { *adv = 3; return ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F); }
    if ((c & 0xF8) == 0xF0) { *adv = 4; return ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F); }
    *adv = 1;
    return c;
}
static int is_letter(int cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp < 0x80) return 0;
    if (cp >= 0xC0 && cp <= 0x024F && cp != 0xD7 && cp != 0xF7) return 1;
    if (cp >= 0x0370 && cp <= 0x1FFF) return 1;
    if (cp >= 0x2C00 && cp <= 0x2DFF) return 1;
    if (cp >= 0x3040 && cp <= 0x9FFF) return 1;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return 1;
    if (cp >= 0xF900 && cp <= 0xFAFF) return 1;
    return cp >= 0x10000;
}
static int is_digit(int cp) { return cp >= '0' && cp <= '9'; }
static int is_ws(int cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C || cp == 0xA0 || cp == 0x2000 ||
           cp == 0x2001 || cp == 0x2002 || cp == 0x200B;
}
static int is_nl(int cp) { return cp == '\n' || cp == '\r'; }

typedef struct { int *v; int n, cap; } ids_t;
static void ids_push(ids_t *d, int x) {
    if (d->n == d->cap) d->cap = d->cap ? d->cap * 2 : 64, d->v = realloc(d->v, sizeof(int) * (size_t)d->cap);
    d->v[d->n++] = x;
}

static void encode_chunk(const bpe_t *b, const char *s, int n, ids_t *out) {
    char enc[4 * 1024];
    int el = 0;
    for (int i = 0; i < n && el < (int)sizeof(enc) - 4; i++) {
        const char *e = b->byte2str[(unsigned char)s[i]];
        for (int k = 0; k < 4 && e[k]; k++) enc[el++] = e[k];
    }
    int *start = malloc(sizeof(int) * (size_t)(el + 1)), *len = malloc(sizeof(int) * (size_t)(el + 1)), ns = 0;
    for (int i = 0, a; i < el; i += a) utf8_cp(enc + i, &a), start[ns] = i, len[ns] = a, ns++;
    char key[2 * sizeof(enc) + 2];
    while (ns > 1) {
        int best = INT32_MAX, at = -1;
        for (int i = 0; i < ns - 1; i++) {
            memcpy(key, enc + start[i], (size_t)len[i]);
            key[len[i]] = ' ';
            memcpy(key + len[i] + 1, enc + start[i + 1], (size_t)len[i + 1]);
            const int r = hmap_get(&b->merges, key, (size_t)(len[i] + 1 + len[i + 1]));
            if (r >= 0 && r < best) best = r, at = i;
        }
        if (at < 0) break;
        len[at] += len[at + 1];
        memmove(start + at + 1, start + at + 2, sizeof(int) * (size_t)(ns - at - 2));
        memmove(len + at + 1, len + at + 2, sizeof(int) * (size_t)(ns - at - 2));
        ns--;
    }
    for (int i = 0; i < ns; i++) {
        const int id = hmap_get(&b->vocab, enc + start[i], (size_t)len[i]);
        if (id >= 0) { ids_push(out, id); continue; }
        for (int k = 0; k < len[i]; k++) {
            const int one = hmap_get(&b->vocab, enc + start[i] + k, 1);
            if (one >= 0) ids_push(out, one);
        }
    }
    free(start), free(len);
}

static void pre_tokenize(const bpe_t *b, const char *s, int len, ids_t *out) {
    int i = 0;
    while (i < len) {
        int adv, cp = utf8_cp(s + i, &adv);
        if ((cp == '\'' || cp == 0x2019) && i + adv < len) {
            static const char *const SUF[] = {"ll", "re", "ve", "s", "t", "m", "d"};
            const char *rest = s + i + adv;
            const int rlen = len - i - adv;
            int took = 0;
            for (int q = 0; q < 7 && !took; q++) {
                const int sl = (int)strlen(SUF[q]);
                if (rlen < sl) continue;
                int ok = 1;
                for (int k = 0; k < sl && ok; k++) {
                    char c1 = rest[k];
                    if (c1 >= 'A' && c1 <= 'Z') c1 = (char)(c1 + 32);
                    ok = c1 == SUF[q][k];
                }
                if (ok && rlen > sl) { int a2; ok = !is_letter(utf8_cp(rest + sl, &a2)); }
                if (ok) encode_chunk(b, s + i, adv + sl, out), i += adv + sl, took = 1;
            }
            if (took) continue;
        }
        if (is_letter(cp)) {
            const int st = i;
            for (i += adv; i < len;) { int a2, c2 = utf8_cp(s + i, &a2); if (!is_letter(c2)) break; i += a2; }
            encode_chunk(b, s + st, i - st, out);
            continue;
        }
        if (!is_nl(cp) && !is_letter(cp) && !is_digit(cp) && !is_ws(cp)) {
            const int st = i, after = i + adv;
            if (after < len) {
                int a2, c2 = utf8_cp(s + after, &a2);
                if (is_letter(c2)) {
                    for (i = after + a2; i < len;) { int a3, c3 = utf8_cp(s + i, &a3); if (!is_letter(c3)) break; i += a3; }
                    encode_chunk(b, s + st, i - st, out);
                    continue;
                }
            }
        }
        if (is_digit(cp)) {
            const int st = i;
            while (i < len && is_digit((unsigned char)s[i])) i++;
            for (int j = st; j < i; j++) encode_chunk(b, s + j, 1, out);
            continue;
        }
        if (is_nl(cp)) {
            const int st = i;
            while (i < len && is_nl((unsigned char)s[i])) i++;
            encode_chunk(b, s + st, i - st, out);
            continue;
        }
        if (is_ws(cp)) {
            const int st = i;
            int we = i + adv;
            while (we < len && is_ws((unsigned char)s[we]) && !is_nl((unsigned char)s[we])) we++;
            const int followed = we < len && !is_ws((unsigned char)s[we]) && !is_nl((unsigned char)s[we]);
            if (followed && we - st > 1) { encode_chunk(b, s + st, we - 1 - st, out); i = we - 1; continue; }
            i = st + adv;
            if (i < len) {
                int a2, c2 = utf8_cp(s + i, &a2);
                if (is_letter(c2)) {
                    for (i += a2; i < len;) { int a3, c3 = utf8_cp(s + i, &a3); if (!is_letter(c3)) break; i += a3; }
                    encode_chunk(b, s + st, i - st, out);
                    continue;
                }
                if (is_digit(c2)) { encode_chunk(b, s + st, i - st, out); continue; }
                if (!is_ws(c2) && !is_nl(c2)) {
                    while (i < len) { int a3, c3 = utf8_cp(s + i, &a3); if (is_ws(c3) || is_letter(c3) || is_digit(c3)) break; i += a3; }
                    while (i < len && is_nl((unsigned char)s[i])) i++;
                    encode_chunk(b, s + st, i - st, out);
                    continue;
                }
            }
            for (i = we; i < len;) { int a2, c2 = utf8_cp(s + i, &a2); if (!is_ws(c2)) break; i += a2; }
            encode_chunk(b, s + st, i - st, out);
            continue;
        }
        {
            const int st = i;
            for (i += adv; i < len;) { int a2, c2 = utf8_cp(s + i, &a2); if (is_ws(c2) || is_letter(c2) || is_digit(c2) || is_nl(c2)) break; i += a2; }
            while (i < len && is_nl((unsigned char)s[i])) i++;
            encode_chunk(b, s + st, i - st, out);
        }
    }
}

static void bpe_encode(const bpe_t *b, const char *text, ids_t *out) {
    static const char SP[] = "<|endoftext|>";
    const char *p = text;
    for (;;) {
        const char *f = strstr(p, SP);
        const int n = f ? (int)(f - p) : (int)strlen(p);
        if (n > 0) pre_tokenize(b, p, n, out);
        if (!f) break;
        ids_push(out, AS_EOS);
        p = f + sizeof(SP) - 1;
    }
    ids_push(out, AS_EOS);
}

typedef struct { int H, I, Nh, Nkv, D, L; float theta, eps; } q3cfg_t;
typedef struct { T *in_norm, *post_norm, *qkv, *o, *q_norm, *k_norm, *gate_up, *down; } q3layer_t;
typedef struct {
    T *sa_norm, *sa_qkv, *sa_qn, *sa_kn, *sa_o;
    T *ca_norm, *ca_q, *ca_kv, *ca_qn, *ca_kn, *ca_o;
    T *mlp_norm, *gate_up, *down, *sst;
} dlayer_t;
typedef struct { T *l1w, *l1b, *l2w, *l2b, *pw, *pb; } temb_t;
typedef struct { T *s1a, *s1b, *c1w, *c1b, *s2a, *s2b, *c2w, *c2b; int dil; } vres_t;
typedef struct { T *sa, *sb, *ctw, *ctb; int in_ch, out_ch, stride, kernel; vres_t ru[3]; } vblock_t;

typedef struct { struct gguf_context *g; C *meta; int fd; } src_t;

enum { W_COPY, W_FUSE, W_F32, W_PROJ_IN, W_PROJ_OUT, W_WN, W_WN_CT, W_SNAKE, W_SNAKE_INV };
typedef struct { T *t; int kind, src, n; char names[3][128]; int a, b, c; } wjob_t;
typedef struct { C *ctx; ggml_backend_buffer_t buf; wjob_t *jobs; int n, cap; src_t *src; } wset_t;

typedef struct {
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    src_t files[3];
    wset_t w;
    char te_path[4096], vae_path[4096];
    bpe_t bpe;
    q3cfg_t te;
    q3layer_t te_l[28];
    T *te_norm;
    int64_t embd_off;
    enum ggml_type embd_type;
    int vocab;
    q3cfg_t ly;
    q3layer_t ly_l[8];
    T *ly_embed_w, *ly_embed_b, *ly_norm, *text_proj;
    float timbre[2048];
    int H, I, Nh, Nkv, D, L, in_ch, out_ch, P, win;
    float theta, eps;
    temb_t te_t, te_r;
    T *proj_in_w, *proj_in_b, *cond_w, *cond_b, *norm_out, *out_sst, *proj_out_w, *proj_out_b;
    dlayer_t dl[32];
    float *silence;
    T *vc1w, *vc1b, *vsa, *vsb, *vc2w;
    vblock_t vb[5];
    float timbre1[2048];
    float *null_cond;
    int turbo;
    wset_t pw;
    T *ec1w, *ec1b, *esa, *esb, *ec2w, *ec2b;
    vblock_t eb[5];
    q3cfg_t fq;
    q3layer_t tk_l[2], dk_l[2];
    T *tk_pw, *tk_pb, *tk_ew, *tk_eb, *tk_cls, *tk_norm, *fq_iw, *fq_ib;
    T *fq_ow, *fq_ob, *dk_ew, *dk_eb, *dk_sp, *dk_norm, *dk_ow, *dk_ob;
} acestep_t;

static int is_acestep(const char *path) {
    struct gguf_init_params ip = {true, NULL};
    struct gguf_context *g = ag_file_is_gguf(path) ? gguf_init_from_file(path, ip) : NULL;
    if (!g) return 0;
    const int64_t k = gguf_find_key(g, "general.architecture");
    const int its = k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING && !strcmp(gguf_get_val_str(g, k), "acestep-dit") &&
                    gguf_find_tensor(g, "silence_latent") >= 0 && gguf_find_tensor(g, "encoder.lyric_encoder.norm.weight") >= 0;
    gguf_free(g);
    return its;
}

static void copy_path(char *dst, size_t len, const char *src) {
    const size_t n = strlen(src);
    if (n < len) memcpy(dst, src, n + 1);
}

static int companions_find(const char *dir, char *te, size_t te_len, char *vae, size_t vae_len) {
    te[0] = vae[0] = 0;
    DIR *d = opendir(dir);
    if (!d) return -1;
    for (struct dirent *e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".gguf")) continue;
        char p[4400];
        snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
        struct gguf_init_params ip = {true, NULL};
        struct gguf_context *g = gguf_init_from_file(p, ip);
        if (!g) continue;
        const int64_t k = gguf_find_key(g, "general.architecture");
        const char *a = k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING ? gguf_get_val_str(g, k) : "";
        if (!strcmp(a, "acestep-text-enc") && !te[0]) copy_path(te, te_len, p);
        if (!strcmp(a, "acestep-vae") && !vae[0]) copy_path(vae, vae_len, p);
        gguf_free(g);
    }
    closedir(d);
    return te[0] && vae[0] ? 0 : -1;
}

static int src_open(src_t *s, const char *path) {
    struct gguf_init_params ip = {true, &s->meta};
    s->g = gguf_init_from_file(path, ip);
    s->fd = s->g ? open(path, O_RDONLY) : -1;
    return s->g && s->fd >= 0 ? 0 : -1;
}
static void src_close(src_t *s) {
    if (s->fd >= 0) close(s->fd);
    if (s->meta) ggml_free(s->meta);
    if (s->g) gguf_free(s->g);
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}
static T *meta(const src_t *s, const char *name) { return s->meta ? ggml_get_tensor(s->meta, name) : NULL; }

static void *src_read(const src_t *s, const char *name, size_t *nb) {
    const int64_t i = gguf_find_tensor(s->g, name);
    T *t = meta(s, name);
    if (i < 0 || !t) return NULL;
    *nb = ggml_nbytes(t);
    void *b = malloc(*nb);
    if (b && pread(s->fd, b, *nb, (off_t)(gguf_get_data_offset(s->g) + gguf_get_tensor_offset(s->g, i))) != (ssize_t)*nb) { free(b); return NULL; }
    return b;
}
static float bf16f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static float tof(const void *b, enum ggml_type ty, size_t i) {
    if (ty == GGML_TYPE_F32) return ((const float *)b)[i];
    if (ty == GGML_TYPE_BF16) return bf16f(((const uint16_t *)b)[i]);
    return ggml_fp16_to_fp32(((const ggml_fp16_t *)b)[i]);
}

static wjob_t *wjob(wset_t *w, T *t, int kind, int src) {
    if (w->n == w->cap) w->cap = w->cap ? w->cap * 2 : 512, w->jobs = realloc(w->jobs, sizeof(wjob_t) * (size_t)w->cap);
    wjob_t *j = &w->jobs[w->n++];
    memset(j, 0, sizeof(*j));
    j->t = t, j->kind = kind, j->src = src;
    return j;
}

static T *w_copy(wset_t *w, int src, const char *name) {
    T *m = meta(&w->src[src], name);
    if (!m) return NULL;
    T *t = ggml_dup_tensor(w->ctx, m);
    ggml_set_name(t, name);
    wjob_t *j = wjob(w, t, W_COPY, src);
    j->n = 1, snprintf(j->names[0], sizeof(j->names[0]), "%s", name);
    return t;
}
static T *w_f32(wset_t *w, int src, const char *name) {
    T *m = meta(&w->src[src], name);
    if (!m) return NULL;
    if (m->type == GGML_TYPE_F32) return w_copy(w, src, name);
    T *t = ggml_new_tensor(w->ctx, GGML_TYPE_F32, ggml_n_dims(m), m->ne);
    ggml_set_name(t, name);
    wjob_t *j = wjob(w, t, W_F32, src);
    j->n = 1, snprintf(j->names[0], sizeof(j->names[0]), "%s", name);
    return t;
}
static T *w_fuse(wset_t *w, int src, const char *a, const char *b, const char *c) {
    T *ma = meta(&w->src[src], a), *mb = meta(&w->src[src], b), *mc = c ? meta(&w->src[src], c) : NULL;
    if (!ma || !mb || (c && !mc) || ma->type != mb->type || ma->ne[0] != mb->ne[0] || (mc && (mc->type != ma->type || mc->ne[0] != ma->ne[0])))
        return NULL;
    T *t = ggml_new_tensor_2d(w->ctx, ma->type, ma->ne[0], ma->ne[1] + mb->ne[1] + (mc ? mc->ne[1] : 0));
    char nm[160];
    snprintf(nm, sizeof(nm), "%s+", a);
    ggml_set_name(t, nm);
    wjob_t *j = wjob(w, t, W_FUSE, src);
    j->n = c ? 3 : 2;
    snprintf(j->names[0], sizeof(j->names[0]), "%s", a), snprintf(j->names[1], sizeof(j->names[1]), "%s", b);
    if (c) snprintf(j->names[2], sizeof(j->names[2]), "%s", c);
    return t;
}
static T *w_shaped(wset_t *w, int kind, int src, const char *name, enum ggml_type ty, int nd, int64_t a, int64_t b, int64_t c) {
    T *t = nd == 1 ? ggml_new_tensor_1d(w->ctx, ty, a) : nd == 2 ? ggml_new_tensor_2d(w->ctx, ty, a, b) : ggml_new_tensor_3d(w->ctx, ty, a, b, c);
    ggml_set_name(t, name);
    wjob_t *j = wjob(w, t, kind, src);
    j->n = 1, snprintf(j->names[0], sizeof(j->names[0]), "%s", name);
    j->a = (int)a, j->b = (int)b, j->c = (int)c;
    return t;
}

static int wset_load(wset_t *w, ggml_backend_t card, char *why, size_t why_len) {
    w->buf = ag_alloc_weights(w->ctx, card);
    if (!w->buf) { say(why, why_len, "the card has no room for ACE-Step's weights"); return -1; }
    ggml_backend_buffer_set_usage(w->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int k = 0; k < w->n; k++) {
        wjob_t *j = &w->jobs[k];
        const src_t *s = &w->src[j->src];
        size_t nb = 0;
        if (j->kind == W_COPY || j->kind == W_FUSE) {
            size_t off = 0;
            for (int i = 0; i < j->n; i++) {
                void *b = src_read(s, j->names[i], &nb);
                if (!b) { say(why, why_len, "ACE-Step's file lacks %s", j->names[i]); return -1; }
                ggml_backend_tensor_set(j->t, b, off, nb);
                off += nb;
                free(b);
            }
            continue;
        }
        void *b = src_read(s, j->names[0], &nb);
        if (!b) { say(why, why_len, "ACE-Step's file lacks %s", j->names[0]); return -1; }
        const T *m = meta(s, j->names[0]);
        const size_t n = (size_t)ggml_nelements(m);
        if (j->kind == W_F32) {
            float *f = malloc(sizeof(float) * n);
            if (m->type == GGML_TYPE_F32 || m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_BF16)
                for (size_t i = 0; i < n; i++) f[i] = tof(b, m->type, i);
            else ggml_get_type_traits(m->type)->to_float(b, f, (int64_t)n);
            ggml_backend_tensor_set(j->t, f, 0, sizeof(float) * n);
            free(f);
        } else if (j->kind == W_PROJ_IN) {
            const int H = j->c, in_ch = j->b, P = j->a / in_ch;
            float *f = malloc(sizeof(float) * n);
            for (int h = 0; h < H; h++)
                for (int ic = 0; ic < in_ch; ic++)
                    for (int p = 0; p < P; p++) f[(size_t)h * in_ch * P + (size_t)p * in_ch + ic] = tof(b, m->type, (size_t)h * P * in_ch + (size_t)ic * P + p);
            ggml_backend_tensor_set(j->t, f, 0, sizeof(float) * n);
            free(f);
        } else if (j->kind == W_PROJ_OUT) {
            const int H = j->a, out_ch = j->c, P = j->b / out_ch;
            float *f = malloc(sizeof(float) * n);
            for (int h = 0; h < H; h++)
                for (int oc = 0; oc < out_ch; oc++)
                    for (int p = 0; p < P; p++) f[((size_t)p * out_ch + oc) * H + h] = tof(b, m->type, (size_t)h * P * out_ch + (size_t)oc * P + p);
            ggml_backend_tensor_set(j->t, f, 0, sizeof(float) * n);
            free(f);
        } else if (j->kind == W_WN || j->kind == W_WN_CT) {
            char gname[160];
            snprintf(gname, sizeof(gname), "%.*s_g", (int)(strlen(j->names[0]) - 2), j->names[0]);
            size_t gb;
            void *g = src_read(s, gname, &gb);
            if (!g) { free(b); say(why, why_len, "ACE-Step's VAE lacks %s", gname); return -1; }
            const int nd = ggml_n_dims(m), dim0 = (int)m->ne[nd - 1], fan = (int)(n / (size_t)dim0);
            float *f = malloc(sizeof(float) * n);
            for (int d = 0; d < dim0; d++) {
                const float gv = bf16f(((const uint16_t *)g)[d]);
                float nsq = 0;
                for (int i = 0; i < fan; i++) { const float vv = bf16f(((const uint16_t *)b)[(size_t)d * fan + i]); nsq += vv * vv; }
                const float sc = gv / (sqrtf(nsq) + 1e-12f);
                for (int i = 0; i < fan; i++) {
                    const float vv = bf16f(((const uint16_t *)b)[(size_t)d * fan + i]);
                    if (j->kind == W_WN) f[(size_t)d * fan + i] = vv * sc;
                    else f[(size_t)i * dim0 + d] = vv * sc;
                }
            }
            ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * n);
            ggml_fp32_to_fp16_row(f, h, (int64_t)n);
            ggml_backend_tensor_set(j->t, h, 0, sizeof(ggml_fp16_t) * n);
            free(h), free(f), free(g);
        } else if (j->kind == W_SNAKE || j->kind == W_SNAKE_INV) {
            const int Cn = (int)m->ne[1];
            float *f = malloc(sizeof(float) * (size_t)Cn);
            for (int i = 0; i < Cn; i++) f[i] = j->kind == W_SNAKE ? expf(bf16f(((const uint16_t *)b)[i])) : 1.0f / expf(bf16f(((const uint16_t *)b)[i]));
            ggml_backend_tensor_set(j->t, f, 0, sizeof(float) * (size_t)Cn);
            free(f);
        }
        free(b);
    }
    return 0;
}

static void wset_free(wset_t *w) {
    if (w->buf) ggml_backend_buffer_free(w->buf);
    if (w->ctx) ggml_free(w->ctx);
    free(w->jobs);
    memset(w, 0, sizeof(*w));
}

static void q3_load(wset_t *w, int src, q3layer_t *ly, const char *p) {
    char a[160], b[160], c[160];
#define NM(buf, fmt) snprintf(buf, sizeof(buf), "%s." fmt, p)
    NM(a, "input_layernorm.weight"), ly->in_norm = w_f32(w, src, a);
    NM(a, "post_attention_layernorm.weight"), ly->post_norm = w_f32(w, src, a);
    NM(a, "self_attn.q_proj.weight"), NM(b, "self_attn.k_proj.weight"), NM(c, "self_attn.v_proj.weight");
    ly->qkv = w_fuse(w, src, a, b, c);
    NM(a, "self_attn.o_proj.weight"), ly->o = w_copy(w, src, a);
    NM(a, "self_attn.q_norm.weight"), ly->q_norm = w_f32(w, src, a);
    NM(a, "self_attn.k_norm.weight"), ly->k_norm = w_f32(w, src, a);
    NM(a, "mlp.gate_proj.weight"), NM(b, "mlp.up_proj.weight"), ly->gate_up = w_fuse(w, src, a, b, NULL);
    NM(a, "mlp.down_proj.weight"), ly->down = w_copy(w, src, a);
#undef NM
}
static int q3_ok(const q3layer_t *ly) {
    return ly->in_norm && ly->post_norm && ly->qkv && ly->o && ly->q_norm && ly->k_norm && ly->gate_up && ly->down;
}

static void as_close(void *p);

static size_t as_card_bytes(const void *p) {
    const acestep_t *a = p;
    return (a->w.buf ? ggml_backend_buffer_get_size(a->w.buf) : 0) + (a->pw.buf ? ggml_backend_buffer_get_size(a->pw.buf) : 0);
}

static C *g_begin(size_t nodes) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), NULL, true};
    return ggml_init(ip);
}

static T *rms(C *c, T *x, T *w, float eps) { return ggml_mul(c, ggml_rms_norm(c, x, eps), w); }

static T *q3_block(C *c, const q3cfg_t *k, const q3layer_t *ly, T *x, T *pos, T *mask, int S) {
    const int D = k->D, Nh = k->Nh, Nkv = k->Nkv;
    T *n = rms(c, x, ly->in_norm, k->eps);
    T *qkv = ggml_mul_mat(c, ly->qkv, n);
    const size_t es = sizeof(float);
    T *q = ggml_view_3d(c, qkv, D, Nh, S, D * es, qkv->nb[1], 0);
    T *kk = ggml_view_3d(c, qkv, D, Nkv, S, D * es, qkv->nb[1], (size_t)Nh * D * es);
    T *v = ggml_view_3d(c, qkv, D, Nkv, S, D * es, qkv->nb[1], (size_t)(Nh + Nkv) * D * es);
    q = ggml_rope_ext(c, rms(c, q, ly->q_norm, k->eps), pos, NULL, D, GGML_ROPE_TYPE_NEOX, 0, k->theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    kk = ggml_rope_ext(c, rms(c, kk, ly->k_norm, k->eps), pos, NULL, D, GGML_ROPE_TYPE_NEOX, 0, k->theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    T *qp = ggml_permute(c, q, 0, 2, 1, 3);
    T *kp = ggml_permute(c, ggml_cast(c, kk, GGML_TYPE_F16), 0, 2, 1, 3);
    T *vp = ggml_permute(c, ggml_cast(c, v, GGML_TYPE_F16), 0, 2, 1, 3);
    T *o = ggml_flash_attn_ext(c, qp, kp, vp, mask, 1.0f / sqrtf((float)D), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    x = ggml_add(c, x, ggml_mul_mat(c, ly->o, ggml_reshape_2d(c, o, (int64_t)Nh * D, S)));
    n = rms(c, x, ly->post_norm, k->eps);
    return ggml_add(c, x, ggml_mul_mat(c, ly->down, ggml_swiglu(c, ggml_mul_mat(c, ly->gate_up, n))));
}

static ggml_fp16_t *mask_make(int S, int causal, int win) {
    ggml_fp16_t *m = malloc(sizeof(ggml_fp16_t) * (size_t)S * (size_t)S);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) {
            const int d = i > j ? i - j : j - i;
            m[(size_t)i * S + j] = causal ? (j <= i ? zero : ninf) : (win <= 0 || d <= win ? zero : ninf);
        }
    return m;
}

static void inputs_on_card(acestep_t *a, T *const *in, int n) {
    for (int i = 0; i < n; i++)
        if (in[i]) ggml_backend_sched_set_tensor_backend(a->sched, in[i], a->card);
}

static int compute(acestep_t *a, struct ggml_cgraph *gf) {
    return ggml_backend_sched_graph_compute(a->sched, gf) == GGML_STATUS_SUCCESS ? 0 : -1;
}

static int embed_rows(acestep_t *a, const int *ids, int n, float *out, char *why, size_t why_len) {
    const int H = a->te.H;
    const size_t row = ggml_row_size(a->embd_type, H);
    const struct ggml_type_traits *tt = ggml_get_type_traits(a->embd_type);
    char *b = malloc(row);
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= a->vocab ||
            pread(a->files[1].fd, b, row, (off_t)(a->embd_off + (int64_t)ids[i] * (int64_t)row)) != (ssize_t)row) {
            free(b);
            say(why, why_len, "a token's embedding could not be read");
            return -1;
        }
        if (a->embd_type == GGML_TYPE_F32) memcpy(out + (size_t)i * H, b, row);
        else tt->to_float(b, out + (size_t)i * H, H);
    }
    free(b);
    return 0;
}

static int text_encode(acestep_t *a, const int *ids, int S, float *out, char *why, size_t why_len) {
    const int H = a->te.H;
    float *emb = malloc(sizeof(float) * (size_t)H * S);
    if (embed_rows(a, ids, S, emb, why, why_len) != 0) { free(emb); return -1; }
    C *c = g_begin(AS_NODES);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, AS_NODES, false);
    T *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, S), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S);
    T *mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, S, S);
    ggml_set_input(x), ggml_set_input(pos), ggml_set_input(mask);
    T *h = x;
    for (int i = 0; i < a->te.L; i++) h = q3_block(c, &a->te, &a->te_l[i], h, pos, mask, S);
    h = rms(c, h, a->te_norm, a->te.eps);
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);
    int rc = -1;
    T *const ins[] = {x, pos, mask};
    inputs_on_card(a, ins, 3);
    if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room for the text encoder's graph"); goto done; }
    ggml_backend_tensor_set(x, emb, 0, ggml_nbytes(x));
    int32_t *pp = malloc(sizeof(int32_t) * (size_t)S);
    for (int i = 0; i < S; i++) pp[i] = i;
    ggml_backend_tensor_set(pos, pp, 0, ggml_nbytes(pos));
    free(pp);
    ggml_fp16_t *m = mask_make(S, 1, 0);
    ggml_backend_tensor_set(mask, m, 0, ggml_nbytes(mask));
    free(m);
    if (compute(a, gf) != 0) { say(why, why_len, "the text encoder failed on the card"); goto done; }
    ggml_backend_tensor_get(h, out, 0, ggml_nbytes(h));
    rc = 0;
done:
    ggml_backend_sched_reset(a->sched);
    ggml_free(c);
    free(emb);
    return rc;
}

static int condition_encode(acestep_t *a, const float *text_hidden, int S_text, const float *lyric_embed, int S_lyric, const float *timbre,
                            float *enc, char *why, size_t why_len) {
    const int H = a->ly.H, Ht = a->te.H;
    C *c = g_begin(AS_NODES);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, AS_NODES, false);
    T *lin = ggml_new_tensor_2d(c, GGML_TYPE_F32, Ht, S_lyric), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S_lyric);
    T *mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, S_lyric, S_lyric), *tin = ggml_new_tensor_2d(c, GGML_TYPE_F32, Ht, S_text);
    ggml_set_input(lin), ggml_set_input(pos), ggml_set_input(mask), ggml_set_input(tin);
    T *h = ggml_add(c, ggml_mul_mat(c, a->ly_embed_w, lin), a->ly_embed_b);
    for (int i = 0; i < a->ly.L; i++) h = q3_block(c, &a->ly, &a->ly_l[i], h, pos, i % 2 == 0 ? mask : NULL, S_lyric);
    h = rms(c, h, a->ly_norm, a->ly.eps);
    T *tp = ggml_mul_mat(c, a->text_proj, tin);
    ggml_set_output(h), ggml_set_output(tp);
    ggml_build_forward_expand(gf, h), ggml_build_forward_expand(gf, tp);
    int rc = -1;
    T *const ins[] = {lin, pos, mask, tin};
    inputs_on_card(a, ins, 4);
    if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room for the condition encoder's graph"); goto done; }
    ggml_backend_tensor_set(lin, lyric_embed, 0, ggml_nbytes(lin));
    ggml_backend_tensor_set(tin, text_hidden, 0, ggml_nbytes(tin));
    int32_t *pp = malloc(sizeof(int32_t) * (size_t)S_lyric);
    for (int i = 0; i < S_lyric; i++) pp[i] = i;
    ggml_backend_tensor_set(pos, pp, 0, ggml_nbytes(pos));
    free(pp);
    ggml_fp16_t *m = mask_make(S_lyric, 0, AS_WIN);
    ggml_backend_tensor_set(mask, m, 0, ggml_nbytes(mask));
    free(m);
    if (compute(a, gf) != 0) { say(why, why_len, "the condition encoder failed on the card"); goto done; }
    ggml_backend_tensor_get(h, enc, 0, sizeof(float) * (size_t)H * S_lyric);
    memcpy(enc + (size_t)H * S_lyric, timbre, sizeof(float) * (size_t)H);
    ggml_backend_tensor_get(tp, enc + (size_t)H * (S_lyric + 1), 0, sizeof(float) * (size_t)H * S_text);
    rc = 0;
done:
    ggml_backend_sched_reset(a->sched);
    ggml_free(c);
    return rc;
}

static int timbre_encode(acestep_t *a, const float *lat, int frames, int cls_wanted, float *out, char *why, size_t why_len) {
    wset_t w = {0};
    w.src = a->files;
    struct ggml_init_params cp = {ggml_tensor_overhead() * 128, NULL, true};
    w.ctx = ggml_init(cp);
    q3layer_t tl[4];
    char p[96];
    for (int i = 0; i < 4; i++) snprintf(p, sizeof(p), "encoder.timbre_encoder.layers.%d", i), q3_load(&w, 0, &tl[i], p);
    T *ew = w_copy(&w, 0, "encoder.timbre_encoder.embed_tokens.weight"), *eb = w_f32(&w, 0, "encoder.timbre_encoder.embed_tokens.bias");
    T *nw = w_f32(&w, 0, "encoder.timbre_encoder.norm.weight");
    T *cls = gguf_find_key(a->files[0].g, "acestep.encoder_hidden_size") >= 0 ? w_f32(&w, 0, "encoder.timbre_encoder.special_token") : NULL;
    int rc = -1;
    C *c = NULL;
    int32_t *pp = NULL;
    for (int i = 0; i < 4; i++)
        if (!q3_ok(&tl[i])) { say(why, why_len, "ACE-Step's timbre encoder is incomplete"); goto done; }
    if (!ew || !eb || !nw || wset_load(&w, a->card, why, why_len) != 0) { if (!ew || !eb || !nw) say(why, why_len, "ACE-Step's timbre encoder is incomplete"); goto done; }
    {
        const int with_cls = cls_wanted && cls, S = frames + with_cls;
        c = g_begin(AS_NODES);
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, AS_NODES, false);
        T *in = ggml_new_tensor_2d(c, GGML_TYPE_F32, a->out_ch, frames), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S);
        T *mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, S, S);
        ggml_set_input(in), ggml_set_input(pos), ggml_set_input(mask);
        T *h = ggml_add(c, ggml_mul_mat(c, ew, in), eb);
        if (with_cls) h = ggml_concat(c, ggml_reshape_2d(c, cls, a->ly.H, 1), h, 1);
        for (int i = 0; i < 4; i++) h = q3_block(c, &a->ly, &tl[i], h, pos, i % 2 == 0 ? mask : NULL, S);
        h = rms(c, h, nw, a->ly.eps);
        ggml_set_output(h);
        ggml_build_forward_expand(gf, h);
        T *const ins[] = {in, pos, mask};
        inputs_on_card(a, ins, 3);
        if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room for the timbre encoder's graph"); goto done; }
        ggml_backend_tensor_set(in, lat, 0, ggml_nbytes(in));
        pp = malloc(sizeof(int32_t) * (size_t)S);
        for (int i = 0; i < S; i++) pp[i] = i;
        ggml_backend_tensor_set(pos, pp, 0, ggml_nbytes(pos));
        ggml_fp16_t *m = mask_make(S, 0, AS_WIN);
        ggml_backend_tensor_set(mask, m, 0, ggml_nbytes(mask));
        free(m);
        if (compute(a, gf) != 0) { say(why, why_len, "the timbre encoder failed on the card"); goto done; }
        ggml_backend_tensor_get(h, out, 0, sizeof(float) * (size_t)a->ly.H);
    }
    rc = 0;
done:
    if (c) ggml_backend_sched_reset(a->sched), ggml_free(c);
    free(pp);
    wset_free(&w);
    return rc;
}

static int timbre_once(acestep_t *a, char *why, size_t why_len) {
    if (timbre_encode(a, a->silence, AS_REF, 0, a->timbre, why, why_len) != 0) return -1;
    return timbre_encode(a, a->silence, 1, 1, a->timbre1, why, why_len);
}

static float *style_cut(const float *st, int n, uint64_t seed) {
    float most = 0;
    for (size_t i = 0; i < (size_t)2 * n; i++) most = fabsf(st[i]) > most ? fabsf(st[i]) : most;
    if (n <= 0 || most < 1e-6f) return NULL;
    const int target = 30 * AS_RATE, seg = 10 * AS_RATE, total = n >= target ? n : (target + n - 1) / n * n, third = total / 3;
    float *out = malloc(sizeof(float) * 2 * (size_t)target);
    if (!out) return NULL;
    uint64_t r = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const int room[3] = {third - seg, third - seg, total - 2 * third - seg};
    for (int k = 0; k < 3; k++) {
        r = r * 6364136223846793005ULL + 1442695040888963407ULL;
        const int from = k * third + (room[k] > 0 ? (int)((r >> 33) % (uint64_t)(room[k] + 1)) : 0);
        for (int i = 0; i < seg; i++) {
            const int at = (from + i) % n;
            out[2 * ((size_t)k * seg + i)] = st[2 * (size_t)at], out[2 * ((size_t)k * seg + i) + 1] = st[2 * (size_t)at + 1];
        }
    }
    return out;
}

static T *lin_b(C *c, T *w, T *b, T *x) { return ggml_add(c, ggml_mul_mat(c, w, x), b); }

static int g_probe;
static T *probe(T *t, const char *name) {
    if (g_probe) ggml_set_name(t, name), ggml_set_output(t);
    return t;
}
static const char *const PROBES[] = {"sinusoidal_t", "temb", "tproj", "hidden_after_proj_in", "enc_after_cond_emb", "layer0_sa_input",
                                     "layer0_q_after_rope", "layer0_k_after_rope", "layer0_attn_out", "layer0_sa_output", "layer0_after_self_attn",
                                     "layer0_after_cross_attn", "hidden_after_layer0", "hidden_after_layer6", "hidden_after_layer12",
                                     "hidden_after_layer18", "hidden_after_layer23", "hidden_after_layer31", "out_after_norm", NULL};

static T *temb_build(C *c, const temb_t *w, T *t, T **tproj, const char *sin_name) {
    T *s = ggml_timestep_embedding(c, ggml_scale(c, t, 1000.0f), 256, 10000);
    if (sin_name) probe(s, sin_name);
    T *h = ggml_silu(c, lin_b(c, w->l1w, w->l1b, s));
    T *temb = lin_b(c, w->l2w, w->l2b, h);
    *tproj = lin_b(c, w->pw, w->pb, ggml_silu(c, temb));
    return temb;
}

static T *adaln(C *c, T *x, T *scale, T *shift) { return ggml_add(c, ggml_mul(c, x, ggml_scale_bias(c, scale, 1.0f, 1.0f)), shift); }

typedef struct {
    C *c;
    struct ggml_cgraph *gf;
    T *input, *enc, *t, *tr, *pos, *mask_sw, *mask_full, *mask_ca, *out;
    int T_len, S, enc_S;
} dit_graph_t;

static void dit_build(acestep_t *a, dit_graph_t *d) {
    const int H = a->H, D = a->D, Nh = a->Nh, Nkv = a->Nkv, S = d->S, eS = d->enc_S;
    const size_t es = sizeof(float), Hb = (size_t)H * es;
    C *c = d->c = g_begin(AS_NODES);
    d->gf = ggml_new_graph_custom(c, AS_NODES, false);
    d->input = ggml_new_tensor_2d(c, GGML_TYPE_F32, a->in_ch, d->T_len);
    d->enc = ggml_new_tensor_2d(c, GGML_TYPE_F32, a->cond_w->ne[0], eS);
    d->t = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1), d->tr = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
    d->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S);
    d->mask_sw = ggml_new_tensor_2d(c, GGML_TYPE_F16, S, S), d->mask_full = ggml_new_tensor_2d(c, GGML_TYPE_F16, S, S);
    d->mask_ca = ggml_new_tensor_2d(c, GGML_TYPE_F16, eS, S);
    ggml_set_input(d->input), ggml_set_input(d->enc), ggml_set_input(d->t), ggml_set_input(d->tr), ggml_set_input(d->pos);
    ggml_set_input(d->mask_sw), ggml_set_input(d->mask_full), ggml_set_input(d->mask_ca);
    T *tp_t, *tp_r;
    T *temb = probe(ggml_add(c, temb_build(c, &a->te_t, d->t, &tp_t, "sinusoidal_t"), temb_build(c, &a->te_r, ggml_sub(c, d->t, d->tr), &tp_r, NULL)), "temb");
    T *tproj = probe(ggml_add(c, tp_t, tp_r), "tproj");
    T *x = probe(lin_b(c, a->proj_in_w, a->proj_in_b, ggml_reshape_2d(c, d->input, (int64_t)a->in_ch * a->P, S)), "hidden_after_proj_in");
    T *enc = probe(lin_b(c, a->cond_w, a->cond_b, d->enc), "enc_after_cond_emb");
    for (int i = 0; i < a->L; i++) {
        const dlayer_t *ly = &a->dl[i];
        T *ada = ggml_add(c, ggml_reshape_1d(c, ly->sst, 6 * (int64_t)H), tproj);
        T *shift_sa = ggml_view_1d(c, ada, H, 0), *scale_sa = ggml_view_1d(c, ada, H, Hb), *gate_sa = ggml_view_1d(c, ada, H, 2 * Hb);
        T *shift_ff = ggml_view_1d(c, ada, H, 3 * Hb), *scale_ff = ggml_view_1d(c, ada, H, 4 * Hb), *gate_ff = ggml_view_1d(c, ada, H, 5 * Hb);
        T *n = adaln(c, rms(c, x, ly->sa_norm, a->eps), scale_sa, shift_sa);
        if (i == 0) probe(n, "layer0_sa_input");
        T *qkv = ggml_mul_mat(c, ly->sa_qkv, n);
        T *q = ggml_view_3d(c, qkv, D, Nh, S, D * es, qkv->nb[1], 0);
        T *k = ggml_view_3d(c, qkv, D, Nkv, S, D * es, qkv->nb[1], (size_t)Nh * D * es);
        T *v = ggml_view_3d(c, qkv, D, Nkv, S, D * es, qkv->nb[1], (size_t)(Nh + Nkv) * D * es);
        q = ggml_rope_ext(c, rms(c, q, ly->sa_qn, a->eps), d->pos, NULL, D, GGML_ROPE_TYPE_NEOX, 0, a->theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(c, rms(c, k, ly->sa_kn, a->eps), d->pos, NULL, D, GGML_ROPE_TYPE_NEOX, 0, a->theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        if (i == 0) probe(q, "layer0_q_after_rope"), probe(k, "layer0_k_after_rope");
        T *o = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, ggml_cast(c, k, GGML_TYPE_F16), 0, 2, 1, 3),
                                   ggml_permute(c, ggml_cast(c, v, GGML_TYPE_F16), 0, 2, 1, 3), i % 2 == 0 ? d->mask_sw : d->mask_full,
                                   1.0f / sqrtf((float)D), 0.0f, 0.0f);
        ggml_prec_set_acc(o, GGML_PREC_F32);
        T *ao = ggml_reshape_2d(c, o, (int64_t)Nh * D, S);
        if (i == 0) probe(ao, "layer0_attn_out");
        o = ggml_mul_mat(c, ly->sa_o, ao);
        if (i == 0) probe(o, "layer0_sa_output");
        x = ggml_add(c, x, ggml_mul(c, o, gate_sa));
        if (i == 0) probe(x, "layer0_after_self_attn");
        n = rms(c, x, ly->ca_norm, a->eps);
        q = ggml_reshape_3d(c, ggml_mul_mat(c, ly->ca_q, n), D, Nh, S);
        T *kv = ggml_mul_mat(c, ly->ca_kv, enc);
        k = ggml_view_3d(c, kv, D, Nkv, eS, D * es, kv->nb[1], 0);
        v = ggml_view_3d(c, kv, D, Nkv, eS, D * es, kv->nb[1], (size_t)Nkv * D * es);
        q = rms(c, q, ly->ca_qn, a->eps);
        k = rms(c, k, ly->ca_kn, a->eps);
        o = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, ggml_cast(c, k, GGML_TYPE_F16), 0, 2, 1, 3),
                                ggml_permute(c, ggml_cast(c, v, GGML_TYPE_F16), 0, 2, 1, 3), d->mask_ca, 1.0f / sqrtf((float)D), 0.0f, 0.0f);
        ggml_prec_set_acc(o, GGML_PREC_F32);
        x = ggml_add(c, x, ggml_mul_mat(c, ly->ca_o, ggml_reshape_2d(c, o, (int64_t)Nh * D, S)));
        if (i == 0) probe(x, "layer0_after_cross_attn");
        n = adaln(c, rms(c, x, ly->mlp_norm, a->eps), scale_ff, shift_ff);
        T *f = ggml_mul_mat(c, ly->down, ggml_swiglu(c, ggml_mul_mat(c, ly->gate_up, n)));
        x = ggml_add(c, x, ggml_mul(c, f, gate_ff));
        if (i == 0 || i == 6 || i == 12 || i == 18 || i == a->L - 1) {
            char nm[48];
            snprintf(nm, sizeof(nm), "hidden_after_layer%d", i);
            probe(x, nm);
        }
    }
    T *oss = ggml_reshape_1d(c, a->out_sst, 2 * (int64_t)H);
    T *shift = ggml_add(c, ggml_view_1d(c, oss, H, 0), temb), *scale = ggml_add(c, ggml_view_1d(c, oss, H, Hb), temb);
    x = probe(adaln(c, rms(c, x, a->norm_out, a->eps), scale, shift), "out_after_norm");
    d->out = ggml_reshape_2d(c, lin_b(c, a->proj_out_w, a->proj_out_b, x), a->out_ch, d->T_len);
    ggml_set_output(d->out);
    ggml_build_forward_expand(d->gf, d->out);
}

static int dit_once(acestep_t *a, dit_graph_t *d, const int32_t *pos, const ggml_fp16_t *msw, const ggml_fp16_t *mfull, const ggml_fp16_t *mca,
                    const float *enc, const float *in, float tc, float *vt) {
    ggml_backend_tensor_set(d->pos, pos, 0, ggml_nbytes(d->pos));
    ggml_backend_tensor_set(d->mask_sw, msw, 0, ggml_nbytes(d->mask_sw));
    ggml_backend_tensor_set(d->mask_full, mfull, 0, ggml_nbytes(d->mask_full));
    ggml_backend_tensor_set(d->mask_ca, mca, 0, ggml_nbytes(d->mask_ca));
    ggml_backend_tensor_set(d->enc, enc, 0, ggml_nbytes(d->enc));
    ggml_backend_tensor_set(d->input, in, 0, ggml_nbytes(d->input));
    ggml_backend_tensor_set(d->t, &tc, 0, sizeof(float)), ggml_backend_tensor_set(d->tr, &tc, 0, sizeof(float));
    if (compute(a, d->gf) != 0) return -1;
    ggml_backend_tensor_get(d->out, vt, 0, ggml_nbytes(d->out));
    return 0;
}

typedef struct {
    double *avg, *d;
    int on;
} apg_t;

static void apg_apply(apg_t *m, const float *cond, const float *uncond, float scale, float *out, int Oc, int Tn) {
    const size_t n = (size_t)Oc * Tn;
    for (size_t i = 0; i < n; i++) {
        const double diff = (double)cond[i] - (double)uncond[i];
        m->avg[i] = m->on ? diff + -0.75 * m->avg[i] : diff;
    }
    m->on = 1;
    memcpy(m->d, m->avg, sizeof(double) * n);
    const double w = (double)scale - 1.0;
    for (int c = 0; c < Oc; c++) {
        double nd = 0.0, nv = 0.0, dot = 0.0;
        for (int t = 0; t < Tn; t++) nd += m->d[(size_t)t * Oc + c] * m->d[(size_t)t * Oc + c];
        nd = sqrt(nd > 0.0 ? nd : 0.0);
        const double s = nd > 1e-60 ? fmin(1.0, 2.5 / nd) : 1.0;
        if (s < 1.0)
            for (int t = 0; t < Tn; t++) m->d[(size_t)t * Oc + c] *= s;
        for (int t = 0; t < Tn; t++) nv += (double)cond[(size_t)t * Oc + c] * (double)cond[(size_t)t * Oc + c];
        const double inv = nv > 1e-60 ? 1.0 / sqrt(nv) : 0.0;
        for (int t = 0; t < Tn; t++) dot += m->d[(size_t)t * Oc + c] * ((double)cond[(size_t)t * Oc + c] * inv);
        for (int t = 0; t < Tn; t++) {
            const size_t i = (size_t)t * Oc + c;
            const double par = dot * ((double)cond[i] * inv);
            out[i] = (float)((double)cond[i] + w * (m->d[i] - par));
        }
    }
}

static float to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    u &= 0xFFFF0000u;
    float y;
    memcpy(&y, &u, 4);
    return y;
}
static void philox_randn(int64_t seed, float *out, int n) {
    static const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    const float i32 = 2.3283064365386963e-10f, i32pi = 1.4629180792671596e-09f;
    for (int kk = 0; kk < n; kk++) {
        uint32_t x = 0, y = 0, z = (uint32_t)kk, w = (uint32_t)((int64_t)kk >> 32), k0 = (uint32_t)seed, k1 = (uint32_t)((uint64_t)seed >> 32);
        for (int r = 0; r < 10; r++) {
            const uint64_t p0 = (uint64_t)M0 * x, p1 = (uint64_t)M1 * z;
            const uint32_t nx = (uint32_t)(p1 >> 32) ^ y ^ k0, ny = (uint32_t)p1, nz = (uint32_t)(p0 >> 32) ^ w ^ k1, nw = (uint32_t)p0;
            x = nx, y = ny, z = nz, w = nw;
            if (r < 9) k0 += W0, k1 += W1;
        }
        const float u = (float)x * i32 + (i32 * 0.5f), v = (float)y * i32pi + (i32pi * 0.5f);
        out[kk] = to_bf16(sqrtf(-2.0f * logf(u)) * sinf(v));
    }
}

static T *snake(C *c, T *x, T *ea, T *ib) { return ggml_add(c, x, ggml_mul(c, ggml_sqr(c, ggml_sin(c, ggml_mul(c, x, ea))), ib)); }

static T *conv1d(C *c, T *w, T *b, T *x, int pad, int dil) {
    T *y = ggml_conv_1d(c, w, x, 1, pad, dil);
    y = ggml_reshape_2d(c, y, y->ne[0], y->ne[1]);
    return b ? ggml_add(c, y, ggml_reshape_2d(c, b, 1, b->ne[0])) : y;
}

static T *vae_graph(acestep_t *a, C *c, T *x) {
    x = conv1d(c, a->vc1w, a->vc1b, x, 3, 1);
    for (int i = 0; i < 5; i++) {
        const vblock_t *b = &a->vb[i];
        x = snake(c, x, b->sa, b->sb);
        T *col = ggml_mul_mat(c, b->ctw, ggml_cont(c, ggml_transpose(c, x)));
        x = ggml_col2im_1d(c, col, b->stride, b->out_ch, (b->kernel - b->stride) / 2);
        x = ggml_add(c, x, ggml_reshape_2d(c, b->ctb, 1, b->ctb->ne[0]));
        for (int r = 0; r < 3; r++) {
            const vres_t *u = &b->ru[r];
            T *y = conv1d(c, u->c1w, u->c1b, snake(c, x, u->s1a, u->s1b), 3 * u->dil, u->dil);
            y = conv1d(c, u->c2w, u->c2b, snake(c, y, u->s2a, u->s2b), 0, 1);
            x = ggml_add(c, x, y);
        }
    }
    return conv1d(c, a->vc2w, NULL, snake(c, x, a->vsa, a->vsb), 3, 1);
}

typedef struct { C *c; struct ggml_cgraph *gf; T *in, *out; int len; } vae_g_t;

static void vae_g_free(acestep_t *a, vae_g_t *g) {
    if (g->c) ggml_backend_sched_reset(a->sched), ggml_free(g->c);
    memset(g, 0, sizeof(*g));
}

static int vae_window(acestep_t *a, vae_g_t *g, const float *lat, int len, int from, float *scratch, char *why, size_t why_len) {
    if (g->len != len) {
        vae_g_free(a, g);
        g->c = g_begin(4096);
        g->gf = ggml_new_graph_custom(g->c, 4096, false);
        g->in = ggml_new_tensor_2d(g->c, GGML_TYPE_F32, len, 64);
        ggml_set_input(g->in);
        g->out = vae_graph(a, g->c, g->in);
        ggml_set_output(g->out);
        ggml_build_forward_expand(g->gf, g->out);
        inputs_on_card(a, &g->in, 1);
        if (!ggml_backend_sched_alloc_graph(a->sched, g->gf)) { say(why, why_len, "the card has no room for the VAE's graph"); vae_g_free(a, g); return -1; }
        g->len = len;
    }
    for (int ch = 0; ch < 64; ch++)
        for (int t = 0; t < len; t++) scratch[(size_t)ch * len + t] = lat[(size_t)(from + t) * 64 + ch];
    ggml_backend_tensor_set(g->in, scratch, 0, ggml_nbytes(g->in));
    if (compute(a, g->gf) != 0) { say(why, why_len, "the VAE failed on the card"); return -1; }
    return (int)g->out->ne[0];
}

static int vae_decode(acestep_t *a, const float *lat, int Tl, float *audio, int max_n, char *why, size_t why_len) {
    vae_g_t g = {0};
    float *scratch = malloc(sizeof(float) * 64 * (size_t)(Tl < AS_VAE_CHUNK ? Tl : AS_VAE_CHUNK + 2 * AS_VAE_OVERLAP));
    int n = -1;
    if (Tl <= AS_VAE_CHUNK) {
        const int to = vae_window(a, &g, lat, Tl, 0, scratch, why, why_len);
        if (to >= 0 && to <= max_n) {
            ggml_backend_tensor_get(g.out, audio, 0, sizeof(float) * (size_t)to);
            ggml_backend_tensor_get(g.out, audio + to, sizeof(float) * (size_t)to, sizeof(float) * (size_t)to);
            n = to;
        }
        goto done;
    }
    const int stride = AS_VAE_CHUNK - 2 * AS_VAE_OVERLAP, tiles = (Tl + stride - 1) / stride;
    float up = 0;
    int at = 0;
    for (int i = 0; i < tiles; i++) {
        const int cs = i * stride, ce = cs + stride > Tl ? Tl : cs + stride;
        const int ws = cs - AS_VAE_OVERLAP < 0 ? 0 : cs - AS_VAE_OVERLAP, we = ce + AS_VAE_OVERLAP > Tl ? Tl : ce + AS_VAE_OVERLAP;
        const int tt = vae_window(a, &g, lat, we - ws, ws, scratch, why, why_len);
        if (tt < 0) goto done;
        if (i == 0) up = (float)tt / (float)(we - ws);
        const int ts = (int)roundf((float)(cs - ws) * up), te = (int)roundf((float)(we - ce) * up);
        const int end = te > 0 ? tt - te : tt, core = end - ts;
        if (core <= 0) continue;
        if (at + core > max_n) { say(why, why_len, "the tune came out longer than its room"); goto done; }
        ggml_backend_tensor_get(g.out, audio + at, sizeof(float) * (size_t)ts, sizeof(float) * (size_t)core);
        ggml_backend_tensor_get(g.out, audio + max_n + at, sizeof(float) * (size_t)(tt + ts), sizeof(float) * (size_t)core);
        at += core;
    }
    memmove(audio + at, audio + max_n, sizeof(float) * (size_t)at);
    n = at;
done:
    vae_g_free(a, &g);
    free(scratch);
    return n;
}

static void dump(const char *dir, const char *name, const float *x, int64_t r, int64_t c);
static int npy_take(const char *env, float *x, size_t n);

static int piece_load(acestep_t *a, char *why, size_t why_len) {
    if (a->pw.buf) return 0;
    wset_t *w = &a->pw;
    struct ggml_init_params ip = {ggml_tensor_overhead() * 512, NULL, true};
    w->ctx = ggml_init(ip), w->src = a->files;
    static const int IN[5] = {128, 128, 256, 512, 1024}, OUT[5] = {128, 256, 512, 1024, 2048}, STRIDE[5] = {2, 4, 4, 6, 10}, DIL[3] = {1, 3, 9};
    char p[160];
    a->ec1w = w_shaped(w, W_WN, 2, "encoder.conv1.weight_v", GGML_TYPE_F16, 3, 7, 2, 128);
    a->ec1b = w_f32(w, 2, "encoder.conv1.bias");
    int ok = a->ec1b != NULL;
    for (int i = 0; i < 5; i++) {
        vblock_t *b = &a->eb[i];
        b->in_ch = IN[i], b->out_ch = OUT[i], b->stride = STRIDE[i], b->kernel = 2 * STRIDE[i];
        for (int u = 0; u < 3; u++) {
            vres_t *ru = &b->ru[u];
            ru->dil = DIL[u];
#define RN(f) (snprintf(p, sizeof(p), "encoder.block.%d.res_unit%d." f, i, u + 1), p)
            ru->s1a = w_shaped(w, W_SNAKE, 2, RN("snake1.alpha"), GGML_TYPE_F32, 2, 1, IN[i], 0);
            ru->s1b = w_shaped(w, W_SNAKE_INV, 2, RN("snake1.beta"), GGML_TYPE_F32, 2, 1, IN[i], 0);
            ru->c1w = w_shaped(w, W_WN, 2, RN("conv1.weight_v"), GGML_TYPE_F16, 3, 7, IN[i], IN[i]);
            ru->c1b = w_f32(w, 2, RN("conv1.bias"));
            ru->s2a = w_shaped(w, W_SNAKE, 2, RN("snake2.alpha"), GGML_TYPE_F32, 2, 1, IN[i], 0);
            ru->s2b = w_shaped(w, W_SNAKE_INV, 2, RN("snake2.beta"), GGML_TYPE_F32, 2, 1, IN[i], 0);
            ru->c2w = w_shaped(w, W_WN, 2, RN("conv2.weight_v"), GGML_TYPE_F16, 3, 1, IN[i], IN[i]);
            ru->c2b = w_f32(w, 2, RN("conv2.bias"));
#undef RN
            ok = ok && ru->c1b && ru->c2b;
        }
#define EN(f) (snprintf(p, sizeof(p), "encoder.block.%d." f, i), p)
        b->sa = w_shaped(w, W_SNAKE, 2, EN("snake1.alpha"), GGML_TYPE_F32, 2, 1, IN[i], 0);
        b->sb = w_shaped(w, W_SNAKE_INV, 2, EN("snake1.beta"), GGML_TYPE_F32, 2, 1, IN[i], 0);
        b->ctw = w_shaped(w, W_WN, 2, EN("conv1.weight_v"), GGML_TYPE_F16, 3, b->kernel, IN[i], OUT[i]);
        b->ctb = w_f32(w, 2, EN("conv1.bias"));
#undef EN
        ok = ok && b->ctb;
    }
    a->esa = w_shaped(w, W_SNAKE, 2, "encoder.snake1.alpha", GGML_TYPE_F32, 2, 1, 2048, 0);
    a->esb = w_shaped(w, W_SNAKE_INV, 2, "encoder.snake1.beta", GGML_TYPE_F32, 2, 1, 2048, 0);
    a->ec2w = w_shaped(w, W_WN, 2, "encoder.conv2.weight_v", GGML_TYPE_F16, 3, 3, 2048, 128);
    a->ec2b = w_f32(w, 2, "encoder.conv2.bias");
    a->fq = (q3cfg_t){2048, 6144, 16, 8, 128, 2, 1000000.0f, 1e-6f};
    a->tk_pw = w_copy(w, 0, "tokenizer.audio_acoustic_proj.weight"), a->tk_pb = w_f32(w, 0, "tokenizer.audio_acoustic_proj.bias");
    a->tk_ew = w_copy(w, 0, "tokenizer.attention_pooler.embed_tokens.weight"), a->tk_eb = w_f32(w, 0, "tokenizer.attention_pooler.embed_tokens.bias");
    a->tk_cls = w_f32(w, 0, "tokenizer.attention_pooler.special_token"), a->tk_norm = w_f32(w, 0, "tokenizer.attention_pooler.norm.weight");
    a->fq_iw = w_copy(w, 0, "tokenizer.quantizer.project_in.weight"), a->fq_ib = w_f32(w, 0, "tokenizer.quantizer.project_in.bias");
    a->fq_ow = w_copy(w, 0, "tokenizer.quantizer.project_out.weight"), a->fq_ob = w_f32(w, 0, "tokenizer.quantizer.project_out.bias");
    a->dk_ew = w_copy(w, 0, "detokenizer.embed_tokens.weight"), a->dk_eb = w_f32(w, 0, "detokenizer.embed_tokens.bias");
    a->dk_sp = w_f32(w, 0, "detokenizer.special_tokens"), a->dk_norm = w_f32(w, 0, "detokenizer.norm.weight");
    a->dk_ow = w_copy(w, 0, "detokenizer.proj_out.weight"), a->dk_ob = w_f32(w, 0, "detokenizer.proj_out.bias");
    for (int i = 0; i < 2; i++) {
        snprintf(p, sizeof(p), "tokenizer.attention_pooler.layers.%d", i), q3_load(w, 0, &a->tk_l[i], p);
        snprintf(p, sizeof(p), "detokenizer.layers.%d", i), q3_load(w, 0, &a->dk_l[i], p);
        ok = ok && q3_ok(&a->tk_l[i]) && q3_ok(&a->dk_l[i]);
    }
    ok = ok && a->esa && a->ec2b && a->tk_pw && a->tk_pb && a->tk_ew && a->tk_eb && a->tk_cls && a->tk_norm && a->fq_iw && a->fq_ib &&
         a->fq_ow && a->fq_ob && a->dk_ew && a->dk_eb && a->dk_sp && a->dk_norm && a->dk_ow && a->dk_ob;
    if (!ok) { wset_free(w); say(why, why_len, "this ACE-Step's files lack its audio encoder or tokenizers; a piece of one's own cannot be taken"); return -1; }
    if (wset_load(w, a->card, why, why_len) != 0) { wset_free(w); return -1; }
    return 0;
}

static T *conv1d_s(C *c, T *w, T *b, T *x, int stride, int pad) {
    T *y = ggml_conv_1d(c, w, x, stride, pad, 1);
    y = ggml_reshape_2d(c, y, y->ne[0], y->ne[1]);
    return b ? ggml_add(c, y, ggml_reshape_2d(c, b, 1, b->ne[0])) : y;
}

static T *venc_graph(acestep_t *a, C *c, T *x) {
    x = conv1d_s(c, a->ec1w, a->ec1b, x, 1, 3);
    for (int i = 0; i < 5; i++) {
        const vblock_t *b = &a->eb[i];
        for (int r = 0; r < 3; r++) {
            const vres_t *u = &b->ru[r];
            T *y = conv1d(c, u->c1w, u->c1b, snake(c, x, u->s1a, u->s1b), 3 * u->dil, u->dil);
            y = conv1d(c, u->c2w, u->c2b, snake(c, y, u->s2a, u->s2b), 0, 1);
            x = ggml_add(c, x, y);
        }
        x = conv1d_s(c, b->ctw, b->ctb, snake(c, x, b->sa, b->sb), b->stride, (b->stride + 1) / 2);
    }
    return conv1d_s(c, a->ec2w, a->ec2b, snake(c, x, a->esa, a->esb), 1, 1);
}

static int venc_window(acestep_t *a, vae_g_t *g, const float *audio, int len, float *scratch, char *why, size_t why_len) {
    if (g->len != len) {
        vae_g_free(a, g);
        g->c = g_begin(4096);
        g->gf = ggml_new_graph_custom(g->c, 4096, false);
        g->in = ggml_new_tensor_2d(g->c, GGML_TYPE_F32, len, 2);
        ggml_set_input(g->in);
        g->out = venc_graph(a, g->c, g->in);
        ggml_set_output(g->out);
        ggml_build_forward_expand(g->gf, g->out);
        inputs_on_card(a, &g->in, 1);
        if (!ggml_backend_sched_alloc_graph(a->sched, g->gf)) { say(why, why_len, "the card has no room for the VAE encoder's graph"); vae_g_free(a, g); return -1; }
        g->len = len;
    }
    for (int ch = 0; ch < 2; ch++)
        for (int t = 0; t < len; t++) scratch[(size_t)ch * len + t] = audio[(size_t)t * 2 + ch];
    ggml_backend_tensor_set(g->in, scratch, 0, ggml_nbytes(g->in));
    if (compute(a, g->gf) != 0) { say(why, why_len, "the VAE's encoder failed on the card"); return -1; }
    return (int)g->out->ne[0];
}

static int venc_encode(acestep_t *a, const float *audio, int n, float *lat, int max_T, int skip_from, int skip_to, char *why, size_t why_len) {
    int chunk = AS_VAE_CHUNK * 1920, overlap = AS_VAE_OVERLAP * 1920;
    while (chunk - 2 * overlap <= 0 && overlap > 0) overlap /= 2;
    vae_g_t g = {0};
    float *scratch = malloc(sizeof(float) * 2 * (size_t)(n < chunk ? n : chunk)), *raw = NULL;
    int got = -1, at = 0;
    const int stride = chunk - 2 * overlap, tiles = n <= chunk ? 1 : (n + stride - 1) / stride;
    float down = 0;
    for (int i = 0; i < tiles; i++) {
        const int cs = n <= chunk ? 0 : i * stride, ce = n <= chunk ? n : (cs + stride > n ? n : cs + stride);
        const int ws = cs - overlap < 0 || n <= chunk ? 0 : cs - overlap, we = n <= chunk || ce + overlap > n ? n : ce + overlap;
        if (i > 0 && cs >= skip_from && ce <= skip_to && (we - ws) % 1920 == 0) {
            const int tt = (we - ws) / 1920, ts = (int)roundf((float)(cs - ws) * down), te = (int)roundf((float)(we - ce) * down);
            const int end = te > 0 ? tt - te : tt, core = end - ts;
            if (core <= 0) continue;
            if (at + core > max_T) { say(why, why_len, "the piece came out longer than its room"); goto done; }
            memcpy(lat + (size_t)at * 64, a->silence + (size_t)at * 64, sizeof(float) * 64 * (size_t)core);
            at += core;
            continue;
        }
        const int tt = venc_window(a, &g, audio + (size_t)ws * 2, we - ws, scratch, why, why_len);
        if (tt < 0) goto done;
        if (i == 0) down = (float)tt / (float)(we - ws);
        const int ts = n <= chunk ? 0 : (int)roundf((float)(cs - ws) * down), te = n <= chunk ? 0 : (int)roundf((float)(we - ce) * down);
        const int end = te > 0 ? tt - te : tt, core = end - ts;
        if (core <= 0) continue;
        if (at + core > max_T) { say(why, why_len, "the piece came out longer than its room"); goto done; }
        raw = realloc(raw, sizeof(float) * 128 * (size_t)tt);
        ggml_backend_tensor_get(g.out, raw, 0, sizeof(float) * 128 * (size_t)tt);
        for (int t = 0; t < core; t++)
            for (int ch = 0; ch < 64; ch++) lat[(size_t)(at + t) * 64 + ch] = raw[(size_t)ch * tt + ts + t];
        at += core;
    }
    got = at;
done:
    vae_g_free(a, &g);
    free(scratch), free(raw);
    return got;
}

static const int FSQ_L[6] = {8, 8, 8, 5, 5, 5};

static int fsq_roundtrip(acestep_t *a, float *lat, int Tl, char *why, size_t why_len) {
    const int P = 5, H = 2048, T5 = (Tl + P - 1) / P, Tp = T5 * P;
    float *in = malloc(sizeof(float) * 64 * (size_t)Tp), *rt = malloc(sizeof(float) * 64 * (size_t)Tp);
    int *codes = malloc(sizeof(int) * (size_t)T5), rc = -1;
    memcpy(in, lat, sizeof(float) * 64 * (size_t)Tl);
    if (Tp > Tl) memcpy(in + (size_t)Tl * 64, a->silence, sizeof(float) * 64 * (size_t)(Tp - Tl));
    C *c = g_begin(4096);
    {
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
        T *tin = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, P), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, P + 1);
        ggml_set_input(tin), ggml_set_input(pos);
        T *x = ggml_add(c, ggml_mul_mat(c, a->tk_pw, tin), ggml_reshape_2d(c, a->tk_pb, H, 1));
        x = ggml_add(c, ggml_mul_mat(c, a->tk_ew, x), ggml_reshape_2d(c, a->tk_eb, H, 1));
        T *h = ggml_concat(c, ggml_reshape_2d(c, a->tk_cls, H, 1), x, 1);
        for (int l = 0; l < 2; l++) h = q3_block(c, &a->fq, &a->tk_l[l], h, pos, NULL, P + 1);
        h = rms(c, h, a->tk_norm, a->fq.eps);
        T *v = ggml_add(c, ggml_mul_mat(c, a->fq_iw, ggml_view_2d(c, h, H, 1, h->nb[1], 0)), ggml_reshape_2d(c, a->fq_ib, 6, 1));
        ggml_set_output(v);
        ggml_build_forward_expand(gf, v);
        T *const ins[] = {tin, pos};
        inputs_on_card(a, ins, 2);
        if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room for the audio tokenizer's graph"); goto done; }
        const int32_t pp[6] = {0, 1, 2, 3, 4, 5};
        for (int g = 0; g < T5; g++) {
            ggml_backend_tensor_set(pos, pp, 0, sizeof(pp));
            ggml_backend_tensor_set(tin, in + (size_t)g * P * 64, 0, ggml_nbytes(tin));
            if (compute(a, gf) != 0) { say(why, why_len, "the audio tokenizer failed on the card"); goto done; }
            float vals[6];
            ggml_backend_tensor_get(v, vals, 0, sizeof(vals));
            int index = 0, mult = 1;
            for (int d = 0; d < 6; d++) {
                int code = (int)floorf((float)(FSQ_L[d] - 1) * (tanhf(vals[d]) + 1.0f) / 2.0f + 0.5f);
                code = code < 0 ? 0 : code >= FSQ_L[d] ? FSQ_L[d] - 1 : code;
                index += code * mult, mult *= FSQ_L[d];
            }
            codes[g] = index;
        }
        ggml_backend_sched_reset(a->sched), ggml_free(c), c = NULL;
    }
    c = g_begin(4096);
    {
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, 4096, false);
        T *fin = ggml_new_tensor_1d(c, GGML_TYPE_F32, 6), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, P);
        ggml_set_input(fin), ggml_set_input(pos);
        T *q = ggml_add(c, ggml_mul_mat(c, a->fq_ow, fin), a->fq_ob);
        T *e = ggml_add(c, ggml_mul_mat(c, a->dk_ew, ggml_reshape_2d(c, q, H, 1)), ggml_reshape_2d(c, a->dk_eb, H, 1));
        T *sp = ggml_reshape_2d(c, a->dk_sp, H, P);
        T *h = ggml_add(c, ggml_repeat(c, e, sp), sp);
        for (int l = 0; l < 2; l++) h = q3_block(c, &a->fq, &a->dk_l[l], h, pos, NULL, P);
        h = rms(c, h, a->dk_norm, a->fq.eps);
        T *o = ggml_add(c, ggml_mul_mat(c, a->dk_ow, h), ggml_reshape_2d(c, a->dk_ob, 64, 1));
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
        T *const ins[] = {fin, pos};
        inputs_on_card(a, ins, 2);
        if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room for the audio detokenizer's graph"); goto done; }
        const int32_t pp[5] = {0, 1, 2, 3, 4};
        for (int g = 0; g < T5; g++) {
            float f[6];
            for (int d = 0, stride = 1; d < 6; d++) {
                const int L = FSQ_L[d];
                f[d] = (float)((codes[g] / stride) % L) / ((float)(L - 1) / 2.0f) - 1.0f;
                stride *= L;
            }
            ggml_backend_tensor_set(pos, pp, 0, sizeof(pp));
            ggml_backend_tensor_set(fin, f, 0, sizeof(f));
            if (compute(a, gf) != 0) { say(why, why_len, "the audio detokenizer failed on the card"); goto done; }
            ggml_backend_tensor_get(o, rt + (size_t)g * P * 64, 0, sizeof(float) * 64 * (size_t)P);
        }
    }
    memcpy(lat, rt, sizeof(float) * 64 * (size_t)Tl);
    rc = 0;
done:
    if (c) ggml_backend_sched_reset(a->sched), ggml_free(c);
    free(in), free(rt), free(codes);
    return rc;
}

static int piece_words(acestep_t *a, const char *instr, const char *caption, const char *lyrics, int seconds, float **enc, int *eS,
                       const char *dump_dir, char *why, size_t why_len) {
    const size_t tl = strlen(instr) + strlen(caption) + 512, ll = strlen(lyrics) + 64;
    char *text = malloc(tl), *lyr = malloc(ll);
    snprintf(text, tl, "# Instruction\n%s\n\n# Caption\n%s\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: %d seconds\n"
             "<|endoftext|>\n", instr, caption, seconds);
    snprintf(lyr, ll, "# Languages\nunknown\n\n# Lyric\n%s<|endoftext|>", lyrics);
    ids_t ti = {0}, li = {0};
    bpe_encode(&a->bpe, text, &ti), bpe_encode(&a->bpe, lyr, &li);
    free(text), free(lyr);
    const int St = ti.n, Sl = li.n, H = a->ly.H, Ht = a->te.H;
    float *th = malloc(sizeof(float) * (size_t)Ht * St), *le = malloc(sizeof(float) * (size_t)Ht * Sl);
    *eS = Sl + 1 + St;
    *enc = malloc(sizeof(float) * (size_t)H * *eS);
    const int rc = text_encode(a, ti.v, St, th, why, why_len) != 0 || embed_rows(a, li.v, Sl, le, why, why_len) != 0 ||
                   condition_encode(a, th, St, le, Sl, a->timbre1, *enc, why, why_len) != 0 ? -1 : 0;
    if (!rc) dump(dump_dir, "text_hidden", th, St, Ht), dump(dump_dir, "lyric_embed", le, Sl, Ht);
    free(ti.v), free(li.v), free(th), free(le);
    if (rc) free(*enc), *enc = NULL;
    return rc;
}

static void percentile_normalize(float *x, int n) {
    if (n <= 0) return;
    const size_t k = (size_t)((double)(n - 1) * (1.0 - 10.0 / 1000000.0));
    uint32_t *cnt = calloc(65536, sizeof(uint32_t)), hb = 0, lb = 0;
    size_t acc = 0;
    for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); cnt[(u & 0x7FFFFFFFu) >> 16]++; }
    for (; hb < 65535 && acc + cnt[hb] <= k; hb++) acc += cnt[hb];
    memset(cnt, 0, sizeof(uint32_t) * 65536);
    for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); u &= 0x7FFFFFFFu; if ((u >> 16) == hb) cnt[u & 0xFFFFu]++; }
    for (size_t k2 = k - acc; lb < 65535 && cnt[lb] <= k2; lb++) k2 -= cnt[lb];
    free(cnt);
    const uint32_t ub = hb << 16 | lb;
    float ref;
    memcpy(&ref, &ub, 4);
    if (ref < 1e-6f) return;
    const float gain = 1.0f / ref;
    for (int i = 0; i < n; i++) {
        const float y = x[i] * gain;
        x[i] = y > 1.0f ? 1.0f : y < -1.0f ? -1.0f : y;
    }
}

static const char *const TRACKS[] = {"vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "percussion", "strings", "synth",
                                     "fx", "brass", "woodwinds", NULL};

static int parts_of(const char *parts, char *up, size_t up_len, char *why, size_t why_len) {
    int n = 0;
    size_t o = 0;
    for (const char *p = parts; p && *p;) {
        const char *e = strstr(p, " | ");
        const size_t l = e ? (size_t)(e - p) : strlen(p);
        int known = 0;
        for (int k = 0; TRACKS[k]; k++) known |= strlen(TRACKS[k]) == l && !strncmp(TRACKS[k], p, l);
        if (!known) {
            say(why, why_len, "%.*s is not a part ACE-Step knows: vocals, backing_vocals, drums, bass, guitar, keyboard, percussion, strings, "
                "synth, fx, brass, woodwinds", (int)(l > 40 ? 40 : l), p);
            return -1;
        }
        if (o + l + 4 >= up_len) { say(why, why_len, "too many parts"); return -1; }
        if (n) memcpy(up + o, " | ", 3), o += 3;
        for (size_t i = 0; i < l; i++) up[o++] = (char)toupper((unsigned char)p[i]);
        n++;
        p = e ? e + 3 : p + l;
    }
    up[o] = 0;
    return n;
}

static int as_piece(acestep_t *a, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    const double t0 = now_ms();
    const int mode = ask->audio_mode ? ask->audio_mode : AG_COMPOSE_CONTINUE, Oc = a->out_ch, ctx_ch = a->in_ch - Oc;
    const float src_dur = (float)ask->audio_frames / (float)AS_RATE;
    if (ask->style) { say(why, why_len, "an example of the sound is taken for a new tune; with a piece of yours to work from it is not taken yet"); return -1; }
    char tracks[512] = "", instr[640];
    int repaint = 0, cover = 0;
    float rs = 0, re = 0, cover_strength = 1.0f;
    if (mode == AG_COMPOSE_ADD || mode == AG_COMPOSE_PULL_OUT) {
        if (a->turbo) {
            say(why, why_len, "adding parts to a piece and pulling one out are ACE-Step's base model's (ACE-Step 1.5 XL base): this turbo model "
                "continues, reworks and redoes a piece");
            return -1;
        }
        const int np = parts_of(ask->parts, tracks, sizeof(tracks), why, why_len);
        if (np < 0) return -1;
        if (np == 0) { say(why, why_len, "name the part to %s: vocals, drums, bass, guitar, ...", mode == AG_COMPOSE_ADD ? "add" : "pull out"); return -1; }
        if (mode == AG_COMPOSE_PULL_OUT && np > 1) { say(why, why_len, "one part is pulled out at a time"); return -1; }
        if (mode == AG_COMPOSE_PULL_OUT) snprintf(instr, sizeof(instr), "Extract the %s track from the audio:", tracks);
        else if (np == 1) snprintf(instr, sizeof(instr), "Generate the %s track based on the audio context:", tracks);
        else snprintf(instr, sizeof(instr), "Complete the input track with %s:", tracks);
    } else if (mode == AG_COMPOSE_REWORK) {
        cover = 1, cover_strength = 1.0f - ask->strength;
        snprintf(instr, sizeof(instr), "Generate audio semantic tokens based on the given conditions:");
    } else if (mode == AG_COMPOSE_CONTINUE || mode == AG_COMPOSE_REDO) {
        repaint = 1;
        if (mode == AG_COMPOSE_CONTINUE) {
            rs = src_dur, re = ask->seconds > 0 ? ask->seconds : src_dur + 30.0f;
            if (re > 600.0f) re = 600.0f;
            if (re <= src_dur) { say(why, why_len, "a piece is continued by a tune longer than it"); return -1; }
        } else {
            rs = ask->from, re = ask->to;
            if (rs < 0 || re <= rs || re > 600.0f) { say(why, why_len, "a stretch to redo is from a second to a later one, within 600 seconds"); return -1; }
        }
        snprintf(instr, sizeof(instr), "Repaint the mask area based on the given conditions:");
    } else {
        say(why, why_len, "a piece is continued, reworked, redone, added to or has a part pulled out");
        return -1;
    }
    if (piece_load(a, why, why_len) != 0) return -1;
    const int pad = repaint && re > src_dur ? (int)((re - src_dur) * (float)AS_RATE) : 0, n_src = ask->audio_frames + pad;
    float *src = calloc((size_t)n_src * 2, sizeof(float));
    memcpy(src, ask->audio, sizeof(float) * 2 * (size_t)ask->audio_frames);
    const int max_T = n_src / 1920 + 64;
    float *cov = malloc(sizeof(float) * 64 * (size_t)max_T), *enc = NULL, *enc_nc = NULL, *noise = NULL, *xt = NULL, *vt = NULL;
    float *in = NULL, *in_sw = NULL, *audio = NULL, *ebuf = NULL, *ebuf_nc = NULL, *ebuf_null = NULL, *vc = NULL, *vu = NULL;
    int32_t *pos_h = NULL;
    ggml_fp16_t *msw = NULL, *mfull = NULL, *mca = NULL, *mca_nc = NULL;
    dit_graph_t d = {0};
    apg_t apg = {0};
    int rc = -1, eS = 0, eS_nc = 0;
    const int T_cover = venc_encode(a, src, n_src, cov, max_T, repaint ? (int)(rs * (float)AS_RATE / 1920.0f) * 1920 : INT32_MAX,
                                    repaint ? (int)(re * (float)AS_RATE / 1920.0f) * 1920 : INT32_MAX, why, why_len);
    if (T_cover <= 0) { if (T_cover == 0) say(why, why_len, "the piece is too short to read"); goto done; }
    dump(ask->dump, "cover_latents", cov, T_cover, 64);
    const double t_enc = now_ms();
    if (cover && fsq_roundtrip(a, cov, T_cover, why, why_len) != 0) goto done;
    const int Tl = (T_cover + a->P - 1) / a->P * a->P, S = Tl / a->P;
    if (Tl > AS_MAX_T) { say(why, why_len, "a tune is 1 to 600 seconds long"); goto done; }
    const int t_from = repaint ? (int)(rs * (float)AS_RATE / 1920.0f) : 0, t_to_raw = repaint ? (int)(re * (float)AS_RATE / 1920.0f) : 0;
    const int r0 = t_from < 0 ? 0 : t_from > Tl ? Tl : t_from, r1 = t_to_raw > Tl ? Tl : t_to_raw;
    const int seconds = (int)((float)T_cover / (float)AS_FPS);
    const int switching = cover && cover_strength < 1.0f;
    if (piece_words(a, instr, caption, ask->lyrics ? ask->lyrics : "", seconds, &enc, &eS, ask->dump, why, why_len) != 0) goto done;
    if (switching && piece_words(a, "Fill the audio semantic mask based on the given conditions:", caption, ask->lyrics ? ask->lyrics : "", seconds,
                                 &enc_nc, &eS_nc, NULL, why, why_len) != 0)
        goto done;
    const int H = a->ly.H, eSm = eS_nc > eS ? eS_nc : eS;
    ebuf = malloc(sizeof(float) * (size_t)H * eSm);
    for (int i = 0; i < eSm; i++) memcpy(ebuf + (size_t)i * H, i < eS ? enc + (size_t)i * H : a->null_cond, sizeof(float) * (size_t)H);
    if (switching) {
        ebuf_nc = malloc(sizeof(float) * (size_t)H * eSm);
        for (int i = 0; i < eSm; i++) memcpy(ebuf_nc + (size_t)i * H, i < eS_nc ? enc_nc + (size_t)i * H : a->null_cond, sizeof(float) * (size_t)H);
    }
    if (npy_take("AG_COMPOSE_ENC", ebuf, (size_t)H * eSm) < 0) { say(why, why_len, "AG_COMPOSE_ENC is not this tune's condition"); goto done; }
    dump(ask->dump, "enc_hidden", ebuf, eSm, H);
    const double t_words = now_ms();
    in = malloc(sizeof(float) * (size_t)a->in_ch * Tl);
    for (int t = 0; t < Tl; t++) {
        const int inr = repaint && t >= r0 && t < r1;
        const float *srcf = repaint && inr ? a->silence + (size_t)t * Oc : t < T_cover ? cov + (size_t)t * Oc : a->silence + (size_t)t * Oc;
        memcpy(in + (size_t)t * a->in_ch, srcf, sizeof(float) * (size_t)Oc);
        for (int ch = 0; ch < Oc; ch++) in[(size_t)t * a->in_ch + Oc + ch] = repaint ? (inr ? 1.0f : 0.0f) : 1.0f;
    }
    if (switching) {
        in_sw = malloc(sizeof(float) * (size_t)a->in_ch * Tl);
        for (int t = 0; t < Tl; t++) {
            memcpy(in_sw + (size_t)t * a->in_ch, a->silence + (size_t)t * Oc, sizeof(float) * (size_t)Oc);
            for (int ch = 0; ch < Oc; ch++) in_sw[(size_t)t * a->in_ch + Oc + ch] = 1.0f;
        }
    }
    {
        float *cx = malloc(sizeof(float) * (size_t)ctx_ch * Tl);
        for (int t = 0; t < Tl; t++) memcpy(cx + (size_t)t * ctx_ch, in + (size_t)t * a->in_ch, sizeof(float) * (size_t)ctx_ch);
        const int took = npy_take("AG_COMPOSE_CONTEXT", cx, (size_t)ctx_ch * Tl);
        if (took < 0) { free(cx); say(why, why_len, "AG_COMPOSE_CONTEXT is not this tune's context"); goto done; }
        if (took > 0)
            for (int t = 0; t < Tl; t++) memcpy(in + (size_t)t * a->in_ch, cx + (size_t)t * ctx_ch, sizeof(float) * (size_t)ctx_ch);
        dump(ask->dump, "context", cx, Tl, ctx_ch);
        free(cx);
    }
    noise = malloc(sizeof(float) * (size_t)Oc * Tl);
    philox_randn(ask->seed, noise, Oc * Tl);
    dump(ask->dump, "noise", noise, Tl, Oc);
    const int steps = a->turbo ? AS_STEPS : AS_BASE_STEPS;
    const float shift = a->turbo ? 3.0f : AS_BASE_SHIFT, guide = a->turbo ? 1.0f : AS_BASE_GUIDANCE;
    if (guide > 1.0f) {
        ebuf_null = malloc(sizeof(float) * (size_t)H * eSm);
        for (int i = 0; i < eSm; i++) memcpy(ebuf_null + (size_t)i * H, a->null_cond, sizeof(float) * (size_t)H);
        vc = malloc(sizeof(float) * (size_t)Oc * Tl), vu = malloc(sizeof(float) * (size_t)Oc * Tl);
        apg.avg = malloc(sizeof(double) * (size_t)Oc * Tl), apg.d = malloc(sizeof(double) * (size_t)Oc * Tl);
    }
    float sched[AS_BASE_STEPS];
    for (int i = 0; i < steps; i++) {
        const float t = 1.0f - (float)i / (float)steps;
        sched[i] = shift * t / (1.0f + (shift - 1.0f) * t);
    }
    const int cover_steps = switching ? (int)((float)steps * cover_strength) : -1;
    xt = malloc(sizeof(float) * (size_t)Oc * Tl), vt = malloc(sizeof(float) * (size_t)Oc * Tl);
    memcpy(xt, noise, sizeof(float) * (size_t)Oc * Tl);
    d.T_len = Tl, d.S = S, d.enc_S = eSm;
    g_probe = ask->dump && getenv("AG_COMPOSE_PROBE");
    dit_build(a, &d);
    {
        T *const ins[] = {d.input, d.enc, d.t, d.tr, d.pos, d.mask_sw, d.mask_full, d.mask_ca};
        inputs_on_card(a, ins, 8);
    }
    if (!ggml_backend_sched_alloc_graph(a->sched, d.gf)) { say(why, why_len, "the card has no room for a %d-second tune's graph", seconds); goto done; }
    pos_h = malloc(sizeof(int32_t) * (size_t)S);
    for (int i = 0; i < S; i++) pos_h[i] = i;
    msw = mask_make(S, 0, a->win);
    mfull = calloc((size_t)S * S, sizeof(ggml_fp16_t));
    mca = malloc(sizeof(ggml_fp16_t) * (size_t)eSm * S), mca_nc = malloc(sizeof(ggml_fp16_t) * (size_t)eSm * S);
    {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int qi = 0; qi < S; qi++)
            for (int ki = 0; ki < eSm; ki++) mca[(size_t)qi * eSm + ki] = ki < eS ? zero : ninf, mca_nc[(size_t)qi * eSm + ki] = ki < eS_nc ? zero : ninf;
    }
    for (int s = 0; s < steps; s++) {
        const int sw = switching && s >= cover_steps;
        const float tc = sched[s];
        float *step_in = sw ? in_sw : in;
        const ggml_fp16_t *ca = sw ? mca_nc : mca;
        for (int t = 0; t < Tl; t++) memcpy(step_in + (size_t)t * a->in_ch + ctx_ch, xt + (size_t)t * Oc, sizeof(float) * (size_t)Oc);
        if (dit_once(a, &d, pos_h, msw, mfull, ca, sw ? ebuf_nc : ebuf, step_in, tc, guide > 1.0f ? vc : vt) != 0) {
            say(why, why_len, "the DiT failed on the card");
            goto done;
        }
        for (int k = 0; g_probe && s == 0 && PROBES[k]; k++) {
            T *pt = ggml_graph_get_tensor(d.gf, PROBES[k]);
            if (!pt) continue;
            const size_t pn = (size_t)pt->ne[0] * (size_t)pt->ne[1];
            float *pb = malloc(sizeof(float) * pn);
            ggml_backend_tensor_get(pt, pb, 0, sizeof(float) * pn);
            dump(ask->dump, PROBES[k], pb, pt->ne[1], pt->ne[0]);
            free(pb);
        }
        char nm[40];
        if (guide > 1.0f) {
            if (dit_once(a, &d, pos_h, msw, mfull, ca, ebuf_null, step_in, tc, vu) != 0) { say(why, why_len, "the DiT failed on the card"); goto done; }
            apg_apply(&apg, vc, vu, guide, vt, Oc, Tl);
            if (ask->dump) {
                snprintf(nm, sizeof(nm), "dit_step%d_vt_cond", s), dump(ask->dump, nm, vc, Tl, Oc);
                snprintf(nm, sizeof(nm), "dit_step%d_vt_uncond", s), dump(ask->dump, nm, vu, Tl, Oc);
            }
        }
        if (ask->dump) snprintf(nm, sizeof(nm), "dit_step%d_vt", s), dump(ask->dump, nm, vt, Tl, Oc);
        if (s == steps - 1)
            for (int i = 0; i < Oc * Tl; i++) xt[i] = xt[i] - vt[i] * tc;
        else {
            const float dt = tc - sched[s + 1];
            for (int i = 0; i < Oc * Tl; i++) xt[i] -= vt[i] * dt;
        }
        if (repaint && s < (int)rintf(AS_REPAINT_HELD * (float)steps)) {
            const float tn = s == steps - 1 ? 0.0f : sched[s + 1];
            for (int t = 0; t < Tl; t++) {
                if (t >= r0 && t < r1) continue;
                const float *c = t < T_cover ? cov + (size_t)t * Oc : a->silence + (size_t)t * Oc, *nz = noise + (size_t)t * Oc;
                for (int ch = 0; ch < Oc; ch++) xt[(size_t)t * Oc + ch] = tn * nz[ch] + (1.0f - tn) * c[ch];
            }
        }
    }
    ggml_backend_sched_reset(a->sched);
    ggml_free(d.c), d.c = NULL;
    dump(ask->dump, "dit_output", xt, Tl, Oc);
    if (repaint && r0 < r1 && (r0 > 0 || r1 < Tl))
        for (int t = 0; t < Tl; t++) {
            if (t >= r0 && t < r1) continue;
            const int fs = r0 - AS_REPAINT_FADE > 0 ? r0 - AS_REPAINT_FADE : 0, fe = r1 + AS_REPAINT_FADE < Tl ? r1 + AS_REPAINT_FADE : Tl;
            const float m = t >= fs && t < r0 ? (float)(t - fs + 1) / (float)(r0 - fs + 1) : t >= r1 && t < fe ? 1.0f - (float)(t - r1 + 1) / (float)(fe - r1 + 1) : 0.0f;
            const float *c = t < T_cover ? cov + (size_t)t * Oc : a->silence + (size_t)t * Oc;
            for (int ch = 0; ch < Oc; ch++) xt[(size_t)t * Oc + ch] = m * xt[(size_t)t * Oc + ch] + (1.0f - m) * c[ch];
        }
    const double t_dit = now_ms();
    const int max_n = Tl * 1920;
    audio = malloc(sizeof(float) * 2 * (size_t)max_n);
    const int n = vae_decode(a, xt, Tl, audio, max_n, why, why_len);
    if (n < 0) goto done;
    if (repaint) {
        const int clip = n < n_src ? n : n_src, xf = (int)(AS_REPAINT_WAV_FADE * (double)AS_RATE);
        int start = (int)(rs * (float)AS_RATE), end = (int)(re * (float)AS_RATE);
        start = start < 0 ? 0 : start > clip ? clip : start, end = end < start ? start : end > clip ? clip : end;
        const int fs = start - xf > 0 ? start - xf : 0, fe = end + xf < clip ? end + xf : clip;
        for (int ch = 0; ch < 2 && !(start == 0 && end >= clip); ch++) {
            float *pr = audio + (size_t)ch * n;
            for (int i = 0; i < clip; i++) {
                const float m = i >= start && i < end ? 1.0f : i >= fs && i < start ? (float)(i - fs + 1) / (float)(start - fs + 1)
                              : i >= end && i < fe ? 1.0f - (float)(i - end + 1) / (float)(fe - end + 1) : 0.0f;
                pr[i] = m * pr[i] + (1.0f - m) * src[(size_t)i * 2 + ch];
            }
        }
    }
    dump(ask->dump, "audio_raw", audio, 2, n);
    percentile_normalize(audio, 2 * n);
    dump(ask->dump, "audio", audio, 2, n);
    out->pcm = audio, out->n = n, out->rate = AS_RATE, out->round = 0, audio = NULL;
    if (getenv("AG_COMPOSE_TIMES"))
        fprintf(stderr, "AG_COMPOSE_TIMES %.0f ms: the piece %.0f, the words %.0f, %d steps %.0f, the VAE %.0f (%d frames)\n", now_ms() - t0,
                t_enc - t0, t_words - t_enc, steps, t_dit - t_words, now_ms() - t_dit, Tl);
    rc = 0;
done:
    if (d.c) ggml_backend_sched_reset(a->sched), ggml_free(d.c);
    free(src), free(cov), free(enc), free(enc_nc), free(noise), free(xt), free(vt), free(in), free(in_sw), free(audio);
    free(ebuf), free(ebuf_nc), free(pos_h), free(msw), free(mfull), free(mca), free(mca_nc);
    free(ebuf_null), free(vc), free(vu), free(apg.avg), free(apg.d);
    return rc;
}

static int geti(struct gguf_context *g, const char *key) {
    const int64_t k = gguf_find_key(g, key);
    return k >= 0 ? (int)gguf_get_val_u32(g, k) : 0;
}
static float getf(struct gguf_context *g, const char *key) {
    const int64_t k = gguf_find_key(g, key);
    return k >= 0 ? gguf_get_val_f32(g, k) : 0.0f;
}

static void *as_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    acestep_t *a = calloc(1, sizeof(*a));
    for (int i = 0; i < 3; i++) a->files[i].fd = -1;
    if (!companions || companions_find(companions, a->te_path, sizeof(a->te_path), a->vae_path, sizeof(a->vae_path)) != 0) {
        say(why, why_len, "ACE-Step's text encoder (Qwen3-Embedding-0.6B) and its VAE (GGUFs) are not beside it (%s)",
            companions ? companions : "no companions");
        goto fail;
    }
    ggml_backend_dev_t dev = ag_card_dev(card);
    if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
    a->card = ggml_backend_dev_init(dev, NULL);
    a->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!a->card || !a->cpu) { say(why, why_len, "the card could not be started"); goto fail; }
    if (src_open(&a->files[0], path) || src_open(&a->files[1], a->te_path) || src_open(&a->files[2], a->vae_path)) {
        say(why, why_len, "ACE-Step's files could not be read");
        goto fail;
    }
    struct gguf_context *gd = a->files[0].g, *gt = a->files[1].g;
    a->L = geti(gd, "acestep-dit.block_count"), a->H = geti(gd, "acestep-dit.embedding_length");
    a->I = geti(gd, "acestep-dit.feed_forward_length"), a->Nh = geti(gd, "acestep-dit.attention.head_count");
    a->Nkv = geti(gd, "acestep-dit.attention.head_count_kv"), a->D = geti(gd, "acestep-dit.attention.key_length");
    a->in_ch = geti(gd, "acestep.in_channels"), a->out_ch = geti(gd, "acestep.audio_acoustic_hidden_dim");
    a->P = geti(gd, "acestep.patch_size"), a->win = geti(gd, "acestep.sliding_window");
    a->theta = getf(gd, "acestep-dit.rope.freq_base"), a->eps = getf(gd, "acestep-dit.attention.layer_norm_rms_epsilon");
    if (!a->L || a->L > 32 || !a->H || !a->Nh || !a->Nkv || !a->D || !a->in_ch || a->out_ch != 64 || !a->P || !a->win || a->theta <= 0 || a->eps <= 0) {
        say(why, why_len, "%s is not an ACE-Step DiT AIGearbox reads", path);
        goto fail;
    }
    {
        const int64_t k = gguf_find_key(gd, "acestep.is_turbo");
        a->turbo = k >= 0 && gguf_get_val_bool(gd, k);
        if (gguf_find_key(gd, "acestep.encoder_hidden_size") >= 0 &&
            (geti(gd, "acestep.encoder_hidden_size") != 2048 || geti(gd, "acestep.encoder_intermediate_size") != 6144 ||
             geti(gd, "acestep.encoder_num_attention_heads") != 16 || geti(gd, "acestep.encoder_num_key_value_heads") != 8)) {
            say(why, why_len, "%s is an ACE-Step whose encoders AIGearbox does not read", path);
            goto fail;
        }
    }
    a->te = (q3cfg_t){geti(gt, "acestep-text-enc.embedding_length"), geti(gt, "acestep-text-enc.feed_forward_length"),
                      geti(gt, "acestep-text-enc.attention.head_count"), geti(gt, "acestep-text-enc.attention.head_count_kv"),
                      geti(gt, "acestep-text-enc.attention.key_length"), geti(gt, "acestep-text-enc.block_count"),
                      getf(gt, "acestep-text-enc.rope.freq_base"), getf(gt, "acestep-text-enc.attention.layer_norm_rms_epsilon")};
    if (a->te.H != 1024 || a->te.L < 1 || a->te.L > 28 || !a->te.D) { say(why, why_len, "%s is not ACE-Step's text encoder", a->te_path); goto fail; }
    a->ly = (q3cfg_t){2048, 6144, 16, 8, 128, 8, 1000000.0f, 1e-6f};
    {
        const int64_t tk = gguf_find_key(gt, "tokenizer.ggml.tokens"), mk = gguf_find_key(gt, "tokenizer.ggml.merges");
        if (tk < 0 || mk < 0) { say(why, why_len, "%s has no tokenizer", a->te_path); goto fail; }
        const size_t nt = gguf_get_arr_n(gt, tk), nm = gguf_get_arr_n(gt, mk);
        bpe_bytes(&a->bpe);
        hmap_init(&a->bpe.vocab, nt), hmap_init(&a->bpe.merges, nm);
        for (size_t i = 0; i < nt; i++) hmap_put(&a->bpe.vocab, gguf_get_arr_str(gt, tk, i), (int)i);
        for (size_t i = 0; i < nm; i++) hmap_put(&a->bpe.merges, gguf_get_arr_str(gt, mk, i), (int)i);
    }
    wset_t *w = &a->w;
    w->src = a->files;
    struct ggml_init_params cp = {ggml_tensor_overhead() * 2048, NULL, true};
    w->ctx = ggml_init(cp);
    char p[160], q[160], r[160];
    for (int i = 0; i < a->te.L; i++) {
        snprintf(p, sizeof(p), "layers.%d", i), q3_load(w, 1, &a->te_l[i], p);
        if (!q3_ok(&a->te_l[i])) { say(why, why_len, "%s's layer %d is incomplete", a->te_path, i); goto fail; }
    }
    a->te_norm = w_f32(w, 1, "norm.weight");
    {
        const int64_t ti = gguf_find_tensor(gt, "embed_tokens.weight");
        T *em = meta(&a->files[1], "embed_tokens.weight");
        if (ti < 0 || !em || !a->te_norm || em->ne[0] != a->te.H) { say(why, why_len, "%s has no token embeddings", a->te_path); goto fail; }
        a->embd_off = (int64_t)(gguf_get_data_offset(gt) + gguf_get_tensor_offset(gt, ti));
        a->embd_type = em->type, a->vocab = (int)em->ne[1];
    }
    for (int i = 0; i < a->ly.L; i++) {
        snprintf(p, sizeof(p), "encoder.lyric_encoder.layers.%d", i), q3_load(w, 0, &a->ly_l[i], p);
        if (!q3_ok(&a->ly_l[i])) { say(why, why_len, "ACE-Step's lyric encoder is incomplete"); goto fail; }
    }
    a->ly_embed_w = w_copy(w, 0, "encoder.lyric_encoder.embed_tokens.weight");
    a->ly_embed_b = w_f32(w, 0, "encoder.lyric_encoder.embed_tokens.bias");
    a->ly_norm = w_f32(w, 0, "encoder.lyric_encoder.norm.weight");
    a->text_proj = w_copy(w, 0, "encoder.text_projector.weight");
    const char *const TE[2] = {"decoder.time_embed", "decoder.time_embed_r"};
    temb_t *tt[2] = {&a->te_t, &a->te_r};
    for (int i = 0; i < 2; i++) {
#define TN(f) (snprintf(p, sizeof(p), "%s." f, TE[i]), p)
        tt[i]->l1w = w_copy(w, 0, TN("linear_1.weight")), tt[i]->l1b = w_f32(w, 0, TN("linear_1.bias"));
        tt[i]->l2w = w_copy(w, 0, TN("linear_2.weight")), tt[i]->l2b = w_f32(w, 0, TN("linear_2.bias"));
        tt[i]->pw = w_copy(w, 0, TN("time_proj.weight")), tt[i]->pb = w_f32(w, 0, TN("time_proj.bias"));
#undef TN
    }
    a->proj_in_w = w_shaped(w, W_PROJ_IN, 0, "decoder.proj_in.1.weight", GGML_TYPE_F32, 2, (int64_t)a->in_ch * a->P, a->H, 0);
    a->w.jobs[a->w.n - 1].a = a->in_ch * a->P, a->w.jobs[a->w.n - 1].b = a->in_ch, a->w.jobs[a->w.n - 1].c = a->H;
    a->proj_in_b = w_f32(w, 0, "decoder.proj_in.1.bias");
    a->cond_w = w_copy(w, 0, "decoder.condition_embedder.weight"), a->cond_b = w_f32(w, 0, "decoder.condition_embedder.bias");
    for (int i = 0; i < a->L; i++) {
        dlayer_t *ly = &a->dl[i];
#define DN(buf, f) (snprintf(buf, sizeof(buf), "decoder.layers.%d." f, i), buf)
        ly->sa_norm = w_f32(w, 0, DN(p, "self_attn_norm.weight"));
        ly->sa_qkv = w_fuse(w, 0, DN(p, "self_attn.q_proj.weight"), DN(q, "self_attn.k_proj.weight"), DN(r, "self_attn.v_proj.weight"));
        ly->sa_qn = w_f32(w, 0, DN(p, "self_attn.q_norm.weight")), ly->sa_kn = w_f32(w, 0, DN(q, "self_attn.k_norm.weight"));
        ly->sa_o = w_copy(w, 0, DN(p, "self_attn.o_proj.weight"));
        ly->ca_norm = w_f32(w, 0, DN(p, "cross_attn_norm.weight"));
        ly->ca_q = w_copy(w, 0, DN(p, "cross_attn.q_proj.weight"));
        ly->ca_kv = w_fuse(w, 0, DN(p, "cross_attn.k_proj.weight"), DN(q, "cross_attn.v_proj.weight"), NULL);
        ly->ca_qn = w_f32(w, 0, DN(p, "cross_attn.q_norm.weight")), ly->ca_kn = w_f32(w, 0, DN(q, "cross_attn.k_norm.weight"));
        ly->ca_o = w_copy(w, 0, DN(p, "cross_attn.o_proj.weight"));
        ly->mlp_norm = w_f32(w, 0, DN(p, "mlp_norm.weight"));
        ly->gate_up = w_fuse(w, 0, DN(p, "mlp.gate_proj.weight"), DN(q, "mlp.up_proj.weight"), NULL);
        ly->down = w_copy(w, 0, DN(p, "mlp.down_proj.weight"));
        ly->sst = w_f32(w, 0, DN(p, "scale_shift_table"));
#undef DN
        if (!ly->sa_norm || !ly->sa_qkv || !ly->sa_qn || !ly->sa_kn || !ly->sa_o || !ly->ca_norm || !ly->ca_q || !ly->ca_kv || !ly->ca_qn ||
            !ly->ca_kn || !ly->ca_o || !ly->mlp_norm || !ly->gate_up || !ly->down || !ly->sst) {
            say(why, why_len, "ACE-Step's DiT layer %d is incomplete (or its products of differing kinds)", i);
            goto fail;
        }
    }
    a->norm_out = w_f32(w, 0, "decoder.norm_out.weight"), a->out_sst = w_f32(w, 0, "decoder.scale_shift_table");
    a->proj_out_w = w_shaped(w, W_PROJ_OUT, 0, "decoder.proj_out.1.weight", GGML_TYPE_F32, 2, a->H, (int64_t)a->out_ch * a->P, 0);
    a->w.jobs[a->w.n - 1].a = a->H, a->w.jobs[a->w.n - 1].b = a->out_ch * a->P, a->w.jobs[a->w.n - 1].c = a->out_ch;
    a->proj_out_b = w_f32(w, 0, "decoder.proj_out.1.bias");
    static const int STRIDE[5] = {10, 6, 4, 4, 2}, IN[5] = {2048, 1024, 512, 256, 128}, OUT[5] = {1024, 512, 256, 128, 128}, DIL[3] = {1, 3, 9};
    a->vc1w = w_shaped(w, W_WN, 2, "decoder.conv1.weight_v", GGML_TYPE_F16, 3, 7, 64, 2048);
    a->vc1b = w_f32(w, 2, "decoder.conv1.bias");
    for (int i = 0; i < 5; i++) {
        vblock_t *b = &a->vb[i];
        b->in_ch = IN[i], b->out_ch = OUT[i], b->stride = STRIDE[i], b->kernel = 2 * STRIDE[i];
#define VN(f) (snprintf(p, sizeof(p), "decoder.block.%d." f, i), p)
        b->sa = w_shaped(w, W_SNAKE, 2, VN("snake1.alpha"), GGML_TYPE_F32, 2, 1, IN[i], 0);
        b->sb = w_shaped(w, W_SNAKE_INV, 2, VN("snake1.beta"), GGML_TYPE_F32, 2, 1, IN[i], 0);
        b->ctw = w_shaped(w, W_WN_CT, 2, VN("conv_t1.weight_v"), GGML_TYPE_F16, 2, IN[i], (int64_t)b->kernel * OUT[i], 0);
        b->ctb = w_f32(w, 2, VN("conv_t1.bias"));
#undef VN
        for (int u = 0; u < 3; u++) {
            vres_t *ru = &b->ru[u];
            ru->dil = DIL[u];
            const int Cn = OUT[i];
#define RN(f) (snprintf(p, sizeof(p), "decoder.block.%d.res_unit%d." f, i, u + 1), p)
            ru->s1a = w_shaped(w, W_SNAKE, 2, RN("snake1.alpha"), GGML_TYPE_F32, 2, 1, Cn, 0);
            ru->s1b = w_shaped(w, W_SNAKE_INV, 2, RN("snake1.beta"), GGML_TYPE_F32, 2, 1, Cn, 0);
            ru->c1w = w_shaped(w, W_WN, 2, RN("conv1.weight_v"), GGML_TYPE_F16, 3, 7, Cn, Cn);
            ru->c1b = w_f32(w, 2, RN("conv1.bias"));
            ru->s2a = w_shaped(w, W_SNAKE, 2, RN("snake2.alpha"), GGML_TYPE_F32, 2, 1, Cn, 0);
            ru->s2b = w_shaped(w, W_SNAKE_INV, 2, RN("snake2.beta"), GGML_TYPE_F32, 2, 1, Cn, 0);
            ru->c2w = w_shaped(w, W_WN, 2, RN("conv2.weight_v"), GGML_TYPE_F16, 3, 1, Cn, Cn);
            ru->c2b = w_f32(w, 2, RN("conv2.bias"));
#undef RN
        }
    }
    a->vsa = w_shaped(w, W_SNAKE, 2, "decoder.snake1.alpha", GGML_TYPE_F32, 2, 1, 128, 0);
    a->vsb = w_shaped(w, W_SNAKE_INV, 2, "decoder.snake1.beta", GGML_TYPE_F32, 2, 1, 128, 0);
    a->vc2w = w_shaped(w, W_WN, 2, "decoder.conv2.weight_v", GGML_TYPE_F16, 3, 7, 128, 2);
    if (!a->ly_embed_w || !a->ly_embed_b || !a->ly_norm || !a->text_proj || !a->proj_in_b || !a->cond_w || !a->cond_b || !a->norm_out ||
        !a->out_sst || !a->proj_out_b || !a->vc1b) {
        say(why, why_len, "ACE-Step's files are incomplete");
        goto fail;
    }
    if (wset_load(w, a->card, why, why_len) != 0) goto fail;
    {
        size_t nb;
        a->silence = src_read(&a->files[0], "silence_latent", &nb);
        if (!a->silence || nb != sizeof(float) * (size_t)AS_MAX_T * 64) { say(why, why_len, "%s has no silence latent of 15000 frames", path); goto fail; }
        const T *nm = meta(&a->files[0], "null_condition_emb");
        void *nb_raw = nm ? src_read(&a->files[0], "null_condition_emb", &nb) : NULL;
        if (!nb_raw || ggml_nelements(nm) != 2048) { free(nb_raw); say(why, why_len, "%s has no null condition of 2048", path); goto fail; }
        a->null_cond = malloc(sizeof(float) * 2048);
        for (int i = 0; i < 2048; i++) a->null_cond[i] = tof(nb_raw, nm->type, (size_t)i);
        free(nb_raw);
    }
    ggml_backend_t backends[2] = {a->card, a->cpu};
    a->sched = ggml_backend_sched_new(backends, NULL, 2, AS_NODES, false, true);
    if (timbre_once(a, why, why_len) != 0) goto fail;
    return a;
fail:
    as_close(a);
    return NULL;
}

static void as_close(void *p) {
    acestep_t *a = p;
    if (!a) return;
    if (a->sched) ggml_backend_sched_free(a->sched);
    wset_free(&a->w), wset_free(&a->pw);
    for (int i = 0; i < 3; i++) src_close(&a->files[i]);
    hmap_free(&a->bpe.vocab), hmap_free(&a->bpe.merges);
    if (a->card) ggml_backend_free(a->card);
    if (a->cpu) ggml_backend_free(a->cpu);
    free(a->silence), free(a->null_cond);
    free(a);
}

static int npy_take(const char *env, float *x, size_t n) {
    const char *path = getenv(env);
    if (!path) return 0;
    FILE *f = fopen(path, "rb");
    unsigned char h[10];
    if (!f || fread(h, 1, 10, f) != 10) { if (f) fclose(f); return -1; }
    fseek(f, 10 + (long)(h[8] | h[9] << 8), SEEK_SET);
    const size_t got = fread(x, sizeof(float), n, f);
    fclose(f);
    fprintf(stderr, "AG_COMPOSE proof: %s taken from %s (%zu of %zu values)\n", env, path, got, n);
    return got == n ? 1 : -1;
}

static void dump(const char *dir, const char *name, const float *x, int64_t r, int64_t c) {
    const int64_t shape[2] = {r, c};
    ag_paint_dump(dir, name, x, shape, 2);
}
static void dump_ids(const char *dir, const char *name, const ids_t *d) {
    if (!dir) return;
    float *f = malloc(sizeof(float) * (size_t)d->n);
    for (int i = 0; i < d->n; i++) f[i] = (float)d->v[i];
    dump(dir, name, f, 1, d->n);
    free(f);
}

static int as_join(acestep_t *a, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    const int nf = ask->audio_frames;
    if (ask->gaps < 1 || ask->gaps > AG_COMPOSE_PIECES - 1) { say(why, why_len, "a join has 1 to %d stretches", AG_COMPOSE_PIECES - 1); return -1; }
    float *now = malloc(sizeof(float) * 2 * (size_t)nf);
    if (!now) { say(why, why_len, "no memory for the pieces"); return -1; }
    memcpy(now, ask->audio, sizeof(float) * 2 * (size_t)nf);
    for (int g = 0; g < ask->gaps; g++) {
        ag_compose_ask one = *ask;
        one.audio = now, one.audio_mode = AG_COMPOSE_REDO, one.gaps = 0, one.dump = g ? NULL : ask->dump;
        one.from = (floorf(ask->gap_from[g] * (float)AS_FPS) + 0.2f) / (float)AS_FPS, one.to = (ceilf(ask->gap_to[g] * (float)AS_FPS) + 0.2f) / (float)AS_FPS;
        ag_composed made;
        if (as_piece(a, caption, &one, &made, why, why_len) != 0) { free(now); return -1; }
        for (int i = 0; i < nf && i < made.n; i++) now[(size_t)i * 2] = made.pcm[i], now[(size_t)i * 2 + 1] = made.pcm[(size_t)made.n + i];
        free(made.pcm);
    }
    out->pcm = malloc(sizeof(float) * 2 * (size_t)nf), out->n = nf, out->rate = AS_RATE, out->round = 0;
    if (!out->pcm) { free(now); say(why, why_len, "no memory for the tune"); return -1; }
    for (int i = 0; i < nf; i++) out->pcm[i] = now[(size_t)i * 2], out->pcm[(size_t)nf + i] = now[(size_t)i * 2 + 1];
    free(now);
    return 0;
}

static int as_compose(void *p, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    acestep_t *a = p;
    const double t0 = now_ms();
    if (ask->audio && ask->audio_mode == AG_COMPOSE_JOIN) return as_join(a, caption, ask, out, why, why_len);
    if (ask->audio) return as_piece(a, caption, ask, out, why, why_len);
    float seconds = ask->seconds > 0 ? ask->seconds : 30.0f;
    int Tl = (int)(seconds * AS_FPS);
    Tl = (Tl + a->P - 1) / a->P * a->P;
    if (Tl < a->P || Tl > AS_MAX_T) { say(why, why_len, "a tune is 1 to 600 seconds long"); return -1; }
    const int S = Tl / a->P, Oc = a->out_ch, ctx_ch = a->in_ch - Oc;
    char metas[512];
    snprintf(metas, sizeof(metas), "- bpm: %s\n- timesignature: %s\n- keyscale: %s\n- duration: %d seconds\n", "N/A", "", "", (int)seconds);
    const char *lyrics = ask->lyrics ? ask->lyrics : "";
    const size_t tl = strlen(caption) + strlen(metas) + 256, ll = strlen(lyrics) + 64;
    char *text = malloc(tl), *lyr = malloc(ll);
    snprintf(text, tl, "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n%s\n\n# Metas\n%s<|endoftext|>\n", caption, metas);
    snprintf(lyr, ll, "# Languages\nunknown\n\n# Lyric\n%s<|endoftext|>", lyrics);
    ids_t ti = {0}, li = {0};
    bpe_encode(&a->bpe, text, &ti), bpe_encode(&a->bpe, lyr, &li);
    free(text), free(lyr);
    const int St = ti.n, Sl = li.n, eS = Sl + 1 + St, H = a->ly.H, Ht = a->te.H;
    float *th = malloc(sizeof(float) * (size_t)Ht * St), *le = malloc(sizeof(float) * (size_t)Ht * Sl);
    float *enc = malloc(sizeof(float) * (size_t)H * eS), *noise = malloc(sizeof(float) * (size_t)Oc * Tl);
    float *xt = NULL, *vt = NULL, *in = NULL, *audio = NULL, *enc_null = NULL, *vc = NULL, *vu = NULL;
    int32_t *pos_h = NULL;
    ggml_fp16_t *msw = NULL, *mfull = NULL, *mca = NULL;
    dit_graph_t d = {0};
    apg_t apg = {0};
    int rc = -1;
    float style_timbre[2048];
    const float *timbre = a->timbre;
    if (ask->style && ask->style_frames > 0) {
        float *cut = style_cut(ask->style, ask->style_frames, (uint64_t)ask->seed);
        if (cut && piece_load(a, why, why_len) != 0) { free(cut); goto done; }
        if (cut) {
            const int max_T = 30 * AS_FPS + 64;
            float *lat = malloc(sizeof(float) * 64 * (size_t)max_T);
            const int T_ref = lat ? venc_encode(a, cut, 30 * AS_RATE, lat, max_T, INT32_MAX, INT32_MAX, why, why_len) : -1;
            free(cut);
            const int ok = T_ref > 0 && timbre_encode(a, lat, T_ref, 1, style_timbre, why, why_len) == 0;
            free(lat);
            if (!ok) { if (T_ref == 0) say(why, why_len, "the example of the sound could not be read"); goto done; }
            timbre = style_timbre;
            dump(ask->dump, "style_timbre", style_timbre, 1, H);
        }
    }
    if (text_encode(a, ti.v, St, th, why, why_len) != 0 || embed_rows(a, li.v, Sl, le, why, why_len) != 0 ||
        condition_encode(a, th, St, le, Sl, timbre, enc, why, why_len) != 0)
        goto done;
    if (npy_take("AG_COMPOSE_ENC", enc, (size_t)H * eS) < 0) { say(why, why_len, "AG_COMPOSE_ENC is not this tune's condition"); goto done; }
    dump_ids(ask->dump, "text_ids", &ti), dump_ids(ask->dump, "lyric_ids", &li);
    dump(ask->dump, "text_hidden", th, St, Ht), dump(ask->dump, "lyric_embed", le, Sl, Ht), dump(ask->dump, "enc_hidden", enc, eS, H);
    const double t_words = now_ms();
    philox_randn(ask->seed, noise, Oc * Tl);
    const int steps = a->turbo ? AS_STEPS : AS_BASE_STEPS;
    const float shift = a->turbo ? 1.0f : AS_BASE_SHIFT, guide = a->turbo ? 1.0f : AS_BASE_GUIDANCE;
    float sched[AS_BASE_STEPS];
    for (int i = 0; i < steps; i++) {
        const float t = 1.0f - (float)i / (float)steps;
        sched[i] = shift * t / (1.0f + (shift - 1.0f) * t);
    }
    if (guide > 1.0f) {
        enc_null = malloc(sizeof(float) * (size_t)H * eS);
        for (int i = 0; i < eS; i++) memcpy(enc_null + (size_t)i * H, a->null_cond, sizeof(float) * (size_t)H);
        vc = malloc(sizeof(float) * (size_t)Oc * Tl), vu = malloc(sizeof(float) * (size_t)Oc * Tl);
        apg.avg = malloc(sizeof(double) * (size_t)Oc * Tl), apg.d = malloc(sizeof(double) * (size_t)Oc * Tl);
    }
    dump(ask->dump, "noise", noise, Tl, Oc), dump(ask->dump, "schedule", sched, 1, steps);
    xt = malloc(sizeof(float) * (size_t)Oc * Tl), vt = malloc(sizeof(float) * (size_t)Oc * Tl);
    in = malloc(sizeof(float) * (size_t)a->in_ch * Tl);
    memcpy(xt, noise, sizeof(float) * (size_t)Oc * Tl);
    for (int t = 0; t < Tl; t++) {
        memcpy(in + (size_t)t * a->in_ch, a->silence + (size_t)t * Oc, sizeof(float) * (size_t)Oc);
        for (int ch = 0; ch < Oc; ch++) in[(size_t)t * a->in_ch + Oc + ch] = 1.0f;
    }
    d.T_len = Tl, d.S = S, d.enc_S = eS;
    g_probe = ask->dump && getenv("AG_COMPOSE_PROBE");
    dit_build(a, &d);
    {
        T *const ins[] = {d.input, d.enc, d.t, d.tr, d.pos, d.mask_sw, d.mask_full, d.mask_ca};
        inputs_on_card(a, ins, 8);
    }
    if (!ggml_backend_sched_alloc_graph(a->sched, d.gf)) { say(why, why_len, "the card has no room for a %.0f-second tune's graph", seconds); goto done; }
    if (getenv("AG_COMPOSE_TIMES"))
        fprintf(stderr, "AG_COMPOSE_TIMES the DiT's graph: %d nodes, %d splits, %d copies\n", ggml_graph_n_nodes(d.gf), ggml_backend_sched_get_n_splits(a->sched),
                ggml_backend_sched_get_n_copies(a->sched));
    pos_h = malloc(sizeof(int32_t) * (size_t)S);
    for (int i = 0; i < S; i++) pos_h[i] = i;
    msw = mask_make(S, 0, a->win);
    mfull = calloc((size_t)S * S, sizeof(ggml_fp16_t)), mca = calloc((size_t)eS * S, sizeof(ggml_fp16_t));
    for (int s = 0; s < steps; s++) {
        const float tc = sched[s];
        for (int t = 0; t < Tl; t++) memcpy(in + (size_t)t * a->in_ch + ctx_ch, xt + (size_t)t * Oc, sizeof(float) * (size_t)Oc);
        if (dit_once(a, &d, pos_h, msw, mfull, mca, enc, in, tc, guide > 1.0f ? vc : vt) != 0) { say(why, why_len, "the DiT failed on the card"); goto done; }
        for (int k = 0; g_probe && s == 0 && PROBES[k]; k++) {
            T *t = ggml_graph_get_tensor(d.gf, PROBES[k]);
            if (!t) continue;
            const size_t n = (size_t)t->ne[0] * (size_t)t->ne[1];
            float *b = malloc(sizeof(float) * n);
            ggml_backend_tensor_get(t, b, 0, sizeof(float) * n);
            dump(ask->dump, PROBES[k], b, t->ne[1], t->ne[0]);
            free(b);
        }
        char nm[40];
        if (guide > 1.0f) {
            if (dit_once(a, &d, pos_h, msw, mfull, mca, enc_null, in, tc, vu) != 0) { say(why, why_len, "the DiT failed on the card"); goto done; }
            apg_apply(&apg, vc, vu, guide, vt, Oc, Tl);
            if (ask->dump) {
                snprintf(nm, sizeof(nm), "step%d_vt_cond", s), dump(ask->dump, nm, vc, Tl, Oc);
                snprintf(nm, sizeof(nm), "step%d_vt_uncond", s), dump(ask->dump, nm, vu, Tl, Oc);
            }
        }
        if (ask->dump) snprintf(nm, sizeof(nm), "step%d_vt", s), dump(ask->dump, nm, vt, Tl, Oc);
        if (s == steps - 1)
            for (int i = 0; i < Oc * Tl; i++) xt[i] = xt[i] - vt[i] * tc;
        else {
            const float dt = tc - sched[s + 1];
            for (int i = 0; i < Oc * Tl; i++) xt[i] -= vt[i] * dt;
        }
    }
    ggml_backend_sched_reset(a->sched);
    ggml_free(d.c), d.c = NULL;
    if (npy_take("AG_COMPOSE_LATENT", xt, (size_t)Oc * Tl) < 0) { say(why, why_len, "AG_COMPOSE_LATENT is not this tune's latent"); goto done; }
    dump(ask->dump, "latent", xt, Tl, Oc);
    const double t_dit = now_ms();
    const int max_n = Tl * 1920;
    audio = malloc(sizeof(float) * 2 * (size_t)max_n);
    const int n = vae_decode(a, xt, Tl, audio, max_n, why, why_len);
    if (n < 0) goto done;
    dump(ask->dump, "audio", audio, 2, n);
    float peak = 0;
    for (int i = 0; i < 2 * n; i++) { const float v = audio[i] < 0 ? -audio[i] : audio[i]; if (v > peak) peak = v; }
    if (peak > 1e-6f) {
        const float gain = powf(10.0f, -1.0f / 20.0f) / peak;
        for (int i = 0; i < 2 * n; i++) audio[i] *= gain;
    }
    out->pcm = audio, out->n = n, out->rate = AS_RATE, audio = NULL;
    if (getenv("AG_COMPOSE_TIMES"))
        fprintf(stderr, "AG_COMPOSE_TIMES %.0f ms: the words %.0f, 8 steps %.0f, the VAE %.0f (%.0f s, %d caption and %d lyric tokens)\n",
                now_ms() - t0, t_words - t0, t_dit - t_words, now_ms() - t_dit, seconds, St, Sl);
    rc = 0;
done:
    if (d.c) ggml_backend_sched_reset(a->sched), ggml_free(d.c);
    free(ti.v), free(li.v), free(th), free(le), free(enc), free(noise), free(xt), free(vt), free(in), free(audio);
    free(pos_h), free(msw), free(mfull), free(mca);
    free(enc_null), free(vc), free(vu), free(apg.avg), free(apg.d);
    return rc;
}

static const char *const AS_COMPANIONS[] = {"Serveurperso/ACE-Step-1.5-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf",
                                            "Serveurperso/ACE-Step-1.5-GGUF/vae-BF16.gguf", NULL};

const ag_compose_family ag_compose_acestep = {"acestep", is_acestep, as_open, as_compose, as_card_bytes, as_close, AS_COMPANIONS};
