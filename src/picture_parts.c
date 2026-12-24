#define _GNU_SOURCE
#include "picture_parts.h"

#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "aigearbox/loader.h"
#include "aigearbox/picture.h"
#include "card_ram.h"
#include "ggml-alloc.h"

#define PP_NODES 32768

void pp_say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

double pp_now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

pp_C *pp_g_begin(size_t nodes) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), NULL, true};
    return ggml_init(ip);
}

void pp_graph_note(ggml_backend_sched_t sched, const char *what) {
    if (!getenv("AG_PAINT_TIMES")) return;
    ggml_backend_t card = ggml_backend_sched_get_backend(sched, 0);
    fprintf(stderr, "AG_PAINT_TIMES graphs' buffer on the card after %s: %.1f MB\n", what, ggml_backend_sched_get_buffer_size(sched, card) / 1e6);
}

typedef struct { double ms[GGML_OP_COUNT + 1]; int n[GGML_OP_COUNT + 1]; double last; } prof_t;
static prof_t prof;
static bool prof_cb(struct ggml_tensor *t, bool ask, void *ud) {
    ggml_backend_t card = ud;
    if (ask) return true;
    ggml_backend_synchronize(card);
    const double now = pp_now_ms();
    const int k = t->op == GGML_OP_UNARY ? GGML_OP_COUNT : (int)t->op;
    prof.ms[k] += now - prof.last, prof.n[k]++, prof.last = now;
    return true;
}

int pp_prof_on(ggml_backend_sched_t sched, ggml_backend_t card) {
    if (!getenv("AG_PAINT_PROFILE")) return 0;
    memset(&prof, 0, sizeof(prof));
    ggml_backend_sched_set_eval_callback(sched, prof_cb, card);
    return 1;
}

void pp_prof_mark(ggml_backend_t card) { ggml_backend_synchronize(card), prof.last = pp_now_ms(); }

void pp_prof_done(ggml_backend_sched_t sched) {
    double all = 0;
    for (int k = 0; k <= GGML_OP_COUNT; k++) all += prof.ms[k];
    for (int r = 0; r < 12; r++) {
        int best = -1;
        for (int k = 0; k <= GGML_OP_COUNT; k++)
            if (prof.n[k] && (best < 0 || prof.ms[k] > prof.ms[best])) best = k;
        if (best < 0) break;
        fprintf(stderr, "AG_PAINT_PROFILE %-18s %8.1f ms %5.1f%% (%d)\n", best == GGML_OP_COUNT ? "UNARY" : ggml_op_name((enum ggml_op)best), prof.ms[best],
                100 * prof.ms[best] / all, prof.n[best]);
        prof.n[best] = 0;
    }
    ggml_backend_sched_set_eval_callback(sched, NULL, NULL);
}

void pp_gfile_free(pp_gfile *f) {
    if (f->buf) ggml_backend_buffer_free(f->buf);
    if (f->ctx) ggml_free(f->ctx);
    if (f->meta) ggml_free(f->meta);
    if (f->g) gguf_free(f->g);
    memset(f, 0, sizeof(*f));
}

int pp_gfile_open(pp_gfile *f, const char *path, ggml_backend_t card, const char *keep_off, pp_gwide wide, pp_gfix fix, char *why,
                  size_t why_len) {
    memset(f, 0, sizeof(*f));
    struct gguf_init_params ip = {true, &f->meta};
    f->g = gguf_init_from_file(path, ip);
    if (!f->g) { pp_say(why, why_len, "%s is not a GGUF file", path); return -1; }
    const int64_t n = gguf_get_n_tensors(f->g);
    struct ggml_init_params cp = {ggml_tensor_overhead() * (size_t)(n + 8), NULL, true};
    f->ctx = ggml_init(cp);
    for (int64_t i = 0; i < n; i++) {
        const char *name = gguf_get_tensor_name(f->g, i);
        if (keep_off && !strcmp(name, keep_off)) continue;
        pp_T *m = ggml_get_tensor(f->meta, name);
        pp_T *t = wide && (m->type == GGML_TYPE_BF16 || m->type == GGML_TYPE_F16) && wide(name, m)
                      ? ggml_new_tensor(f->ctx, GGML_TYPE_F32, ggml_n_dims(m), m->ne)
                      : ggml_dup_tensor(f->ctx, m);
        ggml_set_name(t, name);
    }
    f->buf = ag_alloc_weights(f->ctx, card);
    if (!f->buf) { pp_say(why, why_len, "the card has no room for %s", path); return -1; }
    ggml_backend_buffer_set_usage(f->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { pp_say(why, why_len, "%s could not be read", path); return -1; }
    const size_t base = gguf_get_data_offset(f->g);
    size_t cap = 0, wcap = 0;
    char *b = NULL;
    float *wb = NULL;
    for (int64_t i = 0; i < n; i++) {
        const char *name = gguf_get_tensor_name(f->g, i);
        pp_T *t = ggml_get_tensor(f->ctx, name);
        if (!t) continue;
        pp_T *m = ggml_get_tensor(f->meta, name);
        const size_t nb = ggml_nbytes(m);
        if (nb > cap) { free(b); cap = nb; b = malloc(cap); }
        if (!b || pread(fd, b, nb, (off_t)(base + gguf_get_tensor_offset(f->g, i))) != (ssize_t)nb) {
            free(b), free(wb), close(fd);
            pp_say(why, why_len, "%s is cut short", path);
            return -1;
        }
        char *data = b;
        if (t->type != m->type) {
            const int64_t ne = ggml_nelements(m);
            if ((size_t)ne > wcap) { free(wb); wcap = (size_t)ne; wb = malloc(sizeof(float) * wcap); }
            ggml_get_type_traits(m->type)->to_float(b, wb, ne);
            data = (char *)wb;
        }
        if (fix) fix(name, t, data);
        ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    }
    free(b), free(wb), close(fd);
    return 0;
}

void pp_philox_randn(uint64_t seed, uint32_t offset, float *out, uint32_t n) {
    static const uint32_t M0 = 0xD2511F53, M1 = 0xCD9E8D57, W0 = 0x9E3779B9, W1 = 0xBB67AE85;
    const float two32_inv = 2.3283064e-10f, two32_inv_2pi = 2.3283064e-10f * 6.2831855f;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t c0 = offset, c1 = 0, c2 = i, c3 = 0, k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
        for (int r = 0; r < 10; r++) {
            const uint64_t v1 = (uint64_t)c0 * M0, v2 = (uint64_t)c2 * M1;
            c0 = (uint32_t)(v2 >> 32) ^ c1 ^ k0;
            c1 = (uint32_t)v2;
            c2 = (uint32_t)(v1 >> 32) ^ c3 ^ k1;
            c3 = (uint32_t)v1;
            if (r < 9) k0 += W0, k1 += W1;
        }
        const float u = (float)c0 * two32_inv + two32_inv / 2, v = (float)c1 * two32_inv_2pi + two32_inv_2pi / 2;
        out[i] = sqrtf(-2.0f * logf(u)) * sinf(v);
    }
}

static int is_word(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }

int pp_parse_attention(const char *s, pp_seg **out) {
    int n = 0, cap = 16, *round = malloc(sizeof(int) * (strlen(s) + 1)), *square = malloc(sizeof(int) * (strlen(s) + 1)), nr = 0, ns = 0;
    pp_seg *res = malloc(sizeof(pp_seg) * (size_t)cap);
#define PUSH(t, len, wt) do { if (n == cap) cap *= 2, res = realloc(res, sizeof(pp_seg) * (size_t)cap); res[n].text = strndup((t), (len)); res[n].w = (wt); n++; } while (0)
    const size_t L = strlen(s);
    size_t i = 0;
    while (i < L) {
        const char ch = s[i];
        if (ch == '\\') {
            const char nx = i + 1 < L ? s[i + 1] : 0;
            if (nx == '(') { PUSH("(", 1, 1.0f); i += 2; }
            else if (nx == ')' || nx == '[' || nx == ']' || nx == '\\') { PUSH(s + i, 2, 1.0f); i += 2; }
            else { PUSH(s + i, 1, 1.0f); i += 1; }
        } else if (ch == '(') { round[nr++] = n; i++; }
        else if (ch == '[') { square[ns++] = n; i++; }
        else if (ch == ')') {
            if (nr) { for (int q = round[--nr]; q < n; q++) res[q].w *= 1.1f; } else PUSH(")", 1, 1.0f);
            i++;
        } else if (ch == ']') {
            if (ns) { for (int q = square[--ns]; q < n; q++) res[q].w *= 1 / 1.1f; } else PUSH("]", 1, 1.0f);
            i++;
        } else if (ch == ':') {
            size_t e = i + 1;
            if (e < L && (s[e] == '+' || s[e] == '-')) e++;
            while (e < L && ((s[e] >= '0' && s[e] <= '9') || s[e] == '.')) e++;
            char num[64] = "";
            int ok = e < L && s[e] == ')' && e > i + 1 && e - (i + 1) < sizeof(num);
            float wv = 1.0f;
            if (ok) {
                memcpy(num, s + i + 1, e - (i + 1));
                char *end2 = NULL;
                wv = strtof(num, &end2);
                ok = end2 == num + strlen(num) && isfinite(wv);
            }
            if (ok) {
                if (nr) { for (int q = round[--nr]; q < n; q++) res[q].w *= wv; }
                i = e + 1;
            } else { PUSH(":", 1, 1.0f); i++; }
        } else if (ch == 'B' && (i == 0 || !is_word((unsigned char)s[i - 1])) && !strncmp(s + i, "BREAK", 5) && (i + 5 >= L || !is_word((unsigned char)s[i + 5]))) {
            PUSH("BREAK", 5, -1.0f);
            i += 5;
        } else {
            size_t e = i + 1;
            while (e < L && e - i < 1024 && !strchr("\\()[]:", s[e]) &&
                   !(s[e] == 'B' && !is_word((unsigned char)s[e - 1]) && !strncmp(s + e, "BREAK", 5) && (e + 5 >= L || !is_word((unsigned char)s[e + 5]))))
                e++;
            PUSH(s + i, e - i, 1.0f);
            i = e;
        }
    }
    for (int q = 0; q < nr; q++) for (int r = round[q]; r < n; r++) res[r].w *= 1.1f;
    for (int q = 0; q < ns; q++) for (int r = square[q]; r < n; r++) res[r].w *= 1 / 1.1f;
    if (!n) PUSH("", 0, 1.0f);
    for (int q = 0; q + 1 < n;) {
        if (res[q].w == res[q + 1].w) {
            char *j = malloc(strlen(res[q].text) + strlen(res[q + 1].text) + 1);
            strcpy(j, res[q].text), strcat(j, res[q + 1].text);
            free(res[q].text), free(res[q + 1].text);
            res[q].text = j;
            memmove(res + q + 1, res + q + 2, sizeof(pp_seg) * (size_t)(n - q - 2));
            n--;
        } else q++;
    }
#undef PUSH
    free(round), free(square);
    *out = res;
    return n;
}

static int geti(struct gguf_context *g, const char *key, int dflt) {
    const int64_t k = gguf_find_key(g, key);
    return k >= 0 ? (int)gguf_get_val_u32(g, k) : dflt;
}
static float getf(struct gguf_context *g, const char *key, float dflt) {
    const int64_t k = gguf_find_key(g, key);
    return k >= 0 ? gguf_get_val_f32(g, k) : dflt;
}

static pp_T *QW(pp_qwen3 *q, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static pp_T *QW(pp_qwen3 *q, const char *fmt, ...) {
    char n[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(n, sizeof(n), fmt, ap);
    va_end(ap);
    return ggml_get_tensor(q->te.ctx, n);
}

int pp_qwen3_open(pp_qwen3 *q, const char *path, ggml_backend_t card, char *why, size_t why_len) {
    memset(q, 0, sizeof(*q));
    if (strlen(path) >= sizeof(q->path)) { pp_say(why, why_len, "the text encoder's path is too long"); return -1; }
    strcpy(q->path, path);
    if (pp_gfile_open(&q->te, path, card, "token_embd.weight", NULL, NULL, why, why_len) != 0) return -1;
    struct gguf_context *g = q->te.g;
    q->layers = geti(g, "qwen3.block_count", 0), q->embd = geti(g, "qwen3.embedding_length", 0);
    q->heads = geti(g, "qwen3.attention.head_count", 0), q->kv = geti(g, "qwen3.attention.head_count_kv", 0);
    q->hd = geti(g, "qwen3.attention.key_length", 128);
    q->eps = getf(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f), q->base = getf(g, "qwen3.rope.freq_base", 1e6f);
    const int64_t ti = gguf_find_tensor(g, "token_embd.weight");
    pp_T *te = ggml_get_tensor(q->te.meta, "token_embd.weight");
    if (!q->layers || !q->embd || ti < 0 || !te) { pp_say(why, why_len, "%s is not a Qwen3 text encoder", path); return -1; }
    q->tok_embd_off = (int64_t)(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti));
    q->tok_embd_type = te->type, q->vocab = (int)te->ne[1];
    q->tm = calloc(1, sizeof(*q->tm));
    q->tm->gguf = g;
    return ag_vocab_load(q->tm, why, why_len);
}

void pp_qwen3_close(pp_qwen3 *q) {
    if (q->tm) { ag_vocab_free(q->tm->vocab); free(q->tm); }
    pp_gfile_free(&q->te);
    memset(q, 0, sizeof(*q));
}

static int embed_rows(pp_qwen3 *q, const int32_t *ids, int n, float *out, char *why, size_t why_len) {
    const size_t row = ggml_row_size(q->tok_embd_type, q->embd);
    const struct ggml_type_traits *tt = ggml_get_type_traits(q->tok_embd_type);
    char *b = malloc(row);
    const int fd = open(q->path, O_RDONLY);
    if (fd < 0 || !b) { free(b); if (fd >= 0) close(fd); pp_say(why, why_len, "%s could not be read", q->path); return -1; }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= q->vocab || pread(fd, b, row, (off_t)(q->tok_embd_off + (int64_t)ids[i] * (int64_t)row)) != (ssize_t)row) {
            free(b), close(fd);
            pp_say(why, why_len, "a token's embedding could not be read");
            return -1;
        }
        if (q->tok_embd_type == GGML_TYPE_F32) memcpy(out + (size_t)i * q->embd, b, row);
        else tt->to_float(b, out + (size_t)i * q->embd, q->embd);
    }
    free(b), close(fd);
    return 0;
}

static pp_T *rms(pp_C *c, pp_T *x, pp_T *w, float eps) { return ggml_mul(c, ggml_rms_norm(c, x, eps), w); }

int pp_qwen3_encode(pp_qwen3 *q, ggml_backend_sched_t sched, const char *prompt, const char *head, const char *tail, int min_len, int pad_id,
                    const int *layers, int n_layers, int flash, const char *dump, float **out, int *n_out, char *why, size_t why_len) {
    int last = 0;
    for (int i = 0; i < n_layers; i++) {
        if (layers[i] < 1 || layers[i] > q->layers) { pp_say(why, why_len, "%s has no block %d to read", q->path, layers[i]); return -1; }
        if (layers[i] > last) last = layers[i];
    }
    pp_seg *segs = NULL;
    const int ns = pp_parse_attention(prompt, &segs);
    const int cap = (int)(strlen(prompt) + strlen(head) + strlen(tail)) + 16 * (ns + 2) + (min_len > 0 ? min_len : 0);
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    float *wts = malloc(sizeof(float) * (size_t)cap);
    int n = 0, all_one = 1;
    for (int k = -1; k <= ns; k++) {
        const char *t = k < 0 ? head : k == ns ? tail : segs[k].text;
        const float w = k < 0 || k == ns ? 1.0f : segs[k].w;
        if (!*t) continue;
        const int m = ag_tokenize(q->tm, t, strlen(t), 1, ids + n, cap - n, why, why_len);
        if (m < 0) { n = -1; break; }
        for (int i = 0; i < m; i++) wts[n + i] = w;
        if (m && w != 1.0f) all_one = 0;
        n += m;
    }
    for (int k = 0; k < ns; k++) free(segs[k].text);
    free(segs);
    if (n <= 0) { free(ids), free(wts); if (n == 0) pp_say(why, why_len, "the prompt made no tokens"); return -1; }
    const int real = n;
    for (; n < min_len; n++) ids[n] = pad_id, wts[n] = 1.0f;
    if (dump) {
        float *f = malloc(sizeof(float) * (size_t)n);
        for (int i = 0; i < n; i++) f[i] = (float)ids[i];
        const int64_t sh[1] = {n};
        ag_paint_dump(dump, "input_ids", f, sh, 1);
        free(f);
    }
    float *emb = malloc(sizeof(float) * (size_t)n * q->embd);
    if (embed_rows(q, ids, n, emb, why, why_len) != 0) { free(ids), free(emb), free(wts); return -1; }
    pp_C *c = pp_g_begin(PP_NODES);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, PP_NODES, false);
    pp_T *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, q->embd, n), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    pp_T *mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, n);
    ggml_set_input(x), ggml_set_input(pos), ggml_set_input(mask);
    pp_T *h = x, *res = NULL, *mask16 = flash ? ggml_cast(c, mask, GGML_TYPE_F16) : NULL;
    const float kq_scale = 1.0f / sqrtf((float)q->hd);
    for (int il = 0; il < last; il++) {
        pp_T *cur = rms(c, h, QW(q, "blk.%d.attn_norm.weight", il), q->eps);
        pp_T *qq = ggml_reshape_3d(c, ggml_mul_mat(c, QW(q, "blk.%d.attn_q.weight", il), cur), q->hd, q->heads, n);
        pp_T *k = ggml_reshape_3d(c, ggml_mul_mat(c, QW(q, "blk.%d.attn_k.weight", il), cur), q->hd, q->kv, n);
        pp_T *v = ggml_reshape_3d(c, ggml_mul_mat(c, QW(q, "blk.%d.attn_v.weight", il), cur), q->hd, q->kv, n);
        qq = rms(c, qq, QW(q, "blk.%d.attn_q_norm.weight", il), q->eps);
        k = rms(c, k, QW(q, "blk.%d.attn_k_norm.weight", il), q->eps);
        qq = ggml_rope_ext(c, qq, pos, NULL, q->hd, GGML_ROPE_TYPE_NEOX, 40960, q->base, 1.f, 0.f, 1.f, 32.f, 1.f);
        k = ggml_rope_ext(c, k, pos, NULL, q->hd, GGML_ROPE_TYPE_NEOX, 40960, q->base, 1.f, 0.f, 1.f, 32.f, 1.f);
        pp_T *qp = ggml_permute(c, qq, 0, 2, 1, 3);
        if (flash) {
            pp_T *kf = ggml_cast(c, ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)), GGML_TYPE_F16);
            pp_T *vf = ggml_cast(c, ggml_permute(c, v, 0, 2, 1, 3), GGML_TYPE_F16);
            pp_T *o = ggml_flash_attn_ext(c, qp, kf, vf, mask16, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(o, GGML_PREC_F32);
            cur = ggml_reshape_2d(c, o, q->hd * q->heads, n);
        } else {
            pp_T *kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
            pp_T *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
            pp_T *kq = ggml_mul_mat(c, kp, qp);
            kq = ggml_soft_max_ext(c, kq, mask, kq_scale, 0.0f);
            pp_T *kqv = ggml_mul_mat(c, vp, kq);
            cur = ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), q->hd * q->heads, n);
        }
        cur = ggml_mul_mat(c, QW(q, "blk.%d.attn_output.weight", il), cur);
        h = ggml_add(c, h, cur);
        cur = rms(c, h, QW(q, "blk.%d.ffn_norm.weight", il), q->eps);
        pp_T *g = ggml_mul_mat(c, QW(q, "blk.%d.ffn_gate.weight", il), cur), *u = ggml_mul_mat(c, QW(q, "blk.%d.ffn_up.weight", il), cur);
        cur = ggml_mul_mat(c, QW(q, "blk.%d.ffn_down.weight", il), ggml_swiglu_split(c, g, u));
        h = ggml_add(c, h, cur);
        for (int i = 0; i < n_layers; i++)
            if (layers[i] == il + 1) { res = res ? ggml_concat(c, res, h, 0) : h; break; }
    }
    ggml_set_output(res);
    ggml_build_forward_expand(gf, res);
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) { ggml_free(c), free(ids), free(emb), free(wts); pp_say(why, why_len, "the card has no room for the words' graph"); return -1; }
    pp_graph_note(sched, "the words");
    ggml_backend_tensor_set(x, emb, 0, ggml_nbytes(x));
    {
        int32_t *pp = malloc(sizeof(int32_t) * (size_t)n);
        float *mm = malloc(sizeof(float) * (size_t)n * n);
        for (int i = 0; i < n; i++) pp[i] = i;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) mm[(size_t)i * n + j] = j <= i && j < real ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(pos, pp, 0, ggml_nbytes(pos));
        ggml_backend_tensor_set(mask, mm, 0, ggml_nbytes(mask));
        free(pp), free(mm);
    }
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { ggml_free(c), free(ids), free(emb), free(wts); pp_say(why, why_len, "the words' graph failed on the card"); return -1; }
    *out = malloc(ggml_nbytes(res));
    ggml_backend_tensor_get(res, *out, 0, ggml_nbytes(res));
    *n_out = n;
    if (!all_one) {
        float *o = *out;
        const int64_t d = res->ne[0];
        const size_t ne = (size_t)n * (size_t)d;
        double before = 0, after = 0;
        for (size_t i = 0; i < ne; i++) before += o[i];
        for (int i = 0; i < n; i++)
            for (int64_t d2 = 0; d2 < d; d2++) o[(size_t)i * d + d2] *= wts[i];
        for (size_t i = 0; i < ne; i++) after += o[i];
        const float mb = (float)(before / (double)ne), ma = (float)(after / (double)ne);
        if (isfinite(mb) && isfinite(ma) && ma != 0.0f)
            for (size_t i = 0; i < ne; i++) o[i] *= mb / ma;
    }
    ggml_free(c), free(ids), free(emb), free(wts);
    return 0;
}

static int vae_name(const char *in, int n_up, int encoder, char *out, size_t len) {
    int i, j, k;
    char rest[160];
    if (!strncmp(in, "post_quant_conv.", 16)) return snprintf(out, len, "%s", in), 1;
    if (!strncmp(in, "decoder.post_quant_conv.", 24)) return snprintf(out, len, "%s", in + 8), 1;
    if (encoder && !strncmp(in, "quant_conv.", 11)) return snprintf(out, len, "encoder.%s", in), 1;
    const int enc = encoder && !strncmp(in, "encoder.", 8);
    if (!enc && strncmp(in, "decoder.", 8)) return 0;
    const char *s = in + 8, *side = enc ? "encoder" : "decoder";
    if (enc && sscanf(s, "down_blocks.%d.resnets.%d.%159s", &i, &j, rest) == 3) {
        if (!strncmp(rest, "conv_shortcut.", 14)) memmove(rest, "nin_shortcut.", 13), memmove(rest + 13, rest + 14, strlen(rest + 14) + 1);
        return snprintf(out, len, "encoder.down.%d.block.%d.%s", i, j, rest), 1;
    }
    if (enc && sscanf(s, "down_blocks.%d.downsamplers.0.conv.%159s", &i, rest) == 2) return snprintf(out, len, "encoder.down.%d.downsample.conv.%s", i, rest), 1;
    if (sscanf(s, "up_blocks.%d.resnets.%d.%159s", &i, &j, rest) == 3) {
        if (!strncmp(rest, "conv_shortcut.", 14)) memmove(rest, "nin_shortcut.", 13), memmove(rest + 13, rest + 14, strlen(rest + 14) + 1);
        return snprintf(out, len, "decoder.up.%d.block.%d.%s", n_up - 1 - i, j, rest), 1;
    }
    if (sscanf(s, "up_blocks.%d.upsamplers.0.conv.%159s", &i, rest) == 2) return snprintf(out, len, "decoder.up.%d.upsample.conv.%s", n_up - 1 - i, rest), 1;
    if (sscanf(s, "mid_block.resnets.%d.%159s", &k, rest) == 2) {
        if (!strncmp(rest, "conv_shortcut.", 14)) memmove(rest, "nin_shortcut.", 13), memmove(rest + 13, rest + 14, strlen(rest + 14) + 1);
        return snprintf(out, len, "%s.mid.block_%d.%s", side, k + 1, rest), 1;
    }
    static const char *const ATT[][2] = {{"group_norm.", "norm."}, {"to_q.", "q."}, {"to_k.", "k."}, {"to_v.", "v."}, {"to_out.0.", "proj_out."}};
    if (!strncmp(s, "mid_block.attentions.0.", 23)) {
        for (size_t a = 0; a < sizeof(ATT) / sizeof(ATT[0]); a++)
            if (!strncmp(s + 23, ATT[a][0], strlen(ATT[a][0]))) return snprintf(out, len, "%s.mid.attn_1.%s%s", side, ATT[a][1], s + 23 + strlen(ATT[a][0])), 1;
        return 0;
    }
    if (!strncmp(s, "conv_norm_out.", 14)) return snprintf(out, len, "%s.norm_out.%s", side, s + 14), 1;
    return snprintf(out, len, "%s", in), 1;
}

static pp_T *VW(pp_vae *v, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static pp_T *VW(pp_vae *v, const char *fmt, ...) {
    char n[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(n, sizeof(n), fmt, ap);
    va_end(ap);
    return ggml_get_tensor(v->ctx, n);
}

int pp_vae_open(pp_vae *v, const char *path, ggml_backend_t card, int encoder, char *why, size_t why_len) {
    memset(v, 0, sizeof(*v));
    ag_tensors vt;
    if (ag_load_safetensors(path, &vt, why, why_len) != 0) return -1;
    if (vt.n <= 0) { ag_tensors_free(&vt); pp_say(why, why_len, "%s holds no tensors", path); return -1; }
    int n_up = 0, n = 0;
    for (int i = 0; i < vt.n; i++) {
        int u;
        if (sscanf(ggml_get_name(vt.list[i]), "decoder.up_blocks.%d.", &u) == 1 && u + 1 > n_up) n_up = u + 1;
        if (sscanf(ggml_get_name(vt.list[i]), "decoder.up.%d.", &u) == 1 && u + 1 > n_up) n_up = u + 1;
    }
    char **names = calloc((size_t)vt.n, sizeof(char *));
    for (int i = 0; i < vt.n; i++) {
        char nm[200];
        if (vae_name(ggml_get_name(vt.list[i]), n_up, encoder, nm, sizeof(nm))) names[i] = strdup(nm), n++;
    }
    struct ggml_init_params cp = {ggml_tensor_overhead() * (size_t)(n + 8), NULL, true};
    v->ctx = ggml_init(cp);
    for (int i = 0; i < vt.n; i++) {
        if (!names[i]) continue;
        pp_T *s = vt.list[i], *t;
        const size_t l = strlen(names[i]);
        const enum ggml_type kt = s->type == GGML_TYPE_F32 ? GGML_TYPE_F16 : s->type;
        if (ggml_n_dims(s) == 2 && strstr(names[i], "coder.mid.attn_1.") && l > 7 && !strcmp(names[i] + l - 7, ".weight"))
            t = ggml_new_tensor_4d(v->ctx, kt, 1, 1, s->ne[0], s->ne[1]);
        else if (ggml_n_dims(s) == 4)
            t = ggml_new_tensor(v->ctx, kt, 4, s->ne);
        else t = ggml_dup_tensor(v->ctx, s);
        ggml_set_name(t, names[i]);
    }
    v->buf = ag_alloc_weights(v->ctx, card);
    if (!v->buf) { for (int i = 0; i < vt.n; i++) free(names[i]); free(names); ag_tensors_free(&vt); pp_say(why, why_len, "the card has no room for the VAE"); return -1; }
    for (int i = 0; i < vt.n; i++) {
        if (!names[i]) continue;
        pp_T *t = ggml_get_tensor(v->ctx, names[i]);
        if (t->type == GGML_TYPE_F16 && vt.list[i]->type == GGML_TYPE_F32) {
            const int64_t ne = ggml_nelements(t);
            ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * (size_t)ne);
            ggml_fp32_to_fp16_row((const float *)vt.list[i]->data, h, ne);
            ggml_backend_tensor_set(t, h, 0, ggml_nbytes(t));
            free(h);
        } else ggml_backend_tensor_set(t, vt.list[i]->data, 0, ggml_nbytes(t));
        free(names[i]);
    }
    free(names);
    ag_tensors_free(&vt);
    pp_T *ci = VW(v, "decoder.conv_in.weight");
    if (!ci || !VW(v, "decoder.conv_out.weight") || n_up != 4) { pp_say(why, why_len, "%s is not FLUX's VAE", path); return -1; }
    v->z_channels = (int)ci->ne[2];
    v->post_quant = VW(v, "post_quant_conv.weight") != NULL && v->z_channels == 32;
    v->encodes = VW(v, "encoder.conv_in.weight") && VW(v, "encoder.conv_out.weight") && VW(v, "encoder.down.3.block.1.conv2.weight");
    if (encoder && !v->encodes) { pp_say(why, why_len, "%s holds no encoder: it makes pictures and reads none", path); return -1; }
    return 0;
}

void pp_vae_close(pp_vae *v) {
    if (v->buf) ggml_backend_buffer_free(v->buf);
    if (v->ctx) ggml_free(v->ctx);
    memset(v, 0, sizeof(*v));
}

size_t pp_vae_bytes(const pp_vae *v) { return v->buf ? ggml_backend_buffer_get_size(v->buf) : 0; }

static pp_T *conv(pp_vae *v, pp_C *c, const char *p, pp_T *x, int k) {
    pp_T *w = VW(v, "%s.weight", p), *b = VW(v, "%s.bias", p);
    pp_T *y = ggml_conv_2d_direct(c, w, x, 1, 1, k / 2, k / 2, 1, 1);
    return ggml_add(c, y, ggml_reshape_4d(c, b, 1, 1, b->ne[0], 1));
}

static pp_T *gnorm(pp_vae *v, pp_C *c, const char *p, pp_T *x) {
    pp_T *w = VW(v, "%s.weight", p), *b = VW(v, "%s.bias", p);
    x = ggml_group_norm(c, x, 32, 1e-6f);
    return ggml_add(c, ggml_mul(c, x, ggml_reshape_4d(c, w, 1, 1, w->ne[0], 1)), ggml_reshape_4d(c, b, 1, 1, b->ne[0], 1));
}

static pp_T *resnet(pp_vae *v, pp_C *c, const char *p, pp_T *x) {
    char n[160];
    snprintf(n, sizeof(n), "%s.norm1", p);
    pp_T *h = ggml_silu(c, gnorm(v, c, n, x));
    snprintf(n, sizeof(n), "%s.conv1", p);
    h = conv(v, c, n, h, 3);
    snprintf(n, sizeof(n), "%s.norm2", p);
    h = ggml_silu(c, gnorm(v, c, n, h));
    snprintf(n, sizeof(n), "%s.conv2", p);
    h = conv(v, c, n, h, 3);
    snprintf(n, sizeof(n), "%s.nin_shortcut", p);
    if (VW(v, "%s.weight", n)) x = conv(v, c, n, x, 1);
    return ggml_add(c, x, h);
}

static pp_T *vae_attn(pp_vae *v, pp_C *c, const char *side, pp_T *x) {
    const int64_t W = x->ne[0], H = x->ne[1], Ch = x->ne[2], N = W * H;
    char n[5][64];
    static const char *const PART[5] = {"norm", "q", "k", "v", "proj_out"};
    for (int i = 0; i < 5; i++) snprintf(n[i], sizeof(n[i]), "%s.mid.attn_1.%s", side, PART[i]);
    pp_T *h = gnorm(v, c, n[0], x);
    pp_T *q = conv(v, c, n[1], h, 1), *k = conv(v, c, n[2], h, 1), *vv = conv(v, c, n[3], h, 1);
    q = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, q, N, Ch)));
    k = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, k, N, Ch)));
    vv = ggml_reshape_2d(c, vv, N, Ch);
    const float scale = 1.0f / sqrtf((float)Ch);
    const int64_t part = 2048;
    pp_T *o = NULL;
    for (int64_t s = 0; s < N; s += part) {
        const int64_t m = N - s < part ? N - s : part;
        pp_T *qs = ggml_view_2d(c, q, Ch, m, q->nb[1], (size_t)s * q->nb[1]);
        pp_T *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, qs), NULL, scale, 0.0f);
        pp_T *os = ggml_mul_mat(c, vv, kq);
        o = o ? ggml_concat(c, o, os, 1) : os;
    }
    o = ggml_reshape_4d(c, ggml_cont(c, ggml_transpose(c, o)), W, H, Ch, 1);
    return ggml_add(c, x, conv(v, c, n[4], o, 1));
}

pp_T *pp_vae_encode_graph(pp_vae *v, pp_C *c, pp_T *px) {
    char p[96];
    pp_T *x = conv(v, c, "encoder.conv_in", px, 3);
    for (int lv = 0; lv < 4; lv++) {
        for (int j = 0; j < 2; j++) snprintf(p, sizeof(p), "encoder.down.%d.block.%d", lv, j), x = resnet(v, c, p, x);
        if (lv < 3) {
            pp_T *w = VW(v, "encoder.down.%d.downsample.conv.weight", lv), *b = VW(v, "encoder.down.%d.downsample.conv.bias", lv);
            x = ggml_conv_2d_direct(c, w, ggml_pad(c, x, 1, 1, 0, 0), 2, 2, 0, 0, 1, 1);
            x = ggml_add(c, x, ggml_reshape_4d(c, b, 1, 1, b->ne[0], 1));
        }
    }
    x = resnet(v, c, "encoder.mid.block_1", x);
    x = vae_attn(v, c, "encoder", x);
    x = resnet(v, c, "encoder.mid.block_2", x);
    x = conv(v, c, "encoder.conv_out", ggml_silu(c, gnorm(v, c, "encoder.norm_out", x)), 3);
    if (VW(v, "encoder.quant_conv.weight")) x = conv(v, c, "encoder.quant_conv", x, 1);
    return ggml_cont(c, ggml_view_4d(c, x, x->ne[0], x->ne[1], v->z_channels, 1, x->nb[1], x->nb[2], x->nb[3], 0));
}

pp_T *pp_vae_decode_graph(pp_vae *v, pp_C *c, pp_T *lat) {
    pp_T *x = lat;
    if (v->post_quant) x = conv(v, c, "post_quant_conv", x, 1);
    x = conv(v, c, "decoder.conv_in", x, 3);
    x = resnet(v, c, "decoder.mid.block_1", x);
    x = vae_attn(v, c, "decoder", x);
    x = resnet(v, c, "decoder.mid.block_2", x);
    char p[96];
    for (int lv = 3; lv >= 0; lv--) {
        for (int j = 0; j < 3; j++) snprintf(p, sizeof(p), "decoder.up.%d.block.%d", lv, j), x = resnet(v, c, p, x);
        if (lv > 0) {
            snprintf(p, sizeof(p), "decoder.up.%d.upsample.conv", lv);
            x = conv(v, c, p, ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST), 3);
        }
    }
    x = ggml_silu(c, gnorm(v, c, "decoder.norm_out", x));
    return conv(v, c, "decoder.conv_out", x, 3);
}

static void copy_path(char *dst, size_t len, const char *src) {
    const size_t n = strlen(src);
    if (n < len) memcpy(dst, src, n + 1);
}

int pp_companions_find(const char *dir, char *te, size_t te_len, char *vae, size_t vae_len) {
    te[0] = vae[0] = 0;
    DIR *d = opendir(dir);
    if (!d) return -1;
    for (struct dirent *e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        char p[4400];
        snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
        if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && !te[0]) {
            struct gguf_init_params ip = {true, NULL};
            struct gguf_context *g = gguf_init_from_file(p, ip);
            if (!g) continue;
            const int64_t k = gguf_find_key(g, "general.architecture");
            if (k >= 0 && !strcmp(gguf_get_val_str(g, k), "qwen3")) copy_path(te, te_len, p);
            gguf_free(g);
        } else if (l > 12 && !strcmp(e->d_name + l - 12, ".safetensors") && !vae[0]) {
            copy_path(vae, vae_len, p);
        }
    }
    closedir(d);
    return te[0] && vae[0] ? 0 : -1;
}
