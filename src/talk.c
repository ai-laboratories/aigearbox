#define _GNU_SOURCE
#include "aigearbox/talk.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "model_internal.h"
#include "part_load.h"

#define TALK_NODES 8192
#define TALK_CB 12
#define TALK_LAYERS 16

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

typedef struct { uint32_t mt[624]; int i; } mt19937_t;

static void mt_seed(mt19937_t *r, uint32_t s) {
    r->mt[0] = s;
    for (int i = 1; i < 624; i++) r->mt[i] = 1812433253u * (r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) + (uint32_t)i;
    r->i = 624;
}

static uint32_t mt_next(mt19937_t *r) {
    if (r->i >= 624) {
        for (int k = 0; k < 624; k++) {
            const uint32_t y = (r->mt[k] & 0x80000000u) | (r->mt[(k + 1) % 624] & 0x7fffffffu);
            r->mt[k] = r->mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        r->i = 0;
    }
    uint32_t y = r->mt[r->i++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

static uint64_t uniform_int(mt19937_t *r, uint64_t lo, uint64_t hi) {
    const uint64_t urange = hi - lo;
    if (urange == 0xffffffffull) return lo + mt_next(r);
    const uint32_t range = (uint32_t)(urange + 1);
    uint64_t product = (uint64_t)mt_next(r) * range;
    uint32_t low = (uint32_t)product;
    if (low < range) {
        const uint32_t threshold = (uint32_t)(-range) % range;
        while (low < threshold) product = (uint64_t)mt_next(r) * range, low = (uint32_t)product;
    }
    return lo + (product >> 32);
}

static void shuffle(int *v, int n, mt19937_t *r) {
    if (n <= 1) return;
    int i = 1;
    if (n % 2 == 0) {
        const int j = (int)uniform_int(r, 0, 1), t = v[i];
        v[i] = v[j], v[j] = t, i++;
    }
    while (i < n) {
        const uint64_t swap_range = (uint64_t)i + 1, b1 = swap_range + 1, x = uniform_int(r, 0, swap_range * b1 - 1);
        const int p1 = (int)(x / b1), p2 = (int)(x % b1);
        int t = v[i];
        v[i] = v[p1], v[p1] = t, i++;
        t = v[i];
        v[i] = v[p2], v[p2] = t, i++;
    }
}

static double uniform01(mt19937_t *r) {
    const double R = 4294967296.0;
    double sum = 0.0, tmp = 1.0;
    for (int k = 0; k < 2; k++) sum += (double)mt_next(r) * tmp, tmp *= R;
    double ret = sum / tmp;
    if (ret >= 1.0) ret = nextafter(1.0, 0.0);
    return ret;
}

typedef struct {
    int n_fft, hop, bins, to_remove;
    float *sin_t, *cos_t, *hann, *overlap, *wsum, *in, *out;
} istft_t;

static void istft_init(istft_t *s, int n_fft, int hop) {
    s->n_fft = n_fft, s->hop = hop, s->bins = n_fft / 2 + 1, s->to_remove = (n_fft - hop) / 2;
    s->sin_t = malloc(sizeof(float) * (size_t)n_fft), s->cos_t = malloc(sizeof(float) * (size_t)n_fft), s->hann = malloc(sizeof(float) * (size_t)n_fft);
    for (int i = 0; i < n_fft; i++) {
        const double theta = (2 * M_PI * i) / n_fft;
        s->sin_t[i] = sinf((float)theta), s->cos_t[i] = cosf((float)theta);
        s->hann[i] = (float)(0.5 * (1.0 - cosf((float)((2.0 * M_PI * i) / (double)(uint32_t)n_fft))));
    }
    s->overlap = calloc((size_t)n_fft, sizeof(float)), s->wsum = calloc((size_t)n_fft, sizeof(float));
    s->in = calloc((size_t)n_fft * 2, sizeof(float)), s->out = calloc((size_t)n_fft * 2 * 4, sizeof(float));
}

static void istft_free(istft_t *s) { free(s->sin_t), free(s->cos_t), free(s->hann), free(s->overlap), free(s->wsum), free(s->in), free(s->out); }

static void bitrev_next(int *j, int h) {
    for (; *j & h; h >>= 1) *j ^= h;
    *j |= h;
}

static void ifft(const istft_t *s, const float *in, int N, float *out) {
    const int n_vals = s->n_fft;
    const float sign = 1.0f, scale = 0.5f;
    const int n_in = 2;
    int n_odd = N;
    while (n_odd % 2 == 0) n_odd /= 2;
    const int n_sub = N / n_odd;
    float *scratch = out + 2 * N;
    int len = 2 * n_odd;
    if (n_odd > 1) {
        const int step = n_vals / n_odd;
        const float dft_scale = 1.0f / n_odd;
        float *acc = scratch;
        for (int k = 0; k < n_odd; k++) {
            for (int q = 0; q < 2 * n_sub; q++) acc[q] = 0.0f;
            int idx = 0;
            for (int n = 0; n < n_odd; n++) {
                const float cv = s->cos_t[idx], sv = s->sin_t[idx];
                const float *x = in + n * n_sub * n_in;
                for (int r = 0; r < n_sub; r++) {
                    acc[2 * r + 0] += x[2 * r + 0] * cv - sign * x[2 * r + 1] * sv;
                    acc[2 * r + 1] += sign * x[2 * r + 0] * sv + x[2 * r + 1] * cv;
                }
                idx += k * step;
                if (idx >= n_vals) idx -= n_vals;
            }
            for (int r = 0, j = 0; r < n_sub; r++, bitrev_next(&j, n_sub / 2)) {
                out[2 * (j * n_odd + k) + 0] = acc[2 * r + 0] * dft_scale;
                out[2 * (j * n_odd + k) + 1] = acc[2 * r + 1] * dft_scale;
            }
        }
    } else if (N == 1) {
        out[0] = in[0], out[1] = in[1];
        return;
    } else {
        const int half = N / 2;
        for (int j = 0, r = 0; j < half; j++, bitrev_next(&r, half / 2)) {
            const float *a = in + r * n_in, *b = in + (r + half) * n_in;
            out[4 * j + 0] = scale * (a[0] + b[0]);
            out[4 * j + 1] = scale * (a[1] + b[1]);
            out[4 * j + 2] = scale * (a[0] - b[0]);
            out[4 * j + 3] = scale * (a[1] - b[1]);
        }
        len = 4;
    }
    for (; len <= N; len *= 2) {
        const int half = len / 2, step = n_vals / len;
        float *tw = scratch;
        for (int k = 0; k < half; k++) tw[2 * k + 0] = s->cos_t[k * step], tw[2 * k + 1] = sign * s->sin_t[k * step];
        for (int i = 0; i < N; i += len) {
            float *ev = out + 2 * i, *od = ev + 2 * half;
            for (int k = 0; k < half; k++) {
                const float re = tw[2 * k + 0], im = tw[2 * k + 1];
                const float re_e = ev[2 * k + 0], im_e = ev[2 * k + 1], re_o = od[2 * k + 0], im_o = od[2 * k + 1];
                ev[2 * k + 0] = scale * (re_e + re * re_o - im * im_o);
                ev[2 * k + 1] = scale * (im_e + re * im_o + im * re_o);
                od[2 * k + 0] = scale * (re_e - re * re_o + im * im_o);
                od[2 * k + 1] = scale * (im_e - re * im_o - im * re_o);
            }
        }
    }
}

static int istft_frame(istft_t *s, const float *spec, float *pcm) {
    const int n_fft = s->n_fft, hop = s->hop;
    for (int j = 0; j < s->bins; j++) s->in[2 * j] = spec[2 * j], s->in[2 * j + 1] = spec[2 * j + 1];
    for (int j = 1; j < s->bins - 1; j++) s->in[2 * (n_fft - j)] = s->in[2 * j], s->in[2 * (n_fft - j) + 1] = -s->in[2 * j + 1];
    ifft(s, s->in, n_fft, s->out);
    for (int j = 0; j < n_fft; j++) {
        s->wsum[j] += s->hann[j] * s->hann[j];
        s->overlap[j] += s->out[j * 2] * s->hann[j];
    }
    float *o = malloc(sizeof(float) * (size_t)hop);
    for (int i = 0; i < hop; i++) o[i] = s->wsum[i] > 1e-8f ? s->overlap[i] / s->wsum[i] : s->overlap[i];
    memmove(s->overlap, s->overlap + hop, sizeof(float) * (size_t)(n_fft - hop)), memset(s->overlap + n_fft - hop, 0, sizeof(float) * (size_t)hop);
    memmove(s->wsum, s->wsum + hop, sizeof(float) * (size_t)(n_fft - hop)), memset(s->wsum + n_fft - hop, 0, sizeof(float) * (size_t)hop);
    const int rm = s->to_remove < hop ? s->to_remove : hop;
    s->to_remove -= rm;
    memcpy(pcm, o + rm, sizeof(float) * (size_t)(hop - rm));
    free(o);
    return hop - rm;
}

static int istft_flush(istft_t *s, float *pcm) {
    int remaining = s->n_fft - s->hop, got = 0;
    while (remaining > 0) {
        const int chunk = remaining < s->hop ? remaining : s->hop;
        for (int i = 0; i < chunk; i++) pcm[got++] = s->wsum[i] > 1e-8f ? s->overlap[i] / s->wsum[i] : s->overlap[i];
        memmove(s->overlap, s->overlap + chunk, sizeof(float) * (size_t)(s->n_fft - chunk)), memset(s->overlap + s->n_fft - chunk, 0, sizeof(float) * (size_t)chunk);
        memmove(s->wsum, s->wsum + chunk, sizeof(float) * (size_t)(s->n_fft - chunk)), memset(s->wsum + s->n_fft - chunk, 0, sizeof(float) * (size_t)chunk);
        remaining -= chunk;
    }
    return got;
}

typedef struct {
    struct ggml_tensor *ln1, *ln2, *post_attn, *post_ffn, *up, *gate, *down;
    struct ggml_tensor *q, *k, *v, *o, *qn, *kn, *attn_gate;
    struct ggml_tensor *pw1, *dw, *pw2;
} tlayer_t;

struct ag_talk {
    struct ag_model *m;
    struct gguf_context *g;
    struct ggml_context *meta, *wctx;
    ggml_backend_buffer_t weights;
    ggml_backend_t cpu;
    ggml_backend_sched_t sched;
    int n_layer, n_embd, n_head, n_head_kv, n_vocab, n_talker;
    float eps, temp, rep_penalty;
    int top_k, rep_window;
    tlayer_t code[TALK_LAYERS];
    struct ggml_tensor *proj_in_w, *proj_in_b, *embd_w, *out_embd_w, *norm_w, *head_norm_w, *mask_embd;
    int dec_layers, dec_embd, dec_head, dec_head_kv, dec_window, frame_stack;
    float dec_eps;
    tlayer_t dec[TALK_LAYERS];
    struct ggml_tensor *cb_w, *qout_w, *qout_b, *in_w, *in_b, *out_w, *out_b, *out_norm_w;
    int rate, n_fft, hop;
};

static int key_i(const struct gguf_context *g, const char *k, int dflt) {
    const int64_t i = gguf_find_key(g, k);
    if (i < 0) return dflt;
    const enum gguf_type t = gguf_get_kv_type(g, i);
    return t == GGUF_TYPE_UINT32 ? (int)gguf_get_val_u32(g, i) : t == GGUF_TYPE_INT32 ? gguf_get_val_i32(g, i) : dflt;
}

static float key_f(const struct gguf_context *g, const char *k, float dflt) {
    const int64_t i = gguf_find_key(g, k);
    return i >= 0 && gguf_get_kv_type(g, i) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, i) : dflt;
}

int ag_talk_in(const char *path, char *why, size_t why_len) {
    struct ggml_context *meta = NULL;
    struct gguf_init_params gp = {true, &meta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); return 0; }
    const int64_t kh = gguf_find_key(g, "clip.has_gen_audio_encoder"), kt = gguf_find_key(g, "clip.gen.audio.projector_type");
    const int has = kh >= 0 && gguf_get_kv_type(g, kh) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, kh);
    const char *type = kt >= 0 && gguf_get_kv_type(g, kt) == GGUF_TYPE_STRING ? gguf_get_val_str(g, kt) : "";
    const int ok = has && !strcmp(type, "lfm3a_gen");
    if (!ok) say(why, why_len, has ? "its speech part is a %s projector; AIGearbox speaks with LFM3's (lfm3a_gen)" : "its projector holds no speech part%s", type);
    gguf_free(g);
    if (meta) ggml_free(meta);
    return ok;
}

static struct ggml_tensor *need(ag_talk *t, const char *name, int *missing) {
    struct ggml_tensor *x = ggml_get_tensor(t->wctx, name);
    if (!x) *missing = 1;
    return x;
}

static struct ggml_tensor *maybe(ag_talk *t, const char *name) { return ggml_get_tensor(t->wctx, name); }

void ag_talk_close(ag_talk *t) {
    if (!t) return;
    if (t->sched) ggml_backend_sched_free(t->sched);
    if (t->cpu) ggml_backend_free(t->cpu);
    if (t->weights) ggml_backend_buffer_free(t->weights);
    if (t->wctx) ggml_free(t->wctx);
    if (t->g) gguf_free(t->g);
    if (t->meta) ggml_free(t->meta);
    free(t);
}

size_t ag_talk_card_bytes(const ag_talk *t) { return t && t->weights ? ggml_backend_buffer_get_size(t->weights) : 0; }
size_t ag_talk_card_reserve(void) { return (size_t)64 << 20; }
int ag_talk_rate(const ag_talk *t) { return t->rate; }

static void read_layer(ag_talk *t, tlayer_t *L, const char *stem, int il, int *missing) {
    char nm[128];
#define T(f, s) (snprintf(nm, sizeof(nm), "%s.%d.%s", stem, il, s), L->f = need(t, nm, missing))
#define M(f, s) (snprintf(nm, sizeof(nm), "%s.%d.%s", stem, il, s), L->f = maybe(t, nm))
    T(ln1, "ln1.weight"), T(ln2, "ln2.weight"), T(up, "ffn_up.weight"), T(gate, "ffn_gate.weight"), T(down, "ffn_down.weight");
    M(post_attn, "attn_post_norm.weight"), M(post_ffn, "ffn_post_norm.weight");
    M(q, "attn_q.weight"), M(k, "attn_k.weight"), M(v, "attn_v.weight"), M(o, "attn_out.weight"), M(qn, "attn_q_norm.weight");
    M(kn, "attn_k_norm.weight"), M(attn_gate, "attn_gate.weight"), M(pw1, "conv_pw1.weight"), M(dw, "conv_dw.weight"), M(pw2, "conv_pw2.weight");
#undef T
#undef M
    const int conv = L->pw1 && L->dw && L->pw2, attn = L->q && L->k && L->v && L->o && L->qn && L->kn && L->attn_gate;
    if (conv == attn) *missing = 1;
}

ag_talk *ag_talk_open(const char *path, struct ag_model *m, char *why, size_t why_len) {
    if (!m || !m->card) { say(why, why_len, "the model is not placed on a card, so its speech part cannot be"); return NULL; }
    if (!ag_talk_in(path, why, why_len)) return NULL;
    ag_talk *t = calloc(1, sizeof(*t));
    t->m = m;
    struct gguf_init_params gp = {true, &t->meta};
    t->g = gguf_init_from_file(path, gp);
    if (!t->g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); free(t); return NULL; }
    static const char *const mine[1] = {"a.gen."};
    if (ag_part_load(path, t->g, t->meta, mine, 1, 1, m->card, &t->wctx, &t->weights, why, why_len) != 0) { ag_talk_close(t); return NULL; }
    const struct gguf_context *g = t->g;
    t->n_layer = key_i(g, "clip.gen.audio.block_count", 0), t->n_embd = key_i(g, "clip.gen.audio.embedding_length", 0);
    t->n_head = key_i(g, "clip.gen.audio.attention.head_count", 0), t->n_head_kv = key_i(g, "clip.gen.audio.attention.head_count_kv", 0);
    t->eps = key_f(g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);
    t->temp = key_f(g, "clip.gen.audio.sampling.temp", 0.4f), t->top_k = key_i(g, "clip.gen.audio.sampling.top_k", 0);
    t->rep_penalty = key_f(g, "clip.gen.audio.sampling.penalty_repeat", 1.2f), t->rep_window = key_i(g, "clip.gen.audio.sampling.penalty_last_n", 64);
    t->dec_layers = 8, t->dec_embd = 512, t->dec_eps = 1e-5f, t->dec_window = 30, t->frame_stack = 6;
    t->rate = 24000, t->n_fft = 1280, t->hop = 320;
    int missing = t->n_layer <= 0 || t->n_layer > TALK_LAYERS || t->n_embd <= 0 || t->n_head <= 0 || t->n_head_kv <= 0;
    for (int il = 0; il < t->n_layer && !missing; il++) read_layer(t, &t->code[il], "a.gen.code.blk", il, &missing);
    for (int il = 0; il < t->dec_layers && !missing; il++) read_layer(t, &t->dec[il], "a.gen.wav.tfm.blk", il, &missing);
    t->proj_in_w = need(t, "a.gen.code.proj_in.weight", &missing), t->proj_in_b = need(t, "a.gen.code.proj_in.bias", &missing);
    t->embd_w = need(t, "a.gen.code.embd.weight", &missing), t->out_embd_w = need(t, "a.gen.code.out_embd.weight", &missing);
    t->norm_w = need(t, "a.gen.code.output_norm.weight", &missing), t->head_norm_w = need(t, "a.gen.code.head_norm.weight", &missing);
    t->mask_embd = need(t, "a.gen.code.mask_embd", &missing);
    t->cb_w = need(t, "a.gen.wav.quant.first.codebook.weight", &missing);
    t->qout_w = need(t, "a.gen.wav.quant.first.out_proj.weight", &missing), t->qout_b = need(t, "a.gen.wav.quant.first.out_proj.bias", &missing);
    t->in_w = need(t, "a.gen.wav.tfm.in_proj.weight", &missing), t->in_b = need(t, "a.gen.wav.tfm.in_proj.bias", &missing);
    t->out_w = need(t, "a.gen.wav.tfm.out_proj.weight", &missing), t->out_b = need(t, "a.gen.wav.tfm.out_proj.bias", &missing);
    t->out_norm_w = need(t, "a.gen.wav.tfm.output_norm.weight", &missing);
    if (missing || t->embd_w->ne[2] != TALK_CB || t->embd_w->ne[0] != t->n_embd || t->out_embd_w->ne[0] != m->hp.n_embd ||
        t->proj_in_w->ne[0] != m->hp.n_embd) {
        say(why, why_len, "its speech part lacks a tensor its kind needs, or is not its model's (%d codebooks, its talker %d wide)",
            t->embd_w ? (int)t->embd_w->ne[2] : 0, m->hp.n_embd);
        ag_talk_close(t);
        return NULL;
    }
    t->n_vocab = (int)t->embd_w->ne[1], t->n_talker = m->hp.n_embd;
    for (int il = 0; il < t->dec_layers; il++)
        if (t->dec[il].q) t->dec_head = (int)(t->dec[il].q->ne[1] / t->dec[il].qn->ne[0]), t->dec_head_kv = (int)(t->dec[il].k->ne[1] / t->dec[il].qn->ne[0]);
    t->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_t backends[2] = {m->card, t->cpu};
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), ggml_backend_cpu_buffer_type()};
    t->sched = ggml_backend_sched_new(backends, bufts, t->cpu ? 2 : 1, TALK_NODES, false, true);
    return t;
}

static struct ggml_tensor *rms(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *attend(struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *q, struct ggml_tensor *k, struct ggml_tensor *v,
                                  struct ggml_tensor *mask, float scale) {
    ggml_build_forward_order(gf, q);
    ggml_build_forward_order(gf, k);
    ggml_build_forward_order(gf, v);
    struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3);
    struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
    struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), mask, scale, 0.0f);
    struct ggml_tensor *cur = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
    return ggml_cont_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
}

static struct ggml_tensor *gated_attn(struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *x, const tlayer_t *L, int nh, int nkv,
                                      float eps, struct ggml_tensor *pos, struct ggml_tensor *mask, struct ggml_tensor *k_cache,
                                      struct ggml_tensor *v_cache, struct ggml_tensor **k_all, struct ggml_tensor **v_all) {
    const int64_t n = x->ne[1], dh = L->qn->ne[0];
    struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->q, x), dh, nh, n);
    struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k, x), dh, nkv, n);
    struct ggml_tensor *v = ggml_mul_mat(c, L->v, x);
    q = rms(c, q, L->qn, eps), k = rms(c, k, L->kn, eps);
    q = ggml_rope_ext(c, q, pos, NULL, (int)dh, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(c, k, pos, NULL, (int)dh, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    struct ggml_tensor *k2 = ggml_reshape_2d(c, k, dh * nkv, n), *v2 = v;
    if (k_cache) k2 = ggml_concat(c, k_cache, k2, 1), v2 = ggml_concat(c, v_cache, v2, 1);
    if (k_all) *k_all = k2, *v_all = v2;
    const int64_t n_kv = k2->ne[1];
    struct ggml_tensor *att = attend(c, gf, q, ggml_reshape_3d(c, k2, dh, nkv, n_kv), ggml_reshape_3d(c, v2, dh, nkv, n_kv), mask, 1.0f / sqrtf((float)dh));
    struct ggml_tensor *gate = ggml_sigmoid(c, ggml_mul_mat(c, L->attn_gate, x));
    att = ggml_mul(c, ggml_reshape_3d(c, att, dh, nh, n), ggml_reshape_3d(c, gate, 1, nh, n));
    return ggml_mul_mat(c, L->o, ggml_reshape_2d(c, att, dh * nh, n));
}

static struct ggml_tensor *short_conv(struct ggml_context *c, struct ggml_tensor *x, const tlayer_t *L, struct ggml_tensor *state, struct ggml_tensor **state_out) {
    const int64_t E = x->ne[0], n = x->ne[1];
    struct ggml_tensor *bcx = ggml_mul_mat(c, L->pw1, x);
    struct ggml_tensor *b = ggml_view_2d(c, bcx, E, n, bcx->nb[1], 0), *cc = ggml_view_2d(c, bcx, E, n, bcx->nb[1], ggml_row_size(bcx->type, E));
    struct ggml_tensor *xx = ggml_view_2d(c, bcx, E, n, bcx->nb[1], ggml_row_size(bcx->type, 2 * E));
    struct ggml_tensor *bx = ggml_concat(c, state, ggml_cont(c, ggml_transpose(c, ggml_mul(c, b, xx))), 0);
    const int64_t d_conv = state->ne[0];
    *state_out = ggml_cont(c, ggml_view_2d(c, bx, d_conv, E, bx->nb[1], (size_t)n * bx->nb[0]));
    struct ggml_tensor *cur = ggml_ssm_conv(c, ggml_reshape_3d(c, bx, bx->ne[0], E, 1), L->dw);
    cur = ggml_mul(c, cc, ggml_reshape_2d(c, cur, E, n));
    return ggml_mul_mat(c, L->pw2, cur);
}

typedef struct {
    struct ggml_context *c;
    struct ggml_cgraph *gf;
    struct ggml_tensor *pos, *mask, *k_cache, *v_cache, *conv_state, *k_all, *v_all, *conv_out;
    int nh, nkv;
} op_t;

static struct ggml_tensor *lfm_layer(op_t *o, struct ggml_tensor *inpL, const tlayer_t *L, float eps) {
    struct ggml_context *c = o->c;
    struct ggml_tensor *cur = rms(c, inpL, L->ln1, eps);
    cur = L->dw ? short_conv(c, cur, L, o->conv_state, &o->conv_out)
                : gated_attn(c, o->gf, cur, L, o->nh, o->nkv, eps, o->pos, o->mask, o->k_cache, o->v_cache, o->k_cache ? &o->k_all : NULL, o->k_cache ? &o->v_all : NULL);
    if (L->post_attn) cur = rms(c, cur, L->post_attn, eps);
    inpL = ggml_add(c, cur, inpL);
    cur = rms(c, inpL, L->ln2, eps);
    struct ggml_tensor *up = ggml_mul_mat(c, L->up, cur);
    cur = ggml_mul_mat(c, L->down, ggml_swiglu_split(c, ggml_mul_mat(c, L->gate, cur), up));
    if (L->post_ffn) cur = rms(c, cur, L->post_ffn, eps);
    return ggml_add(c, inpL, cur);
}

static struct ggml_tensor *build_code(ag_talk *t, struct ggml_context *c, struct ggml_cgraph *gf, int all_known, struct ggml_tensor **codes_in,
                                      struct ggml_tensor **h_in, struct ggml_tensor **mask_in, struct ggml_tensor **logits_out) {
    const int64_t n_cb = t->embd_w->ne[2], n_vocab = t->embd_w->ne[1], E = t->n_embd;
    struct ggml_tensor *codes = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_cb);
    ggml_set_name(codes, "inp_codes"), ggml_set_input(codes);
    *codes_in = codes, *h_in = *mask_in = *logits_out = NULL;
    struct ggml_tensor *fb = ggml_get_rows(c, t->out_embd_w, codes);
    fb = ggml_reshape_2d(c, ggml_sum_rows(c, ggml_cont(c, ggml_transpose(c, fb))), t->n_talker, 1);
    ggml_set_name(fb, "gen_embd");
    if (all_known) return fb;
    struct ggml_tensor *h = ggml_new_tensor_1d(c, GGML_TYPE_F32, t->n_talker), *mk = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_cb);
    ggml_set_name(h, "inp_raw"), ggml_set_input(h), ggml_set_name(mk, "inp_mask"), ggml_set_input(mk);
    *h_in = h, *mask_in = mk;
    struct ggml_tensor *cur = ggml_reshape_2d(c, ggml_add(c, ggml_mul_mat(c, t->proj_in_w, h), t->proj_in_b), E, n_cb);
    struct ggml_tensor *tok = ggml_mul(c, ggml_get_rows(c, ggml_reshape_2d(c, t->embd_w, E, n_vocab * n_cb), codes), mk);
    struct ggml_tensor *msk = ggml_mul(c, ggml_repeat(c, t->mask_embd, cur), ggml_scale_bias(c, mk, -1.0f, 1.0f));
    cur = ggml_add(c, cur, ggml_add(c, tok, msk));
    struct ggml_tensor *pos = ggml_cast(c, ggml_arange(c, 0.0f, (float)n_cb, 1.0f), GGML_TYPE_I32);
    op_t o = {c, gf, pos, NULL, NULL, NULL, NULL, NULL, NULL, NULL, t->n_head, t->n_head_kv};
    for (int il = 0; il < t->n_layer; il++) cur = lfm_layer(&o, cur, &t->code[il], t->eps);
    cur = rms(c, rms(c, cur, t->norm_w, t->eps), t->head_norm_w, t->eps);
    struct ggml_tensor *logits = ggml_reshape_2d(c, ggml_mul_mat(c, t->embd_w, ggml_reshape_3d(c, cur, E, 1, n_cb)), n_vocab, n_cb);
    ggml_set_name(logits, "out_feats"), ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    *logits_out = logits;
    return fb;
}

typedef struct {
    int n;
    size_t size[1 + 2 * TALK_LAYERS];
    float *v[1 + 2 * TALK_LAYERS];
} dstate_t;

static struct ggml_tensor *build_wav(ag_talk *t, struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor **codes_in, struct ggml_tensor **pos_in,
                                     struct ggml_tensor **mask_in, struct ggml_tensor **st_in, struct ggml_tensor **st_out, int *n_st) {
    const int64_t n_cb = t->embd_w->ne[2], n_fs = t->frame_stack, n_pos = n_fs, prefix = t->dec_window - 1, D = t->dec_embd;
    struct ggml_tensor *codes = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_cb);
    ggml_set_name(codes, "inp_codes"), ggml_set_input(codes);
    *codes_in = codes;
    int ni = 0;
    struct ggml_tensor *s_pos = st_in[ni++] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, 1);
    struct ggml_tensor *s_a[TALK_LAYERS], *s_b[TALK_LAYERS];
    for (int il = 0; il < t->dec_layers; il++) {
        const tlayer_t *L = &t->dec[il];
        if (L->dw) s_a[il] = st_in[ni++] = ggml_new_tensor_2d(c, GGML_TYPE_F32, L->dw->ne[0] - 1, D), s_b[il] = NULL;
        else s_a[il] = st_in[ni++] = ggml_new_tensor_2d(c, GGML_TYPE_F32, L->k->ne[1], prefix), s_b[il] = st_in[ni++] = ggml_new_tensor_2d(c, GGML_TYPE_F32, L->v->ne[1], prefix);
    }
    for (int i = 0; i < ni; i++) ggml_set_input(st_in[i]);
    *n_st = ni;
    struct ggml_tensor *q = ggml_get_rows(c, t->cb_w, codes);
    q = ggml_reshape_2d(c, q, q->ne[0] * n_cb, 1);
    struct ggml_tensor *cur = ggml_add(c, ggml_mul_mat(c, t->qout_w, q), t->qout_b);
    cur = ggml_add(c, ggml_mul_mat(c, t->in_w, cur), t->in_b);
    cur = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, cur, D, 1, 1), D, n_fs, 1, 1), D, n_pos);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos, "positions"), ggml_set_input(pos);
    *pos_in = pos;
    int no = 0;
    struct ggml_tensor *outs[1 + 2 * TALK_LAYERS];
    outs[no++] = ggml_scale_bias(c, s_pos, 1.0f, (float)n_pos);
    struct ggml_tensor *mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, prefix + n_pos, n_pos);
    ggml_set_name(mask, "kq_mask"), ggml_set_input(mask);
    *mask_in = mask;
    for (int il = 0; il < t->dec_layers; il++) {
        const tlayer_t *L = &t->dec[il];
        op_t o = {c, gf, pos, mask, s_b[il] ? s_a[il] : NULL, s_b[il], L->dw ? s_a[il] : NULL, NULL, NULL, NULL, t->dec_head, t->dec_head_kv};
        cur = lfm_layer(&o, cur, L, t->dec_eps);
        if (L->dw) outs[no++] = o.conv_out;
        else {
            outs[no++] = ggml_cont(c, ggml_view_2d(c, o.k_all, o.k_all->ne[0], prefix, o.k_all->nb[1], (size_t)n_pos * o.k_all->nb[1]));
            outs[no++] = ggml_cont(c, ggml_view_2d(c, o.v_all, o.v_all->ne[0], prefix, o.v_all->nb[1], (size_t)n_pos * o.v_all->nb[1]));
        }
    }
    cur = ggml_add(c, ggml_mul_mat(c, t->out_w, rms(c, cur, t->out_norm_w, t->dec_eps)), t->out_b);
    for (int i = 0; i < no; i++) {
        ggml_set_output(outs[i]);
        ggml_build_forward_expand(gf, outs[i]);
        st_out[i] = outs[i];
    }
    ggml_set_name(cur, "out_feats"), ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

static int code_pass(ag_talk *t, const float *h, const int32_t *codes, float *logits, float *fb, char *why, size_t why_len) {
    int all_known = 1;
    for (int i = 0; i < TALK_CB; i++) all_known &= codes[i] >= 0;
    struct ggml_init_params ip = {ggml_tensor_overhead() * TALK_NODES + ggml_graph_overhead_custom(TALK_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, TALK_NODES, false);
    struct ggml_tensor *ci, *hi, *mi, *lo;
    struct ggml_tensor *fbt = build_code(t, c, gf, all_known, &ci, &hi, &mi, &lo);
    ggml_set_output(fbt);
    ggml_build_forward_expand(gf, fbt);
    ggml_backend_sched_reset(t->sched);
    if (!ggml_backend_sched_alloc_graph(t->sched, gf)) { say(why, why_len, "the card has no room for the speech's code pass"); ggml_free(c); return -1; }
    int32_t rows[TALK_CB];
    float mk[TALK_CB];
    for (int i = 0; i < TALK_CB; i++) rows[i] = (codes[i] < 0 ? 0 : codes[i]) + i * t->n_vocab, mk[i] = codes[i] < 0 ? 0.0f : 1.0f;
    ggml_backend_tensor_set(ci, rows, 0, sizeof(rows));
    if (hi) ggml_backend_tensor_set(hi, h, 0, sizeof(float) * (size_t)t->n_talker), ggml_backend_tensor_set(mi, mk, 0, sizeof(mk));
    if (ggml_backend_sched_graph_compute(t->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the speech's code pass failed"); ggml_free(c); return -1; }
    if (lo && logits) ggml_backend_tensor_get(lo, logits, 0, sizeof(float) * (size_t)t->n_vocab * TALK_CB);
    if (fb) ggml_backend_tensor_get(fbt, fb, 0, sizeof(float) * (size_t)t->n_talker);
    ggml_free(c);
    return 0;
}

static int wav_pass(ag_talk *t, dstate_t *ds, istft_t *is, const int32_t *codes, float **pcm, int *n, int *cap, char *why, size_t why_len) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * TALK_NODES + ggml_graph_overhead_custom(TALK_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, TALK_NODES, false);
    struct ggml_tensor *ci, *pi, *mi, *st_in[1 + 2 * TALK_LAYERS], *st_out[1 + 2 * TALK_LAYERS];
    int n_st = 0;
    struct ggml_tensor *out = build_wav(t, c, gf, &ci, &pi, &mi, st_in, st_out, &n_st);
    ggml_backend_sched_reset(t->sched);
    if (!ggml_backend_sched_alloc_graph(t->sched, gf)) { say(why, why_len, "the card has no room for the speech's decoder"); ggml_free(c); return -1; }
    if (!ds->n) {
        ds->n = n_st;
        for (int i = 0; i < n_st; i++) ds->size[i] = (size_t)ggml_nelements(st_in[i]), ds->v[i] = calloc(ds->size[i], sizeof(float));
    }
    for (int i = 0; i < n_st; i++) ggml_backend_tensor_set(st_in[i], ds->v[i], 0, sizeof(float) * ds->size[i]);
    ggml_backend_tensor_set(ci, codes, 0, sizeof(int32_t) * TALK_CB);
    const int base = (int)ds->v[0][0], n_pos = t->frame_stack, prefix = t->dec_window - 1, n_kv = prefix + n_pos;
    int32_t pv[64];
    for (int i = 0; i < n_pos; i++) pv[i] = base + i;
    ggml_backend_tensor_set(pi, pv, 0, sizeof(int32_t) * (size_t)n_pos);
    float *mv = malloc(sizeof(float) * (size_t)n_kv * n_pos);
    for (int i = 0; i < n_kv * n_pos; i++) mv[i] = -INFINITY;
    for (int q = 0; q < n_pos; q++)
        for (int j = q + prefix - t->dec_window + 1 > 0 ? q + prefix - t->dec_window + 1 : 0; j <= q + prefix; j++)
            if (base - prefix + j >= 0) mv[q * n_kv + j] = 0.0f;
    ggml_backend_tensor_set(mi, mv, 0, sizeof(float) * (size_t)n_kv * n_pos);
    free(mv);
    if (ggml_backend_sched_graph_compute(t->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the speech's decoder failed"); ggml_free(c); return -1; }
    for (int i = 0; i < n_st; i++) ggml_backend_tensor_get(st_out[i], ds->v[i], 0, sizeof(float) * ds->size[i]);
    const int bins = t->n_fft / 2 + 1;
    float *feats = malloc(sizeof(float) * 2 * (size_t)bins * n_pos), *spec = malloc(sizeof(float) * 2 * (size_t)bins);
    ggml_backend_tensor_get(out, feats, 0, sizeof(float) * 2 * (size_t)bins * n_pos);
    ggml_free(c);
    for (int f = 0; f < n_pos; f++) {
        const float *fr = feats + (size_t)f * 2 * bins;
        for (int j = 0; j < bins; j++) {
            const float mag = expf(fr[j]);
            spec[2 * j] = mag * cosf(fr[bins + j]), spec[2 * j + 1] = mag * sinf(fr[bins + j]);
        }
        if (*n + t->hop > *cap) *cap = (*n + t->hop) * 2, *pcm = realloc(*pcm, sizeof(float) * (size_t)*cap);
        *n += istft_frame(is, spec, *pcm + *n);
    }
    free(feats), free(spec);
    return 0;
}

static void rep_penalty(const ag_talk *t, float *l, int cb, const int32_t *hist, int n_hist) {
    if (t->rep_penalty <= 1.0f || t->rep_window <= 0) return;
    const int win = n_hist < t->rep_window ? n_hist : t->rep_window;
    unsigned char *seen = calloc((size_t)t->n_vocab, 1);
    for (int f = n_hist - win; f < n_hist; f++) {
        const int32_t c = hist[(size_t)f * TALK_CB + cb];
        if (c >= 0 && c < t->n_vocab && !seen[c]) seen[c] = 1, l[c] = l[c] > 0.0f ? l[c] / t->rep_penalty : l[c] * t->rep_penalty;
    }
    free(seen);
}

static int32_t sample_code(const ag_talk *t, const float *l, float temp, mt19937_t *r) {
    const int nv = t->n_vocab;
    int best = 0;
    for (int v = 1; v < nv; v++)
        if (l[v] > l[best]) best = v;
    if (temp <= 0.0f) return best;
    float lmin = -INFINITY;
    if (t->top_k > 0 && t->top_k < nv) {
        float *sorted = malloc(sizeof(float) * (size_t)nv);
        memcpy(sorted, l, sizeof(float) * (size_t)nv);
        for (int i = 0; i < t->top_k; i++) {
            int b = i;
            for (int j = i + 1; j < nv; j++)
                if (sorted[j] > sorted[b]) b = j;
            const float x = sorted[i];
            sorted[i] = sorted[b], sorted[b] = x;
        }
        lmin = sorted[t->top_k - 1];
        free(sorted);
    }
    const float lmax = l[best];
    double *prob = malloc(sizeof(double) * (size_t)nv), sum = 0.0;
    for (int v = 0; v < nv; v++) prob[v] = l[v] < lmin ? 0.0 : exp((double)(l[v] - lmax) / temp), sum += prob[v];
    double x = uniform01(r) * sum;
    int32_t got = nv - 1;
    for (int v = 0; v < nv; v++) {
        x -= prob[v];
        if (x <= 0.0) { got = v; break; }
    }
    free(prob);
    return got;
}

int ag_talk_say(ag_talk *t, struct ag_session *s, int slot, const int32_t *prompt, int n_prompt, const ag_talk_ask *ask, float **pcm_out, int *n_out,
                char *why, size_t why_len) {
    *pcm_out = NULL, *n_out = 0;
    if (n_prompt <= 0) { say(why, why_len, "the saying has no prompt"); return -1; }
    const float temp = ask && ask->temp >= 0.0f ? ask->temp : t->temp;
    const int max_frames = ask && ask->max_frames > 0 ? ask->max_frames : 4096;
    mt19937_t rng;
    mt_seed(&rng, ask ? ask->seed : 0);
    float *h = malloc(sizeof(float) * (size_t)t->n_talker), *fb = malloc(sizeof(float) * (size_t)t->n_talker);
    float *logits = malloc(sizeof(float) * (size_t)t->n_vocab * TALK_CB);
    int32_t *hist = malloc(sizeof(int32_t) * (size_t)TALK_CB * (size_t)max_frames);
    int n_hist = 0, cap = 0, n = 0, rc = 0;
    float *pcm = NULL;
    dstate_t ds = {0};
    istft_t is;
    istft_init(&is, t->n_fft, t->hop);
    ag_session_reset_slot(s, slot);
    for (int at = 0; at < n_prompt && rc == 0; at += AG_UBATCH) {
        const int k = n_prompt - at < AG_UBATCH ? n_prompt - at : AG_UBATCH;
        rc = ag_session_pass_hidden(s, slot, k, prompt + at, NULL, h, NULL, why, why_len);
    }
    for (int frame = 0; rc == 0 && frame < max_frames; frame++) {
        int order[TALK_CB];
        int32_t codes[TALK_CB];
        for (int i = 0; i < TALK_CB; i++) order[i] = i, codes[i] = -1;
        shuffle(order, TALK_CB, &rng);
        int k = 0;
        for (int pass = 0; pass < 3 && rc == 0; pass++) {
            if ((rc = code_pass(t, h, codes, logits, NULL, why, why_len)) != 0) break;
            for (int j = 0; j < 4; j++, k++) {
                const int i = order[k];
                float *l = logits + (size_t)i * t->n_vocab;
                rep_penalty(t, l, i, hist, n_hist);
                codes[i] = sample_code(t, l, temp, &rng);
            }
        }
        if (rc) break;
        const int32_t eos = t->n_vocab - 1;
        int end = 0;
        for (int i = 0; i < TALK_CB; i++) end |= codes[i] == eos;
        if (end) break;
        memcpy(hist + (size_t)n_hist * TALK_CB, codes, sizeof(codes)), n_hist++;
        if ((rc = wav_pass(t, &ds, &is, codes, &pcm, &n, &cap, why, why_len)) != 0) break;
        if ((rc = code_pass(t, NULL, codes, NULL, fb, why, why_len)) != 0) break;
        rc = ag_session_pass_hidden(s, slot, 1, NULL, fb, h, NULL, why, why_len);
    }
    if (rc == 0 && n_hist > 0) {
        if (n + t->n_fft > cap) cap = n + t->n_fft, pcm = realloc(pcm, sizeof(float) * (size_t)cap);
        int got = istft_flush(&is, pcm + n);
        const int trim = (t->n_fft - t->hop) / 2;
        got -= got < trim ? got : trim;
        n += got;
    }
    istft_free(&is);
    for (int i = 0; i < ds.n; i++) free(ds.v[i]);
    free(h), free(fb), free(logits), free(hist);
    if (rc != 0) { free(pcm); return -1; }
    if (!n_hist) { free(pcm); say(why, why_len, "the model ended its saying before its first sound"); return -1; }
    *pcm_out = pcm, *n_out = n;
    return 0;
}
