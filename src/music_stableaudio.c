#define _GNU_SOURCE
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
#include "card_ram.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "jinja.h"
#include "model_internal.h"
#include "music_internal.h"
#include "noise_torch.h"

typedef struct ggml_tensor T;
typedef struct ggml_context C;

#define SA_NODES 32768
#define SA_STEPS 8
#define SA_PAD_SECONDS 6.0f
#define SA_CHUNK 128
#define SA_OVERLAP 32
#define SA_TS_DIM 256
#define SA_PI 3.14159265358979323846f
#define SA_MAX_SECONDS 600.0f
#define SA_XFADE 32

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

typedef struct {
    int fd;
    struct gguf_context *g;
    C *meta;
    int n;
    const char **logical;
    int *by_name;
} sa_file;

static const sa_file *sort_file;
static int by_logical(const void *a, const void *b) { return strcmp(sort_file->logical[*(const int *)a], sort_file->logical[*(const int *)b]); }

static int file_find(const sa_file *f, const char *name) {
    int lo = 0, hi = f->n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2, c = strcmp(f->logical[f->by_name[mid]], name);
        if (!c) return f->by_name[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static T *file_meta(const sa_file *f, int i) { return ggml_get_tensor(f->meta, gguf_get_tensor_name(f->g, i)); }

static void *file_read(const sa_file *f, int i, size_t *nb) {
    T *m = file_meta(f, i);
    if (!m) return NULL;
    *nb = ggml_nbytes(m);
    void *b = malloc(*nb);
    if (b && pread(f->fd, b, *nb, (off_t)(gguf_get_data_offset(f->g) + gguf_get_tensor_offset(f->g, i))) != (ssize_t)*nb) { free(b); return NULL; }
    return b;
}

static const char *file_inside(const sa_file *f, const char *name, size_t *len) {
    const int64_t kn = gguf_find_key(f->g, "audiocpp.embedded_files.names"), ko = gguf_find_key(f->g, "audiocpp.embedded_files.offsets"),
                  kd = gguf_find_key(f->g, "audiocpp.embedded_files.data");
    if (kn < 0 || ko < 0 || kd < 0 || gguf_get_arr_type(f->g, ko) != GGUF_TYPE_UINT64 || gguf_get_arr_type(f->g, kd) != GGUF_TYPE_UINT8) return NULL;
    const size_t n = gguf_get_arr_n(f->g, kn), blob = gguf_get_arr_n(f->g, kd);
    const uint64_t *off = gguf_get_arr_data(f->g, ko);
    if (gguf_get_arr_n(f->g, ko) != n + 1) return NULL;
    for (size_t i = 0; i < n; i++)
        if (!strcmp(gguf_get_arr_str(f->g, kn, i), name)) {
            if (off[i] > off[i + 1] || off[i + 1] > blob) return NULL;
            *len = (size_t)(off[i + 1] - off[i]);
            return (const char *)gguf_get_arr_data(f->g, kd) + off[i];
        }
    return NULL;
}

static void file_close(sa_file *f) {
    if (f->fd >= 0) close(f->fd);
    if (f->meta) ggml_free(f->meta);
    if (f->g) gguf_free(f->g);
    free(f->logical), free(f->by_name);
    memset(f, 0, sizeof(*f));
    f->fd = -1;
}

static int file_open(sa_file *f, const char *path) {
    memset(f, 0, sizeof(*f));
    struct gguf_init_params ip = {true, &f->meta};
    f->g = gguf_init_from_file(path, ip);
    f->fd = f->g ? open(path, O_RDONLY) : -1;
    if (!f->g || f->fd < 0) return -1;
    f->n = (int)gguf_get_n_tensors(f->g);
    const int64_t kn = gguf_find_key(f->g, "audiocpp.tensor_names");
    if (kn >= 0 && (gguf_get_arr_type(f->g, kn) != GGUF_TYPE_STRING || gguf_get_arr_n(f->g, kn) != (size_t)f->n)) return -1;
    f->logical = malloc(sizeof(char *) * (size_t)f->n), f->by_name = malloc(sizeof(int) * (size_t)f->n);
    for (int i = 0; i < f->n; i++) f->logical[i] = kn >= 0 ? gguf_get_arr_str(f->g, kn, (size_t)i) : gguf_get_tensor_name(f->g, i), f->by_name[i] = i;
    sort_file = f;
    qsort(f->by_name, (size_t)f->n, sizeof(int), by_logical);
    return 0;
}

static int is_stableaudio(const char *path) {
    struct gguf_init_params ip = {true, NULL};
    struct gguf_context *g = ag_file_is_gguf(path) ? gguf_init_from_file(path, ip) : NULL;
    if (!g) return 0;
    const int64_t a = gguf_find_key(g, "general.architecture"), k = gguf_find_key(g, "audiocpp.model_spec.family");
    const int yes = a >= 0 && gguf_get_kv_type(g, a) == GGUF_TYPE_STRING && !strcmp(gguf_get_val_str(g, a), "audiocpp") && k >= 0 &&
                    gguf_get_kv_type(g, k) == GGUF_TYPE_STRING && !strcmp(gguf_get_val_str(g, k), "stable_audio");
    gguf_free(g);
    return yes;
}

enum { W_COPY, W_F32, W_ONE_PLUS, W_FOLD };
typedef struct { T *t; int kind, src, g; } wjob;
typedef struct {
    C *ctx;
    ggml_backend_buffer_t buf;
    wjob *jobs;
    int n, cap;
    const sa_file *f;
    int missing;
    char first_missing[256];
} wset;

static T *w_add(wset *w, const char *name, int kind, enum ggml_type ty) {
    const int i = file_find(w->f, name);
    T *m = i >= 0 ? file_meta(w->f, i) : NULL;
    if (!m) {
        if (!w->missing++) snprintf(w->first_missing, sizeof(w->first_missing), "%.200s", name);
        return NULL;
    }
    T *t = ggml_new_tensor(w->ctx, kind == W_COPY ? m->type : ty, ggml_n_dims(m), m->ne);
    ggml_set_name(t, w->f->logical[i] + (strlen(w->f->logical[i]) > 120 ? strlen(w->f->logical[i]) - 120 : 0));
    if (w->n == w->cap) w->cap = w->cap ? w->cap * 2 : 1024, w->jobs = realloc(w->jobs, sizeof(wjob) * (size_t)w->cap);
    w->jobs[w->n++] = (wjob){t, kind, i, -1};
    return t;
}
static T *w_copy(wset *w, const char *name) { return w_add(w, name, W_COPY, GGML_TYPE_F32); }
static T *w_f32(wset *w, const char *name) { return w_add(w, name, W_F32, GGML_TYPE_F32); }
static T *w_one_plus(wset *w, const char *name) { return w_add(w, name, W_ONE_PLUS, GGML_TYPE_F32); }

static T *w_fold(wset *w, const char *prefix) {
    char v[256], g[256];
    snprintf(v, sizeof(v), "%.200s.weight_v", prefix), snprintf(g, sizeof(g), "%.200s.weight_g", prefix);
    T *t = w_add(w, v, W_FOLD, GGML_TYPE_F32);
    const int gi = file_find(w->f, g);
    if (t && gi < 0 && !w->missing++) snprintf(w->first_missing, sizeof(w->first_missing), "%.200s", g);
    if (t) w->jobs[w->n - 1].g = gi;
    return t;
}

static float to_f32(const void *b, enum ggml_type ty, size_t i) {
    if (ty == GGML_TYPE_F32) return ((const float *)b)[i];
    if (ty == GGML_TYPE_F16) return ggml_fp16_to_fp32(((const ggml_fp16_t *)b)[i]);
    uint32_t u = (uint32_t)((const uint16_t *)b)[i] << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int wset_load(wset *w, ggml_backend_t card, char *why, size_t why_len) {
    w->buf = ag_alloc_weights(w->ctx, card);
    if (!w->buf) { say(why, why_len, "the card has no room for Stable Audio's weights"); return -1; }
    ggml_backend_buffer_set_usage(w->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int k = 0; k < w->n; k++) {
        const wjob *j = &w->jobs[k];
        size_t nb = 0;
        void *b = file_read(w->f, j->src, &nb);
        if (!b) { say(why, why_len, "Stable Audio's file could not be read (%s)", w->f->logical[j->src]); return -1; }
        const T *m = file_meta(w->f, j->src);
        const size_t n = (size_t)ggml_nelements(m);
        if (j->kind == W_COPY) {
            ggml_backend_tensor_set(j->t, b, 0, nb);
        } else if (j->kind == W_FOLD) {
            size_t gb = 0;
            void *g = file_read(w->f, j->g, &gb);
            const int out = (int)m->ne[ggml_n_dims(m) - 1];
            const size_t inner = n / (size_t)out;
            const T *gm = file_meta(w->f, j->g);
            if (!g || (size_t)ggml_nelements(gm) != (size_t)out) { free(g), free(b); say(why, why_len, "Stable Audio's weight norm is not whole"); return -1; }
            float *f = malloc(sizeof(float) * n);
            for (int r = 0; r < out; r++) {
                double s = 0;
                for (size_t i = 0; i < inner; i++) {
                    const double x = to_f32(b, m->type, (size_t)r * inner + i);
                    s += x * x;
                }
                const float sc = (float)((double)to_f32(g, gm->type, (size_t)r) / sqrt(s));
                for (size_t i = 0; i < inner; i++) f[(size_t)r * inner + i] = to_f32(b, m->type, (size_t)r * inner + i) * sc;
            }
            ggml_backend_tensor_set(j->t, f, 0, sizeof(float) * n);
            free(f), free(g);
        } else {
            float *f = malloc(sizeof(float) * n);
            for (size_t i = 0; i < n; i++) f[i] = to_f32(b, m->type, i) + (j->kind == W_ONE_PLUS ? 1.0f : 0.0f);
            ggml_backend_tensor_set(j->t, f, 0, sizeof(float) * n);
            free(f);
        }
        free(b);
    }
    return 0;
}

typedef struct { T *w, *b; } lin_t;
typedef struct { T *pre, *post, *pre_ff, *post_ff, *q, *k, *v, *o, *gate, *up, *down; } t5l_t;
typedef struct {
    T *pre_g, *cross_g, *ff_g, *ssg;
    T *sa_qkv, *sa_out, *sa_qn, *sa_kn;
    T *ca_q, *ca_kv, *ca_out, *ca_qn, *ca_kn;
    lin_t ff_in, ff_out, loc0, loc2;
} dl_t;
typedef struct { T *alpha, *beta, *gamma; } dyt_t;
typedef struct { dyt_t pre, ffn, qn, kn; T *qkv, *out; lin_t ff_in, ff_out; } sl_t;

typedef struct {
    sa_file f;
    int card_no;
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    wset w;
    ag_vocab *vocab;
    int64_t sample_size;
    int ptok, E, depth, heads, mem, cond, local, sdepth, ssin, swin_l, swin_r, shift_min, shift_max, shift_logsnr;
    float sec_min, sec_max, smask_noise, shift_base, shift_maxs;
    int t5_L, t5_H, t5_heads, t5_D, t5_I;
    T *t5_emb, *t5_norm;
    t5l_t *t5;
    float *pad_emb, *sec_w, *sec_b;
    lin_t cond0, cond2, glob0, glob2, ts0, ts2, gce0, gce2;
    T *pre_conv, *post_conv, *proj_in, *proj_out, *memtok;
    dl_t *dl;
    T *bn_std, *new_tok, *map_w, *map_b;
    lin_t dec_in;
    sl_t *sl;
    int edepth, ewin;
    float emask_noise;
    T *e_map_w, *e_map_b, *e_new_tok, *bn_scale, *bn_bias;
    lin_t enc_out;
    sl_t *el;
    float freqs[SA_TS_DIM / 2];
    int sms, tps;
} sa_t;

static int geti_json(const jv *o, const char *k, int *out) {
    const jv *v = o ? jv_get(o, k) : NULL;
    if (!v || (v->t != J_INT && v->t != J_FLOAT)) return -1;
    *out = v->t == J_INT ? (int)v->u.i : (int)v->u.f;
    return 0;
}
static float getf_json(const jv *o, const char *k, float dflt) {
    const jv *v = o ? jv_get(o, k) : NULL;
    return !v ? dflt : v->t == J_INT ? (float)v->u.i : v->t == J_FLOAT ? (float)v->u.f : dflt;
}
static const jv *first_of(const jv *list) { return list && list->t == J_LIST && list->u.l.n ? list->u.l.a[0] : NULL; }
static int int_of(const jv *v) { return !v ? -1 : v->t == J_INT ? (int)v->u.i : v->t == J_FLOAT ? (int)v->u.f : -1; }

static void sa_close(void *p);

static size_t sa_card_bytes(const void *p) {
    const sa_t *s = p;
    return s->w.buf ? ggml_backend_buffer_get_size(s->w.buf) : 0;
}

static int read_config(sa_t *s, const char *path, char *why, size_t why_len) {
    size_t n = 0;
    const char *js = file_inside(&s->f, "model_config.json", &n);
    if (!js) { say(why, why_len, "%s holds no model_config.json", path); return -1; }
    jarena *a = jarena_new();
    char err[200];
    const jv *r = jv_from_json(a, js, n, err, sizeof(err)), *m = r ? jv_get(r, "model") : NULL;
    const jv *pt = m ? jv_get(m, "pretransform") : NULL, *ptc = pt ? jv_get(pt, "config") : NULL;
    const jv *dec = ptc ? jv_get(ptc, "decoder") : NULL, *decc = dec ? jv_get(dec, "config") : NULL;
    const jv *patch = ptc && jv_get(ptc, "pretransform") ? jv_get(jv_get(ptc, "pretransform"), "config") : NULL;
    const jv *dif = m ? jv_get(m, "diffusion") : NULL, *difc = dif ? jv_get(dif, "config") : NULL;
    const jv *shift = dif ? jv_get(dif, "sampling_distribution_shift_options") : NULL, *cond = m ? jv_get(m, "conditioning") : NULL;
    int rate = 0, chans = 0, lat = 0, ratio = 0, pch = 0, schans = 0, heads_d = 0, io = 0, cdim = 0, gdim = 0, ok = 1;
    const jv *ss = r ? jv_get(r, "sample_size") : NULL;
    s->sample_size = ss && ss->t == J_INT ? (int64_t)ss->u.i : 0;
    ok &= !geti_json(r, "sample_rate", &rate) && rate == 44100 && !geti_json(r, "audio_channels", &chans) && chans == 2;
    ok &= !geti_json(ptc, "latent_dim", &lat) && lat == 256 && !geti_json(ptc, "downsampling_ratio", &ratio) && ratio == 4096;
    ok &= !geti_json(patch, "patch_size", &pch) && pch == 256;
    ok &= !geti_json(decc, "channels", &schans) && schans == 256 && int_of(first_of(jv_get(decc, "c_mults"))) == 6 &&
          int_of(first_of(jv_get(decc, "strides"))) == 16 && !geti_json(decc, "dim_heads", &heads_d) && heads_d == 64 &&
          !geti_json(decc, "out_channels", &io) && io == 512;
    s->sdepth = int_of(first_of(jv_get(decc, "transformer_depths")));
    s->ssin = int_of(first_of(jv_get(decc, "sinusoidal_blocks")));
    const jv *sw = decc ? jv_get(decc, "sliding_window") : NULL;
    s->swin_l = sw && sw->t == J_LIST && sw->u.l.n ? int_of(sw->u.l.a[0]) * 17 : 0;
    s->swin_r = sw && sw->t == J_LIST && sw->u.l.n > 1 ? int_of(sw->u.l.a[1]) * 17 : s->swin_l;
    s->smask_noise = getf_json(decc, "mask_noise", 0.0f);
    const jv *senc = ptc ? jv_get(ptc, "encoder") : NULL, *sencc = senc ? jv_get(senc, "config") : NULL;
    int ein = 0;
    s->edepth = int_of(first_of(jv_get(sencc, "transformer_depths")));
    s->ewin = int_of(first_of(jv_get(sencc, "sliding_window"))) * 17;
    s->emask_noise = getf_json(sencc, "mask_noise", 0.0f);
    ok &= s->edepth > 0 && s->ewin > 0 && !geti_json(sencc, "in_channels", &ein) && ein == 512 && int_of(first_of(jv_get(sencc, "strides"))) == 16;
    ok &= s->sdepth > 0 && s->ssin >= 0 && s->swin_l > 0;
    ok &= !geti_json(difc, "embed_dim", &s->E) && !geti_json(difc, "depth", &s->depth) && !geti_json(difc, "num_heads", &s->heads) &&
          !geti_json(difc, "io_channels", &io) && io == 256 && !geti_json(difc, "cond_token_dim", &cdim) && !geti_json(difc, "global_cond_dim", &gdim) &&
          !geti_json(difc, "local_add_cond_dim", &s->local) && s->local == 257 && !geti_json(difc, "num_memory_tokens", &s->mem);
    ok &= s->E >= 1536 && s->heads > 0 && s->E / s->heads == 64 && s->E % s->heads == 0 && s->depth > 0 && s->mem > 0 && cdim == gdim;
    s->cond = cdim;
    s->shift_min = 256, s->shift_max = 4096, s->shift_base = 0.5f, s->shift_maxs = 1.15f, s->shift_logsnr = !shift;
    if (shift) {
        const jv *ty = jv_get(shift, "type");
        ok &= !ty || (ty->t == J_STR && ty->u.s.n == 4 && !memcmp(ty->u.s.s, "full", 4));
        const jv *us = jv_get(shift, "use_sine");
        ok &= !us || us->t != J_BOOL || !us->u.b;
        s->shift_base = getf_json(shift, "base_shift", 0.5f), s->shift_maxs = getf_json(shift, "max_shift", 1.15f);
        s->shift_min = (int)getf_json(shift, "min_length", 256), s->shift_max = (int)getf_json(shift, "max_length", 4096);
    }
    const jv *cfgs = cond ? jv_get(cond, "configs") : NULL;
    s->ptok = 0, s->sec_min = 0, s->sec_max = 0;
    for (size_t i = 0; cfgs && cfgs->t == J_LIST && i < cfgs->u.l.n; i++) {
        const jv *c = cfgs->u.l.a[i], *id = jv_get(c, "id"), *ty = jv_get(c, "type"), *cc = jv_get(c, "config");
        if (!id || id->t != J_STR || !ty || ty->t != J_STR) continue;
        if (id->u.s.n == 6 && !memcmp(id->u.s.s, "prompt", 6)) {
            ok &= ty->u.s.n == 7 && !memcmp(ty->u.s.s, "t5gemma", 7);
            geti_json(cc, "max_length", &s->ptok);
        } else if (id->u.s.n == 13 && !memcmp(id->u.s.s, "seconds_total", 13)) {
            s->sec_min = getf_json(cc, "min_val", 0), s->sec_max = getf_json(cc, "max_val", 0);
        }
    }
    ok &= s->ptok > 0 && s->sec_max > s->sec_min && s->sample_size > 0;
    const char *tj = file_inside(&s->f, "t5gemma-b-b-ul2/config.json", &n);
    const jv *t = tj ? jv_from_json(a, tj, n, err, sizeof(err)) : NULL, *enc = t ? jv_get(t, "encoder") : NULL;
    int kv = 0, qs = 0, pad = -1;
    ok &= !geti_json(enc, "num_hidden_layers", &s->t5_L) && !geti_json(enc, "hidden_size", &s->t5_H) &&
          !geti_json(enc, "num_attention_heads", &s->t5_heads) && !geti_json(enc, "num_key_value_heads", &kv) && kv == s->t5_heads &&
          !geti_json(enc, "head_dim", &s->t5_D) && !geti_json(enc, "intermediate_size", &s->t5_I) &&
          !geti_json(enc, "query_pre_attn_scalar", &qs) && qs == s->t5_D && !geti_json(t, "pad_token_id", &pad) && pad == 0;
    ok &= getf_json(enc, "attn_logit_softcapping", 0) == 50.0f && getf_json(enc, "rope_theta", 0) == 10000.0f &&
          getf_json(enc, "rms_norm_eps", 0) == 1e-6f && s->t5_H == s->cond && s->t5_heads * s->t5_D == s->t5_H;
    jarena_free(a);
    if (!ok) { say(why, why_len, "%s is a Stable Audio model other than 3 Medium; AIGearbox reads Stable Audio 3 Medium", path); return -1; }
    return 0;
}

static void *sa_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    (void)companions;
    sa_t *s = calloc(1, sizeof(*s));
    s->f.fd = -1, s->card_no = card;
    if (file_open(&s->f, path) != 0) { say(why, why_len, "%s could not be read as Stable Audio's GGUF", path); goto fail; }
    if (read_config(s, path, why, why_len) != 0) goto fail;
    {
        size_t n = 0;
        const char *tm = file_inside(&s->f, "t5gemma-b-b-ul2/tokenizer.model", &n);
        if (!tm) { say(why, why_len, "%s holds no T5Gemma tokenizer.model", path); goto fail; }
        if (!(s->vocab = ag_vocab_spiece_bytes(tm, n, "T5Gemma's tokenizer.model", why, why_len))) goto fail;
    }
    ggml_backend_dev_t dev = ag_card_dev(card);
    if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
    s->card = ggml_backend_dev_init(dev, NULL);
    s->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!s->card || !s->cpu) { say(why, why_len, "the card could not be started"); goto fail; }
    if (ag_torch_randn_card(card, &s->sms, &s->tps) != 0) { say(why, why_len, "the card's SMs could not be read, for its noise"); goto fail; }
    wset *w = &s->w;
    w->f = &s->f;
    {
        struct ggml_init_params ip = {ggml_tensor_overhead() * 4096, NULL, true};
        w->ctx = ggml_init(ip);
    }
    char p[512], q[256];
#define N(...) (snprintf(p, sizeof(p), __VA_ARGS__), p)
    s->t5_emb = w_copy(w, "t5_weights/model.encoder.embed_tokens.weight");
    s->t5_norm = w_one_plus(w, "t5_weights/model.encoder.norm.weight");
    s->t5 = calloc((size_t)s->t5_L, sizeof(t5l_t));
    for (int i = 0; i < s->t5_L; i++) {
        t5l_t *l = &s->t5[i];
        snprintf(q, sizeof(q), "t5_weights/model.encoder.layers.%d", i);
        l->pre = w_one_plus(w, N("%s.pre_self_attn_layernorm.weight", q)), l->post = w_one_plus(w, N("%s.post_self_attn_layernorm.weight", q));
        l->pre_ff = w_one_plus(w, N("%s.pre_feedforward_layernorm.weight", q)), l->post_ff = w_one_plus(w, N("%s.post_feedforward_layernorm.weight", q));
        l->q = w_copy(w, N("%s.self_attn.q_proj.weight", q)), l->k = w_copy(w, N("%s.self_attn.k_proj.weight", q));
        l->v = w_copy(w, N("%s.self_attn.v_proj.weight", q)), l->o = w_copy(w, N("%s.self_attn.o_proj.weight", q));
        l->gate = w_copy(w, N("%s.mlp.gate_proj.weight", q)), l->up = w_copy(w, N("%s.mlp.up_proj.weight", q));
        l->down = w_copy(w, N("%s.mlp.down_proj.weight", q));
    }
#define LIN(dst, name, bias) (dst.w = w_copy(w, N("model_weights/%s.weight", name)), dst.b = (bias) ? w_f32(w, N("model_weights/%s.bias", name)) : NULL)
    LIN(s->cond0, "model.model.to_cond_embed.0", 0), LIN(s->cond2, "model.model.to_cond_embed.2", 0);
    LIN(s->glob0, "model.model.to_global_embed.0", 0), LIN(s->glob2, "model.model.to_global_embed.2", 0);
    LIN(s->ts0, "model.model.to_timestep_embed.0", 1), LIN(s->ts2, "model.model.to_timestep_embed.2", 1);
    LIN(s->gce0, "model.model.transformer.global_cond_embedder.0", 1), LIN(s->gce2, "model.model.transformer.global_cond_embedder.2", 1);
    s->pre_conv = w_copy(w, "model_weights/model.model.preprocess_conv.weight");
    s->post_conv = w_copy(w, "model_weights/model.model.postprocess_conv.weight");
    s->proj_in = w_copy(w, "model_weights/model.model.transformer.project_in.weight");
    s->proj_out = w_copy(w, "model_weights/model.model.transformer.project_out.weight");
    s->memtok = w_f32(w, "model_weights/model.model.transformer.memory_tokens");
    s->dl = calloc((size_t)s->depth, sizeof(dl_t));
    for (int i = 0; i < s->depth; i++) {
        dl_t *l = &s->dl[i];
        char b[120];
        snprintf(q, sizeof(q), "model_weights/model.model.transformer.layers.%d", i);
        snprintf(b, sizeof(b), "model.model.transformer.layers.%d", i);
        l->pre_g = w_f32(w, N("%s.pre_norm.gamma", q)), l->cross_g = w_f32(w, N("%s.cross_attend_norm.gamma", q)), l->ff_g = w_f32(w, N("%s.ff_norm.gamma", q));
        l->ssg = w_f32(w, N("%s.to_scale_shift_gate", q));
        l->sa_qkv = w_copy(w, N("%s.self_attn.to_qkv.weight", q)), l->sa_out = w_copy(w, N("%s.self_attn.to_out.weight", q));
        l->sa_qn = w_f32(w, N("%s.self_attn.q_norm.gamma", q)), l->sa_kn = w_f32(w, N("%s.self_attn.k_norm.gamma", q));
        l->ca_q = w_copy(w, N("%s.cross_attn.to_q.weight", q)), l->ca_kv = w_copy(w, N("%s.cross_attn.to_kv.weight", q));
        l->ca_out = w_copy(w, N("%s.cross_attn.to_out.weight", q));
        l->ca_qn = w_f32(w, N("%s.cross_attn.q_norm.gamma", q)), l->ca_kn = w_f32(w, N("%s.cross_attn.k_norm.gamma", q));
        char nm[160];
        snprintf(nm, sizeof(nm), "%s.ff.ff.0.proj", b), LIN(l->ff_in, nm, 1);
        snprintf(nm, sizeof(nm), "%s.ff.ff.2", b), LIN(l->ff_out, nm, 1);
        snprintf(nm, sizeof(nm), "%s.to_local_embed.0", b), LIN(l->loc0, nm, 1);
        snprintf(nm, sizeof(nm), "%s.to_local_embed.2", b), LIN(l->loc2, nm, 1);
    }
    s->bn_std = w_f32(w, "model_weights/pretransform.model.bottleneck.running_std");
    LIN(s->dec_in, "pretransform.model.decoder.layers.1", 1);
    s->new_tok = w_f32(w, "model_weights/pretransform.model.decoder.layers.3.new_tokens");
    s->map_w = w_fold(w, "model_weights/pretransform.model.decoder.layers.3.mapping");
    s->map_b = w_f32(w, "model_weights/pretransform.model.decoder.layers.3.mapping.bias");
    s->sl = calloc((size_t)s->sdepth, sizeof(sl_t));
    for (int i = 0; i < s->sdepth; i++) {
        sl_t *l = &s->sl[i];
        char b[160];
        snprintf(b, sizeof(b), "pretransform.model.decoder.layers.3.transformers.%d", i);
        snprintf(q, sizeof(q), "model_weights/%s", b);
#define DYT(dst, nm) (dst.alpha = w_f32(w, N("%s.%s.alpha", q, nm)), dst.beta = w_f32(w, N("%s.%s.beta", q, nm)), dst.gamma = w_f32(w, N("%s.%s.gamma", q, nm)))
        DYT(l->pre, "pre_norm"), DYT(l->ffn, "ff_norm"), DYT(l->qn, "self_attn.q_norm"), DYT(l->kn, "self_attn.k_norm");
#undef DYT
        l->qkv = w_copy(w, N("%s.self_attn.to_qkv.weight", q)), l->out = w_copy(w, N("%s.self_attn.to_out.weight", q));
        char nm[256];
        snprintf(nm, sizeof(nm), "%s.ff.ff.0.proj", b), LIN(l->ff_in, nm, 1);
        snprintf(nm, sizeof(nm), "%s.ff.ff.2", b), LIN(l->ff_out, nm, 1);
    }
    s->e_map_w = w_fold(w, "model_weights/pretransform.model.encoder.layers.0.mapping");
    s->e_map_b = w_f32(w, "model_weights/pretransform.model.encoder.layers.0.mapping.bias");
    s->e_new_tok = w_f32(w, "model_weights/pretransform.model.encoder.layers.0.new_tokens");
    LIN(s->enc_out, "pretransform.model.encoder.layers.2", 1);
    s->bn_scale = w_f32(w, "model_weights/pretransform.model.bottleneck.scaling_factor");
    s->bn_bias = w_f32(w, "model_weights/pretransform.model.bottleneck.bias");
    s->el = calloc((size_t)s->edepth, sizeof(sl_t));
    for (int i = 0; i < s->edepth; i++) {
        sl_t *l = &s->el[i];
        char b[160];
        snprintf(b, sizeof(b), "pretransform.model.encoder.layers.0.transformers.%d", i);
        snprintf(q, sizeof(q), "model_weights/%s", b);
#define DYT(dst, nm) (dst.alpha = w_f32(w, N("%s.%s.alpha", q, nm)), dst.beta = w_f32(w, N("%s.%s.beta", q, nm)), dst.gamma = w_f32(w, N("%s.%s.gamma", q, nm)))
        DYT(l->pre, "pre_norm"), DYT(l->ffn, "ff_norm"), DYT(l->qn, "self_attn.q_norm"), DYT(l->kn, "self_attn.k_norm");
#undef DYT
        l->qkv = w_copy(w, N("%s.self_attn.to_qkv.weight", q)), l->out = w_copy(w, N("%s.self_attn.to_out.weight", q));
        char nm[256];
        snprintf(nm, sizeof(nm), "%s.ff.ff.0.proj", b), LIN(l->ff_in, nm, 1);
        snprintf(nm, sizeof(nm), "%s.ff.ff.2", b), LIN(l->ff_out, nm, 1);
    }
#undef LIN
#undef N
    if (w->missing) { say(why, why_len, "%s lacks %d of Stable Audio's tensors (%s first)", path, w->missing, w->first_missing); goto fail; }
    if (s->t5_emb->ne[0] != s->t5_H || s->memtok->ne[0] != s->E || s->memtok->ne[1] != s->mem || s->map_w->ne[0] != 1 ||
        s->map_w->ne[1] != 1536 || s->map_w->ne[2] != 512 || s->proj_in->ne[0] != 256 || s->proj_in->ne[1] != s->E) {
        say(why, why_len, "%s is a Stable Audio model whose parts are shaped otherwise than 3 Medium's", path);
        goto fail;
    }
    if (wset_load(w, s->card, why, why_len) != 0) goto fail;
    {
        const char *names[3] = {"model_weights/conditioner.conditioners.prompt.padding_embedding",
                                "model_weights/conditioner.conditioners.seconds_total.embedder.embedding.1.weight",
                                "model_weights/conditioner.conditioners.seconds_total.embedder.embedding.1.bias"};
        const size_t want[3] = {(size_t)s->cond, (size_t)s->cond * SA_TS_DIM, (size_t)s->cond};
        float **dst[3] = {&s->pad_emb, &s->sec_w, &s->sec_b};
        for (int k = 0; k < 3; k++) {
            const int i = file_find(&s->f, names[k]);
            size_t nb = 0;
            void *b = i >= 0 ? file_read(&s->f, i, &nb) : NULL;
            const T *m = i >= 0 ? file_meta(&s->f, i) : NULL;
            if (!b || (size_t)ggml_nelements(m) != want[k]) { free(b); say(why, why_len, "%s lacks %s", path, names[k]); goto fail; }
            *dst[k] = malloc(sizeof(float) * want[k]);
            for (size_t e = 0; e < want[k]; e++) (*dst[k])[e] = to_f32(b, m->type, e);
            free(b);
        }
    }
    for (int i = 0; i < SA_TS_DIM / 2; i++) {
        const float ramp = (float)i / (float)(SA_TS_DIM / 2 - 1);
        s->freqs[i] = expf(ramp * (logf(10000.0f) - logf(0.5f)) + logf(0.5f)) * 2.0f * SA_PI;
    }
    ggml_backend_t backends[2] = {s->card, s->cpu};
    s->sched = ggml_backend_sched_new(backends, NULL, 2, SA_NODES, false, true);
    return s;
fail:
    sa_close(s);
    return NULL;
}

static void sa_close(void *p) {
    sa_t *s = p;
    if (!s) return;
    if (s->sched) ggml_backend_sched_free(s->sched);
    if (s->w.buf) ggml_backend_buffer_free(s->w.buf);
    if (s->w.ctx) ggml_free(s->w.ctx);
    free(s->w.jobs);
    if (s->vocab) ag_vocab_free(s->vocab);
    file_close(&s->f);
    if (s->card) ggml_backend_free(s->card);
    if (s->cpu) ggml_backend_free(s->cpu);
    free(s->t5), free(s->dl), free(s->sl), free(s->el), free(s->pad_emb), free(s->sec_w), free(s->sec_b);
    free(s);
}

static C *g_begin(size_t nodes) {
    struct ggml_init_params ip = {ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), NULL, true};
    return ggml_init(ip);
}

static void on_card(sa_t *s, T *const *in, int n) {
    for (int i = 0; i < n; i++)
        if (in[i]) ggml_backend_sched_set_tensor_backend(s->sched, in[i], s->card);
}

static T *mm(C *c, T *w, T *x) {
    T *y = ggml_mul_mat(c, w, x);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    return y;
}
static T *lin(C *c, const lin_t *l, T *x) { return l->b ? ggml_add(c, mm(c, l->w, x), l->b) : mm(c, l->w, x); }
static T *rms(C *c, T *x, T *g, float eps) { return ggml_mul(c, ggml_rms_norm(c, x, eps), g); }
static T *rows(C *c, T *x, int64_t from, int64_t n) { return ggml_cont(c, ggml_view_2d(c, x, n, x->ne[1], x->nb[1], (size_t)from * x->nb[0])); }
static T *heads(C *c, T *x, int D) { return ggml_reshape_3d(c, x, D, x->ne[0] / D, x->ne[1]); }
static T *perm(C *c, T *x) { return ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)); }
static T *flash(C *c, T *q, T *k, T *v, T *mask, int D) {
    T *o = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f / sqrtf((float)D), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    return o;
}

static int t5_encode(sa_t *s, const int32_t *ids, const float *mask, float *out, char *why, size_t why_len) {
    const int S = s->ptok, H = s->t5_H, Hn = s->t5_heads, D = s->t5_D;
    C *c = g_begin(SA_NODES);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, SA_NODES, false);
    T *in = ggml_new_tensor_1d(c, GGML_TYPE_I32, S), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S);
    T *am = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, Hn, 1);
    ggml_set_input(in), ggml_set_input(pos), ggml_set_input(am);
    T *x = ggml_scale(c, ggml_get_rows(c, s->t5_emb, in), sqrtf((float)H));
    for (int i = 0; i < s->t5_L; i++) {
        const t5l_t *l = &s->t5[i];
        T *h = rms(c, x, l->pre, 1e-6f);
        T *q = ggml_rope_ext(c, heads(c, mm(c, l->q, h), D), pos, NULL, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        T *k = ggml_rope_ext(c, heads(c, mm(c, l->k, h), D), pos, NULL, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        T *v = heads(c, mm(c, l->v, h), D);
        T *sc = ggml_mul_mat(c, perm(c, k), ggml_permute(c, q, 0, 2, 1, 3));
        ggml_prec_set_acc(sc, GGML_PREC_F32);
        sc = ggml_scale(c, sc, 1.0f / sqrtf((float)D));
        sc = ggml_scale(c, ggml_tanh(c, ggml_scale(c, sc, 1.0f / 50.0f)), 50.0f);
        T *at = ggml_soft_max_ext(c, sc, am, 1.0f, 0.0f);
        T *vt = ggml_cont(c, ggml_transpose(c, ggml_permute(c, v, 0, 2, 1, 3)));
        T *o = ggml_mul_mat(c, vt, at);
        ggml_prec_set_acc(o, GGML_PREC_F32);
        o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), (int64_t)Hn * D, S);
        x = ggml_add(c, x, rms(c, mm(c, l->o, o), l->post, 1e-6f));
        h = rms(c, x, l->pre_ff, 1e-6f);
        h = mm(c, l->down, ggml_mul(c, ggml_gelu(c, mm(c, l->gate, h)), mm(c, l->up, h)));
        x = ggml_add(c, x, rms(c, h, l->post_ff, 1e-6f));
    }
    x = rms(c, x, s->t5_norm, 1e-6f);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    int rc = -1;
    T *const ins[] = {in, pos, am};
    on_card(s, ins, 3);
    if (!ggml_backend_sched_alloc_graph(s->sched, gf)) { say(why, why_len, "the card has no room for T5Gemma's graph"); goto done; }
    ggml_backend_tensor_set(in, ids, 0, ggml_nbytes(in));
    int32_t *pp = malloc(sizeof(int32_t) * (size_t)S);
    for (int i = 0; i < S; i++) pp[i] = i;
    ggml_backend_tensor_set(pos, pp, 0, ggml_nbytes(pos));
    free(pp);
    ggml_backend_tensor_set(am, mask, 0, ggml_nbytes(am));
    if (ggml_backend_sched_graph_compute(s->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "T5Gemma failed on the card"); goto done; }
    ggml_backend_tensor_get(x, out, 0, ggml_nbytes(x));
    rc = 0;
done:
    ggml_backend_sched_reset(s->sched);
    ggml_free(c);
    (void)H;
    return rc;
}

typedef struct {
    C *c;
    struct ggml_cgraph *gf;
    T *x, *tf, *cross, *glob, *local, *vmask, *pos, *out;
    int L, Tt;
} dit_g;

static T *d_self(sa_t *s, C *c, const dl_t *l, T *n, T *pos, T *vmask) {
    const int E = s->E, D = 64;
    T *qkv = mm(c, l->sa_qkv, n);
    T *q = rms(c, heads(c, rows(c, qkv, 0, E), D), l->sa_qn, 1e-6f), *k = rms(c, heads(c, rows(c, qkv, E, E), D), l->sa_kn, 1e-6f);
    T *v = heads(c, rows(c, qkv, 2 * E, E), D);
    T *qd = rms(c, heads(c, rows(c, qkv, 3 * E, E), D), l->sa_qn, 1e-6f), *kd = rms(c, heads(c, rows(c, qkv, 4 * E, E), D), l->sa_kn, 1e-6f);
#define ROPE(t) ggml_rope_ext(c, t, pos, NULL, 32, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f)
    q = ROPE(q), k = ROPE(k), qd = ROPE(qd), kd = ROPE(kd);
#undef ROPE
    T *vp = ggml_mul(c, ggml_permute(c, v, 0, 2, 1, 3), vmask);
    T *o = ggml_sub(c, flash(c, perm(c, q), perm(c, k), vp, NULL, D), flash(c, perm(c, qd), perm(c, kd), vp, NULL, D));
    return mm(c, l->sa_out, ggml_reshape_2d(c, o, E, n->ne[1]));
}

static T *d_cross(sa_t *s, C *c, const dl_t *l, T *n, T *cr) {
    const int E = s->E, D = 64;
    T *q2 = mm(c, l->ca_q, n), *kv = mm(c, l->ca_kv, cr);
    T *q = rms(c, heads(c, rows(c, q2, 0, E), D), l->ca_qn, 1e-6f), *qd = rms(c, heads(c, rows(c, q2, E, E), D), l->ca_qn, 1e-6f);
    T *k = rms(c, heads(c, rows(c, kv, 0, E), D), l->ca_kn, 1e-6f), *kd = rms(c, heads(c, rows(c, kv, E, E), D), l->ca_kn, 1e-6f);
    T *v = perm(c, heads(c, rows(c, kv, 2 * E, E), D));
    T *o = ggml_sub(c, flash(c, perm(c, q), perm(c, k), v, NULL, D), flash(c, perm(c, qd), perm(c, kd), v, NULL, D));
    return mm(c, l->ca_out, ggml_reshape_2d(c, o, E, n->ne[1]));
}

static void dit_build(sa_t *s, dit_g *d, int L) {
    const int E = s->E, Tt = s->mem + L;
    d->L = L, d->Tt = Tt;
    d->c = g_begin(SA_NODES);
    C *c = d->c;
    d->gf = ggml_new_graph_custom(c, SA_NODES, false);
    d->x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, L);
    d->tf = ggml_new_tensor_1d(c, GGML_TYPE_F32, SA_TS_DIM);
    d->cross = ggml_new_tensor_2d(c, GGML_TYPE_F32, s->cond, s->ptok + 1);
    d->glob = ggml_new_tensor_1d(c, GGML_TYPE_F32, s->cond);
    d->local = ggml_new_tensor_2d(c, GGML_TYPE_F32, s->local, L);
    d->vmask = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, Tt, 1);
    d->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, Tt);
    T *const ins[] = {d->x, d->tf, d->cross, d->glob, d->local, d->vmask, d->pos};
    for (int i = 0; i < 7; i++) ggml_set_input(ins[i]);
    T *pre = ggml_reshape_2d(c, s->pre_conv, 256, 256), *post = ggml_reshape_2d(c, s->post_conv, 256, 256);
    T *h = mm(c, s->proj_in, ggml_add(c, mm(c, pre, d->x), d->x));
    h = ggml_concat(c, s->memtok, h, 1);
    T *cr = mm(c, s->cond2.w, ggml_silu(c, mm(c, s->cond0.w, d->cross)));
    T *g = mm(c, s->glob2.w, ggml_silu(c, mm(c, s->glob0.w, d->glob)));
    g = ggml_add(c, g, lin(c, &s->ts2, ggml_silu(c, lin(c, &s->ts0, d->tf))));
    g = lin(c, &s->gce2, ggml_silu(c, lin(c, &s->gce0, g)));
    for (int i = 0; i < s->depth; i++) {
        const dl_t *l = &s->dl[i];
        T *ad = ggml_add(c, g, l->ssg);
#define PART(k) ggml_view_1d(c, ad, E, (size_t)(k) * E * sizeof(float))
        T *n = rms(c, h, l->pre_g, 1e-5f);
        n = ggml_add(c, ggml_mul(c, n, ggml_scale_bias(c, PART(0), 1.0f, 1.0f)), PART(1));
        T *a = ggml_mul(c, d_self(s, c, l, n, d->pos, d->vmask), ggml_sigmoid(c, ggml_scale_bias(c, PART(2), -1.0f, 1.0f)));
        h = ggml_add(c, h, a);
        h = ggml_add(c, h, d_cross(s, c, l, rms(c, h, l->cross_g, 1e-5f), cr));
        T *loc = lin(c, &l->loc2, ggml_silu(c, lin(c, &l->loc0, d->local)));
        T *hm = ggml_view_2d(c, h, E, s->mem, h->nb[1], 0), *hl = ggml_view_2d(c, h, E, L, h->nb[1], (size_t)s->mem * h->nb[1]);
        h = ggml_concat(c, hm, ggml_add(c, hl, loc), 1);
        n = rms(c, h, l->ff_g, 1e-5f);
        n = ggml_add(c, ggml_mul(c, n, ggml_scale_bias(c, PART(3), 1.0f, 1.0f)), PART(4));
        T *p = lin(c, &l->ff_in, n);
        const int64_t I = p->ne[0] / 2;
        T *f = lin(c, &l->ff_out, ggml_mul(c, rows(c, p, 0, I), ggml_silu(c, rows(c, p, I, I))));
        h = ggml_add(c, h, ggml_mul(c, f, ggml_sigmoid(c, ggml_scale_bias(c, PART(5), -1.0f, 1.0f))));
#undef PART
    }
    T *o = mm(c, s->proj_out, ggml_cont(c, ggml_view_2d(c, h, E, L, h->nb[1], (size_t)s->mem * h->nb[1])));
    d->out = ggml_add(c, o, mm(c, post, o));
    ggml_set_output(d->out);
    ggml_build_forward_expand(d->gf, d->out);
    on_card(s, ins, 7);
}

typedef struct {
    C *c;
    struct ggml_cgraph *gf;
    T *lat, *bn, *tn, *pos, *mask, *out;
    int G;
} dec_g;

static T *dyt(C *c, T *x, const dyt_t *n) { return ggml_add(c, ggml_mul(c, ggml_tanh(c, ggml_mul(c, x, n->alpha)), n->gamma), n->beta); }

static T *same_layer(C *c, const sl_t *l, T *h, T *pos, T *mask, int sinus) {
    const int E = 1536, D = 64;
    const int64_t N = h->ne[1];
    T *qkv = mm(c, l->qkv, dyt(c, h, &l->pre));
    T *q = dyt(c, heads(c, rows(c, qkv, 0, E), D), &l->qn), *k = dyt(c, heads(c, rows(c, qkv, E, E), D), &l->kn);
    T *v = perm(c, heads(c, rows(c, qkv, 2 * E, E), D));
    T *qd = dyt(c, heads(c, rows(c, qkv, 3 * E, E), D), &l->qn), *kd = dyt(c, heads(c, rows(c, qkv, 4 * E, E), D), &l->kn);
#define ROPE(t) ggml_rope_ext(c, t, pos, NULL, 32, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f)
    q = ROPE(q), k = ROPE(k), qd = ROPE(qd), kd = ROPE(kd);
#undef ROPE
    T *o = ggml_add(c, flash(c, perm(c, q), perm(c, k), v, mask, D), ggml_scale(c, flash(c, perm(c, qd), perm(c, kd), v, mask, D), -1.0f));
    h = ggml_add(c, h, mm(c, l->out, ggml_reshape_2d(c, o, E, N)));
    T *p = lin(c, &l->ff_in, dyt(c, h, &l->ffn));
    const int64_t I = p->ne[0] / 2;
    T *gt = rows(c, p, I, I);
    gt = sinus ? ggml_sin(c, ggml_scale(c, gt, SA_PI)) : ggml_silu(c, gt);
    return ggml_add(c, h, lin(c, &l->ff_out, ggml_mul(c, rows(c, p, 0, I), gt)));
}

static void dec_build(sa_t *s, dec_g *d, int G) {
    const int E = 1536, N = G * 17;
    d->G = G;
    d->c = g_begin(SA_NODES);
    C *c = d->c;
    d->gf = ggml_new_graph_custom(c, SA_NODES, false);
    d->lat = ggml_new_tensor_2d(c, GGML_TYPE_F32, G, 256);
    d->bn = ggml_new_tensor_2d(c, GGML_TYPE_F32, G, 256);
    d->tn = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, 16, G);
    d->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, N);
    d->mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, N, N);
    T *const ins[] = {d->lat, d->bn, d->tn, d->pos, d->mask};
    for (int i = 0; i < 5; i++) ggml_set_input(ins[i]);
    T *h = ggml_add(c, ggml_mul(c, d->lat, s->bn_std), ggml_scale(c, ggml_mul(c, d->bn, s->bn_std), 1e-3f));
    h = lin(c, &s->dec_in, ggml_cont(c, ggml_transpose(c, h)));
    T *nt = ggml_repeat(c, ggml_reshape_3d(c, s->new_tok, E, 1, 1), d->tn);
    if (s->smask_noise > 0) nt = ggml_add(c, nt, ggml_scale(c, d->tn, s->smask_noise));
    h = ggml_reshape_2d(c, ggml_concat(c, ggml_reshape_3d(c, h, E, 1, G), nt, 1), E, N);
    for (int i = 0; i < s->sdepth; i++) h = same_layer(c, &s->sl[i], h, d->pos, d->mask, (s->sdepth - i) < s->ssin);
    T *t3 = ggml_reshape_3d(c, h, E, 17, G);
    h = ggml_reshape_2d(c, ggml_cont(c, ggml_view_3d(c, t3, E, 16, G, t3->nb[1], t3->nb[2], t3->nb[1])), E, (int64_t)16 * G);
    h = ggml_conv_1d(c, s->map_w, ggml_cont(c, ggml_transpose(c, h)), 1, 0, 1);
    h = ggml_add(c, h, ggml_reshape_2d(c, s->map_b, 1, 512));
    h = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, h, (int64_t)16 * G, 256, 2), 1, 0, 2, 3));
    d->out = ggml_reshape_2d(c, h, (int64_t)G * 4096, 2);
    ggml_set_output(d->out);
    ggml_build_forward_expand(d->gf, d->out);
    on_card(s, ins, 5);
}

typedef struct {
    C *c;
    struct ggml_cgraph *gf;
    T *x, *tn, *pos, *mask, *out;
} enc_g;

static void enc_build(sa_t *s, enc_g *d) {
    const int E = 1536, G = SA_CHUNK, N = G * 17;
    d->c = g_begin(SA_NODES);
    C *c = d->c;
    d->gf = ggml_new_graph_custom(c, SA_NODES, false);
    d->x = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t)G * 16, 512);
    d->tn = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, 1, G);
    d->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, N);
    d->mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, N, N);
    T *const ins[] = {d->x, d->tn, d->pos, d->mask};
    for (int i = 0; i < 4; i++) ggml_set_input(ins[i]);
    T *h = ggml_add(c, ggml_conv_1d(c, s->e_map_w, d->x, 1, 0, 1), ggml_reshape_2d(c, s->e_map_b, 1, E));
    h = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, h)), E, 16, G);
    T *nt = ggml_repeat(c, ggml_reshape_3d(c, s->e_new_tok, E, 1, 1), d->tn);
    if (s->emask_noise > 0) nt = ggml_add(c, nt, ggml_scale(c, d->tn, s->emask_noise));
    h = ggml_reshape_2d(c, ggml_concat(c, h, nt, 1), E, N);
    for (int i = 0; i < s->edepth; i++) h = same_layer(c, &s->el[i], h, d->pos, d->mask, 0);
    T *t3 = ggml_reshape_3d(c, h, E, 17, G);
    h = ggml_reshape_2d(c, ggml_cont(c, ggml_view_3d(c, t3, E, 1, G, t3->nb[1], t3->nb[2], 16 * t3->nb[1])), E, G);
    h = lin(c, &s->enc_out, h);
    h = ggml_add(c, ggml_mul(c, h, ggml_reshape_2d(c, s->bn_scale, 256, 1)), ggml_reshape_2d(c, s->bn_bias, 256, 1));
    d->out = ggml_div(c, h, ggml_repeat(c, s->bn_std, h));
    ggml_set_output(d->out);
    ggml_build_forward_expand(d->gf, d->out);
    on_card(s, ins, 4);
}

static int encode_piece(sa_t *s, const float *pcm, int64_t frames, int64_t L, uint64_t seed, uint64_t *offset, float *out, char *why,
                        size_t why_len) {
    const int G = SA_CHUNK, N = G * 17, PC = G * 16;
    const int64_t P = L * 16, total = L * 4096;
    int64_t starts[4096];
    int ns = 0;
    if (L <= G) starts[ns++] = 0;
    else {
        for (int64_t st = 0; st <= L - G && ns < 4095; st += G - SA_OVERLAP) starts[ns++] = st;
        if (starts[ns - 1] != L - G) starts[ns++] = L - G;
    }
    enc_g d = {0};
    enc_build(s, &d);
    int rc = -1;
    float *x = malloc(sizeof(float) * 512 * (size_t)PC), *tn = malloc(sizeof(float) * (size_t)G * 1536), *e = malloc(sizeof(float) * 256 * (size_t)G);
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)N);
    ggml_fp16_t *mask = malloc(sizeof(ggml_fp16_t) * (size_t)N * N);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < N; q++) {
        pos[q] = q;
        for (int k = 0; k < N; k++) mask[(size_t)q * N + k] = k >= q - s->ewin && k <= q + s->ewin ? zero : ninf;
    }
    memset(out, 0, sizeof(float) * 256 * (size_t)L);
    if (!ggml_backend_sched_alloc_graph(s->sched, d.gf)) { say(why, why_len, "the card has no room for the encoder's graph"); goto done; }
    for (int ci = 0; ci < ns; ci++) {
        const int64_t st = starts[ci];
        for (int l = 0; l < PC; l++) {
            const int64_t src = st * 16 + l;
            for (int ch = 0; ch < 2; ch++)
                for (int p = 0; p < 256; p++) {
                    const int64_t f = src * 256 + p;
                    x[(size_t)(ch * 256 + p) * PC + l] = src < P && f < frames && f < total ? pcm[(size_t)f * 2 + ch] : 0.0f;
                }
        }
        if (s->emask_noise > 0) {
            if (ag_torch_randn(seed, *offset, s->sms, s->tps, tn, (size_t)G * 1536, why, why_len) != 0) goto done;
            *offset += ag_torch_randn_blocks((uint64_t)G * 1536, s->sms, s->tps);
        } else memset(tn, 0, sizeof(float) * (size_t)G * 1536);
        ggml_backend_tensor_set(d.x, x, 0, ggml_nbytes(d.x));
        ggml_backend_tensor_set(d.tn, tn, 0, ggml_nbytes(d.tn));
        ggml_backend_tensor_set(d.pos, pos, 0, ggml_nbytes(d.pos));
        ggml_backend_tensor_set(d.mask, mask, 0, ggml_nbytes(d.mask));
        if (ggml_backend_sched_graph_compute(s->sched, d.gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the encoder failed on the card"); goto done; }
        ggml_backend_tensor_get(d.out, e, 0, ggml_nbytes(d.out));
        const int first = ci == 0, last = ci == ns - 1;
        const int64_t at = (last && L > G) ? L - G : st, lo = first ? 0 : SA_OVERLAP / 2, hi = last ? G : G - SA_OVERLAP / 2;
        for (int ch = 0; ch < 256; ch++)
            for (int64_t t = lo; t < hi; t++)
                if (at + t < L) out[(size_t)ch * L + at + t] = e[(size_t)t * 256 + ch];
    }
    rc = 0;
done:
    ggml_backend_sched_reset(s->sched);
    ggml_free(d.c);
    free(x), free(tn), free(e), free(pos), free(mask);
    return rc;
}

static float shift_full(const sa_t *s, float t, int64_t len) {
    if (s->shift_logsnr) {
        const int64_t cl = len > 1 ? len : 1;
        const float log2_ratio = log2f((float)cl / 2000.0f), start = -6.2f - 0.0f * log2_ratio, logsnr = 2.0f - t * (2.0f - start);
        const float out = 1.0f / (1.0f + expf(logsnr));
        return t <= 0.0f ? 0.0f : t >= 1.0f ? 1.0f : out;
    }
    if (t <= 0.0f) return 0.0f;
    if (t >= 1.0f) return 1.0f;
    int64_t cl = len < s->shift_min ? s->shift_min : len;
    if (cl > s->shift_max) cl = s->shift_max;
    const float ratio = ((float)cl - (float)s->shift_min) / ((float)s->shift_max - (float)s->shift_min);
    const float mu = -(s->shift_base + (s->shift_maxs - s->shift_base) * ratio), e = expf(mu), odds = 1.0f / (1.0f - t) - 1.0f;
    return 1.0f - e / (e + odds);
}

typedef struct {
    int64_t L;
    float seconds;
    const float *keep;
    const float *kept;
    float smax;
} pass_ask;

static void conditions(const sa_t *s, const float *t5out, const int32_t *mask_ids, int ntok, float seconds, float *cross, float *glob) {
    const int Cd = s->cond;
    float cl = seconds < s->sec_min ? s->sec_min : seconds > s->sec_max ? s->sec_max : seconds;
    const float norm = (cl - s->sec_min) / (s->sec_max - s->sec_min);
    float ff[SA_TS_DIM];
    for (int i = 0; i < SA_TS_DIM / 2; i++) {
        const float ramp = (float)i / (float)(SA_TS_DIM / 2 - 1);
        const float freq = expf(ramp * (logf(10000.0f) - logf(0.5f)) + logf(0.5f));
        const float arg = norm * freq * 2.0f * SA_PI;
        ff[i] = cosf(arg), ff[SA_TS_DIM / 2 + i] = sinf(arg);
    }
    for (int t = 0; t < s->ptok; t++) memcpy(cross + (size_t)t * Cd, t < ntok && mask_ids[t] ? t5out + (size_t)t * Cd : s->pad_emb, sizeof(float) * Cd);
    float *sec = cross + (size_t)s->ptok * Cd;
    for (int o = 0; o < Cd; o++) {
        float sum = s->sec_b[o];
        for (int i = 0; i < SA_TS_DIM; i++) sum += s->sec_w[(size_t)o * SA_TS_DIM + i] * ff[i];
        sec[o] = sum, glob[o] = sum;
    }
}

static int64_t frames_for(const sa_t *s, float seconds) {
    int64_t target = (int64_t)((seconds + SA_PAD_SECONDS) * 44100.0f);
    target = (target + 4095) / 4096 * 4096;
    target = (target + 8191) / 8192 * 8192;
    if (target > s->sample_size) target = s->sample_size;
    return target / 4096;
}

static int draw_noise(sa_t *s, int64_t L, uint64_t seed, uint64_t *offset, float *lat, const char *dump, char *why, size_t why_len) {
    const int64_t n = 256 * L;
    if (ag_torch_randn(seed, *offset, s->sms, s->tps, lat, (size_t)n, why, why_len) != 0) return -1;
    *offset += ag_torch_randn_blocks((uint64_t)n, s->sms, s->tps);
    if (dump) {
        const int64_t sh[2] = {256, L};
        ag_paint_dump(dump, "noise", lat, sh, 2);
    }
    return 0;
}

static int dit_pass(sa_t *s, const pass_ask *pa, const float *cross, const float *glob, uint64_t seed, uint64_t *offset, float *lat,
                    const char *dump, char *why, size_t why_len) {
    const int64_t L = pa->L, Tt = s->mem + L, n = 256 * L;
    const int64_t eff = (int64_t)(pa->seconds * 44100.0f + 4095) / 4096 > 0 ? ((int64_t)(pa->seconds * 44100.0f) + 4095) / 4096 : 0;
    float sched_[SA_STEPS + 1];
    for (int i = 0; i <= SA_STEPS; i++) sched_[i] = shift_full(s, pa->smax * (1.0f - (float)i / (float)SA_STEPS), eff);
    sched_[0] = pa->smax, sched_[SA_STEPS] = 0.0f;
    const int64_t valid = ((int64_t)(pa->seconds * 44100.0f) + 4095) / 4096 + (int64_t)(SA_PAD_SECONDS * 44100.0f / 4096.0f);
    float *vm = malloc(sizeof(float) * (size_t)Tt), *x = malloc(sizeof(float) * (size_t)n), *v = malloc(sizeof(float) * (size_t)n);
    float *loc = calloc((size_t)(s->local * L), sizeof(float)), *noise = malloc(sizeof(float) * (size_t)n);
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)Tt);
    for (int64_t t = 0; t < Tt; t++) vm[t] = t < s->mem ? 1.0f : (t - s->mem) < valid ? 1.0f : 0.0f, pos[t] = (int32_t)t;
    if (pa->keep)
        for (int64_t t = 0; t < L; t++) {
            loc[t * s->local] = pa->keep[t];
            for (int ch = 0; ch < 256; ch++) loc[t * s->local + 1 + ch] = pa->kept[(size_t)ch * L + t] * pa->keep[t];
        }
    dit_g d = {0};
    dit_build(s, &d, (int)L);
    int rc = -1;
    if (!ggml_backend_sched_alloc_graph(s->sched, d.gf)) { say(why, why_len, "the card has no room for a %.0f-second pass of the DiT", pa->seconds); goto done; }
    for (int step = 0; step < SA_STEPS; step++) {
        ggml_backend_tensor_set(d.cross, cross, 0, ggml_nbytes(d.cross));
        ggml_backend_tensor_set(d.glob, glob, 0, ggml_nbytes(d.glob));
        ggml_backend_tensor_set(d.local, loc, 0, ggml_nbytes(d.local));
        ggml_backend_tensor_set(d.vmask, vm, 0, ggml_nbytes(d.vmask));
        ggml_backend_tensor_set(d.pos, pos, 0, ggml_nbytes(d.pos));
        const float sigma = sched_[step], next = sched_[step + 1];
        for (int64_t t = 0; t < L; t++)
            for (int ch = 0; ch < 256; ch++) x[t * 256 + ch] = lat[(size_t)ch * L + t];
        float tf[SA_TS_DIM];
        for (int i = 0; i < SA_TS_DIM / 2; i++) {
            const float arg = sigma * s->freqs[i];
            tf[i] = cosf(arg), tf[SA_TS_DIM / 2 + i] = sinf(arg);
        }
        ggml_backend_tensor_set(d.x, x, 0, ggml_nbytes(d.x));
        ggml_backend_tensor_set(d.tf, tf, 0, ggml_nbytes(d.tf));
        if (ggml_backend_sched_graph_compute(s->sched, d.gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the DiT failed on the card"); goto done; }
        ggml_backend_tensor_get(d.out, v, 0, ggml_nbytes(d.out));
        if (dump && step == 0) {
            const int64_t sh[2] = {L, 256};
            ag_paint_dump(dump, "step0_v", v, sh, 2);
        }
        if (getenv("AG_SA_STEPS")) {
            double sv = 0, sl = 0, mv = 0;
            for (int64_t i = 0; i < n; i++) sv += (double)v[i] * v[i], sl += (double)lat[i] * lat[i], mv = fmax(mv, fabs(v[i]));
            fprintf(stderr, "AG_SA_STEPS step %d sigma %.4f next %.4f: latent rms %.4f, velocity rms %.4f max %.3f\n", step, sigma, next,
                    sqrt(sl / n), sqrt(sv / n), mv);
        }
        if (ag_torch_randn(seed, *offset, s->sms, s->tps, noise, (size_t)n, why, why_len) != 0) goto done;
        *offset += ag_torch_randn_blocks((uint64_t)n, s->sms, s->tps);
        for (int ch = 0; ch < 256; ch++)
            for (int64_t t = 0; t < L; t++) {
                const size_t i = (size_t)ch * L + t;
                const float den = lat[i] - sigma * v[t * 256 + ch];
                lat[i] = (1.0f - next) * den + next * noise[i];
                if (!isfinite(lat[i])) { say(why, why_len, "the DiT's latent went non-finite at step %d", step); goto done; }
            }
    }
    rc = 0;
done:
    ggml_backend_sched_reset(s->sched);
    ggml_free(d.c);
    free(vm), free(x), free(v), free(loc), free(noise), free(pos);
    return rc;
}

static int decode(sa_t *s, const float *lat, int64_t L, uint64_t seed, uint64_t *offset, float *pcm, char *why, size_t why_len) {
    const int G = L > SA_CHUNK ? SA_CHUNK : (int)L, N = G * 17;
    const int64_t total = L * 4096, fpc = (int64_t)G * 4096;
    int64_t starts[4096];
    int ns = 0;
    if (L <= SA_CHUNK) starts[ns++] = 0;
    else {
        for (int64_t st = 0; st <= L - SA_CHUNK && ns < 4095; st += SA_CHUNK - SA_OVERLAP) starts[ns++] = st;
        if (starts[ns - 1] != L - SA_CHUNK) starts[ns++] = L - SA_CHUNK;
    }
    dec_g d = {0};
    dec_build(s, &d, G);
    int rc = -1;
    float *cl = malloc(sizeof(float) * 256 * G), *bn = malloc(sizeof(float) * 256 * G), *src = malloc(sizeof(float) * 256 * G);
    float *tn = malloc(sizeof(float) * (size_t)G * 16 * 1536), *out = malloc(sizeof(float) * 2 * (size_t)fpc);
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)N);
    ggml_fp16_t *mask = malloc(sizeof(ggml_fp16_t) * (size_t)N * N);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < N; q++) {
        pos[q] = q;
        for (int k = 0; k < N; k++) mask[(size_t)q * N + k] = k >= q - s->swin_l && k <= q + s->swin_r ? zero : ninf;
    }
    if (!ggml_backend_sched_alloc_graph(s->sched, d.gf)) { say(why, why_len, "the card has no room for the decoder's graph"); goto done; }
    for (int ci = 0; ci < ns; ci++) {
        ggml_backend_tensor_set(d.pos, pos, 0, ggml_nbytes(d.pos));
        ggml_backend_tensor_set(d.mask, mask, 0, ggml_nbytes(d.mask));
        const int64_t st = starts[ci], srcn = L - st < G ? L - st : G;
        for (int ch = 0; ch < 256; ch++)
            for (int t = 0; t < G; t++) cl[(size_t)ch * G + t] = st + t < L ? lat[(size_t)ch * L + st + t] : 0.0f;
        if (ag_torch_randn(seed, *offset, s->sms, s->tps, src, (size_t)(256 * srcn), why, why_len) != 0) goto done;
        *offset += ag_torch_randn_blocks((uint64_t)(256 * srcn), s->sms, s->tps);
        memset(bn, 0, sizeof(float) * 256 * G);
        for (int ch = 0; ch < 256; ch++)
            for (int64_t t = 0; t < srcn; t++) bn[(size_t)ch * G + t] = src[(size_t)ch * srcn + t];
        if (ag_torch_randn(seed, *offset, s->sms, s->tps, tn, (size_t)G * 16 * 1536, why, why_len) != 0) goto done;
        *offset += ag_torch_randn_blocks((uint64_t)G * 16 * 1536, s->sms, s->tps);
        ggml_backend_tensor_set(d.lat, cl, 0, ggml_nbytes(d.lat));
        ggml_backend_tensor_set(d.bn, bn, 0, ggml_nbytes(d.bn));
        ggml_backend_tensor_set(d.tn, tn, 0, ggml_nbytes(d.tn));
        if (ggml_backend_sched_graph_compute(s->sched, d.gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the decoder failed on the card"); goto done; }
        ggml_backend_tensor_get(d.out, out, 0, ggml_nbytes(d.out));
        const int first = ci == 0, last = ci == ns - 1;
        const int64_t at = (L > SA_CHUNK && last) ? total - fpc : st * 4096;
        const int64_t lo = first ? 0 : (SA_OVERLAP / 2) * 4096, hi = last ? fpc : fpc - (SA_OVERLAP / 2) * 4096;
        for (int ch = 0; ch < 2; ch++)
            for (int64_t f = lo; f < hi; f++)
                if (at + f >= 0 && at + f < total) pcm[(size_t)ch * total + at + f] = out[(size_t)ch * fpc + f];
    }
    rc = 0;
done:
    ggml_backend_sched_reset(s->sched);
    ggml_free(d.c);
    free(cl), free(bn), free(src), free(tn), free(out), free(pos), free(mask);
    return rc;
}

static int sa_compose(void *p, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    sa_t *s = p;
    const double t0 = now_ms();
    const int join = ask->audio && ask->audio_frames > 0 && ask->audio_mode == AG_COMPOSE_JOIN;
    const float seconds = join ? (float)ask->audio_frames / 44100.0f : ask->seconds > 0 ? ask->seconds : 30.0f;
    if (seconds < 1.0f || seconds > SA_MAX_SECONDS) { say(why, why_len, "a tune is 1 to 600 seconds long"); return -1; }
    if (ask->style) { say(why, why_len, "Stable Audio takes no example of a sound; ACE-Step does"); return -1; }
    if (ask->audio && ask->audio_mode != AG_COMPOSE_CONTINUE && ask->audio_mode != AG_COMPOSE_REWORK && !join) {
        say(why, why_len, "Stable Audio continues, reworks or joins pieces of one's own; redoing a stretch, adding parts and pulling one out are "
            "ACE-Step's, and it takes no piece any other way");
        return -1;
    }
    const uint64_t seed = (uint64_t)ask->seed;
    const int S = s->ptok, H = s->t5_H;
    int32_t *ids = calloc((size_t)S, sizeof(int32_t)), *on = calloc((size_t)S, sizeof(int32_t));
    const int want = ag_vocab_tokenize(s->vocab, caption, strlen(caption), 0, NULL, 0);
    int32_t *all = malloc(sizeof(int32_t) * (size_t)(want > 0 ? want : 1));
    ag_vocab_tokenize(s->vocab, caption, strlen(caption), 0, all, want);
    const int ntok = want < S ? want : S;
    for (int i = 0; i < ntok; i++) ids[i] = all[i], on[i] = 1;
    free(all);
    float *am = malloc(sizeof(float) * (size_t)S * S * s->t5_heads);
    for (int h = 0; h < s->t5_heads; h++)
        for (int q = 0; q < S; q++)
            for (int k = 0; k < S; k++) am[((size_t)h * S + q) * S + k] = on[k] ? 0.0f : -1.0e9f;
    float *t5o = malloc(sizeof(float) * (size_t)H * S), *cross = malloc(sizeof(float) * (size_t)s->cond * (S + 1)), *glob = malloc(sizeof(float) * s->cond);
    float *lat = NULL, *pcm = NULL, *kept = NULL, *keep = NULL, *whole = NULL, *enc = NULL;
    int rc = -1;
    if (t5_encode(s, ids, am, t5o, why, why_len) != 0) goto done;
    const double t_words = now_ms();
    if (ask->dump) {
        const int64_t sh[2] = {S, H};
        ag_paint_dump(ask->dump, "t5", t5o, sh, 2);
    }
    const int64_t Lmax = s->sample_size / 4096, Lwant = frames_for(s, seconds) <= Lmax && seconds + SA_PAD_SECONDS <= (float)Lmax * 4096.0f / 44100.0f
                                                         ? frames_for(s, seconds)
                                                         : ((int64_t)((seconds + SA_PAD_SECONDS) * 44100.0f) + 8191) / 8192 * 2;
    const int cont = ask->audio && ask->audio_frames > 0 && ask->audio_mode == AG_COMPOSE_CONTINUE;
    const int rework = ask->audio && ask->audio_frames > 0 && ask->audio_mode == AG_COMPOSE_REWORK;
    const int64_t known = cont ? (int64_t)ask->audio_frames / 4096 : 0, ctx = Lmax / 3;
    if (cont && known >= Lwant - (int64_t)(SA_PAD_SECONDS * 44100.0f / 4096.0f)) { say(why, why_len, "a piece is continued by a tune longer than it"); goto done; }
    if (rework && !(ask->strength >= 0.0f && ask->strength <= 1.0f)) { say(why, why_len, "strength is how far a piece is reworked, from 0 to 1"); goto done; }
    if (join && Lwant > Lmax) {
        say(why, why_len, "Stable Audio joins pieces up to %.0f seconds in all, the stretches between them counted; ACE-Step joins up to 600",
            (double)Lmax * 4096.0 / 44100.0 - SA_PAD_SECONDS);
        goto done;
    }
    if (join && (ask->gaps < 1 || ask->gaps > AG_COMPOSE_PIECES - 1)) { say(why, why_len, "a join has 1 to %d stretches", AG_COMPOSE_PIECES - 1); goto done; }
    uint64_t offset = 0;
    whole = calloc((size_t)256 * Lwant, sizeof(float));
    lat = malloc(sizeof(float) * 256 * (size_t)Lmax), kept = calloc((size_t)256 * Lmax, sizeof(float)), keep = calloc((size_t)Lmax, sizeof(float));
    for (int64_t pass = 0, have = known; pass == 0 || have < Lwant; pass++) {
        const int64_t from = have > ctx ? have - ctx : 0, inwin = have - from;
        const float left = seconds - (float)((double)from * 4096.0 / 44100.0);
        const int last = frames_for(s, left) <= Lmax && left + SA_PAD_SECONDS <= (float)((double)Lmax * 4096.0 / 44100.0);
        const int64_t L = last ? frames_for(s, left) : Lmax;
        const float told = last ? left : s->sec_max;
        const char *dump = pass ? NULL : ask->dump;
        conditions(s, t5o, on, ntok, told, cross, glob);
        if (!pass && getenv("AG_SA_CROSS")) {
            FILE *cf = fopen(getenv("AG_SA_CROSS"), "rb");
            const size_t got = cf ? fread(cross, sizeof(float), (size_t)s->cond * (S + 1), cf) : 0;
            if (cf) fclose(cf);
            fprintf(stderr, "AG_SA proof: the condition taken from %s (%zu values)\n", getenv("AG_SA_CROSS"), got);
        }
        if (dump) {
            const int64_t shc[2] = {S + 1, s->cond}, shg[2] = {1, s->cond};
            ag_paint_dump(dump, "cross", cross, shc, 2), ag_paint_dump(dump, "global", glob, shg, 2);
        }
        if (draw_noise(s, L, seed, &offset, lat, dump, why, why_len) != 0) goto done;
        if (!pass && ask->audio && ask->audio_frames > 0) {
            const int64_t Le = cont && Lwant > Lmax && known + SA_CHUNK < Lwant ? known + SA_CHUNK : Lwant;
            enc = calloc((size_t)256 * Lwant, sizeof(float));
            float *e = Le == Lwant ? enc : malloc(sizeof(float) * 256 * (size_t)Le);
            if (encode_piece(s, ask->audio, ask->audio_frames, Le, seed, &offset, e, why, why_len) != 0) { if (e != enc) free(e); goto done; }
            if (e != enc) {
                for (int ch = 0; ch < 256; ch++) memcpy(enc + (size_t)ch * Lwant, e + (size_t)ch * Le, sizeof(float) * (size_t)Le);
                free(e);
            }
            if (dump) {
                const int64_t sh[2] = {256, Lwant};
                ag_paint_dump(dump, "piece", enc, sh, 2);
            }
            for (int ch = 0; cont && ch < 256; ch++) memcpy(whole + (size_t)ch * Lwant, enc + (size_t)ch * Lwant, sizeof(float) * (size_t)known);
        }
        float smax = 1.0f;
        if (rework) {
            smax = ask->strength;
            for (int ch = 0; ch < 256; ch++)
                for (int64_t t = 0; t < L; t++) {
                    const size_t i = (size_t)ch * L + t;
                    const float init = from + t < Lwant ? enc[(size_t)ch * Lwant + from + t] : 0.0f;
                    lat[i] = init * (1.0f - smax) + lat[i] * smax;
                }
        }
        memset(kept, 0, sizeof(float) * 256 * (size_t)L), memset(keep, 0, sizeof(float) * (size_t)L);
        for (int64_t t = 0; t < inwin; t++) {
            keep[t] = 1.0f;
            for (int ch = 0; ch < 256; ch++) kept[(size_t)ch * L + t] = whole[(size_t)ch * Lwant + from + t];
        }
        for (int64_t t = 0; join && t < L && t < Lwant; t++) {
            int in_gap = (t + 1) * 4096 > ask->audio_frames;
            for (int g = 0; g < ask->gaps; g++)
                in_gap |= t * 4096 < (int64_t)(ask->gap_to[g] * 44100.0f) && (t + 1) * 4096 > (int64_t)(ask->gap_from[g] * 44100.0f);
            keep[t] = in_gap ? 0.0f : 1.0f;
            for (int ch = 0; ch < 256; ch++) kept[(size_t)ch * L + t] = enc[(size_t)ch * Lwant + t] * keep[t];
        }
        pass_ask pa = {L, told, inwin || join ? keep : NULL, inwin || join ? kept : NULL, smax};
        if (dit_pass(s, &pa, cross, glob, seed, &offset, lat, dump, why, why_len) != 0) goto done;
        if (ask->dump) {
            char nm[32];
            snprintf(nm, sizeof(nm), "pass%d", (int)pass);
            const int64_t sh[2] = {256, L};
            ag_paint_dump(ask->dump, nm, lat, sh, 2);
        }
        const int64_t upto = from + L < Lwant ? L : Lwant - from, fade = inwin > SA_XFADE ? inwin - SA_XFADE : 0;
        for (int ch = 0; ch < 256; ch++)
            for (int64_t t = inwin ? fade : 0; t < upto; t++) {
                float *w = &whole[(size_t)ch * Lwant + from + t];
                const float v = lat[(size_t)ch * L + t];
                if (t < inwin) {
                    const float a = ((float)(t - fade) + 0.5f) / (float)(inwin - fade);
                    *w = (1.0f - a) * *w + a * v;
                } else *w = v;
            }
        have = last ? Lwant : from + upto;
    }
    const double t_dit = now_ms();
    if (ask->dump) {
        const int64_t sh[2] = {256, Lwant};
        ag_paint_dump(ask->dump, "latent", whole, sh, 2);
    }
    const int64_t total = Lwant * 4096;
    pcm = calloc((size_t)2 * total, sizeof(float));
    if (decode(s, whole, Lwant, seed, &offset, pcm, why, why_len) != 0) goto done;
    const int64_t valid = ((int64_t)(seconds * 44100.0f) + 4095) / 4096 + (int64_t)(SA_PAD_SECONDS * 44100.0f / 4096.0f);
    for (int ch = 0; ch < 2; ch++)
        for (int64_t f = 0; f < total; f++) {
            float *x = &pcm[(size_t)ch * total + f];
            int64_t lt = f / 4096;
            if (lt > Lwant - 1) lt = Lwant - 1;
            *x *= lt < valid ? 1.0f : 0.0f;
            if (!isfinite(*x)) { say(why, why_len, "the decoder made a sample that is not finite"); goto done; }
            *x = *x < -1.0f ? -1.0f : *x > 1.0f ? 1.0f : *x;
        }
    if (cont) {
        const int64_t seam = known * 4096, xf = (int64_t)SA_XFADE * 4096 < seam ? (int64_t)SA_XFADE * 4096 : seam;
        for (int ch = 0; ch < 2; ch++)
            for (int64_t f = 0; f < seam && f < total && f < ask->audio_frames; f++) {
                const float o = ask->audio[(size_t)f * 2 + ch], a = f < seam - xf ? 0.0f : ((float)(f - (seam - xf)) + 0.5f) / (float)xf;
                float *x = &pcm[(size_t)ch * total + f];
                *x = (1.0f - a) * o + a * *x;
            }
    }
    if (join) {
        int64_t ps = 0;
        for (int g = 0; g <= ask->gaps; g++) {
            const int64_t gs = g < ask->gaps ? (int64_t)(ask->gap_from[g] * 44100.0f) / 4096 * 4096 : ask->audio_frames;
            const int64_t pe = gs < ask->audio_frames ? gs : ask->audio_frames, len = pe - ps, xf = len / 4 < 44100 ? len / 4 : 44100;
            for (int ch = 0; ch < 2 && xf > 0; ch++)
                for (int64_t f = ps; f < pe && f < total; f++) {
                    const int64_t dl = g ? f - ps : INT64_MAX, dr = g < ask->gaps ? pe - 1 - f : INT64_MAX, d = dl < dr ? dl : dr;
                    const float a = d >= xf ? 0.0f : 1.0f - ((float)d + 0.5f) / (float)xf;
                    float *x = &pcm[(size_t)ch * total + f];
                    *x = (1.0f - a) * ask->audio[(size_t)f * 2 + ch] + a * *x;
                }
            if (g < ask->gaps) ps = (((int64_t)(ask->gap_to[g] * 44100.0f) + 4095) / 4096) * 4096;
        }
    }
    int64_t keep_n = (int64_t)(seconds * 44100.0f);
    if (keep_n > total) keep_n = total;
    out->pcm = malloc(sizeof(float) * 2 * (size_t)keep_n), out->n = (int)keep_n, out->rate = 44100, out->round = 1;
    memcpy(out->pcm, pcm, sizeof(float) * (size_t)keep_n);
    memcpy(out->pcm + keep_n, pcm + total, sizeof(float) * (size_t)keep_n);
    if (getenv("AG_COMPOSE_TIMES"))
        fprintf(stderr, "AG_COMPOSE_TIMES %.0f ms: the words %.0f, %d steps %.0f, the decoder %.0f (%.0f s, %d tokens, %lld frames)\n", now_ms() - t0,
                t_words - t0, SA_STEPS, t_dit - t_words, now_ms() - t_dit, seconds, ntok, (long long)Lwant);
    rc = 0;
done:
    free(ids), free(on), free(am), free(t5o), free(cross), free(glob), free(lat), free(pcm), free(kept), free(keep), free(whole), free(enc);
    return rc;
}

const ag_compose_family ag_compose_stableaudio = {"stable_audio", is_stableaudio, sa_open, sa_compose, sa_card_bytes, sa_close, NULL};
