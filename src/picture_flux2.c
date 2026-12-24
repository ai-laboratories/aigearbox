#define _GNU_SOURCE
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/loader.h"
#include "card_ram.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "model_internal.h"
#include "picture_internal.h"
#include "picture_parts.h"

#define FX_NODES 32768
#define FX_TXT_LEN 512
#define FX_PAD 151643
#define FX_THETA 2000.0f
#define FX_AXIS 32
#define FX_EPS 1e-6f

typedef struct ggml_tensor T;
typedef struct ggml_context C;

static const int FX_TE_LAYERS[3] = {9, 18, 27};

typedef struct {
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    pp_gfile dit;
    pp_qwen3 te;
    pp_vae vae;
    int hidden, heads, head_dim, doubles, singles, in_ch, ctx_dim, mlp;
} flux2_t;

static T *DW(flux2_t *f, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static T *DW(flux2_t *f, const char *fmt, ...) {
    char n[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(n, sizeof(n), fmt, ap);
    va_end(ap);
    return ggml_get_tensor(f->dit.ctx, n);
}

static int ends(const char *s, const char *tail) {
    const size_t a = strlen(s), b = strlen(tail);
    return a >= b && !strcmp(s + a - b, tail);
}

static int fx_wide(const char *name, const T *t) {
    (void)t;
    return ends(name, "query_norm.scale") || ends(name, "key_norm.scale");
}

static void fx_fix(const char *name, const T *t, char *data) {
    const int hd = 128;
    if (ends(name, "_attn.qkv.weight") || ends(name, ".linear1.weight")) {
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        const int64_t qk_rows = 2 * t->ne[0];
        char *tmp = malloc(row * (size_t)hd);
        for (int64_t h0 = 0; h0 < qk_rows; h0 += hd) {
            for (int j = 0; j < hd / 2; j++) {
                memcpy(tmp + row * (size_t)j, data + row * (size_t)(h0 + 2 * j), row);
                memcpy(tmp + row * (size_t)(hd / 2 + j), data + row * (size_t)(h0 + 2 * j + 1), row);
            }
            memcpy(data + row * (size_t)h0, tmp, row * (size_t)hd);
        }
        free(tmp);
    } else if ((ends(name, "query_norm.scale") || ends(name, "key_norm.scale")) && t->type == GGML_TYPE_F32 && t->ne[0] == hd) {
        float *w = (float *)data, tmp[128];
        for (int j = 0; j < hd / 2; j++) tmp[j] = w[2 * j], tmp[hd / 2 + j] = w[2 * j + 1];
        memcpy(w, tmp, sizeof(tmp));
    }
}

static int is_flux2(const char *path) {
    struct gguf_init_params ip = {true, NULL};
    struct gguf_context *g = ag_file_is_gguf(path) ? gguf_init_from_file(path, ip) : NULL;
    if (!g) return 0;
    const int its = gguf_find_tensor(g, "double_stream_modulation_img.lin.weight") >= 0 && gguf_find_tensor(g, "single_stream_modulation.lin.weight") >= 0 &&
                    gguf_find_tensor(g, "txt_in.weight") >= 0 && gguf_find_tensor(g, "double_blocks.0.img_attn.qkv.weight") >= 0;
    gguf_free(g);
    return its;
}

static void fx_close(void *p);

static void *fx_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    flux2_t *f = calloc(1, sizeof(*f));
    char te[4096], vae[4400];
    if (!companions || pp_companions_find(companions, te, sizeof(te), vae, sizeof(vae)) != 0) {
        pp_say(why, why_len, "FLUX.2 klein's text encoder (Qwen3, a GGUF) and its VAE (FLUX.2's, a safetensors) are not beside it (%s)",
               companions ? companions : "no companions");
        goto fail;
    }
    ggml_backend_dev_t dev = ag_card_dev(card);
    if (!dev) { pp_say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
    f->card = ggml_backend_dev_init(dev, NULL);
    f->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!f->card || !f->cpu) { pp_say(why, why_len, "the card could not be started"); goto fail; }
    if (pp_qwen3_open(&f->te, te, f->card, why, why_len) != 0) goto fail;
    if (pp_gfile_open(&f->dit, path, f->card, NULL, fx_wide, fx_fix, why, why_len) != 0) goto fail;
    {
        T *img = DW(f, "img_in.weight"), *txt = DW(f, "txt_in.weight"), *qn = DW(f, "double_blocks.0.img_attn.norm.query_norm.scale");
        T *mlp = DW(f, "double_blocks.0.img_mlp.0.weight");
        if (!img || !txt || !qn || !mlp || DW(f, "guidance_in.in_layer.weight")) { pp_say(why, why_len, "%s is not FLUX.2 klein's DiT", path); goto fail; }
        f->hidden = (int)img->ne[1], f->in_ch = (int)img->ne[0], f->ctx_dim = (int)txt->ne[0], f->head_dim = (int)qn->ne[0];
        f->heads = f->hidden / f->head_dim, f->mlp = (int)mlp->ne[1] / 2;
        while (DW(f, "double_blocks.%d.img_attn.qkv.weight", f->doubles)) f->doubles++;
        while (DW(f, "single_blocks.%d.linear1.weight", f->singles)) f->singles++;
        if (f->head_dim != 128 || f->in_ch != 128 || f->heads * f->head_dim != f->hidden) { pp_say(why, why_len, "%s is not FLUX.2 klein's DiT", path); goto fail; }
    }
    if (f->te.embd * 3 != f->ctx_dim || f->te.layers < FX_TE_LAYERS[2]) {
        pp_say(why, why_len, "%s is not the Qwen3 this FLUX.2 klein reads with (its words %d wide, the DiT takes %d)", te, f->te.embd * 3, f->ctx_dim);
        goto fail;
    }
    if (pp_vae_open(&f->vae, vae, f->card, 1, why, why_len) != 0) goto fail;
    if (f->vae.z_channels * 4 != f->in_ch || !f->vae.post_quant) { pp_say(why, why_len, "%s is not FLUX.2's VAE", vae); goto fail; }
    ggml_backend_t backends[2] = {f->card, f->cpu};
    f->sched = ggml_backend_sched_new(backends, NULL, 2, FX_NODES, false, true);
    return f;
fail:
    fx_close(f);
    return NULL;
}

static void fx_close(void *p) {
    flux2_t *f = p;
    if (!f) return;
    if (f->sched) ggml_backend_sched_free(f->sched);
    pp_qwen3_close(&f->te);
    pp_gfile_free(&f->dit);
    pp_vae_close(&f->vae);
    if (f->card) ggml_backend_free(f->card);
    if (f->cpu) ggml_backend_free(f->cpu);
    free(f);
}

static size_t fx_card_bytes(const void *p) {
    const flux2_t *f = p;
    return ggml_backend_buffer_get_size(f->dit.buf) + ggml_backend_buffer_get_size(f->te.te.buf) + pp_vae_bytes(&f->vae);
}

static float empirical_mu(int seq_len, int steps) {
    const float a1 = 8.73809524e-05f, b1 = 1.89833333f, a2 = 0.00016927f, b2 = 0.45666666f;
    if (seq_len > 4300) return a2 * (float)seq_len + b2;
    const float m_200 = a2 * (float)seq_len + b2, m_10 = a1 * (float)seq_len + b1;
    const float a = (m_200 - m_10) / 190.0f, b = m_200 - 200.0f * a;
    return a * (float)steps + b;
}

static void sigmas_make(int n, int seq_len, float *s) {
    const float mu = empirical_mu(seq_len, n);
    for (int i = 0; i <= n; i++) {
        const float t = 1.0f - (float)i / (float)n;
        s[i] = t <= 0.0f ? 0.0f : t >= 1.0f ? 1.0f : expf(mu) / (expf(mu) + powf(1.0f / t - 1.0f, 1.0f));
    }
    s[n] = 0.0f;
}

static const float FX_MEAN[128] = {
    -0.0676f, -0.0715f, -0.0753f, -0.0745f, 0.0223f, 0.0180f, 0.0142f, 0.0184f, -0.0001f, -0.0063f, -0.0002f, -0.0031f, -0.0272f, -0.0281f, -0.0276f, -0.0290f,
    -0.0769f, -0.0672f, -0.0902f, -0.0892f, 0.0168f, 0.0152f, 0.0079f, 0.0086f, 0.0083f, 0.0015f, 0.0003f, -0.0043f, -0.0439f, -0.0419f, -0.0438f, -0.0431f,
    -0.0102f, -0.0132f, -0.0066f, -0.0048f, -0.0311f, -0.0306f, -0.0279f, -0.0180f, 0.0030f, 0.0015f, 0.0126f, 0.0145f, 0.0347f, 0.0338f, 0.0337f, 0.0283f,
    0.0020f, 0.0047f, 0.0047f, 0.0050f, 0.0123f, 0.0081f, 0.0081f, 0.0146f, 0.0681f, 0.0679f, 0.0767f, 0.0732f, -0.0462f, -0.0474f, -0.0392f, -0.0511f,
    -0.0528f, -0.0477f, -0.0470f, -0.0517f, -0.0317f, -0.0316f, -0.0345f, -0.0283f, 0.0510f, 0.0445f, 0.0578f, 0.0458f, -0.0412f, -0.0458f, -0.0487f, -0.0467f,
    -0.0088f, -0.0106f, -0.0088f, -0.0046f, -0.0376f, -0.0432f, -0.0436f, -0.0499f, 0.0118f, 0.0166f, 0.0203f, 0.0279f, 0.0113f, 0.0129f, 0.0016f, 0.0072f,
    -0.0118f, -0.0018f, -0.0141f, -0.0054f, -0.0091f, -0.0138f, -0.0145f, -0.0187f, 0.0323f, 0.0305f, 0.0259f, 0.0300f, 0.0540f, 0.0614f, 0.0495f, 0.0590f,
    -0.0511f, -0.0603f, -0.0478f, -0.0524f, -0.0227f, -0.0274f, -0.0154f, -0.0255f, -0.0572f, -0.0565f, -0.0518f, -0.0496f, 0.0116f, 0.0054f, 0.0163f, 0.0104f};
static const float FX_STD[128] = {
    1.8029f, 1.7786f, 1.7868f, 1.7837f, 1.7717f, 1.7590f, 1.7610f, 1.7479f, 1.7336f, 1.7373f, 1.7340f, 1.7343f, 1.8626f, 1.8527f, 1.8629f, 1.8589f,
    1.7593f, 1.7526f, 1.7556f, 1.7583f, 1.7363f, 1.7400f, 1.7355f, 1.7394f, 1.7342f, 1.7246f, 1.7392f, 1.7304f, 1.7551f, 1.7513f, 1.7559f, 1.7488f,
    1.8449f, 1.8454f, 1.8550f, 1.8535f, 1.8240f, 1.7813f, 1.7854f, 1.7945f, 1.8047f, 1.7876f, 1.7695f, 1.7676f, 1.7782f, 1.7667f, 1.7925f, 1.7848f,
    1.7579f, 1.7407f, 1.7483f, 1.7368f, 1.7961f, 1.7998f, 1.7920f, 1.7925f, 1.7780f, 1.7747f, 1.7727f, 1.7749f, 1.7526f, 1.7447f, 1.7657f, 1.7495f,
    1.7775f, 1.7720f, 1.7813f, 1.7813f, 1.8162f, 1.8013f, 1.8023f, 1.8033f, 1.7527f, 1.7331f, 1.7563f, 1.7482f, 1.7610f, 1.7507f, 1.7681f, 1.7613f,
    1.7665f, 1.7545f, 1.7828f, 1.7726f, 1.7896f, 1.7999f, 1.7864f, 1.7760f, 1.7613f, 1.7625f, 1.7560f, 1.7577f, 1.7783f, 1.7671f, 1.7810f, 1.7799f,
    1.7201f, 1.7068f, 1.7265f, 1.7091f, 1.7793f, 1.7578f, 1.7502f, 1.7455f, 1.7587f, 1.7500f, 1.7525f, 1.7362f, 1.7616f, 1.7572f, 1.7444f, 1.7430f,
    1.7509f, 1.7610f, 1.7634f, 1.7612f, 1.7254f, 1.7135f, 1.7321f, 1.7226f, 1.7664f, 1.7624f, 1.7718f, 1.7664f, 1.7457f, 1.7441f, 1.7569f, 1.7530f};

static T *rms(C *c, T *x, T *w) { return ggml_mul(c, ggml_rms_norm(c, x, FX_EPS), w); }

static T *modulate(C *c, T *x, T *shift, T *scale) { return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift); }

static void freq_factors_make(float *ff) {
    const float end = ((float)FX_AXIS * 1.f - 2) / (float)FX_AXIS, step = (end - 0.f) / (float)(FX_AXIS / 2 - 1);
    for (int p = 0; p < 64; p++) {
        const int k = p % (FX_AXIS / 2);
        const float omega = 1.0f / powf(FX_THETA, 0.f + (float)k * step);
        const float ggml_freq = powf(FX_THETA, -2.0f * (float)p / 128.0f);
        ff[p] = ggml_freq / omega;
    }
}

static T *rope_apply(C *c, T *x, T *pos, T *ff) {
    int sections[4] = {16, 16, 16, 16};
    return ggml_rope_multi(c, x, pos, ff, (int)x->ne[0], sections, GGML_ROPE_TYPE_MROPE, 8192, FX_THETA, 1.f, 0.f, 1.f, 32.f, 1.f);
}

static T *attend(flux2_t *f, C *c, T *q, T *kf, T *vf) {
    const int64_t L = q->ne[2];
    T *qp = ggml_permute(c, q, 0, 2, 1, 3);
    T *kp = ggml_permute(c, kf, 0, 2, 1, 3);
    T *vp = ggml_permute(c, vf, 0, 2, 1, 3);
    T *o = ggml_flash_attn_ext(c, qp, kp, vp, NULL, 1.0f / sqrtf((float)f->head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_fa2(o, true);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    return ggml_reshape_2d(c, o, (int64_t)f->head_dim * f->heads, L);
}

typedef struct { T *shift, *scale, *gate; } mod_t;
static mod_t mod_at(flux2_t *f, C *c, T *m, int k) {
    const size_t hb = (size_t)f->hidden * sizeof(float);
    mod_t r = {ggml_view_1d(c, m, f->hidden, (size_t)(3 * k) * hb), ggml_view_1d(c, m, f->hidden, (size_t)(3 * k + 1) * hb),
               ggml_view_1d(c, m, f->hidden, (size_t)(3 * k + 2) * hb)};
    return r;
}

static void stream_qkv(flux2_t *f, C *c, const char *p, T *x, T *pos, T *ff, T **q, T **k, T **v) {
    const int hd = f->head_dim, H = f->heads;
    const int64_t n = x->ne[1];
    T *qkv = ggml_reshape_3d(c, ggml_mul_mat(c, DW(f, "%s.qkv.weight", p), x), hd, 3 * H, n);
    *q = ggml_view_3d(c, qkv, hd, H, n, qkv->nb[1], qkv->nb[2], 0);
    *k = ggml_view_3d(c, qkv, hd, H, n, qkv->nb[1], qkv->nb[2], (size_t)H * qkv->nb[1]);
    *v = ggml_view_3d(c, qkv, hd, H, n, qkv->nb[1], qkv->nb[2], (size_t)2 * H * qkv->nb[1]);
    *q = rope_apply(c, rms(c, *q, DW(f, "%s.norm.query_norm.scale", p)), pos, ff);
    *k = rope_apply(c, rms(c, *k, DW(f, "%s.norm.key_norm.scale", p)), pos, ff);
}

static T *mlp(flux2_t *f, C *c, const char *p, T *x) {
    return ggml_mul_mat(c, DW(f, "%s.2.weight", p), ggml_swiglu(c, ggml_mul_mat(c, DW(f, "%s.0.weight", p), x)));
}

typedef struct {
    C *c;
    struct ggml_cgraph *gf;
    T *img, *txt, *t, *pos_t, *pos_i, *pos_a, *ff, *out;
    int n_txt, n_img, n_new;
} dit_graph_t;

static void dit_build(flux2_t *f, dit_graph_t *d) {
    C *c = d->c = pp_g_begin(FX_NODES);
    d->gf = ggml_new_graph_custom(c, FX_NODES, false);
    const int L = d->n_txt + d->n_img;
    char p[96];
    d->img = ggml_new_tensor_2d(c, GGML_TYPE_F32, f->in_ch, d->n_img);
    d->txt = ggml_new_tensor_2d(c, GGML_TYPE_F32, f->ctx_dim, d->n_txt);
    d->t = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
    d->pos_t = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * d->n_txt), d->pos_i = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * d->n_img);
    d->pos_a = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * L), d->ff = ggml_new_tensor_1d(c, GGML_TYPE_F32, f->head_dim / 2);
    ggml_set_input(d->img), ggml_set_input(d->txt), ggml_set_input(d->t);
    ggml_set_input(d->pos_t), ggml_set_input(d->pos_i), ggml_set_input(d->pos_a), ggml_set_input(d->ff);
    T *tf = ggml_timestep_embedding(c, ggml_scale(c, d->t, 1000.f), 256, 10000);
    T *vec = ggml_mul_mat(c, DW(f, "time_in.out_layer.weight"), ggml_silu(c, ggml_mul_mat(c, DW(f, "time_in.in_layer.weight"), tf)));
    T *svec = ggml_silu(c, vec);
    T *m_img = ggml_mul_mat(c, DW(f, "double_stream_modulation_img.lin.weight"), svec);
    T *m_txt = ggml_mul_mat(c, DW(f, "double_stream_modulation_txt.lin.weight"), svec);
    T *m_one = ggml_mul_mat(c, DW(f, "single_stream_modulation.lin.weight"), svec);
    const mod_t i1 = mod_at(f, c, m_img, 0), i2 = mod_at(f, c, m_img, 1), t1 = mod_at(f, c, m_txt, 0), t2 = mod_at(f, c, m_txt, 1);
    const mod_t s1 = mod_at(f, c, m_one, 0);
    {
        const mod_t all[5] = {i1, i2, t1, t2, s1};
        for (int k = 0; k < 5; k++)
            ggml_build_forward_expand(d->gf, all[k].shift), ggml_build_forward_expand(d->gf, all[k].scale), ggml_build_forward_expand(d->gf, all[k].gate);
    }
    T *img = ggml_mul_mat(c, DW(f, "img_in.weight"), d->img);
    T *txt = ggml_mul_mat(c, DW(f, "txt_in.weight"), d->txt);
    for (int b = 0; b < f->doubles; b++) {
        T *iq, *ik, *iv, *tq, *tk, *tv;
        snprintf(p, sizeof(p), "double_blocks.%d.img_attn", b);
        stream_qkv(f, c, p, modulate(c, ggml_norm(c, img, FX_EPS), i1.shift, i1.scale), d->pos_i, d->ff, &iq, &ik, &iv);
        snprintf(p, sizeof(p), "double_blocks.%d.txt_attn", b);
        stream_qkv(f, c, p, modulate(c, ggml_norm(c, txt, FX_EPS), t1.shift, t1.scale), d->pos_t, d->ff, &tq, &tk, &tv);
        T *a = attend(f, c, ggml_concat(c, tq, iq, 2), ggml_cast(c, ggml_concat(c, tk, ik, 2), GGML_TYPE_F16),
                      ggml_cast(c, ggml_concat(c, tv, iv, 2), GGML_TYPE_F16));
        T *ta = ggml_view_2d(c, a, a->ne[0], d->n_txt, a->nb[1], 0);
        T *ia = ggml_view_2d(c, a, a->ne[0], d->n_img, a->nb[1], (size_t)d->n_txt * a->nb[1]);
        snprintf(p, sizeof(p), "double_blocks.%d.img_attn.proj.weight", b);
        img = ggml_add(c, img, ggml_mul(c, ggml_mul_mat(c, DW(f, "%s", p), ia), i1.gate));
        snprintf(p, sizeof(p), "double_blocks.%d.img_mlp", b);
        img = ggml_add(c, img, ggml_mul(c, mlp(f, c, p, modulate(c, ggml_norm(c, img, FX_EPS), i2.shift, i2.scale)), i2.gate));
        snprintf(p, sizeof(p), "double_blocks.%d.txt_attn.proj.weight", b);
        txt = ggml_add(c, txt, ggml_mul(c, ggml_mul_mat(c, DW(f, "%s", p), ta), t1.gate));
        snprintf(p, sizeof(p), "double_blocks.%d.txt_mlp", b);
        txt = ggml_add(c, txt, ggml_mul(c, mlp(f, c, p, modulate(c, ggml_norm(c, txt, FX_EPS), t2.shift, t2.scale)), t2.gate));
    }
    T *x = ggml_concat(c, txt, img, 1);
    const int hd = f->head_dim, H = f->heads;
    for (int b = 0; b < f->singles; b++) {
        T *qkvm = ggml_mul_mat(c, DW(f, "single_blocks.%d.linear1.weight", b), modulate(c, ggml_norm(c, x, FX_EPS), s1.shift, s1.scale));
        const size_t es = sizeof(float);
        T *q = ggml_view_3d(c, qkvm, hd, H, L, (size_t)hd * es, qkvm->nb[1], 0);
        T *k = ggml_view_3d(c, qkvm, hd, H, L, (size_t)hd * es, qkvm->nb[1], (size_t)f->hidden * es);
        T *v = ggml_view_3d(c, qkvm, hd, H, L, (size_t)hd * es, qkvm->nb[1], (size_t)2 * f->hidden * es);
        q = rope_apply(c, rms(c, q, DW(f, "single_blocks.%d.norm.query_norm.scale", b)), d->pos_a, d->ff);
        k = rope_apply(c, rms(c, k, DW(f, "single_blocks.%d.norm.key_norm.scale", b)), d->pos_a, d->ff);
        T *a = attend(f, c, q, ggml_cast(c, k, GGML_TYPE_F16), ggml_cast(c, v, GGML_TYPE_F16));
        T *m = ggml_view_2d(c, qkvm, (int64_t)2 * f->mlp, L, qkvm->nb[1], (size_t)3 * f->hidden * es);
        T *o = ggml_mul_mat(c, DW(f, "single_blocks.%d.linear2.weight", b), ggml_concat(c, a, ggml_swiglu(c, m), 0));
        x = ggml_add(c, x, ggml_mul(c, o, s1.gate));
    }
    T *io = ggml_view_2d(c, x, x->ne[0], d->n_new, x->nb[1], (size_t)d->n_txt * x->nb[1]);
    T *fm = ggml_mul_mat(c, DW(f, "final_layer.adaLN_modulation.1.weight"), svec);
    T *shift = ggml_view_1d(c, fm, f->hidden, 0), *scale = ggml_view_1d(c, fm, f->hidden, (size_t)f->hidden * sizeof(float));
    ggml_build_forward_expand(d->gf, shift), ggml_build_forward_expand(d->gf, scale);
    d->out = ggml_mul_mat(c, DW(f, "final_layer.linear.weight"), modulate(c, ggml_norm(c, io, FX_EPS), shift, scale));
    ggml_set_output(d->out);
    ggml_build_forward_expand(d->gf, d->out);
}

typedef struct { int wp, hp; float *tok; } patches_t;

static void pos_make(int n_txt, const patches_t *all, int from, int n, int32_t *pos) {
    for (int i = 0; i < n; i++) {
        int l = from + i, p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if (l < n_txt) p3 = l;
        else {
            const patches_t *a = all;
            for (l -= n_txt; l >= a->wp * a->hp; a++) l -= a->wp * a->hp, p0 += 10;
            p1 = l / a->wp, p2 = l % a->wp;
        }
        pos[i] = p0, pos[n + i] = p1, pos[2 * n + i] = p2, pos[3 * n + i] = p3;
    }
}

static void sized(int w, int h, double pixels, int *nw, int *nh) {
    const double s = sqrt(pixels / ((double)w * h));
    *nw = (int)(w * s), *nh = (int)(h * s);
}

static int picture_read(flux2_t *f, const ag_paint_picture *pic, double limit, int up, int k, const char *dd, patches_t *out, char *why, size_t why_len) {
    int w = pic->w, h = pic->h;
    if (w < 64 || h < 64) { pp_say(why, why_len, "the picture %d is too small to be used, %dx%d: its sides are 64 pixels or more", k + 1, w, h); return -1; }
    if (w > 8 * h || h > 8 * w) { pp_say(why, why_len, "the picture %d is too narrow to be used, %dx%d: one side is at most eight times the other", k + 1, w, h); return -1; }
    const unsigned char *rgb = pic->rgb;
    unsigned char *made = NULL;
    if ((double)w * h > limit || up) {
        int nw, nh;
        sized(w, h, limit, &nw, &nh);
        rgb = made = ag_picture_lanczos(rgb, w, h, nw, nh);
        if (!made) { pp_say(why, why_len, "no memory for the picture %d", k + 1); return -1; }
        w = nw, h = nh;
    }
    const int cw = w / 16 * 16, ch = h / 16 * 16, left = (w - cw) / 2, top = (h - ch) / 2;
    float *px = malloc(sizeof(float) * 3 * (size_t)cw * ch);
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < ch; y++)
            for (int x = 0; x < cw; x++) px[((size_t)c * ch + y) * cw + x] = 2.0f * ((float)rgb[((size_t)(top + y) * w + left + x) * 3 + c] / 255.0f) - 1.0f;
    free(made);
    C *c = pp_g_begin(FX_NODES);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, FX_NODES, false);
    T *in = ggml_new_tensor_4d(c, GGML_TYPE_F32, cw, ch, 3, 1);
    ggml_set_input(in);
    T *lat = pp_vae_encode_graph(&f->vae, c, in);
    ggml_set_output(lat);
    ggml_build_forward_expand(gf, lat);
    ggml_backend_sched_reset(f->sched);
    if (!ggml_backend_sched_alloc_graph(f->sched, gf)) {
        ggml_free(c), free(px);
        pp_say(why, why_len, "the card has no room to read a picture of %dx%d", cw, ch);
        return -1;
    }
    pp_graph_note(f->sched, "a picture read");
    ggml_backend_tensor_set(in, px, 0, ggml_nbytes(in));
    if (ggml_backend_sched_graph_compute(f->sched, gf) != GGML_STATUS_SUCCESS) { ggml_free(c), free(px); pp_say(why, why_len, "the picture %d could not be read on the card", k + 1); return -1; }
    const int lw = cw / 8, lh = ch / 8, wp = cw / 16, hp = ch / 16, n = wp * hp, inc = f->in_ch;
    float *z = malloc(ggml_nbytes(lat));
    ggml_backend_tensor_get(lat, z, 0, ggml_nbytes(lat));
    ggml_free(c);
    out->wp = wp, out->hp = hp, out->tok = malloc(sizeof(float) * (size_t)n * inc);
    for (int i = 0; i < n; i++)
        for (int q = 0; q < inc; q++) {
            const int c0 = q / 4, ky = (q % 4) / 2, kx = q % 2;
            out->tok[(size_t)i * inc + q] = (z[((size_t)c0 * lh + (size_t)(2 * (i / wp) + ky)) * lw + (size_t)(2 * (i % wp) + kx)] - FX_MEAN[q]) / FX_STD[q];
        }
    if (dd) {
        char nm[32];
        const int64_t sp[3] = {3, ch, cw}, st[2] = {n, inc};
        snprintf(nm, sizeof(nm), "ref%d_pixels", k), ag_paint_dump(dd, nm, px, sp, 3);
        snprintf(nm, sizeof(nm), "ref%d", k), ag_paint_dump(dd, nm, out->tok, st, 2);
    }
    free(z), free(px);
    return 0;
}

static void patches_free(patches_t *all) {
    for (int i = 1; i <= AG_PAINT_PICTURES; i++) free(all[i].tok), all[i].tok = NULL;
}

static int fx_paint(void *p, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len) {
    flux2_t *f = p;
    const char *dd = ask->dump;
    int W = ask->width > 0 ? ask->width : 1024, H = ask->height > 0 ? ask->height : 1024;
    const int steps = ask->steps > 0 ? ask->steps : 4;
    const int change = ask->n_pics == 1 && ask->width <= 0 && ask->height <= 0;
    if (change) sized(ask->pics[0].w, ask->pics[0].h, 1024.0 * 1024.0, &W, &H), W = W / 16 * 16, H = H / 16 * 16;
    if (W % 16 || H % 16 || W < 64 || H < 64 || W > 2048 || H > 2048) {
        pp_say(why, why_len, "a picture's sides are each a multiple of 16 from 64 to 2048 (%dx%d asked)", W, H);
        return -1;
    }
    const int hp = H / 16, wp = W / 16, ch = f->in_ch, n_img = hp * wp;
    patches_t all[AG_PAINT_PICTURES + 1] = {{wp, hp, NULL}};
    const uint64_t seed = ask->seed ? ask->seed : (uint64_t)time(NULL);
    double tm[4];
    tm[0] = pp_now_ms();
    float *ctx_states = NULL;
    int n_txt = 0;
    if (pp_qwen3_encode(&f->te, f->sched, prompt, "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", FX_TXT_LEN,
                        FX_PAD, FX_TE_LAYERS, 3, 1, dd, &ctx_states, &n_txt, why, why_len) != 0)
        return -1;
    {
        const int64_t sh[2] = {n_txt, f->ctx_dim};
        ag_paint_dump(dd, "context", ctx_states, sh, 2);
    }
    int n_all = n_img;
    for (int k = 0; k < ask->n_pics; k++)
        if (picture_read(f, &ask->pics[k], ask->n_pics == 1 && !change ? (double)W * H : 1024.0 * 1024.0, change, k, dd, &all[k + 1], why, why_len) != 0) {
            patches_free(all), free(ctx_states);
            return -1;
        }
    for (int k = 1; k <= ask->n_pics; k++) n_all += all[k].wp * all[k].hp;
    tm[1] = pp_now_ms();
    const size_t nl = (size_t)ch * n_img;
    float *x = malloc(sizeof(float) * nl), *sig = malloc(sizeof(float) * (size_t)(steps + 1));
    pp_philox_randn(seed, 0, x, (uint32_t)nl);
    sigmas_make(steps, n_img, sig);
    for (size_t i = 0; i < nl; i++) x[i] *= sig[0];
    {
        const int64_t sh[4] = {1, ch, hp, wp}, ss[1] = {steps + 1};
        ag_paint_dump(dd, "start", x, sh, 4);
        ag_paint_dump(dd, "sigmas", sig, ss, 1);
    }
    dit_graph_t d = {0};
    d.n_txt = n_txt, d.n_img = n_all, d.n_new = n_img;
    dit_build(f, &d);
    ggml_backend_sched_reset(f->sched);
    int rc = -1;
    const int L = n_txt + n_all;
    float *tok = malloc(sizeof(float) * (size_t)ch * n_all), *flow = malloc(sizeof(float) * nl);
    for (int k = 1, at = n_img; k <= ask->n_pics; at += all[k].wp * all[k].hp, k++)
        memcpy(tok + (size_t)at * ch, all[k].tok, sizeof(float) * (size_t)ch * all[k].wp * all[k].hp);
    int32_t *pos = malloc(sizeof(int32_t) * 4 * (size_t)L);
    float ff[64];
    freq_factors_make(ff);
    if (!ggml_backend_sched_alloc_graph(f->sched, d.gf)) { pp_say(why, why_len, ask->n_pics ? "the card has no room for a %dx%d picture made from %d of yours" : "the card has no room for a %dx%d picture's graph", W, H, ask->n_pics); goto done; }
    pp_graph_note(f->sched, "the DiT");
    if (getenv("AG_PAINT_TIMES"))
        fprintf(stderr, "AG_PAINT_TIMES the DiT's graph: %d nodes, %d splits, %d copies\n", ggml_graph_n_nodes(d.gf), ggml_backend_sched_get_n_splits(f->sched),
                ggml_backend_sched_get_n_copies(f->sched));
    ggml_backend_tensor_set(d.txt, ctx_states, 0, ggml_nbytes(d.txt));
    pos_make(n_txt, all, 0, n_txt, pos);
    ggml_backend_tensor_set(d.pos_t, pos, 0, ggml_nbytes(d.pos_t));
    pos_make(n_txt, all, n_txt, n_all, pos);
    ggml_backend_tensor_set(d.pos_i, pos, 0, ggml_nbytes(d.pos_i));
    pos_make(n_txt, all, 0, L, pos);
    ggml_backend_tensor_set(d.pos_a, pos, 0, ggml_nbytes(d.pos_a));
    ggml_backend_tensor_set(d.ff, ff, 0, ggml_nbytes(d.ff));
    const int profile = pp_prof_on(f->sched, f->card);
    for (int s = 0; s < steps; s++) {
        const float sigma = sig[s];
        if (sigma == sig[s + 1]) continue;
        if (profile) pp_prof_mark(f->card);
        for (int i = 0; i < n_img; i++)
            for (int k = 0; k < ch; k++) tok[(size_t)i * ch + k] = x[(size_t)k * n_img + i];
        ggml_backend_tensor_set(d.img, tok, 0, ggml_nbytes(d.img));
        ggml_backend_tensor_set(d.t, &sigma, 0, sizeof(float));
        const double ts = pp_now_ms();
        if (ggml_backend_sched_graph_compute(f->sched, d.gf) != GGML_STATUS_SUCCESS) { pp_say(why, why_len, "the DiT failed on the card"); goto done; }
        ggml_backend_tensor_get(d.out, flow, 0, ggml_nbytes(d.out));
        if (getenv("AG_PAINT_TIMES")) fprintf(stderr, "AG_PAINT_TIMES step %d: %.0f ms\n", s, pp_now_ms() - ts);
        const float dt = sig[s + 1] - sigma;
        for (int i = 0; i < n_img; i++)
            for (int k = 0; k < ch; k++) {
                const size_t j = (size_t)k * n_img + i;
                const float den = x[j] + flow[(size_t)i * ch + k] * (-sigma), dd2 = (x[j] - den) / sigma;
                x[j] = x[j] + dd2 * dt;
            }
        if (dd) {
            char nm[32];
            snprintf(nm, sizeof(nm), "step%d", s);
            const int64_t sh[4] = {1, ch, hp, wp};
            ag_paint_dump(dd, nm, x, sh, 4);
        }
    }
    tm[2] = pp_now_ms();
    if (profile) pp_prof_done(f->sched);
    ggml_free(d.c), d.c = NULL;
    {
        const int zc = f->vae.z_channels, lh = hp * 2, lw = wp * 2;
        float *z = malloc(sizeof(float) * nl);
        for (int k = 0; k < ch; k++)
            for (int i = 0; i < n_img; i++) {
                const float v = (x[(size_t)k * n_img + i] * FX_STD[k]) / 1.0f + FX_MEAN[k];
                const int c0 = k / 4, ky = (k % 4) / 2, kx = k % 2, py = i / wp, px = i % wp;
                z[((size_t)c0 * lh + (size_t)(2 * py + ky)) * lw + (size_t)(2 * px + kx)] = v;
            }
        C *c = pp_g_begin(FX_NODES);
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, FX_NODES, false);
        T *lat = ggml_new_tensor_4d(c, GGML_TYPE_F32, lw, lh, zc, 1);
        ggml_set_input(lat);
        T *img = pp_vae_decode_graph(&f->vae, c, lat);
        ggml_set_output(img);
        ggml_build_forward_expand(gf, img);
        ggml_backend_sched_reset(f->sched);
        if (!ggml_backend_sched_alloc_graph(f->sched, gf)) { free(z), ggml_free(c); pp_say(why, why_len, "the card has no room for the VAE at %dx%d", W, H); goto done; }
        pp_graph_note(f->sched, "the VAE");
        ggml_backend_tensor_set(lat, z, 0, ggml_nbytes(lat));
        free(z);
        if (ggml_backend_sched_graph_compute(f->sched, gf) != GGML_STATUS_SUCCESS) { ggml_free(c); pp_say(why, why_len, "the VAE failed on the card"); goto done; }
        float *px = malloc(ggml_nbytes(img));
        ggml_backend_tensor_get(img, px, 0, ggml_nbytes(img));
        ggml_free(c);
        {
            const int64_t sh[4] = {1, 3, H, W};
            ag_paint_dump(dd, "pixels", px, sh, 4);
        }
        out->rgb = malloc((size_t)W * H * 3);
        out->width = W, out->height = H;
        for (int yy = 0; yy < H; yy++)
            for (int xx = 0; xx < W; xx++)
                for (int k = 0; k < 3; k++) {
                    float v = (px[((size_t)k * H + yy) * W + xx] + 1.0f) * 0.5f;
                    v = v < 0 ? 0 : v > 1 ? 1 : v;
                    out->rgb[((size_t)yy * W + xx) * 3 + k] = (unsigned char)(v * 255.0f + 0.5f);
                }
        free(px);
    }
    tm[3] = pp_now_ms();
    if (getenv("AG_PAINT_TIMES"))
        fprintf(stderr, "AG_PAINT_TIMES %.0f ms: the words and the pictures %.0f, %d steps %.0f (%.0f a step), the VAE %.0f (%dx%d, %d words and patches beside it)\n", tm[3] - tm[0],
                tm[1] - tm[0], steps, tm[2] - tm[1], (tm[2] - tm[1]) / steps, tm[3] - tm[2], W, H, n_txt + n_all - n_img);
    rc = 0;
done:
    if (d.c) ggml_free(d.c);
    patches_free(all);
    free(ctx_states), free(x), free(sig), free(tok), free(flow), free(pos);
    return rc;
}

static const char *const FX_COMPANIONS[] = {"unsloth/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf", "Comfy-Org/flux2-dev/split_files/vae/flux2-vae.safetensors", NULL};

const ag_paint_family ag_paint_flux2 = {"flux2_klein", is_flux2, fx_open, fx_paint, fx_card_bytes, fx_close, FX_COMPANIONS, AG_PAINT_PICTURES};
