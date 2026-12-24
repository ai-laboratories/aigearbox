#define _GNU_SOURCE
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
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "card_ram.h"
#include "model_internal.h"
#include "picture_internal.h"
#include "picture_parts.h"

#define ZI_NODES 32768
#define ZI_SEQ_MULTI 32
#define ZI_ADALN 256
#define ZI_THETA 256.0f
#define ZI_TE_LAYER 35
#define ZI_VAE_SCALE 0.3611f
#define ZI_VAE_SHIFT 0.1159f
#define ZI_FLOW_SHIFT 3.0f
#define ZI_TIMESTEPS 1000

typedef struct ggml_tensor T;
typedef struct ggml_context C;

typedef struct {
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched;
    pp_gfile dit;
    pp_qwen3 te;
    pp_vae vae;
    int hidden, heads, head_dim, layers, refiners, cap_dim, in_ch;
} zimage_t;

static T *DW(zimage_t *z, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static T *DW(zimage_t *z, const char *fmt, ...) {
    char n[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(n, sizeof(n), fmt, ap);
    va_end(ap);
    return ggml_get_tensor(z->dit.ctx, n);
}
static void dit_fix(const char *name, const struct ggml_tensor *t, char *data) {
    const size_t nl = strlen(name);
    const int hd = 128;
    if (nl > 20 && !strcmp(name + nl - 20, "attention.qkv.weight")) {
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        const int64_t qk_rows = (t->ne[1] / 3) * 2;
        char *tmp = malloc(row * (size_t)hd);
        for (int64_t h0 = 0; h0 < qk_rows; h0 += hd) {
            for (int j = 0; j < hd / 2; j++) {
                memcpy(tmp + row * (size_t)j, data + row * (size_t)(h0 + 2 * j), row);
                memcpy(tmp + row * (size_t)(hd / 2 + j), data + row * (size_t)(h0 + 2 * j + 1), row);
            }
            memcpy(data + row * (size_t)h0, tmp, row * (size_t)hd);
        }
        free(tmp);
    } else if (nl > 23 && (!strcmp(name + nl - 23, "attention.q_norm.weight") || !strcmp(name + nl - 23, "attention.k_norm.weight")) &&
               t->type == GGML_TYPE_F32 && t->ne[0] == hd) {
        float *w = (float *)data, tmp[128];
        for (int j = 0; j < hd / 2; j++) tmp[j] = w[2 * j], tmp[hd / 2 + j] = w[2 * j + 1];
        memcpy(w, tmp, sizeof(tmp));
    }
}

static int is_z_image(const char *path) {
    struct gguf_init_params ip = {true, NULL};
    struct gguf_context *g = ag_file_is_gguf(path) ? gguf_init_from_file(path, ip) : NULL;
    if (!g) return 0;
    const int its = gguf_find_tensor(g, "x_pad_token") >= 0 && gguf_find_tensor(g, "cap_pad_token") >= 0 &&
                    gguf_find_tensor(g, "cap_embedder.1.weight") >= 0 && gguf_find_tensor(g, "layers.0.attention.qkv.weight") >= 0;
    gguf_free(g);
    return its;
}

static void z_close(void *p);

static void *z_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    zimage_t *z = calloc(1, sizeof(*z));
    char te[4096], vae[4400];
    if (!companions || pp_companions_find(companions, te, sizeof(te), vae, sizeof(vae)) != 0) {
        pp_say(why, why_len, "Z-Image's text encoder (Qwen3-4B, a GGUF) and its VAE (FLUX's, a safetensors) are not beside it (%s)",
            companions ? companions : "no companions");
        goto fail;
    }
    ggml_backend_dev_t dev = ag_card_dev(card);
    if (!dev) { pp_say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
    z->card = ggml_backend_dev_init(dev, NULL);
    z->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!z->card || !z->cpu) { pp_say(why, why_len, "the card could not be started"); goto fail; }
    if (pp_qwen3_open(&z->te, te, z->card, why, why_len) != 0) goto fail;
    if (pp_gfile_open(&z->dit, path, z->card, NULL, NULL, dit_fix, why, why_len) != 0) goto fail;
    {
        T *x = DW(z, "x_embedder.weight"), *cap = DW(z, "cap_embedder.1.weight"), *qn = DW(z, "layers.0.attention.q_norm.weight");
        if (!x || !cap || !qn) { pp_say(why, why_len, "%s is not Z-Image's DiT", path); goto fail; }
        z->hidden = (int)x->ne[1], z->in_ch = (int)x->ne[0] / 4, z->cap_dim = (int)cap->ne[0], z->head_dim = (int)qn->ne[0];
        z->heads = z->hidden / z->head_dim;
        while (DW(z, "layers.%d.attention.qkv.weight", z->layers)) z->layers++;
        while (DW(z, "noise_refiner.%d.attention.qkv.weight", z->refiners)) z->refiners++;
    }
    if (z->te.layers < ZI_TE_LAYER || z->te.embd != z->cap_dim) { pp_say(why, why_len, "%s is not the Qwen3 Z-Image reads with", te); goto fail; }
    if (pp_vae_open(&z->vae, vae, z->card, 1, why, why_len) != 0) goto fail;
    if (z->vae.z_channels != z->in_ch) { pp_say(why, why_len, "%s is not FLUX's VAE", vae); goto fail; }
    ggml_backend_t backends[2] = {z->card, z->cpu};
    z->sched = ggml_backend_sched_new(backends, NULL, 2, ZI_NODES, false, true);
    return z;
fail:
    z_close(z);
    return NULL;
}

static void z_close(void *p) {
    zimage_t *z = p;
    if (!z) return;
    if (z->sched) ggml_backend_sched_free(z->sched);
    pp_qwen3_close(&z->te);
    pp_gfile_free(&z->dit);
    pp_vae_close(&z->vae);
    if (z->card) ggml_backend_free(z->card);
    if (z->cpu) ggml_backend_free(z->cpu);
    free(z);
}

static size_t z_card_bytes(const void *p) {
    const zimage_t *z = p;
    return ggml_backend_buffer_get_size(z->dit.buf) + ggml_backend_buffer_get_size(z->te.te.buf) + pp_vae_bytes(&z->vae);
}

static float time_snr_shift(float alpha, float t) {
    if (alpha == 1.0f) return t;
    return alpha * t / (1 + (alpha - 1) * t);
}

static void sigmas_make(int n, float *s) {
    const int t_max = ZI_TIMESTEPS - 1;
    if (n == 1) { s[0] = time_snr_shift(ZI_FLOW_SHIFT, ((float)t_max + 1) / 1000.f), s[1] = 0; return; }
    const float step = (float)t_max / (float)(n - 1);
    for (int i = 0; i < n; i++) s[i] = time_snr_shift(ZI_FLOW_SHIFT, (((float)t_max - step * (float)i) + 1) / 1000.f);
    s[n] = 0;
}

static T *rms(C *c, T *x, T *w, float eps) { return ggml_mul(c, ggml_rms_norm(c, x, eps), w); }

static T *lin(C *c, T *w, T *b, T *x, float s) {
    if (s != 1.f) x = ggml_scale(c, x, s);
    T *y = ggml_mul_mat(c, w, x);
    if (s != 1.f) y = ggml_scale(c, y, 1.f / s);
    return b ? ggml_add(c, y, b) : y;
}

static const int ZI_SECTIONS[4] = {16, 24, 24, 0};

static void freq_factors_make(float *ff) {
    static const int W[3] = {32, 48, 48};
    int p = 0;
    for (int a = 0; a < 3; a++) {
        const int half = W[a] / 2;
        const float end = ((float)W[a] * 1.f - 2) / (float)W[a], step = (end - 0.f) / (float)(half - 1);
        for (int k = 0; k < half; k++, p++) {
            const float omega = 1.0f / powf(ZI_THETA, 0.f + (float)k * step);
            const float ggml_freq = powf(ZI_THETA, -2.0f * (float)p / 128.0f);
            ff[p] = ggml_freq / omega;
        }
    }
}

static T *rope_apply(C *c, T *x, T *pos, T *ff) {
    int sections[4];
    memcpy(sections, ZI_SECTIONS, sizeof(sections));
    return ggml_rope_multi(c, x, pos, ff, (int)x->ne[0], sections, GGML_ROPE_TYPE_MROPE, 8192, ZI_THETA, 1.f, 0.f, 1.f, 32.f, 1.f);
}

static T *attention(zimage_t *z, C *c, const char *p, T *x, T *pos, T *ff, float *post) {
    const int hd = z->head_dim, H = z->heads;
    const int64_t L = x->ne[1];
    T *out_w = DW(z, "%s.attention.out.weight", p);
    T *qkv = lin(c, DW(z, "%s.attention.qkv.weight", p), NULL, x, 1.f);
    qkv = ggml_reshape_3d(c, qkv, hd, 3 * H, L);
    T *q = ggml_view_3d(c, qkv, hd, H, L, qkv->nb[1], qkv->nb[2], 0);
    T *k = ggml_view_3d(c, qkv, hd, H, L, qkv->nb[1], qkv->nb[2], (size_t)H * qkv->nb[1]);
    T *v = ggml_view_3d(c, qkv, hd, H, L, qkv->nb[1], qkv->nb[2], (size_t)2 * H * qkv->nb[1]);
    q = rms(c, q, DW(z, "%s.attention.q_norm.weight", p), 1e-6f);
    k = rms(c, k, DW(z, "%s.attention.k_norm.weight", p), 1e-6f);
    q = rope_apply(c, q, pos, ff);
    k = rope_apply(c, k, pos, ff);
    const float kv_scale = 1.f / 128.f, scale = 1.0f / sqrtf((float)hd);
    T *qp = ggml_permute(c, q, 0, 2, 1, 3);
    T *kp = ggml_permute(c, ggml_cast(c, k, GGML_TYPE_F16), 0, 2, 1, 3);
    T *vp = ggml_permute(c, ggml_cast(c, ggml_scale(c, v, kv_scale), GGML_TYPE_F16), 0, 2, 1, 3);
    T *o = ggml_flash_attn_ext(c, qp, kp, vp, NULL, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_fa2(o, true);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_reshape_2d(c, o, (int64_t)hd * H, L);
    const float os = ggml_is_quantized(out_w->type) ? 1.f / 16.f : 1.f;
    o = ggml_scale(c, o, os / kv_scale);
    *post = os;
    return ggml_mul_mat(c, out_w, o);
}

static T *feed_forward(zimage_t *z, C *c, const char *p, T *x, float *post) {
    T *x1 = lin(c, DW(z, "%s.feed_forward.w1.weight", p), NULL, x, 1.f), *x3 = lin(c, DW(z, "%s.feed_forward.w3.weight", p), NULL, x, 1.f);
    *post = 1.f / 128.f;
    return ggml_mul_mat(c, DW(z, "%s.feed_forward.w2.weight", p), ggml_scale(c, ggml_swiglu_split(c, x1, x3), *post));
}

static T *joint_block(zimage_t *z, C *c, struct ggml_cgraph *gf, const char *p, T *x, T *pos, T *ff, T *t_emb) {
    const float eps = 1e-5f;
    float pa = 1.f, pf = 1.f;
    if (t_emb) {
        T *m = lin(c, DW(z, "%s.adaLN_modulation.0.weight", p), DW(z, "%s.adaLN_modulation.0.bias", p), t_emb, 1.f);
        const size_t hb = (size_t)z->hidden * sizeof(float);
        T *scale_msa = ggml_view_1d(c, m, z->hidden, 0), *gate_msa = ggml_view_1d(c, m, z->hidden, hb);
        T *scale_mlp = ggml_view_1d(c, m, z->hidden, 2 * hb), *gate_mlp = ggml_view_1d(c, m, z->hidden, 3 * hb);
        T *w_msa = ggml_mul(c, DW(z, "%s.attention_norm1.weight", p), ggml_scale_bias(c, scale_msa, 1.f, 1.f));
        T *g_msa = ggml_mul(c, DW(z, "%s.attention_norm2.weight", p), ggml_tanh(c, gate_msa));
        T *w_mlp = ggml_mul(c, DW(z, "%s.ffn_norm1.weight", p), ggml_scale_bias(c, scale_mlp, 1.f, 1.f));
        T *g_mlp = ggml_mul(c, DW(z, "%s.ffn_norm2.weight", p), ggml_tanh(c, gate_mlp));
        ggml_build_forward_expand(gf, w_msa), ggml_build_forward_expand(gf, g_msa);
        ggml_build_forward_expand(gf, w_mlp), ggml_build_forward_expand(gf, g_mlp);
        T *a = attention(z, c, p, rms(c, x, w_msa, eps), pos, ff, &pa);
        x = ggml_add(c, rms(c, a, g_msa, eps * pa * pa), x);
        T *f = feed_forward(z, c, p, rms(c, x, w_mlp, eps), &pf);
        return ggml_add(c, rms(c, f, g_mlp, eps * pf * pf), x);
    }
    T *r = x;
    x = rms(c, x, DW(z, "%s.attention_norm1.weight", p), eps);
    x = attention(z, c, p, x, pos, ff, &pa);
    x = ggml_add(c, rms(c, x, DW(z, "%s.attention_norm2.weight", p), eps * pa * pa), r);
    r = x;
    x = feed_forward(z, c, p, rms(c, x, DW(z, "%s.ffn_norm1.weight", p), eps), &pf);
    return ggml_add(c, rms(c, x, DW(z, "%s.ffn_norm2.weight", p), eps * pf * pf), r);
}

static void pos_make(int n_txt_all, int wp, int n_img, int from, int n, int32_t *pos) {
    for (int i = 0; i < n; i++) {
        const int l = from + i;
        int p0 = 0, p1 = 0, p2 = 0;
        if (l < n_txt_all) p0 = l + 1;
        else if (l - n_txt_all < n_img) p0 = n_txt_all + 1, p1 = (l - n_txt_all) / wp, p2 = (l - n_txt_all) % wp;
        pos[i] = p0, pos[n + i] = p1, pos[2 * n + i] = p2, pos[3 * n + i] = 0;
    }
}

typedef struct {
    C *c;
    struct ggml_cgraph *gf;
    T *img, *txt, *t, *pos_t, *pos_i, *pos_a, *ff, *out;
    int n_txt, n_txt_pad, hp, wp, n_img, n_img_pad;
} dit_graph_t;

static void dit_build(zimage_t *z, dit_graph_t *d) {
    C *c = d->c = pp_g_begin(ZI_NODES);
    d->gf = ggml_new_graph_custom(c, ZI_NODES, false);
    const int L_txt = d->n_txt + d->n_txt_pad, L_img = d->n_img + d->n_img_pad, L = L_txt + L_img;
    d->img = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4 * z->in_ch, d->n_img);
    d->txt = ggml_new_tensor_2d(c, GGML_TYPE_F32, z->cap_dim, d->n_txt);
    d->t = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1);
    d->pos_t = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * L_txt), d->pos_i = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * L_img);
    d->pos_a = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * L), d->ff = ggml_new_tensor_1d(c, GGML_TYPE_F32, z->head_dim / 2);
    ggml_set_input(d->img), ggml_set_input(d->txt), ggml_set_input(d->t);
    ggml_set_input(d->pos_t), ggml_set_input(d->pos_i), ggml_set_input(d->pos_a), ggml_set_input(d->ff);
    T *tf = ggml_timestep_embedding(c, d->t, 256, 10000);
    T *t_emb = lin(c, DW(z, "t_embedder.mlp.0.weight"), DW(z, "t_embedder.mlp.0.bias"), tf, 1.f);
    t_emb = lin(c, DW(z, "t_embedder.mlp.2.weight"), DW(z, "t_embedder.mlp.2.bias"), ggml_silu(c, t_emb), 1.f);
    t_emb = ggml_reshape_1d(c, t_emb, ZI_ADALN);
    T *txt = lin(c, DW(z, "cap_embedder.1.weight"), DW(z, "cap_embedder.1.bias"), rms(c, d->txt, DW(z, "cap_embedder.0.weight"), 1e-5f), 1.f);
    T *img = lin(c, DW(z, "x_embedder.weight"), DW(z, "x_embedder.bias"), d->img, 1.f);
    if (d->n_txt_pad) txt = ggml_concat(c, txt, ggml_repeat_4d(c, DW(z, "cap_pad_token"), z->hidden, d->n_txt_pad, 1, 1), 1);
    if (d->n_img_pad) img = ggml_concat(c, img, ggml_repeat_4d(c, DW(z, "x_pad_token"), z->hidden, d->n_img_pad, 1, 1), 1);
    char p[64];
    for (int i = 0; i < z->refiners; i++) snprintf(p, sizeof(p), "context_refiner.%d", i), txt = joint_block(z, c, d->gf, p, txt, d->pos_t, d->ff, NULL);
    for (int i = 0; i < z->refiners; i++) snprintf(p, sizeof(p), "noise_refiner.%d", i), img = joint_block(z, c, d->gf, p, img, d->pos_i, d->ff, t_emb);
    T *x = ggml_concat(c, txt, img, 1);
    for (int i = 0; i < z->layers; i++) snprintf(p, sizeof(p), "layers.%d", i), x = joint_block(z, c, d->gf, p, x, d->pos_a, d->ff, t_emb);
    T *scale = lin(c, DW(z, "final_layer.adaLN_modulation.1.weight"), DW(z, "final_layer.adaLN_modulation.1.bias"), ggml_silu(c, t_emb), 1.f);
    x = ggml_mul(c, ggml_norm(c, x, 1e-6f), ggml_scale_bias(c, scale, 1.f, 1.f));
    x = lin(c, DW(z, "final_layer.linear.weight"), DW(z, "final_layer.linear.bias"), x, 1.f);
    d->out = ggml_view_2d(c, x, x->ne[0], d->n_img, x->nb[1], (size_t)L_txt * x->nb[1]);
    d->out = ggml_scale(c, ggml_cont(c, d->out), -1.f);
    ggml_set_output(d->out);
    ggml_build_forward_expand(d->gf, d->out);
}

static int z_picture(zimage_t *z, const ag_paint_picture *pic, int W, int H, const char *dd, float *lat, char *why, size_t why_len) {
    if (pic->w < 64 || pic->h < 64) { pp_say(why, why_len, "the picture is too small to be used, %dx%d: its sides are 64 pixels or more", pic->w, pic->h); return -1; }
    const double s = (double)W / pic->w > (double)H / pic->h ? (double)W / pic->w : (double)H / pic->h;
    int nw = (int)(pic->w * s + 0.5), nh = (int)(pic->h * s + 0.5);
    nw = nw < W ? W : nw, nh = nh < H ? H : nh;
    unsigned char *rgb = ag_picture_lanczos(pic->rgb, pic->w, pic->h, nw, nh);
    if (!rgb) { pp_say(why, why_len, "no memory for the picture"); return -1; }
    const int left = (nw - W) / 2, top = (nh - H) / 2;
    float *px = malloc(sizeof(float) * 3 * (size_t)W * H);
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) px[((size_t)c * H + y) * W + x] = 2.0f * ((float)rgb[((size_t)(top + y) * nw + left + x) * 3 + c] / 255.0f) - 1.0f;
    free(rgb);
    C *c = pp_g_begin(ZI_NODES);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, ZI_NODES, false);
    T *in = ggml_new_tensor_4d(c, GGML_TYPE_F32, W, H, 3, 1);
    ggml_set_input(in);
    T *mean = pp_vae_encode_graph(&z->vae, c, in);
    ggml_set_output(mean);
    ggml_build_forward_expand(gf, mean);
    ggml_backend_sched_reset(z->sched);
    if (!ggml_backend_sched_alloc_graph(z->sched, gf)) { ggml_free(c), free(px); pp_say(why, why_len, "the card has no room to read a picture of %dx%d", W, H); return -1; }
    ggml_backend_tensor_set(in, px, 0, ggml_nbytes(in));
    if (ggml_backend_sched_graph_compute(z->sched, gf) != GGML_STATUS_SUCCESS) { ggml_free(c), free(px); pp_say(why, why_len, "the picture could not be read on the card"); return -1; }
    ggml_backend_tensor_get(mean, lat, 0, ggml_nbytes(mean));
    ggml_free(c);
    const size_t n = (size_t)z->in_ch * (H / 8) * (W / 8);
    if (dd) {
        const int64_t sp[3] = {3, H, W}, sl[3] = {z->in_ch, H / 8, W / 8};
        ag_paint_dump(dd, "ref0_pixels", px, sp, 3);
        ag_paint_dump(dd, "ref0_mean", lat, sl, 3);
    }
    for (size_t i = 0; i < n; i++) lat[i] = (lat[i] - ZI_VAE_SHIFT) * ZI_VAE_SCALE;
    free(px);
    return 0;
}

static int z_paint(void *p, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len) {
    zimage_t *z = p;
    const char *dd = ask->dump;
    int W = ask->width > 0 ? ask->width : 1024, H = ask->height > 0 ? ask->height : 1024;
    const int steps = ask->steps > 0 ? ask->steps : 8;
    const float strength = ask->strength > 0 ? ask->strength : 0.6f;
    if (ask->n_pics == 1 && ask->width <= 0 && ask->height <= 0) {
        const double s = sqrt(1024.0 * 1024.0 / ((double)ask->pics[0].w * ask->pics[0].h));
        W = (int)(ask->pics[0].w * s) / 16 * 16, H = (int)(ask->pics[0].h * s) / 16 * 16;
        W = W < 256 ? 256 : W > 2048 ? 2048 : W, H = H < 256 ? 256 : H > 2048 ? 2048 : H;
    }
    int from = ask->n_pics ? (int)(steps - steps * (strength > 1 ? 1 : strength)) : 0;
    if (ask->n_pics && from < 1 && steps > 1) from = 1;
    if (ask->n_pics && (strength <= 0 || strength > 1 || from >= steps)) {
        pp_say(why, why_len, "strength is how far from the picture, more than 0 and at most 1: %.2f leaves none of its %d steps", strength, steps);
        return -1;
    }
    if (W % 16 || H % 16 || W < 64 || H < 64 || W > 2048 || H > 2048) {
        pp_say(why, why_len, "a picture's sides are each a multiple of 16 from 64 to 2048 (%dx%d asked)", W, H);
        return -1;
    }
    const int lw = W / 8, lh = H / 8, ch = z->in_ch, wp = lw / 2, hp = lh / 2;
    const uint64_t seed = ask->seed ? ask->seed : (uint64_t)time(NULL);
    double tm[4];
    tm[0] = pp_now_ms();
    float *ctx_states = NULL;
    int n_txt = 0;
    static const int te_layer[1] = {ZI_TE_LAYER};
    if (pp_qwen3_encode(&z->te, z->sched, prompt, "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", 0, 0, te_layer, 1, 0, dd,
                        &ctx_states, &n_txt, why, why_len) != 0)
        return -1;
    {
        const int64_t sh[2] = {n_txt, z->cap_dim};
        ag_paint_dump(dd, "context", ctx_states, sh, 2);
    }
    tm[1] = pp_now_ms();
    const size_t nl = (size_t)ch * lh * lw;
    float *x = malloc(sizeof(float) * nl), *sig = malloc(sizeof(float) * (size_t)(steps + 1));
    pp_philox_randn(seed, 0, x, (uint32_t)nl);
    sigmas_make(steps, sig);
    if (ask->n_pics) {
        float *pic = malloc(sizeof(float) * nl);
        if (z_picture(z, &ask->pics[0], W, H, dd, pic, why, why_len) != 0) { free(pic), free(x), free(sig), free(ctx_states); return -1; }
        for (size_t i = 0; i < nl; i++) x[i] = sig[from] * x[i] + (1.0f - sig[from]) * pic[i];
        free(pic);
    } else
        for (size_t i = 0; i < nl; i++) x[i] *= sig[0];
    {
        const int64_t sh[4] = {1, ch, lh, lw}, ss[1] = {steps + 1};
        ag_paint_dump(dd, "start", x, sh, 4);
        ag_paint_dump(dd, "sigmas", sig, ss, 1);
    }
    dit_graph_t d = {0};
    d.n_txt = n_txt, d.n_txt_pad = (ZI_SEQ_MULTI - n_txt % ZI_SEQ_MULTI) % ZI_SEQ_MULTI;
    d.hp = hp, d.wp = wp, d.n_img = hp * wp, d.n_img_pad = (ZI_SEQ_MULTI - d.n_img % ZI_SEQ_MULTI) % ZI_SEQ_MULTI;
    dit_build(z, &d);
    ggml_backend_sched_reset(z->sched);
    int rc = -1;
    float *tok = malloc(sizeof(float) * (size_t)d.n_img * 4 * ch), *flow = malloc(sizeof(float) * (size_t)d.n_img * 4 * ch);
    float *v = malloc(sizeof(float) * nl);
    const int L = d.n_txt + d.n_txt_pad + d.n_img + d.n_img_pad;
    const int L_txt = d.n_txt + d.n_txt_pad, L_img = d.n_img + d.n_img_pad;
    int32_t *pos = malloc(sizeof(int32_t) * 4 * (size_t)L);
    float ff[64];
    freq_factors_make(ff);
    if (!ggml_backend_sched_alloc_graph(z->sched, d.gf)) { pp_say(why, why_len, "the card has no room for a %dx%d picture's graph", W, H); goto done; }
    if (getenv("AG_PAINT_TIMES"))
        fprintf(stderr, "AG_PAINT_TIMES the DiT's graph: %d nodes, %d splits, %d copies\n", ggml_graph_n_nodes(d.gf), ggml_backend_sched_get_n_splits(z->sched),
                ggml_backend_sched_get_n_copies(z->sched));
    ggml_backend_tensor_set(d.txt, ctx_states, 0, ggml_nbytes(d.txt));
    pos_make(L_txt, wp, d.n_img, 0, L_txt, pos);
    ggml_backend_tensor_set(d.pos_t, pos, 0, ggml_nbytes(d.pos_t));
    pos_make(L_txt, wp, d.n_img, L_txt, L_img, pos);
    ggml_backend_tensor_set(d.pos_i, pos, 0, ggml_nbytes(d.pos_i));
    pos_make(L_txt, wp, d.n_img, 0, L, pos);
    ggml_backend_tensor_set(d.pos_a, pos, 0, ggml_nbytes(d.pos_a));
    ggml_backend_tensor_set(d.ff, ff, 0, ggml_nbytes(d.ff));
    const int profile = pp_prof_on(z->sched, z->card);
    for (int s = from; s < steps; s++) {
        const float sigma = sig[s], t = 1000.f - sigma * 1000.f;
        if (profile) pp_prof_mark(z->card);
        for (int py = 0; py < hp; py++)
            for (int px = 0; px < wp; px++)
                for (int iy = 0; iy < 2; iy++)
                    for (int ix = 0; ix < 2; ix++)
                        for (int c = 0; c < ch; c++)
                            tok[((size_t)(py * wp + px) * 4 + (size_t)(iy * 2 + ix)) * ch + c] = x[((size_t)c * lh + py * 2 + iy) * lw + px * 2 + ix];
        ggml_backend_tensor_set(d.img, tok, 0, ggml_nbytes(d.img));
        ggml_backend_tensor_set(d.t, &t, 0, sizeof(float));
        const double ts = pp_now_ms();
        if (ggml_backend_sched_graph_compute(z->sched, d.gf) != GGML_STATUS_SUCCESS) { pp_say(why, why_len, "the DiT failed on the card"); goto done; }
        ggml_backend_tensor_get(d.out, flow, 0, ggml_nbytes(d.out));
        if (getenv("AG_PAINT_TIMES")) fprintf(stderr, "AG_PAINT_TIMES step %d: %.0f ms\n", s, pp_now_ms() - ts);
        for (int py = 0; py < hp; py++)
            for (int px = 0; px < wp; px++)
                for (int iy = 0; iy < 2; iy++)
                    for (int ix = 0; ix < 2; ix++)
                        for (int c = 0; c < ch; c++)
                            v[((size_t)c * lh + py * 2 + iy) * lw + px * 2 + ix] = flow[((size_t)(py * wp + px) * 4 + (size_t)(iy * 2 + ix)) * ch + c];
        const float dt = sig[s + 1] - sigma;
        for (size_t i = 0; i < nl; i++) {
            const float den = x[i] + v[i] * (-sigma), dd2 = (x[i] - den) / sigma;
            x[i] = x[i] + dd2 * dt;
        }
        if (dd) {
            char nm[32];
            snprintf(nm, sizeof(nm), "step%d", s);
            const int64_t sh[4] = {1, ch, lh, lw};
            ag_paint_dump(dd, nm, x, sh, 4);
        }
    }
    tm[2] = pp_now_ms();
    if (profile) pp_prof_done(z->sched);
    ggml_free(d.c), d.c = NULL;
    {
        for (size_t i = 0; i < nl; i++) x[i] = x[i] / ZI_VAE_SCALE + ZI_VAE_SHIFT;
        C *c = pp_g_begin(ZI_NODES);
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, ZI_NODES, false);
        T *lat = ggml_new_tensor_4d(c, GGML_TYPE_F32, lw, lh, ch, 1);
        ggml_set_input(lat);
        T *img = pp_vae_decode_graph(&z->vae, c, lat);
        ggml_set_output(img);
        ggml_build_forward_expand(gf, img);
        ggml_backend_sched_reset(z->sched);
        if (!ggml_backend_sched_alloc_graph(z->sched, gf)) { ggml_free(c); pp_say(why, why_len, "the card has no room for the VAE at %dx%d", W, H); goto done; }
        ggml_backend_tensor_set(lat, x, 0, ggml_nbytes(lat));
        if (ggml_backend_sched_graph_compute(z->sched, gf) != GGML_STATUS_SUCCESS) { ggml_free(c); pp_say(why, why_len, "the VAE failed on the card"); goto done; }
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
                    float f = (px[((size_t)k * H + yy) * W + xx] + 1.0f) * 0.5f;
                    f = f < 0 ? 0 : f > 1 ? 1 : f;
                    out->rgb[((size_t)yy * W + xx) * 3 + k] = (unsigned char)(f * 255.0f + 0.5f);
                }
        free(px);
    }
    tm[3] = pp_now_ms();
    if (getenv("AG_PAINT_TIMES"))
        fprintf(stderr, "AG_PAINT_TIMES %.0f ms: the words %.0f, %d steps %.0f (%.0f a step), the VAE %.0f (%dx%d, %d words)\n", tm[3] - tm[0],
                tm[1] - tm[0], steps - from, tm[2] - tm[1], (tm[2] - tm[1]) / (steps - from), tm[3] - tm[2], W, H, n_txt);
    rc = 0;
done:
    if (d.c) ggml_free(d.c);
    free(ctx_states), free(x), free(sig), free(tok), free(flow), free(v), free(pos);
    return rc;
}

static const char *const Z_COMPANIONS[] = {"MaziyarPanahi/Qwen3-4B-GGUF/Qwen3-4B.Q4_K_M.gguf", "ChuckMcSneed/FLUX.1-dev/ae.safetensors", NULL};

const ag_paint_family ag_paint_z_image = {"z_image", is_z_image, z_open, z_paint, z_card_bytes, z_close, Z_COMPANIONS, 1};
