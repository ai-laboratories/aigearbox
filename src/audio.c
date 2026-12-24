#define _GNU_SOURCE
#include "aigearbox/audio.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "model_internal.h"
#include "part_load.h"

#define AUDIO_GRAPH_NODES 8192
#define CHUNK 12
#define MAX_PAST 12
#define NORM_EPS 1e-6f

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static int key_u32(const struct gguf_context *g, const char *k, int *out) {
    const int64_t i = gguf_find_key(g, k);
    if (i < 0) return -1;
    const enum gguf_type t = gguf_get_kv_type(g, i);
    if (t == GGUF_TYPE_UINT32) *out = (int)gguf_get_val_u32(g, i);
    else if (t == GGUF_TYPE_INT32) *out = gguf_get_val_i32(g, i);
    else return -1;
    return 0;
}

static int read_facts(const struct gguf_context *g, struct ggml_context *meta, ag_audio_facts *f, char *why, size_t why_len) {
    memset(f, 0, sizeof(*f));
    const int64_t kh = gguf_find_key(g, "clip.has_audio_encoder");
    if (kh < 0 || gguf_get_kv_type(g, kh) != GGUF_TYPE_BOOL || !gguf_get_val_bool(g, kh)) {
        say(why, why_len, "its projector has no sound part");
        return -1;
    }
    int64_t kt = gguf_find_key(g, "clip.audio.projector_type");
    if (kt < 0) kt = gguf_find_key(g, "clip.projector_type");
    const char *type = kt >= 0 && gguf_get_kv_type(g, kt) == GGUF_TYPE_STRING ? gguf_get_val_str(g, kt) : "";
    if (!strcmp(type, "lfm3a")) {
        f->kind = AG_AUDIO_LFM3A;
        const int64_t kv = gguf_find_key(g, "clip.has_vision_encoder");
        const int sees = kv >= 0 && gguf_get_kv_type(g, kv) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, kv);
        f->beg = sees ? "<|vision_start|>" : "", f->end = sees ? "<|vision_end|>" : "";
        const int64_t ke = gguf_find_key(g, "clip.audio.attention.layer_norm_epsilon");
        f->eps = ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, ke) : 1e-5f;
        if (key_u32(g, "clip.audio.embedding_length", &f->n_embd) || key_u32(g, "clip.audio.block_count", &f->n_layer) ||
            key_u32(g, "clip.audio.attention.head_count", &f->n_head) || key_u32(g, "clip.audio.attention.head_count_kv", &f->n_head_kv) ||
            key_u32(g, "clip.audio.feed_forward_length", &f->n_ff) || key_u32(g, "clip.audio.num_mel_bins", &f->n_mel) ||
            key_u32(g, "clip.audio.window_size", &f->attn_window) || f->n_head <= 0 || f->n_head_kv <= 0 || f->n_head % f->n_head_kv ||
            f->n_embd % f->n_head || f->n_mel <= 0 || f->n_mel % 8 || f->n_mel > 256 || f->attn_window <= 0) {
            say(why, why_len, "its sound part's settings are not whole (width, blocks, heads, feed-forward, mel bins, its window)");
            return -1;
        }
        const struct ggml_tensor *c0 = ggml_get_tensor(meta, "a.conv1d.0.weight"), *mm = ggml_get_tensor(meta, "mm.a.mlp.3.weight");
        if (!c0 || !mm) { say(why, why_len, "its sound part has no first convolution or no projection"); return -1; }
        f->n_ch = (int)c0->ne[3];
        f->n_out = (int)mm->ne[1];
        f->sample_rate = 16000, f->n_fft = 400, f->window = 400, f->hop = 160;
        f->segment = 3600 * f->sample_rate;
        return 0;
    }
    if (!strcmp(type, "lfm2a") || !strcmp(type, "d1omni_a")) {
        f->kind = AG_AUDIO_CONFORMER, f->d1omni = !strcmp(type, "d1omni_a"), f->beg = f->end = "";
        if (key_u32(g, "clip.audio.embedding_length", &f->n_embd) || key_u32(g, "clip.audio.block_count", &f->n_layer) ||
            key_u32(g, "clip.audio.attention.head_count", &f->n_head) || key_u32(g, "clip.audio.feed_forward_length", &f->n_ff) ||
            key_u32(g, "clip.audio.num_mel_bins", &f->n_mel) || f->n_head <= 0 || f->n_embd != 512 || f->n_embd % f->n_head || f->n_mel <= 0 ||
            f->n_mel % 8 || f->n_mel > 256) {
            say(why, why_len, "its sound part's settings are not whole (512 wide, blocks, heads, feed-forward, mel bins)");
            return -1;
        }
        const struct ggml_tensor *c0 = ggml_get_tensor(meta, "a.conv1d.0.weight"), *mm = ggml_get_tensor(meta, "mm.a.mlp.3.weight");
        if (!c0 || !mm) { say(why, why_len, "its sound part has no first convolution or no projection"); return -1; }
        f->n_ch = (int)c0->ne[3], f->n_out = (int)mm->ne[1];
        f->sample_rate = 16000, f->n_fft = 512, f->window = 400, f->hop = 160;
        f->segment = 3600 * f->sample_rate;
        return 0;
    }
    if (strcmp(type, "gemma4a")) {
        say(why, why_len, "its sound part is a %s projector; AIGearbox reads Gemma 4's (gemma4a), LFM3's (lfm3a), LFM2-Audio's (lfm2a) and d1-omni's (d1omni_a)",
            *type ? type : "nameless");
        return -1;
    }
    f->kind = AG_AUDIO_GEMMA4A, f->beg = "<|audio>", f->end = "<audio|>";
    if (key_u32(g, "clip.audio.embedding_length", &f->n_embd) || key_u32(g, "clip.audio.block_count", &f->n_layer) ||
        key_u32(g, "clip.audio.attention.head_count", &f->n_head) || key_u32(g, "clip.audio.feed_forward_length", &f->n_ff) ||
        key_u32(g, "clip.audio.num_mel_bins", &f->n_mel) || f->n_head <= 0 || f->n_embd % f->n_head || f->n_mel <= 0 || f->n_mel > 256) {
        say(why, why_len, "its sound part's settings are not whole (width, blocks, heads, feed-forward, mel bins)");
        return -1;
    }
    const struct ggml_tensor *c0 = ggml_get_tensor(meta, "a.conv1d.0.weight"), *mm = ggml_get_tensor(meta, "mm.a.input_projection.weight");
    if (!c0 || !mm) { say(why, why_len, "its sound part has no first convolution or no projection"); return -1; }
    f->n_ch = (int)c0->ne[3];
    f->n_out = (int)mm->ne[1];
    f->sample_rate = 16000, f->n_fft = 512, f->window = 320, f->hop = 160;
    f->segment = 30 * f->sample_rate;
    return 0;
}

int ag_audio_facts_of(const char *path, ag_audio_facts *f, char *why, size_t why_len) {
    if (!ag_file_is_gguf(path)) { say(why, why_len, "%s is not a GGUF file", path); return -1; }
    struct ggml_context *meta = NULL;
    struct gguf_init_params gp = {true, &meta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); return -1; }
    const int rc = read_facts(g, meta, f, why, why_len);
    gguf_free(g);
    if (meta) ggml_free(meta);
    return rc;
}

static int segment_shape(const ag_audio_facts *f, int n, int *padded, int *n_len, int *pt_frames) {
    const int pad_left = f->window / 2, with_left = n + pad_left;
    const int64_t pt = (with_left - (f->window + 1)) / f->hop + 1;
    const int64_t needed = (pt - 1) * f->hop + f->n_fft;
    const int total_pad = (int)(needed - n) > pad_left ? (int)(needed - n) : pad_left;
    *padded = total_pad + n;
    *n_len = (*padded - f->n_fft) / f->hop + 1;
    *pt_frames = (int)pt;
    if (*n_len <= 0 || *padded < f->n_fft) return -1;
    return 0;
}

static int lfm3a_padded(const ag_audio_facts *f, int n) { return n <= f->window ? f->window : n + (f->hop - (n - f->window) % f->hop) % f->hop; }

static int conformer_samples(const ag_audio_facts *f, int n) {
    if (!f->d1omni) return n;
    const int most = 30 * f->sample_rate, least = f->sample_rate / 2;
    n = n < most ? n : most;
    return n > least ? n : least;
}

int ag_audio_frames(const ag_audio_facts *f, int n) {
    if (f->kind == AG_AUDIO_LFM3A) return n <= 0 ? 0 : (lfm3a_padded(f, n) - f->n_fft) / f->hop + 1;
    if (f->kind == AG_AUDIO_CONFORMER) {
        if (n <= 0) return 0;
        const int nn = conformer_samples(f, n);
        return f->d1omni ? nn / f->hop : nn / f->hop + 1;
    }
    int padded, n_len, pt;
    if (n <= 0 || segment_shape(f, n, &padded, &n_len, &pt) != 0) return 0;
    const int kept = n_len < pt ? n_len : pt;
    return kept > 0 ? kept : 0;
}

int ag_audio_tokens(const ag_audio_facts *f, int n) {
    int t = ag_audio_frames(f, n);
    if (t <= 0) return 0;
    if (f->kind == AG_AUDIO_LFM3A || f->kind == AG_AUDIO_CONFORMER) return (((t + 1) / 2 + 1) / 2 + 1) / 2;
    for (int i = 0; i < 2; i++) t = (t - 1) / 2 + 1;
    return t;
}

void ag_sound_piece_free(ag_sound_piece *s) {
    if (!s) return;
    free(s->samples);
    s->samples = NULL, s->n = 0;
}

int ag_sound_pieces(const ag_audio_facts *f, const float *samples, int n, ag_sound_piece **pieces, int *n_pieces, char *why, size_t why_len) {
    *pieces = NULL, *n_pieces = 0;
    const int k = ag_audio_segments(f, n);
    if (k <= 0) { say(why, why_len, "the sound has no samples"); return -1; }
    ag_sound_piece *p = calloc((size_t)k, sizeof(*p));
    if (!p) { say(why, why_len, "no memory for the sound"); return -1; }
    for (int s = 0; s < k; s++) {
        const int len = n - s * f->segment < f->segment ? n - s * f->segment : f->segment;
        if (ag_audio_tokens(f, len) <= 0) {
            say(why, why_len, "the sound's last %d samples are too short for a spectrum (llama.cpp refuses such a sound too)", len);
            for (int i = 0; i < s; i++) ag_sound_piece_free(&p[i]);
            free(p);
            return -1;
        }
        p[s].n = len;
        p[s].samples = malloc(sizeof(float) * (size_t)len);
        if (!p[s].samples) {
            for (int i = 0; i < s; i++) ag_sound_piece_free(&p[i]);
            free(p);
            say(why, why_len, "no memory for the sound");
            return -1;
        }
        memcpy(p[s].samples, samples + (size_t)s * f->segment, sizeof(float) * (size_t)len);
        uint64_t h = 1469598103934665603ULL;
        const unsigned char *b = (const unsigned char *)p[s].samples;
        for (size_t i = 0; i < sizeof(float) * (size_t)len; i++) h = (h ^ b[i]) * 1099511628211ULL;
        p[s].hash = (h ^ (uint64_t)s) * 1099511628211ULL;
    }
    *pieces = p, *n_pieces = k;
    return 0;
}

size_t ag_audio_card_reserve(const ag_audio_facts *f) {
    if (f->kind == AG_AUDIO_CONFORMER) {
        const double t0 = 6000, t1 = (t0 + 1) / 2, t2 = (t1 + 1) / 2, t3 = (t2 + 1) / 2;
        const double bytes = 4.0 * t0 * (2.0 * f->n_fft + 2.0 * f->n_mel) + 4.0 * 2.0 * f->n_ch * (t1 * (f->n_mel / 2) + t2 * (f->n_mel / 4)) +
                             4.0 * t3 * (8.0 * f->n_embd + 2.0 * f->n_ff) + 4.0 * 3.0 * f->n_head * t3 * (2.0 * t3);
        return (size_t)(bytes * 1.5);
    }
    if (f->kind == AG_AUDIO_LFM3A) {
        const double t0 = 4000, t1 = (t0 + 1) / 2, t2 = (t1 + 1) / 2, t3 = (t2 + 1) / 2, n_kv = t3 + f->attn_window;
        const double bytes = 4.0 * 8192 * (2.0 * f->n_fft + 2.0 * f->n_mel) + 4.0 * 3.0 * f->n_ch * ((t1 + 2) * (f->n_mel / 2) + (t2 + 2) * (f->n_mel / 4)) +
                             4.0 * t3 * (6.0 * f->n_embd + 2.0 * f->n_ff) + 4.0 * n_kv * t3 * (1.0 + f->n_head);
        return (size_t)(bytes * 1.5);
    }
    const double t0 = ag_audio_frames(f, f->segment), t1 = (t0 - 1) / 2 + 1, t2 = (t1 - 1) / 2 + 1, w1 = (f->n_mel - 1) / 2 + 1,
                 w2 = (w1 - 1) / 2 + 1;
    const double bytes = 2.0 * 9.0 * f->n_ch * w2 * t2 + 4.0 * 3.0 * w1 * (t1 + 2) * f->n_ch + 4.0 * t2 * (6.0 * f->n_embd + 2.0 * f->n_ff) +
                         4.0 * t0 * (3.0 * f->n_fft + 2.0 * f->n_mel);
    return (size_t)(bytes * 1.5);
}

typedef struct { float in_min, in_max, out_min, out_max; } clamp_t;

typedef struct {
    struct ggml_tensor *ff_norm, *ff_up, *ff_down, *ff_post;
    struct ggml_tensor *attn_pre, *q_w, *k_w, *v_w, *o_w, *k_rel, *per_dim, *per_dim_k, *attn_post;
    struct ggml_tensor *norm_conv, *pw1, *dw, *dw_b, *conv_norm, *pw2;
    struct ggml_tensor *ff1_norm, *ff1_up, *ff1_down, *ff1_post;
    struct ggml_tensor *ln2;
    struct ggml_tensor *l_ln1, *l_ln2, *l_pw1, *l_dw, *l_pw2, *l_q, *l_k, *l_v, *l_o, *l_qn, *l_kn, *l_up, *l_gate, *l_down;
    struct ggml_tensor *c_ff_nw, *c_ff_nb, *c_up_w, *c_up_b, *c_down_w, *c_down_b, *c_ln1_w, *c_ln1_b, *c_q_w, *c_q_b, *c_k_w, *c_k_b;
    struct ggml_tensor *c_v_w, *c_v_b, *c_o_w, *c_o_b, *c_pbu, *c_pbv, *c_lpos, *c_nc_w, *c_nc_b, *c_pw1_w, *c_pw1_b, *c_dw_w, *c_dw_b;
    struct ggml_tensor *c_cn_w, *c_cn_b, *c_pw2_w, *c_pw2_b, *c_ff1_nw, *c_ff1_nb, *c_up1_w, *c_up1_b, *c_down1_w, *c_down1_b, *c_ln2_w, *c_ln2_b;
    clamp_t c_ff_up, c_ff_down, c_q, c_k, c_v, c_o, c_pw1, c_pw2, c_ff1_up, c_ff1_down;
} alayer_t;

struct ag_audio {
    ag_audio_facts f;
    struct ag_model *m;
    struct ggml_context *meta, *wctx;
    struct gguf_context *g;
    ggml_backend_buffer_t weights;
    ggml_backend_t cpu;
    ggml_backend_sched_t sched;
    struct ggml_tensor *conv_w[2], *conv_b[2], *conv_norm[2], *inp_proj_w, *inp_proj_b, *out_proj_w, *out_proj_b, *soft_norm, *mm_proj_w;
    clamp_t c_inp_proj, c_out_proj, c_mm_proj;
    alayer_t *layers;
    int d_head;
    struct ggml_tensor *ds_w[7], *ds_b[7], *post_ln, *mm0_w, *mm0_b, *mm1_w, *mm1_b, *mm3_w, *mm3_b;
    struct ggml_tensor *mm4_w, *mm4_b, *mm5_w, *mm5_b, *mm6_w, *mm6_b;
    int flash;
    float *dft, *filters;
};

static struct ggml_tensor *need(ag_audio *a, const char *name, int *missing) {
    struct ggml_tensor *t = ggml_get_tensor(a->wctx, name);
    if (!t) *missing = 1;
    return t;
}

static struct ggml_tensor *maybe(ag_audio *a, const char *name) { return ggml_get_tensor(a->wctx, name); }

static float scalar_of(ag_audio *a, const char *name, float dflt) {
    struct ggml_tensor *t = ggml_get_tensor(a->wctx, name);
    if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) < 1) return dflt;
    float x = dflt;
    ggml_backend_tensor_get(t, &x, 0, sizeof(float));
    return x;
}

static clamp_t clamp_of(ag_audio *a, const char *stem) {
    char nm[128];
    clamp_t c;
    snprintf(nm, sizeof(nm), "%s.input_max", stem), c.in_max = scalar_of(a, nm, FLT_MAX);
    snprintf(nm, sizeof(nm), "%s.input_min", stem), c.in_min = scalar_of(a, nm, -FLT_MAX);
    snprintf(nm, sizeof(nm), "%s.output_max", stem), c.out_max = scalar_of(a, nm, FLT_MAX);
    snprintf(nm, sizeof(nm), "%s.output_min", stem), c.out_min = scalar_of(a, nm, -FLT_MAX);
    return c;
}

static void spectrum_tables(ag_audio *a) {
    const ag_audio_facts *f = &a->f;
    const int n_fft = f->n_fft, bins = n_fft / 2 + 1;
    if (f->kind == AG_AUDIO_LFM3A || f->kind == AG_AUDIO_CONFORMER) {
        float *sin_t = malloc(sizeof(float) * (size_t)n_fft), *cos_t = malloc(sizeof(float) * (size_t)n_fft), *hann = calloc((size_t)n_fft, sizeof(float));
        const int sym = f->kind == AG_AUDIO_CONFORMER, off = (n_fft - f->window) / 2;
        for (int i = 0; i < n_fft; i++) {
            const double theta = (2 * M_PI * i) / n_fft;
            sin_t[i] = sinf((float)theta), cos_t[i] = cosf((float)theta);
        }
        for (int i = 0; i < f->window; i++)
            hann[(sym ? off : 0) + i] = (float)(0.5 * (1.0 - cosf((float)((2.0 * M_PI * i) / (double)(uint32_t)(f->window - sym)))));
        a->dft = malloc(sizeof(float) * 2 * (size_t)bins * (size_t)n_fft);
        for (int k = 0; k < bins; k++)
            for (int j = 0; j < n_fft; j++) {
                const int q = (int)(((int64_t)j * k) % n_fft);
                a->dft[(size_t)k * n_fft + j] = hann[j] * cos_t[q];
                a->dft[(size_t)(k + bins) * n_fft + j] = hann[j] * sin_t[q];
            }
        free(sin_t), free(cos_t), free(hann);
        const int n_mel = f->n_mel;
        const double min_log_hz = 1000.0, lin_slope = 3 / 200., min_log_mel = min_log_hz * lin_slope, log_step = log(6.4) / 27.0;
        const double fmax = 0.5f * f->sample_rate, bin_hz_step = (double)f->sample_rate / (double)n_fft;
        const double m_lo = 0.0, m_hi = fmax < min_log_hz ? fmax * lin_slope : min_log_mel + log(fmax / min_log_hz) / log_step;
        double *hz = malloc(sizeof(double) * (size_t)(n_mel + 2));
        for (int i = 0; i < n_mel + 2; i++) {
            const double mel = m_lo + (m_hi - m_lo) * ((double)i / (n_mel + 1));
            hz[i] = mel < min_log_mel ? mel / lin_slope : min_log_hz * exp((mel - min_log_mel) * log_step);
        }
        a->filters = calloc((size_t)n_mel * (size_t)bins, sizeof(float));
        for (int m = 0; m < n_mel; m++) {
            const double fl = hz[m], fc = hz[m + 1], fr = hz[m + 2];
            const double dl = fc - fl > 1e-30 ? fc - fl : 1e-30, dr = fr - fc > 1e-30 ? fr - fc : 1e-30;
            const double enorm = 2.0 / (fr - fl > 1e-30 ? fr - fl : 1e-30);
            for (int k = 0; k < bins; k++) {
                const double fq = k * bin_hz_step;
                double w = 0.0;
                if (fq >= fl && fq <= fc) w = (fq - fl) / dl;
                else if (fq > fc && fq <= fr) w = (fr - fq) / dr;
                a->filters[(size_t)m * bins + k] = (float)(w * enorm * 1.0f);
            }
        }
        free(hz);
        return;
    }
    float *sin_t = malloc(sizeof(float) * (size_t)n_fft), *cos_t = malloc(sizeof(float) * (size_t)n_fft);
    for (int i = 0; i < n_fft; i++) {
        const double theta = (2 * M_PI * i) / n_fft;
        sin_t[i] = sinf((float)theta);
        cos_t[i] = cosf((float)theta);
    }
    float *hann = calloc((size_t)n_fft, sizeof(float));
    for (int i = 0; i < f->window; i++) hann[i] = 0.5f - 0.5f * cosf((2.0f * (float)M_PI * (float)(uint32_t)i) / (float)f->window);
    a->dft = malloc(sizeof(float) * 2 * (size_t)bins * (size_t)n_fft);
    for (int k = 0; k < bins; k++)
        for (int j = 0; j < n_fft; j++) {
            const int q = (int)(((int64_t)j * k) % n_fft);
            a->dft[(size_t)k * n_fft + j] = hann[j] * cos_t[q];
            a->dft[(size_t)(k + bins) * n_fft + j] = hann[j] * sin_t[q];
        }
    free(sin_t), free(cos_t), free(hann);
    const int n_mel = f->n_mel;
    const float fmin = 0.0f, fmax = (float)f->sample_rate / 2.0f;
    const double bin_hz_step = (double)f->sample_rate / (double)n_fft;
    const double m_lo = 2595.0 * log10(1.0 + (double)fmin / 700.0), m_hi = 2595.0 * log10(1.0 + (double)fmax / 700.0);
    double *hz = malloc(sizeof(double) * (size_t)(n_mel + 2));
    for (int i = 0; i < n_mel + 2; i++) {
        const double mel = m_lo + (m_hi - m_lo) * ((double)i / (n_mel + 1));
        hz[i] = 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
    }
    a->filters = calloc((size_t)n_mel * (size_t)bins, sizeof(float));
    for (int m = 0; m < n_mel; m++) {
        const double fl = hz[m], fc = hz[m + 1], fr = hz[m + 2];
        const double dl = fc - fl > 1e-30 ? fc - fl : 1e-30, dr = fr - fc > 1e-30 ? fr - fc : 1e-30;
        const double enorm = 1.0;
        for (int k = 0; k < bins; k++) {
            const double fq = k * bin_hz_step;
            double w = 0.0;
            if (fq >= fl && fq <= fc) w = (fq - fl) / dl;
            else if (fq > fc && fq <= fr) w = (fr - fq) / dr;
            a->filters[(size_t)m * bins + k] = (float)(w * enorm * 1.0f);
        }
    }
    free(hz);
}

ag_audio *ag_audio_open(const char *path, struct ag_model *m, char *why, size_t why_len) {
    if (!m || !m->card) { say(why, why_len, "the model is not placed on a card, so its sound part cannot be"); return NULL; }
    ag_audio *a = calloc(1, sizeof(*a));
    a->m = m;
    struct gguf_init_params gp = {true, &a->meta};
    a->g = gguf_init_from_file(path, gp);
    if (!a->g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); free(a); return NULL; }
    if (read_facts(a->g, a->meta, &a->f, why, why_len) != 0) { ag_audio_close(a); return NULL; }
    if (a->f.n_out != m->hp.n_embd) {
        say(why, why_len, "its sound part gives tokens %d wide, its model takes %d: they are not one model's", a->f.n_out, m->hp.n_embd);
        ag_audio_close(a);
        return NULL;
    }
    if (a->f.kind == AG_AUDIO_CONFORMER) {
        static const char *const hear[2] = {"a.", "mm.a."};
        if (ag_part_load(path, a->g, a->meta, hear, 2, 1, m->card, &a->wctx, &a->weights, why, why_len) != 0) { ag_audio_close(a); return NULL; }
        a->d_head = a->f.n_embd / a->f.n_head;
        int missing = 0;
        char nm[96];
        static const int dsi[5] = {0, 2, 3, 5, 6};
        for (int i = 0; i < 5; i++) {
            snprintf(nm, sizeof(nm), "a.conv1d.%d.weight", dsi[i]), a->ds_w[dsi[i]] = need(a, nm, &missing);
            snprintf(nm, sizeof(nm), "a.conv1d.%d.bias", dsi[i]), a->ds_b[dsi[i]] = need(a, nm, &missing);
        }
        a->out_proj_w = need(a, "a.pre_encode.out.weight", &missing), a->out_proj_b = need(a, "a.pre_encode.out.bias", &missing);
        a->mm0_w = need(a, "mm.a.mlp.0.weight", &missing), a->mm0_b = need(a, "mm.a.mlp.0.bias", &missing);
        a->mm1_w = need(a, "mm.a.mlp.1.weight", &missing), a->mm1_b = need(a, "mm.a.mlp.1.bias", &missing);
        a->mm3_w = need(a, "mm.a.mlp.3.weight", &missing), a->mm3_b = need(a, "mm.a.mlp.3.bias", &missing);
        if (a->f.d1omni) {
            a->mm4_w = need(a, "mm.a.mlp.4.weight", &missing), a->mm4_b = need(a, "mm.a.mlp.4.bias", &missing);
            a->mm5_w = need(a, "mm.a.mlp.5.weight", &missing), a->mm5_b = need(a, "mm.a.mlp.5.bias", &missing);
            a->mm6_w = need(a, "mm.a.mlp.6.weight", &missing), a->mm6_b = need(a, "mm.a.mlp.6.bias", &missing);
        }
        a->layers = calloc((size_t)a->f.n_layer, sizeof(alayer_t));
        for (int il = 0; il < a->f.n_layer && !missing; il++) {
            alayer_t *L = &a->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "a.blk.%d.%s", il, suffix), L->field = need(a, nm, &missing))
            T(c_ff_nw, "ffn_norm.weight"), T(c_ff_nb, "ffn_norm.bias"), T(c_up_w, "ffn_up.weight"), T(c_up_b, "ffn_up.bias");
            T(c_down_w, "ffn_down.weight"), T(c_down_b, "ffn_down.bias"), T(c_ln1_w, "ln1.weight"), T(c_ln1_b, "ln1.bias");
            T(c_q_w, "attn_q.weight"), T(c_q_b, "attn_q.bias"), T(c_k_w, "attn_k.weight"), T(c_k_b, "attn_k.bias");
            T(c_v_w, "attn_v.weight"), T(c_v_b, "attn_v.bias"), T(c_o_w, "attn_out.weight"), T(c_o_b, "attn_out.bias");
            T(c_pbu, "pos_bias_u"), T(c_pbv, "pos_bias_v"), T(c_lpos, "linear_pos.weight"), T(c_nc_w, "norm_conv.weight"), T(c_nc_b, "norm_conv.bias");
            T(c_pw1_w, "conv_pw1.weight"), T(c_pw1_b, "conv_pw1.bias"), T(c_dw_w, "conv_dw.weight"), T(c_dw_b, "conv_dw.bias");
            T(c_cn_w, "conv_norm.weight"), T(c_cn_b, "conv_norm.bias"), T(c_pw2_w, "conv_pw2.weight"), T(c_pw2_b, "conv_pw2.bias");
            T(c_ff1_nw, "ffn_norm_1.weight"), T(c_ff1_nb, "ffn_norm_1.bias"), T(c_up1_w, "ffn_up_1.weight"), T(c_up1_b, "ffn_up_1.bias");
            T(c_down1_w, "ffn_down_1.weight"), T(c_down1_b, "ffn_down_1.bias"), T(c_ln2_w, "ln2.weight"), T(c_ln2_b, "ln2.bias");
#undef T
        }
        if (missing) { say(why, why_len, "its sound part lacks a tensor its kind needs"); ag_audio_close(a); return NULL; }
        spectrum_tables(a);
        a->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        ggml_backend_t backends[2] = {m->card, a->cpu};
        ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), ggml_backend_cpu_buffer_type()};
        a->sched = ggml_backend_sched_new(backends, bufts, a->cpu ? 2 : 1, AUDIO_GRAPH_NODES, false, true);
        return a;
    }
    if (a->f.kind == AG_AUDIO_LFM3A) {
        static const char *const hear[3] = {"a.", "mm.a.", "!a.gen."};
        if (ag_part_load(path, a->g, a->meta, hear, 3, 1, m->card, &a->wctx, &a->weights, why, why_len) != 0) { ag_audio_close(a); return NULL; }
        a->d_head = a->f.n_embd / a->f.n_head;
        a->flash = -1;
        int missing = 0;
        char nm[96];
        static const int dsi[5] = {0, 2, 3, 5, 6};
        for (int i = 0; i < 5; i++) {
            snprintf(nm, sizeof(nm), "a.conv1d.%d.weight", dsi[i]), a->ds_w[dsi[i]] = need(a, nm, &missing);
            snprintf(nm, sizeof(nm), "a.conv1d.%d.bias", dsi[i]), a->ds_b[dsi[i]] = need(a, nm, &missing);
        }
        a->out_proj_w = need(a, "a.pre_encode.out.weight", &missing), a->out_proj_b = need(a, "a.pre_encode.out.bias", &missing);
        a->post_ln = need(a, "a.post_ln.weight", &missing);
        a->mm0_w = need(a, "mm.a.mlp.0.weight", &missing), a->mm0_b = need(a, "mm.a.mlp.0.bias", &missing);
        a->mm1_w = need(a, "mm.a.mlp.1.weight", &missing), a->mm1_b = need(a, "mm.a.mlp.1.bias", &missing);
        a->mm3_w = need(a, "mm.a.mlp.3.weight", &missing), a->mm3_b = need(a, "mm.a.mlp.3.bias", &missing);
        a->layers = calloc((size_t)a->f.n_layer, sizeof(alayer_t));
        for (int il = 0; il < a->f.n_layer && !missing; il++) {
            alayer_t *L = &a->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "a.blk.%d.%s", il, suffix), L->field = need(a, nm, &missing))
#define M(field, suffix) (snprintf(nm, sizeof(nm), "a.blk.%d.%s", il, suffix), L->field = maybe(a, nm))
            T(l_ln1, "ln1.weight"), T(l_ln2, "ln2.weight"), T(l_up, "ffn_up.weight"), T(l_gate, "ffn_gate.weight"), T(l_down, "ffn_down.weight");
            M(l_pw1, "conv_pw1.weight"), M(l_dw, "conv_dw.weight"), M(l_pw2, "conv_pw2.weight");
            M(l_q, "attn_q.weight"), M(l_k, "attn_k.weight"), M(l_v, "attn_v.weight"), M(l_o, "attn_out.weight");
            M(l_qn, "attn_q_norm.weight"), M(l_kn, "attn_k_norm.weight");
#undef T
#undef M
            const int conv = L->l_pw1 && L->l_dw && L->l_pw2, attn = L->l_q && L->l_k && L->l_v && L->l_o && L->l_qn && L->l_kn;
            if (conv == attn) missing = 1;
        }
        if (missing) { say(why, why_len, "its sound part lacks a tensor its kind needs"); ag_audio_close(a); return NULL; }
        spectrum_tables(a);
        a->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        ggml_backend_t backends[2] = {m->card, a->cpu};
        ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), ggml_backend_cpu_buffer_type()};
        a->sched = ggml_backend_sched_new(backends, bufts, a->cpu ? 2 : 1, AUDIO_GRAPH_NODES, false, true);
        return a;
    }
    static const char *const mine[2] = {"a.", "mm.a."};
    if (ag_part_load(path, a->g, a->meta, mine, 2, 1, m->card, &a->wctx, &a->weights, why, why_len) != 0) { ag_audio_close(a); return NULL; }
    a->d_head = a->f.n_embd / a->f.n_head;
    int missing = 0;
    char nm[96];
    for (int i = 0; i < 2; i++) {
        snprintf(nm, sizeof(nm), "a.conv1d.%d.weight", i), a->conv_w[i] = need(a, nm, &missing);
        snprintf(nm, sizeof(nm), "a.conv1d.%d.bias", i), a->conv_b[i] = maybe(a, nm);
        snprintf(nm, sizeof(nm), "a.conv1d.%d.norm.weight", i), a->conv_norm[i] = maybe(a, nm);
    }
    a->inp_proj_w = need(a, "a.input_projection.weight", &missing);
    a->inp_proj_b = maybe(a, "a.input_projection.bias");
    a->out_proj_w = maybe(a, "a.pre_encode.out.weight");
    a->out_proj_b = maybe(a, "a.pre_encode.out.bias");
    a->soft_norm = maybe(a, "mm.a.soft_emb_norm.weight");
    a->mm_proj_w = maybe(a, "mm.a.input_projection.weight");
    a->layers = calloc((size_t)a->f.n_layer, sizeof(alayer_t));
    for (int il = 0; il < a->f.n_layer && !missing; il++) {
        alayer_t *L = &a->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "a.blk.%d.%s", il, suffix), L->field = need(a, nm, &missing))
#define M(field, suffix) (snprintf(nm, sizeof(nm), "a.blk.%d.%s", il, suffix), L->field = maybe(a, nm))
        T(ff_norm, "ffn_norm.weight"), T(ff_up, "ffn_up.weight"), T(ff_down, "ffn_down.weight"), M(ff_post, "ffn_post_norm.weight");
        M(attn_pre, "attn_pre_norm.weight"), M(q_w, "attn_q.weight"), M(k_w, "attn_k.weight"), M(v_w, "attn_v.weight");
        M(o_w, "attn_out.weight"), M(k_rel, "attn_k_rel.weight"), M(per_dim, "per_dim_scale.weight"), M(per_dim_k, "per_dim_k_scale.weight");
        M(attn_post, "attn_post_norm.weight");
        M(norm_conv, "conv_norm.weight"), T(pw1, "conv_pw1.weight"), T(dw, "conv_dw.weight"), M(dw_b, "conv_dw.bias");
        M(conv_norm, "norm_conv.weight"), T(pw2, "conv_pw2.weight");
        T(ff1_norm, "ffn_norm_1.weight"), T(ff1_up, "ffn_up_1.weight"), T(ff1_down, "ffn_down_1.weight"), M(ff1_post, "ffn_post_norm_1.weight");
        M(ln2, "ln2.weight");
#undef T
#undef M
    }
    if (missing) { say(why, why_len, "its sound part lacks a tensor its kind needs"); ag_audio_close(a); return NULL; }
    a->c_inp_proj = clamp_of(a, "a.input_projection");
    a->c_out_proj = clamp_of(a, "a.pre_encode.out");
    a->c_mm_proj = clamp_of(a, "mm.a.input_projection");
    for (int il = 0; il < a->f.n_layer; il++) {
        alayer_t *L = &a->layers[il];
        static const char *const names[10] = {"ffn_up", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_out", "conv_pw1", "conv_pw2", "ffn_up_1", "ffn_down_1"};
        clamp_t *cs[10] = {&L->c_ff_up, &L->c_ff_down, &L->c_q, &L->c_k, &L->c_v, &L->c_o, &L->c_pw1, &L->c_pw2, &L->c_ff1_up, &L->c_ff1_down};
        for (int k = 0; k < 10; k++) {
            snprintf(nm, sizeof(nm), "a.blk.%d.%s", il, names[k]);
            *cs[k] = clamp_of(a, nm);
        }
    }
    spectrum_tables(a);
    a->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_t backends[2] = {m->card, a->cpu};
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), ggml_backend_cpu_buffer_type()};
    a->sched = ggml_backend_sched_new(backends, bufts, a->cpu ? 2 : 1, AUDIO_GRAPH_NODES, false, true);
    return a;
}

void ag_audio_close(ag_audio *a) {
    if (!a) return;
    if (a->sched) ggml_backend_sched_free(a->sched);
    if (a->cpu) ggml_backend_free(a->cpu);
    if (a->weights) ggml_backend_buffer_free(a->weights);
    if (a->wctx) ggml_free(a->wctx);
    if (a->g) gguf_free(a->g);
    if (a->meta) ggml_free(a->meta);
    free(a->layers), free(a->dft), free(a->filters);
    free(a);
}

const ag_audio_facts *ag_audio_facts_get(const ag_audio *a) { return &a->f; }
size_t ag_audio_card_bytes(const ag_audio *a) { return a->weights ? ggml_backend_buffer_get_size(a->weights) : 0; }

static bool audio_trace(struct ggml_tensor *t, bool ask, void *ud);

static int log_mel(ag_audio *a, const float *samples, int n_frames, float *out, char *why, size_t why_len) {
    const ag_audio_facts *f = &a->f;
    const int64_t bins = f->n_fft / 2 + 1, frame = (bins - 1) * 2, n_mel = f->n_mel, max_frames = 8192;
    for (int64_t off = 0; off < n_frames; off += max_frames) {
        const int64_t n_cur = n_frames - off < max_frames ? n_frames - off : max_frames;
        struct ggml_init_params ip = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), NULL, true};
        struct ggml_context *c = ggml_init(ip);
        struct ggml_tensor *inp = ggml_new_tensor_1d(c, GGML_TYPE_F32, (n_cur - 1) * f->hop + frame);
        struct ggml_tensor *dft = ggml_new_tensor_2d(c, GGML_TYPE_F32, frame, 2 * bins);
        struct ggml_tensor *fil = ggml_new_tensor_2d(c, GGML_TYPE_F32, bins, n_mel);
        ggml_set_input(inp), ggml_set_input(dft), ggml_set_input(fil);
        struct ggml_tensor *cur = ggml_cont(c, ggml_view_2d(c, inp, frame, n_cur, (size_t)f->hop * ggml_element_size(inp), 0));
        cur = ggml_mul_mat(c, dft, cur);
        ggml_prec_set_src(cur, GGML_PREC_F32, 1);
        cur = ggml_sqr(c, cur);
        cur = ggml_add(c, ggml_view_2d(c, cur, bins, n_cur, cur->nb[1], 0), ggml_view_2d(c, cur, bins, n_cur, cur->nb[1], (size_t)bins * ggml_element_size(cur)));
        const int lfm3 = f->kind == AG_AUDIO_LFM3A, conf = f->kind == AG_AUDIO_CONFORMER;
        if (!lfm3 && !conf) cur = ggml_sqrt(c, cur);
        cur = ggml_mul_mat(c, cur, fil);
        ggml_prec_set_src(cur, GGML_PREC_F32, 1);
        if (conf) cur = ggml_scale_bias(c, cur, 1.0f, 5.960464477539063e-08f);
        else cur = ggml_clamp(c, cur, lfm3 ? 1e-12f : 0.001f, FLT_MAX);
        cur = ggml_log(c, cur);
        if (lfm3) cur = ggml_scale(c, cur, 1.0f / logf(10.0f));
        ggml_set_output(cur);
        struct ggml_cgraph *gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, cur);
        ggml_backend_sched_reset(a->sched);
        ggml_backend_sched_set_eval_callback(a->sched, getenv("AG_TRACE_AUDIO") ? audio_trace : NULL, NULL);
        if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room for the sound's spectrum"); ggml_free(c); return -1; }
        ggml_backend_tensor_set(inp, samples + off * f->hop, 0, ggml_nbytes(inp));
        ggml_backend_tensor_set(dft, a->dft, 0, ggml_nbytes(dft));
        ggml_backend_tensor_set(fil, a->filters, 0, ggml_nbytes(fil));
        const enum ggml_status st = ggml_backend_sched_graph_compute(a->sched, gf);
        if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the sound's spectrum failed (%d)", (int)st); ggml_free(c); return -1; }
        for (int64_t j = 0; j < n_mel; j++) ggml_backend_tensor_get(cur, out + j * n_frames + off, (size_t)j * cur->nb[1], (size_t)n_cur * ggml_element_size(cur));
        ggml_free(c);
    }
    return 0;
}

int ag_audio_mel(ag_audio *a, const float *samples, int n, float *mel, char *why, size_t why_len) {
    const ag_audio_facts *f = &a->f;
    if (f->kind == AG_AUDIO_CONFORMER) {
        if (n <= 0) { say(why, why_len, "a piece of the sound has no samples"); return -1; }
        const int nn = conformer_samples(f, n), pad = f->n_fft / 2, np = nn + 2 * pad, n_len = (np - f->n_fft) / f->hop + 1;
        float *buf = calloc((size_t)np, sizeof(float)), *full = malloc(sizeof(float) * (size_t)n_len * f->n_mel);
        if (!buf || !full) { free(buf), free(full); say(why, why_len, "no memory for the sound's spectrum"); return -1; }
        memcpy(buf + pad, samples, sizeof(float) * (size_t)(n < nn ? n : nn));
        float prev = buf[pad];
        for (int i = pad + 1; i + pad < np; i++) {
            const float cur = buf[i];
            buf[i] = cur - 0.97f * prev, prev = cur;
        }
        const int rc = log_mel(a, buf, n_len, full, why, why_len);
        free(buf);
        if (rc != 0) { free(full); return -1; }
        const int eff = nn / f->hop, frames = ag_audio_frames(f, n);
        if (eff < 2) { free(full); say(why, why_len, "a sound of %d samples is too short to be normed (llama.cpp refuses it too)", n); return -1; }
        for (int j = 0; j < f->n_mel; j++) {
            float *row = full + (size_t)j * n_len;
            double mean = 0, var = 0;
            for (int t = 0; t < eff; t++) mean += row[t];
            mean /= eff;
            for (int t = 0; t < eff; t++) var += (row[t] - mean) * (row[t] - mean);
            var /= eff - 1;
            const double mstd = sqrt(var) + 1e-5;
            for (int t = 0; t < eff; t++) row[t] = (float)((row[t] - mean) / mstd);
            for (int t = eff; t < n_len; t++) row[t] = 0.0f;
            memcpy(mel + (size_t)j * frames, row, sizeof(float) * (size_t)frames);
        }
        free(full);
        return 0;
    }
    if (f->kind == AG_AUDIO_LFM3A) {
        if (n <= 0) { say(why, why_len, "a piece of the sound has no samples"); return -1; }
        const int padded = lfm3a_padded(f, n), frames = ag_audio_frames(f, n);
        float *buf = calloc((size_t)padded, sizeof(float));
        if (!buf) { say(why, why_len, "no memory for the sound's spectrum"); return -1; }
        memcpy(buf, samples, sizeof(float) * (size_t)n);
        const int rc = log_mel(a, buf, frames, mel, why, why_len);
        free(buf);
        if (rc == 0)
            for (size_t i = 0; i < (size_t)frames * f->n_mel; i++) mel[i] = (mel[i] + 4.0f) / 4.0f;
        return rc;
    }
    int padded, n_len, pt;
    if (n <= 0 || segment_shape(f, n, &padded, &n_len, &pt) != 0 || pt <= 0) {
        say(why, why_len, "a piece of the sound of %d samples is too short for its spectrum", n);
        return -1;
    }
    if (n_len != pt) {
        say(why, why_len, "a piece of the sound of %d samples gives %d frames, not %d", n, n_len, pt);
        return -1;
    }
    float *buf = calloc((size_t)padded, sizeof(float));
    if (!buf) { say(why, why_len, "no memory for the sound's spectrum"); return -1; }
    memcpy(buf + f->window / 2, samples, sizeof(float) * (size_t)n);
    const int rc = log_mel(a, buf, n_len, mel, why, why_len);
    free(buf);
    return rc;
}

static struct ggml_tensor *clamped_mm(struct ggml_context *c, struct ggml_tensor *w, const clamp_t *cl, struct ggml_tensor *x) {
    x = ggml_clamp(c, x, cl->in_min, cl->in_max);
    x = ggml_mul_mat(c, w, x);
    return ggml_clamp(c, x, cl->out_min, cl->out_max);
}

static struct ggml_tensor *rms(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w) {
    x = ggml_rms_norm(c, x, NORM_EPS);
    return w ? ggml_mul(c, x, w) : x;
}

static struct ggml_tensor *half_ffn(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *norm, struct ggml_tensor *up, const clamp_t *cu,
                                    struct ggml_tensor *down, const clamp_t *cd, struct ggml_tensor *post) {
    x = rms(c, x, norm);
    x = clamped_mm(c, up, cu, x);
    x = ggml_silu(c, x);
    x = clamped_mm(c, down, cd, x);
    return post ? rms(c, x, post) : x;
}

#define MAX_STATES (3 + 3 * 64)
typedef struct {
    struct ggml_tensor *in[MAX_STATES], *out[MAX_STATES];
    int n_in, n_out;
} states_t;

static struct ggml_tensor *slot_new(struct ggml_context *c, states_t *st, int64_t ne0, int64_t ne1) {
    struct ggml_tensor *t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1);
    ggml_set_input(t);
    st->in[st->n_in++] = t;
    return t;
}

static void slot_out(states_t *st, struct ggml_tensor *t) {
    ggml_set_output(t);
    st->out[st->n_out++] = t;
}

static struct ggml_tensor *build(ag_audio *a, struct ggml_context *c, struct ggml_cgraph *gf, int frames, struct ggml_tensor **raw_out,
                                 struct ggml_tensor **pos_emb_out, struct ggml_tensor **mask_out, states_t *st) {
    const ag_audio_facts *f = &a->f;
    const int64_t D = a->d_head, H = f->n_head;
    const float res_weight = 0.5f;
    struct ggml_tensor *s_pos = slot_new(c, st, 1, 1), *s_sscp[2];
    s_sscp[0] = slot_new(c, st, f->n_mel, 1);
    s_sscp[1] = slot_new(c, st, (f->n_mel - 1) / 2 + 1, a->conv_w[0]->ne[3]);
    struct ggml_tensor **s_k = calloc((size_t)f->n_layer * 3, sizeof(*s_k)), **s_v = s_k + f->n_layer, **s_conv = s_v + f->n_layer;
    for (int il = 0; il < f->n_layer; il++) {
        const alayer_t *L = &a->layers[il];
        if (L->q_w && L->k_w && L->v_w && L->o_w) {
            s_k[il] = slot_new(c, st, L->k_w->ne[1], MAX_PAST);
            s_v[il] = slot_new(c, st, L->v_w->ne[1], MAX_PAST);
        }
        if (L->norm_conv && L->pw1 && L->dw && L->pw2) s_conv[il] = slot_new(c, st, L->dw->ne[0] - 1, L->dw->ne[1]);
    }
    struct ggml_tensor *inp = ggml_new_tensor_4d(c, GGML_TYPE_F32, frames, f->n_mel, 1, 1);
    ggml_set_name(inp, "inp_raw");
    ggml_set_input(inp);
    *raw_out = inp;
    struct ggml_tensor *cur = ggml_cont(c, ggml_transpose(c, inp));
    for (int i = 0; i < 2; i++) {
        struct ggml_tensor *left = ggml_reshape_3d(c, s_sscp[i], cur->ne[0], 1, cur->ne[2]);
        cur = ggml_concat(c, left, cur, 1);
        struct ggml_tensor *last = ggml_view_3d(c, cur, cur->ne[0], 1, cur->ne[2], cur->nb[1], cur->nb[2], (size_t)(cur->ne[1] - 1) * cur->nb[1]);
        slot_out(st, ggml_reshape_2d(c, ggml_cont(c, last), cur->ne[0], cur->ne[2]));
        cur = ggml_pad_ext(c, cur, 0, 0, 0, 1, 0, 0, 0, 0);
        cur = ggml_conv_2d(c, a->conv_w[i], cur, 2, 2, 1, 0, 1, 1);
        if (a->conv_b[i]) cur = ggml_add(c, cur, a->conv_b[i]);
        if (a->conv_norm[i]) {
            cur = ggml_cont(c, ggml_permute(c, cur, 1, 2, 0, 3));
            cur = ggml_norm(c, cur, NORM_EPS);
            cur = ggml_mul(c, cur, a->conv_norm[i]);
            cur = ggml_cont(c, ggml_permute(c, cur, 2, 0, 1, 3));
        }
        cur = ggml_relu(c, cur);
    }
    cur = ggml_cont(c, ggml_permute(c, cur, 1, 2, 0, 3));
    cur = ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur = clamped_mm(c, a->inp_proj_w, &a->c_inp_proj, cur);
    if (a->inp_proj_b) cur = ggml_add(c, cur, a->inp_proj_b);
    const int64_t n_pos = cur->ne[1];
    slot_out(st, ggml_scale_bias(c, s_pos, 1.0f, (float)n_pos));
    const int64_t C = CHUNK, P = MAX_PAST, S = C + P, R = P + 1, B = (n_pos + C - 1) / C, Np = B * C, pad_seq = Np - n_pos;
    struct ggml_tensor *pos_emb = ggml_new_tensor_2d(c, GGML_TYPE_F32, H * D, R);
    ggml_set_input(pos_emb);
    *pos_emb_out = pos_emb;
    struct ggml_tensor *kq_mask = ggml_new_tensor_3d(c, GGML_TYPE_F32, S, C, B);
    ggml_set_input(kq_mask);
    *mask_out = kq_mask;
    for (int il = 0; il < f->n_layer; il++) {
        const alayer_t *L = &a->layers[il];
        struct ggml_tensor *residual = cur;
        if (L->ff_norm && L->ff_up && L->ff_down) {
            struct ggml_tensor *x = half_ffn(c, cur, L->ff_norm, L->ff_up, &L->c_ff_up, L->ff_down, &L->c_ff_down, L->ff_post);
            residual = ggml_add(c, residual, ggml_scale(c, x, res_weight));
            ggml_format_name(residual, "ag:ffn1-%d", il);
        }
        if (L->q_w && L->k_w && L->v_w && L->o_w) {
            const float q_scale = (1.0f / sqrtf((float)D)) / logf(2.0f);
            const float k_scale = logf(1.0f + expf(1.0f)) / logf(2.0f);
            const float softcap = 50.0f;
            cur = L->attn_pre ? rms(c, residual, L->attn_pre) : residual;
            struct ggml_tensor *Q = clamped_mm(c, L->q_w, &L->c_q, cur), *K = clamped_mm(c, L->k_w, &L->c_k, cur), *V = clamped_mm(c, L->v_w, &L->c_v, cur);
            Q = ggml_reshape_3d(c, Q, D, H, n_pos);
            K = ggml_reshape_3d(c, K, D, H, n_pos);
            V = ggml_reshape_3d(c, V, D, H, n_pos);
            Q = ggml_scale(c, Q, q_scale);
            if (L->per_dim) Q = ggml_mul(c, Q, ggml_reshape_3d(c, L->per_dim, D, 1, 1));
            K = ggml_scale(c, K, k_scale);
            if (L->per_dim_k) K = ggml_mul(c, K, ggml_reshape_3d(c, L->per_dim_k, D, 1, 1));
            ggml_format_name(Q, "ag:q-%d", il), ggml_format_name(K, "ag:k-%d", il);
            Q = ggml_pad(c, Q, 0, 0, (int)pad_seq, 0);
            Q = ggml_reshape_4d(c, Q, D, H, C, B);
            Q = ggml_cont(c, ggml_permute(c, Q, 0, 3, 1, 2));
            struct ggml_tensor *blk[2];
            struct ggml_tensor *kv[2] = {K, V};
            struct ggml_tensor *slots[2] = {s_k[il], s_v[il]};
            for (int w = 0; w < 2; w++) {
                struct ggml_tensor *t = ggml_concat(c, ggml_reshape_3d(c, slots[w], D, H, P), kv[w], 2);
                struct ggml_tensor *tail = ggml_view_3d(c, t, D, H, P, t->nb[1], t->nb[2], (size_t)n_pos * t->nb[2]);
                slot_out(st, ggml_reshape_2d(c, ggml_cont(c, tail), D * H, P));
                t = ggml_pad_ext(c, t, 0, 0, 0, 0, 0, (int)(S * B - P - n_pos), 0, 0);
                t = ggml_view_4d(c, t, D, H, S, B, t->nb[1], t->nb[2], (size_t)C * t->nb[2], 0);
                blk[w] = ggml_cont(c, t);
            }
            struct ggml_tensor *Kb = ggml_cont(c, ggml_permute(c, blk[0], 0, 3, 1, 2));
            struct ggml_tensor *Vb = ggml_cont(c, ggml_permute(c, blk[1], 1, 3, 0, 2));
            struct ggml_tensor *ac = ggml_mul_mat(c, Kb, Q);
            ggml_format_name(Kb, "ag:kb-%d", il), ggml_format_name(Vb, "ag:vb-%d", il), ggml_format_name(ac, "ag:ac-%d", il);
            if (L->k_rel) {
                struct ggml_tensor *p = ggml_mul_mat(c, L->k_rel, pos_emb);
                p = ggml_reshape_3d(c, p, D, H, R);
                p = ggml_cont(c, ggml_permute(c, p, 0, 2, 1, 3));
                struct ggml_tensor *qf = ggml_reshape_3d(c, Q, D, C * B, H);
                struct ggml_tensor *bd = ggml_mul_mat(c, p, qf);
                bd = ggml_reshape_4d(c, bd, R, C, B, H);
                bd = ggml_pad(c, bd, (int)(S + 1 - R), 0, 0, 0);
                bd = ggml_reshape_3d(c, bd, (S + 1) * C, B, H);
                bd = ggml_view_3d(c, bd, C * S, B, H, bd->nb[1], bd->nb[2], 0);
                bd = ggml_cont(c, bd);
                bd = ggml_reshape_4d(c, bd, S, C, B, H);
                ggml_format_name(bd, "ag:bd-%d", il);
                ac = ggml_add(c, ac, bd);
                ggml_format_name(ac, "ag:acbd-%d", il);
            }
            struct ggml_tensor *scores = ggml_scale(c, ac, 1.0f / softcap);
            scores = ggml_tanh(c, scores);
            scores = ggml_scale(c, scores, softcap);
            ggml_format_name(scores, "ag:capped-%d", il);
            scores = ggml_add(c, scores, kq_mask);
            ggml_format_name(scores, "ag:masked-%d", il);
            struct ggml_tensor *attn = ggml_soft_max(c, scores);
            ggml_format_name(attn, "ag:softmax-%d", il);
            struct ggml_tensor *x = ggml_mul_mat(c, Vb, attn);
            ggml_format_name(x, "ag:av-%d", il);
            x = ggml_cont(c, ggml_permute(c, x, 0, 2, 3, 1));
            x = ggml_cont_2d(c, x, D * H, C * B);
            if (pad_seq > 0) x = ggml_cont(c, ggml_view_2d(c, x, D * H, n_pos, x->nb[1], 0));
            x = clamped_mm(c, L->o_w, &L->c_o, x);
            ggml_format_name(x, "ag:o-%d", il);
            if (L->attn_post) x = rms(c, x, L->attn_post);
            ggml_format_name(x, "ag:post-%d", il);
            residual = ggml_add(c, residual, x);
            ggml_format_name(residual, "ag:attn-%d", il);
        }
        if (L->norm_conv && L->pw1 && L->dw && L->pw2) {
            cur = rms(c, residual, L->norm_conv);
            struct ggml_tensor *x = clamped_mm(c, L->pw1, &L->c_pw1, cur);
            const int64_t d = x->ne[0] / 2;
            struct ggml_tensor *gate = ggml_sigmoid(c, ggml_cont(c, ggml_view_2d(c, x, d, x->ne[1], x->nb[1], (size_t)d * x->nb[0])));
            x = ggml_mul(c, ggml_view_2d(c, x, d, x->ne[1], x->nb[1], 0), gate);
            x = ggml_cont(c, ggml_transpose(c, x));
            const int64_t d_conv = L->dw->ne[0] - 1;
            x = ggml_concat(c, s_conv[il], x, 0);
            slot_out(st, ggml_cont(c, ggml_view_2d(c, x, d_conv, x->ne[1], x->nb[1], (size_t)n_pos * x->nb[0])));
            x = ggml_ssm_conv(c, x, L->dw);
            if (L->dw_b) x = ggml_add(c, x, L->dw_b);
            if (L->conv_norm) x = rms(c, x, L->conv_norm);
            x = ggml_silu(c, x);
            x = clamped_mm(c, L->pw2, &L->c_pw2, x);
            residual = ggml_add(c, residual, x);
            ggml_format_name(residual, "ag:conv-%d", il);
        }
        if (L->ff1_norm && L->ff1_up && L->ff1_down) {
            struct ggml_tensor *x = half_ffn(c, residual, L->ff1_norm, L->ff1_up, &L->c_ff1_up, L->ff1_down, &L->c_ff1_down, L->ff1_post);
            residual = ggml_add(c, residual, ggml_scale(c, x, res_weight));
            ggml_format_name(residual, "ag:ffn2-%d", il);
        }
        cur = L->ln2 ? rms(c, residual, L->ln2) : residual;
        ggml_format_name(cur, "ag:layer-%d", il);
    }
    if (a->out_proj_w) {
        cur = clamped_mm(c, a->out_proj_w, &a->c_out_proj, cur);
        if (a->out_proj_b) cur = ggml_add(c, cur, a->out_proj_b);
    }
    cur = ggml_rms_norm(c, cur, NORM_EPS);
    if (a->soft_norm) cur = ggml_mul(c, cur, a->soft_norm);
    if (a->mm_proj_w) cur = clamped_mm(c, a->mm_proj_w, &a->c_mm_proj, cur);
    for (int i = 0; i < st->n_out; i++) ggml_build_forward_expand(gf, st->out[i]);
    ggml_build_forward_expand(gf, cur);
    free(s_k);
    return cur;
}

static struct ggml_tensor *conv_down(struct ggml_context *c, states_t *st, struct ggml_tensor *slot, struct ggml_tensor *x, struct ggml_tensor *w,
                                     struct ggml_tensor *b, int depthwise) {
    struct ggml_tensor *left = ggml_reshape_4d(c, slot, 1, x->ne[1], x->ne[2], 1);
    x = ggml_concat(c, left, x, 0);
    struct ggml_tensor *last = ggml_view_4d(c, x, 1, x->ne[1], x->ne[2], 1, x->nb[1], x->nb[2], x->nb[3], (size_t)(x->ne[0] - 1) * x->nb[0]);
    slot_out(st, ggml_reshape_2d(c, ggml_cont(c, last), 1, x->ne[1] * x->ne[2]));
    x = ggml_pad_ext(c, x, 0, 1, 0, 0, 0, 0, 0, 0);
    x = depthwise ? ggml_conv_2d_dw_direct(c, w, x, 2, 2, 0, 1, 1, 1) : ggml_conv_2d(c, w, x, 2, 2, 0, 1, 1, 1);
    return ggml_add(c, x, b);
}

static struct ggml_tensor *attend_masked(struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *q, struct ggml_tensor *k,
                                         struct ggml_tensor *v, struct ggml_tensor *mask, float scale, int flash, struct ggml_tensor **fa_node) {
    ggml_build_forward_order(gf, q);
    ggml_build_forward_order(gf, k);
    ggml_build_forward_order(gf, v);
    struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *cur;
    if (flash) {
        struct ggml_tensor *vp = ggml_permute(c, v, 0, 2, 1, 3);
        cur = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (fa_node && !*fa_node) *fa_node = cur;
        return ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }
    struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
    struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), mask, scale, 0.0f);
    cur = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
    return ggml_cont_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
}

static struct ggml_tensor *build_lfm3a(ag_audio *a, struct ggml_context *c, struct ggml_cgraph *gf, int frames, int flash, struct ggml_tensor **raw_out,
                                       struct ggml_tensor **pos_out, struct ggml_tensor **mask_out, struct ggml_tensor **fa_node, states_t *st) {
    const ag_audio_facts *f = &a->f;
    const int64_t E = f->n_embd, dh = a->d_head, nh = f->n_head, nkv = f->n_head_kv, prefix = f->attn_window - 1, n_mel = f->n_mel, n_ch = f->n_ch;
    struct ggml_tensor *s_pos = slot_new(c, st, 1, 1), *s_ds[3];
    s_ds[0] = slot_new(c, st, 1, n_mel);
    s_ds[1] = slot_new(c, st, 1, (n_mel / 2) * n_ch);
    s_ds[2] = slot_new(c, st, 1, (n_mel / 4) * n_ch);
    struct ggml_tensor **s_l = calloc((size_t)f->n_layer * 2, sizeof(*s_l));
    for (int il = 0; il < f->n_layer; il++) {
        const alayer_t *L = &a->layers[il];
        if (L->l_dw) s_l[2 * il] = slot_new(c, st, L->l_dw->ne[0] - 1, E);
        else s_l[2 * il] = slot_new(c, st, L->l_k->ne[1], prefix), s_l[2 * il + 1] = slot_new(c, st, L->l_v->ne[1], prefix);
    }
    struct ggml_tensor *inp = ggml_new_tensor_4d(c, GGML_TYPE_F32, frames, n_mel, 1, 1);
    ggml_set_name(inp, "inp_raw"), ggml_set_input(inp);
    *raw_out = inp, *fa_node = NULL;
    struct ggml_tensor *cur = ggml_silu_inplace(c, conv_down(c, st, s_ds[0], inp, a->ds_w[0], a->ds_b[0], 0));
    cur = conv_down(c, st, s_ds[1], cur, a->ds_w[2], a->ds_b[2], 1);
    cur = ggml_silu_inplace(c, ggml_add(c, ggml_conv_2d_direct(c, a->ds_w[3], cur, 1, 1, 0, 0, 1, 1), a->ds_b[3]));
    cur = conv_down(c, st, s_ds[2], cur, a->ds_w[5], a->ds_b[5], 1);
    cur = ggml_silu_inplace(c, ggml_add(c, ggml_conv_2d_direct(c, a->ds_w[6], cur, 1, 1, 0, 0, 1, 1), a->ds_b[6]));
    ggml_set_name(cur, "ag:downsample.conv");
    const int64_t n_pos = cur->ne[0];
    cur = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, cur, n_pos, cur->ne[1] * cur->ne[2])));
    cur = ggml_add(c, ggml_mul_mat(c, a->out_proj_w, cur), a->out_proj_b);
    ggml_set_name(cur, "ag:downsample.out");
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos, "positions"), ggml_set_input(pos);
    *pos_out = pos;
    slot_out(st, ggml_scale_bias(c, s_pos, 1.0f, (float)n_pos));
    struct ggml_tensor *mask = ggml_new_tensor_2d(c, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, prefix + n_pos, n_pos);
    ggml_set_name(mask, "kq_mask"), ggml_set_input(mask);
    *mask_out = mask;
    struct ggml_tensor *inpL = cur;
    for (int il = 0; il < f->n_layer; il++) {
        const alayer_t *L = &a->layers[il];
        cur = ggml_mul(c, ggml_rms_norm(c, inpL, f->eps), L->l_ln1);
        if (L->l_dw) {
            struct ggml_tensor *bcx = ggml_mul_mat(c, L->l_pw1, cur);
            struct ggml_tensor *b = ggml_view_2d(c, bcx, E, n_pos, bcx->nb[1], 0);
            struct ggml_tensor *cc = ggml_view_2d(c, bcx, E, n_pos, bcx->nb[1], ggml_row_size(bcx->type, E));
            struct ggml_tensor *x = ggml_view_2d(c, bcx, E, n_pos, bcx->nb[1], ggml_row_size(bcx->type, 2 * E));
            struct ggml_tensor *bx = ggml_cont(c, ggml_transpose(c, ggml_mul(c, b, x)));
            const int64_t d_conv = L->l_dw->ne[0] - 1;
            bx = ggml_concat(c, s_l[2 * il], bx, 0);
            slot_out(st, ggml_cont(c, ggml_view_2d(c, bx, d_conv, E, bx->nb[1], (size_t)n_pos * bx->nb[0])));
            bx = ggml_reshape_3d(c, bx, bx->ne[0], E, 1);
            cur = ggml_reshape_2d(c, ggml_ssm_conv(c, bx, L->l_dw), E, n_pos);
            cur = ggml_mul_mat(c, L->l_pw2, ggml_mul(c, cc, cur));
        } else {
            struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->l_q, cur), dh, nh, n_pos);
            struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->l_k, cur), dh, nkv, n_pos);
            struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, L->l_v, cur), dh, nkv, n_pos);
            q = ggml_mul(c, ggml_rms_norm(c, q, f->eps), L->l_qn);
            k = ggml_mul(c, ggml_rms_norm(c, k, f->eps), L->l_kn);
            q = ggml_rope_ext(c, q, pos, NULL, (int)dh, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(c, k, pos, NULL, (int)dh, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            const int64_t n_kv_embd = dh * nkv;
            struct ggml_tensor *K = ggml_concat(c, s_l[2 * il], ggml_reshape_2d(c, k, n_kv_embd, n_pos), 1);
            struct ggml_tensor *V = ggml_concat(c, s_l[2 * il + 1], ggml_reshape_2d(c, v, n_kv_embd, n_pos), 1);
            slot_out(st, ggml_cont(c, ggml_view_2d(c, K, n_kv_embd, prefix, K->nb[1], (size_t)n_pos * K->nb[1])));
            slot_out(st, ggml_cont(c, ggml_view_2d(c, V, n_kv_embd, prefix, V->nb[1], (size_t)n_pos * V->nb[1])));
            k = ggml_reshape_3d(c, K, dh, nkv, prefix + n_pos);
            v = ggml_reshape_3d(c, V, dh, nkv, prefix + n_pos);
            cur = ggml_mul_mat(c, L->l_o, attend_masked(c, gf, q, k, v, mask, 1.0f / sqrtf((float)dh), flash, fa_node));
        }
        cur = ggml_add(c, cur, inpL);
        inpL = cur;
        cur = ggml_mul(c, ggml_rms_norm(c, cur, f->eps), L->l_ln2);
        struct ggml_tensor *up = ggml_mul_mat(c, L->l_up, cur);
        cur = ggml_mul_mat(c, L->l_down, ggml_swiglu_split(c, ggml_mul_mat(c, L->l_gate, cur), up));
        cur = ggml_add(c, inpL, cur);
        ggml_format_name(cur, "ag:layer-%d", il);
        inpL = cur;
    }
    cur = ggml_mul(c, ggml_rms_norm(c, inpL, f->eps), a->post_ln);
    cur = ggml_add(c, ggml_mul(c, ggml_norm(c, cur, 1e-5f), a->mm0_w), a->mm0_b);
    cur = ggml_add(c, ggml_mul_mat(c, a->mm1_w, cur), a->mm1_b);
    cur = ggml_add(c, ggml_mul_mat(c, a->mm3_w, ggml_gelu_erf(c, cur)), a->mm3_b);
    ggml_set_name(cur, "ag:projected");
    for (int i = 0; i < st->n_out; i++) ggml_build_forward_expand(gf, st->out[i]);
    ggml_build_forward_expand(gf, cur);
    free(s_l);
    return cur;
}

static struct ggml_tensor *lnorm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, struct ggml_tensor *b) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), w), b);
}

static struct ggml_tensor *ffn2(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *uw, struct ggml_tensor *ub, struct ggml_tensor *dw,
                                struct ggml_tensor *db, int gelu) {
    x = ggml_add(c, ggml_mul_mat(c, uw, x), ub);
    x = gelu ? ggml_gelu_erf(c, x) : ggml_silu(c, x);
    return ggml_add(c, ggml_mul_mat(c, dw, x), db);
}

static struct ggml_tensor *build_conformer(ag_audio *a, struct ggml_context *c, struct ggml_cgraph *gf, int frames, struct ggml_tensor **raw_out,
                                           struct ggml_tensor **pos_out) {
    const ag_audio_facts *f = &a->f;
    const int64_t D = a->d_head, H = f->n_head;
    const int n_tok = (((frames + 1) / 2 + 1) / 2 + 1) / 2, n_pos_embd = n_tok * 2 - 1;
    struct ggml_tensor *pos_emb = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, n_pos_embd);
    ggml_set_name(pos_emb, "pos_emb"), ggml_set_input(pos_emb);
    ggml_build_forward_expand(gf, pos_emb);
    struct ggml_tensor *inp = ggml_new_tensor_4d(c, GGML_TYPE_F32, frames, f->n_mel, 1, 1);
    ggml_set_name(inp, "inp_raw"), ggml_set_input(inp);
    *raw_out = inp, *pos_out = pos_emb;
    struct ggml_tensor *cur = ggml_cont(c, ggml_transpose(c, inp));
    cur = ggml_add(c, ggml_conv_2d(c, a->ds_w[0], cur, 2, 2, 1, 1, 1, 1), a->ds_b[0]);
    cur = ggml_relu_inplace(c, cur);
    cur = ggml_add(c, ggml_conv_2d_dw_direct(c, a->ds_w[2], cur, 2, 2, 1, 1, 1, 1), a->ds_b[2]);
    cur = ggml_add(c, ggml_conv_2d_direct(c, a->ds_w[3], cur, 1, 1, 0, 0, 1, 1), a->ds_b[3]);
    cur = ggml_relu_inplace(c, cur);
    cur = ggml_add(c, ggml_conv_2d_dw_direct(c, a->ds_w[5], cur, 2, 2, 1, 1, 1, 1), a->ds_b[5]);
    cur = ggml_add(c, ggml_conv_2d_direct(c, a->ds_w[6], cur, 1, 1, 0, 0, 1, 1), a->ds_b[6]);
    cur = ggml_relu_inplace(c, cur);
    cur = ggml_cont(c, ggml_permute(c, cur, 0, 2, 1, 3));
    cur = ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur = ggml_add(c, ggml_mul_mat(c, a->out_proj_w, cur), a->out_proj_b);
    ggml_set_name(cur, "ag:pre_encode.out");
    for (int il = 0; il < f->n_layer; il++) {
        const alayer_t *L = &a->layers[il];
        struct ggml_tensor *residual = cur;
        cur = ffn2(c, lnorm(c, cur, L->c_ff_nw, L->c_ff_nb), L->c_up_w, L->c_up_b, L->c_down_w, L->c_down_b, 0);
        residual = ggml_add(c, residual, ggml_scale(c, cur, 0.5f));
        cur = lnorm(c, residual, L->c_ln1_w, L->c_ln1_b);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->c_q_w, cur), L->c_q_b), D, H, cur->ne[1]);
        struct ggml_tensor *qu = ggml_permute(c, ggml_add(c, q, L->c_pbu), 0, 2, 1, 3), *qv = ggml_permute(c, ggml_add(c, q, L->c_pbv), 0, 2, 1, 3);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->c_k_w, cur), L->c_k_b), D, H, cur->ne[1]);
        k = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
        struct ggml_tensor *v = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->c_v_w, cur), L->c_v_b), D, H, cur->ne[1]);
        v = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
        struct ggml_tensor *ac = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, qu, k), 1, 0, 2, 3));
        struct ggml_tensor *pp = ggml_mul_mat(c, L->c_lpos, pos_emb);
        pp = ggml_permute(c, ggml_reshape_3d(c, pp, D, H, pp->ne[1]), 0, 2, 1, 3);
        struct ggml_tensor *bd = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, qv, pp), 1, 0, 2, 3));
        {
            const int64_t pos_len = bd->ne[0], q_len = bd->ne[1], h = bd->ne[2];
            bd = ggml_pad_ext(c, bd, 1, 0, 0, 0, 0, 0, 0, 0);
            bd = ggml_reshape_3d(c, bd, q_len, pos_len + 1, h);
            bd = ggml_view_3d(c, bd, q_len, pos_len, h, bd->nb[1], bd->nb[2], bd->nb[0] * q_len);
            bd = ggml_cont_3d(c, bd, pos_len, q_len, h);
        }
        bd = ggml_view_3d(c, bd, ac->ne[0], bd->ne[1], bd->ne[2], bd->nb[1], bd->nb[2], 0);
        struct ggml_tensor *scores = ggml_scale(c, ggml_add(c, ac, bd), 1.0f / sqrtf((float)D));
        struct ggml_tensor *x = ggml_mul_mat(c, ggml_soft_max(c, scores), v);
        x = ggml_permute(c, x, 2, 0, 1, 3);
        x = ggml_cont_2d(c, x, x->ne[0] * x->ne[1], x->ne[2]);
        cur = ggml_add(c, ggml_mul_mat(c, L->c_o_w, x), L->c_o_b);
        residual = ggml_add(c, residual, cur);
        cur = lnorm(c, residual, L->c_nc_w, L->c_nc_b);
        {
            x = ggml_add(c, ggml_mul_mat(c, L->c_pw1_w, cur), L->c_pw1_b);
            const int64_t d = x->ne[0] / 2;
            struct ggml_tensor *gate = ggml_sigmoid(c, ggml_cont(c, ggml_view_2d(c, x, d, x->ne[1], x->nb[1], d * x->nb[0])));
            x = ggml_mul(c, ggml_view_2d(c, x, d, x->ne[1], x->nb[1], 0), gate);
            x = ggml_cont(c, ggml_transpose(c, x));
            x = ggml_pad(c, x, 4, 0, 0, 0);
            x = ggml_roll(c, x, 4, 0, 0, 0);
            x = ggml_pad(c, x, 4, 0, 0, 0);
            x = ggml_add(c, ggml_ssm_conv(c, x, L->c_dw_w), L->c_dw_b);
            x = ggml_silu(c, ggml_add(c, ggml_mul(c, x, L->c_cn_w), L->c_cn_b));
            cur = ggml_add(c, ggml_mul_mat(c, L->c_pw2_w, x), L->c_pw2_b);
        }
        residual = ggml_add(c, residual, cur);
        cur = ffn2(c, lnorm(c, residual, L->c_ff1_nw, L->c_ff1_nb), L->c_up1_w, L->c_up1_b, L->c_down1_w, L->c_down1_b, 0);
        residual = ggml_add(c, residual, ggml_scale(c, cur, 0.5f));
        cur = lnorm(c, residual, L->c_ln2_w, L->c_ln2_b);
        ggml_format_name(cur, "ag:layer-%d", il);
    }
    cur = ffn2(c, lnorm(c, cur, a->mm0_w, a->mm0_b), a->mm1_w, a->mm1_b, a->mm3_w, a->mm3_b, 1);
    if (a->mm4_w) cur = ggml_add(c, cur, ffn2(c, lnorm(c, cur, a->mm4_w, a->mm4_b), a->mm5_w, a->mm5_b, a->mm6_w, a->mm6_b, 1));
    ggml_set_name(cur, "ag:projected");
    ggml_build_forward_expand(gf, cur);
    return cur;
}

static int encode_conformer(ag_audio *a, const float *mel, int frames, float *out, char *why, size_t why_len) {
    const ag_audio_facts *f = &a->f;
    if (frames <= 0 || !mel) { say(why, why_len, "the sound's piece has no spectrum"); return -1; }
    const int n_tok = (((frames + 1) / 2 + 1) / 2 + 1) / 2, seq = n_tok * 2 - 1;
    struct ggml_init_params ip = {ggml_tensor_overhead() * AUDIO_GRAPH_NODES + ggml_graph_overhead_custom(AUDIO_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, AUDIO_GRAPH_NODES, false);
    struct ggml_tensor *raw = NULL, *pos = NULL;
    struct ggml_tensor *emb = build_conformer(a, c, gf, frames, &raw, &pos);
    if (emb->ne[1] != n_tok) { say(why, why_len, "the sound's tokens are %lld, not %d", (long long)emb->ne[1], n_tok); ggml_free(c); return -1; }
    ggml_backend_sched_reset(a->sched);
    ggml_backend_sched_set_eval_callback(a->sched, getenv("AG_TRACE_AUDIO") ? audio_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room to read %d frames of sound", frames); ggml_free(c); return -1; }
    ggml_backend_tensor_set(raw, mel, 0, sizeof(float) * (size_t)frames * f->n_mel);
    const int d_model = 512;
    float *pe = malloc(sizeof(float) * (size_t)d_model * seq);
    double inv_freq[256];
    for (int i = 0; i < d_model / 2; i++) inv_freq[i] = exp(-(log(10000.0) / (float)d_model) * (2.0f * (float)i));
    for (int p = 0; p < seq; p++)
        for (int i = 0; i < d_model / 2; i++) {
            const float ang = (float)((n_tok - p - 1) * inv_freq[i]);
            pe[p * d_model + 2 * i] = sinf(ang), pe[p * d_model + 2 * i + 1] = cosf(ang);
        }
    ggml_backend_tensor_set(pos, pe, 0, sizeof(float) * (size_t)d_model * seq);
    free(pe);
    if (ggml_backend_sched_graph_compute(a->sched, gf) != GGML_STATUS_SUCCESS) { say(why, why_len, "the sound's pass failed"); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)n_tok);
    ggml_free(c);
    return 0;
}

#define LFM3A_PASS 4000
static int encode_lfm3a(ag_audio *a, const float *mel, int frames, float *out, char *why, size_t why_len) {
    const ag_audio_facts *f = &a->f;
    if (frames <= 0 || !mel) { say(why, why_len, "the sound's piece has no spectrum"); return -1; }
    if (f->n_layer > 64) { say(why, why_len, "its sound part has more blocks than AIGearbox reads"); return -1; }
    const int prefix = f->attn_window - 1;
    struct ggml_init_params ip = {ggml_tensor_overhead() * AUDIO_GRAPH_NODES + ggml_graph_overhead_custom(AUDIO_GRAPH_NODES, false), NULL, true};
    float *state[MAX_STATES] = {0}, *chunk = malloc(sizeof(float) * (size_t)f->n_mel * (frames < LFM3A_PASS ? frames : LFM3A_PASS));
    size_t state_n[MAX_STATES] = {0};
    int n_states = 0, base = 0, done = 0, rc = 0;
    for (int off = 0; off < frames && rc == 0; off += LFM3A_PASS) {
        const int nf = frames - off < LFM3A_PASS ? frames - off : LFM3A_PASS, n_pos = (((nf + 1) / 2 + 1) / 2 + 1) / 2, n_kv = prefix + n_pos;
        struct ggml_context *c = NULL;
        struct ggml_cgraph *gf = NULL;
        struct ggml_tensor *raw = NULL, *pos = NULL, *mask = NULL, *fa = NULL, *emb = NULL;
        states_t *st = NULL;
        for (int attempt = 0; attempt < 2; attempt++) {
            const int flash = a->flash != 0;
            c = ggml_init(ip);
            gf = ggml_new_graph_custom(c, AUDIO_GRAPH_NODES, false);
            st = calloc(1, sizeof(*st));
            emb = build_lfm3a(a, c, gf, nf, flash, &raw, &pos, &mask, &fa, st);
            if (flash && a->flash < 0) a->flash = fa && ggml_backend_supports_op(a->m->card, fa) ? 1 : 0;
            if (flash && !a->flash) { ggml_free(c), free(st); continue; }
            break;
        }
        if (emb->ne[1] != n_pos || st->n_in != st->n_out) {
            say(why, why_len, "the sound's tokens are %lld, not %d", (long long)emb->ne[1], n_pos);
            ggml_free(c), free(st), rc = -1;
            break;
        }
        if (!n_states) {
            n_states = st->n_in;
            for (int i = 0; i < n_states; i++) state_n[i] = (size_t)ggml_nelements(st->in[i]), state[i] = calloc(state_n[i], sizeof(float));
        }
        ggml_backend_sched_reset(a->sched);
        ggml_backend_sched_set_eval_callback(a->sched, getenv("AG_TRACE_AUDIO") ? audio_trace : NULL, NULL);
        if (!ggml_backend_sched_alloc_graph(a->sched, gf)) {
            say(why, why_len, "the card has no room to read %d frames of sound", nf);
            ggml_free(c), free(st), rc = -1;
            break;
        }
        for (int j = 0; j < f->n_mel; j++) memcpy(chunk + (size_t)j * nf, mel + (size_t)j * frames + off, sizeof(float) * (size_t)nf);
        ggml_backend_tensor_set(raw, chunk, 0, sizeof(float) * (size_t)nf * f->n_mel);
        for (int i = 0; i < n_states; i++) ggml_backend_tensor_set(st->in[i], state[i], 0, sizeof(float) * state_n[i]);
        int32_t *pv = malloc(sizeof(int32_t) * (size_t)n_pos);
        for (int i = 0; i < n_pos; i++) pv[i] = base + i;
        ggml_backend_tensor_set(pos, pv, 0, sizeof(int32_t) * (size_t)n_pos);
        free(pv);
        float *mv = malloc(sizeof(float) * (size_t)n_kv * n_pos);
        for (size_t i = 0; i < (size_t)n_kv * n_pos; i++) mv[i] = -INFINITY;
        for (int q = 0; q < n_pos; q++)
            for (int j = q; j <= q + prefix; j++)
                if (base - prefix + j >= 0) mv[(size_t)q * n_kv + j] = 0.0f;
        if (mask->type == GGML_TYPE_F16) {
            ggml_fp16_t *h = malloc(sizeof(ggml_fp16_t) * (size_t)n_kv * n_pos);
            ggml_fp32_to_fp16_row(mv, h, (int64_t)n_kv * n_pos);
            ggml_backend_tensor_set(mask, h, 0, ggml_nbytes(mask));
            free(h);
        } else ggml_backend_tensor_set(mask, mv, 0, ggml_nbytes(mask));
        free(mv);
        const enum ggml_status gs = ggml_backend_sched_graph_compute(a->sched, gf);
        if (gs != GGML_STATUS_SUCCESS) { say(why, why_len, "the sound's pass failed (%d)", (int)gs); ggml_free(c), free(st), rc = -1; break; }
        ggml_backend_tensor_get(emb, out + (size_t)done * f->n_out, 0, sizeof(float) * (size_t)f->n_out * (size_t)n_pos);
        for (int i = 0; i < n_states; i++) {
            const int o = i == 0 ? 3 : i <= 3 ? i - 1 : i;
            if ((size_t)ggml_nelements(st->out[o]) != state_n[i]) { say(why, why_len, "the sound's state does not carry over"); rc = -1; break; }
            ggml_backend_tensor_get(st->out[o], state[i], 0, sizeof(float) * state_n[i]);
        }
        base += n_pos, done += n_pos;
        ggml_free(c), free(st);
    }
    for (int i = 0; i < n_states; i++) free(state[i]);
    free(chunk);
    return rc;
}

int ag_audio_encode(ag_audio *a, const float *mel, int frames, float *out, char *why, size_t why_len) {
    const ag_audio_facts *f = &a->f;
    if (f->kind == AG_AUDIO_LFM3A) return encode_lfm3a(a, mel, frames, out, why, why_len);
    if (f->kind == AG_AUDIO_CONFORMER) return encode_conformer(a, mel, frames, out, why, why_len);
    if (frames <= 0 || !mel) { say(why, why_len, "the sound's piece has no spectrum"); return -1; }
    int n_pos = frames;
    for (int i = 0; i < 2; i++) n_pos = (n_pos - 1) / 2 + 1;
    struct ggml_init_params ip = {ggml_tensor_overhead() * AUDIO_GRAPH_NODES + ggml_graph_overhead_custom(AUDIO_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, AUDIO_GRAPH_NODES, false);
    struct ggml_tensor *raw = NULL, *pos_emb = NULL, *mask = NULL;
    states_t *st = calloc(1, sizeof(*st));
    if (f->n_layer > 64) { say(why, why_len, "its sound part has more blocks than AIGearbox reads"); ggml_free(c); free(st); return -1; }
    struct ggml_tensor *emb = build(a, c, gf, frames, &raw, &pos_emb, &mask, st);
    if (emb->ne[1] != n_pos) { say(why, why_len, "the sound's tokens are %lld, not %d", (long long)emb->ne[1], n_pos); ggml_free(c); free(st); return -1; }
    ggml_backend_sched_reset(a->sched);
    ggml_backend_sched_set_eval_callback(a->sched, getenv("AG_TRACE_AUDIO") ? audio_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(a->sched, gf)) { say(why, why_len, "the card has no room to read %d frames of sound", frames); ggml_free(c); free(st); return -1; }
    ggml_backend_tensor_set(raw, mel, 0, sizeof(float) * (size_t)frames * f->n_mel);
    for (int i = 0; i < st->n_in; i++) ggml_backend_tensor_memset(st->in[i], 0, 0, ggml_nbytes(st->in[i]));
    free(st);
    const int C = CHUNK, P = MAX_PAST, S = C + P, B = (n_pos + C - 1) / C, n_hist = 0;
    float *m = malloc(sizeof(float) * (size_t)S * C * B);
    for (size_t i = 0; i < (size_t)S * C * B; i++) m[i] = -1e9f;
    for (int b = 0; b < B; b++)
        for (int q = 0; q < C; q++) {
            const int gq = b * C + q;
            for (int k = 0; k < S; k++) {
                const int gk = b * C - P + k;
                if (gq < n_pos && gk >= -n_hist && gk < n_pos && gk <= gq && (gq - gk) < P) m[k + q * S + b * S * C] = 0.0f;
            }
        }
    ggml_backend_tensor_set(mask, m, 0, sizeof(float) * (size_t)S * C * B);
    free(m);
    {
        const int n_embd = f->n_embd, nts = n_embd / 2, rpe = P + 1;
        const float inc = logf(10000.0f) / (float)(nts - 1 > 1 ? nts - 1 : 1);
        float *pe = calloc((size_t)n_embd * rpe, sizeof(float));
        for (int p = 0; p < rpe; p++) {
            const float position = (float)(P - p);
            for (int i = 0; i < nts; i++) {
                const float inv_ts = expf(-(float)i * inc), scaled = position * inv_ts;
                pe[p * n_embd + i] = sinf(scaled);
                pe[p * n_embd + i + nts] = cosf(scaled);
            }
        }
        ggml_backend_tensor_set(pos_emb, pe, 0, sizeof(float) * (size_t)n_embd * rpe);
        free(pe);
    }
    const enum ggml_status rc = ggml_backend_sched_graph_compute(a->sched, gf);
    if (rc != GGML_STATUS_SUCCESS) { say(why, why_len, "the sound's pass failed (%d)", (int)rc); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)n_pos);
    ggml_free(c);
    return 0;
}

static bool audio_trace(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    const char *how = getenv("AG_TRACE_AUDIO");
    if (!strncmp(how, "op:", 3)) {
        char key[64];
        snprintf(key, sizeof(key), ",%s,", ggml_op_name(t->op));
        char list[256];
        snprintf(list, sizeof(list), ",%s,", how + 3);
        return ask ? strstr(list, key) != NULL : true;
    }
    if (ask) return strcmp(how, "named") != 0 || strncmp(t->name, "ag:", 3) == 0;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    const size_t n = (size_t)ggml_nelements(t), row = (size_t)t->ne[0];
    float *b = malloc(n * sizeof(float));
    ggml_backend_tensor_get(t, b, 0, n * sizeof(float));
    double s0 = 0, s6 = 0;
    for (size_t i = 0; i < row && i < n; i++) s0 += b[i];
    for (size_t i = 6 * row; i < 7 * row && i < n; i++) s6 += b[i];
    fprintf(stderr, "atrace %-10s %-28s [%lld,%lld,%lld,%lld] row0 %.9g row6 %.9g on %s\n", ggml_op_name(t->op), t->name, (long long)t->ne[0],
            (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], s0, s6, t->buffer ? ggml_backend_buffer_name(t->buffer) : "?");
    free(b);
    return true;
}
