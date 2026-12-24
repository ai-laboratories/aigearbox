#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "card_ram.h"
#include "hear_internal.h"
#include "model_internal.h"

#define W_N_FFT 400
#define W_HOP 160
#define W_CHUNK 30
#define W_MAX_DECODERS 8
#define W_MAX_NODES 4096
#define W_HISTORY_CUTOFF 0.5f
#define W_PAD(x, n) (((x) + (n) - 1) / (n) * (n))

#define W_BEST_OF 2
#define W_TEMPERATURE_INC 0.2f
#define W_ENTROPY_THOLD 2.4f
#define W_LOGPROB_THOLD -1.0f
#define W_NO_SPEECH_THOLD 0.6f
#define W_MAX_INITIAL_TS 1.0f
#define W_LENGTH_PENALTY -1.0f
#define W_N_MAX_TEXT_CTX 16384

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

typedef struct {
    int32_t n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer, n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype;
} whp_t;

typedef struct {
    struct ggml_tensor *attn_ln_0_w, *attn_ln_0_b, *attn_ln_1_w, *attn_ln_1_b, *attn_q_w, *attn_q_b, *attn_k_w, *attn_v_w, *attn_v_b;
    struct ggml_tensor *mlp_ln_w, *mlp_ln_b, *mlp_0_w, *mlp_0_b, *mlp_1_w, *mlp_1_b;
    struct ggml_tensor *cross_ln_0_w, *cross_ln_0_b, *cross_ln_1_w, *cross_ln_1_b, *cross_q_w, *cross_q_b, *cross_k_w, *cross_v_w, *cross_v_b;
} wlayer_t;

typedef struct {
    int pos;
    uint32_t seq;
} wcell_t;

typedef struct {
    struct ggml_context *ctx;
    ggml_backend_buffer_t buf;
    struct ggml_tensor *k, *v;
    int size, head, n, n_dec;
    wcell_t *cells;
} wkv_t;

typedef struct {
    int id, tid;
    float p, plog, pt, ptsum;
} wtok_t;

typedef struct {
    uint32_t mt[624];
    int i;
} mt_t;

typedef struct {
    wtok_t *tokens;
    int n_tokens, result_len;
    double sum_logprobs_all, sum_logprobs, avg_logprobs, entropy, score;
} wseq_t;

typedef struct {
    wseq_t seq;
    int seek_delta, failed, completed, has_ts, i_batch;
    float *probs, *logits, *logprobs;
    mt_t rng;
    int *cand, n_cand;
    int partial;
} wdec_t;

typedef struct whisper {
    whp_t hp;
    int n_mel_f, n_fft_f;
    float *filters;
    int n_vocab;
    char **tok;
    int *tok_len;
    int eot, sot, translate, transcribe, solm, prev, nosp, not_, beg, space;
    int multilingual;
    struct ggml_context *wctx;
    ggml_backend_buffer_t wbuf;
    ggml_backend_t card, cpu;
    ggml_backend_sched_t sched_enc, sched_dec;
    struct ggml_tensor *e_pe, *e_conv_1_w, *e_conv_1_b, *e_conv_2_w, *e_conv_2_b, *e_ln_w, *e_ln_b, *d_pe, *d_te, *d_ln_w, *d_ln_b;
    wlayer_t *enc, *dec;
    struct ggml_context *cctx;
    ggml_backend_buffer_t cbuf;
    struct ggml_tensor *cross_k, *cross_v, *pad_k, *pad_v;
    wkv_t kv;
    ag_fft fft;
    float hann[W_N_FFT];
    float *mel;
    int mel_len, mel_len_org;
    float *logits;
    size_t logits_cap;
    void *dec_meta;
    size_t dec_meta_n;
    struct ggml_context *dec_ctx;
    struct ggml_cgraph *dec_gf;
    struct ggml_tensor *dec_embd, *dec_pos, *dec_mask, *dec_logits, *dec_rows;
    int dec_n_tokens, dec_n_kv, dec_live;
    wdec_t decs[W_MAX_DECODERS];
} whisper_t;

static void mt_seed(mt_t *m, uint32_t s) {
    m->mt[0] = s;
    for (int i = 1; i < 624; i++) m->mt[i] = 1812433253u * (m->mt[i - 1] ^ (m->mt[i - 1] >> 30)) + (uint32_t)i;
    m->i = 624;
}

static uint32_t mt_next(mt_t *m) {
    if (m->i >= 624) {
        for (int k = 0; k < 624; k++) {
            const uint32_t y = (m->mt[k] & 0x80000000u) | (m->mt[(k + 1) % 624] & 0x7fffffffu);
            m->mt[k] = m->mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        m->i = 0;
    }
    uint32_t y = m->mt[m->i++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

static double canonical(mt_t *m) {
    double sum = 0, tmp = 1;
    for (int k = 2; k; k--) {
        sum += (double)mt_next(m) * tmp;
        tmp *= 4294967296.0;
    }
    const double r = sum / tmp;
    return r >= 1.0 ? nextafter(1.0, 0.0) : r;
}

static int discrete(mt_t *m, const float *p, int n, double *cp) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double)p[i];
    double acc = 0;
    for (int i = 0; i < n; i++) acc += (double)p[i] / sum, cp[i] = acc;
    cp[n - 1] = 1.0;
    const double u = canonical(m);
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (cp[mid] < u) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static int is_whisper(const unsigned char *h, size_t n) { return n >= 4 && h[0] == 0x6c && h[1] == 0x6d && h[2] == 0x67 && h[3] == 0x67; }

typedef struct {
    char name[96];
    int n_dims, type;
    int64_t ne[4];
    long long at;
} wtensor_t;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static double t_enc, t_dec, t_rules, t_build, t_set, t_comp, t_get;
static int n_enc, n_dec_passes;

static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }

static struct ggml_tensor *need(whisper_t *w, const char *fmt, int il, char *why, size_t why_len) {
    char name[96];
    snprintf(name, sizeof(name), fmt, il);
    struct ggml_tensor *t = ggml_get_tensor(w->wctx, name);
    if (!t) say(why, why_len, "the model's file lacks %s", name);
    return t;
}

static void w_close(void *p);

static int kv_make(whisper_t *w, int size, char *why, size_t why_len) {
    wkv_t *kv = &w->kv;
    w->dec_live = 0;
    if (w->sched_dec) ggml_backend_sched_reset(w->sched_dec);
    if (kv->buf) ggml_backend_buffer_free(kv->buf);
    if (kv->ctx) ggml_free(kv->ctx);
    free(kv->cells);
    const int64_t n = (int64_t)w->hp.n_text_state * w->hp.n_text_layer * size;
    struct ggml_init_params ip = {2 * ggml_tensor_overhead(), NULL, true};
    kv->ctx = ggml_init(ip);
    kv->k = ggml_new_tensor_1d(kv->ctx, GGML_TYPE_F16, n);
    kv->v = ggml_new_tensor_1d(kv->ctx, GGML_TYPE_F16, n);
    kv->buf = ggml_backend_alloc_ctx_tensors(kv->ctx, w->card);
    kv->cells = malloc(sizeof(wcell_t) * (size_t)size);
    if (!kv->buf || !kv->cells) { say(why, why_len, "the card has no room for the decoder's cache"); return -1; }
    ggml_backend_buffer_clear(kv->buf, 0);
    kv->size = size, kv->head = 0;
    for (int i = 0; i < size; i++) kv->cells[i].pos = -1, kv->cells[i].seq = 0;
    return 0;
}

static void *w_open(const char *path, int card, char *why, size_t why_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { say(why, why_len, "%s could not be opened", path); return NULL; }
    whisper_t *w = calloc(1, sizeof(*w));
    wtensor_t *ts = NULL;
    int n_ts = 0, cap_ts = 0;
    uint32_t magic;
    whp_t *hp = &w->hp;
    if (rd(f, &magic, 4) || magic != GGML_FILE_MAGIC || rd(f, hp, sizeof(*hp))) { say(why, why_len, "%s is not a Whisper model's file", path); goto fail; }
    hp->ftype %= GGML_QNT_VERSION_FACTOR;
    if (hp->n_text_state != hp->n_audio_state || hp->n_audio_head <= 0 || hp->n_text_head <= 0 || hp->n_vocab < 51864 || hp->n_vocab > 52000) {
        say(why, why_len, "%s is a Whisper file of a shape AIGearbox does not read", path);
        goto fail;
    }
    if (rd(f, &w->n_mel_f, 4) || rd(f, &w->n_fft_f, 4) || w->n_mel_f != hp->n_mels || w->n_fft_f != 1 + W_N_FFT / 2) { say(why, why_len, "its mel filters are not Whisper's"); goto fail; }
    w->filters = malloc(sizeof(float) * (size_t)w->n_mel_f * w->n_fft_f);
    if (rd(f, w->filters, sizeof(float) * (size_t)w->n_mel_f * w->n_fft_f)) { say(why, why_len, "its mel filters are cut short"); goto fail; }
    int32_t n_words;
    if (rd(f, &n_words, 4) || n_words < 0 || n_words > hp->n_vocab) { say(why, why_len, "its vocabulary is not one"); goto fail; }
    w->n_vocab = hp->n_vocab;
    w->tok = calloc((size_t)w->n_vocab, sizeof(char *));
    w->tok_len = calloc((size_t)w->n_vocab, sizeof(int));
    w->space = -1;
    for (int i = 0; i < n_words; i++) {
        uint32_t len;
        if (rd(f, &len, 4) || len > 4096) { say(why, why_len, "its vocabulary is cut short"); goto fail; }
        w->tok[i] = malloc(len + 1);
        if (len && rd(f, w->tok[i], len)) { say(why, why_len, "its vocabulary is cut short"); goto fail; }
        w->tok[i][len] = 0, w->tok_len[i] = (int)len;
        if (len == 1 && w->tok[i][0] == ' ') w->space = i;
    }
    w->multilingual = w->n_vocab >= 51865;
    w->eot = 50256, w->sot = 50257, w->translate = 50357, w->transcribe = 50358, w->solm = 50359, w->prev = 50360, w->nosp = 50361;
    w->not_ = 50362, w->beg = 50363;
    if (w->multilingual) {
        const int dt = (w->n_vocab - 51765 - 1) - 98;
        w->eot++, w->sot++;
        w->translate += dt, w->transcribe += dt, w->solm += dt, w->prev += dt, w->nosp += dt, w->not_ += dt, w->beg += dt;
    }
    if (w->n_vocab <= w->beg || w->space < 0) { say(why, why_len, "its vocabulary lacks Whisper's own words"); goto fail; }
    for (int i = n_words; i < w->n_vocab; i++) w->tok[i] = strdup(""), w->tok_len[i] = 0;
    for (;;) {
        int32_t nd, len, ty;
        if (fread(&nd, 4, 1, f) != 1) break;
        if (rd(f, &len, 4) || rd(f, &ty, 4) || nd < 0 || nd > 4 || len <= 0 || len >= 96 || ty < 0 || ty >= GGML_TYPE_COUNT) { say(why, why_len, "a tensor's head in the file is not one"); goto fail; }
        if (n_ts == cap_ts) cap_ts = cap_ts ? cap_ts * 2 : 512, ts = realloc(ts, sizeof(wtensor_t) * (size_t)cap_ts);
        wtensor_t *t = &ts[n_ts++];
        memset(t, 0, sizeof(*t));
        t->n_dims = nd, t->type = ty;
        for (int i = 0; i < 4; i++) t->ne[i] = 1;
        for (int i = 0; i < nd; i++) {
            int32_t ne;
            if (rd(f, &ne, 4) || ne <= 0) { say(why, why_len, "a tensor's shape in the file is not one"); goto fail; }
            t->ne[i] = ne;
        }
        if (rd(f, t->name, (size_t)len)) { say(why, why_len, "the file is cut short"); goto fail; }
        t->name[len] = 0;
        t->at = ftello(f);
        const size_t nb = ggml_row_size((enum ggml_type)ty, t->ne[0]) * (size_t)(t->ne[1] * t->ne[2] * t->ne[3]);
        if (fseeko(f, (off_t)nb, SEEK_CUR) != 0) { say(why, why_len, "the file is cut short"); goto fail; }
    }
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(n_ts + 8), NULL, true};
    w->wctx = ggml_init(ip);
    for (int i = 0; i < n_ts; i++) {
        struct ggml_tensor *t = ggml_new_tensor(w->wctx, (enum ggml_type)ts[i].type, ts[i].n_dims ? ts[i].n_dims : 1, ts[i].ne);
        ggml_set_name(t, ts[i].name);
    }
    if (!(w->e_pe = need(w, "encoder.positional_embedding", 0, why, why_len)) || !(w->e_conv_1_w = need(w, "encoder.conv1.weight", 0, why, why_len)) ||
        !(w->e_conv_1_b = need(w, "encoder.conv1.bias", 0, why, why_len)) || !(w->e_conv_2_w = need(w, "encoder.conv2.weight", 0, why, why_len)) ||
        !(w->e_conv_2_b = need(w, "encoder.conv2.bias", 0, why, why_len)) || !(w->e_ln_w = need(w, "encoder.ln_post.weight", 0, why, why_len)) ||
        !(w->e_ln_b = need(w, "encoder.ln_post.bias", 0, why, why_len)) || !(w->d_pe = need(w, "decoder.positional_embedding", 0, why, why_len)) ||
        !(w->d_te = need(w, "decoder.token_embedding.weight", 0, why, why_len)) || !(w->d_ln_w = need(w, "decoder.ln.weight", 0, why, why_len)) ||
        !(w->d_ln_b = need(w, "decoder.ln.bias", 0, why, why_len)))
        goto fail;
    w->enc = calloc((size_t)hp->n_audio_layer, sizeof(wlayer_t));
    w->dec = calloc((size_t)hp->n_text_layer, sizeof(wlayer_t));
    for (int s = 0; s < 2; s++) {
        const char *side = s ? "decoder" : "encoder";
        for (int il = 0; il < (s ? hp->n_text_layer : hp->n_audio_layer); il++) {
            wlayer_t *L = s ? &w->dec[il] : &w->enc[il];
            char fmt[96];
#define T(field, suffix) do { snprintf(fmt, sizeof(fmt), "%s.blocks.%%d.%s", side, suffix); if (!(L->field = need(w, fmt, il, why, why_len))) goto fail; } while (0)
            T(attn_ln_0_w, "attn_ln.weight"); T(attn_ln_0_b, "attn_ln.bias"); T(attn_q_w, "attn.query.weight"); T(attn_q_b, "attn.query.bias");
            T(attn_k_w, "attn.key.weight"); T(attn_v_w, "attn.value.weight"); T(attn_v_b, "attn.value.bias"); T(attn_ln_1_w, "attn.out.weight");
            T(attn_ln_1_b, "attn.out.bias"); T(mlp_ln_w, "mlp_ln.weight"); T(mlp_ln_b, "mlp_ln.bias"); T(mlp_0_w, "mlp.0.weight");
            T(mlp_0_b, "mlp.0.bias"); T(mlp_1_w, "mlp.2.weight"); T(mlp_1_b, "mlp.2.bias");
            if (s) {
                T(cross_ln_0_w, "cross_attn_ln.weight"); T(cross_ln_0_b, "cross_attn_ln.bias"); T(cross_q_w, "cross_attn.query.weight");
                T(cross_q_b, "cross_attn.query.bias"); T(cross_k_w, "cross_attn.key.weight"); T(cross_v_w, "cross_attn.value.weight");
                T(cross_v_b, "cross_attn.value.bias"); T(cross_ln_1_w, "cross_attn.out.weight"); T(cross_ln_1_b, "cross_attn.out.bias");
            }
#undef T
        }
    }
    ggml_backend_dev_t dev = ag_card_dev(card);
    if (!dev) { say(why, why_len, "this machine has no card %d; it never runs a model on the processor alone", card); goto fail; }
    w->card = ggml_backend_dev_init(dev, NULL);
    w->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!w->card || !w->cpu) { say(why, why_len, "the card could not be started"); goto fail; }
    w->wbuf = ag_alloc_weights(w->wctx, w->card);
    if (!w->wbuf) { say(why, why_len, "the card has no room for the model (%s)", path); goto fail; }
    ggml_backend_buffer_set_usage(w->wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        size_t cap = 0;
        char *buf = NULL;
        for (int i = 0; i < n_ts; i++) {
            struct ggml_tensor *t = ggml_get_tensor(w->wctx, ts[i].name);
            const size_t nb = ggml_nbytes(t);
            if (nb > cap) { free(buf); cap = nb; buf = malloc(cap); }
            if (!buf || fseeko(f, (off_t)ts[i].at, SEEK_SET) != 0 || rd(f, buf, nb)) { free(buf); say(why, why_len, "the file is cut short"); goto fail; }
            ggml_backend_tensor_set(t, buf, 0, nb);
        }
        free(buf);
    }
    fclose(f), f = NULL;
    free(ts), ts = NULL;
    {
        const int pad = W_PAD(hp->n_audio_ctx, 256);
        struct ggml_init_params cp = {4 * ggml_tensor_overhead(), NULL, true};
        w->cctx = ggml_init(cp);
        w->cross_k = ggml_new_tensor_1d(w->cctx, GGML_TYPE_F16, (int64_t)hp->n_text_state * hp->n_text_layer * pad);
        w->cross_v = ggml_new_tensor_1d(w->cctx, GGML_TYPE_F16, (int64_t)hp->n_text_state * hp->n_text_layer * pad);
        w->pad_k = ggml_new_tensor_1d(w->cctx, GGML_TYPE_F16, (int64_t)hp->n_audio_state * pad);
        w->pad_v = ggml_new_tensor_1d(w->cctx, GGML_TYPE_F16, (int64_t)hp->n_audio_state * pad);
        w->cbuf = ggml_backend_alloc_ctx_tensors(w->cctx, w->card);
        if (!w->cbuf) { say(why, why_len, "the card has no room for the encoder's cache"); goto fail; }
        ggml_backend_buffer_clear(w->cbuf, 0);
    }
    if (kv_make(w, W_PAD(hp->n_text_ctx, 256), why, why_len) != 0) goto fail;
    w->kv.n_dec = 1;
    ggml_backend_t backends[2] = {w->card, w->cpu};
    w->sched_enc = ggml_backend_sched_new(backends, NULL, 2, W_MAX_NODES, false, true);
    w->sched_dec = ggml_backend_sched_new(backends, NULL, 2, W_MAX_NODES, false, true);
    ag_fft_init(&w->fft, W_N_FFT);
    ag_hann_periodic(W_N_FFT, w->hann);
    for (int j = 0; j < W_MAX_DECODERS; j++) {
        w->decs[j].probs = malloc(sizeof(float) * (size_t)w->n_vocab);
        w->decs[j].logits = malloc(sizeof(float) * (size_t)w->n_vocab);
        w->decs[j].logprobs = malloc(sizeof(float) * (size_t)w->n_vocab);
        w->decs[j].cand = malloc(sizeof(int) * (size_t)w->n_vocab);
        w->decs[j].seq.tokens = malloc(sizeof(wtok_t) * (size_t)hp->n_text_ctx);
    }
    return w;
fail:
    if (f) fclose(f);
    free(ts);
    w_close(w);
    return NULL;
}

static void w_close(void *p) {
    whisper_t *w = p;
    if (!w) return;
    if (w->sched_enc) ggml_backend_sched_free(w->sched_enc);
    if (w->sched_dec) ggml_backend_sched_free(w->sched_dec);
    if (w->kv.buf) ggml_backend_buffer_free(w->kv.buf);
    if (w->kv.ctx) ggml_free(w->kv.ctx);
    free(w->kv.cells);
    if (w->cbuf) ggml_backend_buffer_free(w->cbuf);
    if (w->cctx) ggml_free(w->cctx);
    if (w->wbuf) ggml_backend_buffer_free(w->wbuf);
    if (w->wctx) ggml_free(w->wctx);
    if (w->card) ggml_backend_free(w->card);
    if (w->cpu) ggml_backend_free(w->cpu);
    if (w->fft.sin_t) ag_fft_free(&w->fft);
    for (int i = 0; w->tok && i < w->n_vocab; i++) free(w->tok[i]);
    if (w->dec_ctx) ggml_free(w->dec_ctx);
    free(w->dec_meta);
    free(w->tok), free(w->tok_len), free(w->filters), free(w->enc), free(w->dec), free(w->mel), free(w->logits);
    for (int j = 0; j < W_MAX_DECODERS; j++) free(w->decs[j].probs), free(w->decs[j].logits), free(w->decs[j].logprobs), free(w->decs[j].seq.tokens), free(w->decs[j].cand);
    free(w);
}

static size_t w_card_bytes(const void *p) {
    const whisper_t *w = p;
    return ggml_backend_buffer_get_size(w->wbuf) + ggml_backend_buffer_get_size(w->cbuf) + ggml_backend_buffer_get_size(w->kv.buf);
}

typedef struct {
    whisper_t *w;
    const float *sp;
    int ith, n_threads, n_in;
} mel_job_t;

static void *mel_worker(void *arg) {
    const mel_job_t *j = arg;
    whisper_t *w = j->w;
    const int n_mel = w->n_mel_f, n_fft = w->n_fft_f, n_in = j->n_in;
    float fft_in[W_N_FFT * 2], fft_out[W_N_FFT * 8];
    memset(fft_in, 0, sizeof(fft_in));
    int i = j->ith;
    const int lim = n_in / W_HOP + 1 < w->mel_len ? n_in / W_HOP + 1 : w->mel_len;
    for (; i < lim; i += j->n_threads) {
        const int off = i * W_HOP;
        const int m = W_N_FFT < n_in - off ? W_N_FFT : n_in - off;
        for (int k = 0; k < m; k++) fft_in[k] = w->hann[k] * j->sp[off + k];
        if (n_in - off < W_N_FFT) for (int k = n_in - off; k < W_N_FFT * 2; k++) fft_in[k] = 0;
        ag_fft_real(&w->fft, fft_in, W_N_FFT, fft_out);
        for (int k = 0; k < n_fft; k++) fft_out[k] = (fft_out[2 * k + 0] * fft_out[2 * k + 0] + fft_out[2 * k + 1] * fft_out[2 * k + 1]);
        for (int q = 0; q < n_mel; q++) {
            double sum = 0.0;
            const float *fl = w->filters + (size_t)q * n_fft;
            int k = 0;
            for (k = 0; k < n_fft - 3; k += 4)
                sum += fft_out[k + 0] * fl[k + 0] + fft_out[k + 1] * fl[k + 1] + fft_out[k + 2] * fl[k + 2] + fft_out[k + 3] * fl[k + 3];
            for (; k < n_fft; k++) sum += fft_out[k] * fl[k];
            sum = log10(sum > 1e-10 ? sum : 1e-10);
            w->mel[(size_t)q * w->mel_len + i] = (float)sum;
        }
    }
    const double floor10 = log10(1e-10);
    for (; i < w->mel_len; i += j->n_threads)
        for (int q = 0; q < n_mel; q++) w->mel[(size_t)q * w->mel_len + i] = (float)floor10;
    return NULL;
}

static int log_mel(whisper_t *w, const float *samples, int n_samples) {
    const int pad1 = AG_HEAR_RATE * 30, pad2 = W_N_FFT / 2, n_mel = w->n_mel_f;
    const size_t n_padded = (size_t)n_samples + pad1 + 2 * (size_t)pad2;
    float *sp = calloc(n_padded, sizeof(float));
    if (!sp) return -1;
    memcpy(sp + pad2, samples, sizeof(float) * (size_t)n_samples);
    const int n_reflect = pad2 < (n_samples - 1 > 0 ? n_samples - 1 : 0) ? pad2 : (n_samples - 1 > 0 ? n_samples - 1 : 0);
    for (int i = 0; i < n_reflect; i++) sp[pad2 - n_reflect + i] = samples[n_reflect - i];
    w->mel_len = (int)((n_padded - W_N_FFT) / W_HOP);
    w->mel_len_org = 1 + (n_samples + pad2 - W_N_FFT) / W_HOP;
    free(w->mel);
    w->mel = malloc(sizeof(float) * (size_t)n_mel * w->mel_len);
    if (!w->mel) { free(sp); return -1; }
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    const int n_threads = cores >= 8 ? 8 : cores > 0 ? (int)cores : 1;
    mel_job_t jobs[8];
    pthread_t th[8];
    int started[8] = {0};
    for (int t = 0; t < n_threads; t++) {
        jobs[t] = (mel_job_t){w, sp, t, n_threads, n_samples + pad2};
        if (t > 0) started[t] = pthread_create(&th[t], NULL, mel_worker, &jobs[t]) == 0;
    }
    mel_worker(&jobs[0]);
    for (int t = 1; t < n_threads; t++) {
        if (started[t]) pthread_join(th[t], NULL);
        else mel_worker(&jobs[t]);
    }
    double mmax = -1e20;
    const size_t total = (size_t)n_mel * w->mel_len;
    for (size_t q = 0; q < total; q++)
        if (w->mel[q] > mmax) mmax = w->mel[q];
    mmax -= 8.0;
    for (size_t q = 0; q < total; q++) {
        if (w->mel[q] < mmax) w->mel[q] = (float)mmax;
        w->mel[q] = (float)((w->mel[q] + 4.0) / 4.0);
    }
    free(sp);
    return 0;
}

static struct ggml_tensor *lnorm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *wt, struct ggml_tensor *b) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), wt), b);
}

static struct ggml_cgraph *graph_encode(whisper_t *w, struct ggml_context *c, struct ggml_tensor **mel_out) {
    const whp_t *hp = &w->hp;
    const int n_ctx = hp->n_audio_ctx, S = hp->n_audio_state, H = hp->n_audio_head, D = S / H, pad = W_PAD(n_ctx, 256);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, W_MAX_NODES, false);
    struct ggml_tensor *mel = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * n_ctx, hp->n_mels);
    ggml_set_name(mel, "mel");
    ggml_set_input(mel);
    *mel_out = mel;
    struct ggml_tensor *cur = ggml_conv_1d_ph(c, w->e_conv_1_w, mel, 1, 1);
    cur = ggml_gelu(c, ggml_add(c, cur, w->e_conv_1_b));
    cur = ggml_conv_1d_ph(c, w->e_conv_2_w, cur, 2, 1);
    cur = ggml_gelu(c, ggml_add(c, cur, w->e_conv_2_b));
    const float KQscale = 1.0f / sqrtf((float)D);
    struct ggml_tensor *e_pe = ggml_view_2d(c, w->e_pe, w->e_pe->ne[0], n_ctx, w->e_pe->ne[0] * ggml_element_size(w->e_pe), 0);
    cur = ggml_add(c, e_pe, ggml_cont(c, ggml_transpose(c, cur)));
    struct ggml_tensor *inpL = cur;
    const size_t es = ggml_element_size(w->pad_k);
    for (int il = 0; il < hp->n_audio_layer; il++) {
        const wlayer_t *L = &w->enc[il];
        cur = lnorm(c, inpL, L->attn_ln_0_w, L->attn_ln_0_b);
        struct ggml_tensor *Qcur = ggml_add(c, ggml_mul_mat(c, L->attn_q_w, cur), L->attn_q_b);
        struct ggml_tensor *Kcur = ggml_mul_mat(c, L->attn_k_w, cur);
        struct ggml_tensor *Vcur = ggml_add(c, ggml_mul_mat(c, L->attn_v_w, cur), L->attn_v_b);
        struct ggml_tensor *Q = ggml_permute(c, ggml_reshape_3d(c, Qcur, D, H, n_ctx), 0, 2, 1, 3);
        ggml_build_forward_expand(gf, ggml_cpy(c, Kcur, ggml_view_1d(c, w->pad_k, (int64_t)n_ctx * S, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, Vcur, ggml_view_1d(c, w->pad_v, (int64_t)n_ctx * S, 0)));
        struct ggml_tensor *K = ggml_view_3d(c, w->pad_k, D, n_ctx, H, es * S, es * D, 0);
        struct ggml_tensor *V = ggml_view_3d(c, w->pad_v, D, n_ctx, H, es * S, es * D, 0);
        cur = ggml_flash_attn_ext(c, Q, K, V, NULL, KQscale, 0.0f, 0.0f);
        cur = ggml_reshape_2d(c, cur, S, n_ctx);
        cur = ggml_add(c, ggml_mul_mat(c, L->attn_ln_1_w, cur), L->attn_ln_1_b);
        cur = ggml_add(c, cur, inpL);
        struct ggml_tensor *inpFF = cur;
        cur = lnorm(c, inpFF, L->mlp_ln_w, L->mlp_ln_b);
        cur = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, L->mlp_0_w, cur), L->mlp_0_b));
        cur = ggml_add(c, ggml_mul_mat(c, L->mlp_1_w, cur), L->mlp_1_b);
        inpL = ggml_add(c, cur, inpFF);
    }
    cur = lnorm(c, inpL, w->e_ln_w, w->e_ln_b);
    const float Kscale = (float)pow((float)D, -0.25);
    for (int il = 0; il < hp->n_text_layer; il++) {
        const wlayer_t *L = &w->dec[il];
        struct ggml_tensor *Kc = ggml_scale(c, ggml_mul_mat(c, L->cross_k_w, cur), Kscale);
        struct ggml_tensor *Vc = ggml_add(c, ggml_mul_mat(c, L->cross_v_w, cur), L->cross_v_b);
        struct ggml_tensor *k = ggml_view_1d(c, w->cross_k, (int64_t)S * n_ctx, es * S * ((size_t)il * pad));
        struct ggml_tensor *v = ggml_view_1d(c, w->cross_v, (int64_t)S * n_ctx, es * S * ((size_t)il * pad));
        ggml_build_forward_expand(gf, ggml_cpy(c, Kc, k));
        ggml_build_forward_expand(gf, ggml_cpy(c, Vc, v));
    }
    return gf;
}

static int encode(whisper_t *w, int seek, char *why, size_t why_len) {
    const double t0 = now_ms();
    n_enc++;
    const int n_ctx = w->hp.n_audio_ctx, n_mel = w->n_mel_f;
    struct ggml_init_params ip = {ggml_tensor_overhead() * W_MAX_NODES + ggml_graph_overhead_custom(W_MAX_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_tensor *mel;
    struct ggml_cgraph *gf = graph_encode(w, c, &mel);
    ggml_backend_sched_reset(w->sched_enc);
    if (!ggml_backend_sched_alloc_graph(w->sched_enc, gf)) { ggml_free(c); say(why, why_len, "the card has no room to hear a window"); return -1; }
    float *dst = calloc((size_t)2 * n_ctx * n_mel, sizeof(float));
    const int i0 = seek < w->mel_len ? seek : w->mel_len, i1 = seek + 2 * n_ctx < w->mel_len ? seek + 2 * n_ctx : w->mel_len;
    for (int j = 0; j < n_mel; j++)
        for (int i = i0; i < i1; i++) dst[(size_t)j * 2 * n_ctx + (i - i0)] = w->mel[(size_t)j * w->mel_len + i];
    ggml_backend_tensor_set(mel, dst, 0, sizeof(float) * (size_t)2 * n_ctx * n_mel);
    free(dst);
    const int ok = ggml_backend_sched_graph_compute(w->sched_enc, gf) == GGML_STATUS_SUCCESS;
    ggml_backend_sched_reset(w->sched_enc);
    ggml_free(c);
    t_enc += now_ms() - t0;
    if (!ok) { say(why, why_len, "the encoder's pass failed"); return -1; }
    return 0;
}

static struct ggml_cgraph *graph_decode(whisper_t *w, struct ggml_context *c, int n_tokens, int n_kv, struct ggml_tensor **embd,
                                        struct ggml_tensor **position, struct ggml_tensor **mask, struct ggml_tensor **logits, struct ggml_tensor **rows) {
    const whp_t *hp = &w->hp;
    const int n_ctx = w->kv.size, S = hp->n_text_state, H = hp->n_text_head, D = S / H, n_audio = hp->n_audio_ctx, apad = W_PAD(n_audio, 256);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, W_MAX_NODES, false);
    *embd = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tokens);
    ggml_set_input(*embd);
    *position = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tokens);
    ggml_set_input(*position);
    const float KQscale = (float)pow((float)D, -0.25);
    *mask = ggml_new_tensor_3d(c, GGML_TYPE_F32, n_kv, n_tokens, 1);
    ggml_set_input(*mask);
    *rows = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_tokens);
    ggml_set_input(*rows);
    struct ggml_tensor *mask16 = ggml_cast(c, *mask, GGML_TYPE_F16);
    struct ggml_tensor *cur = ggml_add(c, ggml_get_rows(c, w->d_te, *embd), ggml_get_rows(c, w->d_pe, *position));
    struct ggml_tensor *inpL = cur;
    const size_t es = ggml_element_size(w->kv.k), ec = ggml_element_size(w->cross_k);
    for (int il = 0; il < hp->n_text_layer; il++) {
        const wlayer_t *L = &w->dec[il];
        cur = lnorm(c, inpL, L->attn_ln_0_w, L->attn_ln_0_b);
        struct ggml_tensor *Qcur = ggml_scale(c, ggml_add(c, ggml_mul_mat(c, L->attn_q_w, cur), L->attn_q_b), KQscale);
        struct ggml_tensor *Kcur = ggml_scale(c, ggml_mul_mat(c, L->attn_k_w, cur), KQscale);
        struct ggml_tensor *Vcur = ggml_add(c, ggml_mul_mat(c, L->attn_v_w, cur), L->attn_v_b);
        struct ggml_tensor *kl = ggml_view_2d(c, w->kv.k, S, n_ctx, es * S, es * S * (size_t)n_ctx * il);
        struct ggml_tensor *vl = ggml_view_2d(c, w->kv.v, S, n_ctx, es * S, es * S * (size_t)n_ctx * il);
        ggml_build_forward_expand(gf, ggml_set_rows(c, kl, Kcur, *rows));
        ggml_build_forward_expand(gf, ggml_set_rows(c, vl, Vcur, *rows));
        struct ggml_tensor *Q = ggml_permute(c, ggml_reshape_3d(c, Qcur, D, H, n_tokens), 0, 2, 1, 3);
        struct ggml_tensor *K = ggml_view_3d(c, w->kv.k, D, n_kv, H, es * S, es * D, es * S * (size_t)n_ctx * il);
        struct ggml_tensor *V = ggml_view_3d(c, w->kv.v, D, n_kv, H, es * S, es * D, es * S * (size_t)n_ctx * il);
        cur = ggml_reshape_2d(c, ggml_flash_attn_ext(c, Q, K, V, mask16, 1.0f, 0.0f, 0.0f), S, n_tokens);
        cur = ggml_add(c, ggml_mul_mat(c, L->attn_ln_1_w, cur), L->attn_ln_1_b);
        struct ggml_tensor *inpCA = ggml_add(c, cur, inpL);
        cur = lnorm(c, inpCA, L->cross_ln_0_w, L->cross_ln_0_b);
        Qcur = ggml_add(c, ggml_mul_mat(c, L->cross_q_w, cur), L->cross_q_b);
        Q = ggml_permute(c, ggml_reshape_3d(c, Qcur, D, H, n_tokens), 0, 2, 1, 3);
        struct ggml_tensor *Kx = ggml_view_3d(c, w->cross_k, D, n_audio, H, ec * S, ec * D, ec * S * (size_t)apad * il);
        struct ggml_tensor *Vx = ggml_view_3d(c, w->cross_v, D, n_audio, H, ec * S, ec * D, ec * S * (size_t)apad * il);
        cur = ggml_reshape_2d(c, ggml_flash_attn_ext(c, Q, Kx, Vx, NULL, KQscale, 0.0f, 0.0f), S, n_tokens);
        cur = ggml_add(c, ggml_mul_mat(c, L->cross_ln_1_w, cur), L->cross_ln_1_b);
        cur = ggml_add(c, cur, inpCA);
        struct ggml_tensor *inpFF = cur;
        cur = lnorm(c, inpFF, L->mlp_ln_w, L->mlp_ln_b);
        cur = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, L->mlp_0_w, cur), L->mlp_0_b));
        cur = ggml_add(c, ggml_mul_mat(c, L->mlp_1_w, cur), L->mlp_1_b);
        inpL = ggml_add(c, cur, inpFF);
    }
    cur = lnorm(c, inpL, w->d_ln_w, w->d_ln_b);
    *logits = ggml_mul_mat(c, w->d_te, cur);
    ggml_build_forward_expand(gf, *logits);
    return gf;
}

static int kv_slot(wkv_t *kv, int n_tokens, const int *pos, const int *seq) {
    if (n_tokens > kv->size) return -1;
    int tested = 0;
    for (;;) {
        if (kv->head + n_tokens > kv->size) { tested += kv->size - kv->head; kv->head = 0; continue; }
        int found = 1;
        for (int i = 0; i < n_tokens; i++)
            if (kv->cells[kv->head + i].pos >= 0) { found = 0; kv->head += i + 1; tested += i + 1; break; }
        if (found) break;
        if (tested >= kv->size) return -1;
    }
    for (int i = 0; i < n_tokens; i++) kv->cells[kv->head + i].pos = pos[i], kv->cells[kv->head + i].seq |= 1u << seq[i];
    return 0;
}

static int kv_cell_max(const wkv_t *kv) {
    for (int i = kv->size - 1; i > 0; --i)
        if (kv->cells[i].pos >= 0 && kv->cells[i].seq) return i + 1;
    return 1;
}

static void kv_clear(wkv_t *kv) {
    for (int i = 0; i < kv->size; i++) kv->cells[i].pos = -1, kv->cells[i].seq = 0;
    kv->head = 0;
    ggml_backend_buffer_clear(kv->buf, 0);
}

static void kv_seq_rm(wkv_t *kv, int seq) {
    int new_head = kv->size;
    for (int i = 0; i < kv->size; i++) {
        if (kv->cells[i].pos < 0 || !(kv->cells[i].seq & (1u << seq))) continue;
        kv->cells[i].seq &= ~(1u << seq);
        if (!kv->cells[i].seq) {
            kv->cells[i].pos = -1;
            if (new_head == kv->size) new_head = i;
        }
    }
    if (new_head != kv->size) kv->head = new_head;
}

static void kv_seq_cp(wkv_t *kv, int src, int dst) {
    kv->head = 0;
    for (int i = 0; i < kv->size; i++)
        if (kv->cells[i].seq & (1u << src)) kv->cells[i].seq |= 1u << dst;
}

static int decode(whisper_t *w, int n_tokens, const int *tokens, const int *pos, const int *seq, const int *want, char *why, size_t why_len) {
    const double t0 = now_ms();
    n_dec_passes++;
    wkv_t *kv = &w->kv;
    if (kv_slot(kv, n_tokens, pos, seq) != 0) { say(why, why_len, "the decoder's cache is full"); return -1; }
    const int pad = 256;
    const int cm = W_PAD(kv_cell_max(kv), pad);
    kv->n = kv->size < (cm > pad ? cm : pad) ? kv->size : (cm > pad ? cm : pad);
    const int n_kv = kv->n;
    if (!w->dec_live || w->dec_n_tokens != n_tokens || w->dec_n_kv != n_kv) {
        if (!w->dec_meta) {
            w->dec_meta_n = ggml_tensor_overhead() * W_MAX_NODES + ggml_graph_overhead_custom(W_MAX_NODES, false);
            w->dec_meta = malloc(w->dec_meta_n);
        }
        if (w->dec_ctx) ggml_free(w->dec_ctx);
        struct ggml_init_params ip = {w->dec_meta_n, w->dec_meta, true};
        w->dec_ctx = ggml_init(ip);
        w->dec_gf = graph_decode(w, w->dec_ctx, n_tokens, n_kv, &w->dec_embd, &w->dec_pos, &w->dec_mask, &w->dec_logits, &w->dec_rows);
        ggml_backend_sched_reset(w->sched_dec);
        w->dec_live = 0;
        if (!ggml_backend_sched_alloc_graph(w->sched_dec, w->dec_gf)) { say(why, why_len, "the card has no room for the decoder's pass"); return -1; }
        w->dec_live = 1, w->dec_n_tokens = n_tokens, w->dec_n_kv = n_kv;
    }
    struct ggml_tensor *embd = w->dec_embd, *position = w->dec_pos, *mask = w->dec_mask, *logits = w->dec_logits;
    struct ggml_cgraph *gf = w->dec_gf;
    double tq = now_ms();
    t_build += tq - t0;
    {
        int64_t *rows = malloc(sizeof(int64_t) * (size_t)n_tokens);
        for (int i = 0; i < n_tokens; i++) rows[i] = kv->head + i;
        ggml_backend_tensor_set(w->dec_rows, rows, 0, sizeof(int64_t) * (size_t)n_tokens);
        free(rows);
    }
    ggml_backend_tensor_set(embd, tokens, 0, sizeof(int32_t) * (size_t)n_tokens);
    ggml_backend_tensor_set(position, pos, 0, sizeof(int32_t) * (size_t)n_tokens);
    float *m = malloc(sizeof(float) * (size_t)n_kv * n_tokens);
    for (int j = 0; j < n_tokens; j++)
        for (int i = 0; i < n_kv; i++)
            m[(size_t)j * n_kv + i] = (!(kv->cells[i].seq & (1u << seq[j])) || kv->cells[i].pos > pos[j]) ? -INFINITY : 0.0f;
    ggml_backend_tensor_set(mask, m, 0, sizeof(float) * (size_t)n_kv * n_tokens);
    free(m);
    t_set += now_ms() - tq, tq = now_ms();
    const int ok = ggml_backend_sched_graph_compute(w->sched_dec, gf) == GGML_STATUS_SUCCESS;
    t_comp += now_ms() - tq, tq = now_ms();
    if (ok) {
        int rows = 0;
        for (int i = 0; i < n_tokens; i++) rows += want[i] != 0;
        const size_t need_f = (size_t)rows * w->n_vocab;
        if (need_f > w->logits_cap) { free(w->logits); w->logits = malloc(sizeof(float) * need_f); w->logits_cap = need_f; }
        int r = 0;
        for (int i = 0; i < n_tokens; i++) {
            if (!want[i]) continue;
            ggml_backend_tensor_get(logits, w->logits + (size_t)r * w->n_vocab, sizeof(float) * (size_t)w->n_vocab * i, sizeof(float) * (size_t)w->n_vocab);
            r++;
        }
    }
    t_get += now_ms() - tq;
    if (!ok) w->dec_live = 0;
    t_dec += now_ms() - t0;
    if (!ok) { say(why, why_len, "the decoder's pass failed"); return -1; }
    return 0;
}

static void logprobs_of(const float *logits, int n, float *logprobs) {
    float mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    float lse = 0.0f;
    for (int i = 0; i < n; i++) if (logits[i] > -INFINITY) lse += expf(logits[i] - mx);
    lse = logf(lse) + mx;
    for (int i = 0; i < n; i++) logprobs[i] = logits[i] > -INFINITY ? logits[i] - lse : -INFINITY;
}

static void probs_of(const float *logits, const float *logprobs, int n, float *probs) {
    for (int i = 0; i < n; i++) probs[i] = logits[i] == -INFINITY ? 0.0f : expf(logprobs[i]);
}

static void process_logits_(whisper_t *w, wdec_t *d, const float *row, float temperature);
static void process_logits(whisper_t *w, wdec_t *d, const float *row, float temperature) {
    const double t0 = now_ms();
    process_logits_(w, d, row, temperature);
    t_rules += now_ms() - t0;
}

static void process_logits_(whisper_t *w, wdec_t *d, const float *row, float temperature) {
    const int n = w->n_vocab, beg = w->beg;
    const int is_initial = d->seq.n_tokens == 0;
    float *logits = d->logits, *logprobs = d->logprobs;
    memcpy(logits, row, sizeof(float) * (size_t)n);
    if (temperature > 0.0f)
        for (int i = 0; i < n; i++) logits[i] /= temperature;
    if (is_initial) logits[w->eot] = -INFINITY, logits[w->space] = -INFINITY;
    logits[w->not_] = -INFINITY;
    logits[w->sot] = -INFINITY, logits[w->nosp] = -INFINITY, logits[w->solm] = -INFINITY;
    logits[w->translate] = -INFINITY, logits[w->transcribe] = -INFINITY, logits[w->prev] = -INFINITY;
    for (int i = 0; i < AG_HEAR_N_LANGUAGES; i++) logits[w->sot + 1 + i] = -INFINITY;
    {
        const wtok_t *t = d->seq.tokens;
        const int nt = d->seq.n_tokens;
        const int last_ts = nt > 0 && t[nt - 1].id >= beg;
        const int penult_ts = nt < 2 || t[nt - 2].id >= beg;
        if (last_ts) {
            if (penult_ts) for (int i = beg; i < n; i++) logits[i] = -INFINITY;
            else for (int i = 0; i < w->eot; i++) logits[i] = -INFINITY;
        }
    }
    if (is_initial) {
        const float precision = (float)W_CHUNK / w->hp.n_audio_ctx;
        const int tid0 = (int)roundf(W_MAX_INITIAL_TS / precision);
        for (int i = beg + tid0 + 1; i < n; i++) logits[i] = -INFINITY;
    }
    if (d->has_ts) {
        const int tid0 = d->seek_delta / 2;
        for (int i = beg; i < beg + tid0; i++) logits[i] = -INFINITY;
    }
    logprobs_of(logits, n, logprobs);
    {
        float ts_lp = -INFINITY, lse = 0.0f, mx = logprobs[beg];
        for (int i = beg + 1; i < n; i++) if (logprobs[i] > mx) mx = logprobs[i];
        for (int i = beg; i < n; i++) if (logprobs[i] > -INFINITY) lse += expf(logprobs[i] - mx);
        if (lse > 0.0f) ts_lp = logf(lse) + mx;
        float max_text = logprobs[0];
        for (int i = 1; i < beg; i++) if (logprobs[i] > max_text) max_text = logprobs[i];
        if (ts_lp > max_text)
            for (int i = 0; i < beg; i++) logits[i] = -INFINITY, logprobs[i] = -INFINITY;
    }
    if (temperature >= 1e-6f) {
        probs_of(logits, logprobs, n, d->probs);
        d->partial = 0;
        return;
    }
    for (int i = beg; i < n; i++) d->probs[i] = logits[i] == -INFINITY ? 0.0f : expf(logprobs[i]);
    float top = -INFINITY;
    for (int i = 0; i < n; i++) if (logprobs[i] > top) top = logprobs[i];
    d->n_cand = 0;
    for (int i = 0; i < beg; i++)
        if (logprobs[i] >= top - 1e-4f) {
            d->probs[i] = logits[i] == -INFINITY ? 0.0f : expf(logprobs[i]);
            d->cand[d->n_cand++] = i;
        }
    d->partial = 1;
}

static wtok_t sample(whisper_t *w, wdec_t *d, int best, double *cp) {
    const int n = w->n_vocab, beg = w->beg;
    const float *probs = d->probs, *logprobs = d->logprobs;
    wtok_t r = {0, 0, 0.0f, 0.0f, 0.0f, 0.0f};
    double sum_ts = 0.0, max_ts = 0.0;
    for (int i = beg; i < n; i++) {
        if (probs[i] == -INFINITY) continue;
        sum_ts += probs[i];
        if (max_ts < probs[i]) max_ts = probs[i], r.tid = i;
    }
    r.pt = (float)(max_ts / (sum_ts + 1e-10));
    r.ptsum = (float)sum_ts;
    if (best && d->partial) {
        for (int c = 0; c < d->n_cand; c++) {
            const int i = d->cand[c];
            if (r.p < probs[i]) r.id = i, r.p = probs[i], r.plog = logprobs[i];
        }
        for (int i = beg; i < n; i++)
            if (r.p < probs[i]) r.id = i, r.p = probs[i], r.plog = logprobs[i];
    } else if (best) {
        for (int i = 0; i < n; i++)
            if (r.p < probs[i]) r.id = i, r.p = probs[i], r.plog = logprobs[i];
    } else {
        r.id = discrete(&d->rng, probs, n, cp);
        r.p = probs[r.id], r.plog = logprobs[r.id];
    }
    if (r.id >= beg) r.tid = r.id, r.pt = r.p;
    return r;
}

static int by_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

static void score(wseq_t *s) {
    if (s->result_len == 0) return;
    double sum = 0.0;
    for (int i = 0; i < s->result_len; ++i) sum += s->tokens[i].plog;
    s->sum_logprobs = sum;
    s->avg_logprobs = sum / s->result_len;
    double penalty = s->result_len;
    if (W_LENGTH_PENALTY > 0.0f) penalty = pow((5.0 + penalty) / 6.0, W_LENGTH_PENALTY);
    s->score = sum / penalty;
    int ids[32], cnt = 0;
    for (int i = s->result_len > 32 ? s->result_len - 32 : 0; i < s->result_len; ++i) ids[cnt++] = s->tokens[i].id;
    qsort(ids, (size_t)cnt, sizeof(int), by_int);
    double entropy = 0.0;
    for (int i = 0; i < cnt;) {
        int j = i;
        while (j < cnt && ids[j] == ids[i]) j++;
        const double p = (j - i) / (double)cnt;
        entropy -= p * log(p);
        i = j;
    }
    s->entropy = entropy;
}

static int lang_detect(whisper_t *w, char *why, size_t why_len) {
    if (encode(w, 0, why, why_len) != 0) return -1;
    kv_seq_rm(&w->kv, 0);
    const int tok = w->sot, pos = 0, seq = 0, want = 1;
    if (decode(w, 1, &tok, &pos, &seq, &want, why, why_len) != 0) return -1;
    int order[AG_HEAR_N_LANGUAGES];
    for (int i = 0; i < AG_HEAR_N_LANGUAGES; i++) order[i] = i;
    for (int i = 1; i < AG_HEAR_N_LANGUAGES; i++)
        for (int j = i; j > 0 && strcmp(ag_hear_lang_code[order[j - 1]], ag_hear_lang_code[order[j]]) > 0; j--) {
            const int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t;
        }
    int best = order[0];
    for (int i = 1; i < AG_HEAR_N_LANGUAGES; i++)
        if (w->logits[w->sot + 1 + order[i]] > w->logits[w->sot + 1 + best]) best = order[i];
    return best;
}

static void add_line(ag_heard *out, int64_t t0, int64_t t1, const char *text, size_t len, float no_speech) {
    out->lines = realloc(out->lines, sizeof(ag_heard_line) * (size_t)(out->n + 1));
    ag_heard_line *l = &out->lines[out->n++];
    l->t0 = t0, l->t1 = t1, l->no_speech = no_speech;
    l->text = malloc(len + 1);
    memcpy(l->text, text, len), l->text[len] = 0;
}

typedef struct { char *s; size_t n, cap; } sbuf_t;
static void sb_add(sbuf_t *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = realloc(b->s, b->cap); }
    memcpy(b->s + b->n, s, n), b->n += n, b->s[b->n] = 0;
}

static int w_hear(void *p, const float *samples, int n_samples, const ag_hear_ask *ask, ag_heard *out, char *why, size_t why_len) {
    whisper_t *w = p;
    const whp_t *hp = &w->hp;
    const double t_start = now_ms();
    t_enc = t_dec = t_rules = t_build = t_set = t_comp = t_get = 0, n_enc = n_dec_passes = 0;
    if (n_samples > 0 && log_mel(w, samples, n_samples) != 0) { say(why, why_len, "no memory for the sound's spectrum"); return -1; }
    const double t_mel = now_ms() - t_start;
    int lang = 0;
    int translate = ask->translate;
    if (w->multilingual) {
        if (ask->language[0]) lang = ag_hear_lang_index(ask->language);
        else {
            if (w->mel_len_org <= 0) { say(why, why_len, "the sound is too short to hear"); return -1; }
            if ((lang = lang_detect(w, why, why_len)) < 0) return -1;
        }
    } else {
        translate = 0;
    }
    snprintf(out->language, sizeof(out->language), "%s", ag_hear_lang_code[lang]);
    const int seek_start = 0, seek_end = w->mel_len_org, delta_min = 10;
    const int64_t audio_len = (int64_t)(100LL * n_samples / AG_HEAR_RATE);
    if (seek_end < seek_start + delta_min) return 0;
    float temps[16];
    int n_temps = 0;
    for (float t = ask->temperature; t < 1.0f + 1e-6f && n_temps < 16; t += W_TEMPERATURE_INC) temps[n_temps++] = t;
    for (int j = 0; j < W_MAX_DECODERS; j++) mt_seed(&w->decs[j].rng, (uint32_t)j);
    int *past = malloc(sizeof(int) * (size_t)(hp->n_text_ctx + 8) * 4), n_past_tok = 0;
    const int max_prompt_ctx = W_N_MAX_TEXT_CTX < hp->n_text_ctx / 2 ? W_N_MAX_TEXT_CTX : hp->n_text_ctx / 2;
    int prompt_init[4], n_init = 0;
    prompt_init[n_init++] = w->sot;
    if (w->multilingual) {
        prompt_init[n_init++] = w->sot + 1 + lang;
        prompt_init[n_init++] = translate ? w->translate : w->transcribe;
    }
    int *prompt = malloc(sizeof(int) * (size_t)(hp->n_text_ctx + 8)), n_prompt = 0;
    int *bt = malloc(sizeof(int) * (size_t)(hp->n_text_ctx + 8)), *bp = malloc(sizeof(int) * (size_t)(hp->n_text_ctx + 8));
    int *bs = malloc(sizeof(int) * (size_t)(hp->n_text_ctx + 8)), *bw = malloc(sizeof(int) * (size_t)(hp->n_text_ctx + 8));
    double *cp = malloc(sizeof(double) * (size_t)w->n_vocab);
    int rc = 0, seek = seek_start;
    float no_speech_prob = 0;
    sbuf_t text = {0};
    for (;;) {
        if (seek + delta_min >= seek_end) break;
        if ((rc = encode(w, seek, why, why_len)) != 0) break;
        if (seek > seek_start && seek + 500 >= seek_end) n_past_tok = 0;
        int best_id = 0;
        for (int it = 0; it < n_temps; ++it) {
            const float t_cur = temps[it];
            const int n_dec = t_cur > 0.0f ? W_BEST_OF : 1;
            for (int j = 0; j < n_dec; ++j) {
                wdec_t *d = &w->decs[j];
                d->seq.n_tokens = 0, d->seq.result_len = 0;
                d->seq.sum_logprobs_all = 0.0, d->seq.sum_logprobs = -INFINITY, d->seq.avg_logprobs = -INFINITY;
                d->seq.entropy = 0.0, d->seq.score = -INFINITY;
                d->seek_delta = 100 * W_CHUNK, d->failed = 0, d->completed = 0, d->has_ts = 0;
            }
            n_prompt = 0;
            if (t_cur < W_HISTORY_CUTOFF && max_prompt_ctx > 0 && n_past_tok > 0) {
                prompt[n_prompt++] = w->prev;
                const int take = max_prompt_ctx - 1 < n_past_tok ? max_prompt_ctx - 1 : n_past_tok;
                memcpy(prompt + n_prompt, past + n_past_tok - take, sizeof(int) * (size_t)take);
                n_prompt += take;
            }
            memcpy(prompt + n_prompt, prompt_init, sizeof(int) * (size_t)n_init);
            n_prompt += n_init;
            if (w->kv.n_dec < n_dec) {
                if ((rc = kv_make(w, W_PAD(hp->n_text_ctx, 256) * (n_dec > 1 ? n_dec + 2 : 1), why, why_len)) != 0) break;
                w->kv.n_dec = n_dec;
            }
            kv_clear(&w->kv);
            for (int i = 0; i < n_prompt; i++) bt[i] = prompt[i], bp[i] = i, bs[i] = 0, bw[i] = i == n_prompt - 1;
            if ((rc = decode(w, n_prompt, bt, bp, bs, bw, why, why_len)) != 0) break;
            {
                float *lp = w->decs[0].logprobs, *pr = w->decs[0].probs;
                logprobs_of(w->logits, w->n_vocab, lp);
                probs_of(w->logits, lp, w->n_vocab, pr);
                no_speech_prob = pr[w->nosp];
            }
            process_logits(w, &w->decs[0], w->logits, t_cur);
            for (int j = 1; j < n_dec; ++j) {
                kv_seq_cp(&w->kv, 0, j);
                memcpy(w->decs[j].probs, w->decs[0].probs, sizeof(float) * (size_t)w->n_vocab);
                memcpy(w->decs[j].logits, w->decs[0].logits, sizeof(float) * (size_t)w->n_vocab);
                memcpy(w->decs[j].logprobs, w->decs[0].logprobs, sizeof(float) * (size_t)w->n_vocab);
                w->decs[j].partial = w->decs[0].partial;
            }
            const int n_max = hp->n_text_ctx / 2 - 4;
            for (int i = 0; i < n_max && rc == 0; ++i) {
                for (int j = 0; j < n_dec; ++j) {
                    wdec_t *d = &w->decs[j];
                    if (d->completed || d->failed) continue;
                    const wtok_t tk = sample(w, d, t_cur < 1e-6f, cp);
                    d->seq.tokens[d->seq.n_tokens++] = tk;
                    d->seq.sum_logprobs_all += tk.plog;
                }
                for (int j = 0; j < n_dec; ++j) {
                    wdec_t *d = &w->decs[j];
                    if (d->completed || d->failed) continue;
                    const wtok_t *tk = &d->seq.tokens[d->seq.n_tokens - 1];
                    if (tk->id > w->beg) {
                        const int sd_new = 2 * (tk->id - w->beg);
                        if (d->has_ts && d->seek_delta > sd_new && d->seq.result_len < i) { d->failed = 1; continue; }
                        d->seek_delta = sd_new;
                        d->seq.result_len = i + 1;
                        d->has_ts = 1;
                    }
                    if (tk->id == w->eot || (d->has_ts && seek + d->seek_delta + delta_min >= seek_end)) {
                        if (d->seq.result_len == 0) {
                            if (seek + d->seek_delta + delta_min >= seek_end) d->seq.result_len = i + 1;
                            else { d->failed = 1; continue; }
                        }
                        d->completed = 1;
                        continue;
                    }
                    if (i == n_max - 1 && (d->seq.result_len == 0 || d->seek_delta < 100 * W_CHUNK / 2)) { d->failed = 1; continue; }
                }
                int all_done = 1;
                for (int j = 0; j < n_dec; ++j)
                    if (!w->decs[j].completed && !w->decs[j].failed) all_done = 0;
                if (all_done) break;
                int nb = 0;
                const int n_pos = n_prompt + i;
                for (int j = 0; j < n_dec; ++j) {
                    wdec_t *d = &w->decs[j];
                    if (d->failed || d->completed) continue;
                    d->i_batch = nb;
                    bt[nb] = d->seq.tokens[d->seq.n_tokens - 1].id, bp[nb] = n_pos, bs[nb] = j, bw[nb] = 1;
                    nb++;
                }
                if ((rc = decode(w, nb, bt, bp, bs, bw, why, why_len)) != 0) break;
                for (int j = 0; j < n_dec; ++j) {
                    wdec_t *d = &w->decs[j];
                    if (d->failed || d->completed) continue;
                    process_logits(w, d, w->logits + (size_t)d->i_batch * w->n_vocab, t_cur);
                }
            }
            if (rc) break;
            double best_score = -INFINITY;
            for (int j = 0; j < n_dec; ++j) {
                wdec_t *d = &w->decs[j];
                if (d->failed) continue;
                d->seq.n_tokens = d->seq.result_len;
                score(&d->seq);
                if (d->seq.result_len > 32 && d->seq.entropy < W_ENTROPY_THOLD) { d->failed = 1; continue; }
                if (best_score < d->seq.score) best_score = d->seq.score, best_id = j;
            }
            int success = 1;
            if (it != n_temps - 1) {
                const wdec_t *d = &w->decs[best_id];
                if (d->failed || (d->seq.avg_logprobs < W_LOGPROB_THOLD && no_speech_prob < W_NO_SPEECH_THOLD)) success = 0;
            }
            if (success) break;
        }
        if (rc) break;
        const wdec_t *bd = &w->decs[best_id];
        int seek_delta = bd->seek_delta;
        const wtok_t *tc = bd->seq.tokens;
        const int ntc = bd->seq.n_tokens, result_len = bd->seq.result_len;
        const int is_no_speech = no_speech_prob > W_NO_SPEECH_THOLD && bd->seq.avg_logprobs < W_LOGPROB_THOLD;
        {
            int keep = 0;
            if (n_prompt > 0 && prompt[0] == w->prev) {
                keep = n_prompt - 1 - n_init;
                memmove(past, prompt + 1, sizeof(int) * (size_t)keep);
            }
            n_past_tok = keep;
            if (!is_no_speech)
                for (int i = 0; i < result_len; ++i) past[n_past_tok++] = tc[i].id;
        }
        if (ntc > 0 && !is_no_speech) {
            int64_t t0 = seek + 2 * (tc[0].tid - w->beg);
            text.n = 0;
            if (text.s) text.s[0] = 0;
            for (int i = 0; i < ntc; i++) {
                if (tc[i].id < w->eot) sb_add(&text, w->tok[tc[i].id], (size_t)w->tok_len[tc[i].id]);
                if (tc[i].id > w->beg) {
                    int64_t t1 = seek + 2 * (tc[i].tid - w->beg);
                    if (t1 > audio_len) t1 = audio_len;
                    if (text.n) add_line(out, t0, t1, text.s, text.n, no_speech_prob);
                    text.n = 0;
                    if (text.s) text.s[0] = 0;
                    t0 = t1;
                    while (i + 1 < ntc && tc[i + 1].id > w->beg) {
                        i++;
                        t0 = seek + 2 * (tc[i].tid - w->beg);
                    }
                }
            }
            if (text.n) {
                int64_t t1 = seek + seek_delta;
                if (t1 > audio_len) t1 = audio_len;
                add_line(out, t0, t1, text.s, text.n, no_speech_prob);
            }
        }
        if (ntc > 1 && tc[ntc - 2].id < w->beg && tc[ntc - 1].id > w->beg)
            seek_delta = seek_end - seek < W_CHUNK * 100 ? seek_end - seek : W_CHUNK * 100;
        seek += seek_delta;
    }
    free(text.s), free(past), free(prompt), free(bt), free(bp), free(bs), free(bw), free(cp);
    if (getenv("AG_HEAR_TIMES"))
        fprintf(stderr, "AG_HEAR_TIMES whole %.1f ms: spectrum %.1f, encoder %.1f (%d), decoder %.1f (%d passes: its graph built and planned "
                        "%.1f, inputs %.1f, the card %.1f, logits back %.1f), rules %.1f\n", now_ms() - t_start, t_mel, t_enc, n_enc, t_dec,
                n_dec_passes, t_build, t_set, t_comp, t_get, t_rules);
    if (rc) ag_heard_free(out);
    return rc;
}

const ag_hear_family ag_hear_whisper = {"whisper", is_whisper, w_open, w_hear, w_card_bytes, w_close, NULL, 2 * AG_HEAR_RATE};
