#define _GNU_SOURCE
#include <dirent.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "jinja.h"
#include "speak_internal.h"
#include "speak_torch.h"
#include "torch_module.h"

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static uint32_t u32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t u16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint64_t u64(const unsigned char *p) { return (uint64_t)u32(p) | (uint64_t)u32(p + 4) << 32; }

static unsigned char *zip_entry(FILE *f, const char *tail, size_t cap, size_t *len) {
    if (fseeko(f, 0, SEEK_END) != 0) return NULL;
    const off_t size = ftello(f);
    const off_t back = size < 65557 ? size : 65557;
    unsigned char *t = malloc((size_t)back);
    if (!t || fseeko(f, size - back, SEEK_SET) != 0 || fread(t, 1, (size_t)back, f) != (size_t)back) { free(t); return NULL; }
    off_t eocd = -1;
    for (off_t i = back - 22; i >= 0; i--)
        if (u32(t + i) == 0x06054b50) { eocd = i; break; }
    if (eocd < 0) { free(t); return NULL; }
    uint64_t cd_off = u32(t + eocd + 16), cd_size = u32(t + eocd + 12);
    if ((cd_off == 0xFFFFFFFFu || cd_size == 0xFFFFFFFFu) && eocd >= 20 && u32(t + eocd - 20) == 0x07064b50) {
        unsigned char z[56];
        const uint64_t z_off = u64(t + eocd - 20 + 8);
        if (fseeko(f, (off_t)z_off, SEEK_SET) != 0 || fread(z, 1, 56, f) != 56 || u32(z) != 0x06064b50) { free(t); return NULL; }
        cd_size = u64(z + 40), cd_off = u64(z + 48);
    }
    free(t);
    if (cd_size > (64u << 20)) return NULL;
    unsigned char *cd = malloc(cd_size ? cd_size : 1);
    if (!cd || fseeko(f, (off_t)cd_off, SEEK_SET) != 0 || fread(cd, 1, cd_size, f) != cd_size) { free(cd); return NULL; }
    unsigned char *out = NULL;
    const size_t tl = strlen(tail);
    for (uint64_t p = 0; p + 46 <= cd_size && u32(cd + p) == 0x02014b50;) {
        const uint16_t nl = u16(cd + p + 28), el = u16(cd + p + 30), cl = u16(cd + p + 32);
        if (p + 46 + nl > cd_size) break;
        const char *name = (const char *)cd + p + 46;
        if (nl >= tl && !memcmp(name + nl - tl, tail, tl) && u16(cd + p + 10) == 0) {
            uint64_t n = u32(cd + p + 24), lo = u32(cd + p + 42);
            for (uint64_t e = p + 46 + nl; e + 4 <= p + 46 + nl + el && e + 4 <= cd_size;) {
                const uint16_t id = u16(cd + e), sz = u16(cd + e + 2);
                if (id == 1) {
                    const unsigned char *x = cd + e + 4;
                    if (n == 0xFFFFFFFFu) n = u64(x), x += 8;
                    if (u32(cd + p + 20) == 0xFFFFFFFFu) x += 8;
                    if (lo == 0xFFFFFFFFu) lo = u64(x);
                }
                e += 4 + (uint64_t)sz;
            }
            unsigned char lh[30];
            if (n <= cap && fseeko(f, (off_t)lo, SEEK_SET) == 0 && fread(lh, 1, 30, f) == 30 && u32(lh) == 0x04034b50 &&
                fseeko(f, (off_t)(lo + 30 + u16(lh + 26) + u16(lh + 28)), SEEK_SET) == 0 && (out = malloc(n ? n : 1)) &&
                fread(out, 1, n, f) == n)
                *len = n;
            else
                free(out), out = NULL;
            break;
        }
        p += 46 + (uint64_t)nl + el + cl;
    }
    free(cd);
    return out;
}

static int is_kokoro(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    unsigned char h[4];
    int its = fread(h, 1, 4, f) == 4 && h[0] == 'P' && h[1] == 'K';
    size_t n = 0;
    unsigned char *pkl = its ? zip_entry(f, "/data.pkl", 16u << 20, &n) : NULL;
    fclose(f);
    its = pkl && memmem(pkl, n, "bert_encoder", 12) && memmem(pkl, n, "text_encoder", 12) && memmem(pkl, n, "predictor", 9) &&
          memmem(pkl, n, "generator.conv_post", 19);
    free(pkl);
    return its;
}

static const agt_api *api(char *home, size_t home_len, char *why, size_t why_len) {
    const agt_api_get_fn get = (agt_api_get_fn)ag_torch_symbol(AGT_API_SYMBOL, home, home_len, why, why_len);
    const agt_api *got = get ? get() : NULL;
    if (get && (!got || got->version != AGT_API_VERSION)) { say(why, why_len, "the engine's PyTorch module is not this engine's"); return NULL; }
    return got;
}

typedef struct {
    const agt_api *api;
    agt_kokoro *k;
    char dir[1024];
    uint32_t vocab_cp[256];
    int vocab_id[256], n_vocab;
} kokoro_t;

static void k_close(void *p) {
    kokoro_t *k = p;
    if (!k) return;
    if (k->k) k->api->kokoro_close(k->k);
    free(k);
}

static uint32_t cp_of(const unsigned char *u, int *len) {
    uint32_t ch = u[0];
    int n = ch < 0x80 ? 1 : ch >= 0xF0 ? 4 : ch >= 0xE0 ? 3 : 2;
    for (int i = 1; i < n; i++)
        if (!u[i]) { n = i; break; }
    if (n == 4) ch = (uint32_t)(u[0] & 7) << 18 | (uint32_t)(u[1] & 63) << 12 | (uint32_t)(u[2] & 63) << 6 | (u[3] & 63);
    else if (n == 3) ch = (uint32_t)(u[0] & 15) << 12 | (uint32_t)(u[1] & 63) << 6 | (u[2] & 63);
    else if (n == 2) ch = (uint32_t)(u[0] & 31) << 6 | (u[1] & 63);
    *len = n;
    return ch;
}

static void *k_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    kokoro_t *k = calloc(1, sizeof(*k));
    snprintf(k->dir, sizeof(k->dir), "%s", companions ? companions : "");
    {
        char cp[1100];
        snprintf(cp, sizeof(cp), "%s/config.json", k->dir);
        FILE *f = fopen(cp, "rb");
        if (!f) { say(why, why_len, "Kokoro's config.json is not beside it (%s)", cp); goto fail; }
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *s = malloc((size_t)n + 1);
        const size_t got = fread(s, 1, (size_t)n, f);
        fclose(f);
        jarena *a = jarena_new();
        jv *c = jv_from_json(a, s, got, why, why_len);
        free(s);
        const jv *v = c ? jv_get(c, "vocab") : NULL;
        for (size_t i = 0; v && v->t == J_MAP && i < v->u.m.n && k->n_vocab < 256; i++) {
            const jv *key = v->u.m.k[i], *val = v->u.m.v[i];
            if (key->t != J_STR || val->t != J_INT) continue;
            int l;
            k->vocab_cp[k->n_vocab] = cp_of((const unsigned char *)key->u.s.s, &l), k->vocab_id[k->n_vocab] = (int)val->u.i, k->n_vocab++;
        }
        jarena_free(a);
        if (k->n_vocab == 0) { say(why, why_len, "Kokoro's config.json has no vocab"); goto fail; }
    }
    char home[1024], code[1200];
    k->api = api(home, sizeof(home), why, why_len);
    if (!k->api) goto fail;
    snprintf(code, sizeof(code), "%s/pytorch/kokoro", home);
    ag_torch_ram_ask();
    k->k = k->api->kokoro_open(code, path, card, why, why_len);
    ag_torch_ram_took();
    if (!k->k) goto fail;
    return k;
fail:
    k_close(k);
    return NULL;
}

static size_t k_card_bytes(const void *p) { const kokoro_t *k = p; return k->api->kokoro_card_bytes(k->k); }

static char *k_voices_in(const char *path, const char *companions) {
    (void)path;
    char d[1100];
    snprintf(d, sizeof(d), "%s/voices", companions ? companions : "");
    DIR *dir = opendir(d);
    size_t cap = 1024, n = 0;
    char *out = malloc(cap);
    out[0] = 0;
    char *names[256];
    int nn = 0;
    for (struct dirent *e; dir && (e = readdir(dir)) && nn < 256;) {
        const size_t l = strlen(e->d_name);
        if (l > 3 && !strcmp(e->d_name + l - 3, ".pt")) names[nn++] = strndup(e->d_name, l - 3);
    }
    if (dir) closedir(dir);
    for (int i = 1; i < nn; i++)
        for (int j = i; j > 0 && strcmp(names[j - 1], names[j]) > 0; j--) { char *t = names[j]; names[j] = names[j - 1]; names[j - 1] = t; }
    for (int i = 0; i < nn; i++) {
        const size_t l = strlen(names[i]);
        if (n + l + 2 > cap) cap = (n + l + 2) * 2, out = realloc(out, cap);
        n += (size_t)snprintf(out + n, cap - n, "%s%s", n ? "," : "", names[i]);
        free(names[i]);
    }
    return out;
}

static char *k_voices(const void *p) { return k_voices_in(NULL, ((const kokoro_t *)p)->dir); }

static const char *k_voice_language(const void *p, const char *voice) {
    (void)p;
    switch (voice && *voice ? voice[0] : 'a') {
    case 'a': return "en-us";
    case 'b': return "en-gb";
    case 'e': return "es";
    case 'f': return "fr-fr";
    case 'h': return "hi";
    case 'i': return "it";
    case 'j': return "ja";
    case 'p': return "pt-br";
    case 'z': return "zh";
    default: return NULL;
    }
}

static int k_speak(void *p, const char *sounds, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    kokoro_t *k = p;
    char voice[64], vf[1200];
    snprintf(voice, sizeof(voice), "%s", ask->voice[0] ? ask->voice : "af_heart");
    snprintf(vf, sizeof(vf), "%s/voices/%s.pt", k->dir, voice);
    if (strchr(voice, '/') || access(vf, R_OK) != 0) { say(why, why_len, "Kokoro has no voice called %s", voice); return -1; }
    const size_t sl = strlen(sounds);
    int64_t *ids = malloc(sizeof(int64_t) * (sl + 3));
    int n = 0, count = 0;
    ids[n++] = 0;
    for (const unsigned char *u = (const unsigned char *)sounds; *u;) {
        int len;
        const uint32_t ch = cp_of(u, &len);
        u += len, count++;
        for (int v = 0; v < k->n_vocab; v++)
            if (k->vocab_cp[v] == ch) { ids[n++] = k->vocab_id[v]; break; }
    }
    ids[n++] = 0;
    if (n - 2 < 1) { free(ids); say(why, why_len, "there is nothing Kokoro can say in that"); return -1; }
    if (n > 512) { free(ids); say(why, why_len, "that is %d sounds; Kokoro says 510 at a time", n - 2); return -1; }
    double ms[3];
    const int timed = getenv("AG_SPEAK_TIMES") != NULL;
    const int rc = k->api->kokoro_say(k->k, ids, n, vf, count - 1, ask->speed > 0 ? ask->speed : 1.0f, ask->no_noise ? 0.0f : 1.0f,
                                      ask->seed, &out->pcm, &out->n, timed ? ms : NULL, why, why_len);
    free(ids);
    if (rc != 0) return -1;
    out->rate = 24000;
    ag_speak_dump(ask->dump, "audio", out->pcm, (size_t)out->n);
    if (timed)
        fprintf(stderr, "AG_SPEAK_TIMES %.1f ms: the sounds' half %.1f, each sound held for its frames %.1f, the frames' half %.1f (%d sounds, "
                        "%.2f s)\n", ms[0] + ms[1] + ms[2], ms[0], ms[1], ms[2], n - 2, out->n / 24000.0);
    return 0;
}

const ag_speak_family ag_speak_kokoro = {"kokoro", is_kokoro, k_open, k_speak, NULL, k_voices, k_voices_in, k_voice_language, k_card_bytes, k_close, NULL, NULL, NULL, NULL, NULL,
                                        "American English only (its a… voices; our phonemizer says that language alone)", "en", NULL, NULL, NULL};
