#define _GNU_SOURCE
#include "known.h"
#include "picture_internal.h"
#include "aigearbox/sound.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

extern const ag_paint_family ag_paint_z_image, ag_paint_flux2, ag_paint_dreamshaper;
static const ag_paint_family *const FAMILIES[] = {&ag_paint_z_image, &ag_paint_flux2, &ag_paint_dreamshaper, NULL};

static const ag_paint_family *family_of(const char *path) {
    const void *was;
    if (ag_known("paints", path, &was)) return was;
    for (size_t i = 0; path && FAMILIES[i]; i++)
        if (FAMILIES[i]->is_its(path)) return ag_keep("paints", path, FAMILIES[i]);
    return ag_keep("paints", path, NULL);
}

const char *ag_paint_family_of(const char *path) {
    const ag_paint_family *f = family_of(path);
    return f ? f->name : NULL;
}

const char *const *ag_paint_companions(const char *family) {
    for (size_t i = 0; family && FAMILIES[i]; i++)
        if (!strcmp(FAMILIES[i]->name, family)) return FAMILIES[i]->companions;
    return NULL;
}

int ag_paint_takes(const char *family) {
    for (size_t i = 0; family && FAMILIES[i]; i++)
        if (!strcmp(FAMILIES[i]->name, family)) return FAMILIES[i]->pictures;
    return 0;
}

static double sinc_(double x) { return x == 0.0 ? 1.0 : sin(x * M_PI) / (x * M_PI); }
static double lanczos3(double x) { return -3.0 <= x && x < 3.0 ? sinc_(x) * sinc_(x / 3) : 0.0; }

typedef struct { int *from, *n, *k, width; } weights_t;
static int weights_make(int in, int out, weights_t *w) {
    const double scale = (double)in / out, fs = scale < 1.0 ? 1.0 : scale, support = 3.0 * fs;
    w->width = (int)ceil(support) * 2 + 1;
    w->from = malloc(sizeof(int) * (size_t)out), w->n = malloc(sizeof(int) * (size_t)out), w->k = calloc((size_t)out * w->width, sizeof(int));
    double *one = malloc(sizeof(double) * (size_t)w->width);
    if (!w->from || !w->n || !w->k || !one) { free(one); return -1; }
    for (int i = 0; i < out; i++) {
        const double center = (i + 0.5) * scale, ss = 1.0 / fs;
        int a = (int)(center - support + 0.5), b = (int)(center + support + 0.5);
        if (a < 0) a = 0;
        if (b > in) b = in;
        double sum = 0;
        for (int x = 0; x < b - a; x++) one[x] = lanczos3((x + a - center + 0.5) * ss), sum += one[x];
        for (int x = 0; x < b - a; x++) {
            const double v = (sum != 0.0 ? one[x] / sum : one[x]) * (1 << 22);
            w->k[(size_t)i * w->width + x] = (int)(v < 0 ? -0.5 + v : 0.5 + v);
        }
        w->from[i] = a, w->n[i] = b - a;
    }
    free(one);
    return 0;
}
static void weights_free(weights_t *w) { free(w->from), free(w->n), free(w->k); }

static void resample(const unsigned char *in, unsigned char *to, const weights_t *w, int out, int lines, size_t in_step, size_t in_next, size_t to_step, size_t to_next) {
    for (int l = 0; l < lines; l++)
        for (int i = 0; i < out; i++) {
            const int *k = w->k + (size_t)i * w->width;
            const unsigned char *s = in + (size_t)l * in_next + (size_t)w->from[i] * in_step;
            int v[3] = {1 << 21, 1 << 21, 1 << 21};
            for (int x = 0; x < w->n[i]; x++, s += in_step) v[0] += s[0] * k[x], v[1] += s[1] * k[x], v[2] += s[2] * k[x];
            unsigned char *d = to + (size_t)l * to_next + (size_t)i * to_step;
            for (int c = 0; c < 3; c++) { const int p = v[c] >> 22; d[c] = (unsigned char)(p < 0 ? 0 : p > 255 ? 255 : p); }
        }
}

unsigned char *ag_picture_lanczos(const unsigned char *rgb, int w, int h, int nw, int nh) {
    weights_t across = {0}, down = {0};
    unsigned char *mid = malloc((size_t)nw * h * 3), *out = malloc((size_t)nw * nh * 3);
    const int ok = mid && out && weights_make(w, nw, &across) == 0 && weights_make(h, nh, &down) == 0;
    if (ok) {
        if (nw != w) resample(rgb, mid, &across, nw, h, 3, (size_t)w * 3, 3, (size_t)nw * 3);
        else memcpy(mid, rgb, (size_t)w * h * 3);
        if (nh != h) resample(mid, out, &down, nh, nw, (size_t)nw * 3, 3, (size_t)nw * 3, 3);
        else memcpy(out, mid, (size_t)nw * h * 3);
    }
    weights_free(&across), weights_free(&down);
    free(mid);
    if (!ok) { free(out); return NULL; }
    return out;
}

struct ag_painter {
    const ag_paint_family *fam;
    void *m;
};

ag_painter *ag_painter_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    const ag_paint_family *fam = family_of(path);
    if (!fam) { say(why, why_len, "%s is not a picture model AIGearbox reads", path); return NULL; }
    char beside[4096];
    if (!companions || !*companions) {
        const char *slash = strrchr(path, '/');
        snprintf(beside, sizeof(beside), "%.*s", slash ? (int)(slash - path) : 1, slash ? path : ".");
        if (slash == path) snprintf(beside, sizeof(beside), "/");
        companions = beside;
    }
    void *m = fam->open(path, companions, card, why, why_len);
    if (!m) return NULL;
    ag_painter *p = calloc(1, sizeof(*p));
    p->fam = fam, p->m = m;
    return p;
}

void ag_painter_close(ag_painter *p) {
    if (!p) return;
    p->fam->close(p->m);
    free(p);
}

size_t ag_painter_card_bytes(const ag_painter *p) { return p->fam->card_bytes(p->m); }
const char *ag_painter_family(const ag_painter *p) { return p->fam->name; }

int ag_paint(ag_painter *p, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ag_paint_ask plain = {0};
    if (!ask) ask = &plain;
    if (!prompt || !*prompt) { say(why, why_len, "there is nothing to paint: the prompt is empty"); return -1; }
    if (ask->n_pics > p->fam->pictures) {
        if (!p->fam->pictures) say(why, why_len, "this model paints from words alone, it takes no picture of yours; FLUX.2 klein does");
        else if (p->fam->pictures == 1) say(why, why_len, "this model repaints one picture of yours and combines none; FLUX.2 klein combines up to %d", AG_PAINT_PICTURES);
        else say(why, why_len, "a picture is made from %d of yours at the most, %d were given", p->fam->pictures, ask->n_pics);
        return -1;
    }
    return p->fam->paint(p->m, prompt, ask, out, why, why_len);
}

void ag_painted_free(ag_painted *p) {
    if (!p) return;
    free(p->rgb);
    memset(p, 0, sizeof(*p));
}

static uint32_t crc_table[256];
static void crc_make(void) {
    for (uint32_t n = 0; n < 256; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[n] = c;
    }
}
static uint32_t crc(uint32_t c, const unsigned char *b, size_t n) {
    for (size_t i = 0; i < n; i++) c = crc_table[(c ^ b[i]) & 0xFF] ^ (c >> 8);
    return c;
}
static void be32(unsigned char *p, uint32_t v) { p[0] = (unsigned char)(v >> 24), p[1] = (unsigned char)(v >> 16), p[2] = (unsigned char)(v >> 8), p[3] = (unsigned char)v; }

static unsigned char *chunk(unsigned char *o, const char *type, const unsigned char *data, size_t n) {
    be32(o, (uint32_t)n);
    memcpy(o + 4, type, 4);
    if (n) memcpy(o + 8, data, n);
    be32(o + 8 + n, crc(crc(0xFFFFFFFFu, o + 4, 4), data, n) ^ 0xFFFFFFFFu);
    return o + 12 + n;
}

static unsigned char *png_stored(const ag_painted *p, size_t *len) {
    static int crc_ready;
    if (!crc_ready) crc_make(), crc_ready = 1;
    const size_t row = (size_t)p->width * 3 + 1, raw = row * (size_t)p->height;
    const size_t blocks = (raw + 65534) / 65535, z = 2 + raw + blocks * 5 + 4;
    unsigned char *zb = malloc(z), *o = malloc(8 + 25 + 12 + z + 12);
    if (!zb || !o) { free(zb), free(o); return NULL; }
    unsigned char *q = zb;
    *q++ = 0x78, *q++ = 0x01;
    uint32_t a = 1, b = 0;
    size_t left = raw, y = 0, x = 0;
    while (left) {
        const size_t n = left > 65535 ? 65535 : left;
        *q++ = left == n ? 1 : 0;
        *q++ = (unsigned char)n, *q++ = (unsigned char)(n >> 8), *q++ = (unsigned char)~n, *q++ = (unsigned char)(~n >> 8);
        for (size_t i = 0; i < n; i++) {
            const unsigned char c = x == 0 ? 0 : p->rgb[y * (size_t)p->width * 3 + x - 1];
            *q++ = c;
            a = (a + c) % 65521, b = (b + a) % 65521;
            if (++x == row) x = 0, y++;
        }
        left -= n;
    }
    be32(q, b << 16 | a), q += 4;
    memcpy(o, "\x89PNG\r\n\x1a\n", 8);
    unsigned char ihdr[13];
    be32(ihdr, (uint32_t)p->width), be32(ihdr + 4, (uint32_t)p->height);
    ihdr[8] = 8, ihdr[9] = 2, ihdr[10] = 0, ihdr[11] = 0, ihdr[12] = 0;
    unsigned char *e = chunk(o + 8, "IHDR", ihdr, 13);
    e = chunk(e, "IDAT", zb, (size_t)(q - zb));
    e = chunk(e, "IEND", NULL, 0);
    free(zb);
    *len = (size_t)(e - o);
    return o;
}

unsigned char *ag_painted_png(const ag_painted *p, size_t *len, char *why, size_t why_len) {
    *len = 0;
    char head[64];
    const int hn = snprintf(head, sizeof(head), "P6\n%d %d\n255\n", p->width, p->height);
    const size_t px = (size_t)p->width * p->height * 3;
    unsigned char *ppm = malloc((size_t)hn + px);
    if (!ppm) { say(why, why_len, "no memory for the picture"); return NULL; }
    memcpy(ppm, head, (size_t)hn), memcpy(ppm + hn, p->rgb, px);
    static const char *const args[] = {"-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "-", NULL};
    unsigned char *out = NULL;
    char err[512];
    const int rc = ag_ffmpeg_run(ppm, (size_t)hn + px, args, &out, len, err, sizeof(err), why, why_len);
    free(ppm);
    if (rc == 0) return out;
    if (rc < 0) { say(why, why_len, "ffmpeg could not write the PNG: %s", err); return NULL; }
    unsigned char *own = png_stored(p, len);
    if (!own) say(why, why_len, "no memory for the PNG");
    return own;
}

void ag_paint_dump(const char *dir, const char *name, const float *x, const int64_t *shape, int n_dims) {
    if (!dir || !*dir) return;
    char path[1024], dict[256];
    snprintf(path, sizeof(path), "%s/%s.npy", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    int k = snprintf(dict, sizeof(dict), "{'descr': '<f4', 'fortran_order': False, 'shape': (");
    size_t n = 1;
    for (int i = 0; i < n_dims; i++) {
        k += snprintf(dict + k, sizeof(dict) - (size_t)k, "%lld%s", (long long)shape[i], n_dims == 1 ? "," : i + 1 < n_dims ? ", " : "");
        n *= (size_t)shape[i];
    }
    k += snprintf(dict + k, sizeof(dict) - (size_t)k, "), }");
    const int total = 10 + k + 1, pad = (64 - total % 64) % 64;
    const uint16_t hl = (uint16_t)(k + pad + 1);
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(dict, 1, (size_t)k, f);
    for (int i = 0; i < pad; i++) fputc(' ', f);
    fputc('\n', f);
    fwrite(x, sizeof(float), n, f);
    fclose(f);
}
