#define _GNU_SOURCE
#include "known.h"
#include "video_internal.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/sound.h"

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

extern const ag_film_family ag_film_wan, ag_film_ltx;
static const ag_film_family *const FAMILIES[] = {&ag_film_wan, &ag_film_ltx, NULL};

static const ag_film_family *family_of(const char *path) {
    const void *was;
    if (ag_known("films", path, &was)) return was;
    for (size_t i = 0; path && FAMILIES[i]; i++)
        if (FAMILIES[i]->is_its(path)) return ag_keep("films", path, FAMILIES[i]);
    return ag_keep("films", path, NULL);
}

const char *ag_film_family_of(const char *path) {
    const ag_film_family *f = family_of(path);
    return f ? f->name : NULL;
}

size_t ag_film_ram_most(const char *path) {
    const ag_film_family *f = family_of(path);
    return f ? f->ram_most : 0;
}

const char *const *ag_film_companions(const char *family) {
    for (size_t i = 0; family && FAMILIES[i]; i++)
        if (!strcmp(FAMILIES[i]->name, family)) return FAMILIES[i]->companions;
    return NULL;
}

struct ag_filmer {
    const ag_film_family *fam;
    void *m;
};

ag_filmer *ag_filmer_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    const ag_film_family *fam = family_of(path);
    if (!fam) { say(why, why_len, "%s is not a video model AIGearbox reads", path); return NULL; }
    void *m = fam->open(path, companions, card, why, why_len);
    if (!m) return NULL;
    ag_filmer *v = calloc(1, sizeof(*v));
    v->fam = fam, v->m = m;
    return v;
}

void ag_filmer_close(ag_filmer *v) {
    if (!v) return;
    v->fam->close(v->m);
    free(v);
}

size_t ag_filmer_card_bytes(const ag_filmer *v) { return v->fam->card_bytes(v->m); }
const char *ag_filmer_family(const ag_filmer *v) { return v->fam->name; }

static int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static void shaped(const ag_film_family *f, const ag_film_picture *p, int *w, int *h) {
    const double area = (double)f->width * f->height, most = 1280.0 * 1280.0 / area;
    double ratio = (double)p->w / p->h;
    ratio = ratio > most ? most : ratio < 1 / most ? 1 / most : ratio;
    const double ow = sqrt(area * ratio), oh = area / ow;
    const int w1 = (int)floor(ow / 32) * 32, h1 = (int)floor(area / w1 / 32) * 32, h2 = (int)floor(oh / 32) * 32, w2 = (int)floor(area / h2 / 32) * 32;
    const double r1 = (double)w1 / h1, r2 = (double)w2 / h2, off1 = ratio > r1 ? ratio / r1 : r1 / ratio, off2 = ratio > r2 ? ratio / r2 : r2 / ratio;
    *w = off1 < off2 ? w1 : w2, *h = off1 < off2 ? h1 : h2;
}

void ag_film_own_size(const char *path, int *w, int *h) {
    const ag_film_family *f = family_of(path);
    *w = f ? f->width : 0, *h = f ? f->height : 0;
}

static void whole(const ag_film_family *f, ag_film_ask *a) {
    if (a->width <= 0 && a->height <= 0 && a->pics && a->n_pics > 0 && a->pics[0].w > 0 && a->pics[0].h > 0) shaped(f, &a->pics[0], &a->width, &a->height);
    a->width = clamp((a->width > 0 ? a->width : f->width) / 32 * 32, 64, 1280);
    a->height = clamp((a->height > 0 ? a->height : f->height) / 32 * 32, 64, 1280);
    a->frames = (a->frames > 0 ? a->frames - 1 : 120) / 8 * 8 + 1;
    if (a->frames < 9) a->frames = 9;
    a->fps = a->fps > 0 ? clamp(a->fps, 1, 120) : 24;
    if (!a->seed) a->seed = 42;
}

static int pictures_fit(ag_film_ask *a, char *why, size_t why_len) {
    if (!a->pics || a->n_pics < 1) { a->pics = NULL, a->n_pics = 0; return 1; }
    if (a->n_pics > AG_FILM_PICTURES) { say(why, why_len, "a clip passes through %d pictures at the most, %d were given", AG_FILM_PICTURES, a->n_pics); return 0; }
    for (int i = 0; i < a->n_pics; i++) {
        const ag_film_picture *p = &a->pics[i];
        if (!p->rgb || p->w < 1 || p->h < 1 || p->w > 8192 || p->h > 8192) {
            say(why, why_len, "the picture %d of the clip is %dx%d; a picture of 1 to 8192 pixels a side is taken", i + 1, p->w, p->h);
            return 0;
        }
        if (p->frame < 0 || p->frame >= a->frames || (i && p->frame <= a->pics[i - 1].frame)) {
            say(why, why_len, "the pictures of a clip stand one after another within it: picture %d is at %.1f seconds of %.1f", i + 1,
                (double)p->frame / a->fps, (double)(a->frames - 1) / a->fps);
            return 0;
        }
    }
    return 1;
}

int ag_film(ag_filmer *v, const char *prompt, const ag_film_ask *ask, ag_filmed *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    if (!prompt || !*prompt) { say(why, why_len, "there is nothing to film: the description is empty"); return -1; }
    ag_film_ask a = {0};
    if (ask) a = *ask;
    whole(v->fam, &a);
    if (!pictures_fit(&a, why, why_len)) return -1;
    const double bytes = (double)a.frames * a.width * a.height * 3;
    if (bytes > 4.0 * (1u << 30)) {
        say(why, why_len, "a clip of %d pictures at %dx%d is longer than this engine makes at that size (%d pictures at most)", a.frames, a.width,
            a.height, (int)(4.0 * (1u << 30) / ((double)a.width * a.height * 3) - 1) / 8 * 8 + 1);
        return -1;
    }
    return v->fam->film(v->m, prompt, &a, NULL, a.ctx, 1, out, why, why_len);
}

typedef struct {
    ag_ffmpeg_stream *ff;
    const char *const *in_args;
    int failed;
    size_t per;
    char why[512];
    void (*step)(void *ctx, int done, int of);
    void *step_ctx;
} mp4_t;

static const char *const MP4_ARGS[] = {"-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
                                       "-f", "mp4", NULL};

static void mp4_step(void *ctx, int done, int of) {
    mp4_t *m = ctx;
    if (m->step) m->step(m->step_ctx, done, of);
}

static void mp4_pictures(void *ctx, const unsigned char *rgb, int n) {
    mp4_t *m = ctx;
    if (!rgb) {
        unsigned char *o = NULL;
        size_t ol = 0;
        char err[64];
        if (m->ff) ag_ffmpeg_close(m->ff, &o, &ol, err, sizeof(err), NULL, 0), free(o);
        int missing = 0;
        m->ff = ag_ffmpeg_open(m->in_args, MP4_ARGS, "mp4", &missing, m->why, sizeof(m->why));
        if (!m->ff) m->failed = 1;
        return;
    }
    if (m->failed || !m->ff) return;
    if (ag_ffmpeg_write(m->ff, rgb, (size_t)n * m->per) != 0) {
        m->failed = 1;
        snprintf(m->why, sizeof(m->why), "ffmpeg stopped taking the clip's pictures");
    }
}

unsigned char *ag_film_mp4(ag_filmer *v, const char *prompt, const ag_film_ask *ask, size_t *len, ag_filmed *raw, char *why, size_t why_len) {
    *len = 0;
    if (raw) memset(raw, 0, sizeof(*raw));
    if (!prompt || !*prompt) { say(why, why_len, "there is nothing to film: the description is empty"); return NULL; }
    ag_film_ask a = {0};
    if (ask) a = *ask;
    whole(v->fam, &a);
    if (!pictures_fit(&a, why, why_len)) return NULL;
    if (a.frames > 300 * a.fps + 1 || (raw && (double)a.frames * a.width * a.height * 3 > 4.0 * (1u << 30))) {
        say(why, why_len, "a clip of %d pictures at %dx%d is longer than this engine makes (5 minutes at most)", a.frames, a.width, a.height);
        return NULL;
    }
    char size[32], rate[16];
    snprintf(size, sizeof(size), "%dx%d", a.width, a.height);
    snprintf(rate, sizeof(rate), "%d", a.fps);
    const char *const in_args[] = {"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", rate, NULL};
    mp4_t m = {0};
    m.in_args = in_args, m.step = a.step, m.step_ctx = a.ctx, m.per = (size_t)a.width * a.height * 3;
    int missing = 0;
    m.ff = ag_ffmpeg_open(in_args, MP4_ARGS, "mp4", &missing, why, why_len);
    if (!m.ff) return NULL;
    a.step = mp4_step, a.ctx = &m;
    ag_filmed out = {0};
    const int rc = v->fam->film(v->m, prompt, &a, mp4_pictures, &m, raw != NULL, &out, why, why_len);
    unsigned char *mp4 = NULL;
    char err[600];
    if (rc != 0 || m.failed) {
        if (m.ff) ag_ffmpeg_close(m.ff, &mp4, len, err, sizeof(err), NULL, 0), free(mp4);
        if (m.failed && rc == 0) say(why, why_len, "%s", m.why);
        ag_filmed_free(&out);
        *len = 0;
        return NULL;
    }
    if (ag_ffmpeg_close(m.ff, &mp4, len, err, sizeof(err), why, why_len) != 0) {
        if (missing || strstr(why, "not on this machine")) say(why, why_len, "writing the clip needs ffmpeg, which is not on this machine");
        ag_filmed_free(&out);
        return NULL;
    }
    if (raw) *raw = out;
    else ag_filmed_free(&out);
    return mp4;
}

void ag_filmed_free(ag_filmed *f) {
    if (!f) return;
    free(f->rgb);
    memset(f, 0, sizeof(*f));
}
