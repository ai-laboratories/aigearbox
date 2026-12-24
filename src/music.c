#define _GNU_SOURCE
#include "known.h"
#include "music_internal.h"
#include "gguf.h"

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

extern const ag_compose_family ag_compose_acestep, ag_compose_stableaudio;
static const ag_compose_family *const FAMILIES[] = {&ag_compose_acestep, &ag_compose_stableaudio, NULL};

static const ag_compose_family *family_of(const char *path) {
    const void *was;
    if (ag_known("composes", path, &was)) return was;
    for (size_t i = 0; path && FAMILIES[i]; i++)
        if (FAMILIES[i]->is_its(path)) return ag_keep("composes", path, FAMILIES[i]);
    return ag_keep("composes", path, NULL);
}

const char *ag_compose_family_of(const char *path) {
    const ag_compose_family *f = family_of(path);
    return f ? f->name : NULL;
}

const char *ag_compose_ways(const char *path) {
    const char *f = ag_compose_family_of(path);
    if (!f) return NULL;
    if (strcmp(f, "acestep")) return "continue rework";
    const void *was;
    if (ag_known("ways", path, &was)) return was;
    struct gguf_init_params ip = {true, NULL};
    struct gguf_context *g = gguf_init_from_file(path, ip);
    int turbo = 1;
    if (g) {
        const int64_t k = gguf_find_key(g, "acestep.is_turbo");
        turbo = k >= 0 && gguf_get_val_bool(g, k);
        gguf_free(g);
    }
    return ag_keep("ways", path, turbo ? "continue rework redo" : "continue rework redo add pull_out");
}

int ag_compose_piece_rate(const char *family) {
    return family && !strcmp(family, "acestep") ? 48000 : 44100;
}

const char *const *ag_compose_companions(const char *family) {
    for (size_t i = 0; family && FAMILIES[i]; i++)
        if (!strcmp(FAMILIES[i]->name, family)) return FAMILIES[i]->companions;
    return NULL;
}

struct ag_composer {
    const ag_compose_family *fam;
    void *m;
};

ag_composer *ag_composer_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    const ag_compose_family *fam = family_of(path);
    if (!fam) { say(why, why_len, "%s is not a music model AIGearbox reads", path); return NULL; }
    void *m = fam->open(path, companions, card, why, why_len);
    if (!m) return NULL;
    ag_composer *c = calloc(1, sizeof(*c));
    c->fam = fam, c->m = m;
    return c;
}

void ag_composer_close(ag_composer *c) {
    if (!c) return;
    c->fam->close(c->m);
    free(c);
}

size_t ag_composer_card_bytes(const ag_composer *c) { return c->fam->card_bytes(c->m); }
const char *ag_composer_family(const ag_composer *c) { return c->fam->name; }

int ag_compose(ag_composer *c, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ag_compose_ask plain = {.seed = 42};
    if (!ask) ask = &plain;
    if (!caption || !*caption) { say(why, why_len, "there is nothing to compose: the description is empty"); return -1; }
    return c->fam->compose(c->m, caption, ask, out, why, why_len);
}

void ag_composed_free(ag_composed *t) {
    if (!t) return;
    free(t->pcm);
    memset(t, 0, sizeof(*t));
}

static void put16(unsigned char **p, unsigned v) { (*p)[0] = v & 0xff, (*p)[1] = (v >> 8) & 0xff, *p += 2; }
static void put32(unsigned char **p, unsigned v) { (*p)[0] = v & 0xff, (*p)[1] = (v >> 8) & 0xff, (*p)[2] = (v >> 16) & 0xff, (*p)[3] = v >> 24, *p += 4; }

unsigned char *ag_composed_wav(const ag_composed *t, size_t *len) {
    const unsigned data = (unsigned)t->n * 2u * 2u;
    unsigned char *w = malloc(44 + (size_t)data), *p = w;
    if (!w) return NULL;
    memcpy(p, "RIFF", 4), p += 4, put32(&p, 36 + data), memcpy(p, "WAVE", 4), p += 4;
    memcpy(p, "fmt ", 4), p += 4, put32(&p, 16), put16(&p, 1), put16(&p, 2), put32(&p, (unsigned)t->rate);
    put32(&p, (unsigned)t->rate * 4u), put16(&p, 4), put16(&p, 16);
    memcpy(p, "data", 4), p += 4, put32(&p, data);
    const float *L = t->pcm, *R = t->pcm + t->n;
    for (int i = 0; i < t->n; i++) {
        float l = isfinite(L[i]) ? L[i] : 0.f, r = isfinite(R[i]) ? R[i] : 0.f;
        l = l < -1.f ? -1.f : l > 1.f ? 1.f : l;
        r = r < -1.f ? -1.f : r > 1.f ? 1.f : r;
        put16(&p, (unsigned)(uint16_t)(int16_t)(t->round ? lrintf(l * 32767.0f) : (long)(l * 32767.0f)));
        put16(&p, (unsigned)(uint16_t)(int16_t)(t->round ? lrintf(r * 32767.0f) : (long)(r * 32767.0f)));
    }
    *len = 44 + (size_t)data;
    return w;
}
