#define _GNU_SOURCE
#include "known.h"
#include "speak_internal.h"
#include "aigearbox/phonemize.h"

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

extern const ag_speak_family ag_speak_kokoro, ag_speak_qwen3tts, ag_speak_omnivoice;
static const ag_speak_family *const FAMILIES[] = {&ag_speak_kokoro, &ag_speak_qwen3tts, &ag_speak_omnivoice, NULL};

static const ag_speak_family *family_of(const char *path) {
    const void *was;
    if (ag_known("speaks", path, &was)) return was;
    for (size_t i = 0; path && FAMILIES[i]; i++)
        if (FAMILIES[i]->is_its(path)) return ag_keep("speaks", path, FAMILIES[i]);
    return ag_keep("speaks", path, NULL);
}

const char *ag_speak_family_of(const char *path) {
    const ag_speak_family *f = family_of(path);
    return f ? f->name : NULL;
}

const char *ag_speak_test_text(const char *path) {
    const ag_speak_family *f = family_of(path);
    return f && f->test_text ? f->test_text : "This is a test.";
}

int ag_speak_companion(const char *path, const char *ns, const char *repo, const char *file, char *out, size_t out_len) {
    const ag_speak_family *f = family_of(path);
    const char *codec = !f || !file ? NULL : !strcmp(f->name, "qwen3-tts") && !strncmp(file, "qwen-talker-", 12) ? "qwen-tokenizer-12hz"
                                         : !strcmp(f->name, "omnivoice") && !strncmp(file, "omnivoice-base-", 15) ? "omnivoice-tokenizer" : NULL;
    if (!codec) return -1;
    const char *dash = strrchr(file, '-'), *dot = strstr(file, ".gguf");
    if (!dash || !dot || dot <= dash + 1) return -1;
    snprintf(out, out_len, "%s/%s/%s-%.*s.gguf", ns, repo, codec, (int)(dot - dash - 1), dash + 1);
    return 0;
}

char *ag_speak_voices_of(const char *path, const char *companions) {
    const ag_speak_family *f = family_of(path);
    return f && f->voices_in ? f->voices_in(path, companions) : NULL;
}

static int spoken_language(const char *lang) { return !lang || !strcmp(lang, "en-us"); }

char *ag_speak_voices_spoken(const char *path, const char *companions) {
    const ag_speak_family *f = family_of(path);
    char *all = f && f->voices_in ? f->voices_in(path, companions) : NULL;
    if (!all) return NULL;
    if (f->speak_text) return all;
    char *out = calloc(1, strlen(all) + 1);
    size_t n = 0;
    char *save = NULL;
    for (char *v = strtok_r(all, ",", &save); v; v = strtok_r(NULL, ",", &save))
        if (!f->voice_language || spoken_language(f->voice_language(NULL, v)))
            n += (size_t)sprintf(out + n, "%s%s", n ? "," : "", v);
    free(all);
    return out;
}

int ag_speak_voice_ok(const char *path, const char *companions, const char *voice, char *why, size_t why_len) {
    const ag_speak_family *f = family_of(path);
    if (!f || !voice || !*voice) return 0;
    const char *lang = f->voice_language ? f->voice_language(NULL, voice) : NULL;
    char *all = f->voices_in ? f->voices_in(path, companions) : NULL;
    int found = !all;
    char *save = NULL;
    for (char *v = all ? strtok_r(all, ",", &save) : NULL; v && !found; v = strtok_r(NULL, ",", &save))
        found = !strcmp(v, voice);
    free(all);
    if (!found) { say(why, why_len, "%s has no voice called %s", f->speak_text ? "this model" : "Kokoro", voice); return -1; }
    if (!f->speak_text && !spoken_language(lang)) {
        say(why, why_len, "the voice %s speaks %s, and AIGearbox's phonemizer says American English only for now (its voices a*)", voice, lang);
        return -1;
    }
    return 0;
}

char *ag_speak_voices_made(const char *path, const char *companions) {
    const ag_speak_family *f = family_of(path);
    return f && f->voices_made ? f->voices_made(path, companions) : NULL;
}

int ag_speak_makes_voices(const char *path) {
    const ag_speak_family *f = family_of(path);
    return f && f->make_voice;
}

int ag_speak_fit_voice(const char *path, const unsigned char *rec, size_t n, double *until_s, double *all_s, char *why, size_t why_len) {
    const ag_speak_family *f = family_of(path);
    if (!f || !f->fit_voice) { say(why, why_len, "this model makes no voices from recordings"); return -1; }
    return f->fit_voice(rec, n, until_s, all_s, why, why_len);
}

int ag_speak_voice_export(const char *path, const char *companions, const char *name, char **out, size_t *n, char *why, size_t why_len) {
    const ag_speak_family *f = family_of(path);
    if (!f || !f->voice_export) { say(why, why_len, "this model makes no voices from recordings"); return -1; }
    return f->voice_export(path, companions, name, out, n, why, why_len);
}

int ag_speak_voice_import(const char *path, const char *companions, const char *name, const char *file, size_t n, char *why, size_t why_len) {
    const ag_speak_family *f = family_of(path);
    if (!f || !f->voice_import) { say(why, why_len, "this model makes no voices from recordings"); return -1; }
    return f->voice_import(path, companions, name, file, n, why, why_len);
}

int ag_speak_unmake_voice(const char *path, const char *companions, const char *name, char *why, size_t why_len) {
    const ag_speak_family *f = family_of(path);
    if (!f || !f->unmake_voice) { say(why, why_len, "this model makes no voices from recordings"); return -1; }
    return f->unmake_voice(path, companions, name, why, why_len);
}

const char *ag_speak_languages(const char *path) {
    const ag_speak_family *f = family_of(path);
    return f && f->languages ? f->languages : "";
}

const char *ag_speak_language_codes(const char *path) {
    const ag_speak_family *f = family_of(path);
    return f && f->codes ? f->codes : "";
}

int ag_speak_takes_language(const char *path) {
    const ag_speak_family *f = family_of(path);
    return f && f->language_ok ? 1 : 0;
}

int ag_speak_language_ok(const char *path, const char *language, char *why, size_t why_len) {
    const ag_speak_family *f = family_of(path);
    if (!f || !f->language_ok || !language || !*language) return 0;
    return f->language_ok(language, why, why_len);
}

struct ag_speaker {
    const ag_speak_family *fam;
    void *m;
};

int ag_speak_make_voice(ag_speaker *s, const unsigned char *rec, size_t n, const char *name, const char *ref_text, int *frames, char *why, size_t why_len) {
    if (!s->fam->make_voice) { say(why, why_len, "this model makes no voices from recordings"); return -1; }
    if (!rec || !n) { say(why, why_len, "the recording is empty"); return -1; }
    if (!ref_text || !*ref_text) { say(why, why_len, "ref_text is what the recording says, and it is needed"); return -1; }
    return s->fam->make_voice(s->m, rec, n, name, ref_text, frames, why, why_len);
}

ag_speaker *ag_speaker_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    const ag_speak_family *fam = family_of(path);
    if (!fam) { say(why, why_len, "%s is not a speaking model AIGearbox reads", path); return NULL; }
    void *m = fam->open(path, companions, card, why, why_len);
    if (!m) return NULL;
    ag_speaker *s = calloc(1, sizeof(*s));
    s->fam = fam, s->m = m;
    return s;
}

void ag_speaker_close(ag_speaker *s) {
    if (!s) return;
    s->fam->close(s->m);
    free(s);
}

size_t ag_speaker_card_bytes(const ag_speaker *s) { return s->fam->card_bytes(s->m); }
const char *ag_speaker_family(const ag_speaker *s) { return s->fam->name; }
char *ag_speaker_voices(const ag_speaker *s) { return s->fam->voices(s->m); }

int ag_speak_sounds(ag_speaker *s, const char *sounds, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ag_speak_ask plain = {0};
    if (!ask) ask = &plain;
    if (!sounds || !*sounds) { say(why, why_len, "there is nothing to say"); return -1; }
    if (!s->fam->speak_sounds) { say(why, why_len, "this model reads text, not sounds"); return -1; }
    return s->fam->speak_sounds(s->m, sounds, ask, out, why, why_len);
}

void ag_spoken_free(ag_spoken *s) {
    if (!s) return;
    free(s->pcm);
    memset(s, 0, sizeof(*s));
}

unsigned char *ag_spoken_wav(const ag_spoken *s, size_t *len) {
    const size_t data = (size_t)s->n * 2, total = 44 + data;
    unsigned char *b = malloc(total);
    if (!b) return NULL;
    const uint32_t rate = (uint32_t)s->rate, byte_rate = rate * 2, riff = (uint32_t)(36 + data), dl = (uint32_t)data;
    memcpy(b, "RIFF", 4), memcpy(b + 4, &riff, 4), memcpy(b + 8, "WAVEfmt ", 8);
    const uint32_t fmt_len = 16;
    const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
    memcpy(b + 16, &fmt_len, 4), memcpy(b + 20, &pcm, 2), memcpy(b + 22, &ch, 2), memcpy(b + 24, &rate, 4);
    memcpy(b + 28, &byte_rate, 4), memcpy(b + 32, &align, 2), memcpy(b + 34, &bits, 2), memcpy(b + 36, "data", 4), memcpy(b + 40, &dl, 4);
    for (int i = 0; i < s->n; i++) {
        float x = s->pcm[i];
        x = x > 1.0f ? 1.0f : x < -1.0f ? -1.0f : x;
        const long v = lrintf(x * 32767.0f);
        const int16_t q = (int16_t)v;
        memcpy(b + 44 + 2 * (size_t)i, &q, 2);
    }
    *len = total;
    return b;
}

void ag_speak_dump(const char *dir, const char *name, const float *x, size_t n) {
    if (!dir || !*dir) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(x, sizeof(float), n, f);
    fclose(f);
}

static int cps(const char *u8) { int n = 0; for (const unsigned char *p = (const unsigned char *)u8; *p; p++) if ((*p & 0xC0) != 0x80) n++; return n; }

static int has_any(const char *u8, const char *set) {
    for (const char *p = set; *p;) {
        int k = (unsigned char)*p < 0x80 ? 1 : (unsigned char)*p >= 0xF0 ? 4 : (unsigned char)*p >= 0xE0 ? 3 : 2;
        char one[5] = {0};
        memcpy(one, p, (size_t)k);
        if (strstr(u8, one)) return 1;
        p += k;
    }
    return 0;
}

static char *join_ps(char **ps, int *sp, int a, int b) {
    size_t n = 1;
    for (int i = a; i < b; i++) n += strlen(ps[i]) + 1;
    char *o = malloc(n);
    o[0] = 0;
    for (int i = a; i < b; i++) { strcat(o, ps[i]); if (sp[i]) strcat(o, " "); }
    size_t l = strlen(o);
    while (l && o[l - 1] == ' ') o[--l] = 0;
    char *st = o;
    while (*st == ' ') st++;
    char *r = strdup(st);
    free(o);
    return r;
}

static int say_chunk(ag_speaker *s, const char *ps, const ag_speak_ask *ask, ag_spoken *all, char *why, size_t why_len) {
    if (!*ps) return 0;
    ag_spoken one = {0};
    if (ag_speak_sounds(s, ps, ask, &one, why, why_len) != 0) return -1;
    all->pcm = realloc(all->pcm, sizeof(float) * (size_t)(all->n + one.n));
    memcpy(all->pcm + all->n, one.pcm, sizeof(float) * (size_t)one.n);
    all->n += one.n, all->rate = one.rate;
    ag_spoken_free(&one);
    return 0;
}

int ag_speak_text(ag_speaker *s, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    if (s->fam->speak_text) {
        ag_speak_ask plain = {0};
        if (!text || !*text) { say(why, why_len, "there is nothing to say"); return -1; }
        return s->fam->speak_text(s->m, text, ask ? ask : &plain, out, why, why_len);
    }
    const char *lang = s->fam->voice_language ? s->fam->voice_language(s->m, ask ? ask->voice : "") : NULL;
    if (lang && strcmp(lang, "en-us")) {
        say(why, why_len, "the voice %s speaks %s, and AIGearbox's phonemizer says American English only for now (its voices a*)", ask->voice, lang);
        return -1;
    }
    const int MAXPS = 510;
    char *t = strdup(text ? text : "");
    int rc = 0;
    char *save = NULL;
    for (char *part = strtok_r(t, "\n", &save); part && rc == 0; part = strtok_r(NULL, "\n", &save)) {
        char **ps = NULL;
        int *sp = NULL, n = 0;
        if (ag_phonemize_en_tokens(part, &ps, &sp, &n, why, why_len) != 0) { rc = -1; break; }
        int from = 0, pcount = 0;
        for (int i = 0; i < n && rc == 0; i++) {
            const int next_len = cps(ps[i]) + (sp[i] ? 1 : 0);
            int stripped = next_len;
            if (sp[i]) stripped--;
            if (pcount + stripped > MAXPS) {
                int z = i - from;
                static const char *const W[] = {"!.?…", ":;", ",—"};
                int found = 0;
                for (int w = 0; w < 3 && !found; w++)
                    for (int q = i - 1; q >= from && !found; q--)
                        if (has_any(ps[q], W[w])) {
                            char *head = join_ps(ps, sp, from, q + 1);
                            const int ok = pcount + stripped - cps(head) <= MAXPS;
                            free(head);
                            if (ok) { z = q + 1 - from; found = 1; }
                        }
                char *chunk = join_ps(ps, sp, from, from + z);
                if (cps(chunk) > MAXPS) { char *c2 = strndup(chunk, strlen(chunk)); free(chunk); chunk = c2; }
                rc = say_chunk(s, chunk, ask, out, why, why_len);
                free(chunk);
                from += z;
                char *rest = join_ps(ps, sp, from, i);
                pcount = cps(rest);
                free(rest);
            }
            pcount += next_len;
        }
        if (rc == 0 && from < n) {
            char *chunk = join_ps(ps, sp, from, n);
            rc = say_chunk(s, chunk, ask, out, why, why_len);
            free(chunk);
        }
        ag_phonemize_free(ps, sp, n);
    }
    free(t);
    if (rc == 0 && out->n == 0) { say(why, why_len, "there is nothing to say in that"); rc = -1; }
    if (rc != 0) ag_spoken_free(out);
    return rc;
}
