#define _GNU_SOURCE
#include "hear_internal.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "jinja.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static const ag_hear_family *const FAMILIES[] = {&ag_hear_whisper, &ag_hear_parakeet};
#define N_FAMILIES (sizeof(FAMILIES) / sizeof(FAMILIES[0]))

static const ag_hear_family *family_of(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char head[128];
    const size_t n = fread(head, 1, sizeof(head), f);
    fclose(f);
    for (size_t i = 0; i < N_FAMILIES; i++)
        if (FAMILIES[i]->is_its(head, n)) return FAMILIES[i];
    return NULL;
}

const char *ag_hear_family_of(const char *path) {
    const ag_hear_family *fam = path ? family_of(path) : NULL;
    return fam ? fam->name : NULL;
}

int ag_hear_family_test_samples(const char *family) {
    for (size_t i = 0; i < N_FAMILIES; i++)
        if (family && !strcmp(FAMILIES[i]->name, family)) return FAMILIES[i]->test_samples;
    return 2 * AG_HEAR_RATE;
}

int ag_hear_family_language(const char *family, const char *code, char *list, size_t list_len) {
    if (list && list_len) list[0] = 0;
    for (size_t i = 0; i < N_FAMILIES; i++) {
        if (!family || strcmp(FAMILIES[i]->name, family)) continue;
        const char *const *l = FAMILIES[i]->languages;
        if (!l) return 1;
        int ok = 0;
        size_t k = 0;
        for (; *l; l++) {
            if (code && !strcmp(*l, code)) ok = 1;
            if (list && list_len > k + 1) k += (size_t)snprintf(list + k, list_len - k, "%s%s", k ? ", " : "", ag_hear_language_name(*l));
            if (list && k >= list_len) k = list_len - 1;
        }
        return ok;
    }
    return 1;
}

struct ag_hearer {
    const ag_hear_family *fam;
    void *m;
};

ag_hearer *ag_hearer_open(const char *path, int card, char *why, size_t why_len) {
    const ag_hear_family *fam = family_of(path);
    if (!fam) { say(why, why_len, "%s is not a hearing model AIGearbox reads", path); return NULL; }
    void *m = fam->open(path, card, why, why_len);
    if (!m) return NULL;
    ag_hearer *h = calloc(1, sizeof(*h));
    h->fam = fam, h->m = m;
    return h;
}

void ag_hearer_close(ag_hearer *h) {
    if (!h) return;
    h->fam->close(h->m);
    free(h);
}

size_t ag_hearer_card_bytes(const ag_hearer *h) { return h->fam->card_bytes(h->m); }
const char *ag_hearer_family(const ag_hearer *h) { return h->fam->name; }

int ag_hear(ag_hearer *h, const float *pcm, int n, const ag_hear_ask *ask, ag_heard *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ag_hear_ask plain = {0};
    if (!ask) ask = &plain;
    if (ask->language[0] && ag_hear_lang_index(ask->language) < 0) { say(why, why_len, "the language \"%s\" is not one hearing knows", ask->language); return -1; }
    out->duration = (double)n / AG_HEAR_RATE;
    return h->fam->hear(h->m, pcm, n, ask, out, why, why_len);
}

void ag_heard_free(ag_heard *h) {
    if (!h) return;
    for (int i = 0; i < h->n; i++) free(h->lines[i].text);
    free(h->lines);
    memset(h, 0, sizeof(*h));
}

static jv *utf8_str(jarena *a, const char *s) {
    const size_t n = strlen(s);
    char *o = malloc(n * 3 + 1);
    size_t k = 0;
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        int whole = len > 0 && i + (size_t)len <= n;
        for (int j = 1; whole && j < len; j++) whole = ((unsigned char)s[i + j] >> 6) == 2;
        if (whole) { memcpy(o + k, s + i, (size_t)len); k += (size_t)len; i += (size_t)len; }
        else { memcpy(o + k, "\xEF\xBF\xBD", 3); k += 3; i++; }
    }
    jv *v = jv_str(a, o, k);
    free(o);
    return v;
}

char *ag_heard_json(const ag_heard *h, size_t *len) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *lines = jv_list(a);
    jv_set(a, o, "language", jv_str(a, h->language, strlen(h->language)));
    jv_set(a, o, "duration", jv_float(a, h->duration));
    for (int i = 0; i < h->n; i++) {
        jv *l = jv_map(a);
        jv_set(a, l, "t0", jv_int(a, h->lines[i].t0));
        jv_set(a, l, "t1", jv_int(a, h->lines[i].t1));
        jv_set(a, l, "text", utf8_str(a, h->lines[i].text));
        jv_set(a, l, "no_speech", jv_float(a, h->lines[i].no_speech));
        jv_push(a, lines, l);
    }
    jv_set(a, o, "lines", lines);
    size_t n = 0;
    const char *s = jv_dump(a, o, &n);
    char *out = malloc(n + 1);
    memcpy(out, s, n), out[n] = 0;
    jarena_free(a);
    if (len) *len = n;
    return out;
}

int ag_heard_from_json(const char *s, size_t n, ag_heard *h, char *why, size_t why_len) {
    memset(h, 0, sizeof(*h));
    jarena *a = jarena_new();
    jv *o = jv_from_json(a, s, n, why, why_len);
    const jv *lines = o ? jv_get(o, "lines") : NULL;
    if (!o || o->t != J_MAP || !lines || lines->t != J_LIST) { jarena_free(a); say(why, why_len, "what was heard came back unreadable"); return -1; }
    const jv *lang = jv_get(o, "language"), *dur = jv_get(o, "duration");
    if (lang && lang->t == J_STR) snprintf(h->language, sizeof(h->language), "%.*s", (int)lang->u.s.n, lang->u.s.s);
    if (dur) h->duration = dur->t == J_FLOAT ? dur->u.f : dur->t == J_INT ? (double)dur->u.i : 0;
    h->lines = calloc(lines->u.l.n ? lines->u.l.n : 1, sizeof(ag_heard_line));
    for (size_t i = 0; i < lines->u.l.n; i++) {
        const jv *l = lines->u.l.a[i], *t0 = jv_get(l, "t0"), *t1 = jv_get(l, "t1"), *tx = jv_get(l, "text"), *ns = jv_get(l, "no_speech");
        ag_heard_line *d = &h->lines[h->n++];
        d->t0 = t0 && t0->t == J_INT ? t0->u.i : 0;
        d->t1 = t1 && t1->t == J_INT ? t1->u.i : 0;
        d->no_speech = ns ? (float)(ns->t == J_FLOAT ? ns->u.f : ns->t == J_INT ? (double)ns->u.i : 0) : 0;
        d->text = tx && tx->t == J_STR ? strndup(tx->u.s.s, tx->u.s.n) : strdup("");
    }
    jarena_free(a);
    return 0;
}

void ag_fft_init(ag_fft *f, int n_table) {
    f->n_table = n_table;
    f->sin_t = malloc(sizeof(float) * (size_t)n_table);
    f->cos_t = malloc(sizeof(float) * (size_t)n_table);
    for (int i = 0; i < n_table; i++) {
        const double theta = (2 * M_PI * i) / n_table;
        f->sin_t[i] = sinf((float)theta);
        f->cos_t[i] = cosf((float)theta);
    }
}

void ag_fft_free(ag_fft *f) {
    free(f->sin_t), free(f->cos_t);
    f->sin_t = f->cos_t = NULL;
}

void ag_hann_periodic(int n, float *w) {
    for (int i = 0; i < n; i++) w[i] = (float)(0.5 * (1.0 - cosf((float)((2.0 * M_PI * i) / n))));
}

static void dft(const ag_fft *f, const float *in, int n, float *out) {
    const int step = f->n_table / n;
    for (int k = 0; k < n; k++) {
        float re = 0, im = 0;
        const int inc = (k * step) % f->n_table;
        int idx = 0;
        for (int j = 0; j < n; j++) {
            re += in[j] * f->cos_t[idx];
            im -= in[j] * f->sin_t[idx];
            idx += inc;
            if (idx >= f->n_table) idx -= f->n_table;
        }
        out[k * 2 + 0] = re;
        out[k * 2 + 1] = im;
    }
}

void ag_fft_real(const ag_fft *f, float *in, int n, float *out) {
    if (n == 1) { out[0] = in[0], out[1] = 0; return; }
    const int half = n / 2;
    if (n - half * 2 == 1) { dft(f, in, n, out); return; }
    float *even = in + n;
    for (int i = 0; i < half; ++i) even[i] = in[2 * i];
    float *even_fft = out + 2 * n;
    ag_fft_real(f, even, half, even_fft);
    float *odd = even;
    for (int i = 0; i < half; ++i) odd[i] = in[2 * i + 1];
    float *odd_fft = even_fft + n;
    ag_fft_real(f, odd, half, odd_fft);
    const int step = f->n_table / n;
    for (int k = 0; k < half; k++) {
        const int idx = k * step;
        const float re = f->cos_t[idx], im = -f->sin_t[idx];
        const float re_odd = odd_fft[2 * k + 0], im_odd = odd_fft[2 * k + 1];
        out[2 * k + 0] = even_fft[2 * k + 0] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;
        out[2 * (k + half) + 0] = even_fft[2 * k + 0] - re * re_odd + im * im_odd;
        out[2 * (k + half) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
    }
}

const char *const ag_hear_lang_code[AG_HEAR_N_LANGUAGES] = {
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
    "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
    "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue"};

const char *const ag_hear_lang_name[AG_HEAR_N_LANGUAGES] = {
    "english", "chinese", "german", "spanish", "russian", "korean", "french", "japanese", "portuguese", "turkish",
    "polish", "catalan", "dutch", "arabic", "swedish", "italian", "indonesian", "hindi", "finnish", "vietnamese",
    "hebrew", "ukrainian", "greek", "malay", "czech", "romanian", "danish", "hungarian", "tamil", "norwegian",
    "thai", "urdu", "croatian", "bulgarian", "lithuanian", "latin", "maori", "malayalam", "welsh", "slovak",
    "telugu", "persian", "latvian", "bengali", "serbian", "azerbaijani", "slovenian", "kannada", "estonian", "macedonian",
    "breton", "basque", "icelandic", "armenian", "nepali", "mongolian", "bosnian", "kazakh", "albanian", "swahili",
    "galician", "marathi", "punjabi", "sinhala", "khmer", "shona", "yoruba", "somali", "afrikaans", "occitan",
    "georgian", "belarusian", "tajik", "sindhi", "gujarati", "amharic", "yiddish", "lao", "uzbek", "faroese",
    "haitian creole", "pashto", "turkmen", "nynorsk", "maltese", "sanskrit", "luxembourgish", "myanmar", "tibetan", "tagalog",
    "malagasy", "assamese", "tatar", "hawaiian", "lingala", "hausa", "bashkir", "javanese", "sundanese", "cantonese"};

int ag_hear_lang_index(const char *s) {
    if (!s || !*s) return -1;
    for (int i = 0; i < AG_HEAR_N_LANGUAGES; i++)
        if (!strcmp(s, ag_hear_lang_code[i]) || !strcasecmp(s, ag_hear_lang_name[i])) return i;
    return -1;
}

int ag_hear_language(const char *asked, char code[16]) {
    const int i = ag_hear_lang_index(asked);
    if (i < 0) return 0;
    snprintf(code, 16, "%s", ag_hear_lang_code[i]);
    return 1;
}

const char *ag_hear_language_name(const char *code) {
    const int i = ag_hear_lang_index(code);
    return i < 0 ? code : ag_hear_lang_name[i];
}
