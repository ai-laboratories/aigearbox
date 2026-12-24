#define _GNU_SOURCE
#include "aigearbox/phonemize.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jinja.h"

extern const char ag_misaki_gold[], ag_misaki_gold_end[], ag_misaki_silver[], ag_misaki_silver_end[];
extern const char ag_spacy_exceptions[], ag_spacy_exceptions_end[];
extern const int ag_ucd_n_ranges, ag_ucd_n_lower;
int ag_g2p_word(const char *word, char **out);
extern const uint32_t ag_ucd_range_start[], ag_ucd_lower_from[], ag_ucd_lower_to[];
extern const uint16_t ag_ucd_range_flags[];

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

enum { F_NUMBER = 0x02, F_LETTER = 0x04 };

static unsigned cflags(uint32_t c) {
    if (c >= 0x110000) return 0;
    int lo = 0, hi = ag_ucd_n_ranges - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (ag_ucd_range_start[mid] <= c) lo = mid; else hi = mid - 1;
    }
    return ag_ucd_range_flags[lo];
}
static uint32_t clower(uint32_t c) {
    if (c < 128) return c >= 'A' && c <= 'Z' ? c + 32 : c;
    int lo = 0, hi = ag_ucd_n_lower - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (ag_ucd_lower_from[mid] == c) return ag_ucd_lower_to[mid];
        if (ag_ucd_lower_from[mid] < c) lo = mid + 1; else hi = mid - 1;
    }
    return c;
}
static uint32_t cupper(uint32_t c) {
    if (c < 128) return c >= 'a' && c <= 'z' ? c - 32 : c;
    for (int i = 0; i < ag_ucd_n_lower; i++)
        if (ag_ucd_lower_to[i] == c && ag_ucd_lower_from[i] != c) return ag_ucd_lower_from[i];
    return c;
}
static int c_alpha(uint32_t c) { return (cflags(c) & F_LETTER) != 0; }
static int c_digit(uint32_t c) { return c >= '0' && c <= '9'; }
static int c_udigit(uint32_t c) { return c_digit(c) || (c >= 128 && (cflags(c) & F_NUMBER)); }
static int c_upper(uint32_t c) { return c_alpha(c) && clower(c) != c; }
static int c_lowerc(uint32_t c) { return c_alpha(c) && clower(c) == c && cupper(c) != c; }

typedef struct { uint32_t *c; int n, cap; } us_t;

static void us_push(us_t *s, uint32_t c) {
    if (s->n == s->cap) s->cap = s->cap ? s->cap * 2 : 16, s->c = realloc(s->c, sizeof(uint32_t) * (size_t)s->cap);
    s->c[s->n++] = c;
}
static void us_free(us_t *s) { free(s->c); s->c = NULL, s->n = s->cap = 0; }
static us_t us_from(const char *u8, int len) {
    us_t s = {0};
    const unsigned char *p = (const unsigned char *)u8, *e = p + (len < 0 ? strlen(u8) : (size_t)len);
    while (p < e) {
        uint32_t c = *p;
        int k = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (p + k > e) k = 1;
        if (k == 2) c = (uint32_t)(p[0] & 31) << 6 | (p[1] & 63);
        else if (k == 3) c = (uint32_t)(p[0] & 15) << 12 | (uint32_t)(p[1] & 63) << 6 | (p[2] & 63);
        else if (k == 4) c = (uint32_t)(p[0] & 7) << 18 | (uint32_t)(p[1] & 63) << 12 | (uint32_t)(p[2] & 63) << 6 | (p[3] & 63);
        us_push(&s, c);
        p += k;
    }
    return s;
}
static void u8_put(char **b, size_t *n, size_t *cap, uint32_t c) {
    if (*n + 5 > *cap) *cap = (*n + 5) * 2, *b = realloc(*b, *cap);
    char *o = *b + *n;
    if (c < 0x80) o[0] = (char)c, *n += 1;
    else if (c < 0x800) o[0] = (char)(0xC0 | c >> 6), o[1] = (char)(0x80 | (c & 63)), *n += 2;
    else if (c < 0x10000) o[0] = (char)(0xE0 | c >> 12), o[1] = (char)(0x80 | ((c >> 6) & 63)), o[2] = (char)(0x80 | (c & 63)), *n += 3;
    else o[0] = (char)(0xF0 | c >> 18), o[1] = (char)(0x80 | ((c >> 12) & 63)), o[2] = (char)(0x80 | ((c >> 6) & 63)), o[3] = (char)(0x80 | (c & 63)), *n += 4;
    (*b)[*n] = 0;
}
static char *us_u8(const us_t *s) {
    size_t n = 0, cap = 16;
    char *b = malloc(cap);
    b[0] = 0;
    for (int i = 0; i < s->n; i++) u8_put(&b, &n, &cap, s->c[i]);
    return b;
}
static int us_has(const us_t *s, uint32_t c) { for (int i = 0; i < s->n; i++) if (s->c[i] == c) return 1; return 0; }
static void us_cat(us_t *a, const us_t *b) { for (int i = 0; b && i < b->n; i++) us_push(a, b->c[i]); }
static void us_cat8(us_t *a, const char *u8) { us_t t = us_from(u8, -1); us_cat(a, &t); us_free(&t); }
static us_t us_dup(const us_t *s) { us_t r = {0}; us_cat(&r, s); return r; }

static char *s_lower(const char *w) { us_t u = us_from(w, -1); for (int i = 0; i < u.n; i++) u.c[i] = clower(u.c[i]); char *r = us_u8(&u); us_free(&u); return r; }
static char *s_upper(const char *w) { us_t u = us_from(w, -1); for (int i = 0; i < u.n; i++) u.c[i] = cupper(u.c[i]); char *r = us_u8(&u); us_free(&u); return r; }
static char *s_capitalize(const char *w) {
    us_t u = us_from(w, -1);
    for (int i = 0; i < u.n; i++) u.c[i] = i ? clower(u.c[i]) : cupper(u.c[i]);
    char *r = us_u8(&u);
    us_free(&u);
    return r;
}
static int s_isalpha(const char *w) { us_t u = us_from(w, -1); int ok = u.n > 0; for (int i = 0; i < u.n && ok; i++) ok = c_alpha(u.c[i]); us_free(&u); return ok; }
static int s_is_lower(const char *w) { char *l = s_lower(w); const int r = !strcmp(l, w); free(l); return r; }
static int s_is_upper(const char *w) { char *l = s_upper(w); const int r = !strcmp(l, w); free(l); return r; }
static int is_digit_str(const char *w) { if (!*w) return 0; for (; *w; w++) if (!c_digit((unsigned char)*w)) return 0; return 1; }
static int ends(const char *w, const char *suffix) { const size_t a = strlen(w), b = strlen(suffix); return a >= b && !strcmp(w + a - b, suffix); }
static char *cut(const char *w, int drop_end) { const int n = (int)strlen(w) - drop_end; return strndup(w, n > 0 ? (size_t)n : 0); }

typedef struct { char *key; const jv *val; } ent_t;
typedef struct { ent_t *e; int cap, n; } dict_t;

static uint32_t fnv(const char *s) { uint32_t h = 2166136261u; for (; *s; s++) h = (h ^ (unsigned char)*s) * 16777619u; return h; }
static const jv *d_get(const dict_t *d, const char *k) {
    for (uint32_t i = fnv(k) & (uint32_t)(d->cap - 1);; i = (i + 1) & (uint32_t)(d->cap - 1)) {
        if (!d->e[i].key) return NULL;
        if (!strcmp(d->e[i].key, k)) return d->e[i].val;
    }
}
static void d_put(dict_t *d, const char *k, const jv *v) {
    uint32_t i = fnv(k) & (uint32_t)(d->cap - 1);
    for (; d->e[i].key; i = (i + 1) & (uint32_t)(d->cap - 1))
        if (!strcmp(d->e[i].key, k)) return;
    d->e[i].key = strdup(k), d->e[i].val = v, d->n++;
}

static jarena *g_arena;
static dict_t g_gold, g_silver;
static const jv *g_exc;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static int g_ok;

static void d_load(dict_t *d, const char *s, size_t n) {
    char why[256];
    jv *m = jv_from_json(g_arena, s, n, why, sizeof(why));
    if (!m || m->t != J_MAP) return;
    for (d->cap = 1024; d->cap < (int)m->u.m.n * 4; d->cap *= 2) {}
    d->e = calloc((size_t)d->cap, sizeof(ent_t));
    for (size_t i = 0; i < m->u.m.n; i++) {
        char *k = strndup(m->u.m.k[i]->u.s.s, m->u.m.k[i]->u.s.n);
        d_put(d, k, m->u.m.v[i]);
        free(k);
    }
    for (size_t i = 0; i < m->u.m.n; i++) {
        char *k = strndup(m->u.m.k[i]->u.s.s, m->u.m.k[i]->u.s.n);
        us_t u = us_from(k, -1);
        if (u.n >= 2) {
            char *lo = s_lower(k), *cap = s_capitalize(k), *locap = s_capitalize(lo);
            if (!strcmp(k, lo)) { if (strcmp(k, cap)) d_put(d, cap, m->u.m.v[i]); }
            else if (!strcmp(k, locap)) d_put(d, lo, m->u.m.v[i]);
            free(lo), free(cap), free(locap);
        }
        us_free(&u);
        free(k);
    }
}

static void load_all(void) {
    g_arena = jarena_new();
    d_load(&g_gold, ag_misaki_gold, (size_t)(ag_misaki_gold_end - ag_misaki_gold));
    d_load(&g_silver, ag_misaki_silver, (size_t)(ag_misaki_silver_end - ag_misaki_silver));
    char why[256];
    g_exc = jv_from_json(g_arena, ag_spacy_exceptions, (size_t)(ag_spacy_exceptions_end - ag_spacy_exceptions), why, sizeof(why));
    g_ok = g_gold.n > 0 && g_silver.n > 0 && g_exc && g_exc->t == J_MAP;
}

static const jv *gold(const char *k) { return d_get(&g_gold, k); }
static const jv *silver(const char *k) { return d_get(&g_silver, k); }

#define PRIMARY 0x2C8u
#define SECONDARY 0x2CCu
static int is_stress(uint32_t c) { return c == PRIMARY || c == SECONDARY; }
static int in_set(uint32_t c, const char *set) { us_t u = us_from(set, -1); const int r = us_has(&u, c); us_free(&u); return r; }
static int is_vowel(uint32_t c) { return in_set(c, "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ"); }
static int is_consonant(uint32_t c) { return in_set(c, "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ"); }
static int is_diphthong(uint32_t c) { return in_set(c, "AIOQWYʤʧ"); }
static int has_vowel(const us_t *s) { for (int i = 0; i < s->n; i++) if (is_vowel(s->c[i])) return 1; return 0; }
static int has_stress(const us_t *s) { for (int i = 0; i < s->n; i++) if (is_stress(s->c[i])) return 1; return 0; }

static us_t restress(const us_t *ps) {
    typedef struct { double key; uint32_t c; } kc_t;
    kc_t *a = malloc(sizeof(kc_t) * (size_t)(ps->n ? ps->n : 1));
    for (int i = 0; i < ps->n; i++) {
        a[i].key = i, a[i].c = ps->c[i];
        if (is_stress(ps->c[i])) {
            int j = i;
            while (j < ps->n && !is_vowel(ps->c[j])) j++;
            if (j < ps->n) a[i].key = j - 0.5;
        }
    }
    for (int i = 1; i < ps->n; i++)
        for (int j = i; j > 0 && (a[j - 1].key > a[j].key || (a[j - 1].key == a[j].key && a[j - 1].c > a[j].c)); j--) { kc_t t = a[j]; a[j] = a[j - 1]; a[j - 1] = t; }
    us_t r = {0};
    for (int i = 0; i < ps->n; i++) us_push(&r, a[i].c);
    free(a);
    return r;
}

#define NO_STRESS 1e9
static us_t apply_stress(const us_t *ps, double stress) {
    us_t r = {0};
    if (stress == NO_STRESS) return us_dup(ps);
    if (stress < -1) { for (int i = 0; i < ps->n; i++) if (!is_stress(ps->c[i])) us_push(&r, ps->c[i]); return r; }
    if (stress == -1 || ((stress == 0 || stress == -0.5) && us_has(ps, PRIMARY))) {
        for (int i = 0; i < ps->n; i++) {
            if (ps->c[i] == SECONDARY) continue;
            us_push(&r, ps->c[i] == PRIMARY ? SECONDARY : ps->c[i]);
        }
        return r;
    }
    if ((stress == 0 || stress == 0.5 || stress == 1) && !has_stress(ps)) {
        if (!has_vowel(ps)) return us_dup(ps);
        us_t t = {0};
        us_push(&t, SECONDARY), us_cat(&t, ps);
        r = restress(&t);
        us_free(&t);
        return r;
    }
    if (stress >= 1 && !us_has(ps, PRIMARY) && us_has(ps, SECONDARY)) {
        for (int i = 0; i < ps->n; i++) us_push(&r, ps->c[i] == SECONDARY ? PRIMARY : ps->c[i]);
        return r;
    }
    if (stress > 1 && !has_stress(ps)) {
        if (!has_vowel(ps)) return us_dup(ps);
        us_t t = {0};
        us_push(&t, PRIMARY), us_cat(&t, ps);
        r = restress(&t);
        us_free(&t);
        return r;
    }
    return us_dup(ps);
}

typedef struct { int future_vowel; int future_to; } ctx_t;
typedef struct { us_t ps; int ok; int rating; } got_t;
static got_t none(void) { got_t g = {{0}, 0, 0}; return g; }
static got_t got8(const char *u8, int rating) { got_t g = {us_from(u8, -1), 1, rating}; return g; }

static const char *parent_tag(const char *tag) {
    if (!tag) return NULL;
    if (!strncmp(tag, "VB", 2)) return "VERB";
    if (!strncmp(tag, "NN", 2)) return "NOUN";
    if (!strncmp(tag, "ADV", 3) || !strncmp(tag, "RB", 2)) return "ADV";
    if (!strncmp(tag, "ADJ", 3) || !strncmp(tag, "JJ", 2)) return "ADJ";
    return tag;
}

static int lex_ord_ok(const char *w) {
    for (const unsigned char *p = (const unsigned char *)w; *p; p++)
        if (!(*p == 39 || *p == 45 || (*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z'))) return 0;
    return 1;
}

static int is_symbol_word(const char *w) { return !strcmp(w, "%") || !strcmp(w, "&") || !strcmp(w, "+") || !strcmp(w, "@"); }
static const char *symbol_word(const char *w) { return !strcmp(w, "%") ? "percent" : !strcmp(w, "&") ? "and" : !strcmp(w, "+") ? "plus" : "at"; }

static int is_known(const char *word) {
    if (gold(word) || is_symbol_word(word) || silver(word)) return 1;
    if (!s_isalpha(word) || !lex_ord_ok(word)) return 0;
    us_t u = us_from(word, -1);
    const int n = u.n;
    us_free(&u);
    if (n == 1) return 1;
    char *lo = s_lower(word);
    const int up = s_is_upper(word) && gold(lo);
    free(lo);
    if (up) return 1;
    const char *rest = word + 1;
    return s_is_upper(rest);
}

static got_t lookup(const char *word, const char *tag, double stress, const ctx_t *ctx);

static got_t get_NNP(const char *word) {
    us_t ps = {0};
    us_t u = us_from(word, -1);
    for (int i = 0; i < u.n; i++) {
        if (!c_alpha(u.c[i])) continue;
        char one[8];
        size_t n = 0, cap = 8;
        char *b = malloc(cap);
        b[0] = 0;
        u8_put(&b, &n, &cap, cupper(u.c[i]));
        snprintf(one, sizeof(one), "%s", b);
        free(b);
        const jv *v = gold(one);
        if (!v || v->t != J_STR) { us_free(&ps), us_free(&u); return none(); }
        us_t t = us_from(v->u.s.s, (int)v->u.s.n);
        us_cat(&ps, &t);
        us_free(&t);
    }
    us_free(&u);
    us_t st = apply_stress(&ps, 0);
    us_free(&ps);
    int last = -1;
    for (int i = 0; i < st.n; i++) if (st.c[i] == SECONDARY) last = i;
    if (last >= 0) st.c[last] = PRIMARY;
    got_t g = {st, 1, 3};
    return g;
}

static got_t get_special_case(const char *word, const char *tag, double stress, const ctx_t *ctx) {
    if (!strcmp(tag, "ADD") && (!strcmp(word, ".") || !strcmp(word, "/"))) return lookup(!strcmp(word, ".") ? "dot" : "slash", NULL, -0.5, ctx);
    if (is_symbol_word(word)) return lookup(symbol_word(word), NULL, NO_STRESS, ctx);
    {
        const char *a = word, *e = word + strlen(word);
        while (*a == '.') a++;
        while (e > a && e[-1] == '.') e--;
        int inner_dot = 0, letters = 1, longest = 0, run = 0;
        for (const char *p = a; p < e; p++) if (*p == '.') inner_dot = 1;
        char *nd = malloc(strlen(word) + 1);
        size_t k = 0;
        for (const char *p = word; *p; p++) {
            if (*p == '.') { if (run > longest) longest = run; run = 0; continue; }
            nd[k++] = *p, run++;
        }
        if (run > longest) longest = run;
        nd[k] = 0;
        letters = k > 0 && s_isalpha(nd);
        free(nd);
        if (inner_dot && letters && longest < 3) return get_NNP(word);
    }
    if (!strcmp(word, "a") || !strcmp(word, "A")) return got8(!strcmp(tag, "DT") ? "ɐ" : "ˈA", 4);
    if (!strcmp(word, "am") || !strcmp(word, "Am") || !strcmp(word, "AM")) {
        if (!strncmp(tag, "NN", 2)) return get_NNP(word);
        if (ctx->future_vowel == -1 || strcmp(word, "am") || (stress != NO_STRESS && stress > 0)) {
            const jv *v = gold("am");
            return got8(v && v->t == J_STR ? v->u.s.s : "æm", 4);
        }
        return got8("ɐm", 4);
    }
    if (!strcmp(word, "an") || !strcmp(word, "An") || !strcmp(word, "AN")) {
        if (!strcmp(word, "AN") && !strncmp(tag, "NN", 2)) return get_NNP(word);
        return got8("ɐn", 4);
    }
    if (!strcmp(word, "I") && !strcmp(tag, "PRP")) return got8("ˌI", 4);
    if ((!strcmp(word, "by") || !strcmp(word, "By") || !strcmp(word, "BY")) && !strcmp(parent_tag(tag), "ADV")) return got8("bˈI", 4);
    if (!strcmp(word, "to") || !strcmp(word, "To") || (!strcmp(word, "TO") && (!strcmp(tag, "TO") || !strcmp(tag, "IN")))) {
        if (ctx->future_vowel == -1) { const jv *v = gold("to"); return got8(v && v->t == J_STR ? v->u.s.s : "tə", 4); }
        return got8(ctx->future_vowel ? "tʊ" : "tə", 4);
    }
    if (!strcmp(word, "in") || !strcmp(word, "In") || (!strcmp(word, "IN") && strcmp(tag, "NNP"))) {
        const int primary = ctx->future_vowel == -1 || strcmp(tag, "IN");
        return got8(primary ? "ˈɪn" : "ɪn", 4);
    }
    if (!strcmp(word, "the") || !strcmp(word, "The") || (!strcmp(word, "THE") && !strcmp(tag, "DT"))) return got8(ctx->future_vowel == 1 ? "ði" : "ðə", 4);
    if (!strcmp(tag, "IN") && (!strcasecmp(word, "vs") || !strcasecmp(word, "vs."))) return lookup("versus", NULL, NO_STRESS, ctx);
    if (!strcmp(word, "used") || !strcmp(word, "Used") || !strcmp(word, "USED")) {
        const jv *u = gold("used");
        const jv *v = u && u->t == J_MAP ? jv_get(u, (!strcmp(tag, "VBD") || !strcmp(tag, "JJ")) && ctx->future_to ? "VBD" : "DEFAULT") : NULL;
        if (v && v->t == J_STR) return got8(v->u.s.s, 4);
    }
    return none();
}

static got_t lookup(const char *word0, const char *tag, double stress, const ctx_t *ctx) {
    char *word = strdup(word0);
    int is_nnp = -1;
    if (s_is_upper(word) && !gold(word)) {
        char *lo = s_lower(word);
        free(word), word = lo;
        is_nnp = tag && !strcmp(tag, "NNP");
    }
    const jv *ps = gold(word);
    int rating = 4;
    if (!ps && is_nnp != 1) ps = silver(word), rating = 3;
    if (ps && ps->t == J_MAP) {
        const char *t = tag;
        if (ctx && ctx->future_vowel == -1 && jv_get(ps, "None")) t = "None";
        else if (!t || !jv_get(ps, t)) t = parent_tag(tag);
        const jv *v = t ? jv_get(ps, t) : NULL;
        ps = v ? v : jv_get(ps, "DEFAULT");
    }
    us_t u = {0};
    int have = ps && ps->t == J_STR;
    if (have) u = us_from(ps->u.s.s, (int)ps->u.s.n);
    if (!have || (is_nnp == 1 && !us_has(&u, PRIMARY))) {
        got_t n = get_NNP(word);
        if (n.ok) { us_free(&u), free(word); return n; }
    }
    free(word);
    if (!have) { us_free(&u); return none(); }
    got_t g = {apply_stress(&u, stress), 1, rating};
    us_free(&u);
    return g;
}

static us_t suf_s(const us_t *stem) {
    us_t r = us_dup(stem);
    const uint32_t l = stem->c[stem->n - 1];
    if (in_set(l, "ptkfθ")) us_push(&r, 's');
    else if (in_set(l, "szʃʒʧʤ")) us_cat8(&r, "ᵻz");
    else us_push(&r, 'z');
    return r;
}

static got_t stem_s(const char *word, const char *tag, double stress, const ctx_t *ctx) {
    const size_t n = strlen(word);
    if (n < 3 || !ends(word, "s")) return none();
    char *stem = NULL;
    char *a = cut(word, 1), *b = cut(word, 2), *c3 = cut(word, 3);
    char *cy = malloc(n + 2);
    snprintf(cy, n + 2, "%sy", c3);
    if (!ends(word, "ss") && is_known(a)) stem = strdup(a);
    else if ((ends(word, "'s") || (n > 4 && ends(word, "es") && !ends(word, "ies"))) && is_known(b)) stem = strdup(b);
    else if (n > 4 && ends(word, "ies") && is_known(cy)) stem = strdup(cy);
    free(a), free(b), free(c3), free(cy);
    if (!stem) return none();
    got_t g = lookup(stem, tag, stress, ctx);
    free(stem);
    if (!g.ok || g.ps.n == 0) { us_free(&g.ps); return g.ok ? (got_t){{0}, 0, g.rating} : none(); }
    us_t r = suf_s(&g.ps);
    us_free(&g.ps);
    g.ps = r;
    return g;
}

static int us_tau(uint32_t c) { return in_set(c, "AIOWYiuæɑəɛɪɹʊʌ"); }

static us_t suf_ed(const us_t *stem) {
    us_t r = us_dup(stem);
    const uint32_t l = stem->c[stem->n - 1];
    if (in_set(l, "pkfθʃsʧ")) { us_push(&r, 't'); return r; }
    if (l == 'd') { us_cat8(&r, "ᵻd"); return r; }
    if (l != 't') { us_push(&r, 'd'); return r; }
    if (stem->n < 2) { us_cat8(&r, "ɪd"); return r; }
    if (us_tau(stem->c[stem->n - 2])) { r.n--; us_cat8(&r, "ɾᵻd"); return r; }
    us_cat8(&r, "ᵻd");
    return r;
}

static got_t stem_ed(const char *word, const char *tag, double stress, const ctx_t *ctx) {
    const size_t n = strlen(word);
    if (n < 4 || !ends(word, "d")) return none();
    char *stem = NULL, *a = cut(word, 1), *b = cut(word, 2);
    if (!ends(word, "dd") && is_known(a)) stem = strdup(a);
    else if (n > 4 && ends(word, "ed") && !ends(word, "eed") && is_known(b)) stem = strdup(b);
    free(a), free(b);
    if (!stem) return none();
    got_t g = lookup(stem, tag, stress, ctx);
    free(stem);
    if (!g.ok || g.ps.n == 0) { us_free(&g.ps); return none(); }
    us_t r = suf_ed(&g.ps);
    us_free(&g.ps);
    g.ps = r;
    return g;
}

static got_t stem_ing(const char *word, const char *tag, double stress, const ctx_t *ctx) {
    const size_t n = strlen(word);
    if (n < 5 || !ends(word, "ing")) return none();
    char *stem = NULL, *a = cut(word, 3), *ae = malloc(n + 2), *b = cut(word, 4);
    snprintf(ae, n + 2, "%se", a);
    int doubled = 0;
    if (n >= 5 && (ends(word, "cking") || (word[n - 4] == word[n - 5] && strchr("bcdgklmnprstvxz", word[n - 4])))) doubled = 1;
    if (n > 5 && is_known(a)) stem = strdup(a);
    else if (is_known(ae)) stem = strdup(ae);
    else if (n > 5 && doubled && is_known(b)) stem = strdup(b);
    free(a), free(ae), free(b);
    if (!stem) return none();
    got_t g = lookup(stem, tag, stress, ctx);
    free(stem);
    if (!g.ok || g.ps.n == 0) { us_free(&g.ps); return none(); }
    us_t r = us_dup(&g.ps);
    if (r.n > 1 && r.c[r.n - 1] == 't' && us_tau(r.c[r.n - 2])) { r.n--; us_cat8(&r, "ɾɪŋ"); }
    else us_cat8(&r, "ɪŋ");
    us_free(&g.ps);
    g.ps = r;
    return g;
}

static got_t get_word(const char *word0, const char *tag, double stress, const ctx_t *ctx) {
    got_t g = get_special_case(word0, tag, stress, ctx);
    if (g.ok) return g;
    char *word = strdup(word0), *wl = s_lower(word0);
    {
        char *noap = malloc(strlen(word) + 1);
        size_t k = 0;
        for (const char *p = word; *p; p++) if (*p != '\'') noap[k++] = *p;
        noap[k] = 0;
        us_t u = us_from(word, -1);
        const int n = u.n;
        us_free(&u);
        const char *rest = word + 1;
        char *restl = s_lower(rest);
        if (n > 1 && s_isalpha(noap) && strcmp(word, wl) && (strcmp(tag, "NNP") || n > 7) && !gold(word) && !silver(word) &&
            (s_is_upper(word) || !strcmp(rest, restl))) {
            int known = gold(wl) || silver(wl);
            if (!known) { got_t t = stem_s(wl, tag, stress, ctx); known = t.ok; us_free(&t.ps); }
            if (!known) { got_t t = stem_ed(wl, tag, stress, ctx); known = t.ok; us_free(&t.ps); }
            if (!known) { got_t t = stem_ing(wl, tag, stress, ctx); known = t.ok; us_free(&t.ps); }
            if (known) { free(word); word = strdup(wl); }
        }
        free(noap), free(restl);
    }
    free(wl);
    if (is_known(word)) { g = lookup(word, tag, stress, ctx); free(word); return g; }
    const size_t n = strlen(word);
    if (ends(word, "s'")) {
        char *t = malloc(n + 2);
        snprintf(t, n + 2, "%.*s's", (int)(n - 2), word);
        if (is_known(t)) { g = lookup(t, tag, stress, ctx); free(t), free(word); return g; }
        free(t);
    }
    if (ends(word, "'")) {
        char *t = cut(word, 1);
        if (is_known(t)) { g = lookup(t, tag, stress, ctx); free(t), free(word); return g; }
        free(t);
    }
    g = stem_s(word, tag, stress, ctx);
    if (g.ok) { free(word); return g; }
    g = stem_ed(word, tag, stress, ctx);
    if (g.ok) { free(word); return g; }
    g = stem_ing(word, tag, stress == NO_STRESS ? 0.5 : stress, ctx);
    free(word);
    return g;
}

typedef struct { char **w; int n, cap; } words_t;
static void w_add(words_t *a, const char *s) { if (a->n == a->cap) a->cap = a->cap ? a->cap * 2 : 16, a->w = realloc(a->w, sizeof(char *) * (size_t)a->cap); a->w[a->n++] = strdup(s); }
static void w_free(words_t *a) { for (int i = 0; i < a->n; i++) free(a->w[i]); free(a->w); a->w = NULL, a->n = a->cap = 0; }

static const char *ONES[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
static const char *TENS[] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};

static void below_1000(words_t *o, long long n, int and_before) {
    if (n >= 100) { w_add(o, ONES[n / 100]); w_add(o, "hundred"); n %= 100; if (n) w_add(o, "and"); }
    else if (and_before && n) w_add(o, "and");
    if (n >= 20) { w_add(o, TENS[n / 10]); if (n % 10) w_add(o, ONES[n % 10]); }
    else if (n > 0) w_add(o, ONES[n]);
}

static void cardinal(words_t *o, long long n) {
    if (n < 0) { w_add(o, "minus"); n = -n; }
    if (n == 0) { w_add(o, "zero"); return; }
    static const char *SCALE[] = {"", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion"};
    int groups[8], ng = 0;
    for (long long m = n; m > 0 && ng < 8; m /= 1000) groups[ng++] = (int)(m % 1000);
    for (int g = ng - 1; g >= 0; g--) {
        if (!groups[g]) continue;
        below_1000(o, groups[g], g == 0 && ng > 1 && groups[g] < 100);
        if (g) w_add(o, SCALE[g]);
    }
}

static void ordinal(words_t *o, long long n) {
    cardinal(o, n);
    char *last = o->w[o->n - 1];
    static const char *const MAP[][2] = {{"one", "first"}, {"two", "second"}, {"three", "third"}, {"five", "fifth"}, {"eight", "eighth"},
                                         {"nine", "ninth"}, {"twelve", "twelfth"}};
    for (size_t i = 0; i < sizeof(MAP) / sizeof(MAP[0]); i++)
        if (!strcmp(last, MAP[i][0])) { free(last); o->w[o->n - 1] = strdup(MAP[i][1]); return; }
    const size_t l = strlen(last);
    char *r = malloc(l + 4);
    if (l && last[l - 1] == 'y') snprintf(r, l + 4, "%.*sieth", (int)(l - 1), last);
    else snprintf(r, l + 4, "%sth", last);
    free(last);
    o->w[o->n - 1] = r;
}

static void year(words_t *o, long long v) {
    if (v < 0) v = -v;
    const long long high = v / 100, low = v % 100;
    if (high == 0 || (high % 10 == 0 && low < 10) || high >= 100) { cardinal(o, v); return; }
    cardinal(o, high);
    if (low == 0) w_add(o, "hundred");
    else if (low < 10) { w_add(o, "oh"); cardinal(o, low); }
    else cardinal(o, low);
}

typedef struct tok {
    char *text;
    char tag[8];
    int ws;
    us_t ph;
    int has_ph, rating;
    int is_head, prespace;
    double stress;
    char currency[4];
    char *alias;
} tok_t;

static tok_t tk_new(const char *text, int len, int ws) {
    tok_t t = {0};
    t.text = len < 0 ? strdup(text) : strndup(text, (size_t)len);
    t.ws = ws, t.is_head = 1, t.stress = NO_STRESS;
    return t;
}
static void tk_set(tok_t *t, const char *u8, int rating) { us_free(&t->ph); t->ph = us_from(u8, -1); t->has_ph = 1, t->rating = rating; }

typedef struct { tok_t *t; int n, cap; } toks_t;
static void tks_add(toks_t *a, tok_t t) { if (a->n == a->cap) a->cap = a->cap ? a->cap * 2 : 32, a->t = realloc(a->t, sizeof(tok_t) * (size_t)a->cap); a->t[a->n++] = t; }

static got_t get_number(const char *word0, const char *currency, int is_head);

static int is_currency_word(const char *w) {
    const char *dot = strchr(w, '.');
    if (!dot) return 1;
    if (strchr(dot + 1, '.')) return 0;
    const char *cents = dot + 1;
    if (strlen(cents) < 3) return 1;
    return 0;
}

static const char *cur_unit(const char *cur, int which) {
    if (!strcmp(cur, "$")) return which ? "cent" : "dollar";
    if (!strcmp(cur, "£")) return which ? "pence" : "pound";
    if (!strcmp(cur, "€")) return which ? "cent" : "euro";
    return NULL;
}

static void ext_words(const words_t *ws, us_t *out, int *rating, int *nw) {
    for (int i = 0; i < ws->n; i++) {
        if (!strcmp(ws->w[i], "and")) continue;
        ctx_t c = {-1, 0};
        got_t g = lookup(ws->w[i], NULL, !strcmp(ws->w[i], "point") ? -2 : NO_STRESS, &c);
        if (!g.ok) continue;
        if (*nw) us_push(out, ' ');
        us_cat(out, &g.ps);
        if (g.rating < *rating) *rating = g.rating;
        (*nw)++;
        us_free(&g.ps);
    }
}
static void ext_num(long long v, us_t *out, int *rating, int *nw) { words_t w = {0}; cardinal(&w, v); ext_words(&w, out, rating, nw); w_free(&w); }
static void ext_digit_str(const char *s, us_t *out, int *rating, int *nw) {
    for (const char *p = s; *p; p++) if (c_digit((unsigned char)*p)) ext_num(*p - '0', out, rating, nw);
}

static got_t get_number(const char *word0, const char *currency, int is_head) {
    char *word = strdup(word0), suffix[16] = "";
    {
        size_t n = strlen(word), i = n;
        while (i > 0 && ((word[i - 1] >= 'a' && word[i - 1] <= 'z') || word[i - 1] == '\'')) i--;
        if (i < n && n - i < sizeof(suffix)) { snprintf(suffix, sizeof(suffix), "%s", word + i); word[i] = 0; }
    }
    us_t res = {0};
    int rating = 5, nw = 0;
    if (word[0] == '-') {
        ctx_t c = {-1, 0};
        got_t g = lookup("minus", NULL, NO_STRESS, &c);
        if (g.ok) { us_cat(&res, &g.ps); nw++; if (g.rating < rating) rating = g.rating; }
        us_free(&g.ps);
        memmove(word, word + 1, strlen(word));
    }
    const int ordinal_sfx = !strcmp(suffix, "st") || !strcmp(suffix, "nd") || !strcmp(suffix, "rd") || !strcmp(suffix, "th");
    char *nocomma = malloc(strlen(word) + 1);
    { size_t k = 0; for (const char *p = word; *p; p++) if (*p != ',') nocomma[k++] = *p; nocomma[k] = 0; }
    if (is_digit_str(word) && ordinal_sfx) {
        words_t w = {0};
        ordinal(&w, atoll(word));
        ext_words(&w, &res, &rating, &nw);
        w_free(&w);
    } else if (nw == 0 && strlen(word) == 4 && !cur_unit(currency, 0) && is_digit_str(word)) {
        words_t w = {0};
        year(&w, atoll(word));
        ext_words(&w, &res, &rating, &nw);
        w_free(&w);
    } else if (!is_head && !strchr(word, '.')) {
        const char *num = nocomma;
        if (num[0] == '0' || strlen(num) > 3) ext_digit_str(num, &res, &rating, &nw);
        else if (strlen(num) == 3 && !ends(num, "00")) {
            ext_num(num[0] - '0', &res, &rating, &nw);
            if (num[1] == '0') {
                ctx_t c = {-1, 0};
                got_t g = lookup("O", NULL, -2, &c);
                if (g.ok) { if (nw) us_push(&res, ' '); us_cat(&res, &g.ps); nw++; if (g.rating < rating) rating = g.rating; }
                us_free(&g.ps);
                ext_digit_str(num + 2, &res, &rating, &nw);
            } else {
                ext_num(atoll(num + 1), &res, &rating, &nw);
            }
        } else {
            ext_num(atoll(num), &res, &rating, &nw);
        }
    } else if (strchr(strchr(word, '.') ? strchr(word, '.') + 1 : "", '.') || !is_head) {
        int first = 1;
        char *dup = strdup(nocomma), *save = NULL;
        for (char *part = strtok_r(dup, ".", &save); part; part = strtok_r(NULL, ".", &save)) {
            int other_nonzero = 0;
            for (const char *p = part + 1; *p; p++) if (*p != '0') other_nonzero = 1;
            if (part[0] == '0' || (strlen(part) != 2 && other_nonzero)) ext_digit_str(part, &res, &rating, &nw);
            else ext_num(atoll(part), &res, &rating, &nw);
            first = 0;
        }
        (void)first;
        free(dup);
    } else if (cur_unit(currency, 0) && is_currency_word(word)) {
        long long whole = 0, part = 0;
        int have_part = 0;
        { char *dot = strchr(nocomma, '.'); whole = atoll(nocomma); if (dot) { have_part = 1; part = dot[1] ? atoll(dot + 1) : 0; } }
        long long nums[2] = {whole, part};
        int units[2] = {0, 1}, np = have_part ? 2 : 1, start = 0;
        if (np > 1) { if (nums[1] == 0) np = 1; else if (nums[0] == 0) start = 1; }
        for (int i = start; i < np; i++) {
            if (i > start) {
                ctx_t c = {-1, 0};
                got_t g = lookup("and", NULL, NO_STRESS, &c);
                if (g.ok) { if (nw) us_push(&res, ' '); us_cat(&res, &g.ps); nw++; if (g.rating < rating) rating = g.rating; }
                us_free(&g.ps);
            }
            ext_num(nums[i], &res, &rating, &nw);
            const char *unit = cur_unit(currency, units[i]);
            got_t g;
            ctx_t c = {-1, 0};
            if (llabs(nums[i]) != 1 && strcmp(unit, "pence")) {
                char pl[32];
                snprintf(pl, sizeof(pl), "%ss", unit);
                g = stem_s(pl, NULL, NO_STRESS, &c);
            } else {
                g = lookup(unit, NULL, NO_STRESS, &c);
            }
            if (g.ok) { if (nw) us_push(&res, ' '); us_cat(&res, &g.ps); nw++; if (g.rating < rating) rating = g.rating; }
            us_free(&g.ps);
        }
    } else {
        words_t w = {0};
        if (is_digit_str(word)) cardinal(&w, atoll(word));
        else if (!strchr(word, '.')) { if (ordinal_sfx) ordinal(&w, atoll(nocomma)); else cardinal(&w, atoll(nocomma)); }
        else {
            const char *dot = strchr(nocomma, '.');
            if (nocomma[0] == '.') {
                w_add(&w, "point");
                for (const char *p = dot + 1; *p; p++) w_add(&w, ONES[*p - '0']);
            } else {
                cardinal(&w, atoll(nocomma));
                char buf[64];
                snprintf(buf, sizeof(buf), "%.15g", atof(nocomma));
                const char *fd = strchr(buf, '.');
                if (fd) { w_add(&w, "point"); for (const char *p = fd + 1; *p; p++) if (c_digit((unsigned char)*p)) w_add(&w, ONES[*p - '0']); }
            }
        }
        ext_words(&w, &res, &rating, &nw);
        w_free(&w);
    }
    free(nocomma), free(word);
    if (nw == 0) { us_free(&res); return none(); }
    got_t g = {res, 1, rating};
    if (!strcmp(suffix, "s") || !strcmp(suffix, "'s")) { us_t r = suf_s(&g.ps); us_free(&g.ps); g.ps = r; }
    else if (!strcmp(suffix, "ed") || !strcmp(suffix, "'d")) { us_t r = suf_ed(&g.ps); us_free(&g.ps); g.ps = r; }
    else if (!strcmp(suffix, "ing")) { us_t r = us_dup(&g.ps); us_cat8(&r, "ɪŋ"); us_free(&g.ps); g.ps = r; }
    return g;
}

static int is_number(const char *word0, int is_head) {
    int any = 0;
    for (const char *p = word0; *p; p++) if (c_digit((unsigned char)*p)) any = 1;
    if (!any) return 0;
    char *w = strdup(word0);
    static const char *const SFX[] = {"ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"};
    for (size_t i = 0; i < sizeof(SFX) / sizeof(SFX[0]); i++)
        if (ends(w, SFX[i])) { w[strlen(w) - strlen(SFX[i])] = 0; break; }
    int ok = 1;
    for (int i = 0; w[i] && ok; i++) ok = c_digit((unsigned char)w[i]) || w[i] == ',' || w[i] == '.' || (is_head && i == 0 && w[i] == '-');
    free(w);
    return ok;
}

static got_t lexicon(tok_t *tk, const ctx_t *ctx) {
    char *word = strdup(tk->alias ? tk->alias : tk->text);
    {
        us_t u = us_from(word, -1);
        for (int i = 0; i < u.n; i++) if (u.c[i] == 0x2018 || u.c[i] == 0x2019) u.c[i] = '\'';
        free(word), word = us_u8(&u), us_free(&u);
    }
    const double stress = s_is_lower(word) ? NO_STRESS : s_is_upper(word) ? 2 : 0.5;
    got_t g = get_word(word, tk->tag, stress, ctx);
    if (g.ok) {
        if (tk->currency[0]) {
            ctx_t c = {-1, 0};
            char pl[32];
            snprintf(pl, sizeof(pl), "%ss", cur_unit(tk->currency, 0));
            got_t cu = stem_s(pl, NULL, NO_STRESS, &c);
            if (cu.ok) { us_push(&g.ps, ' '); us_cat(&g.ps, &cu.ps); }
            us_free(&cu.ps);
        }
        us_t r = apply_stress(&g.ps, tk->stress);
        us_free(&g.ps);
        g.ps = r;
        free(word);
        return g;
    }
    us_free(&g.ps);
    if (is_number(word, tk->is_head)) {
        g = get_number(word, tk->currency, tk->is_head);
        if (g.ok) { us_t r = apply_stress(&g.ps, tk->stress); us_free(&g.ps); g.ps = r; }
        free(word);
        return g;
    }
    free(word);
    return none();
}

static int punct1(uint32_t c) {
    static const char *const P = "…,:;!?¿؟¡()[]{}<>_#*&。？！，、；：～·।،۔؛٪'\"”“`‘´’‚„»«「」『』（）〔〕【】《》〈〉§%=—–";
    return in_set(c, P);
}
static int currency_c(uint32_t c) { return in_set(c, "$£€¥฿₽₹₩₪₫₱₲₴₵₸₺₼₾₿"); }

static const jv *special(const char *s) { return g_exc ? jv_get(g_exc, s) : NULL; }

static int find_prefix(const char *s) {
    us_t u = us_from(s, -1);
    int len = 0;
    if (u.n) {
        if (!strncmp(s, "US$", 3)) len = 3;
        else if (u.c[0] == '.' && u.n > 1 && u.c[1] == '.') { int k = 0; while (k < u.n && u.c[k] == '.') k++; len = k; }
        else if (u.c[0] == '+' && !(u.n > 1 && c_digit(u.c[1]))) len = 1;
        else if (punct1(u.c[0]) || currency_c(u.c[0])) { size_t n = 0, cap = 8; char *b = malloc(cap); b[0] = 0; u8_put(&b, &n, &cap, u.c[0]); len = (int)n; free(b); }
    }
    us_free(&u);
    return len;
}

static int find_suffix(const char *s) {
    us_t u = us_from(s, -1);
    const int n = u.n;
    int len_cp = 0;
    for (int i = 0; i < n && !len_cp; i++) {
        const int rest = n - i;
        const uint32_t c = u.c[i], prev = i > 0 ? u.c[i - 1] : 0;
        if (rest >= 2 && c == '.' && u.c[i + 1] == '.') { int all = 1; for (int j = i; j < n; j++) if (u.c[j] != '.') all = 0; if (all) { len_cp = rest; break; } }
        if (rest == 1 && punct1(c) && c != '%' && c != '=' && c != 0xA7) { len_cp = 1; break; }
        if (rest == 2 && (c == '\'' || c == 0x2019) && (u.c[i + 1] == 's' || u.c[i + 1] == 'S')) { len_cp = 2; break; }
        if (rest == 1 && c == '+' && c_digit(prev)) { len_cp = 1; break; }
        if (rest == 1 && c == '.' && i >= 2 && u.c[i - 2] == 0xB0 && in_set(prev, "FfCcKk")) { len_cp = 1; break; }
        if (c_digit(prev) && i > 0) {
            if (rest == 1 && (currency_c(c) || c == '%')) { len_cp = 1; break; }
            if (rest == 3 && !strncmp(s + (strlen(s) - 3), "US$", 3)) { len_cp = 3; break; }
            static const char *const UNITS[] = {"km", "km²", "km³", "dm²", "dm³", "cm²", "cm³", "mm²", "mm³", "m/s", "km/h", "kmh", "mph", "hPa", "mbar"};
            char *tail = NULL;
            { us_t t = {0}; for (int j = i; j < n; j++) us_push(&t, u.c[j]); tail = us_u8(&t); us_free(&t); }
            int unit = 0;
            for (size_t k = 0; k < sizeof(UNITS) / sizeof(UNITS[0]); k++) if (!strcmp(tail, UNITS[k])) unit = 1;
            free(tail);
            if (unit) { len_cp = rest; break; }
        }
        if (rest == 1 && c == '.' && i > 0 && (c_digit(prev) || c_lowerc(prev) || prev == '%' || prev == 0xB2 || prev == '-' || prev == '+' ||
                                               prev == 0x2026 || punct1(prev))) { len_cp = 1; break; }
        if (rest == 1 && c == '.' && i >= 2 && c_upper(prev) && c_upper(u.c[i - 2])) { len_cp = 1; break; }
    }
    int bytes = 0;
    if (len_cp) { us_t t = {0}; for (int j = n - len_cp; j < n; j++) us_push(&t, u.c[j]); char *b = us_u8(&t); bytes = (int)strlen(b); free(b); us_free(&t); }
    us_free(&u);
    return bytes;
}

static int find_infixes(const char *s, int *at, int *len, int max) {
    us_t u = us_from(s, -1);
    int nfound = 0;
    int *byte = malloc(sizeof(int) * (size_t)(u.n + 1));
    { int b = 0; const unsigned char *p = (const unsigned char *)s; for (int i = 0; i < u.n; i++) { byte[i] = b; const int k = *p < 0x80 ? 1 : *p >= 0xF0 ? 4 : *p >= 0xE0 ? 3 : 2; b += k, p += k; } byte[u.n] = b; }
    for (int i = 0; i < u.n && nfound < max;) {
        const uint32_t c = u.c[i], prev = i > 0 ? u.c[i - 1] : 0, next = i + 1 < u.n ? u.c[i + 1] : 0;
        int l = 0;
        if (c == '.' && next == '.') { int k = i; while (k < u.n && u.c[k] == '.') k++; l = k - i; }
        else if (c == 0x2026) l = 1;
        else if (i > 0 && c_digit(prev) && (c == '+' || c == '-' || c == '*' || c == '^') && (c_digit(next) || next == '-')) l = 1;
        else if (i > 0 && c == '.' && (c_lowerc(prev) || punct1(prev)) && (c_upper(next) || in_set(next, "'\"”“`‘´’"))) l = 1;
        else if (i > 0 && c == ',' && c_alpha(prev) && c_alpha(next)) l = 1;
        else if (i > 0 && (c_alpha(prev) || c_digit(prev))) {
            static const char *const H[] = {"---", "--", "——", "-", "–", "—", "~"};
            for (size_t h = 0; h < sizeof(H) / sizeof(H[0]) && !l; h++) {
                us_t hu = us_from(H[h], -1);
                int m = i + hu.n <= u.n;
                for (int j = 0; m && j < hu.n; j++) m = u.c[i + j] == hu.c[j];
                if (m && i + hu.n < u.n && c_alpha(u.c[i + hu.n])) l = hu.n;
                us_free(&hu);
            }
            if (!l && (c == ':' || c == '<' || c == '>' || c == '=' || c == '/') && c_alpha(next)) l = 1;
        }
        if (l && i > 0 && i + l <= u.n) { at[nfound] = byte[i], len[nfound] = byte[i + l] - byte[i], nfound++; i += l; }
        else i++;
    }
    free(byte);
    us_free(&u);
    return nfound;
}

static void add_special_or_word(toks_t *out, const char *s, int ws) {
    const jv *sp = special(s);
    if (sp && sp->t == J_LIST) {
        for (size_t i = 0; i < sp->u.l.n; i++)
            if (sp->u.l.a[i]->t == J_STR) tks_add(out, tk_new(sp->u.l.a[i]->u.s.s, (int)sp->u.l.a[i]->u.s.n, i + 1 == sp->u.l.n ? ws : 0));
        return;
    }
    tks_add(out, tk_new(s, -1, ws));
}

static void split_chunk(toks_t *out, const char *chunk, int ws) {
    if (special(chunk)) { add_special_or_word(out, chunk, ws); return; }
    char *s = strdup(chunk);
    char *pre[64], *suf[64];
    int np = 0, nsf = 0;
    size_t last = (size_t)-1;
    while (*s && strlen(s) != last && np < 63 && nsf < 63) {
        if (special(s)) break;
        last = strlen(s);
        const int pl = find_prefix(s);
        if (pl) {
            if (s[pl] && special(s + pl)) { pre[np++] = strndup(s, (size_t)pl); char *t = strdup(s + pl); free(s); s = t; break; }
        }
        const int sl = find_suffix(s + pl);
        if (sl) {
            const size_t n = strlen(s);
            char *minus = strndup(s, n - (size_t)sl);
            if (minus[0] && special(minus)) { suf[nsf++] = strdup(s + n - (size_t)sl); free(s); s = minus; break; }
            free(minus);
        }
        const size_t n = strlen(s);
        if (pl && sl && (size_t)(pl + sl) <= n) {
            pre[np++] = strndup(s, (size_t)pl), suf[nsf++] = strdup(s + n - (size_t)sl);
            char *t = strndup(s + pl, n - (size_t)pl - (size_t)sl);
            free(s); s = t;
        } else if (pl) {
            pre[np++] = strndup(s, (size_t)pl);
            char *t = strdup(s + pl);
            free(s); s = t;
        } else if (sl) {
            suf[nsf++] = strdup(s + n - (size_t)sl);
            char *t = strndup(s, n - (size_t)sl);
            free(s); s = t;
        }
        if (*s && special(s)) break;
    }
    const int none_after = (nsf == 0);
    for (int i = 0; i < np; i++) { tks_add(out, tk_new(pre[i], -1, 0)); free(pre[i]); }
    if (*s) {
        if (special(s)) add_special_or_word(out, s, none_after ? ws : 0);
        else {
            int at[64], len[64];
            const int nf = find_infixes(s, at, len, 64);
            int from = 0;
            for (int k = 0; k < nf; k++) {
                if (at[k] > from) tks_add(out, tk_new(s + from, at[k] - from, 0));
                tks_add(out, tk_new(s + at[k], len[k], 0));
                from = at[k] + len[k];
            }
            tks_add(out, tk_new(s + from, -1, none_after ? ws : 0));
        }
    }
    for (int i = nsf - 1; i >= 0; i--) { tks_add(out, tk_new(suf[i], -1, i == 0 ? ws : 0)); free(suf[i]); }
    free(s);
}

static void tokenize(const char *text, toks_t *out) {
    const char *p = text;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    while (*p) {
        const char *e = p;
        while (*e && *e != ' ' && *e != '\t' && *e != '\n' && *e != '\r') e++;
        char *chunk = strndup(p, (size_t)(e - p));
        const int ws = *e != 0;
        split_chunk(out, chunk, ws);
        free(chunk);
        p = e;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    }
}

static int in_list(const char *w, const char *const *l) { for (; *l; l++) if (!strcmp(w, *l)) return 1; return 0; }

static void tag_all(toks_t *ts) {
    static const char *const DT[] = {"the", "a", "an", "this", "that", "these", "those", "every", "each", "another", "some", "any", "no",
                                     "either", "neither", "whatever", "which", NULL};
    static const char *const PDT[] = {"all", "both", "half", "such", NULL};
    static const char *const PRP[] = {"i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them", "myself", "yourself",
                                      "himself", "herself", "itself", "ourselves", "themselves", "yourselves", "one", NULL};
    static const char *const PRPS[] = {"my", "your", "his", "its", "our", "their", NULL};
    static const char *const IN[] = {"of", "in", "on", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during",
                                     "before", "after", "above", "below", "from", "up", "down", "out", "off", "over", "under", "than",
                                     "as", "if", "because", "while", "although", "though", "since", "until", "unless", "whether", "upon",
                                     "toward", "towards", "among", "within", "without", "across", "beside", "besides", "behind", "beyond",
                                     "near", "like", "per", "via", "despite", "except", "onto", "throughout", "till", "amongst", "whilst",
                                     "unto", "that", NULL};
    static const char *const CC[] = {"and", "or", "but", "nor", "&", "yet", NULL};
    static const char *const MD[] = {"can", "could", "may", "might", "must", "shall", "should", "will", "would", "ca", "wo", "sha", "'ll", "'d", NULL};
    static const char *const WP[] = {"who", "whom", "what", NULL};
    static const char *const WRB[] = {"how", "when", "where", "why", "whenever", "wherever", NULL};
    static const char *const RB[] = {"not", "n't", "never", "very", "too", "also", "just", "only", "even", "still", "already", "often",
                                     "always", "sometimes", "here", "now", "then", "again", "ever", "quite", "rather", "almost", "soon",
                                     "perhaps", "indeed", "however", "therefore", "thus", "else", "once", "yet", "so", "much", "more",
                                     "most", "less", "least", "well", "far", "away", "back", "together", "instead", "certainly", NULL};
    static const char *const BE[] = {"is", "am", "are", "was", "were", "be", "been", "being", "'s", "'re", "'m", NULL};
    for (int i = 0; i < ts->n; i++) {
        tok_t *t = &ts->t[i];
        char *lw = s_lower(t->text);
        const char *prev = i > 0 ? ts->t[i - 1].tag : "";
        us_t u = us_from(t->text, -1);
        const uint32_t c0 = u.n ? u.c[0] : 0;
        const char *tag = "NN";
        if (u.n == 1 && (c0 == '.' || c0 == '!' || c0 == '?')) tag = ".";
        else if (!strcmp(t->text, ",")) tag = ",";
        else if (!strcmp(t->text, "-") && i > 0 && !ts->t[i - 1].ws && !t->ws) tag = "HYPH";
        else if (!strcmp(t->text, ":") || !strcmp(t->text, ";") || !strcmp(t->text, "-") || !strcmp(t->text, "--") || c0 == 0x2014 ||
                 c0 == 0x2013 || !strcmp(t->text, "...") || c0 == 0x2026)
            tag = ":";
        else if (c0 == 0x201C || c0 == 0x60) tag = "``";
        else if (c0 == 0x201D) tag = "''";
        else if (!strcmp(t->text, "\"")) {
            const int opening = i == 0 || ts->t[i - 1].ws;
            tag = opening ? "``" : "''";
        } else if (!strcmp(t->text, "(") || !strcmp(t->text, "[") || !strcmp(t->text, "{")) tag = "-LRB-";
        else if (!strcmp(t->text, ")") || !strcmp(t->text, "]") || !strcmp(t->text, "}")) tag = "-RRB-";
        else if (u.n == 1 && currency_c(c0)) tag = "$";
        else if (!strcmp(t->text, "#")) tag = "#";
        else if (!strcmp(t->text, "%")) tag = "NN";
        else if (strchr(t->text, '@') || strstr(t->text, "://") || !strncasecmp(t->text, "www.", 4)) tag = "ADD";
        else if (is_number(t->text, 1) || (u.n && c_digit(c0))) tag = "CD";
        else if (in_list(lw, CC)) tag = "CC";
        else if (!strcmp(lw, "to")) tag = "TO";
        else if (in_list(lw, MD)) tag = "MD";
        else if (!strcmp(lw, "there") && i + 1 < ts->n) { char *nx = s_lower(ts->t[i + 1].text); tag = in_list(nx, BE) ? "EX" : "RB"; free(nx); }
        else if (in_list(lw, WP)) tag = "WP";
        else if (!strcmp(lw, "whose")) tag = "WP$";
        else if (in_list(lw, WRB)) tag = "WRB";
        else if (!strcmp(lw, "'s")) tag = (!strcmp(prev, "PRP") || !strcmp(prev, "EX") || !strcmp(prev, "WP") || !strcmp(prev, "DT")) ? "VBZ" : "POS";
        else if (in_list(lw, PDT) && i + 1 < ts->n) { char *nx = s_lower(ts->t[i + 1].text); tag = in_list(nx, DT) || in_list(nx, PRPS) ? "PDT" : "DT"; free(nx); }
        else if (in_list(lw, DT)) tag = "DT";
        else if (in_list(lw, PRPS)) tag = "PRP$";
        else if (!strcmp(lw, "her")) {
            int next_word = 0;
            if (i + 1 < ts->n) { us_t nx = us_from(ts->t[i + 1].text, -1); next_word = nx.n && c_alpha(nx.c[0]); us_free(&nx); }
            tag = next_word ? "PRP$" : "PRP";
        }
        else if (in_list(lw, PRP)) tag = "PRP";
        else if (in_list(lw, IN)) tag = "IN";
        else if (in_list(lw, RB)) tag = "RB";
        else if (!strcmp(lw, "is") || !strcmp(lw, "has") || !strcmp(lw, "does")) tag = "VBZ";
        else if (!strcmp(lw, "am") || !strcmp(lw, "are") || !strcmp(lw, "'re") || !strcmp(lw, "'m") || !strcmp(lw, "have") || !strcmp(lw, "do") || !strcmp(lw, "'ve")) tag = "VBP";
        else if (!strcmp(lw, "was") || !strcmp(lw, "were") || !strcmp(lw, "had") || !strcmp(lw, "did")) tag = "VBD";
        else if (!strcmp(lw, "be")) tag = "VB";
        else if (!strcmp(lw, "been")) tag = "VBN";
        else if (!strcmp(lw, "being")) tag = "VBG";
        else if (c_upper(c0) && i > 0 && strcmp(prev, ".") && strcmp(prev, "``")) tag = "NNP";
        else if (u.n > 1 && s_is_upper(t->text) && s_isalpha(t->text)) tag = "NNP";
        else {
            const size_t l = strlen(lw);
            const int after_aux = !strcmp(prev, "MD") || !strcmp(prev, "TO");
            const int after_have = i > 0 && (!strcmp(ts->t[i - 1].text, "have") || !strcmp(ts->t[i - 1].text, "has") || !strcmp(ts->t[i - 1].text, "had") ||
                                             !strcmp(prev, "VBZ") || !strcmp(prev, "VBD") || !strcmp(prev, "VBP") || !strcmp(prev, "VBN") || !strcmp(prev, "RB"));
            const int after_det = !strcmp(prev, "DT") || !strcmp(prev, "PRP$") || !strcmp(prev, "JJ") || !strcmp(prev, "POS") || !strcmp(prev, "CD") || !strcmp(prev, "PDT");
            const int after_subj = !strcmp(prev, "PRP") || !strcmp(prev, "NNP") || !strcmp(prev, "NNS") || !strcmp(prev, "WP") || !strcmp(prev, "EX");
            char *pw = i > 0 ? s_lower(ts->t[i - 1].text) : strdup("");
            const int after_please = !strcmp(pw, "please");
            const int after_be = !strcmp(pw, "is") || !strcmp(pw, "was") || !strcmp(pw, "were") || !strcmp(pw, "are") || !strcmp(pw, "am") ||
                                 !strcmp(pw, "be") || !strcmp(pw, "been") || !strcmp(pw, "seem") || !strcmp(pw, "seems") || !strcmp(pw, "seemed");
            free(pw);
            if (after_aux || after_please) tag = "VB";
            else if (after_be && !(l > 4 && ends(lw, "ing")) && !(l > 3 && ends(lw, "ed"))) tag = "JJ";
            else if (l > 2 && ends(lw, "ly")) tag = "RB";
            else if (l > 4 && ends(lw, "ing")) tag = "VBG";
            else if (l > 3 && ends(lw, "ed")) tag = after_have ? "VBN" : after_det ? "JJ" : "VBD";
            else if (after_det) tag = "NN";
            else if (after_subj) tag = l > 2 && ends(lw, "s") && strcmp(prev, "PRP") && strcmp(prev, "NNS") ? "VBZ" : "VBP";
            else if (l > 3 && ends(lw, "s") && !ends(lw, "ss")) tag = "NNS";
        }
        snprintf(t->tag, sizeof(t->tag), "%s", tag);
        us_free(&u);
        free(lw);
    }
    for (int i = 0; i < ts->n; i++) {
        tok_t *t = &ts->t[i];
        if (strcasecmp(t->text, "that")) continue;
        const char *nx = i + 1 < ts->n ? ts->t[i + 1].tag : ".", *pv = i > 0 ? ts->t[i - 1].tag : "";
        const int nx_noun = !strcmp(nx, "NN") || !strcmp(nx, "NNS") || !strcmp(nx, "JJ") || !strcmp(nx, "JJR") || !strcmp(nx, "JJS");
        const int nx_verb = !strncmp(nx, "VB", 2) || !strcmp(nx, "MD");
        const int nx_end = !strcmp(nx, ".") || !strcmp(nx, ",") || !strcmp(nx, ":") || !strcmp(nx, "''");
        const int pv_noun = !strcmp(pv, "NN") || !strcmp(pv, "NNS") || !strcmp(pv, "NNP");
        const char *tag = nx_noun ? "DT" : (nx_verb && pv_noun) ? "WDT" : (nx_verb || nx_end) ? "DT" : "IN";
        snprintf(t->tag, sizeof(t->tag), "%s", tag);
    }
}

static int subtok_at(const us_t *u, int i) {
    const int n = u->n;
#define APOS(c) ((c) == '\'' || (c) == 0x2018 || (c) == 0x2019)
    if (i == 0 && APOS(u->c[0])) { int k = 0; while (k < n && APOS(u->c[k])) k++; return k; }
    if (c_upper(u->c[i]) && i + 2 < n && c_upper(u->c[i + 1]) && c_lowerc(u->c[i + 2])) return 1;
    {
        for (int lead = (i == 0 && u->c[0] == '-') ? 1 : 0; lead >= 0; lead--) {
            int k = i + lead, reps = 0;
            for (;;) {
                const int d1 = k < n && c_udigit(u->c[k]), s1 = k + 1 < n && (u->c[k + 1] == ',' || u->c[k + 1] == '.');
                if (d1 && s1 && k + 2 < n && c_udigit(u->c[k + 2])) { k += 3; reps++; continue; }
                if (d1 && k + 1 < n && c_udigit(u->c[k + 1])) { k += 2; reps++; continue; }
                if (k < n && (u->c[k] == ',' || u->c[k] == '.') && k + 1 < n && c_udigit(u->c[k + 1])) { k += 2; reps++; continue; }
                if (d1) { k += 1; reps++; continue; }
                break;
            }
            if (reps) return k - i;
        }
    }
    if (u->c[i] == '-' || u->c[i] == '_') { int k = i; while (k < n && (u->c[k] == '-' || u->c[k] == '_')) k++; return k - i; }
    if (APOS(u->c[i]) && i + 1 < n && APOS(u->c[i + 1])) { int k = i; while (k < n && APOS(u->c[k])) k++; return k - i; }
    {
        for (int k = i; k < n; k++) {
            if (c_lowerc(u->c[k]) && k + 1 < n && c_upper(u->c[k + 1])) return k - i + 1;
            if (!(c_alpha(u->c[k]) || (APOS(u->c[k]) && k + 1 < n && c_alpha(u->c[k + 1])))) break;
        }
    }
    if (c_alpha(u->c[i])) {
        int k = i;
        while (k < n && c_alpha(u->c[k])) k++;
        while (k + 1 < n && APOS(u->c[k]) && c_alpha(u->c[k + 1])) { k += 2; }
        return k - i;
    }
    if (!(u->c[i] == '-' || u->c[i] == '_' || c_alpha(u->c[i]) || APOS(u->c[i]) || c_udigit(u->c[i]))) return 1;
    if (APOS(u->c[i])) { int k = i; while (k < n && APOS(u->c[k])) k++; if (k == n) return k - i; }
    return 0;
#undef APOS
}

typedef struct { int *idx; int n; int is_list; } group_t;

static int is_punct_tag(const char *t) {
    static const char *const P[] = {".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$", "#", "NFP", NULL};
    return in_list(t, P);
}
static int non_quote_punct(uint32_t c) { return in_set(c, ";:,.!?—…"); }
static int puncts(uint32_t c) { return in_set(c, ";:,.!?—…\"“”"); }

static ctx_t token_context(ctx_t ctx, const us_t *ps, int has, const tok_t *tk) {
    ctx_t r = ctx;
    if (has && ps->n) {
        for (int i = 0; i < ps->n; i++) {
            const uint32_t c = ps->c[i];
            if (is_vowel(c) || is_consonant(c) || non_quote_punct(c)) { r.future_vowel = non_quote_punct(c) ? -1 : is_vowel(c) ? 1 : 0; break; }
        }
    }
    r.future_to = !strcmp(tk->text, "to") || !strcmp(tk->text, "To") || (!strcmp(tk->text, "TO") && (!strcmp(tk->tag, "TO") || !strcmp(tk->tag, "IN")));
    return r;
}

static int all_junk(const char *s) { us_t u = us_from(s, -1); int ok = 1; for (int i = 0; i < u.n && ok; i++) ok = in_set(u.c[i], "',-._‘’/"); us_free(&u); return ok; }

static double stress_weight(const us_t *ps) { double w = 0; for (int i = 0; i < ps->n; i++) w += is_diphthong(ps->c[i]) ? 2 : 1; return w; }

static tok_t merged(toks_t *ts, const int *idx, int n) {
    tok_t m = {0};
    size_t len = 0;
    for (int i = 0; i < n; i++) len += strlen(ts->t[idx[i]].text) + 1;
    m.text = calloc(len + 1, 1);
    for (int i = 0; i < n; i++) { strcat(m.text, ts->t[idx[i]].text); if (i + 1 < n && ts->t[idx[i]].ws) strcat(m.text, " "); }
    int best = 0, bw = -1;
    for (int i = 0; i < n; i++) {
        us_t u = us_from(ts->t[idx[i]].text, -1);
        int w = 0;
        for (int j = 0; j < u.n; j++) w += clower(u.c[j]) == u.c[j] ? 1 : 2;
        us_free(&u);
        if (w > bw) bw = w, best = i;
    }
    snprintf(m.tag, sizeof(m.tag), "%s", ts->t[idx[best]].tag);
    m.ws = ts->t[idx[n - 1]].ws, m.is_head = ts->t[idx[0]].is_head, m.prespace = ts->t[idx[0]].prespace;
    double st = NO_STRESS;
    int nst = 0;
    for (int i = 0; i < n; i++) if (ts->t[idx[i]].stress != NO_STRESS) { if (!nst || ts->t[idx[i]].stress != st) nst++; st = ts->t[idx[i]].stress; }
    m.stress = nst == 1 ? st : NO_STRESS;
    for (int i = 0; i < n; i++) if (ts->t[idx[i]].currency[0]) snprintf(m.currency, sizeof(m.currency), "%s", ts->t[idx[i]].currency);
    return m;
}

static void resolve_group(toks_t *ts, const int *g, int n) {
    size_t len = 0;
    for (int i = 0; i < n; i++) len += strlen(ts->t[g[i]].text) + 1;
    char *text = calloc(len + 1, 1);
    for (int i = 0; i < n; i++) { strcat(text, ts->t[g[i]].text); if (i + 1 < n && ts->t[g[i]].ws) strcat(text, " "); }
    int prespace = strchr(text, ' ') || strchr(text, '/');
    if (!prespace) {
        us_t u = us_from(text, -1);
        int kinds = 0;
        for (int i = 0; i < u.n; i++) {
            if (in_set(u.c[i], "',-._‘’/")) continue;
            kinds |= c_alpha(u.c[i]) ? 1 : c_digit(u.c[i]) ? 2 : 4;
        }
        us_free(&u);
        prespace = kinds != 1 && kinds != 2 && kinds != 4 && kinds != 0;
    }
    free(text);
    for (int i = 0; i < n; i++) {
        tok_t *t = &ts->t[g[i]];
        if (!t->has_ph) {
            us_t u = us_from(t->text, -1);
            if (i == n - 1 && u.n == 1 && non_quote_punct(u.c[0])) tk_set(t, t->text, 3);
            else if (all_junk(t->text)) tk_set(t, "", 3);
            us_free(&u);
        } else if (i > 0) t->prespace = prespace;
    }
    if (prespace) return;
    typedef struct { int primary; double weight; int i; } ix_t;
    ix_t ix[64];
    int k = 0;
    for (int i = 0; i < n && k < 64; i++)
        if (ts->t[g[i]].has_ph && ts->t[g[i]].ph.n) ix[k++] = (ix_t){us_has(&ts->t[g[i]].ph, PRIMARY), stress_weight(&ts->t[g[i]].ph), i};
    if (k == 2) {
        us_t u = us_from(ts->t[g[ix[0].i]].text, -1);
        const int one = u.n == 1;
        us_free(&u);
        if (one) { tok_t *t = &ts->t[g[ix[1].i]]; us_t r = apply_stress(&t->ph, -0.5); us_free(&t->ph); t->ph = r; return; }
    }
    int sum = 0;
    for (int i = 0; i < k; i++) sum += ix[i].primary;
    if (k < 2 || sum <= (k + 1) / 2) return;
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0; j--) {
            const ix_t a = ix[j - 1], b = ix[j];
            const int gt = a.primary > b.primary || (a.primary == b.primary && (a.weight > b.weight || (a.weight == b.weight && a.i > b.i)));
            if (gt) { ix[j - 1] = b; ix[j] = a; }
        }
    for (int i = 0; i < k / 2; i++) { tok_t *t = &ts->t[g[ix[i].i]]; us_t r = apply_stress(&t->ph, -0.5); us_free(&t->ph); t->ph = r; }
}

static int run(const char *text, toks_t *ts, char *why, size_t why_len) {
    pthread_once(&g_once, load_all);
    if (!g_ok) { say(why, why_len, "the phonemizer's dictionaries could not be read"); return -1; }
    toks_t raw = {0};
    tokenize(text, &raw);
    tag_all(&raw);
    group_t *words = calloc((size_t)(raw.n * 8 + 8), sizeof(group_t));
    int nw = 0;
    char currency[4] = "";
    for (int i = 0; i < raw.n; i++) {
        tok_t *rt = &raw.t[i];
        us_t u = us_from(rt->text, -1);
        int first = ts->n;
        for (int p = 0; p < u.n;) {
            const int l = subtok_at(&u, p);
            if (!l) { p++; continue; }
            us_t sub = {0};
            for (int j = p; j < p + l; j++) us_push(&sub, u.c[j]);
            char *st = us_u8(&sub);
            us_free(&sub);
            tok_t t = tk_new(st, -1, 0);
            free(st);
            snprintf(t.tag, sizeof(t.tag), "%s", rt->tag);
            tks_add(ts, t);
            p += l;
        }
        us_free(&u);
        if (ts->n == first) continue;
        ts->t[ts->n - 1].ws = rt->ws;
        const int nt = ts->n - first;
        for (int j = 0; j < nt; j++) {
            tok_t *tk = &ts->t[first + j];
            us_t tu = us_from(tk->text, -1);
            int alpha_only = 1;
            for (int q = 0; q < tu.n; q++) if (!(clower(tu.c[q]) >= 'a' && clower(tu.c[q]) <= 'z')) alpha_only = 0;
            if (!strcmp(tk->tag, "$") && cur_unit(tk->text, 0)) { snprintf(currency, sizeof(currency), "%s", tk->text); tk_set(tk, "", 4); }
            else if (!strcmp(tk->tag, ":") && (!strcmp(tk->text, "-") || !strcmp(tk->text, "–"))) tk_set(tk, "—", 3);
            else if (is_punct_tag(tk->tag) && !alpha_only) {
                const char *m = !strcmp(tk->tag, "-LRB-") ? "(" : !strcmp(tk->tag, "-RRB-") ? ")" : !strcmp(tk->tag, "``") ? "“" :
                                !strcmp(tk->tag, "\"\"") || !strcmp(tk->tag, "''") ? "”" : NULL;
                if (m) tk_set(tk, m, 4);
                else { us_t o = {0}; for (int q = 0; q < tu.n; q++) if (puncts(tu.c[q])) us_push(&o, tu.c[q]); char *s8 = us_u8(&o); tk_set(tk, s8, 4); free(s8); us_free(&o); }
            } else if (currency[0]) {
                if (strcmp(tk->tag, "CD")) currency[0] = 0;
                else if (j + 1 == nt && (i + 1 == raw.n || strcmp(raw.t[i + 1].tag, "CD"))) snprintf(tk->currency, sizeof(tk->currency), "%s", currency);
            } else if (j > 0 && j < nt - 1 && !strcmp(tk->text, "2")) {
                us_t a = us_from(ts->t[first + j - 1].text, -1), b = us_from(ts->t[first + j + 1].text, -1);
                if (a.n && b.n && c_alpha(a.c[a.n - 1]) && c_alpha(b.c[0])) tk->alias = strdup("to");
                us_free(&a), us_free(&b);
            }
            us_free(&tu);
            if (tk->alias || tk->has_ph) {
                words[nw].idx = malloc(sizeof(int)), words[nw].idx[0] = first + j, words[nw].n = 1, words[nw].is_list = 0, nw++;
            } else if (nw && words[nw - 1].is_list && !ts->t[words[nw - 1].idx[words[nw - 1].n - 1]].ws) {
                tk->is_head = 0;
                words[nw - 1].idx = realloc(words[nw - 1].idx, sizeof(int) * (size_t)(words[nw - 1].n + 1));
                words[nw - 1].idx[words[nw - 1].n++] = first + j;
            } else {
                words[nw].idx = malloc(sizeof(int)), words[nw].idx[0] = first + j, words[nw].n = 1, words[nw].is_list = !tk->ws, nw++;
            }
        }
    }
    for (int i = 0; i < raw.n; i++) free(raw.t[i].text), us_free(&raw.t[i].ph), free(raw.t[i].alias);
    free(raw.t);
    ctx_t ctx = {-1, 0};
    for (int wi = nw - 1; wi >= 0; wi--) {
        group_t *w = &words[wi];
        if (w->n == 1) {
            tok_t *tk = &ts->t[w->idx[0]];
            if (!tk->has_ph) {
                got_t g = lexicon(tk, &ctx);
                if (g.ok) { us_free(&tk->ph); tk->ph = g.ps; tk->has_ph = 1; tk->rating = g.rating; }
            }
            char *fb = NULL;
            if (!tk->has_ph && ag_g2p_word(tk->text, &fb) == 0) { tk_set(tk, fb, 1); free(fb); }
            ctx = token_context(ctx, &tk->ph, tk->has_ph, tk);
            continue;
        }
        int left = 0, right = w->n, should_fallback = 0;
        while (left < right) {
            int fixed = 0;
            for (int q = left; q < right; q++) if (ts->t[w->idx[q]].alias || ts->t[w->idx[q]].has_ph) fixed = 1;
            got_t g = none();
            tok_t m = {0};
            if (!fixed) { m = merged(ts, w->idx + left, right - left); g = lexicon(&m, &ctx); }
            if (g.ok) {
                tok_t *t0 = &ts->t[w->idx[left]];
                us_free(&t0->ph);
                t0->ph = g.ps, t0->has_ph = 1, t0->rating = g.rating;
                for (int q = left + 1; q < right; q++) tk_set(&ts->t[w->idx[q]], "", g.rating);
                ctx = token_context(ctx, &t0->ph, 1, &m);
                right = left;
                left = 0;
            } else if (left + 1 < right) {
                left++;
            } else {
                right--;
                tok_t *tk = &ts->t[w->idx[right]];
                if (!tk->has_ph) {
                    if (all_junk(tk->text)) tk_set(tk, "", 3);
                    else { should_fallback = 1; free(m.text); break; }
                }
                left = 0;
            }
            free(m.text);
        }
        if (should_fallback) {
            tok_t m = merged(ts, w->idx, w->n);
            char *fb = NULL;
            if (ag_g2p_word(m.text, &fb) == 0) {
                tk_set(&ts->t[w->idx[0]], fb, 1);
                for (int q = 1; q < w->n; q++) tk_set(&ts->t[w->idx[q]], "", 1);
                free(fb);
            }
            free(m.text);
        } else {
            resolve_group(ts, w->idx, w->n);
        }
    }
    toks_t outw = {0};
    for (int wi = 0; wi < nw; wi++) {
        group_t *w = &words[wi];
        tok_t m = w->n == 1 ? (tok_t){0} : merged(ts, w->idx, w->n);
        if (w->n == 1) {
            tok_t *t = &ts->t[w->idx[0]];
            m.text = strdup(t->text), m.ws = t->ws, m.has_ph = t->has_ph, m.ph = us_dup(&t->ph);
            snprintf(m.tag, sizeof(m.tag), "%s", t->tag);
        } else {
            us_t ph = {0};
            int any = 0;
            for (int q = 0; q < w->n; q++) {
                tok_t *t = &ts->t[w->idx[q]];
                if (t->prespace && ph.n && ph.c[ph.n - 1] != ' ' && t->has_ph && t->ph.n) us_push(&ph, ' ');
                if (t->has_ph) us_cat(&ph, &t->ph), any = 1;
                else us_push(&ph, 0xFFFF);
            }
            m.ph = ph, m.has_ph = any;
        }
        for (int q = 0; q < m.ph.n; q++) { if (m.ph.c[q] == 0x27E) m.ph.c[q] = 'T'; else if (m.ph.c[q] == 0x294) m.ph.c[q] = 't'; }
        tks_add(&outw, m);
        free(w->idx);
    }
    free(words);
    for (int i = 0; i < ts->n; i++) free(ts->t[i].text), us_free(&ts->t[i].ph), free(ts->t[i].alias);
    free(ts->t);
    *ts = outw;
    return 0;
}

int ag_phonemize_en(const char *text, char **out, char *why, size_t why_len) {
    toks_t ts = {0};
    if (run(text, &ts, why, why_len) != 0) return -1;
    size_t n = 0, cap = 64;
    char *b = malloc(cap);
    b[0] = 0;
    for (int i = 0; i < ts.n; i++) {
        for (int q = 0; ts.t[i].has_ph && q < ts.t[i].ph.n; q++) if (ts.t[i].ph.c[q] != 0xFFFF) u8_put(&b, &n, &cap, ts.t[i].ph.c[q]);
        if (ts.t[i].ws) u8_put(&b, &n, &cap, ' ');
        free(ts.t[i].text), us_free(&ts.t[i].ph);
    }
    free(ts.t);
    *out = b;
    return 0;
}

int ag_phonemize_en_words(const char *text, char **out, char *why, size_t why_len) {
    toks_t ts = {0};
    if (run(text, &ts, why, why_len) != 0) return -1;
    size_t n = 0, cap = 64;
    char *b = malloc(cap);
    b[0] = 0;
    for (int i = 0; i < ts.n; i++) {
        for (int q = 0; q < ts.t[i].ph.n; q++) if (ts.t[i].ph.c[q] == 0xFFFF) ts.t[i].ph.c[q] = 0x2753;
        char *ph = us_u8(&ts.t[i].ph);
        const size_t need = strlen(ts.t[i].text) + strlen(ph) + 32;
        if (n + need > cap) cap = (n + need) * 2, b = realloc(b, cap);
        n += (size_t)snprintf(b + n, cap - n, "%s\t%s\t%s%s\n", ts.t[i].text, ts.t[i].tag, ts.t[i].has_ph ? ph : "❓", ts.t[i].ws ? " " : "");
        free(ph);
        free(ts.t[i].text), us_free(&ts.t[i].ph);
    }
    free(ts.t);
    *out = b;
    return 0;
}

int ag_phonemize_en_tokens(const char *text, char ***sounds, int **space, int *n, char *why, size_t why_len) {
    toks_t ts = {0};
    if (run(text, &ts, why, why_len) != 0) return -1;
    *sounds = malloc(sizeof(char *) * (size_t)(ts.n ? ts.n : 1));
    *space = malloc(sizeof(int) * (size_t)(ts.n ? ts.n : 1));
    for (int i = 0; i < ts.n; i++) {
        us_t o = {0};
        for (int q = 0; ts.t[i].has_ph && q < ts.t[i].ph.n; q++) if (ts.t[i].ph.c[q] != 0xFFFF) us_push(&o, ts.t[i].ph.c[q]);
        (*sounds)[i] = us_u8(&o), (*space)[i] = ts.t[i].ws;
        us_free(&o), free(ts.t[i].text), us_free(&ts.t[i].ph);
    }
    *n = ts.n;
    free(ts.t);
    return 0;
}

void ag_phonemize_free(char **sounds, int *space, int n) {
    for (int i = 0; sounds && i < n; i++) free(sounds[i]);
    free(sounds), free(space);
}
