#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jinja.h"
#include "peg.h"

typedef struct chunk { struct chunk *next; size_t used, cap, pad; } chunk;
struct jarena { chunk *head; };

jarena *jarena_new(void) { return calloc(1, sizeof(jarena)); }

void jarena_free(jarena *a) {
    if (!a) return;
    for (chunk *c = a->head; c;) { chunk *n = c->next; free(c); c = n; }
    free(a);
}

static void *amem(jarena *a, size_t n) {
    n = (n + 15) & ~(size_t)15;
    chunk *c = a->head;
    if (!c || c->used + n > c->cap) {
        size_t cap = n > ((size_t)1 << 20) ? n : ((size_t)1 << 20);
        c = malloc(sizeof(chunk) + cap);
        if (!c) abort();
        c->next = a->head, c->used = 0, c->cap = cap;
        a->head = c;
    }
    void *p = (char *)(c + 1) + c->used;
    c->used += n;
    memset(p, 0, n);
    return p;
}

static void *amem_raw(jarena *a, size_t n) {
    n = (n + 15) & ~(size_t)15;
    chunk *c = a->head;
    if (!c || c->used + n > c->cap) {
        size_t cap = n > ((size_t)1 << 20) ? n : ((size_t)1 << 20);
        c = malloc(sizeof(chunk) + cap);
        if (!c) abort();
        c->next = a->head, c->used = 0, c->cap = cap;
        a->head = c;
    }
    void *p = (char *)(c + 1) + c->used;
    c->used += n;
    return p;
}

static char *astr(jarena *a, const char *s, size_t n) {
    char *p = amem_raw(a, n + 1);
    if (n) memcpy(p, s, n);
    p[n] = 0;
    return p;
}

void *jarena_alloc(jarena *a, size_t n) { return amem(a, n); }
char *jarena_strndup(jarena *a, const char *s, size_t n) { return astr(a, s, n); }

static _Thread_local jarena *cur;
typedef struct { char *p; size_t n, cap; } sb;
static void sb_put(sb *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 256;
        while (b->n + n + 1 > cap) cap *= 2;
        char *np = amem_raw(cur, cap);
        if (b->n) memcpy(np, b->p, b->n);
        b->p = np, b->cap = cap;
    }
    if (n) memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void sb_puts(sb *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_putc(sb *b, char c) { sb_put(b, &c, 1); }

static jv V_UNDEF = {J_UNDEF, {0}, 0, 0, 0}, V_NONE = {J_NONE, {0}, 0, 0, 0}, V_TRUE = {J_BOOL, {.b = 1}, 0, 0, 0}, V_FALSE = {J_BOOL, {.b = 0}, 0, 0, 0};
jv *jv_undef(void) { return &V_UNDEF; }
jv *jv_none(void) { return &V_NONE; }
jv *jv_bool(int b) { return b ? &V_TRUE : &V_FALSE; }

static jv *jv_new(jarena *a, int t) { jv *v = amem(a, sizeof(jv)); v->t = t; return v; }
jv *jv_int(jarena *a, long long i) { jv *v = jv_new(a, J_INT); v->u.i = i; return v; }
jv *jv_float(jarena *a, double f) { jv *v = jv_new(a, J_FLOAT); v->u.f = f; return v; }
jv *jv_str(jarena *a, const char *s, size_t n) { jv *v = jv_new(a, J_STR); v->u.s.s = astr(a, s, n); v->u.s.n = n; return v; }
static jv *jv_cstr(jarena *a, const char *s) { return jv_str(a, s, strlen(s)); }
jv *jv_list(jarena *a) { return jv_new(a, J_LIST); }
jv *jv_map(jarena *a) { return jv_new(a, J_MAP); }

void jv_push(jarena *a, jv *l, jv *v) {
    if (l->u.l.n == l->u.l.cap) {
        size_t cap = l->u.l.cap ? l->u.l.cap * 2 : 8;
        jv **na = amem(a, sizeof(jv *) * cap);
        if (l->u.l.n) memcpy(na, l->u.l.a, sizeof(jv *) * l->u.l.n);
        l->u.l.a = na, l->u.l.cap = cap;
    }
    l->u.l.a[l->u.l.n++] = v;
}

static uint32_t key_hash(const char *k, size_t n) { uint32_t h = 2166136261u; for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)k[i]) * 16777619u; return h; }

static long map_find(const jv *m, const char *k, size_t kn) {
    if (m->u.m.h) {
        const size_t mask = m->u.m.hcap - 1;
        for (size_t s = key_hash(k, kn) & mask;; s = (s + 1) & mask) {
            const uint32_t at = m->u.m.h[s];
            if (!at) return -1;
            const jv *key = m->u.m.k[at - 1];
            if (key->t == J_STR && key->u.s.n == kn && memcmp(key->u.s.s, k, kn) == 0) return (long)at - 1;
        }
    }
    for (size_t i = 0; i < m->u.m.n; i++)
        if (m->u.m.k[i]->t == J_STR && m->u.m.k[i]->u.s.n == kn && memcmp(m->u.m.k[i]->u.s.s, k, kn) == 0) return (long)i;
    return -1;
}

static void hash_put(jv *m, size_t i) {
    if (m->u.m.k[i]->t != J_STR) return;
    const size_t mask = m->u.m.hcap - 1;
    size_t s = key_hash(m->u.m.k[i]->u.s.s, m->u.m.k[i]->u.s.n) & mask;
    while (m->u.m.h[s]) s = (s + 1) & mask;
    m->u.m.h[s] = (uint32_t)i + 1;
}

static void map_set_raw(jarena *a, jv *m, jv *key, jv *v);
static void map_set(jarena *a, jv *m, jv *key, jv *v) {
    long i = map_find(m, key->u.s.s, key->u.s.n);
    if (i >= 0) { m->u.m.v[i] = v; return; }
    map_set_raw(a, m, key, v);
}
static void map_set_raw(jarena *a, jv *m, jv *key, jv *v) {
    if (m->u.m.n == m->u.m.cap) {
        size_t cap = m->u.m.cap ? m->u.m.cap * 2 : 8;
        jv **nk = amem(a, sizeof(jv *) * cap), **nv = amem(a, sizeof(jv *) * cap);
        if (m->u.m.n) { memcpy(nk, m->u.m.k, sizeof(jv *) * m->u.m.n); memcpy(nv, m->u.m.v, sizeof(jv *) * m->u.m.n); }
        m->u.m.k = nk, m->u.m.v = nv, m->u.m.cap = cap;
    }
    m->u.m.k[m->u.m.n] = key;
    m->u.m.v[m->u.m.n++] = v;
    const size_t n = m->u.m.n;
    if (n >= 16 && (!m->u.m.h || n * 2 > m->u.m.hcap)) {
        size_t hc = 64;
        while (hc < n * 4) hc *= 2;
        m->u.m.h = amem(a, sizeof(uint32_t) * hc), m->u.m.hcap = hc;
        for (size_t k = 0; k < n; k++) hash_put(m, k);
    } else if (m->u.m.h) {
        hash_put(m, n - 1);
    }
}

void jv_set(jarena *a, jv *m, const char *key, jv *v) { map_set(a, m, jv_cstr(a, key), v); }

jv *jv_get(const jv *m, const char *key) {
    if (!m || m->t != J_MAP) return NULL;
    long i = map_find(m, key, strlen(key));
    return i < 0 ? NULL : m->u.m.v[i];
}

void jv_del(jv *m, const char *key) {
    long i = map_find(m, key, strlen(key));
    if (i < 0) return;
    for (size_t j = (size_t)i; j + 1 < m->u.m.n; j++) { m->u.m.k[j] = m->u.m.k[j + 1]; m->u.m.v[j] = m->u.m.v[j + 1]; }
    m->u.m.n--;
    if (m->u.m.h) {
        memset(m->u.m.h, 0, sizeof(uint32_t) * m->u.m.hcap);
        for (size_t k = 0; k < m->u.m.n; k++) hash_put(m, k);
    }
}

jv *jv_copy(jarena *a, const jv *v) {
    if (v->t == J_LIST) {
        jv *l = jv_list(a);
        for (size_t i = 0; i < v->u.l.n; i++) jv_push(a, l, jv_copy(a, v->u.l.a[i]));
        return l;
    }
    if (v->t == J_MAP) {
        jv *m = jv_map(a);
        for (size_t i = 0; i < v->u.m.n; i++)
            if (v->u.m.k[i]->t == J_STR) map_set(a, m, v->u.m.k[i], jv_copy(a, v->u.m.v[i]));
            else map_set_raw(a, m, v->u.m.k[i], jv_copy(a, v->u.m.v[i]));
        return m;
    }
    return (jv *)v;
}

typedef struct { jarena *a; const char *s; size_t n, i; int err; char *why; size_t wl; } jp;

static void jp_fail(jp *p, const char *what) {
    if (!p->err && p->why) snprintf(p->why, p->wl, "the JSON is not well formed at byte %zu: %s", p->i, what);
    p->err = 1;
}
static void jp_ws(jp *p) { while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r')) p->i++; }

static void utf8_put(sb *b, unsigned c) {
    char o[4];
    if (c < 0x80) { o[0] = (char)c; sb_put(b, o, 1); }
    else if (c < 0x800) { o[0] = (char)(0xC0 | (c >> 6)); o[1] = (char)(0x80 | (c & 0x3F)); sb_put(b, o, 2); }
    else if (c < 0x10000) { o[0] = (char)(0xE0 | (c >> 12)); o[1] = (char)(0x80 | ((c >> 6) & 0x3F)); o[2] = (char)(0x80 | (c & 0x3F)); sb_put(b, o, 3); }
    else {
        o[0] = (char)(0xF0 | (c >> 18)); o[1] = (char)(0x80 | ((c >> 12) & 0x3F)); o[2] = (char)(0x80 | ((c >> 6) & 0x3F));
        o[3] = (char)(0x80 | (c & 0x3F));
        sb_put(b, o, 4);
    }
}

static int hex4(const char *s, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static jv *jp_string(jp *p) {
    sb b = {0};
    p->i++;
    size_t j = p->i;
    while (j < p->n && p->s[j] != '"' && p->s[j] != '\\') j++;
    if (j < p->n && p->s[j] == '"') {
        jv *v = jv_str(p->a, p->s + p->i, j - p->i);
        p->i = j + 1;
        return v;
    }
    while (p->i < p->n && p->s[p->i] != '"') {
        if (p->s[p->i] != '\\') {
            size_t k = p->i;
            while (k < p->n && p->s[k] != '"' && p->s[k] != '\\') k++;
            sb_put(&b, p->s + p->i, k - p->i);
            p->i = k;
            continue;
        }
        p->i++;
        if (p->i >= p->n) break;
        char e = p->s[p->i++];
        switch (e) {
            case '"': sb_putc(&b, '"'); break;
            case '\\': sb_putc(&b, '\\'); break;
            case '/': sb_putc(&b, '/'); break;
            case 'b': sb_putc(&b, '\b'); break;
            case 'f': sb_putc(&b, '\f'); break;
            case 'n': sb_putc(&b, '\n'); break;
            case 'r': sb_putc(&b, '\r'); break;
            case 't': sb_putc(&b, '\t'); break;
            case 'u': {
                unsigned c1 = 0, c2 = 0;
                if (p->i + 4 > p->n || hex4(p->s + p->i, &c1)) { jp_fail(p, "a bad \\u escape"); return NULL; }
                p->i += 4;
                if (c1 >= 0xD800 && c1 < 0xDC00 && p->i + 6 <= p->n && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u' &&
                    !hex4(p->s + p->i + 2, &c2) && c2 >= 0xDC00 && c2 < 0xE000) {
                    p->i += 6;
                    c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                }
                utf8_put(&b, c1);
                break;
            }
            default: jp_fail(p, "a bad escape"); return NULL;
        }
    }
    if (p->i >= p->n) { jp_fail(p, "a string never closed"); return NULL; }
    p->i++;
    jv *v = jv_str(p->a, b.p ? b.p : "", b.n);

    return v;
}

static jv *jp_value(jp *p, int depth) {
    if (depth > 256) { jp_fail(p, "nested too deep"); return NULL; }
    jp_ws(p);
    if (p->i >= p->n) { jp_fail(p, "it ends early"); return NULL; }
    char c = p->s[p->i];
    if (c == '"') return jp_string(p);
    if (c == '{') {
        jv *m = jv_map(p->a);
        p->i++;
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == '}') { p->i++; return m; }
        for (;;) {
            jp_ws(p);
            if (p->i >= p->n || p->s[p->i] != '"') { jp_fail(p, "a key is not a string"); return NULL; }
            jv *k = jp_string(p);
            if (!k) return NULL;
            jp_ws(p);
            if (p->i >= p->n || p->s[p->i] != ':') { jp_fail(p, "no ':' after a key"); return NULL; }
            p->i++;
            jv *v = jp_value(p, depth + 1);
            if (!v) return NULL;
            map_set(p->a, m, k, v);
            jp_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == '}') { p->i++; return m; }
            jp_fail(p, "no ',' or '}' in an object");
            return NULL;
        }
    }
    if (c == '[') {
        jv *l = jv_list(p->a);
        p->i++;
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == ']') { p->i++; return l; }
        for (;;) {
            jv *v = jp_value(p, depth + 1);
            if (!v) return NULL;
            jv_push(p->a, l, v);
            jp_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == ']') { p->i++; return l; }
            jp_fail(p, "no ',' or ']' in an array");
            return NULL;
        }
    }
    if (p->n - p->i >= 4 && memcmp(p->s + p->i, "true", 4) == 0) { p->i += 4; return jv_bool(1); }
    if (p->n - p->i >= 5 && memcmp(p->s + p->i, "false", 5) == 0) { p->i += 5; return jv_bool(0); }
    if (p->n - p->i >= 4 && memcmp(p->s + p->i, "null", 4) == 0) { p->i += 4; return jv_none(); }
    if (c == '-' || (c >= '0' && c <= '9')) {
        size_t st = p->i;
        int is_float = 0;
        if (p->s[p->i] == '-') p->i++;
        while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) p->i++;
        if (p->i < p->n && p->s[p->i] == '.') { is_float = 1; p->i++; while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) p->i++; }
        if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
            is_float = 1;
            p->i++;
            if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) p->i++;
            while (p->i < p->n && isdigit((unsigned char)p->s[p->i])) p->i++;
        }
        char num[64];
        size_t len = p->i - st < sizeof(num) - 1 ? p->i - st : sizeof(num) - 1;
        memcpy(num, p->s + st, len);
        num[len] = 0;
        if (!is_float) {
            char *end;
            errno = 0;
            long long i = strtoll(num, &end, 10);
            if (errno == 0) return jv_int(p->a, i);
        }
        return jv_float(p->a, strtod(num, NULL));
    }
    jp_fail(p, "an unexpected character");
    return NULL;
}

jv *jv_from_json(jarena *a, const char *s, size_t n, char *why, size_t why_len) {
    jarena *was = cur;
    cur = a;
    jp p = {a, s, n, 0, 0, why, why_len};
    jv *v = jp_value(&p, 0);
    if (v) {
        jp_ws(&p);
        if (p.i != n) { jp_fail(&p, "something after the value"); v = NULL; }
    }
    cur = was;
    return v;
}

static void float_repr(sb *b, double val, int json) {
    if (isnan(val)) { sb_puts(b, json ? "NaN" : "nan"); return; }
    if (isinf(val)) { sb_puts(b, val < 0 ? (json ? "-Infinity" : "-inf") : (json ? "Infinity" : "inf")); return; }
    double mag = fabs(val);
    if (mag == 0) { sb_puts(b, signbit(val) ? "-0.0" : "0.0"); return; }
    int exp2 = 0;
    const int is_pow2 = frexp(mag, &exp2) == 0.5;
    char digits[40] = {0};
    int exp10 = 0;
    for (int prec = mag < DBL_MIN ? 0 : DBL_DIG - 1; !digits[0] && prec <= 16; prec++) {
        char buf[48], d[40];
        snprintf(buf, sizeof(buf), "%.*e", prec, mag);
        char *e = strchr(buf, 'e');
        int k = 0;
        for (char *q = buf; q < e; q++) if (*q >= '0' && *q <= '9') d[k++] = *q;
        d[k] = 0;
        exp10 = atoi(e + 1);
        char cand[64];
        snprintf(cand, sizeof(cand), "%se%d", d, exp10 - prec);
        if (prec == 16 || strtod(cand, NULL) == mag) { memcpy(digits, d, (size_t)k + 1); break; }
        if (is_pow2 && d[k - 1] != '9') {
            d[k - 1]++;
            snprintf(cand, sizeof(cand), "%se%d", d, exp10 - prec);
            if (strtod(cand, NULL) == mag) { memcpy(digits, d, (size_t)k + 1); break; }
        }
    }
    int n = (int)strlen(digits);
    while (n > 1 && digits[n - 1] == '0') digits[--n] = 0;
    int point = exp10 + 1;
    if (signbit(val)) sb_putc(b, '-');
    if (point > -4 && point <= 16) {
        if (point <= 0) { sb_puts(b, "0."); for (int i = 0; i < -point; i++) sb_putc(b, '0'); sb_puts(b, digits); }
        else if (point >= n) { sb_puts(b, digits); for (int i = 0; i < point - n; i++) sb_putc(b, '0'); sb_puts(b, ".0"); }
        else { sb_put(b, digits, (size_t)point); sb_putc(b, '.'); sb_puts(b, digits + point); }
    } else {
        char e[16];
        sb_putc(b, digits[0]);
        if (n > 1) { sb_putc(b, '.'); sb_puts(b, digits + 1); }
        snprintf(e, sizeof(e), "e%c%02d", exp10 < 0 ? '-' : '+', abs(exp10));
        sb_puts(b, e);
    }
}

static void json_string(sb *b, const char *s, size_t n, int ascii) {
    sb_putc(b, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': sb_puts(b, "\\\""); break;
            case '\\': sb_puts(b, "\\\\"); break;
            case '\b': sb_puts(b, "\\b"); break;
            case '\f': sb_puts(b, "\\f"); break;
            case '\n': sb_puts(b, "\\n"); break;
            case '\r': sb_puts(b, "\\r"); break;
            case '\t': sb_puts(b, "\\t"); break;
            default:
                if (c < 0x20) { char u[8]; snprintf(u, sizeof(u), "\\u%04x", c); sb_puts(b, u); }
                else if (ascii && c >= 0x80) {
                    unsigned cp = 0;
                    int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
                    cp = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
                    for (int k = 1; k < len && i + 1 < n; k++) cp = (cp << 6) | ((unsigned char)s[++i] & 0x3F);
                    char u[16];
                    if (cp >= 0x10000) {
                        cp -= 0x10000;
                        snprintf(u, sizeof(u), "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
                    } else snprintf(u, sizeof(u), "\\u%04x", cp);
                    sb_puts(b, u);
                } else sb_putc(b, (char)c);
        }
    }
    sb_putc(b, '"');
}

typedef struct { int indent, sort, ascii; const char *item_sep, *key_sep; } json_style;

static int key_cmp(const void *x, const void *y) {
    const jv *a = **(jv *const *const *)x, *b = **(jv *const *const *)y;
    size_t n = a->u.s.n < b->u.s.n ? a->u.s.n : b->u.s.n;
    int c = memcmp(a->u.s.s, b->u.s.s, n);
    return c ? c : (a->u.s.n > b->u.s.n) - (a->u.s.n < b->u.s.n);
}

static void json_value(sb *b, const jv *v, int lvl, const json_style *st) {
    char nl[2] = {'\n', 0};
    switch (v->t) {
        case J_UNDEF: case J_NONE: sb_puts(b, "null"); return;
        case J_BOOL: sb_puts(b, v->u.b ? "true" : "false"); return;
        case J_INT: { char s[32]; snprintf(s, sizeof(s), "%lld", v->u.i); sb_puts(b, s); return; }
        case J_FLOAT: float_repr(b, v->u.f, 1); return;
        case J_STR: json_string(b, v->u.s.s, v->u.s.n, st->ascii); return;
        case J_LIST: {
            sb_putc(b, '[');
            if (v->u.l.n) {
                if (st->indent >= 0) sb_puts(b, nl);
                for (size_t i = 0; i < v->u.l.n; i++) {
                    for (int k = 0; k < (lvl + 1) * (st->indent > 0 ? st->indent : 0); k++) sb_putc(b, ' ');
                    json_value(b, v->u.l.a[i], lvl + 1, st);
                    if (i + 1 < v->u.l.n) sb_puts(b, st->item_sep);
                    if (st->indent >= 0) sb_puts(b, nl);
                }
                for (int k = 0; k < lvl * (st->indent > 0 ? st->indent : 0); k++) sb_putc(b, ' ');
            }
            sb_putc(b, ']');
            return;
        }
        case J_MAP: {
            size_t n = v->u.m.n;
            jv ***order = malloc(sizeof(jv **) * (n ? n : 1));
            for (size_t i = 0; i < n; i++) order[i] = &v->u.m.k[i];
            if (st->sort) qsort(order, n, sizeof(*order), key_cmp);
            sb_putc(b, '{');
            if (n) {
                if (st->indent >= 0) sb_puts(b, nl);
                for (size_t i = 0; i < n; i++) {
                    size_t at = (size_t)(order[i] - v->u.m.k);
                    for (int k = 0; k < (lvl + 1) * (st->indent > 0 ? st->indent : 0); k++) sb_putc(b, ' ');
                    json_string(b, v->u.m.k[at]->u.s.s, v->u.m.k[at]->u.s.n, st->ascii);
                    sb_puts(b, st->key_sep);
                    json_value(b, v->u.m.v[at], lvl + 1, st);
                    if (i + 1 < n) sb_puts(b, st->item_sep);
                    if (st->indent >= 0) sb_puts(b, nl);
                }
                for (int k = 0; k < lvl * (st->indent > 0 ? st->indent : 0); k++) sb_putc(b, ' ');
            }
            sb_putc(b, '}');
            free(order);
            return;
        }
        default: sb_puts(b, "null"); return;
    }
}

char *jv_to_json(jarena *a, const jv *v, size_t *len) {
    jarena *was = cur;
    cur = a;
    sb b = {0};
    json_style st = {-1, 0, 0, ", ", ": "};
    json_value(&b, v, 0, &st);
    char *s = astr(a, b.p ? b.p : "", b.n);
    if (len) *len = b.n;
    cur = was;
    return s;
}

char *jv_dump(jarena *a, const jv *v, size_t *len) {
    jarena *was = cur;
    cur = a;
    sb b = {0};
    json_style st = {-1, 0, 0, ",", ":"};
    json_value(&b, v, 0, &st);
    char *s = astr(a, b.p ? b.p : "", b.n);
    if (len) *len = b.n;
    cur = was;
    return s;
}

enum { T_TEXT, T_OPEN_EXPR, T_CLOSE_EXPR, T_OPEN_STMT, T_CLOSE_STMT, T_COMMENT, T_NAME, T_STR, T_INT, T_FLOAT, T_OP, T_EOF };

typedef struct { int t, line; const char *s; size_t n; long long i; double f; } tok;
typedef struct { tok *a; size_t n, cap; } toks;

typedef struct {
    jarena *a;
    jmp_buf jb;
    char *why;
    size_t wl;
} jerr;

static void jfail(jerr *e, int line, const char *fmt, ...) {
    if (e->why && e->wl) {
        int k = snprintf(e->why, e->wl, "the chat template, line %d: ", line);
        va_list ap;
        va_start(ap, fmt);
        if (k >= 0 && (size_t)k < e->wl) vsnprintf(e->why + k, e->wl - (size_t)k, fmt, ap);
        va_end(ap);
    }
    longjmp(e->jb, 1);
}

static void tok_push(jerr *e, toks *ts, tok t) {
    if (ts->n == ts->cap) {
        size_t cap = ts->cap ? ts->cap * 2 : 256;
        tok *na = amem(e->a, sizeof(tok) * cap);
        if (ts->n) memcpy(na, ts->a, sizeof(tok) * ts->n);
        ts->a = na, ts->cap = cap;
    }
    ts->a[ts->n++] = t;
}

static int line_at(const char *src, size_t pos) {
    int l = 1;
    for (size_t i = 0; i < pos; i++) l += src[i] == '\n';
    return l;
}

static void lex(jerr *e, const char *src0, size_t len0, toks *ts) {
    char *src = amem(e->a, len0 + 1);
    size_t len = 0;
    for (size_t i = 0; i < len0; i++) {
        if (src0[i] == '\r') { src[len++] = '\n'; if (i + 1 < len0 && src0[i + 1] == '\n') i++; continue; }
        src[len++] = src0[i];
    }
    if (len0 && src0[len0 - 1] == '\n' && len) len--;
    src[len] = 0;
#define AT(p) ((p) < len ? src[p] : '\0')
    size_t pos = 0;
    int curly = 0;
    while (pos < len) {
        int last = ts->n ? ts->a[ts->n - 1].t : T_CLOSE_STMT;
        if (last == T_CLOSE_STMT || last == T_CLOSE_EXPR || last == T_COMMENT) {
            int rstrip = 0, can_rm_nl = 0;
            if (pos > 3) {
                char c0 = src[pos - 3], c1 = src[pos - 2], c2 = src[pos - 1];
                rstrip = c0 == '-' && (c1 == '%' || c1 == '}' || c1 == '#') && c2 == '}';
                can_rm_nl = (c1 == '#' || c1 == '%' || c1 == '-') && c2 == '}';
            }
            size_t start = pos, end = pos;
            while (pos < len && !(src[pos] == '{' && (AT(pos + 1) == '%' || AT(pos + 1) == '{' || AT(pos + 1) == '#'))) end = ++pos;
            if (AT(pos) == '{' && (AT(pos + 1) == '%' || AT(pos + 1) == '#' || AT(pos + 1) == '-')) {
                size_t cur = end;
                while (cur > start) {
                    char c = src[cur - 1];
                    if (cur == 1) { end = 0; break; }
                    if (c == '\n') { end = cur; break; }
                    if (!isspace((unsigned char)c)) break;
                    --cur;
                }
            }
            const char *t = src + start;
            size_t tn = end > start ? end - start : 0;
            if (can_rm_nl && tn && t[0] == '\n') t++, tn--;
            if (rstrip) while (tn && strchr(" \t\r\n", t[0])) t++, tn--;
            int lstrip_cur = AT(pos) == '{' && (AT(pos + 1) == '{' || AT(pos + 1) == '%' || AT(pos + 1) == '#') && AT(pos + 2) == '-';
            if (lstrip_cur) while (tn && strchr(" \t\r\n", t[tn - 1])) tn--;
            if (tn) {
                tok k = {T_TEXT, line_at(src, start), t, tn, 0, 0};
                tok_push(e, ts, k);
                continue;
            }
            if (pos >= len) break;
        }
        int line = line_at(src, pos);
        if (src[pos] == '{' && AT(pos + 1) == '#') {
            size_t q = pos + 2;
            while (q + 1 < len && !(src[q] == '#' && src[q + 1] == '}')) q++;
            if (q + 1 >= len) jfail(e, line, "a comment never closed");
            tok k = {T_COMMENT, line, NULL, 0, 0, 0};
            tok_push(e, ts, k);
            pos = q + 2;
            continue;
        }
        if (src[pos] == '-' && (last == T_OPEN_EXPR || last == T_OPEN_STMT)) pos++;
        while (pos < len && isspace((unsigned char)src[pos])) pos++;
        if (pos >= len) break;
        char c = src[pos];
        tok k = {T_OP, line, src + pos, 1, 0, 0};
        if (c == '{' && AT(pos + 1) == '{') { k.t = T_OPEN_EXPR; k.n = 2; pos += 2; curly = 0; tok_push(e, ts, k); continue; }
        if (c == '{' && AT(pos + 1) == '%') { k.t = T_OPEN_STMT; k.n = 2; pos += 2; tok_push(e, ts, k); continue; }
        if (c == '-' && ((AT(pos + 1) == '%' || AT(pos + 1) == '}') && AT(pos + 2) == '}')) { pos++; continue; }
        if (c == '%' && AT(pos + 1) == '}') { k.t = T_CLOSE_STMT; k.n = 2; pos += 2; tok_push(e, ts, k); continue; }
        if (c == '}' && AT(pos + 1) == '}' && curly == 0) { k.t = T_CLOSE_EXPR; k.n = 2; pos += 2; tok_push(e, ts, k); continue; }
        if (c == '\'' || c == '"') {
            sb b = {0};
            pos++;
            while (pos < len && src[pos] != c) {
                char ch = src[pos++];
                if (ch == '\\' && pos < len) {
                    char x = src[pos++];
                    switch (x) {
                        case 'n': sb_putc(&b, '\n'); break;
                        case 't': sb_putc(&b, '\t'); break;
                        case 'r': sb_putc(&b, '\r'); break;
                        case 'b': sb_putc(&b, '\b'); break;
                        case 'f': sb_putc(&b, '\f'); break;
                        case 'v': sb_putc(&b, '\v'); break;
                        case '\\': sb_putc(&b, '\\'); break;
                        case '\'': sb_putc(&b, '\''); break;
                        case '"': sb_putc(&b, '"'); break;
                        case 'x': {
                            unsigned v = 0;
                            for (int h = 0; h < 2; h++) {
                                const char d = AT(pos + h);
                                if (!isxdigit((unsigned char)d)) jfail(e, line, "invalid hexadecimal escape");
                                v = v * 16 + (unsigned)(isdigit((unsigned char)d) ? d - '0' : tolower((unsigned char)d) - 'a' + 10);
                            }
                            pos += 2;
                            if (v < 0x80) sb_putc(&b, (char)v);
                            else { sb_putc(&b, (char)(0xC0 | (v >> 6))); sb_putc(&b, (char)(0x80 | (v & 0x3F))); }
                            break;
                        }
                        default: jfail(e, line, "unknown escape character \\%c", x);
                    }
                } else sb_putc(&b, ch);
            }
            if (pos >= len) { jfail(e, line, "a string never closed"); }
            pos++;
            k.t = T_STR;
            k.s = astr(e->a, b.p ? b.p : "", b.n);
            k.n = b.n;

            tok_push(e, ts, k);
            continue;
        }
        if (isdigit((unsigned char)c)) {
            size_t st = pos;
            int fl = 0;
            while (pos < len && isdigit((unsigned char)src[pos])) pos++;
            if (AT(pos) == '.' && isdigit((unsigned char)AT(pos + 1))) { fl = 1; pos++; while (pos < len && isdigit((unsigned char)src[pos])) pos++; }
            char num[64];
            size_t nl = pos - st < 63 ? pos - st : 63;
            memcpy(num, src + st, nl);
            num[nl] = 0;
            if (fl) { k.t = T_FLOAT; k.f = strtod(num, NULL); }
            else { k.t = T_INT; k.i = strtoll(num, NULL, 10); }
            k.s = src + st, k.n = pos - st;
            tok_push(e, ts, k);
            continue;
        }
        if (isalpha((unsigned char)c) || c == '_') {
            size_t st = pos;
            while (pos < len && (isalnum((unsigned char)src[pos]) || src[pos] == '_')) pos++;
            k.t = T_NAME, k.s = astr(e->a, src + st, pos - st), k.n = pos - st;
            tok_push(e, ts, k);
            continue;
        }
        static const char *two[] = {"==", "!=", "<=", ">=", "//", "**"};
        for (size_t i = 0; i < sizeof(two) / sizeof(two[0]); i++)
            if (c == two[i][0] && AT(pos + 1) == two[i][1]) { k.n = 2; break; }
        if (k.n == 1 && !strchr("+-*/%~<>=()[]{}.,:|", c)) jfail(e, line, "an unexpected character '%c'", c);
        k.s = astr(e->a, src + pos, k.n);
        pos += k.n;
        if (k.n == 1 && c == '{') curly++;
        else if (k.n == 1 && c == '}' && curly > 0) curly--;
        tok_push(e, ts, k);
    }
    tok k = {T_EOF, line_at(src, len), NULL, 0, 0, 0};
    tok_push(e, ts, k);
#undef AT
}

enum {
    S_TEXT, S_COMMENT, S_IF, S_FOR, S_SET, S_MACRO, S_BREAK, S_CONTINUE, S_CALL_BLOCK, S_FILTER_BLOCK, S_NOOP,
    E_ID, E_INT, E_FLOAT, E_STR, E_ARRAY, E_TUPLE, E_OBJECT, E_MEMBER, E_SLICE, E_CALL, E_FILTER, E_TEST, E_UNARY, E_BINARY,
    E_CHAIN, E_TERNARY, E_SELECT, E_KWARG, E_SPREAD, E_BLANK,
};
enum { OP_ADD, OP_SUB, OP_CAT, OP_MUL, OP_DIV, OP_FLOORDIV, OP_MOD, OP_EQ, OP_NE, OP_LT, OP_GT, OP_LE, OP_GE, OP_IN, OP_NOTIN, OP_AND,
       OP_OR, OP_NOT, OP_NEG, OP_POS };
static const char *const OP_TEXT[] = {"+", "-", "~", "*", "/", "//", "%", "==", "!=", "<", ">", "<=", ">=", "in", "not in", "and", "or",
                                      "not", "-", "+"};

typedef struct jnode jnode;
typedef struct { jnode **a; size_t n, cap; } nlist;
struct jnode {
    int t, line, op;
    int flag;
    jv *lit;
    const char *name;
    jnode *x, *y, *z;
    nlist a, b;
    int *ops;
};

typedef struct { jerr *e; toks ts; size_t i; int depth; } parser;

static jnode *nnew(parser *p, int t) {
    jnode *n = amem(p->e->a, sizeof(jnode));
    n->t = t;
    n->line = p->ts.a[p->i < p->ts.n ? p->i : p->ts.n - 1].line;
    return n;
}
static void nl_push(parser *p, nlist *l, jnode *n) {
    if (l->n == l->cap) {
        size_t cap = l->cap ? l->cap * 2 : 8;
        jnode **na = amem(p->e->a, sizeof(jnode *) * cap);
        if (l->n) memcpy(na, l->a, sizeof(jnode *) * l->n);
        l->a = na, l->cap = cap;
    }
    l->a[l->n++] = n;
}

static tok *peek_at(parser *p, size_t k) { size_t i = p->i + k; return &p->ts.a[i < p->ts.n ? i : p->ts.n - 1]; }
static tok *peek(parser *p) { return peek_at(p, 0); }
static tok *next(parser *p) { tok *t = &p->ts.a[p->i]; if (t->t != T_EOF) p->i++; return t; }
static int is_op(parser *p, const char *op) { tok *t = peek(p); return t->t == T_OP && t->n == strlen(op) && memcmp(t->s, op, t->n) == 0; }
static int is_ident(parser *p, const char *nm) { tok *t = peek(p); return t->t == T_NAME && strcmp(t->s, nm) == 0; }
static int tok_is(const tok *t, const char *const *set) {
    if (t->t != T_OP) return 0;
    for (; *set; set++) if (t->n == strlen(*set) && memcmp(t->s, *set, t->n) == 0) return 1;
    return 0;
}
static const char *const ADDITIVE[] = {"+", "-", "~", NULL}, *const MULTIPLICATIVE[] = {"*", "/", "//", "%", NULL},
                        *const COMPARISON[] = {"==", "!=", "<", ">", "<=", ">=", NULL};
static void expect_op(parser *p, const char *op, const char *say) { if (!is_op(p, op)) jfail(p->e, peek(p)->line, "%s", say); next(p); }
static void expect_close(parser *p) { if (peek(p)->t != T_CLOSE_STMT) jfail(p->e, peek(p)->line, "Expected %%}"); next(p); }
static void expect_ident(parser *p, const char *nm) {
    if (!is_ident(p, nm)) jfail(p->e, peek(p)->line, "Expected identifier: %s", nm);
    next(p);
}
static int is_statement(parser *p, const char *const *names) {
    if (peek(p)->t != T_OPEN_STMT) return 0;
    tok *k = peek_at(p, 1);
    if (k->t != T_NAME) return 0;
    for (; *names; names++) if (!strcmp(k->s, *names)) return 1;
    return 0;
}
#define JINJA_RECURSIVE_LIMIT 256
static void guard_in(parser *p) { if (++p->depth > JINJA_RECURSIVE_LIMIT) jfail(p->e, peek(p)->line, "the template is nested too deep"); }
static void guard_out(parser *p) { p->depth--; }

static jnode *parse_any(parser *p);
static jnode *parse_expression(parser *p);
static jnode *parse_logical_or(parser *p);
static jnode *parse_unary(parser *p);
static jnode *parse_primary(parser *p);
static jnode *parse_call(parser *p, jnode *callee);
static jnode *parse_member(parser *p, jnode *object);
static void parse_args(parser *p, nlist *args, int allow_spread);

static void parse_until(parser *p, nlist *body, const char *const *names) {
    while (!is_statement(p, names)) {
        if (peek(p)->t == T_EOF) jfail(p->e, peek(p)->line, "the template ends inside a block ('%s' expected)", names[0]);
        nl_push(p, body, parse_any(p));
    }
}

static jnode *parse_expression_sequence(parser *p, int primary) {
    jnode *first = primary ? parse_primary(p) : parse_expression(p);
    if (!is_op(p, ",")) return first;
    jnode *t = nnew(p, E_TUPLE);
    nl_push(p, &t->a, first);
    while (is_op(p, ",")) {
        next(p);
        nl_push(p, &t->a, primary ? parse_primary(p) : parse_expression(p));
    }
    return t;
}

static jnode *parse_if_statement(parser *p) {
    static const char *const ends[] = {"elif", "else", "endif", NULL}, *const endif[] = {"endif", NULL}, *const elif[] = {"elif", NULL},
                             *const els[] = {"else", NULL};
    jnode *n = nnew(p, S_IF);
    n->x = parse_expression(p);
    expect_close(p);
    parse_until(p, &n->a, ends);
    if (is_statement(p, elif)) {
        next(p), next(p);
        guard_in(p);
        nl_push(p, &n->b, parse_if_statement(p));
        guard_out(p);
    } else if (is_statement(p, els)) {
        next(p), next(p);
        expect_close(p);
        parse_until(p, &n->b, endif);
    }
    return n;
}

static jnode *parse_jinja_statement(parser *p) {
    next(p);
    tok *t = peek(p);
    if (t->t != T_NAME) jfail(p->e, t->line, "Unknown statement");
    const char *name = next(p)->s;
    jnode *n;
    if (!strcmp(name, "set")) {
        static const char *const endset[] = {"endset", NULL};
        n = nnew(p, S_SET);
        n->x = parse_expression_sequence(p, 0);
        if (is_op(p, "=")) {
            next(p);
            n->y = parse_expression_sequence(p, 0);
        } else {
            expect_close(p);
            parse_until(p, &n->a, endset);
            next(p);
            expect_ident(p, "endset");
        }
        expect_close(p);
    } else if (!strcmp(name, "if")) {
        n = parse_if_statement(p);
        next(p);
        expect_ident(p, "endif");
        expect_close(p);
    } else if (!strcmp(name, "macro")) {
        static const char *const endmacro[] = {"endmacro", NULL};
        n = nnew(p, S_MACRO);
        n->x = parse_primary(p);
        parse_args(p, &n->a, 0);
        expect_close(p);
        parse_until(p, &n->b, endmacro);
        next(p);
        expect_ident(p, "endmacro");
        expect_close(p);
    } else if (!strcmp(name, "for")) {
        static const char *const ends[] = {"endfor", "else", NULL}, *const endfor[] = {"endfor", NULL}, *const els[] = {"else", NULL};
        n = nnew(p, S_FOR);
        n->x = parse_expression_sequence(p, 1);
        if (!is_ident(p, "in")) jfail(p->e, peek(p)->line, "Expected 'in'");
        next(p);
        n->y = parse_expression(p);
        expect_close(p);
        parse_until(p, &n->a, ends);
        if (is_statement(p, els)) {
            next(p), next(p);
            expect_close(p);
            parse_until(p, &n->b, endfor);
        }
        next(p);
        expect_ident(p, "endfor");
        expect_close(p);
    } else if (!strcmp(name, "break")) {
        expect_close(p);
        n = nnew(p, S_BREAK);
    } else if (!strcmp(name, "continue")) {
        expect_close(p);
        n = nnew(p, S_CONTINUE);
    } else if (!strcmp(name, "call")) {
        static const char *const endcall[] = {"endcall", NULL};
        n = nnew(p, S_CALL_BLOCK);
        if (is_op(p, "(")) parse_args(p, &n->a, 0);
        jnode *callee = parse_primary(p);
        if (callee->t != E_ID) jfail(p->e, callee->line, "Expected identifier");
        jnode *call = nnew(p, E_CALL);
        call->x = callee;
        parse_args(p, &call->a, 1);
        expect_close(p);
        parse_until(p, &n->b, endcall);
        next(p);
        expect_ident(p, "endcall");
        expect_close(p);
        n->x = call;
    } else if (!strcmp(name, "filter")) {
        static const char *const endfilter[] = {"endfilter", NULL};
        n = nnew(p, S_FILTER_BLOCK);
        jnode *f = parse_primary(p);
        if (f->t == E_ID && is_op(p, "(")) f = parse_call(p, f);
        n->x = f;
        expect_close(p);
        parse_until(p, &n->a, endfilter);
        next(p);
        expect_ident(p, "endfilter");
        expect_close(p);
    } else if (!strcmp(name, "generation") || !strcmp(name, "endgeneration")) {
        n = nnew(p, S_NOOP);
        next(p);
    } else {
        jfail(p->e, t->line, "Unknown statement: %s", name);
        return NULL;
    }
    return n;
}

static jnode *parse_jinja_expression(parser *p) {
    next(p);
    jnode *e = parse_expression(p);
    if (peek(p)->t != T_CLOSE_EXPR) jfail(p->e, peek(p)->line, "Expected }}");
    next(p);
    return e;
}

static jnode *parse_any(parser *p) {
    tok *t = peek(p);
    switch (t->t) {
        case T_COMMENT: next(p); return nnew(p, S_COMMENT);
        case T_TEXT: { next(p); jnode *n = nnew(p, S_TEXT); n->lit = jv_str(p->e->a, t->s, t->n); return n; }
        case T_OPEN_STMT: return parse_jinja_statement(p);
        case T_OPEN_EXPR: return parse_jinja_expression(p);
        default: jfail(p->e, t->line, "Unexpected token type"); return NULL;
    }
}

static jnode *parse_expression(parser *p) {
    guard_in(p);
    jnode *a = parse_logical_or(p);
    if (is_ident(p, "if")) {
        next(p);
        jnode *test = parse_logical_or(p);
        if (is_ident(p, "else")) {
            next(p);
            jnode *n = nnew(p, E_TERNARY);
            n->x = test, n->y = a, n->z = parse_expression(p);
            a = n;
        } else {
            jnode *n = nnew(p, E_SELECT);
            n->x = a, n->y = test;
            a = n;
        }
    }
    guard_out(p);
    return a;
}

static jnode *binary(parser *p, int op, jnode *l, jnode *r) { jnode *n = nnew(p, E_BINARY); n->op = op; n->x = l, n->y = r; return n; }

static jnode *parse_logical_and(parser *p);
static jnode *parse_logical_or(parser *p) {
    jnode *l = parse_logical_and(p);
    while (is_ident(p, "or")) { next(p); l = binary(p, OP_OR, l, parse_logical_and(p)); }
    return l;
}
static jnode *parse_logical_not(parser *p);
static jnode *parse_logical_and(parser *p) {
    jnode *l = parse_logical_not(p);
    while (is_ident(p, "and")) { next(p); l = binary(p, OP_AND, l, parse_logical_not(p)); }
    return l;
}
static jnode *parse_comparison(parser *p);
static jnode *parse_logical_not(parser *p) {
    if (is_ident(p, "not")) {
        guard_in(p);
        next(p);
        jnode *n = nnew(p, E_UNARY);
        n->op = OP_NOT;
        n->x = parse_logical_not(p);
        guard_out(p);
        return n;
    }
    return parse_comparison(p);
}
static jnode *parse_additive(parser *p);
static jnode *parse_comparison(parser *p) {
    nlist operands = {0};
    int ops[64], n_ops = 0;
    nl_push(p, &operands, parse_additive(p));
    const int line = peek(p)->line;
    for (;;) {
        int op;
        if (is_ident(p, "not") && peek_at(p, 1)->t == T_NAME && !strcmp(peek_at(p, 1)->s, "in")) { next(p), next(p); op = OP_NOTIN; }
        else if (is_ident(p, "in")) { next(p); op = OP_IN; }
        else if (tok_is(peek(p), COMPARISON)) {
            tok *t = next(p);
            op = t->n == 2 ? (t->s[0] == '=' ? OP_EQ : t->s[0] == '!' ? OP_NE : t->s[0] == '<' ? OP_LE : OP_GE) : t->s[0] == '<' ? OP_LT : OP_GT;
        } else break;
        if (n_ops == 64) jfail(p->e, line, "a comparison chain too long");
        ops[n_ops++] = op;
        nl_push(p, &operands, parse_additive(p));
    }
    if (!n_ops) return operands.a[0];
    if (n_ops == 1) { jnode *b = binary(p, ops[0], operands.a[0], operands.a[1]); b->line = line; return b; }
    jnode *c = nnew(p, E_CHAIN);
    c->line = line;
    c->a = operands;
    c->ops = amem(p->e->a, sizeof(int) * (size_t)n_ops);
    memcpy(c->ops, ops, sizeof(int) * (size_t)n_ops);
    return c;
}
static jnode *parse_multiplicative(parser *p);
static jnode *parse_additive(parser *p) {
    jnode *l = parse_multiplicative(p);
    while (tok_is(peek(p), ADDITIVE)) {
        tok *t = next(p);
        l = binary(p, t->s[0] == '+' ? OP_ADD : t->s[0] == '-' ? OP_SUB : OP_CAT, l, parse_multiplicative(p));
    }
    return l;
}
static jnode *parse_test(parser *p);
static jnode *parse_multiplicative(parser *p) {
    jnode *l = parse_test(p);
    while (tok_is(peek(p), MULTIPLICATIVE)) {
        tok *t = next(p);
        l = binary(p, t->n == 2 ? OP_FLOORDIV : t->s[0] == '*' ? OP_MUL : t->s[0] == '/' ? OP_DIV : OP_MOD, l, parse_test(p));
    }
    return l;
}
static jnode *parse_filter(parser *p);
static jnode *parse_test(parser *p) {
    jnode *operand = parse_filter(p);
    while (is_ident(p, "is")) {
        next(p);
        jnode *n = nnew(p, E_TEST);
        if (is_ident(p, "not")) { next(p); n->flag = 1; }
        jnode *id = parse_primary(p);
        tok *t = peek(p);
        if (is_op(p, "(")) {
            id = parse_call(p, id);
        } else if (t->t == T_INT || t->t == T_FLOAT || t->t == T_STR || is_op(p, "{") || is_op(p, "[") ||
                   (t->t == T_NAME && !is_ident(p, "and") && !is_ident(p, "or") && !is_ident(p, "else"))) {
            jnode *c = nnew(p, E_CALL);
            c->x = id;
            nl_push(p, &c->a, parse_unary(p));
            id = c;
        }
        n->x = operand, n->y = id;
        operand = n;
    }
    return operand;
}
static jnode *parse_filter(parser *p) {
    jnode *operand = parse_unary(p);
    while (is_op(p, "|")) {
        next(p);
        jnode *n = nnew(p, E_FILTER);
        jnode *f = parse_primary(p);
        if (is_op(p, "(")) f = parse_call(p, f);
        n->x = operand, n->y = f;
        operand = n;
    }
    return operand;
}
static jnode *parse_call_member(parser *p);
static jnode *parse_unary(parser *p) {
    if (is_op(p, "+") || is_op(p, "-")) {
        guard_in(p);
        tok *t = next(p);
        jnode *n = nnew(p, E_UNARY);
        n->op = t->s[0] == '-' ? OP_NEG : OP_POS;
        n->x = parse_unary(p);
        guard_out(p);
        return n;
    }
    return parse_call_member(p);
}
static jnode *parse_call_member(parser *p) {
    jnode *m = parse_member(p, parse_primary(p));
    return is_op(p, "(") ? parse_call(p, m) : m;
}
static jnode *parse_call(parser *p, jnode *callee) {
    jnode *c = nnew(p, E_CALL);
    c->x = callee;
    parse_args(p, &c->a, 1);
    jnode *m = parse_member(p, c);
    if (!is_op(p, "(")) return m;
    guard_in(p);
    jnode *r = parse_call(p, m);
    guard_out(p);
    return r;
}
static void parse_args(parser *p, nlist *args, int allow_spread) {
    expect_op(p, "(", "Expected (");
    while (!is_op(p, ")")) {
        if (peek(p)->t == T_EOF) jfail(p->e, peek(p)->line, "Expected )");
        jnode *arg;
        if (is_op(p, "*") || is_op(p, "**")) {
            tok *t = peek(p);
            if (!allow_spread) jfail(p->e, t->line, "Unexpected token: %.*s", (int)t->n, t->s);
            next(p);
            arg = nnew(p, E_SPREAD);
            arg->flag = t->n == 2;
            arg->x = parse_expression(p);
        } else {
            arg = parse_expression(p);
            if (is_op(p, "=")) {
                next(p);
                jnode *k = nnew(p, E_KWARG);
                k->x = arg, k->y = parse_expression(p);
                arg = k;
            }
        }
        nl_push(p, args, arg);
        if (is_op(p, ",")) next(p);
    }
    expect_op(p, ")", "Expected )");
}
static jnode *parse_member_arguments(parser *p);
static jnode *parse_member(parser *p, jnode *object) {
    while (is_op(p, ".") || is_op(p, "[")) {
        const int computed = is_op(p, "[");
        next(p);
        jnode *m = nnew(p, E_MEMBER);
        m->flag = computed;
        m->x = object;
        if (computed) {
            m->y = parse_member_arguments(p);
            expect_op(p, "]", "Expected ]");
        } else {
            m->y = parse_primary(p);
        }
        object = m;
    }
    return object;
}
static jnode *parse_member_arguments(parser *p) {
    jnode *slices[3] = {NULL, NULL, NULL};
    int n = 0, is_slice = 0;
    while (!is_op(p, "]")) {
        if (peek(p)->t == T_EOF) jfail(p->e, peek(p)->line, "Expected ]");
        if (is_op(p, ":")) {
            if (n < 3) slices[n] = NULL;
            n++;
            next(p);
            is_slice = 1;
        } else {
            jnode *e = parse_expression(p);
            if (n < 3) slices[n] = e;
            n++;
            if (is_op(p, ":")) { next(p); is_slice = 1; }
        }
    }
    if (is_slice) {
        jnode *s = nnew(p, E_SLICE);
        s->x = slices[0], s->y = n > 1 ? slices[1] : NULL, s->z = n > 2 ? slices[2] : NULL;
        return s;
    }
    if (!n) return nnew(p, E_BLANK);
    return slices[0];
}
static jnode *parse_primary(parser *p) {
    tok *t = next(p);
    jnode *n;
    switch (t->t) {
        case T_INT: n = nnew(p, E_INT); n->lit = jv_int(p->e->a, t->i); return n;
        case T_FLOAT: n = nnew(p, E_FLOAT); n->lit = jv_float(p->e->a, t->f); return n;
        case T_STR: {
            sb b = {0};
            sb_put(&b, t->s, t->n);
            while (peek(p)->t == T_STR) { tok *s = next(p); sb_put(&b, s->s, s->n); }
            n = nnew(p, E_STR);
            n->lit = jv_str(p->e->a, b.p ? b.p : "", b.n);
            return n;
        }
        case T_NAME: n = nnew(p, E_ID); n->name = t->s; return n;
        case T_OP:
            if (t->n == 1 && t->s[0] == '(') {
                jnode *e = parse_expression_sequence(p, 0);
                expect_op(p, ")", "Expected )");
                return e;
            }
            if (t->n == 1 && t->s[0] == '[') {
                n = nnew(p, E_ARRAY);
                while (!is_op(p, "]")) {
                    if (peek(p)->t == T_EOF) jfail(p->e, peek(p)->line, "Expected ]");
                    nl_push(p, &n->a, parse_expression(p));
                    if (is_op(p, ",")) next(p);
                }
                next(p);
                return n;
            }
            if (t->n == 1 && t->s[0] == '{') {
                n = nnew(p, E_OBJECT);
                while (!is_op(p, "}")) {
                    if (peek(p)->t == T_EOF) jfail(p->e, peek(p)->line, "Expected }");
                    nl_push(p, &n->a, parse_expression(p));
                    expect_op(p, ":", "Expected :");
                    nl_push(p, &n->b, parse_expression(p));
                    if (is_op(p, ",")) next(p);
                }
                next(p);
                return n;
            }
            __attribute__((fallthrough));
        default:
            jfail(p->e, t->line, "Unexpected token: %.*s", (int)t->n, t->s ? t->s : "");
            return NULL;
    }
}

typedef struct scope { struct scope *parent; jv *env; } scope;
typedef struct {
    jerr *e;
    int stats;
    int macro_depth;
    int brk, cont;
    time_t now;
} rt;

typedef struct {
    jv **v;
    size_t n, cap;
    scope *ctx;
    const char *name;
    int line;
} fa;
typedef jv *(*bfn)(rt *r, fa *args);

static jv *new_str_parts(jarena *a, const char *s, size_t n, const jpart *p, uint32_t np);

static int is_tuple(const jv *v) { return v->t == J_LIST && (v->flags & JV_F_TUPLE); }
static int is_numeric(const jv *v) { return v->t == J_INT || v->t == J_FLOAT || v->t == J_BOOL; }
static int is_number(const jv *v) { return v->t == J_INT || v->t == J_FLOAT; }
static int is_immutable(const jv *v) { return v->t != J_MAP && !(v->t == J_LIST && !is_tuple(v)); }

static long long float_to_int(double f) {
    if (f != f) return 0;
    if (f >= 9.2233720368547758e18) return LLONG_MAX;
    if (f <= -9.2233720368547758e18) return LLONG_MIN;
    return (long long)f;
}
static long long as_int(const jv *v) {
    return v->t == J_INT ? v->u.i : v->t == J_BOOL ? v->u.b : v->t == J_FLOAT ? (isfinite(v->u.f) ? float_to_int(v->u.f) : 0) : 0;
}
static double as_float(const jv *v) {
    if (v->t == J_FLOAT) return v->u.f;
    if (v->t == J_INT) { double d = (double)v->u.i; return float_to_int(d) != v->u.i ? (v->u.i < 0 ? -INFINITY : INFINITY) : d; }
    if (v->t == J_BOOL) return v->u.b;
    return 0;
}

static const char *kind_name(const jv *v) {
    switch (v->t) {
        case J_INT: return "Integer";
        case J_FLOAT: return "Float";
        case J_STR: return "String";
        case J_BOOL: return "Boolean";
        case J_LIST: return is_tuple(v) ? "Tuple" : "Array";
        case J_MAP: return "Object";
        case J_NONE: return "None";
        case J_UNDEF: return "Undefined";
        case J_KWARG: return "KwArg";
        default: return "Function";
    }
}

static int truthy(rt *r, const jv *v, int line) {
    switch (v->t) {
        case J_UNDEF: case J_NONE: return 0;
        case J_BOOL: return v->u.b;
        case J_INT: return v->u.i != 0;
        case J_FLOAT: return v->u.f != 0.0;
        case J_STR: return v->u.s.n > 0;
        case J_LIST: return v->u.l.n > 0;
        case J_MAP: return v->u.m.n > 0;
        default: jfail(r->e, line, "%s is not a bool value", kind_name(v)); return 0;
    }
}

static void float_text(sb *b, double f) {
    char buf[512];
    snprintf(buf, sizeof(buf), "%f", f);
    size_t n = strlen(buf);
    while (n && buf[n - 1] == '0') n--;
    if (n && buf[n - 1] == '.') buf[n++] = '0';
    sb_put(b, buf, n);
}

static void repr_into(rt *r, sb *b, const jv *v, int line, int depth);
static void text_into(rt *r, sb *b, const jv *v, int line, int depth) {
    char buf[32];
    switch (v->t) {
        case J_STR: sb_put(b, v->u.s.s, v->u.s.n); return;
        case J_INT: snprintf(buf, sizeof(buf), "%lld", v->u.i); sb_puts(b, buf); return;
        case J_FLOAT: float_text(b, v->u.f); return;
        case J_BOOL: sb_puts(b, v->u.b ? "True" : "False"); return;
        case J_NONE: sb_puts(b, "None"); return;
        case J_LIST: {
            if (depth >= JINJA_RECURSIVE_LIMIT) jfail(r->e, line, "value is nested more than %d levels deep", JINJA_RECURSIVE_LIMIT);
            const int tup = is_tuple(v);
            sb_putc(b, tup ? '(' : '[');
            for (size_t i = 0; i < v->u.l.n; i++) { if (i) sb_puts(b, ", "); repr_into(r, b, v->u.l.a[i], line, depth + 1); }
            if (tup && v->u.l.n == 1) sb_putc(b, ',');
            sb_putc(b, tup ? ')' : ']');
            return;
        }
        case J_MAP:
            if (depth >= JINJA_RECURSIVE_LIMIT) jfail(r->e, line, "value is nested more than %d levels deep", JINJA_RECURSIVE_LIMIT);
            sb_putc(b, '{');
            for (size_t i = 0; i < v->u.m.n; i++) {
                if (i) sb_puts(b, ", ");
                repr_into(r, b, v->u.m.k[i], line, depth + 1);
                sb_puts(b, ": ");
                repr_into(r, b, v->u.m.v[i], line, depth + 1);
            }
            sb_putc(b, '}');
            return;
        default: jfail(r->e, line, "%s is not a string value", kind_name(v));
    }
}
static void json_string(sb *b, const char *s, size_t n, int ascii);
static void repr_into(rt *r, sb *b, const jv *v, int line, int depth) {
    if (v->t == J_STR) {
        if (memchr(v->u.s.s, '\'', v->u.s.n)) json_string(b, v->u.s.s, v->u.s.n, 0);
        else { sb_putc(b, '\''); sb_put(b, v->u.s.s, v->u.s.n); sb_putc(b, '\''); }
        return;
    }
    if (v->t == J_UNDEF) { sb_puts(b, "Undefined"); return; }
    if (v->t == J_NONE) { sb_puts(b, "None"); return; }
    if (v->t == J_FUNC || v->t == J_MACRO) {
        sb_puts(b, "Function<");
        if (v->t == J_FUNC && v->u.fn.name) sb_puts(b, v->u.fn.name);
        sb_puts(b, ">(");
        if (v->t == J_FUNC && v->u.fn.self) repr_into(r, b, v->u.fn.self, line, depth + 1);
        sb_putc(b, ')');
        return;
    }
    if (v->t == J_KWARG) { sb_puts(b, "KwArg"); return; }
    text_into(r, b, v, line, depth);
}
static jv *as_string(rt *r, const jv *v, int line) {
    if (v->t == J_STR) return (jv *)v;
    sb b = {0};
    text_into(r, &b, v, line, 0);
    return jv_str(r->e->a, b.p ? b.p : "", b.n);
}

typedef struct { sb b; jpart *p; uint32_t np, cap; } sbp;
static void sbp_part(jarena *a, sbp *o, const char *s, size_t n, int input) {
    if (o->np == o->cap) {
        uint32_t cap = o->cap ? o->cap * 2 : 16;
        jpart *np = amem(a, sizeof(jpart) * cap);
        if (o->np) memcpy(np, o->p, sizeof(jpart) * o->np);
        o->p = np, o->cap = cap;
    }
    sb_put(&o->b, s, n);
    o->p[o->np].end = (uint32_t)o->b.n;
    o->p[o->np++].input = (unsigned char)input;
}
static uint32_t str_nparts(const jv *v) { return v->u.s.p ? v->u.s.np : 1; }
static void str_part(const jv *v, uint32_t i, size_t *start, size_t *end, int *input) {
    if (!v->u.s.p) { *start = 0, *end = v->u.s.n, *input = (v->flags & JV_F_INPUT) != 0; return; }
    *start = i ? v->u.s.p[i - 1].end : 0, *end = v->u.s.p[i].end, *input = v->u.s.p[i].input;
}
static void sbp_append(jarena *a, sbp *o, const jv *s) {
    for (uint32_t i = 0, n = str_nparts(s); i < n; i++) {
        size_t st, en;
        int in;
        str_part(s, i, &st, &en, &in);
        sbp_part(a, o, s->u.s.s + st, en - st, in);
    }
}
static jv *sbp_value(jarena *a, sbp *o) {
    jv *v = jv_new(a, J_STR);
    v->u.s.s = o->b.p ? o->b.p : "", v->u.s.n = o->b.n;
    if (o->np == 1) { if (o->p[0].input) v->flags |= JV_F_INPUT; return v; }
    v->u.s.p = o->p ? o->p : amem(a, sizeof(jpart)), v->u.s.np = o->np;
    return v;
}
static jv *new_str_parts(jarena *a, const char *s, size_t n, const jpart *p, uint32_t np) {
    jv *v = jv_new(a, J_STR);
    v->u.s.s = astr(a, s, n), v->u.s.n = n;
    if (np == 1) { if (p[0].input) v->flags |= JV_F_INPUT; return v; }
    jpart *cp = amem(a, sizeof(jpart) * (np ? np : 1));
    if (np) memcpy(cp, p, sizeof(jpart) * np);
    v->u.s.p = cp, v->u.s.np = np;
    return v;
}
static int all_input(const jv *s) {
    for (uint32_t i = 0, n = str_nparts(s); i < n; i++) {
        size_t st, en;
        int in;
        str_part(s, i, &st, &en, &in);
        if (!in) return 0;
    }
    return 1;
}
static jv *input_like(jarena *a, jv *res, const jv *from) {
    if (res->t != J_STR || !all_input(from)) return res;
    if (!res->u.s.p) { res->flags |= JV_F_INPUT; return res; }
    jpart *p = amem(a, sizeof(jpart) * (str_nparts(res) ? str_nparts(res) : 1));
    uint32_t np = str_nparts(res);
    for (uint32_t i = 0; i < np; i++) {
        size_t st, en;
        int in;
        str_part(res, i, &st, &en, &in);
        p[i].end = (uint32_t)en, p[i].input = 1;
    }
    res->u.s.p = p, res->u.s.np = np;
    return res;
}
static jv *per_part(jarena *a, const jv *s, void (*fn)(char *p, size_t n)) {
    jv *v = jv_str(a, s->u.s.s, s->u.s.n);
    char *t = (char *)v->u.s.s;
    for (uint32_t i = 0, n = str_nparts(s); i < n; i++) {
        size_t st, en;
        int in;
        str_part(s, i, &st, &en, &in);
        fn(t + st, en - st);
    }
    if (s->u.s.p) {
        jpart *cp = amem(a, sizeof(jpart) * (s->u.s.np ? s->u.s.np : 1));
        if (s->u.s.np) memcpy(cp, s->u.s.p, sizeof(jpart) * s->u.s.np);
        v->u.s.p = cp, v->u.s.np = s->u.s.np;
    } else {
        v->flags |= s->flags & JV_F_INPUT;
    }
    return v;
}
static void tf_upper(char *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (char)toupper((unsigned char)p[i]); }
static void tf_lower(char *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (char)tolower((unsigned char)p[i]); }
static void tf_capitalize(char *p, size_t n) {
    if (!n) return;
    p[0] = (char)toupper((unsigned char)p[0]);
    for (size_t i = 1; i < n; i++) p[i] = (char)tolower((unsigned char)p[i]);
}
static void tf_title(char *p, size_t n) {
    int next_up = 1;
    for (size_t i = 0; i < n; i++) {
        if (isspace((unsigned char)p[i])) next_up = 1;
        else if (next_up) p[i] = (char)toupper((unsigned char)p[i]), next_up = 0;
        else p[i] = (char)tolower((unsigned char)p[i]);
    }
}
static jv *strip_parts(rt *r, const jv *s, int left, int right, const jv *chars) {
    jarena *a = r->e->a;
    const char *set = chars ? chars->u.s.s : NULL;
    const size_t setn = chars ? chars->u.s.n : 0;
#define MATCH(c) (set ? memchr(set, (c), setn) != NULL : isspace((unsigned char)(c)))
    uint32_t np = str_nparts(s);
    size_t *st = amem(a, sizeof(size_t) * (np ? np : 1)), *en = amem(a, sizeof(size_t) * (np ? np : 1));
    int *in = amem(a, sizeof(int) * (np ? np : 1)), *gone = amem(a, sizeof(int) * (np ? np : 1));
    for (uint32_t i = 0; i < np; i++) str_part(s, i, &st[i], &en[i], &in[i]);
    if (left)
        for (uint32_t i = 0; i < np; i++) {
            while (st[i] < en[i] && MATCH(s->u.s.s[st[i]])) st[i]++;
            if (st[i] == en[i]) { gone[i] = 1; continue; }
            break;
        }
    if (right)
        for (uint32_t i = np; i-- > 0;) {
            if (gone[i]) continue;
            while (en[i] > st[i] && MATCH(s->u.s.s[en[i] - 1])) en[i]--;
            if (st[i] == en[i]) { gone[i] = 1; continue; }
            break;
        }
#undef MATCH
    sbp o = {0};
    for (uint32_t i = 0; i < np; i++)
        if (!gone[i]) sbp_part(a, &o, s->u.s.s + st[i], en[i] - st[i], in[i]);
    return sbp_value(a, &o);
}

static int hashable(const jv *v);
static int equivalent(const jv *x, const jv *y);
static int equivalent(const jv *x, const jv *y) {
    if (x->t == J_INT || x->t == J_FLOAT || x->t == J_BOOL) return is_numeric(y) && as_int(x) == as_int(y) && as_float(x) == as_float(y);
    switch (x->t) {
        case J_STR: return y->t == J_STR && x->u.s.n == y->u.s.n && !memcmp(x->u.s.s, y->u.s.s, x->u.s.n);
        case J_LIST:
            if (y->t != J_LIST || is_tuple(x) != is_tuple(y) || !hashable(x) || !hashable(y) || x->u.l.n != y->u.l.n) return 0;
            for (size_t i = 0; i < x->u.l.n; i++) if (!equivalent(x->u.l.a[i], y->u.l.a[i])) return 0;
            return 1;
        case J_MAP:
            if (y->t != J_MAP || !hashable(x) || !hashable(y) || x->u.m.n != y->u.m.n) return 0;
            for (size_t i = 0; i < x->u.m.n; i++)
                if (!equivalent(x->u.m.k[i], y->u.m.k[i]) || !equivalent(x->u.m.v[i], y->u.m.v[i])) return 0;
            return 1;
        case J_NONE: return y->t == J_NONE;
        case J_UNDEF: return y->t == J_UNDEF;
        case J_FUNC: return y->t == J_FUNC && x->u.fn.fn == y->u.fn.fn;
        case J_MACRO: return x == y;
        default: return 0;
    }
}
static int hashable(const jv *v) {
    switch (v->t) {
        case J_INT: case J_FLOAT: case J_BOOL: case J_STR: case J_NONE: case J_KWARG: return 1;
        case J_LIST:
            for (size_t i = 0; i < v->u.l.n; i++) if (!is_immutable(v->u.l.a[i]) || !hashable(v->u.l.a[i])) return 0;
            return 1;
        case J_MAP:
            for (size_t i = 0; i < v->u.m.n; i++) if (!is_immutable(v->u.m.v[i]) || !hashable(v->u.m.v[i])) return 0;
            return 1;
        default: return 0;
    }
}
enum { CMP_EQ, CMP_GE, CMP_GT, CMP_LT, CMP_NE };
static int value_compare(rt *r, const jv *a, const jv *b, int op, int line) {
    if (is_number(a) && is_number(b)) {
        const double x = as_float(a), y = as_float(b);
        return op == CMP_EQ ? x == y : op == CMP_GE ? x >= y : op == CMP_GT ? x > y : op == CMP_LT ? x < y : x != y;
    }
    if ((b->t == J_STR && is_number(a)) || (a->t == J_STR && is_number(b)) || (a->t == J_STR && b->t == J_STR)) {
        jv *sa = as_string(r, a, line), *sb2 = as_string(r, b, line);
        const size_t m = sa->u.s.n < sb2->u.s.n ? sa->u.s.n : sb2->u.s.n;
        int c = memcmp(sa->u.s.s, sb2->u.s.s, m);
        if (!c) c = (sa->u.s.n > sb2->u.s.n) - (sa->u.s.n < sb2->u.s.n);
        return op == CMP_EQ ? c == 0 : op == CMP_GE ? c >= 0 : op == CMP_GT ? c > 0 : op == CMP_LT ? c < 0 : c != 0;
    }
    if (a->t == J_BOOL && b->t == J_BOOL) {
        if (op == CMP_EQ) return a->u.b == b->u.b;
        if (op == CMP_NE) return a->u.b != b->u.b;
        jfail(r->e, line, "Unsupported comparison operator for bool type");
    }
    return 0;
}

static long map_find_v(const jv *m, const jv *key) {
    if (key->t == J_STR) return map_find(m, key->u.s.s, key->u.s.n);
    for (size_t i = 0; i < m->u.m.n; i++)
        if (m->u.m.k[i]->t != J_STR && equivalent(m->u.m.k[i], key)) return (long)i;
    return -1;
}
static void map_insert(rt *r, jv *m, jv *key, jv *val, int line) {
    if (!is_immutable(key) || !hashable(key)) jfail(r->e, line, "Type: %s is not allowed as object key", kind_name(key));
    if (key->t == J_STR) { map_set(r->e->a, m, key, val); return; }
    long i = map_find_v(m, key);
    if (i >= 0) { m->u.m.v[i] = val; return; }
    map_set_raw(r->e->a, m, key, val);
}

static scope *scope_new(rt *r, scope *parent) {
    scope *s = amem(r->e->a, sizeof(scope));
    s->parent = parent;
    s->env = jv_map(r->e->a);
    s->env->flags |= JV_F_NOBUILTINS;
    return s;
}
static jv *find_val(scope *s, const char *name, size_t n) {
    for (; s; s = s->parent) {
        long i = map_find(s->env, name, n);
        if (i >= 0) return s->env->u.m.v[i];
    }
    return NULL;
}
static jv *name_key(rt *r, const char *name) {
    jv *k = jv_new(r->e->a, J_STR);
    k->u.s.s = name, k->u.s.n = strlen(name);
    return k;
}
static void set_val(rt *r, scope *s, const char *name, jv *v) { map_set(r->e->a, s->env, name_key(r, name), v); }
static scope *snapshot(rt *r, scope *s) {
    scope *chain[1024];
    int n = 0;
    for (scope *c = s; c && n < 1024; c = c->parent) chain[n++] = c;
    scope *res = scope_new(r, NULL);
    while (n-- > 0)
        for (size_t i = 0; i < chain[n]->env->u.m.n; i++) map_set(r->e->a, res->env, chain[n]->env->u.m.k[i], chain[n]->env->u.m.v[i]);
    return res;
}

static void mark_used(rt *r, jv *v, int deep, int depth, int line) {
    if (!r->stats || !v || v->t == J_UNDEF || v->t == J_NONE || v->t == J_BOOL) return;
    v->used = 1;
    if (!deep) return;
    if ((v->t == J_LIST || v->t == J_MAP) && depth >= JINJA_RECURSIVE_LIMIT)
        jfail(r->e, line, "value is nested more than %d levels deep", JINJA_RECURSIVE_LIMIT);
    if (v->t == J_LIST) for (size_t i = 0; i < v->u.l.n; i++) mark_used(r, v->u.l.a[i], 1, depth + 1, line);
    if (v->t == J_MAP) for (size_t i = 0; i < v->u.m.n; i++) mark_used(r, v->u.m.k[i], 1, depth + 1, line), mark_used(r, v->u.m.v[i], 1, depth + 1, line);
}
static void mark_op(rt *r, jv *v, const char *op) {
    if (!r->stats || !v || v->t == J_UNDEF || v->t == J_NONE || v->t == J_BOOL) return;
    if (!strcmp(op, "array_access")) v->ops |= JV_OP_ARRAY;
    else if (!strcmp(op, "object_access")) v->ops |= JV_OP_OBJECT;
    else if (!strcmp(op, "test_is_string")) v->ops |= JV_OP_IS_STRING;
    else if (!strcmp(op, "selectattr")) v->ops |= JV_OP_SELECTATTR;
}

static void fa_push(rt *r, fa *f, jv *v) {
    if (f->n == f->cap) {
        size_t cap = f->cap ? f->cap * 2 : 8;
        jv **nv = amem(r->e->a, sizeof(jv *) * cap);
        if (f->n) memcpy(nv, f->v, sizeof(jv *) * f->n);
        f->v = nv, f->cap = cap;
    }
    f->v[f->n++] = v;
}
static void fa_push_front(rt *r, fa *f, jv *v) {
    fa_push(r, f, v);
    memmove(f->v + 1, f->v, sizeof(jv *) * (f->n - 1));
    f->v[0] = v;
}
static jv *get_pos(rt *r, fa *f, size_t i) {
    if (i < f->n) return f->v[i];
    jfail(r->e, f->line, "Function '%s' expected at least %zu arguments, got %zu", f->name ? f->name : "", i + 1, f->n);
    return NULL;
}
static jv *get_pos_or(fa *f, size_t i, jv *dflt) { return i < f->n ? f->v[i] : dflt; }
static jv *get_kwarg(fa *f, const char *key, jv *dflt) {
    for (size_t i = 0; i < f->n; i++)
        if (f->v[i]->t == J_KWARG && !strcmp(f->v[i]->u.kw.key, key)) return f->v[i]->u.kw.val;
    return dflt;
}
static jv *get_kwarg_or_pos(fa *f, const char *key, size_t pos) {
    jv *v = get_kwarg(f, key, jv_undef());
    if (v->t == J_UNDEF && pos < f->n && f->v[pos]->t != J_KWARG) return f->v[pos];
    return v;
}
static void ensure_count(rt *r, fa *f, size_t min, size_t max) {
    if (f->n < min || f->n > max)
        jfail(r->e, f->line, "Function '%s' expected between %zu and %zu arguments, got %zu", f->name ? f->name : "", min, max, f->n);
}
static void ensure_kwargs(rt *r, fa *f, const char *const *names) {
    for (size_t i = 0; i < f->n; i++) {
        if (f->v[i]->t != J_KWARG) continue;
        int ok = 0;
        for (const char *const *k = names; k && *k; k++) if (!strcmp(*k, f->v[i]->u.kw.key)) ok = 1;
        if (!ok) jfail(r->e, f->line, "Function '%s' got an unexpected keyword argument '%s'", f->name ? f->name : "", f->v[i]->u.kw.key);
    }
}
static int kind_is(const jv *v, char k) {
    switch (tolower((unsigned char)k)) {
        case 's': return v->t == J_STR;
        case 'i': return v->t == J_INT;
        case 'f': return v->t == J_FLOAT;
        case 'b': return v->t == J_BOOL;
        case 'a': return v->t == J_LIST;
        case 'o': return v->t == J_MAP;
        default: return 1;
    }
}
static void ensure_vals(rt *r, fa *f, const char *kinds) {
    size_t required = 0;
    for (size_t i = 0; kinds[i]; i++) required += isupper((unsigned char)kinds[i]) != 0;
    ensure_count(r, f, required, 999);
    for (size_t i = 0; kinds[i] && i < f->n; i++)
        if (isupper((unsigned char)kinds[i]) && !kind_is(f->v[i], kinds[i]))
            jfail(r->e, f->line, "Function '%s' expected value of another type, got %s", f->name ? f->name : "", kind_name(f->v[i]));
}
static jv *S(rt *r, const char *s, size_t n) { return jv_str(r->e->a, s, n); }
static jv *I(rt *r, long long i) { return jv_int(r->e->a, i); }
static jv *F(rt *r, double d) { return jv_float(r->e->a, d); }
static jv *TUPLE(rt *r) { jv *t = jv_list(r->e->a); t->flags |= JV_F_TUPLE; return t; }

typedef struct { const char *name; bfn fn; } builtin;
static const builtin *find_in(const builtin *t, const char *name) {
    for (; t->name; t++) if (!strcmp(t->name, name)) return t;
    return NULL;
}
static const builtin *builtins_of(const jv *v);
static const builtin B_GLOBAL[];
static jv *apply_filter_by_name(rt *r, const char *name, jv *input, fa *args);

static jv *python_slice(rt *r, const jv *arr, long long start, long long stop, long long step);
static jv *json_of(rt *r, jv *v, int indent, const char *item_sep, const char *key_sep, int sort_keys, int ensure_ascii, int line);

static jv *bi_tojson(rt *r, fa *a) {
    ensure_count(r, a, 1, 5);
    jv *ascii = get_kwarg_or_pos(a, "ensure_ascii", 1), *ind = get_kwarg_or_pos(a, "indent", 2), *seps = get_kwarg_or_pos(a, "separators", 3),
       *sk = get_kwarg_or_pos(a, "sort_keys", 4);
    if (r->stats) mark_used(r, get_pos(r, a, 0), 1, 0, a->line);
    const int indent = ind->t == J_INT ? (int)ind->u.i : -1;
    const int sort_keys = truthy(r, sk, a->line), ensure_ascii = truthy(r, ascii, a->line);
    const char *item_sep = indent < 0 ? ", " : ",", *key_sep = ": ";
    if (seps->t == J_LIST) {
        if (seps->u.l.n > 0) item_sep = as_string(r, seps->u.l.a[0], a->line)->u.s.s;
        if (seps->u.l.n > 1) key_sep = as_string(r, seps->u.l.a[1], a->line)->u.s.s;
    }
    return json_of(r, get_pos(r, a, 0), indent, item_sep, key_sep, sort_keys, ensure_ascii, a->line);
}
static jv *bi_default(rt *r, fa *a) {
    ensure_count(r, a, 2, 3);
    const int check_bool = truthy(r, get_kwarg_or_pos(a, "boolean", 2), a->line);
    jv *v = get_pos(r, a, 0);
    const int none = check_bool ? !truthy(r, v, a->line) : (v->t == J_UNDEF || v->t == J_NONE);
    return none ? get_pos(r, a, 1) : v;
}
static jv *get_attribute(rt *r, jv *val, jv *attr, jv *dflt) {
    if (attr->t == J_UNDEF) return dflt;
    if (val->t == J_LIST) {
        jv *idx = attr;
        if (attr->t == J_STR && attr->u.s.n) {
            int digits = 1;
            for (size_t i = 0; i < attr->u.s.n; i++) if (!isdigit((unsigned char)attr->u.s.s[i])) digits = 0;
            if (digits) {
                errno = 0;
                long long k = strtoll(attr->u.s.s, NULL, 10);
                idx = errno ? jv_undef() : I(r, k);
            }
        }
        if (idx->t != J_INT && idx->t != J_BOOL) return dflt;
        long long i = as_int(idx);
        if (i < 0) i += (long long)val->u.l.n;
        return i < 0 || i >= (long long)val->u.l.n ? dflt : val->u.l.a[i];
    }
    if (val->t == J_MAP) {
        if (!is_immutable(attr) || !hashable(attr)) jfail(r->e, 0, "Type: %s is not allowed as object key", kind_name(attr));
        long i = map_find_v(val, attr);
        return i < 0 ? dflt : val->u.m.v[i];
    }
    return dflt;
}
static jv *select_or_reject(rt *r, fa *a, int reject, int attr_lookup) {
    const size_t test_pos = attr_lookup ? 2 : 1;
    if (a->n < test_pos) jfail(r->e, a->line, "Function '%s' expected at least %zu arguments, got %zu", a->name, test_pos, a->n);
    if (get_pos(r, a, 0)->t != J_LIST) jfail(r->e, a->line, "Function '%s' expected an array", a->name);
    jv *attr = jv_undef();
    if (attr_lookup) { attr = get_pos(r, a, 1); if (attr->t != J_STR) jfail(r->e, a->line, "Function '%s' expected a string", a->name); }
    const builtin *test = NULL;
    if (a->n > test_pos) {
        jv *tn = get_pos(r, a, test_pos);
        if (tn->t != J_STR) jfail(r->e, a->line, "Function '%s' expected a string", a->name);
        char key[160];
        snprintf(key, sizeof(key), "test_is_%s", tn->u.s.s);
        test = find_in(B_GLOBAL, key);
        if (!test) jfail(r->e, a->line, "%s: unknown test '%s'", a->name, tn->u.s.s);
    }
    jv *arr = get_pos(r, a, 0), *out = jv_list(r->e->a);
    for (size_t k = 0; k < arr->u.l.n; k++) {
        jv *item = arr->u.l.a[k], *val = attr_lookup ? get_attribute(r, item, attr, jv_undef()) : item;
        int yes;
        if (!test) yes = truthy(r, val, a->line);
        else {
            fa ta = {0};
            ta.ctx = a->ctx, ta.name = test->name, ta.line = a->line;
            fa_push(r, &ta, val);
            for (size_t i = test_pos + 1; i < a->n; i++) fa_push(r, &ta, a->v[i]);
            yes = truthy(r, test->fn(r, &ta), a->line);
        }
        if (reject) yes = !yes;
        if (yes) jv_push(r->e->a, out, item);
    }
    return out;
}
static jv *toobject(rt *r, fa *a) {
    jv *out = jv_map(r->e->a), *iter = get_pos_or(a, 0, jv_undef());
    int iter_first = 0;
    if (iter->t == J_LIST) {
        iter_first = 1;
        for (size_t i = 0; i < iter->u.l.n; i++) {
            jv *it = iter->u.l.a[i];
            if (it->t != J_LIST || it->u.l.n != 2)
                jfail(r->e, a->line, "namespace/dict() iterable argument must consist of tuples, not %s", kind_name(it));
            map_insert(r, out, it->u.l.a[0], it->u.l.a[1], a->line);
        }
    } else if (iter->t == J_MAP) {
        iter_first = 1;
        for (size_t i = 0; i < iter->u.m.n; i++) map_insert(r, out, iter->u.m.k[i], iter->u.m.v[i], a->line);
    }
    for (size_t i = 0; i < a->n; i++) {
        jv *x = a->v[i];
        if (x->t == J_KWARG) map_set(r->e->a, out, S(r, x->u.kw.key, strlen(x->u.kw.key)), x->u.kw.val);
        else if (!iter_first) jfail(r->e, a->line, "namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not %s", kind_name(x));
        iter_first = 0;
    }
    return out;
}

static jv *g_raise(rt *r, fa *a) {
    ensure_vals(r, a, "S");
    jfail(r->e, a->line, "Jinja Exception: %s", get_pos(r, a, 0)->u.s.s);
    return NULL;
}
static jv *g_namespace(rt *r, fa *a) { jv *o = toobject(r, a); o->flags |= JV_F_NOBUILTINS; return o; }
static jv *g_strftime(rt *r, fa *a) {
    ensure_vals(r, a, "S");
    char buf[100];
    struct tm tm;
    localtime_r(&r->now, &tm);
    const size_t k = strftime(buf, sizeof(buf), get_pos(r, a, 0)->u.s.s, &tm);
    if (!k) jfail(r->e, a->line, "strftime_now: failed to format time");
    return S(r, buf, k);
}
static jv *g_range(rt *r, fa *a) {
    ensure_count(r, a, 1, 3);
    ensure_vals(r, a, "Iii");
    long long start, stop, step;
    if (a->n == 1) start = 0, stop = a->v[0]->u.i, step = 1;
    else if (a->n == 2) start = a->v[0]->u.i, stop = a->v[1]->u.i, step = 1;
    else start = a->v[0]->u.i, stop = a->v[1]->u.i, step = a->v[2]->u.i;
    if (!step) jfail(r->e, a->line, "range() step argument must not be zero");
    jv *out = jv_list(r->e->a);
    if (step > 0) for (long long i = start; i < stop; i += step) jv_push(r->e->a, out, I(r, i));
    else for (long long i = start; i > stop; i += step) jv_push(r->e->a, out, I(r, i));
    return out;
}
static jv *one_arg(rt *r, fa *a) { if (a->n < 1) jfail(r->e, a->line, "Function '%s' expected at least 1 arguments, got 0", a->name); return a->v[0]; }
#define TYPE_TEST(name, cond) static jv *name(rt *r, fa *a) { jv *v = one_arg(r, a); (void)v; return jv_bool(cond); }
TYPE_TEST(t_boolean, v->t == J_BOOL)
TYPE_TEST(t_callable, v->t == J_FUNC || v->t == J_MACRO)
TYPE_TEST(t_string, v->t == J_STR)
TYPE_TEST(t_integer, v->t == J_INT)
TYPE_TEST(t_float, v->t == J_FLOAT)
TYPE_TEST(t_number, v->t == J_INT || v->t == J_FLOAT)
TYPE_TEST(t_iterable, v->t == J_MAP || v->t == J_LIST || v->t == J_STR || v->t == J_UNDEF)
TYPE_TEST(t_mapping, v->t == J_MAP)
TYPE_TEST(t_none, v->t == J_NONE)
TYPE_TEST(t_defined, v->t != J_UNDEF)
TYPE_TEST(t_undefined, v->t == J_UNDEF)
TYPE_TEST(t_false, v->t == J_BOOL && !v->u.b)
TYPE_TEST(t_true, v->t == J_BOOL && v->u.b)
static jv *t_odd(rt *r, fa *a) { ensure_vals(r, a, "I"); return jv_bool(a->v[0]->u.i % 2 != 0); }
static jv *t_even(rt *r, fa *a) { ensure_vals(r, a, "I"); return jv_bool(a->v[0]->u.i % 2 == 0); }
static jv *t_divisibleby(rt *r, fa *a) {
    ensure_vals(r, a, "II");
    const long long x = a->v[0]->u.i, y = a->v[1]->u.i;
    if (!y) jfail(r->e, a->line, "divisibleby: division by zero");
    return jv_bool(y == -1 || x % y == 0);
}
static jv *t_lower(rt *r, fa *a) {
    ensure_vals(r, a, "S");
    jv *s = a->v[0];
    for (size_t i = 0; i < s->u.s.n; i++) if (isupper((unsigned char)s->u.s.s[i])) return jv_bool(0);
    return jv_bool(1);
}
static jv *t_upper(rt *r, fa *a) {
    ensure_vals(r, a, "S");
    jv *s = a->v[0];
    for (size_t i = 0; i < s->u.s.n; i++) if (islower((unsigned char)s->u.s.s[i])) return jv_bool(0);
    return jv_bool(1);
}
static jv *cmp_test(rt *r, fa *a, int op) { ensure_count(r, a, 2, 2); return jv_bool(value_compare(r, a->v[0], a->v[1], op, a->line)); }
static jv *t_eq(rt *r, fa *a) { return cmp_test(r, a, CMP_EQ); }
static jv *t_ge(rt *r, fa *a) { return cmp_test(r, a, CMP_GE); }
static jv *t_gt(rt *r, fa *a) { return cmp_test(r, a, CMP_GT); }
static jv *t_lt(rt *r, fa *a) { return cmp_test(r, a, CMP_LT); }
static jv *t_ne(rt *r, fa *a) { return cmp_test(r, a, CMP_NE); }
static jv *t_in(rt *r, fa *a) {
    ensure_count(r, a, 2, 999);
    jv *needle = a->v[0], *hay = a->v[1];
    if (hay->t == J_UNDEF) return jv_bool(0);
    if (hay->t == J_LIST) {
        for (size_t i = 0; i < hay->u.l.n; i++) if (equivalent(needle, hay->u.l.a[i])) return jv_bool(1);
        return jv_bool(0);
    }
    if (hay->t == J_STR) {
        if (needle->t != J_STR)
            jfail(r->e, a->line, "'in' test expects args[1] as string when args[0] is string, got args[1] as %s", kind_name(needle));
        return jv_bool(needle->u.s.n == 0 || memmem(hay->u.s.s, hay->u.s.n, needle->u.s.s, needle->u.s.n) != NULL);
    }
    if (hay->t == J_MAP) {
        if (!is_immutable(needle) || !hashable(needle)) jfail(r->e, a->line, "Type: %s is not allowed as object key", kind_name(needle));
        return jv_bool(map_find_v(hay, needle) >= 0);
    }
    jfail(r->e, a->line, "'in' test expects iterable as first argument, got %s", kind_name(hay));
    return NULL;
}
static jv *t_test(rt *r, fa *a) {
    ensure_vals(r, a, "S");
    char key[160];
    snprintf(key, sizeof(key), "test_is_%s", a->v[0]->u.s.s);
    return jv_bool(find_in(B_GLOBAL, key) != NULL);
}
static jv *t_sameas(rt *r, fa *a) {
    ensure_count(r, a, 2, 999);
    jv *x = a->v[0], *y = a->v[1];
    int res = 0;
    if (x->t != J_UNDEF && y->t != J_UNDEF) {
        if (x->t == J_NONE && y->t == J_NONE) res = 1;
        else if (x->t == J_BOOL && y->t == J_BOOL) res = x->u.b == y->u.b;
        else if (x->t == J_INT && y->t == J_INT) res = x->u.i >= -5 && x->u.i <= 256 && x->u.i == y->u.i;
        else res = x == y;
    }
    return jv_bool(res);
}
static jv *t_not_implemented(rt *r, fa *a) { jfail(r->e, a->line, "%s not implemented", a->name); return NULL; }

static const builtin B_GLOBAL[] = {
    {"raise_exception", g_raise}, {"dict", toobject}, {"namespace", g_namespace}, {"strftime_now", g_strftime}, {"range", g_range},
    {"tojson", bi_tojson},
    {"test_is_boolean", t_boolean}, {"test_is_callable", t_callable}, {"test_is_odd", t_odd}, {"test_is_even", t_even},
    {"test_is_false", t_false}, {"test_is_true", t_true}, {"test_is_divisibleby", t_divisibleby}, {"test_is_string", t_string},
    {"test_is_integer", t_integer}, {"test_is_float", t_float}, {"test_is_number", t_number}, {"test_is_iterable", t_iterable},
    {"test_is_sequence", t_iterable}, {"test_is_mapping", t_mapping}, {"test_is_lower", t_lower}, {"test_is_upper", t_upper},
    {"test_is_none", t_none}, {"test_is_defined", t_defined}, {"test_is_undefined", t_undefined}, {"test_is_eq", t_eq},
    {"test_is_equalto", t_eq}, {"test_is_ge", t_ge}, {"test_is_gt", t_gt}, {"test_is_greaterthan", t_gt}, {"test_is_lt", t_lt},
    {"test_is_lessthan", t_lt}, {"test_is_ne", t_ne}, {"test_is_in", t_in}, {"test_is_test", t_test}, {"test_is_sameas", t_sameas},
    {"test_is_escaped", t_not_implemented}, {"test_is_filter", t_not_implemented},
    {NULL, NULL},
};

static jv *i_abs(rt *r, fa *a) { ensure_vals(r, a, "I"); long long v = a->v[0]->u.i; return I(r, v < 0 ? -v : v); }
static jv *i_int(rt *r, fa *a) { ensure_vals(r, a, "I"); return I(r, a->v[0]->u.i); }
static jv *i_float(rt *r, fa *a) { ensure_vals(r, a, "I"); return F(r, (double)a->v[0]->u.i); }
static const builtin B_INT[] = {
    {"default", bi_default}, {"abs", i_abs}, {"int", i_int}, {"float", i_float}, {"safe", bi_tojson}, {"string", bi_tojson},
    {"tojson", bi_tojson}, {NULL, NULL},
};
static void float_repr(sb *b, double val, int json);
static jv *f_str(rt *r, fa *a) { ensure_vals(r, a, "F"); sb b = {0}; float_repr(&b, a->v[0]->u.f, 0); return S(r, b.p ? b.p : "", b.n); }
static jv *f_abs(rt *r, fa *a) { ensure_vals(r, a, "F"); double v = a->v[0]->u.f; return F(r, v < 0.0 ? -v : v); }
static jv *f_int(rt *r, fa *a) { ensure_vals(r, a, "F"); return I(r, float_to_int(a->v[0]->u.f)); }
static jv *f_float(rt *r, fa *a) { ensure_vals(r, a, "F"); return F(r, a->v[0]->u.f); }
static const builtin B_FLOAT[] = {
    {"default", bi_default}, {"abs", f_abs}, {"int", f_int}, {"float", f_float}, {"safe", f_str}, {"string", f_str},
    {"tojson", bi_tojson}, {NULL, NULL},
};
static jv *b_str(rt *r, fa *a) { ensure_vals(r, a, "B"); return a->v[0]->u.b ? S(r, "True", 4) : S(r, "False", 5); }
static jv *b_int(rt *r, fa *a) { ensure_vals(r, a, "B"); return I(r, a->v[0]->u.b ? 1 : 0); }
static jv *b_float(rt *r, fa *a) { ensure_vals(r, a, "B"); return F(r, a->v[0]->u.b ? 1.0 : 0.0); }
static const builtin B_BOOL[] = {
    {"default", bi_default}, {"int", b_int}, {"float", b_float}, {"safe", b_str}, {"string", b_str}, {"tojson", bi_tojson}, {NULL, NULL},
};

static jv *s_upper(rt *r, fa *a) { ensure_kwargs(r, a, NULL); ensure_count(r, a, 1, 1); ensure_vals(r, a, "S"); return per_part(r->e->a, a->v[0], tf_upper); }
static jv *s_lower(rt *r, fa *a) { ensure_kwargs(r, a, NULL); ensure_count(r, a, 1, 1); ensure_vals(r, a, "S"); return per_part(r->e->a, a->v[0], tf_lower); }
static jv *s_title(rt *r, fa *a) { ensure_kwargs(r, a, NULL); ensure_count(r, a, 1, 1); ensure_vals(r, a, "S"); return per_part(r->e->a, a->v[0], tf_title); }
static jv *s_capitalize(rt *r, fa *a) {
    ensure_kwargs(r, a, NULL);
    ensure_count(r, a, 1, 1);
    ensure_vals(r, a, "S");
    return per_part(r->e->a, a->v[0], tf_capitalize);
}
static jv *strip_with(rt *r, fa *a, int left, int right) {
    jv *chars = get_kwarg_or_pos(a, "chars", 1);
    return strip_parts(r, a->v[0], left, right, chars->t == J_UNDEF ? NULL : as_string(r, chars, a->line));
}
static const char *const CHARS_KW[] = {"chars", NULL};
static jv *s_strip(rt *r, fa *a) {
    ensure_kwargs(r, a, CHARS_KW);
    ensure_count(r, a, 1, 2);
    if (get_pos(r, a, 0)->t != J_STR) jfail(r->e, a->line, "strip() first argument must be a string");
    return strip_with(r, a, 1, 1);
}
static jv *s_rstrip(rt *r, fa *a) { ensure_vals(r, a, "S"); return strip_with(r, a, 0, 1); }
static jv *s_lstrip(rt *r, fa *a) { ensure_vals(r, a, "S"); return strip_with(r, a, 1, 0); }
static jv *s_length(rt *r, fa *a) { ensure_vals(r, a, "S"); return I(r, (long long)a->v[0]->u.s.n); }
static jv *s_startswith(rt *r, fa *a) {
    ensure_vals(r, a, "SS");
    jv *s = a->v[0], *p = a->v[1];
    return jv_bool(p->u.s.n <= s->u.s.n && !memcmp(s->u.s.s, p->u.s.s, p->u.s.n));
}
static jv *s_endswith(rt *r, fa *a) {
    ensure_vals(r, a, "SS");
    jv *s = a->v[0], *p = a->v[1];
    return jv_bool(p->u.s.n <= s->u.s.n && !memcmp(s->u.s.s + s->u.s.n - p->u.s.n, p->u.s.s, p->u.s.n));
}
static jv *split_with(rt *r, fa *a, int from_right) {
    ensure_count(r, a, 1, 3);
    jv *in = get_pos(r, a, 0);
    if (in->t != J_STR) jfail(r->e, a->line, "%s() first argument must be a string", from_right ? "rsplit" : "split");
    jv *d = a->n > 1 ? as_string(r, get_pos(r, a, 1), a->line) : S(r, " ", 1);
    if (!d->u.s.n) jfail(r->e, a->line, "empty separator");
    long long maxsplit = a->n > 2 ? as_int(get_pos(r, a, 2)) : -1;
    jv *out = jv_list(r->e->a);
    const char *s = in->u.s.s;
    size_t lo = 0, hi = in->u.s.n;
    if (!from_right) {
        const char *hit;
        while (maxsplit != 0 && (hit = memmem(s + lo, hi - lo, d->u.s.s, d->u.s.n))) {
            jv_push(r->e->a, out, S(r, s + lo, (size_t)(hit - (s + lo))));
            lo = (size_t)(hit - s) + d->u.s.n;
            --maxsplit;
        }
        jv_push(r->e->a, out, input_like(r->e->a, S(r, s + lo, hi - lo), in));
        return out;
    }
    jv *rev = jv_list(r->e->a);
    while (maxsplit != 0) {
        const char *hit = NULL;
        for (size_t i = hi >= d->u.s.n ? hi - d->u.s.n + 1 : 0; i-- > 0;)
            if (!memcmp(s + i, d->u.s.s, d->u.s.n)) { hit = s + i; break; }
        if (!hit) break;
        jv_push(r->e->a, rev, S(r, hit + d->u.s.n, hi - (size_t)(hit - s) - d->u.s.n));
        hi = (size_t)(hit - s);
        --maxsplit;
    }
    jv_push(r->e->a, rev, input_like(r->e->a, S(r, s, hi), in));
    for (size_t i = rev->u.l.n; i-- > 0;) jv_push(r->e->a, out, rev->u.l.a[i]);
    return out;
}
static jv *s_split(rt *r, fa *a) { return split_with(r, a, 0); }
static jv *s_rsplit(rt *r, fa *a) { return split_with(r, a, 1); }
static jv *s_replace(rt *r, fa *a) {
    ensure_vals(r, a, "SSSi");
    jv *in = a->v[0], *old = a->v[1], *nw = a->v[2];
    const long long count = a->n > 3 ? as_int(a->v[3]) : -1;
    if (count > 0) jfail(r->e, a->line, "String replace with count argument not implemented");
    sb b = {0};
    if (old->u.s.n == nw->u.s.n && !memcmp(old->u.s.s, nw->u.s.s, old->u.s.n)) {
        sb_put(&b, in->u.s.s, in->u.s.n);
    } else if (!old->u.s.n) {
        sb_put(&b, nw->u.s.s, nw->u.s.n);
        for (size_t i = 0; i < in->u.s.n; i++) { sb_putc(&b, in->u.s.s[i]); sb_put(&b, nw->u.s.s, nw->u.s.n); }
    } else {
        const char *p = in->u.s.s, *end = p + in->u.s.n, *hit;
        while ((hit = memmem(p, (size_t)(end - p), old->u.s.s, old->u.s.n))) {
            sb_put(&b, p, (size_t)(hit - p));
            sb_put(&b, nw->u.s.s, nw->u.s.n);
            p = hit + old->u.s.n;
        }
        sb_put(&b, p, (size_t)(end - p));
    }
    return input_like(r->e->a, S(r, b.p ? b.p : "", b.n), in);
}
static jv *s_format(rt *r, fa *a) {
    jv *fmt = get_pos(r, a, 0);
    if (fmt->t != J_STR) jfail(r->e, a->line, "format() first argument must be a string");
    const int fmt_input = all_input(fmt);
    sbp o = {0};
    sb lit = {0};
    size_t arg = 1;
    for (size_t i = 0; i < fmt->u.s.n; i++) {
        const char c = fmt->u.s.s[i];
        if (c != '{') { sb_putc(&lit, c); continue; }
        if (i + 1 >= fmt->u.s.n || fmt->u.s.s[i + 1] != '}') jfail(r->e, a->line, "format() only supports simple '{}' placeholders");
        ++i;
        if (lit.n) { sbp_part(r->e->a, &o, lit.p, lit.n, fmt_input); lit.n = 0; }
        sbp_append(r->e->a, &o, as_string(r, get_pos(r, a, arg++), a->line));
    }
    if (lit.n) sbp_part(r->e->a, &o, lit.p, lit.n, fmt_input);
    return sbp_value(r->e->a, &o);
}
static jv *s_int(rt *r, fa *a) {
    jv *in = get_pos(r, a, 0), *dflt = get_kwarg_or_pos(a, "default", 1), *bv = get_kwarg_or_pos(a, "base", 2);
    const int base = bv->t == J_UNDEF ? 10 : (int)as_int(bv);
    if (base != 0 && (base < 2 || base > 36)) jfail(r->e, a->line, "int() base must be 0 or between 2 and 36");
    if (in->t != J_STR) jfail(r->e, a->line, "int() first argument must be a string");
    char *end;
    errno = 0;
    const long v = strtol(in->u.s.s, &end, base);
    if (end == in->u.s.s || errno || v > INT_MAX || v < INT_MIN) return I(r, dflt->t == J_UNDEF ? 0 : as_int(dflt));
    return I(r, v);
}
static jv *s_float(rt *r, fa *a) {
    ensure_vals(r, a, "S");
    jv *dflt = get_kwarg_or_pos(a, "default", 1);
    char *end;
    errno = 0;
    const double v = strtod(a->v[0]->u.s.s, &end);
    if (end == a->v[0]->u.s.s || errno == ERANGE) return F(r, dflt->t == J_UNDEF ? 0.0 : as_float(dflt));
    return F(r, v);
}
static jv *s_string(rt *r, fa *a) { ensure_vals(r, a, "S"); return a->v[0]; }
static jv *s_slice(rt *r, fa *a) {
    ensure_count(r, a, 1, 4);
    ensure_vals(r, a, "SIii");
    long long start, stop, step;
    jv *x0 = get_pos(r, a, 1), *x1 = get_pos_or(a, 2, jv_undef()), *x2 = get_pos_or(a, 3, jv_undef());
    if (a->n == 1) start = 0, stop = as_int(x0), step = 1;
    else if (a->n == 2) start = as_int(x0), stop = as_int(x1), step = 1;
    else start = as_int(x0), stop = as_int(x1), step = as_int(x2);
    if (!step) jfail(r->e, a->line, "slice step cannot be zero");
    jv *chars = jv_list(r->e->a);
    for (size_t i = 0; i < a->v[0]->u.s.n; i++) jv_push(r->e->a, chars, I(r, (unsigned char)a->v[0]->u.s.s[i]));
    jv *sl = python_slice(r, chars, start, stop, step);
    sb b = {0};
    for (size_t i = 0; i < sl->u.l.n; i++) sb_putc(&b, (char)sl->u.l.a[i]->u.i);
    return input_like(r->e->a, S(r, b.p ? b.p : "", b.n), a->v[0]);
}
static jv *s_safe(rt *r, fa *a) { ensure_vals(r, a, "S"); return a->v[0]; }
static jv *s_indent(rt *r, fa *a) {
    ensure_count(r, a, 1, 4);
    jv *in = get_pos(r, a, 0), *w = get_kwarg_or_pos(a, "width", 1);
    const int first = truthy(r, get_kwarg_or_pos(a, "first", 2), a->line), blank = truthy(r, get_kwarg_or_pos(a, "blank", 3), a->line);
    if (in->t != J_STR) jfail(r->e, a->line, "indent() first argument must be a string");
    sb ind = {0};
    if (w->t == J_INT) for (long long i = 0; i < w->u.i; i++) sb_putc(&ind, ' ');
    else if (w->t == J_STR) sb_put(&ind, w->u.s.s, w->u.s.n);
    else sb_puts(&ind, "    ");
    sb out = {0};
    int any = 0;
    const char *p = in->u.s.s, *end = p + in->u.s.n;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        const size_t ln = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (any) sb_putc(&out, '\n');
        if (!any ? first : (ln || blank)) sb_put(&out, ind.p ? ind.p : "", ind.n);
        sb_put(&out, p, ln);
        any = 1;
        p += ln + (nl ? 1 : 0);
    }
    if (in->u.s.n && in->u.s.s[in->u.s.n - 1] == '\n') {
        sb_putc(&out, '\n');
        if (blank) sb_put(&out, ind.p ? ind.p : "", ind.n);
    }
    return input_like(r->e->a, S(r, out.p ? out.p : "", out.n), in);
}
static jv *not_implemented(rt *r, fa *a) { jfail(r->e, a->line, "%s not implemented", a->name); return NULL; }
static const builtin B_STRING[] = {
    {"default", bi_default}, {"upper", s_upper}, {"lower", s_lower}, {"strip", s_strip}, {"rstrip", s_rstrip}, {"lstrip", s_lstrip},
    {"title", s_title}, {"capitalize", s_capitalize}, {"length", s_length}, {"startswith", s_startswith}, {"endswith", s_endswith},
    {"split", s_split}, {"rsplit", s_rsplit}, {"replace", s_replace}, {"format", s_format}, {"int", s_int}, {"float", s_float},
    {"string", s_string}, {"slice", s_slice}, {"safe", s_safe}, {"tojson", bi_tojson}, {"indent", s_indent}, {"join", not_implemented},
    {NULL, NULL},
};

static jv *same_kind(rt *r, const jv *of, jv *l) { if (is_tuple(of)) l->flags |= JV_F_TUPLE; (void)r; return l; }
static jv *l_list(rt *r, fa *a) {
    ensure_vals(r, a, "A");
    jv *out = jv_list(r->e->a);
    for (size_t i = 0; i < a->v[0]->u.l.n; i++) jv_push(r->e->a, out, a->v[0]->u.l.a[i]);
    return out;
}
static jv *l_first(rt *r, fa *a) { ensure_vals(r, a, "A"); return a->v[0]->u.l.n ? a->v[0]->u.l.a[0] : jv_undef(); }
static jv *l_last(rt *r, fa *a) { ensure_vals(r, a, "A"); return a->v[0]->u.l.n ? a->v[0]->u.l.a[a->v[0]->u.l.n - 1] : jv_undef(); }
static jv *l_length(rt *r, fa *a) { ensure_vals(r, a, "A"); return I(r, (long long)a->v[0]->u.l.n); }
static jv *l_slice(rt *r, fa *a) {
    ensure_count(r, a, 1, 4);
    ensure_vals(r, a, "AIii");
    long long start, stop, step;
    jv *x0 = get_pos(r, a, 1), *x1 = get_pos_or(a, 2, jv_undef()), *x2 = get_pos_or(a, 3, jv_undef());
    if (a->n == 1) start = 0, stop = as_int(x0), step = 1;
    else if (a->n == 2) start = as_int(x0), stop = as_int(x1), step = 1;
    else start = as_int(x0), stop = as_int(x1), step = as_int(x2);
    if (!step) jfail(r->e, a->line, "slice step cannot be zero");
    return same_kind(r, a->v[0], python_slice(r, a->v[0], start, stop, step));
}
static jv *l_selectattr(rt *r, fa *a) { return select_or_reject(r, a, 0, 1); }
static jv *l_select(rt *r, fa *a) { return select_or_reject(r, a, 0, 0); }
static jv *l_rejectattr(rt *r, fa *a) { return select_or_reject(r, a, 1, 1); }
static jv *l_reject(rt *r, fa *a) { return select_or_reject(r, a, 1, 0); }
static const char *const SUM_KW[] = {"attribute", "start", NULL};
static jv *l_sum(rt *r, fa *a) {
    ensure_kwargs(r, a, SUM_KW);
    ensure_count(r, a, 1, 3);
    ensure_vals(r, a, "A");
    jv *attr = get_kwarg_or_pos(a, "attribute", 1), *start = get_kwarg_or_pos(a, "start", 2);
    int is_float = start->t == J_FLOAT;
    double sum = start->t == J_UNDEF ? 0.0 : as_float(start);
    for (size_t i = 0; i < a->v[0]->u.l.n; i++) {
        jv *item = a->v[0]->u.l.a[i], *v = attr->t == J_UNDEF ? item : get_attribute(r, item, attr, jv_undef());
        if (v->t == J_UNDEF && attr->t != J_UNDEF)
            jfail(r->e, a->line, "sum: %s has no attribute '%s'", kind_name(item), as_string(r, attr, a->line)->u.s.s);
        if (!is_number(v)) jfail(r->e, a->line, "sum: unsupported operand type %s", kind_name(v));
        is_float = is_float || v->t == J_FLOAT;
        sum += as_float(v);
    }
    return is_float ? F(r, sum) : I(r, float_to_int(sum));
}
static const char *const JOIN_KW[] = {"d", "attribute", NULL};
static jv *l_join(rt *r, fa *a) {
    ensure_kwargs(r, a, JOIN_KW);
    ensure_count(r, a, 1, 3);
    if (get_pos(r, a, 0)->t != J_LIST) jfail(r->e, a->line, "join() first argument must be an array");
    jv *d = get_kwarg_or_pos(a, "d", 1), *attr = get_kwarg_or_pos(a, "attribute", 2);
    jv *delim = d->t == J_UNDEF ? S(r, "", 0) : as_string(r, d, a->line);
    sb b = {0};
    jv *arr = a->v[0];
    for (size_t i = 0; i < arr->u.l.n; i++) {
        jv *v = arr->u.l.a[i];
        if (attr->t != J_UNDEF) v = get_attribute(r, v, attr, jv_undef());
        if (v->t != J_STR && v->t != J_INT && v->t != J_FLOAT) jfail(r->e, a->line, "join() can only join arrays of strings or numerics");
        text_into(r, &b, v, a->line, 0);
        if (i + 1 < arr->u.l.n) sb_put(&b, delim->u.s.s, delim->u.s.n);
    }
    return S(r, b.p ? b.p : "", b.n);
}
static jv *l_string(rt *r, fa *a) {
    ensure_vals(r, a, "A");
    if (r->stats) mark_used(r, a->v[0], 1, 0, a->line);
    return as_string(r, a->v[0], a->line);
}
static jv *l_map(rt *r, fa *a) {
    ensure_count(r, a, 2, 999);
    jv *val = get_pos(r, a, 0);
    if (val->t != J_LIST) jfail(r->e, a->line, "map: first argument must be an array");
    jv *out = jv_list(r->e->a);
    if (a->v[1]->t != J_KWARG) {
        jv *filter = get_pos(r, a, 1);
        if (filter->t != J_STR) jfail(r->e, a->line, "map: filter name must be a string");
        for (size_t k = 0; k < val->u.l.n; k++) {
            fa fargs = {0};
            fargs.ctx = a->ctx, fargs.line = a->line;
            for (size_t i = 2; i < a->n; i++) fa_push(r, &fargs, a->v[i]);
            jv_push(r->e->a, out, apply_filter_by_name(r, filter->u.s.s, val->u.l.a[k], &fargs));
        }
        return same_kind(r, val, out);
    }
    jv *attr = get_kwarg_or_pos(a, "attribute", 1), *dflt = get_kwarg(a, "default", jv_undef());
    for (size_t k = 0; k < val->u.l.n; k++) jv_push(r->e->a, out, get_attribute(r, val->u.l.a[k], attr, dflt));
    return same_kind(r, val, out);
}
static jv *l_append(rt *r, fa *a) {
    ensure_count(r, a, 2, 999);
    if (get_pos(r, a, 0)->t != J_LIST) jfail(r->e, a->line, "append: first argument must be an array");
    jv_push(r->e->a, a->v[0], a->v[1]);
    return a->v[0];
}
static jv *l_pop(rt *r, fa *a) {
    ensure_count(r, a, 1, 2);
    ensure_vals(r, a, "Ai");
    jv *arr = a->v[0];
    long long i = a->n == 2 ? as_int(a->v[1]) : -1;
    const long long n = (long long)arr->u.l.n;
    if (i < 0) i += n;
    if (i < 0 || i >= n) jfail(r->e, a->line, "Index %lld out of bounds for array of size %lld", i, n);
    jv *v = arr->u.l.a[i];
    memmove(arr->u.l.a + i, arr->u.l.a + i + 1, sizeof(jv *) * (size_t)(n - i - 1));
    arr->u.l.n--;
    return v;
}
static jv *l_sort(rt *r, fa *a) {
    ensure_count(r, a, 1, 4);
    if (get_pos(r, a, 0)->t != J_LIST) jfail(r->e, a->line, "sort: first argument must be an array");
    jv *val = a->v[0];
    const int rev = truthy(r, get_kwarg_or_pos(a, "reverse", 1), a->line);
    jv *attr = get_kwarg_or_pos(a, "attribute", 3);
    jv *out = jv_list(r->e->a);
    for (size_t i = 0; i < val->u.l.n; i++) jv_push(r->e->a, out, val->u.l.a[i]);
    for (size_t i = 1; i < out->u.l.n; i++) {
        jv *x = out->u.l.a[i], *xk = attr->t == J_UNDEF ? x : get_attribute(r, x, attr, jv_undef());
        size_t j = i;
        while (j > 0) {
            jv *y = out->u.l.a[j - 1], *yk = attr->t == J_UNDEF ? y : get_attribute(r, y, attr, jv_undef());
            if (!value_compare(r, xk, yk, rev ? CMP_GT : CMP_LT, a->line)) break;
            out->u.l.a[j] = y;
            j--;
        }
        out->u.l.a[j] = x;
    }
    return same_kind(r, val, out);
}
static jv *l_reverse(rt *r, fa *a) {
    ensure_vals(r, a, "A");
    jv *out = jv_list(r->e->a);
    for (size_t i = a->v[0]->u.l.n; i-- > 0;) jv_push(r->e->a, out, a->v[0]->u.l.a[i]);
    return same_kind(r, a->v[0], out);
}
static jv *min_max(rt *r, fa *a, int op) {
    ensure_count(r, a, 1, 4);
    ensure_vals(r, a, "A");
    jv *attr = get_kwarg_or_pos(a, "attribute", 2), *arr = a->v[0];
    if (!arr->u.l.n) return jv_undef();
    jv *res = arr->u.l.a[0];
    for (size_t i = 0; i < arr->u.l.n; i++) {
        jv *x = arr->u.l.a[i], *xk = x, *rk = res;
        if (attr->t != J_UNDEF) xk = get_attribute(r, x, attr, jv_undef()), rk = get_attribute(r, res, attr, jv_undef());
        if (value_compare(r, xk, rk, op, a->line)) res = x;
    }
    return res;
}
static jv *l_min(rt *r, fa *a) { return min_max(r, a, CMP_LT); }
static jv *l_max(rt *r, fa *a) { return min_max(r, a, CMP_GT); }
static jv *l_unique(rt *r, fa *a) {
    ensure_count(r, a, 1, 3);
    ensure_vals(r, a, "A");
    jv *attr = get_kwarg_or_pos(a, "attribute", 2), *out = jv_list(r->e->a), *seen = jv_list(r->e->a);
    for (size_t i = 0; i < a->v[0]->u.l.n; i++) {
        jv *item = a->v[0]->u.l.a[i], *key = attr->t == J_UNDEF ? item : get_attribute(r, item, attr, jv_undef());
        int dup = 0;
        for (size_t k = 0; k < seen->u.l.n && !dup; k++) dup = value_compare(r, seen->u.l.a[k], key, CMP_EQ, a->line);
        if (!dup) jv_push(r->e->a, seen, key), jv_push(r->e->a, out, item);
    }
    return out;
}
static const builtin B_ARRAY[] = {
    {"default", bi_default}, {"list", l_list}, {"first", l_first}, {"last", l_last}, {"length", l_length}, {"slice", l_slice},
    {"selectattr", l_selectattr}, {"select", l_select}, {"rejectattr", l_rejectattr}, {"reject", l_reject}, {"sum", l_sum},
    {"join", l_join}, {"string", l_string}, {"tojson", bi_tojson}, {"map", l_map}, {"append", l_append}, {"pop", l_pop},
    {"sort", l_sort}, {"reverse", l_reverse}, {"min", l_min}, {"max", l_max}, {"unique", l_unique}, {NULL, NULL},
};

static jv *o_get(rt *r, fa *a) {
    ensure_count(r, a, 2, 3);
    if (get_pos(r, a, 0)->t != J_MAP) jfail(r->e, a->line, "get: first argument must be an object");
    if (get_pos(r, a, 1)->t != J_STR) jfail(r->e, a->line, "get: second argument must be a string (key)");
    jv *dflt = a->n == 3 ? a->v[2] : jv_none();
    long i = map_find_v(a->v[0], a->v[1]);
    return i < 0 ? dflt : a->v[0]->u.m.v[i];
}
static jv *o_keys(rt *r, fa *a) {
    ensure_vals(r, a, "O");
    jv *out = jv_list(r->e->a);
    for (size_t i = 0; i < a->v[0]->u.m.n; i++) jv_push(r->e->a, out, a->v[0]->u.m.k[i]);
    return out;
}
static jv *o_values(rt *r, fa *a) {
    ensure_vals(r, a, "O");
    jv *out = jv_list(r->e->a);
    for (size_t i = 0; i < a->v[0]->u.m.n; i++) jv_push(r->e->a, out, a->v[0]->u.m.v[i]);
    return out;
}
static jv *o_items(rt *r, fa *a) {
    ensure_vals(r, a, "O");
    jv *out = jv_list(r->e->a);
    for (size_t i = 0; i < a->v[0]->u.m.n; i++) {
        jv *t = TUPLE(r);
        jv_push(r->e->a, t, a->v[0]->u.m.k[i]);
        jv_push(r->e->a, t, a->v[0]->u.m.v[i]);
        jv_push(r->e->a, out, t);
    }
    return out;
}
static jv *o_string(rt *r, fa *a) {
    ensure_vals(r, a, "O");
    if (r->stats) mark_used(r, a->v[0], 1, 0, a->line);
    return as_string(r, a->v[0], a->line);
}
static jv *o_length(rt *r, fa *a) { ensure_vals(r, a, "O"); return I(r, (long long)a->v[0]->u.m.n); }
static jv *o_dictsort(rt *r, fa *a) {
    jv *in = get_pos(r, a, 0), *by = get_kwarg_or_pos(a, "by", 2);
    const int rev = truthy(r, get_kwarg_or_pos(a, "reverse", 3), a->line);
    const int by_value = by->t == J_STR && by->u.s.n == 5 && !memcmp(by->u.s.s, "value", 5);
    if (in->t != J_MAP) jfail(r->e, a->line, "%s is not an object value", kind_name(in));
    const size_t n = in->u.m.n;
    size_t *ix = amem(r->e->a, sizeof(size_t) * (n ? n : 1));
    for (size_t i = 0; i < n; i++) ix[i] = i;
    for (size_t i = 1; i < n; i++) {
        const size_t x = ix[i];
        size_t j = i;
        while (j > 0) {
            const size_t y = ix[j - 1];
            jv *xv = by_value ? in->u.m.v[x] : in->u.m.k[x], *yv = by_value ? in->u.m.v[y] : in->u.m.k[y];
            if (!value_compare(r, xv, yv, rev ? CMP_GT : CMP_LT, a->line)) break;
            ix[j] = y;
            j--;
        }
        ix[j] = x;
    }
    jv *out = jv_map(r->e->a);
    for (size_t i = 0; i < n; i++) map_insert(r, out, in->u.m.k[ix[i]], in->u.m.v[ix[i]], a->line);
    return out;
}
static const builtin B_OBJECT[] = {
    {"get", o_get}, {"keys", o_keys}, {"list", o_keys}, {"values", o_values}, {"items", o_items}, {"tojson", bi_tojson},
    {"string", o_string}, {"length", o_length}, {"dictsort", o_dictsort}, {"join", not_implemented}, {NULL, NULL},
};

static jv *n_str(rt *r, fa *a) { (void)a; return S(r, "None", 4); }
static jv *empty_array(rt *r, fa *a) { (void)a; return jv_list(r->e->a); }
static jv *empty_string(rt *r, fa *a) { (void)a; return S(r, "", 0); }
static jv *empty_int(rt *r, fa *a) { (void)a; return I(r, 0); }
static jv *empty_undef(rt *r, fa *a) { (void)r, (void)a; return jv_undef(); }
static jv *empty_string_no_args(rt *r, fa *a) { ensure_kwargs(r, a, NULL); ensure_count(r, a, 1, 1); return S(r, "", 0); }
static const builtin B_NONE[] = {
    {"default", bi_default}, {"tojson", bi_tojson}, {"string", n_str}, {"safe", n_str}, {"items", empty_array}, {"map", empty_array},
    {"reject", empty_array}, {"rejectattr", empty_array}, {"select", empty_array}, {"selectattr", empty_array}, {"unique", empty_array},
    {NULL, NULL},
};
static jv *u_join(rt *r, fa *a) { ensure_kwargs(r, a, JOIN_KW); ensure_count(r, a, 1, 3); return S(r, "", 0); }
static jv *u_strip(rt *r, fa *a) { ensure_kwargs(r, a, CHARS_KW); ensure_count(r, a, 1, 2); return S(r, "", 0); }
static const builtin B_UNDEF[] = {
    {"default", bi_default}, {"capitalize", empty_string_no_args}, {"first", empty_undef}, {"items", empty_array}, {"join", u_join},
    {"last", empty_undef}, {"length", empty_int}, {"list", empty_array}, {"lower", empty_string_no_args}, {"map", empty_array},
    {"max", empty_undef}, {"min", empty_undef}, {"reject", empty_array}, {"rejectattr", empty_array}, {"replace", empty_string},
    {"reverse", empty_array}, {"safe", empty_string}, {"select", empty_array}, {"selectattr", empty_array}, {"sort", empty_array},
    {"string", empty_string}, {"strip", u_strip}, {"sum", empty_int}, {"title", empty_string_no_args}, {"truncate", empty_string},
    {"unique", empty_array}, {"upper", empty_string_no_args}, {"wordcount", empty_int}, {NULL, NULL},
};
static const builtin B_EMPTY[] = {{NULL, NULL}};

static const builtin *builtins_of(const jv *v) {
    switch (v->t) {
        case J_INT: return B_INT;
        case J_FLOAT: return B_FLOAT;
        case J_STR: return B_STRING;
        case J_BOOL: return B_BOOL;
        case J_LIST: return B_ARRAY;
        case J_MAP: return v->flags & JV_F_NOBUILTINS ? B_EMPTY : B_OBJECT;
        case J_NONE: return B_NONE;
        case J_UNDEF: return B_UNDEF;
        default: return NULL;
    }
}
static jv *find_builtin(rt *r, const char *name, jv *input, int line) {
    if (r->stats) { mark_used(r, input, 0, 0, line); mark_op(r, input, name); }
    const builtin *t = builtins_of(input);
    if (!t) jfail(r->e, line, "%s has no builtins", kind_name(input));
    const builtin *b = find_in(t, name);
    if (!b) return NULL;
    jv *f = jv_new(r->e->a, J_FUNC);
    f->u.fn.fn = (void *)b->fn, f->u.fn.self = input, f->u.fn.name = b->name;
    return f;
}
static jv *try_builtin(rt *r, const char *name, jv *input, int undef_on_missing, int line) {
    jv *f = find_builtin(r, name, input, line);
    if (f) return f;
    if (undef_on_missing) return jv_undef();
    jfail(r->e, line, "Unknown (built-in) filter '%s' for type %s", name, kind_name(input));
    return NULL;
}
static jv *invoke(rt *r, jv *fn, fa *args);
static jv *apply_filter_by_name(rt *r, const char *name, jv *input, fa *args) {
    if (!strcmp(name, "count")) name = "length";
    else if (!strcmp(name, "d")) name = "default";
    else if (!strcmp(name, "e")) name = "escape";
    else if (!strcmp(name, "trim")) name = "strip";
    static const char *const coerce[] = {"capitalize", "lower", "replace", "strip", "title", "upper", "wordcount", NULL};
    if (input->t != J_UNDEF && input->t != J_STR)
        for (const char *const *c = coerce; *c; c++)
            if (!strcmp(*c, name)) { input = as_string(r, input, args->line); break; }
    return invoke(r, try_builtin(r, name, input, 0, args->line), args);
}

static jv *python_slice(rt *r, const jv *arr, long long start, long long stop, long long step) {
    const long long len = (long long)arr->u.l.n, dir = step > 0 ? 1 : step < 0 ? -1 : 0;
    long long st, sp;
    if (dir >= 0) {
        st = start < 0 ? (len + start > 0 ? len + start : 0) : (start < len ? start : len);
        sp = stop < 0 ? (len + stop > 0 ? len + stop : 0) : (stop < len ? stop : len);
    } else {
        st = start < 0 ? (len + start > 0 ? len + start : 0) : (start < len - 1 ? start : len - 1);
        sp = stop < -1 ? (len + stop > -1 ? len + stop : -1) : (stop < len - 1 ? stop : len - 1);
    }
    jv *out = jv_list(r->e->a);
    if (!dir) return out;
    for (long long i = st; dir * i < dir * sp; i += step)
        if (i >= 0 && i < len) jv_push(r->e->a, out, arr->u.l.a[i]);
    return out;
}

static void json_out(rt *r, sb *b, jv *v, int lvl, int indent, const char *item_sep, const char *key_sep, int sort_keys, int line) {
    switch (v->t) {
        case J_UNDEF: case J_NONE: sb_puts(b, "null"); return;
        case J_BOOL: sb_puts(b, v->u.b ? "true" : "false"); return;
        case J_INT: { char s[32]; snprintf(s, sizeof(s), "%lld", v->u.i); sb_puts(b, s); return; }
        case J_FLOAT: float_repr(b, v->u.f, 1); return;
        case J_STR: json_string(b, v->u.s.s, v->u.s.n, 0); return;
        case J_LIST: case J_MAP: break;
        default: sb_puts(b, "null"); return;
    }
    if (lvl >= JINJA_RECURSIVE_LIMIT) jfail(r->e, line, "value is nested more than %d levels deep", JINJA_RECURSIVE_LIMIT);
    const int pad_in = indent > 0 ? (lvl + 1) * indent : 0, pad_out = indent > 0 ? lvl * indent : 0;
    if (v->t == J_LIST) {
        sb_putc(b, '[');
        if (v->u.l.n) {
            if (indent >= 0) sb_putc(b, '\n');
            for (size_t i = 0; i < v->u.l.n; i++) {
                for (int k = 0; k < pad_in; k++) sb_putc(b, ' ');
                json_out(r, b, v->u.l.a[i], lvl + 1, indent, item_sep, key_sep, sort_keys, line);
                if (i + 1 < v->u.l.n) sb_puts(b, item_sep);
                if (indent >= 0) sb_putc(b, '\n');
            }
            for (int k = 0; k < pad_out; k++) sb_putc(b, ' ');
        }
        sb_putc(b, ']');
        return;
    }
    const size_t n = v->u.m.n;
    jv **keys = amem(r->e->a, sizeof(jv *) * (n ? n : 1));
    size_t *ix = amem(r->e->a, sizeof(size_t) * (n ? n : 1));
    for (size_t i = 0; i < n; i++) {
        jv *k = v->u.m.k[i];
        if (k->t == J_FLOAT) { sb t = {0}; float_repr(&t, k->u.f, 1); keys[i] = jv_str(r->e->a, t.p ? t.p : "", t.n); }
        else keys[i] = as_string(r, k, line);
        ix[i] = i;
    }
    if (sort_keys)
        for (size_t i = 1; i < n; i++) {
            const size_t x = ix[i];
            size_t j = i;
            while (j > 0) {
                const jv *a = keys[x], *c = keys[ix[j - 1]];
                const size_t m = a->u.s.n < c->u.s.n ? a->u.s.n : c->u.s.n;
                int d = memcmp(a->u.s.s, c->u.s.s, m);
                if (!d) d = (a->u.s.n > c->u.s.n) - (a->u.s.n < c->u.s.n);
                if (d >= 0) break;
                ix[j] = ix[j - 1];
                j--;
            }
            ix[j] = x;
        }
    sb_putc(b, '{');
    if (n) {
        if (indent >= 0) sb_putc(b, '\n');
        for (size_t i = 0; i < n; i++) {
            for (int k = 0; k < pad_in; k++) sb_putc(b, ' ');
            json_string(b, keys[ix[i]]->u.s.s, keys[ix[i]]->u.s.n, 0);
            sb_puts(b, key_sep);
            json_out(r, b, v->u.m.v[ix[i]], lvl + 1, indent, item_sep, key_sep, sort_keys, line);
            if (i + 1 < n) sb_puts(b, item_sep);
            if (indent >= 0) sb_putc(b, '\n');
        }
        for (int k = 0; k < pad_out; k++) sb_putc(b, ' ');
    }
    sb_putc(b, '}');
}
static jv *json_of(rt *r, jv *v, int indent, const char *item_sep, const char *key_sep, int sort_keys, int ensure_ascii, int line) {
    sb b = {0};
    json_out(r, &b, v, 0, indent, item_sep, key_sep, sort_keys, line);
    if (!ensure_ascii) return S(r, b.p ? b.p : "", b.n);
    sb o = {0};
    int in_str = 0, esc = 0;
    for (size_t pos = 0; pos < b.n;) {
        const unsigned char c = (unsigned char)b.p[pos];
        if (!in_str) { sb_putc(&o, (char)c); if (c == '"') in_str = 1; pos++; continue; }
        if (esc) { sb_putc(&o, (char)c); esc = 0; pos++; continue; }
        if (c == '\\') { sb_putc(&o, (char)c); esc = 1; pos++; continue; }
        if (c == '"') { sb_putc(&o, (char)c); in_str = 0; pos++; continue; }
        if (c < 0x80) { sb_putc(&o, (char)c); pos++; continue; }
        utf8_parse_result u = common_parse_utf8_codepoint(b.p, b.n, pos);
        char e[16];
        if (u.status != UTF8_SUCCESS) { sb_puts(&o, "\\ufffd"); pos++; continue; }
        uint32_t cp = u.codepoint;
        if (cp <= 0xFFFF) snprintf(e, sizeof(e), "\\u%04x", cp);
        else { cp -= 0x10000; snprintf(e, sizeof(e), "\\u%04x\\u%04x", 0xD800 + ((cp >> 10) & 0x3FF), 0xDC00 + (cp & 0x3FF)); }
        sb_puts(&o, e);
        pos += u.bytes_consumed;
    }
    return S(r, o.p ? o.p : "", o.n);
}

static jv *eval(rt *r, jnode *n, scope *s);
static void exec_body(rt *r, nlist *body, scope *s, sbp *out);

static void gather(rt *r, sbp *out, jv *v, int depth, int line) {
    jarena *a = r->e->a;
    if (v->t == J_STR) { sbp_append(a, out, v); return; }
    if (v->t == J_INT || v->t == J_FLOAT || v->t == J_BOOL) {
        sb t = {0};
        text_into(r, &t, v, line, 0);
        sbp_part(a, out, t.p ? t.p : "", t.n, 0);
        return;
    }
    if (v->t == J_LIST) {
        if (depth >= JINJA_RECURSIVE_LIMIT) jfail(r->e, line, "value is nested more than %d levels deep", JINJA_RECURSIVE_LIMIT);
        for (size_t i = 0; i < v->u.l.n; i++) gather(r, out, v->u.l.a[i], depth + 1, line);
    }
}
static jv *body_string(rt *r, nlist *body, scope *s) {
    sbp o = {0};
    exec_body(r, body, s, &o);
    return sbp_value(r->e->a, &o);
}

static void call_args(rt *r, nlist *args, scope *s, fa *out) {
    for (size_t i = 0; i < args->n; i++) {
        jnode *x = args->a[i];
        if (x->t != E_SPREAD) { fa_push(r, out, eval(r, x, s)); continue; }
        jv *v = eval(r, x->x, s);
        if (x->flag) {
            if (v->t != J_MAP) jfail(r->e, x->line, "Argument after ** must be an object, got %s", kind_name(v));
            for (size_t k = 0; k < v->u.m.n; k++) {
                if (v->u.m.k[k]->t != J_STR) jfail(r->e, x->line, "Keyword argument key must be a string, got %s", kind_name(v->u.m.k[k]));
                jv *kw = jv_new(r->e->a, J_KWARG);
                kw->u.kw.key = v->u.m.k[k]->u.s.s, kw->u.kw.val = v->u.m.v[k];
                fa_push(r, out, kw);
            }
        } else {
            if (v->t != J_LIST) jfail(r->e, x->line, "Argument after * must be an array, got %s", kind_name(v));
            for (size_t k = 0; k < v->u.l.n; k++) fa_push(r, out, v->u.l.a[k]);
        }
    }
}

static void bind_params(rt *r, const char *name, nlist *params, fa *args, scope *ctx, int line) {
    for (size_t i = 0; i < params->n; i++) {
        jnode *p = params->a[i];
        if (i < args->n) {
            const char *pn;
            if (p->t == E_ID) pn = p->name;
            else if (p->t == E_KWARG) {
                if (p->x->t != E_ID) jfail(r->e, line, "Keyword argument key must be an identifier in '%s'", name);
                pn = p->x->name;
            } else { jfail(r->e, line, "Invalid parameter type in '%s'", name); return; }
            set_val(r, ctx, pn, get_kwarg_or_pos(args, pn, i));
        } else {
            if (p->t != E_KWARG) jfail(r->e, line, "Not enough arguments provided to '%s'", name);
            if (p->x->t != E_ID) jfail(r->e, line, "Keyword argument key must be an identifier in '%s'", name);
            set_val(r, ctx, p->x->name, eval(r, p->y, args->ctx));
        }
    }
}

static jv *invoke(rt *r, jv *fn, fa *args) {
    if (fn->t == J_FUNC) {
        if (fn->u.fn.self) fa_push_front(r, args, fn->u.fn.self);
        args->name = fn->u.fn.name;
        return ((bfn)fn->u.fn.fn)(r, args);
    }
    if (fn->t != J_MACRO) jfail(r->e, args->line, "Callee is not a function: got %s", kind_name(fn));
    if (r->macro_depth >= JINJA_RECURSIVE_LIMIT) jfail(r->e, args->line, "macro calls are nested more than %d levels deep", JINJA_RECURSIVE_LIMIT);
    jnode *m = fn->u.mac.node;
    const int caller = fn->u.mac.scope != NULL;
    scope *ctx = scope_new(r, caller ? (scope *)fn->u.mac.scope : args->ctx);
    r->macro_depth++;
    if (caller) bind_params(r, "caller", &m->a, args, ctx, args->line);
    else bind_params(r, m->x->name, &m->a, args, ctx, args->line);
    jv *res = body_string(r, &m->b, ctx);
    r->macro_depth--;
    return res;
}

static jv *binary_op(rt *r, int op, jv *x, jv *y, int line, scope *s) {
    jarena *a = r->e->a;
    if (op == OP_EQ) return jv_bool(equivalent(x, y));
    if (op == OP_NE) return jv_bool(!equivalent(x, y));
    fa in = {0};
    in.ctx = s, in.name = "test_is_in", in.line = line;
#define TEST_IN() (in.n = 0, fa_push(r, &in, x), fa_push(r, &in, y), truthy(r, t_in(r, &in), line))
    const int xn = x->t == J_NONE || x->t == J_UNDEF, yn = y->t == J_NONE || y->t == J_UNDEF;
    if (x->t == J_UNDEF || y->t == J_UNDEF) {
        if (y->t == J_UNDEF && (op == OP_IN || op == OP_NOTIN)) return jv_bool(op == OP_NOTIN);
        if ((op == OP_ADD || op == OP_CAT) && ((xn && y->t == J_STR) || (yn && x->t == J_STR))) {
            sbp o = {0};
            if (!xn) sbp_append(a, &o, x);
            if (!yn) sbp_append(a, &o, y);
            return sbp_value(a, &o);
        }
        jfail(r->e, line, "Cannot perform operation %s on undefined values", OP_TEXT[op]);
    } else if (x->t == J_NONE || y->t == J_NONE) {
        if (y->t != J_NONE && (op == OP_IN || op == OP_NOTIN)) { const int m = TEST_IN(); return jv_bool(op == OP_IN ? m : !m); }
        if ((op == OP_ADD || op == OP_CAT) && ((xn && y->t == J_STR) || (yn && x->t == J_STR))) {
            sbp o = {0};
            if (!xn) sbp_append(a, &o, x);
            if (!yn) sbp_append(a, &o, y);
            return sbp_value(a, &o);
        }
        jfail(r->e, line, "Cannot perform operation on null values");
    }
    if (is_number(x) && is_number(y)) {
        const double p = as_float(x), q = as_float(y);
        const int fl = x->t == J_FLOAT || y->t == J_FLOAT;
        switch (op) {
            case OP_ADD: case OP_SUB: case OP_MUL: {
                const double v = op == OP_ADD ? p + q : op == OP_SUB ? p - q : p * q;
                return fl ? jv_float(a, v) : jv_int(a, float_to_int(v));
            }
            case OP_DIV: return jv_float(a, p / q);
            case OP_FLOORDIV:
                if (x->t == J_INT && y->t == J_INT) {
                    const long long i = x->u.i, j = y->u.i;
                    if (!j) jfail(r->e, line, "integer division by zero");
                    if (j == -1) return jv_int(a, (long long)(0 - (unsigned long long)i));
                    long long d = i / j;
                    if (i % j != 0 && ((i < 0) != (j < 0))) d -= 1;
                    return jv_int(a, d);
                }
                return jv_float(a, floor(p / q));
            case OP_MOD: { const double m = fmod(p, q); return fl ? jv_float(a, m) : jv_int(a, float_to_int(m)); }
            case OP_LT: return jv_bool(p < q);
            case OP_GT: return jv_bool(p > q);
            case OP_GE: return jv_bool(p >= q);
            case OP_LE: return jv_bool(p <= q);
            default: break;
        }
    }
    if (x->t == J_LIST && y->t == J_LIST) {
        if (op == OP_ADD) {
            jv *l = jv_list(a);
            for (size_t i = 0; i < x->u.l.n; i++) jv_push(a, l, x->u.l.a[i]);
            for (size_t i = 0; i < y->u.l.n; i++) jv_push(a, l, y->u.l.a[i]);
            return l;
        }
    } else if (y->t == J_LIST) {
        const int m = TEST_IN();
        if (op == OP_IN) return jv_bool(m);
        if (op == OP_NOTIN) return jv_bool(!m);
    }
    if ((x->t == J_STR || y->t == J_STR) && (op == OP_CAT || op == OP_ADD)) {
        sbp o = {0};
        sbp_append(a, &o, as_string(r, x, line));
        sbp_append(a, &o, as_string(r, y, line));
        return sbp_value(a, &o);
    }
    if (op == OP_MUL && ((x->t == J_STR && y->t == J_INT) || (x->t == J_INT && y->t == J_STR))) {
        jv *str = x->t == J_STR ? x : y;
        const long long times = x->t == J_INT ? x->u.i : y->u.i;
        sbp o = {0};
        for (long long i = 0; i < times; i++) sbp_append(a, &o, str);
        return times > 0 ? sbp_value(a, &o) : new_str_parts(a, "", 0, amem(a, sizeof(jpart)), 0);
    }
    if (x->t == J_STR && y->t == J_STR) {
        if (op == OP_IN || op == OP_NOTIN) { const int m = TEST_IN(); return jv_bool(op == OP_IN ? m : !m); }
        const size_t m = x->u.s.n < y->u.s.n ? x->u.s.n : y->u.s.n;
        int c = memcmp(x->u.s.s, y->u.s.s, m);
        if (!c) c = (x->u.s.n > y->u.s.n) - (x->u.s.n < y->u.s.n);
        if (op == OP_LT) return jv_bool(c < 0);
        if (op == OP_GT) return jv_bool(c > 0);
        if (op == OP_LE) return jv_bool(c <= 0);
        if (op == OP_GE) return jv_bool(c >= 0);
    }
    if (y->t == J_MAP) {
        const int m = TEST_IN();
        if (op == OP_IN) return jv_bool(m);
        if (op == OP_NOTIN) return jv_bool(!m);
    }
#undef TEST_IN
    jfail(r->e, line, "Unknown operator \"%s\" between %s and %s", OP_TEXT[op], kind_name(x), kind_name(y));
    return NULL;
}

static jv *apply_filter(rt *r, jnode *f, jv *input, scope *s) {
    fa args = {0};
    args.ctx = s, args.line = f->line;
    if (f->t == E_ID) return apply_filter_by_name(r, f->name, input, &args);
    if (f->t == E_CALL) {
        if (f->x->t != E_ID) jfail(r->e, f->line, "Filter callee must be an identifier");
        call_args(r, &f->a, s, &args);
        return apply_filter_by_name(r, f->x->name, input, &args);
    }
    jfail(r->e, f->line, "Invalid filter expression");
    return NULL;
}

static jv *member(rt *r, jnode *n, scope *s) {
    jarena *a = r->e->a;
    jv *obj = eval(r, n->x, s);
    jv *prop;
    if (n->flag) {
        if (n->y->t == E_SLICE) {
            jnode *sl = n->y;
            long long size = obj->t == J_LIST ? (long long)obj->u.l.n : obj->t == J_STR ? (long long)obj->u.s.n : 0;
            jv *step = sl->z ? eval(r, sl->z, s) : I(r, 1);
            jv *start = sl->x ? eval(r, sl->x, s) : (as_int(step) < 0 ? I(r, size - 1) : I(r, 0));
            jv *stop = sl->y ? eval(r, sl->y, s) : (as_int(step) < 0 ? I(r, -1) : I(r, size));
            jv *fn = try_builtin(r, "slice", obj, 0, n->line);
            fa args = {0};
            args.ctx = s, args.line = n->line;
            fa_push(r, &args, start), fa_push(r, &args, stop), fa_push(r, &args, step);
            return invoke(r, fn, &args);
        }
        prop = n->y->t == E_BLANK ? jv_undef() : eval(r, n->y, s);
    } else if (n->y->t == E_INT) {
        prop = eval(r, n->y, s);
        if (as_int(prop) < 0) jfail(r->e, n->line, "Static member property cannot be negative");
    } else {
        if (n->y->t != E_ID) jfail(r->e, n->line, "Static member property must be an identifier");
        prop = name_key(r, n->y->name);
        jv *bf = find_builtin(r, n->y->name, obj, n->line);
        if (bf) return bf;
    }
    if (prop->t == J_UNDEF) return jv_undef();
    if (!hashable(prop)) jfail(r->e, n->line, "Type: %s is not allowed as object key", kind_name(prop));
    jv *val = NULL;
    if (obj->t == J_UNDEF) return jv_undef();
    if (obj->t == J_MAP) {
        if (!is_immutable(prop)) jfail(r->e, n->line, "Type: %s is not allowed as object key", kind_name(prop));
        long i = map_find_v(obj, prop);
        val = i >= 0 ? obj->u.m.v[i] : NULL;
        if (!val || val->t == J_UNDEF) val = try_builtin(r, as_string(r, prop, n->line)->u.s.s, obj, 1, n->line);
    } else if (obj->t == J_LIST || obj->t == J_STR) {
        if (prop->t == J_INT || prop->t == J_BOOL) {
            const long long ix = as_int(prop);
            if (obj->t == J_LIST) {
                const long long cnt = (long long)obj->u.l.n;
                if (ix < 0) { if (-ix <= cnt) val = obj->u.l.a[cnt + ix]; }
                else if (ix < cnt) val = obj->u.l.a[ix];
            } else if (ix >= 0 && (size_t)ix < obj->u.s.n) {
                val = jv_str(a, obj->u.s.s + ix, 1);
            }
        } else if (prop->t == J_STR) {
            val = try_builtin(r, prop->u.s.s, obj, 1, n->line);
        }
    } else {
        if (prop->t != J_STR) jfail(r->e, n->line, "Cannot access property with non-string: got %s", kind_name(prop));
        val = try_builtin(r, prop->u.s.s, obj, 1, n->line);
    }
    if (!val) val = jv_undef();
    if (r->stats) {
        mark_used(r, val, 0, 0, n->line), mark_used(r, obj, 0, 0, n->line), mark_used(r, prop, 0, 0, n->line);
        if (obj->t == J_MAP || prop->t == J_STR || prop->t == J_FLOAT || prop->t == J_LIST || prop->t == J_NONE) mark_op(r, obj, "object_access");
        else if (prop->t == J_INT || prop->t == J_BOOL) mark_op(r, obj, "array_access");
    }
    return val;
}

static jv *eval(rt *r, jnode *n, scope *s) {
    jarena *a = r->e->a;
    switch (n->t) {
        case E_INT: case E_FLOAT: case E_STR: return n->lit;
        case E_ID: {
            jv *v = find_val(s, n->name, strlen(n->name));
            if (v && v->t != J_UNDEF) { if (r->stats) mark_used(r, v, 0, 0, n->line); return v; }
            const builtin *b = find_in(B_GLOBAL, n->name);
            if (b) { jv *f = jv_new(a, J_FUNC); f->u.fn.fn = (void *)b->fn, f->u.fn.name = b->name; return f; }
            return jv_undef();
        }
        case E_ARRAY: case E_TUPLE: {
            jv *l = jv_list(a);
            if (n->t == E_TUPLE) l->flags |= JV_F_TUPLE;
            for (size_t i = 0; i < n->a.n; i++) jv_push(a, l, eval(r, n->a.a[i], s));
            return l;
        }
        case E_OBJECT: {
            jv *m = jv_map(a);
            for (size_t i = 0; i < n->a.n; i++) { jv *k = eval(r, n->a.a[i], s); jv *v = eval(r, n->b.a[i], s); map_insert(r, m, k, v, n->line); }
            return m;
        }
        case E_MEMBER: return member(r, n, s);
        case E_CALL: {
            fa args = {0};
            args.ctx = s, args.line = n->line;
            call_args(r, &n->a, s, &args);
            jv *fn = eval(r, n->x, s);
            if (fn->t != J_FUNC && fn->t != J_MACRO) jfail(r->e, n->line, "Callee is not a function: got %s", kind_name(fn));
            return invoke(r, fn, &args);
        }
        case E_FILTER: { jv *in = eval(r, n->x, s); return apply_filter(r, n->y, in, s); }
        case E_TEST: {
            jv *in = eval(r, n->x, s);
            fa args = {0};
            args.ctx = s, args.line = n->line;
            fa_push(r, &args, in);
            const char *id;
            if (n->y->t == E_ID) id = n->y->name;
            else if (n->y->t == E_CALL) {
                if (n->y->x->t != E_ID) jfail(r->e, n->line, "Test callee must be an identifier");
                id = n->y->x->name;
                call_args(r, &n->y->a, s, &args);
            } else { jfail(r->e, n->line, "Invalid test expression"); return NULL; }
            char key[160];
            snprintf(key, sizeof(key), "test_is_%s", id);
            const builtin *t = find_in(B_GLOBAL, key);
            if (!t) jfail(r->e, n->line, "Unknown test '%s'", id);
            if (r->stats) { mark_used(r, in, 0, 0, n->line); mark_op(r, in, key); }
            args.name = t->name;
            jv *res = t->fn(r, &args);
            return n->flag ? jv_bool(!truthy(r, res, n->line)) : res;
        }
        case E_UNARY: {
            jv *v = eval(r, n->x, s);
            if (n->op == OP_NOT) return jv_bool(!truthy(r, v, n->line));
            if (n->op == OP_NEG) {
                if (v->t == J_INT) return jv_int(a, -v->u.i);
                if (v->t == J_FLOAT) return jv_float(a, -v->u.f);
                jfail(r->e, n->line, "Unary - operator requires numeric operand");
            }
            if (v->t == J_INT || v->t == J_FLOAT) return v;
            jfail(r->e, n->line, "Unary + operator requires numeric operand");
            return NULL;
        }
        case E_BINARY: {
            jv *x = eval(r, n->x, s);
            if (n->op == OP_AND) return truthy(r, x, n->line) ? eval(r, n->y, s) : x;
            if (n->op == OP_OR) return truthy(r, x, n->line) ? x : eval(r, n->y, s);
            return binary_op(r, n->op, x, eval(r, n->y, s), n->line, s);
        }
        case E_CHAIN: {
            jv *left = eval(r, n->a.a[0], s), *res = NULL;
            for (size_t i = 0; i + 1 < n->a.n; i++) {
                jv *right = eval(r, n->a.a[i + 1], s);
                res = binary_op(r, n->ops[i], left, right, n->line, s);
                if (!truthy(r, res, n->line)) break;
                left = right;
            }
            return res;
        }
        case E_TERNARY: return truthy(r, eval(r, n->x, s), n->line) ? eval(r, n->y, s) : eval(r, n->z, s);
        case E_SELECT: return truthy(r, eval(r, n->y, s), n->line) ? eval(r, n->x, s) : jv_undef();
        case E_KWARG: {
            if (n->x->t != E_ID) jfail(r->e, n->line, "Keyword argument key must be identifiers");
            jv *kw = jv_new(a, J_KWARG);
            kw->u.kw.key = n->x->name, kw->u.kw.val = eval(r, n->y, s);
            return kw;
        }
        case E_SLICE: case E_BLANK: case E_SPREAD:
        default:
            jfail(r->e, n->line, "an expression that cannot be evaluated here");
            return NULL;
    }
}

static void exec_for(rt *r, jnode *n, scope *s, sbp *out) {
    jarena *a = r->e->a;
    scope *sc = scope_new(r, s);
    jnode *sel = n->y->t == E_SELECT ? n->y : NULL;
    jv *it = eval(r, sel ? sel->x : n->y, sc);
    if (r->stats) { mark_used(r, it, 0, 0, n->line); mark_op(r, it, "array_access"); }
    if (it->t == J_UNDEF) it = jv_list(a);
    if (it->t != J_LIST && it->t != J_MAP) jfail(r->e, n->line, "Expected iterable or object type in for loop: got %s", kind_name(it));
    jv *items = jv_list(a);
    if (it->t == J_MAP) {
        for (size_t k = 0; k < it->u.m.n; k++) { jv *t = TUPLE(r); jv_push(a, t, it->u.m.k[k]); jv_push(a, t, it->u.m.v[k]); jv_push(a, items, t); }
        if (r->stats) { mark_used(r, it, 0, 0, n->line); mark_op(r, it, "object_access"); }
    } else {
        for (size_t k = 0; k < it->u.l.n; k++) jv_push(a, items, it->u.l.a[k]);
        if (r->stats) { mark_used(r, it, 0, 0, n->line); mark_op(r, it, "array_access"); }
    }
    jnode *lv = n->x;
    if (lv->t != E_ID && lv->t != E_TUPLE) jfail(r->e, n->line, "Invalid loop variable(s)");
    jv *kept = jv_list(a), *binds = jv_list(a);
    for (size_t k = 0; k < items->u.l.n; k++) {
        jv *cur = items->u.l.a[k];
        if (lv->t == E_ID && it->t == J_MAP) cur = items->u.l.a[k]->u.l.a[0];
        if (lv->t == E_TUPLE) {
            jv *c = items->u.l.a[k];
            if (c->t != J_LIST) jfail(r->e, n->line, "Cannot unpack non-iterable type: %s", kind_name(c));
            if (lv->a.n != c->u.l.n) jfail(r->e, n->line, "Too %s items to unpack", lv->a.n > c->u.l.n ? "few" : "many");
        }
        if (sel) {
            scope *ts = scope_new(r, sc);
            if (lv->t == E_ID) set_val(r, ts, lv->name, it->t == J_MAP ? items->u.l.a[k]->u.l.a[0] : items->u.l.a[k]);
            else for (size_t j = 0; j < lv->a.n; j++) {
                if (lv->a.a[j]->t != E_ID) jfail(r->e, n->line, "Cannot unpack non-identifier type");
                set_val(r, ts, lv->a.a[j]->name, items->u.l.a[k]->u.l.a[j]);
            }
            if (!truthy(r, eval(r, sel->y, ts), n->line)) continue;
        }
        jv_push(a, kept, cur);
        jv_push(a, binds, items->u.l.a[k]);
    }
    const size_t len = kept->u.l.n;
    int no_iteration = 1;
    for (size_t k = 0; k < len; k++) {
        scope *ls = scope_new(r, sc);
        jv *loop = jv_map(a);
        loop->flags |= JV_F_NOBUILTINS;
        static jv K[9] = {{J_STR, {.s = {"index", 5, NULL, 0}}, 0, 0, 0}, {J_STR, {.s = {"index0", 6, NULL, 0}}, 0, 0, 0},
                          {J_STR, {.s = {"revindex", 8, NULL, 0}}, 0, 0, 0}, {J_STR, {.s = {"revindex0", 9, NULL, 0}}, 0, 0, 0},
                          {J_STR, {.s = {"first", 5, NULL, 0}}, 0, 0, 0}, {J_STR, {.s = {"last", 4, NULL, 0}}, 0, 0, 0},
                          {J_STR, {.s = {"length", 6, NULL, 0}}, 0, 0, 0}, {J_STR, {.s = {"previtem", 8, NULL, 0}}, 0, 0, 0},
                          {J_STR, {.s = {"nextitem", 8, NULL, 0}}, 0, 0, 0}};
        map_set_raw(a, loop, &K[0], I(r, (long long)k + 1));
        map_set_raw(a, loop, &K[1], I(r, (long long)k));
        map_set_raw(a, loop, &K[2], I(r, (long long)(len - k)));
        map_set_raw(a, loop, &K[3], I(r, (long long)(len - k - 1)));
        map_set_raw(a, loop, &K[4], jv_bool(k == 0));
        map_set_raw(a, loop, &K[5], jv_bool(k + 1 == len));
        map_set_raw(a, loop, &K[6], I(r, (long long)len));
        map_set_raw(a, loop, &K[7], k > 0 ? kept->u.l.a[k - 1] : jv_undef());
        map_set_raw(a, loop, &K[8], k + 1 < len ? kept->u.l.a[k + 1] : jv_undef());
        set_val(r, ls, "loop", loop);
        if (lv->t == E_ID) set_val(r, ls, lv->name, it->t == J_MAP ? binds->u.l.a[k]->u.l.a[0] : binds->u.l.a[k]);
        else for (size_t j = 0; j < lv->a.n; j++) {
            if (lv->a.a[j]->t != E_ID) jfail(r->e, n->line, "Cannot unpack non-identifier type");
            set_val(r, ls, lv->a.a[j]->name, binds->u.l.a[k]->u.l.a[j]);
        }
        exec_body(r, &n->a, ls, out);
        if (r->cont) { r->cont = 0; continue; }
        if (r->brk) { r->brk = 0; break; }
        no_iteration = 0;
    }
    if (no_iteration) exec_body(r, &n->b, s, out);
}

static void exec_stmt(rt *r, jnode *n, scope *s, sbp *out) {
    jarena *a = r->e->a;
    switch (n->t) {
        case S_TEXT: sbp_part(a, out, n->lit->u.s.s, n->lit->u.s.n, 0); return;
        case S_COMMENT: case S_NOOP: return;
        case S_IF: exec_body(r, truthy(r, eval(r, n->x, s), n->line) ? &n->a : &n->b, s, out); return;
        case S_FOR: exec_for(r, n, s, out); return;
        case S_BREAK: r->brk = 1; return;
        case S_CONTINUE: r->cont = 1; return;
        case S_SET: {
            jv *rhs = n->y ? eval(r, n->y, s) : body_string(r, &n->a, s);
            jnode *as = n->x;
            if (as->t == E_ID) { set_val(r, s, as->name, rhs); return; }
            if (as->t == E_TUPLE) {
                if (rhs->t != J_LIST) jfail(r->e, n->line, "Cannot unpack non-iterable type in set: %s", kind_name(rhs));
                if (rhs->u.l.n != as->a.n) jfail(r->e, n->line, "Too %s items to unpack in set", as->a.n > rhs->u.l.n ? "few" : "many");
                for (size_t i = 0; i < as->a.n; i++) {
                    if (as->a.a[i]->t != E_ID) jfail(r->e, n->line, "Cannot unpack to non-identifier in set");
                    set_val(r, s, as->a.a[i]->name, rhs->u.l.a[i]);
                }
                return;
            }
            if (as->t == E_MEMBER) {
                if (as->flag) jfail(r->e, n->line, "Cannot assign to computed member");
                if (as->y->t != E_ID) jfail(r->e, n->line, "Cannot assign to member with non-identifier property");
                jv *obj = eval(r, as->x, s);
                if (obj->t != J_MAP) jfail(r->e, n->line, "Cannot assign to member of non-object");
                map_set(a, obj, jv_str(a, as->y->name, strlen(as->y->name)), rhs);
                return;
            }
            jfail(r->e, n->line, "Invalid LHS inside assignment expression");
            return;
        }
        case S_MACRO: {
            if (n->x->t != E_ID) jfail(r->e, n->line, "Macro name must be an identifier");
            jv *m = jv_new(a, J_MACRO);
            m->u.mac.node = n, m->u.mac.scope = NULL;
            set_val(r, s, n->x->name, m);
            return;
        }
        case S_CALL_BLOCK: {
            jnode *call = n->x;
            jv *callee = eval(r, call->x, s);
            if (callee->t != J_FUNC && callee->t != J_MACRO) jfail(r->e, n->line, "Callee is not a function: got %s", kind_name(callee));
            jv *caller = jv_new(a, J_MACRO);
            caller->u.mac.node = n, caller->u.mac.scope = snapshot(r, s);
            scope *cs = scope_new(r, s);
            set_val(r, cs, "caller", caller);
            fa args = {0};
            args.ctx = cs, args.line = n->line;
            call_args(r, &call->a, s, &args);
            gather(r, out, invoke(r, callee, &args), 0, n->line);
            return;
        }
        case S_FILTER_BLOCK: {
            jv *body = body_string(r, &n->a, s);
            gather(r, out, apply_filter(r, n->x, body, s), 0, n->line);
            return;
        }
        default:
            gather(r, out, eval(r, n, s), 0, n->line);
    }
}

static void exec_body(rt *r, nlist *body, scope *s, sbp *out) {
    for (size_t i = 0; i < body->n && !r->brk && !r->cont; i++) exec_stmt(r, body->a[i], s, out);
}

struct jinja_prog {
    jarena *a;
    nlist body;
};

static int compile_into(jinja_prog *pg, const char *tmpl, size_t tmpl_len, jerr *e) {
    jarena *was = cur;
    cur = pg->a;
    if (setjmp(e->jb)) { cur = was; return -1; }
    parser p = {e, {0}, 0, 0};
    lex(e, tmpl, tmpl_len, &p.ts);
    while (peek(&p)->t != T_EOF) nl_push(&p, &pg->body, parse_any(&p));
    cur = was;
    return 0;
}

jinja_prog *jinja_compile(const char *tmpl, size_t tmpl_len, char *why, size_t why_len) {
    jinja_prog *pg = calloc(1, sizeof(*pg));
    if (!pg) return NULL;
    pg->a = jarena_new();
    jerr e;
    memset(&e, 0, sizeof(e));
    e.a = pg->a, e.why = why, e.wl = why_len;
    if (compile_into(pg, tmpl, tmpl_len, &e) != 0) {
        jarena_free(pg->a);
        free(pg);
        return NULL;
    }
    return pg;
}

void jinja_prog_free(jinja_prog *pg) {
    if (!pg) return;
    jarena_free(pg->a);
    free(pg);
}

static void mark_input(jv *v, int depth) {
    if (depth > JINJA_RECURSIVE_LIMIT) return;
    if (v->t == J_STR && !v->u.s.p) v->flags |= JV_F_INPUT;
    else if (v->t == J_LIST) for (size_t i = 0; i < v->u.l.n; i++) mark_input(v->u.l.a[i], depth + 1);
    else if (v->t == J_MAP) for (size_t i = 0; i < v->u.m.n; i++) mark_input(v->u.m.v[i], depth + 1);
}

static scope *root_scope(rt *r, jv *ctx) {
    jarena *a = r->e->a;
    scope *g = scope_new(r, NULL);
    set_val(r, g, "true", jv_bool(1)), set_val(r, g, "True", jv_bool(1));
    set_val(r, g, "false", jv_bool(0)), set_val(r, g, "False", jv_bool(0));
    set_val(r, g, "none", jv_none()), set_val(r, g, "None", jv_none());
    for (size_t i = 0; ctx && ctx->t == J_MAP && i < ctx->u.m.n; i++) {
        jv *k = ctx->u.m.k[i], *v = ctx->u.m.v[i];
        if (k->t != J_STR) continue;
        const int model_token = (k->u.s.n == 9 && !memcmp(k->u.s.s, "bos_token", 9)) || (k->u.s.n == 9 && !memcmp(k->u.s.s, "eos_token", 9));
        if (model_token && v->t == J_STR) v = jv_str(a, v->u.s.s, v->u.s.n);
        else if (!r->stats) mark_input(v, 0);
        map_set(a, g->env, k, v);
    }
    return g;
}

static int run_prog(jarena *a, nlist *body, jv *ctx, int stats, char **out, size_t *out_len, jinja_ends *ends, jerr *e) {
    rt r;
    memset(&r, 0, sizeof(r));
    r.e = e, r.stats = stats, r.now = time(NULL);
    scope *g = root_scope(&r, ctx);
    sbp o = {0};
    exec_body(&r, body, g, &o);
    *out = astr(a, o.b.p ? o.b.p : "", o.b.n);
    *out_len = o.b.n;
    if (ends) {
        memset(ends, 0, sizeof(*ends));
        ends->n_parts = o.np;
        if (o.np) {
            ends->first_len = o.p[0].end, ends->first_input = o.p[0].input;
            ends->last_len = o.p[o.np - 1].end - (o.np > 1 ? o.p[o.np - 2].end : 0), ends->last_input = o.p[o.np - 1].input;
        }
    }
    return 0;
}

int jinja_render_prog_ends(jarena *a, const jinja_prog *pg, jv *ctx, char **out, size_t *out_len, jinja_ends *ends, char *why,
                           size_t why_len) {
    jerr e;
    memset(&e, 0, sizeof(e));
    e.a = a, e.why = why, e.wl = why_len;
    jarena *was = cur;
    cur = a;
    if (setjmp(e.jb)) { cur = was; return -1; }
    run_prog(a, (nlist *)&pg->body, ctx, 0, out, out_len, ends, &e);
    cur = was;
    return 0;
}

int jinja_render_prog(jarena *a, const jinja_prog *pg, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len) {
    return jinja_render_prog_ends(a, pg, ctx, out, out_len, NULL, why, why_len);
}

static int render_with(jarena *a, const char *tmpl, size_t tmpl_len, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len, int stats);

int jinja_render(jarena *a, const char *tmpl, size_t tmpl_len, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len) {
    return render_with(a, tmpl, tmpl_len, ctx, out, out_len, why, why_len, 0);
}

int jinja_render_stats(jarena *a, const char *tmpl, size_t tmpl_len, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len) {
    return render_with(a, tmpl, tmpl_len, ctx, out, out_len, why, why_len, 1);
}

static int render_with(jarena *a, const char *tmpl, size_t tmpl_len, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len, int stats) {
    jerr e;
    memset(&e, 0, sizeof(e));
    e.a = a, e.why = why, e.wl = why_len;
    jarena *was = cur;
    cur = a;
    if (setjmp(e.jb)) { cur = was; return -1; }
    parser p = {&e, {0}, 0, 0};
    lex(&e, tmpl, tmpl_len, &p.ts);
    nlist body = {0};
    while (peek(&p)->t != T_EOF) nl_push(&p, &body, parse_any(&p));
    run_prog(a, &body, ctx, stats, out, out_len, NULL, &e);
    cur = was;
    return 0;
}
