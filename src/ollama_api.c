#include "ollama_api.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ag_say(char *why, size_t why_len, const char *fmt, ...);

ostr os_z(const char *z) { return (ostr){z ? z : "", z ? strlen(z) : 0}; }
ostr os_dup(jarena *a, ostr x) { return (ostr){jarena_strndup(a, x.s ? x.s : "", x.n), x.n}; }
int os_eq(ostr a, ostr b) { return a.n == b.n && (!a.n || !memcmp(a.s, b.s, a.n)); }
int os_eqz(ostr a, const char *z) { return os_eq(a, os_z(z)); }
int os_has_prefix(ostr s, ostr p) { return s.n >= p.n && (!p.n || !memcmp(s.s, p.s, p.n)); }
int os_has_suffix(ostr s, ostr p) { return s.n >= p.n && (!p.n || !memcmp(s.s + s.n - p.n, p.s, p.n)); }
long os_index(ostr s, ostr sub) {
    if (!sub.n) return 0;
    if (sub.n > s.n) return -1;
    for (size_t i = 0; i + sub.n <= s.n; i++)
        if (s.s[i] == sub.s[0] && !memcmp(s.s + i, sub.s, sub.n)) return (long)i;
    return -1;
}
long os_last_index(ostr s, ostr sub) {
    if (!sub.n) return (long)s.n;
    if (sub.n > s.n) return -1;
    for (size_t i = s.n - sub.n + 1; i-- > 0;)
        if (s.s[i] == sub.s[0] && !memcmp(s.s + i, sub.s, sub.n)) return (long)i;
    return -1;
}
int os_contains(ostr s, ostr sub) { return os_index(s, sub) >= 0; }
ostr os_from(ostr s, size_t i) { return i >= s.n ? (ostr){s.s + s.n, 0} : (ostr){s.s + i, s.n - i}; }
ostr os_to(ostr s, size_t i) { return (ostr){s.s, i < s.n ? i : s.n}; }

uint32_t os_rune(ostr s, size_t at, size_t *size) {
    const unsigned char *p = (const unsigned char *)s.s + at;
    const size_t left = s.n - at;
    *size = 1;
    if (!left) return 0xFFFD;
    const unsigned c = p[0];
    if (c < 0x80) return c;
    if (c < 0xC2 || c > 0xF4) return 0xFFFD;
    if (c < 0xE0) {
        if (left < 2 || (p[1] & 0xC0) != 0x80) return 0xFFFD;
        *size = 2;
        return ((c & 0x1F) << 6) | (p[1] & 0x3F);
    }
    if (c < 0xF0) {
        if (left < 3 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) return 0xFFFD;
        if (c == 0xE0 && p[1] < 0xA0) return 0xFFFD;
        if (c == 0xED && p[1] > 0x9F) return 0xFFFD;
        *size = 3;
        return ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    }
    if (left < 4 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) return 0xFFFD;
    if (c == 0xF0 && p[1] < 0x90) return 0xFFFD;
    if (c == 0xF4 && p[1] > 0x8F) return 0xFFFD;
    *size = 4;
    return ((c & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
}
static uint32_t last_rune(ostr s, size_t *size) {
    *size = 0;
    if (!s.n) return 0xFFFD;
    const unsigned char *p = (const unsigned char *)s.s;
    if (p[s.n - 1] < 0x80) { *size = 1; return p[s.n - 1]; }
    size_t start = s.n - 1;
    const size_t lim = s.n >= 4 ? s.n - 4 : 0;
    while (start > lim && (p[start] & 0xC0) == 0x80) start--;
    size_t sz;
    const uint32_t r = os_rune(s, start, &sz);
    if (start + sz != s.n) { *size = 1; return 0xFFFD; }
    *size = sz;
    return r;
}
int os_is_space(uint32_t r) {
    if (r <= 0xFF) return r == '\t' || r == '\n' || r == '\v' || r == '\f' || r == '\r' || r == ' ' || r == 0x85 || r == 0xA0;
    return r == 0x1680 || (r >= 0x2000 && r <= 0x200A) || r == 0x2028 || r == 0x2029 || r == 0x202F || r == 0x205F || r == 0x3000;
}
extern const int ag_go_letter_n, ag_go_digit_n, ag_go_print_n;
extern const uint32_t ag_go_letter[][2], ag_go_digit[][2], ag_go_print[][2];
static int in_ranges(const uint32_t (*t)[2], int n, uint32_t r) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (r < t[mid][0]) hi = mid - 1;
        else if (r > t[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
int os_is_letter(uint32_t r) { return in_ranges(ag_go_letter, ag_go_letter_n, r); }
int os_is_digit(uint32_t r) { return in_ranges(ag_go_digit, ag_go_digit_n, r); }
int os_is_print(uint32_t r) { return in_ranges(ag_go_print, ag_go_print_n, r); }
ostr os_upper(jarena *a, ostr s) {
    char *d = jarena_alloc(a, s.n + 1);
    for (size_t i = 0; i < s.n; i++) d[i] = s.s[i] >= 'a' && s.s[i] <= 'z' ? (char)(s.s[i] - 32) : s.s[i];
    d[s.n] = 0;
    return (ostr){d, s.n};
}
size_t os_count(ostr s, ostr sub) {
    if (!sub.n) return 0;
    size_t c = 0;
    for (size_t i = 0; i + sub.n <= s.n;) {
        if (!memcmp(s.s + i, sub.s, sub.n)) { c++; i += sub.n; } else i++;
    }
    return c;
}
ostr os_trim_left_space(ostr s) {
    size_t i = 0;
    while (i < s.n) {
        size_t sz;
        const uint32_t r = os_rune(s, i, &sz);
        if (!os_is_space(r)) break;
        i += sz;
    }
    return os_from(s, i);
}
ostr os_trim_right_space(ostr s) {
    while (s.n) {
        size_t sz;
        const uint32_t r = last_rune(s, &sz);
        if (!os_is_space(r)) break;
        s.n -= sz;
    }
    return s;
}
ostr os_trim_space(ostr s) { return os_trim_right_space(os_trim_left_space(s)); }
static int in_cut(char c, const char *cut) { return c && strchr(cut, c) != NULL; }
ostr os_trim_left(ostr s, const char *cut) { size_t i = 0; while (i < s.n && in_cut(s.s[i], cut)) i++; return os_from(s, i); }
ostr os_trim_right(ostr s, const char *cut) { while (s.n && in_cut(s.s[s.n - 1], cut)) s.n--; return s; }
ostr os_trim(ostr s, const char *cut) { return os_trim_right(os_trim_left(s, cut), cut); }
ostr os_trim_prefix(ostr s, ostr p) { return os_has_prefix(s, p) ? os_from(s, p.n) : s; }
ostr os_trim_suffix(ostr s, ostr p) { return os_has_suffix(s, p) ? os_to(s, s.n - p.n) : s; }
ostr os_lower(jarena *a, ostr s) {
    char *d = jarena_alloc(a, s.n + 1);
    for (size_t i = 0; i < s.n; i++) d[i] = s.s[i] >= 'A' && s.s[i] <= 'Z' ? (char)(s.s[i] + 32) : s.s[i];
    d[s.n] = 0;
    return (ostr){d, s.n};
}
size_t os_trailing_ws(ostr s) {
    size_t total = 0;
    while (s.n) {
        size_t sz;
        const uint32_t r = last_rune(s, &sz);
        if ((r == 0xFFFD && sz == 1) || !os_is_space(r)) break;
        total += sz;
        s.n -= sz;
    }
    return total;
}
size_t os_overlap(ostr s, ostr delim) {
    const size_t max = delim.n < s.n ? delim.n : s.n;
    for (size_t i = max; i > 0; i--)
        if (!memcmp(s.s + s.n - i, delim.s, i)) return i;
    return 0;
}

void sb_put(osb *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2 + 64;
        b->s = realloc(b->s, b->cap);
    }
    if (n) memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}
void sb_puts(osb *b, const char *z) { sb_put(b, z, strlen(z)); }
void sb_os(osb *b, ostr s) { sb_put(b, s.s, s.n); }
void sb_putc(osb *b, char c) { sb_put(b, &c, 1); }
void sb_rune(osb *b, uint32_t r) {
    char u[4];
    if (r > 0x10FFFF || (r >= 0xD800 && r <= 0xDFFF)) r = 0xFFFD;
    if (r < 0x80) { u[0] = (char)r; sb_put(b, u, 1); }
    else if (r < 0x800) { u[0] = (char)(0xC0 | (r >> 6)); u[1] = (char)(0x80 | (r & 0x3F)); sb_put(b, u, 2); }
    else if (r < 0x10000) { u[0] = (char)(0xE0 | (r >> 12)); u[1] = (char)(0x80 | ((r >> 6) & 0x3F)); u[2] = (char)(0x80 | (r & 0x3F)); sb_put(b, u, 3); }
    else { u[0] = (char)(0xF0 | (r >> 18)); u[1] = (char)(0x80 | ((r >> 12) & 0x3F)); u[2] = (char)(0x80 | ((r >> 6) & 0x3F)); u[3] = (char)(0x80 | (r & 0x3F)); sb_put(b, u, 4); }
}
void sb_putf(osb *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    const int k = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    sb_put(b, tmp, k < 0 ? 0 : (size_t)k < sizeof(tmp) ? (size_t)k : sizeof(tmp) - 1);
}
void sb_reset(osb *b) { b->n = 0; if (b->s) b->s[0] = 0; }
ostr sb_str(const osb *b) { return (ostr){b->s ? b->s : "", b->n}; }
ostr sb_take(jarena *a, const osb *b) { return os_dup(a, sb_str(b)); }
void sb_free(osb *b) { free(b->s); b->s = NULL; b->n = b->cap = 0; }

ov *ov_new(jarena *a, int k) { ov *v = jarena_alloc(a, sizeof(*v)); memset(v, 0, sizeof(*v)); v->k = k; return v; }
ov *ov_str(jarena *a, ostr s) { ov *v = ov_new(a, OV_STR); v->s = os_dup(a, s); return v; }
ov *ov_int(jarena *a, long long i) { ov *v = ov_new(a, OV_INT); v->i = i; return v; }
ov *ov_f64(jarena *a, double f) { ov *v = ov_new(a, OV_F64); v->f = f; return v; }
ov *ov_bool(jarena *a, int b) { ov *v = ov_new(a, OV_BOOL); v->b = b != 0; return v; }
static void grow(jarena *a, ov *l, int keys) {
    if (l->na < l->cap) return;
    const size_t cap = l->cap ? l->cap * 2 : 4;
    ov **na = jarena_alloc(a, sizeof(*na) * cap);
    if (l->na) memcpy(na, l->a, sizeof(*na) * l->na);
    l->a = na;
    if (keys) {
        ostr *nk = jarena_alloc(a, sizeof(*nk) * cap);
        if (l->na) memcpy(nk, l->key, sizeof(*nk) * l->na);
        l->key = nk;
    }
    l->cap = cap;
}
void ov_push(jarena *a, ov *l, ov *x) { grow(a, l, 0); l->a[l->na++] = x; }
static void map_add(jarena *a, ov *m, ostr key, ov *x) { grow(a, m, 1); m->key[m->na] = key; m->a[m->na++] = x; }
void ov_set(jarena *a, ov *m, ostr key, ov *x) {
    for (size_t i = 0; i < m->na; i++) if (os_eq(m->key[i], key)) { m->a[i] = x; return; }
    map_add(a, m, os_dup(a, key), x);
}
ov *ov_get(const ov *m, ostr key) {
    if (!m || m->k != OV_MAP) return NULL;
    for (size_t i = m->na; i-- > 0;) if (os_eq(m->key[i], key)) return m->a[i];
    return NULL;
}
static int eq_fold(ostr a, const char *z) {
    const size_t n = strlen(z);
    if (a.n != n) return 0;
    for (size_t i = 0; i < n; i++) {
        char x = a.s[i], y = z[i];
        if (x >= 'A' && x <= 'Z') x = (char)(x + 32);
        if (y >= 'A' && y <= 'Z') y = (char)(y + 32);
        if (x != y) return 0;
    }
    return 1;
}
ov *ov_field(const ov *m, const char *name) {
    if (!m || m->k != OV_MAP) return NULL;
    for (size_t i = m->na; i-- > 0;) if (eq_fold(m->key[i], name)) return m->a[i];
    return NULL;
}
static ostr field_str(const ov *m, const char *name) {
    if (!m || m->k != OV_MAP) return (ostr){"", 0};
    for (size_t i = m->na; i-- > 0;)
        if (eq_fold(m->key[i], name) && m->a[i]->k != OV_NIL) return m->a[i]->k == OV_STR ? m->a[i]->s : (ostr){"", 0};
    return (ostr){"", 0};
}
int ov_finite(const ov *v) {
    if (!v) return 1;
    if (v->k == OV_F64) return isfinite(v->f);
    if (v->k == OV_LIST || v->k == OV_MAP) for (size_t i = 0; i < v->na; i++) if (!ov_finite(v->a[i])) return 0;
    return 1;
}
ostr ov_sval(const ov *v) { return v && v->k == OV_STR ? v->s : (ostr){"", 0}; }

typedef struct { jarena *a; const char *s; size_t n, i; char *why; size_t why_len; int err; } jp;
static void jp_ws(jp *p) { while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r')) p->i++; }
static ov *jp_fail(jp *p, const char *what) {
    if (!p->err) ag_say(p->why, p->why_len, "invalid JSON: %s at offset %zu", what, p->i);
    p->err = 1;
    return NULL;
}
static int hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        const char c = s[k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}
static int jp_string(jp *p, ostr *out) {
    if (p->i >= p->n || p->s[p->i] != '"') return 0;
    p->i++;
    osb b = {0};
    sb_put(&b, "", 0);
    while (p->i < p->n) {
        const unsigned char c = (unsigned char)p->s[p->i];
        if (c == '"') {
            p->i++;
            *out = sb_take(p->a, &b);
            sb_free(&b);
            return 1;
        }
        if (c < 0x20) { sb_free(&b); jp_fail(p, "a control character in a string"); return 0; }
        if (c == '\\') {
            if (p->i + 1 >= p->n) break;
            const char e = p->s[p->i + 1];
            p->i += 2;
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
                    uint32_t r;
                    if (p->i + 4 > p->n || !hex4(p->s + p->i, &r)) { sb_free(&b); jp_fail(p, "a bad \\u escape"); return 0; }
                    p->i += 4;
                    if (r >= 0xD800 && r < 0xE000) {
                        uint32_t r2;
                        if (r < 0xDC00 && p->i + 6 <= p->n && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u' && hex4(p->s + p->i + 2, &r2) &&
                            r2 >= 0xDC00 && r2 < 0xE000) {
                            r = 0x10000 + ((r - 0xD800) << 10) + (r2 - 0xDC00);
                            p->i += 6;
                        } else r = 0xFFFD;
                    }
                    sb_rune(&b, r);
                    break;
                }
                default: sb_free(&b); jp_fail(p, "a bad escape"); return 0;
            }
            continue;
        }
        if (c < 0x80) { sb_putc(&b, (char)c); p->i++; continue; }
        size_t sz;
        const uint32_t r = os_rune((ostr){p->s, p->n}, p->i, &sz);
        if (r == 0xFFFD && sz == 1) sb_rune(&b, 0xFFFD);
        else sb_put(&b, p->s + p->i, sz);
        p->i += sz;
    }
    sb_free(&b);
    jp_fail(p, "an unfinished string");
    return 0;
}
static ov *jp_value(jp *p, int depth) {
    if (depth > 10000) return jp_fail(p, "too deep");
    jp_ws(p);
    if (p->i >= p->n) return jp_fail(p, "the end");
    const char c = p->s[p->i];
    if (c == '{') {
        p->i++;
        ov *m = ov_new(p->a, OV_MAP);
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == '}') { p->i++; return m; }
        for (;;) {
            jp_ws(p);
            ostr k;
            if (!jp_string(p, &k)) return p->err ? NULL : jp_fail(p, "a key");
            jp_ws(p);
            if (p->i >= p->n || p->s[p->i] != ':') return jp_fail(p, "':'");
            p->i++;
            ov *v = jp_value(p, depth + 1);
            if (!v) return NULL;
            map_add(p->a, m, k, v);
            jp_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == '}') { p->i++; return m; }
            return jp_fail(p, "',' or '}'");
        }
    }
    if (c == '[') {
        p->i++;
        ov *l = ov_new(p->a, OV_LIST);
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == ']') { p->i++; return l; }
        for (;;) {
            ov *v = jp_value(p, depth + 1);
            if (!v) return NULL;
            ov_push(p->a, l, v);
            jp_ws(p);
            if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == ']') { p->i++; return l; }
            return jp_fail(p, "',' or ']'");
        }
    }
    if (c == '"') {
        ostr s;
        if (!jp_string(p, &s)) return NULL;
        ov *v = ov_new(p->a, OV_STR);
        v->s = s;
        return v;
    }
    if (p->n - p->i >= 4 && !memcmp(p->s + p->i, "true", 4)) { p->i += 4; return ov_bool(p->a, 1); }
    if (p->n - p->i >= 5 && !memcmp(p->s + p->i, "false", 5)) { p->i += 5; return ov_bool(p->a, 0); }
    if (p->n - p->i >= 4 && !memcmp(p->s + p->i, "null", 4)) { p->i += 4; return ov_new(p->a, OV_NIL); }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const size_t st = p->i;
        if (p->s[p->i] == '-') p->i++;
        if (p->i >= p->n) return jp_fail(p, "a number");
        if (p->s[p->i] == '0') p->i++;
        else if (p->s[p->i] >= '1' && p->s[p->i] <= '9') while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
        else return jp_fail(p, "a number");
        if (p->i < p->n && p->s[p->i] == '.') {
            p->i++;
            if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return jp_fail(p, "a number's fraction");
            while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
        }
        if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
            p->i++;
            if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) p->i++;
            if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return jp_fail(p, "a number's exponent");
            while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
        }
        ov *v = ov_new(p->a, OV_NUM);
        v->s = os_dup(p->a, (ostr){p->s + st, p->i - st});
        v->f = strtod(v->s.s, NULL);
        if (isinf(v->f)) return jp_fail(p, "a number out of range");
        return v;
    }
    return jp_fail(p, "a value");
}
ov *ov_parse(jarena *a, const char *s, size_t n, char *why, size_t why_len) {
    jp p = {a, s, n, 0, why, why_len, 0};
    ov *v = jp_value(&p, 0);
    if (!v) return NULL;
    jp_ws(&p);
    if (p.i != n) return jp_fail(&p, "something after the value");
    return v;
}
ov *ov_any(jarena *a, const ov *v, int use_number) {
    if (!v) return NULL;
    switch (v->k) {
        case OV_NUM: if (use_number) { ov *x = ov_new(a, OV_NUM); *x = *v; return x; } return ov_f64(a, v->f);
        case OV_LIST: { ov *l = ov_new(a, OV_LIST); for (size_t i = 0; i < v->na; i++) ov_push(a, l, ov_any(a, v->a[i], use_number)); return l; }
        case OV_MAP: { ov *m = ov_new(a, OV_MAP); for (size_t i = 0; i < v->na; i++) map_add(a, m, v->key[i], ov_any(a, v->a[i], use_number)); return m; }
        default: { ov *x = ov_new(a, v->k); *x = *v; return x; }
    }
}
ov *ov_ordered(jarena *a, const ov *m) {
    ov *o = ov_new(a, OV_MAP);
    o->ordered = 1;
    for (size_t i = 0; i < m->na; i++) ov_set(a, o, m->key[i], ov_any(a, m->a[i], 0));
    return o;
}

void oj_str(osb *b, ostr s, int html) {
    static const char hex[] = "0123456789abcdef";
    sb_putc(b, '"');
    size_t i = 0, start = 0;
    while (i < s.n) {
        const unsigned char c = (unsigned char)s.s[i];
        if (c < 0x80) {
            if (c >= 0x20 && c != '"' && c != '\\' && (!html || (c != '<' && c != '>' && c != '&'))) { i++; continue; }
            sb_put(b, s.s + start, i - start);
            switch (c) {
                case '\\': case '"': sb_putc(b, '\\'); sb_putc(b, (char)c); break;
                case '\b': sb_puts(b, "\\b"); break;
                case '\f': sb_puts(b, "\\f"); break;
                case '\n': sb_puts(b, "\\n"); break;
                case '\r': sb_puts(b, "\\r"); break;
                case '\t': sb_puts(b, "\\t"); break;
                default: sb_puts(b, "\\u00"); sb_putc(b, hex[c >> 4]); sb_putc(b, hex[c & 0xF]);
            }
            i++;
            start = i;
            continue;
        }
        size_t sz;
        const uint32_t r = os_rune(s, i, &sz);
        if (r == 0xFFFD && sz == 1) {
            sb_put(b, s.s + start, i - start);
            sb_puts(b, "\\ufffd");
            i += sz;
            start = i;
            continue;
        }
        if (r == 0x2028 || r == 0x2029) {
            sb_put(b, s.s + start, i - start);
            sb_puts(b, r == 0x2028 ? "\\u2028" : "\\u2029");
            i += sz;
            start = i;
            continue;
        }
        i += sz;
    }
    sb_put(b, s.s + start, s.n - start);
    sb_putc(b, '"');
}
static void shortest(double f, char *dig, int *dp) {
    char tmp[64];
    for (int p = 1; p <= 17; p++) {
        snprintf(tmp, sizeof(tmp), "%.*e", p - 1, f);
        if (strtod(tmp, NULL) == f) break;
    }
    int j = 0, e = 0;
    for (const char *q = tmp; *q && *q != 'e'; q++) if (*q >= '0' && *q <= '9') dig[j++] = *q;
    dig[j] = 0;
    const char *ep = strchr(tmp, 'e');
    if (ep) e = atoi(ep + 1);
    while (j > 1 && dig[j - 1] == '0') dig[--j] = 0;
    *dp = e + 1;
}
static void put_e(osb *b, const char *dig, int dp, int two) {
    const int nd = (int)strlen(dig), exp = dp - 1;
    sb_put(b, dig, 1);
    if (nd > 1) { sb_putc(b, '.'); sb_put(b, dig + 1, (size_t)(nd - 1)); }
    sb_putf(b, two ? "e%c%02d" : "e%c%d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
}
static void put_f(osb *b, const char *dig, int dp) {
    const int nd = (int)strlen(dig);
    if (dp <= 0) { sb_puts(b, "0."); for (int i = 0; i < -dp; i++) sb_putc(b, '0'); sb_put(b, dig, (size_t)nd); return; }
    if (dp >= nd) { sb_put(b, dig, (size_t)nd); for (int i = nd; i < dp; i++) sb_putc(b, '0'); return; }
    sb_put(b, dig, (size_t)dp);
    sb_putc(b, '.');
    sb_put(b, dig + dp, (size_t)(nd - dp));
}
static void go_float(osb *b, double f, int json) {
    if (f == 0) { sb_puts(b, signbit(f) && !json ? "-0" : signbit(f) ? "-0" : "0"); return; }
    if (isnan(f)) { sb_puts(b, "NaN"); return; }
    if (isinf(f)) { sb_puts(b, f > 0 ? "+Inf" : "-Inf"); return; }
    if (f < 0) { sb_putc(b, '-'); f = -f; }
    char dig[32];
    int dp;
    shortest(f, dig, &dp);
    if (json) { if (f < 1e-6 || f >= 1e21) put_e(b, dig, dp, 0); else put_f(b, dig, dp); return; }
    const int exp = dp - 1;
    if (exp < -4 || exp >= 6) put_e(b, dig, dp, 1);
    else put_f(b, dig, dp);
}
void oj_float(osb *b, double f) { go_float(b, f, 1); }
void og_float(osb *b, double f) { go_float(b, f, 0); }
static int key_cmp(const void *x, const void *y) {
    const ostr *a = *(const ostr *const *)x, *c = *(const ostr *const *)y;
    const size_t n = a->n < c->n ? a->n : c->n;
    const int r = n ? memcmp(a->s, c->s, n) : 0;
    return r ? r : (a->n < c->n ? -1 : a->n > c->n);
}
void oj_any(osb *b, const ov *v, int html) {
    if (!v) { sb_puts(b, "null"); return; }
    switch (v->k) {
        case OV_NIL: sb_puts(b, "null"); return;
        case OV_BOOL: sb_puts(b, v->b ? "true" : "false"); return;
        case OV_F64: oj_float(b, v->f); return;
        case OV_INT: sb_putf(b, "%lld", v->i); return;
        case OV_NUM: sb_os(b, v->s); return;
        case OV_STR: oj_str(b, v->s, html); return;
        case OV_LIST:
            sb_putc(b, '[');
            for (size_t i = 0; i < v->na; i++) { if (i) sb_putc(b, ','); oj_any(b, v->a[i], html); }
            sb_putc(b, ']');
            return;
        case OV_MAP: {
            sb_putc(b, '{');
            if (v->ordered) {
                for (size_t i = 0; i < v->na; i++) {
                    if (i) sb_putc(b, ',');
                    oj_str(b, v->key[i], 1);
                    sb_putc(b, ':');
                    oj_any(b, v->a[i], 1);
                }
            } else {
                const ostr **ks = malloc(sizeof(*ks) * (v->na + 1));
                size_t nk = 0;
                for (size_t i = 0; i < v->na; i++) {
                    int dup = 0;
                    for (size_t j = 0; j < nk; j++) if (os_eq(*ks[j], v->key[i])) dup = 1;
                    if (!dup) ks[nk++] = &v->key[i];
                }
                qsort(ks, nk, sizeof(*ks), key_cmp);
                for (size_t i = 0; i < nk; i++) {
                    if (i) sb_putc(b, ',');
                    oj_str(b, *ks[i], html);
                    sb_putc(b, ':');
                    oj_any(b, ov_get(v, *ks[i]), html);
                }
                free(ks);
            }
            sb_putc(b, '}');
            return;
        }
    }
}
void og_any(osb *b, const ov *v) {
    if (!v || v->k == OV_NIL) { sb_puts(b, "<nil>"); return; }
    switch (v->k) {
        case OV_BOOL: sb_puts(b, v->b ? "true" : "false"); return;
        case OV_F64: og_float(b, v->f); return;
        case OV_INT: sb_putf(b, "%lld", v->i); return;
        case OV_NUM: sb_os(b, v->s); return;
        case OV_STR: sb_os(b, v->s); return;
        case OV_LIST:
            sb_putc(b, '[');
            for (size_t i = 0; i < v->na; i++) { if (i) sb_putc(b, ' '); og_any(b, v->a[i]); }
            sb_putc(b, ']');
            return;
        case OV_MAP: {
            sb_puts(b, "map[");
            const ostr **ks = malloc(sizeof(*ks) * (v->na + 1));
            size_t nk = 0;
            for (size_t i = 0; i < v->na; i++) {
                int dup = 0;
                for (size_t j = 0; j < nk; j++) if (os_eq(*ks[j], v->key[i])) dup = 1;
                if (!dup) ks[nk++] = &v->key[i];
            }
            if (!v->ordered) qsort(ks, nk, sizeof(*ks), key_cmp);
            for (size_t i = 0; i < nk; i++) {
                if (i) sb_putc(b, ' ');
                sb_os(b, *ks[i]);
                sb_putc(b, ':');
                og_any(b, ov_get(v, *ks[i]));
            }
            free(ks);
            sb_putc(b, ']');
            return;
        }
    }
}

static const char *const PROP_KEYS[] = {"anyOf", "type", "items", "description", "enum", "properties", "required", NULL};
static const char *const PARAM_KEYS[] = {"type", "$defs", "items", "required", "properties", NULL};
static int modeled(ostr k, const char *const *known) { for (int i = 0; known[i]; i++) if (eq_fold(k, known[i])) return 1; return 0; }
static void put_extra(osb *b, const ov *extra, const char *const *known, int empty, int html) {
    if (!extra || !extra->na) { sb_putc(b, '}'); return; }
    ov tmp = *extra;
    tmp.ordered = 0;
    osb e = {0};
    oj_any(&e, &tmp, html);
    const ostr **ks = malloc(sizeof(*ks) * (extra->na + 1));
    size_t nk = 0;
    for (size_t i = 0; i < extra->na; i++) {
        int dup = 0;
        for (size_t j = 0; j < nk; j++) if (os_eq(*ks[j], extra->key[i])) dup = 1;
        if (!dup) ks[nk++] = &extra->key[i];
    }
    qsort(ks, nk, sizeof(*ks), key_cmp);
    for (size_t i = 0; i < nk; i++) {
        if (modeled(*ks[i], known)) continue;
        if (!empty) sb_putc(b, ',');
        empty = 0;
        oj_str(b, *ks[i], html);
        sb_putc(b, ':');
        oj_any(b, ov_get(extra, *ks[i]), html);
    }
    free(ks);
    sb_free(&e);
    sb_putc(b, '}');
}
void oj_ptype(osb *b, const ostr *t, size_t n, int html) {
    if (n == 1) { oj_str(b, t[0], html); return; }
    if (!t) { sb_puts(b, "null"); return; }
    sb_putc(b, '[');
    for (size_t i = 0; i < n; i++) { if (i) sb_putc(b, ','); oj_str(b, t[i], html); }
    sb_putc(b, ']');
}
ostr oa_ptype_string(jarena *a, const ostr *t, size_t n) {
    if (!n) return (ostr){"", 0};
    if (n == 1) return t[0];
    osb b = {0};
    sb_putc(&b, '[');
    for (size_t i = 0; i < n; i++) { if (i) sb_putc(&b, ' '); sb_os(&b, t[i]); }
    sb_putc(&b, ']');
    ostr r = sb_take(a, &b);
    sb_free(&b);
    return r;
}
static int any_empty(const ov *v) { return !v || v->k == OV_NIL; }
void oj_props(osb *b, const oa_props *p, int html) {
    if (!p) { sb_puts(b, "null"); return; }
    sb_putc(b, '{');
    for (size_t i = 0; i < p->n; i++) {
        if (i) sb_putc(b, ',');
        oj_str(b, p->k[i], 1);
        sb_putc(b, ':');
        oj_prop(b, p->v[i], 1);
    }
    sb_putc(b, '}');
    (void)html;
}
void oj_prop(osb *b, const oa_prop *p, int html) {
    sb_putc(b, '{');
    int empty = 1;
#define SEP() do { if (!empty) sb_putc(b, ','); empty = 0; } while (0)
    if (p->n_any_of) {
        SEP();
        sb_puts(b, "\"anyOf\":[");
        for (size_t i = 0; i < p->n_any_of; i++) { if (i) sb_putc(b, ','); oj_prop(b, p->any_of[i], html); }
        sb_putc(b, ']');
    }
    if (p->n_type) { SEP(); sb_puts(b, "\"type\":"); oj_ptype(b, p->type, p->n_type, html); }
    if (!any_empty(p->items)) { SEP(); sb_puts(b, "\"items\":"); oj_any(b, p->items, html); }
    if (p->description.n) { SEP(); sb_puts(b, "\"description\":"); oj_str(b, p->description, html); }
    if (p->enum_ && p->enum_->na) { SEP(); sb_puts(b, "\"enum\":"); oj_any(b, p->enum_, html); }
    if (p->props) { SEP(); sb_puts(b, "\"properties\":"); oj_props(b, p->props, html); }
    if (p->n_required) {
        SEP();
        sb_puts(b, "\"required\":[");
        for (size_t i = 0; i < p->n_required; i++) { if (i) sb_putc(b, ','); oj_str(b, p->required[i], html); }
        sb_putc(b, ']');
    }
#undef SEP
    put_extra(b, p->extra, PROP_KEYS, empty, html);
}
void oj_tool(osb *b, const oa_tool *t, int html) {
    sb_puts(b, "{\"type\":");
    oj_str(b, t->type, html);
    if (!any_empty(t->items)) { sb_puts(b, ",\"items\":"); oj_any(b, t->items, html); }
    sb_puts(b, ",\"function\":{\"name\":");
    oj_str(b, t->name, html);
    if (t->description.n) { sb_puts(b, ",\"description\":"); oj_str(b, t->description, html); }
    sb_puts(b, ",\"parameters\":");
    oj_params(b, t, html);
    sb_puts(b, "}}");
}
void oj_function(osb *b, const oa_tool *t, int html) {
    sb_puts(b, "{\"name\":");
    oj_str(b, t->name, html);
    if (t->description.n) { sb_puts(b, ",\"description\":"); oj_str(b, t->description, html); }
    sb_puts(b, ",\"parameters\":");
    oj_params(b, t, html);
    sb_putc(b, '}');
}
void oj_params(osb *b, const oa_tool *t, int html) {
    sb_puts(b, "{\"type\":");
    oj_str(b, t->ptype, html);
    if (!any_empty(t->defs)) { sb_puts(b, ",\"$defs\":"); oj_any(b, t->defs, html); }
    if (!any_empty(t->pitems)) { sb_puts(b, ",\"items\":"); oj_any(b, t->pitems, html); }
    if (t->n_required) {
        sb_puts(b, ",\"required\":[");
        for (size_t i = 0; i < t->n_required; i++) { if (i) sb_putc(b, ','); oj_str(b, t->required[i], html); }
        sb_putc(b, ']');
    }
    sb_puts(b, ",\"properties\":");
    oj_props(b, t->props, html);
    put_extra(b, t->extra, PARAM_KEYS, 0, html);
}
void oj_args(osb *b, const ov *args, int html) {
    if (!args) { sb_puts(b, "{}"); return; }
    oj_any(b, args, html);
}

static ostr *strs_of(jarena *a, const ov *v, size_t *n) {
    *n = 0;
    if (!v || v->k != OV_LIST) return NULL;
    ostr *l = jarena_alloc(a, sizeof(*l) * (v->na + 1));
    for (size_t i = 0; i < v->na; i++) l[(*n)++] = ov_sval(v->a[i]);
    return l;
}
static ov *extra_of(jarena *a, const ov *m, const char *const *known) {
    ov *e = NULL;
    for (size_t i = 0; m && m->k == OV_MAP && i < m->na; i++) {
        if (modeled(m->key[i], known)) continue;
        if (!e) e = ov_new(a, OV_MAP);
        map_add(a, e, m->key[i], ov_any(a, m->a[i], 1));
    }
    return e;
}
static oa_prop *prop_of(jarena *a, const ov *m);
static oa_props *props_of(jarena *a, const ov *m) {
    if (!m || m->k != OV_MAP) return NULL;
    oa_props *p = jarena_alloc(a, sizeof(*p));
    p->k = jarena_alloc(a, sizeof(*p->k) * (m->na + 1));
    p->v = jarena_alloc(a, sizeof(*p->v) * (m->na + 1));
    p->n = 0;
    for (size_t i = 0; i < m->na; i++) {
        size_t j = 0;
        while (j < p->n && !os_eq(p->k[j], m->key[i])) j++;
        if (j == p->n) p->k[p->n++] = m->key[i];
        p->v[j] = prop_of(a, m->a[i]);
    }
    return p;
}
static oa_prop *prop_of(jarena *a, const ov *m) {
    oa_prop *p = jarena_alloc(a, sizeof(*p));
    memset(p, 0, sizeof(*p));
    if (!m || m->k != OV_MAP) return p;
    const ov *any = ov_field(m, "anyOf"), *ty = ov_field(m, "type");
    if (any && any->k == OV_LIST) {
        p->any_of = jarena_alloc(a, sizeof(*p->any_of) * (any->na + 1));
        for (size_t i = 0; i < any->na; i++) p->any_of[p->n_any_of++] = prop_of(a, any->a[i]);
    }
    if (ty && ty->k == OV_STR) {
        p->type = jarena_alloc(a, sizeof(*p->type));
        p->type[0] = ty->s;
        p->n_type = 1;
    } else if (ty && ty->k == OV_LIST) p->type = strs_of(a, ty, &p->n_type);
    p->items = ov_any(a, ov_field(m, "items"), 0);
    p->description = field_str(m, "description");
    const ov *en = ov_field(m, "enum");
    p->enum_ = en && en->k == OV_LIST ? ov_any(a, en, 0) : NULL;
    p->props = props_of(a, ov_field(m, "properties"));
    p->required = strs_of(a, ov_field(m, "required"), &p->n_required);
    p->extra = extra_of(a, m, PROP_KEYS);
    return p;
}
int oa_tools(jarena *a, const ov *list, oa_tool **out, int *n) {
    *out = NULL, *n = 0;
    if (!list || list->k != OV_LIST) return 0;
    oa_tool *t = jarena_alloc(a, sizeof(*t) * (list->na + 1));
    for (size_t i = 0; i < list->na; i++) {
        const ov *x = list->a[i], *fn = ov_field(x, "function"), *pa = ov_field(fn, "parameters");
        oa_tool *o = &t[i];
        memset(o, 0, sizeof(*o));
        o->type = field_str(x, "type");
        o->items = ov_any(a, ov_field(x, "items"), 0);
        o->name = field_str(fn, "name");
        o->description = field_str(fn, "description");
        o->ptype = field_str(pa, "type");
        o->defs = ov_any(a, ov_field(pa, "$defs"), 0);
        o->pitems = ov_any(a, ov_field(pa, "items"), 0);
        o->required = strs_of(a, ov_field(pa, "required"), &o->n_required);
        o->props = props_of(a, ov_field(pa, "properties"));
        o->extra = extra_of(a, pa, PARAM_KEYS);
    }
    *out = t, *n = (int)list->na;
    return 0;
}
oa_prop *oa_find_prop(const oa_props *p, ostr name) {
    for (size_t i = 0; p && i < p->n; i++) if (os_eq(p->k[i], name)) return p->v[i];
    return NULL;
}

int oa_think_bool(const oa_think *t) { return t && (t->k == OT_STR || (t->k == OT_BOOL && t->b)); }
ostr oa_think_string(const oa_think *t) {
    if (!t || t->k == OT_NIL) return (ostr){"", 0};
    if (t->k == OT_STR) return t->s;
    return t->b ? OSL("medium") : (ostr){"", 0};
}
static int think_eq(const oa_think *a, const oa_think *b) {
    return a->k == b->k && (a->k == OT_BOOL ? a->b == b->b : a->k == OT_STR ? os_eq(a->s, b->s) : 1);
}
int oa_thinking_supports(const oa_thinking *t, const oa_think *v) {
    if (!t || (v->k != OT_BOOL && v->k != OT_STR)) return 0;
    for (int i = 0; i < t->n; i++) if (think_eq(&t->v[i], v)) return 1;
    return 0;
}
int oa_thinking_valid(const oa_thinking *t) {
    if (!t || !t->n) return 0;
    for (int i = 0; i < t->n; i++) {
        if (t->v[i].k != OT_BOOL && t->v[i].k != OT_STR) return 0;
        if (t->v[i].k == OT_STR && !t->v[i].s.n) return 0;
        for (int j = 0; j < i; j++) if (think_eq(&t->v[j], &t->v[i])) return 0;
    }
    return oa_thinking_supports(t, &t->def);
}
oa_think oa_resolve_thinking(const oa_think *requested, const oa_thinking *t) {
    if (!oa_thinking_valid(t)) return *requested;
    if (requested->k == OT_BOOL) {
        if (!requested->b && !oa_thinking_supports(t, requested)) return t->v[0];
        return *requested;
    }
    if (requested->k == OT_STR && oa_thinking_supports(t, requested)) return *requested;
    return t->def;
}

static int calls_of(jarena *a, const ov *l, int openai, oa_call **out, int *n, char *why, size_t why_len) {
    *out = NULL, *n = 0;
    if (!l || l->k != OV_LIST) return 0;
    oa_call *c = jarena_alloc(a, sizeof(*c) * (l->na + 1));
    for (size_t i = 0; i < l->na; i++) {
        const ov *x = l->a[i], *fn = ov_field(x, "function");
        memset(&c[i], 0, sizeof(c[i]));
        c[i].id = field_str(x, "id");
        c[i].name = field_str(fn, "name");
        const ov *ar = ov_field(fn, "arguments");
        if (openai) {
            const ostr txt = field_str(fn, "arguments");
            char w[128];
            const ov *parsed = ov_parse(a, txt.s, txt.n, w, sizeof(w));
            if (!parsed || (parsed->k != OV_MAP && parsed->k != OV_NIL)) { ag_say(why, why_len, "invalid tool call arguments"); return -1; }
            c[i].args = parsed->k == OV_MAP ? ov_ordered(a, parsed) : ov_new(a, OV_NIL);
        } else {
            const ov *ix = ov_field(fn, "index");
            c[i].index = ix && ix->k == OV_NUM ? (long long)ix->f : 0;
            if (ar && ar->k != OV_MAP && ar->k != OV_NIL) { ag_say(why, why_len, "invalid tool call arguments"); return -1; }
            c[i].args = ar && ar->k == OV_MAP ? ov_ordered(a, ar) : ar ? ov_new(a, OV_NIL) : NULL;
        }
    }
    *out = c, *n = (int)l->na;
    return 0;
}
oa_msg *oa_message(jarena *a, const ov *m, char *why, size_t why_len) {
    oa_msg *o = jarena_alloc(a, sizeof(*o));
    memset(o, 0, sizeof(*o));
    o->role = os_lower(a, field_str(m, "role"));
    o->content = field_str(m, "content");
    o->thinking = field_str(m, "thinking");
    const ov *im = ov_field(m, "images");
    o->n_images = im && im->k == OV_LIST ? (int)im->na : 0;
    if (calls_of(a, ov_field(m, "tool_calls"), 0, &o->calls, &o->n_calls, why, why_len)) return NULL;
    o->tool_name = field_str(m, "tool_name");
    o->tool_call_id = field_str(m, "tool_call_id");
    return o;
}
static ostr name_from_id(const ov *msgs, ostr id) {
    for (size_t i = msgs->na; i-- > 0;) {
        const ov *tcs = ov_field(msgs->a[i], "tool_calls");
        for (size_t k = 0; tcs && tcs->k == OV_LIST && k < tcs->na; k++)
            if (os_eq(field_str(tcs->a[k], "id"), id)) return field_str(ov_field(tcs->a[k], "function"), "name");
    }
    return (ostr){"", 0};
}
static int push_msg(jarena *a, oa_msg **m, int *n, int *cap, oa_msg x) {
    if (*n == *cap) {
        *cap = *cap ? *cap * 2 : 8;
        oa_msg *nm = jarena_alloc(a, sizeof(*nm) * (size_t)*cap);
        if (*n) memcpy(nm, *m, sizeof(*nm) * (size_t)*n);
        *m = nm;
    }
    (*m)[(*n)++] = x;
    return 0;
}
static int openai_messages(jarena *a, const ov *msgs, oa_msg **out, int *nout, char *why, size_t why_len) {
    oa_msg *m = NULL;
    int n = 0, cap = 0;
    for (size_t i = 0; msgs && i < msgs->na; i++) {
        const ov *x = msgs->a[i];
        const ostr role = field_str(x, "role"), reasoning = field_str(x, "reasoning"), tcid = field_str(x, "tool_call_id");
        const int is_tool = os_eqz(os_lower(a, role), "tool");
        ostr tool_name = {"", 0};
        if (is_tool) {
            tool_name = field_str(x, "name");
            if (!tool_name.n && tcid.n) tool_name = name_from_id(msgs, tcid);
        }
        const ov *content = ov_field(x, "content"), *tcs = ov_field(x, "tool_calls");
        const int has_calls = tcs && tcs->k == OV_LIST && tcs->na > 0;
        const int empty_parts = content && content->k == OV_LIST && !content->na && has_calls;
        if (empty_parts || (content && content->k == OV_STR)) {
            oa_msg o = {0};
            o.role = role, o.content = empty_parts ? (ostr){"", 0} : content->s, o.thinking = reasoning;
            if (calls_of(a, tcs, 1, &o.calls, &o.n_calls, why, why_len)) return -1;
            o.tool_name = tool_name, o.tool_call_id = tcid;
            push_msg(a, &m, &n, &cap, o);
        } else if (content && content->k == OV_LIST) {
            const int start = n;
            for (size_t p = 0; p < content->na; p++) {
                const ov *d = content->a[p];
                if (!d || d->k != OV_MAP) { ag_say(why, why_len, "invalid message format"); return -1; }
                const ov *ty = ov_get(d, OSL("type"));
                const ostr t = ov_sval(ty);
                if (ty && ty->k == OV_STR && os_eqz(t, "text")) {
                    const ov *tx = ov_get(d, OSL("text"));
                    if (!tx || tx->k != OV_STR) { ag_say(why, why_len, "invalid message format"); return -1; }
                    oa_msg o = {0};
                    o.role = role, o.content = tx->s;
                    push_msg(a, &m, &n, &cap, o);
                } else if (ty && ty->k == OV_STR && (os_eqz(t, "image_url") || os_eqz(t, "input_audio"))) {
                    oa_msg o = {0};
                    o.role = role, o.n_images = 1;
                    push_msg(a, &m, &n, &cap, o);
                } else {
                    ag_say(why, why_len, "invalid message format");
                    return -1;
                }
            }
            if (is_tool) {
                int pics = 0;
                for (int q = start; q < n; q++) if (m[q].n_images) pics = 1;
                if (pics) {
                    for (int q = start; q < n; q++) m[q].tool_name = tool_name, m[q].tool_call_id = tcid;
                } else if (n > start || tool_name.n || tcid.n) {
                    osb sb = {0};
                    sb_put(&sb, "", 0);
                    for (int q = start; q < n; q++) sb_os(&sb, m[q].content);
                    n = start;
                    oa_msg o = {0};
                    o.role = role, o.content = sb_take(a, &sb), o.tool_name = tool_name, o.tool_call_id = tcid;
                    sb_free(&sb);
                    push_msg(a, &m, &n, &cap, o);
                }
            }
            if (n > 0 && has_calls) {
                if (calls_of(a, tcs, 1, &m[n - 1].calls, &m[n - 1].n_calls, why, why_len)) return -1;
                m[n - 1].tool_name = tool_name, m[n - 1].tool_call_id = tcid, m[n - 1].thinking = reasoning;
            }
        } else {
            if (!tcs || tcs->k == OV_NIL) {
                ag_say(why, why_len, "invalid message content type: %s", !content || content->k == OV_NIL ? "<nil>" : content->k == OV_MAP ? "map[string]interface {}"
                       : content->k == OV_BOOL ? "bool" : "float64");
                return -1;
            }
            oa_msg o = {0};
            o.role = role, o.thinking = reasoning, o.tool_call_id = tcid;
            if (calls_of(a, tcs, 1, &o.calls, &o.n_calls, why, why_len)) return -1;
            push_msg(a, &m, &n, &cap, o);
        }
    }
    *out = m, *nout = n;
    return 0;
}
static int effort_think(jarena *a, ostr effort, const oa_thinking *t, oa_think *out, char *why, size_t why_len) {
    (void)a;
    out->k = OT_NIL;
    if (!effort.n) return 0;
    if (os_eqz(effort, "none")) { out->k = OT_BOOL, out->b = 0; return 0; }
    ostr e = effort;
    if (os_eqz(e, "minimal")) e = OSL("low");
    else if (os_eqz(e, "xhigh") || os_eqz(e, "ultra")) e = OSL("max");
    const int legacy_ok = os_eqz(e, "low") || os_eqz(e, "medium") || os_eqz(e, "high") || os_eqz(e, "max");
    if (t && oa_thinking_valid(t)) {
        const oa_think yes = {OT_BOOL, 1, {"", 0}};
        if (legacy_ok && oa_thinking_supports(t, &yes)) {
            for (int i = 0; i < t->n; i++)
                if (t->v[i].k == OT_STR) { out->k = OT_STR, out->s = effort; return 0; }
            out->k = OT_BOOL, out->b = 1;
            return 0;
        }
        out->k = OT_STR, out->s = effort;
        return 0;
    }
    if (!legacy_ok) {
        ag_say(why, why_len, "invalid reasoning value: \"%.*s\" (must be \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"ultra\", \"max\", or \"none\")",
               (int)effort.n, effort.s);
        return -1;
    }
    out->k = OT_STR, out->s = e;
    return 0;
}
static int think_of(const ov *v, oa_think *out, char *why, size_t why_len) {
    out->k = OT_NIL;
    if (!v || v->k == OV_NIL) return 0;
    if (v->k == OV_BOOL) { out->k = OT_BOOL, out->b = v->b; return 0; }
    if (v->k == OV_STR) { out->k = OT_STR, out->s = v->s; return 0; }
    ag_say(why, why_len, "think must be a boolean or string");
    return -1;
}
int oa_request(jarena *a, const char *req, size_t len, int openai, const oa_thinking *t, oa_req *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    const ov *r = ov_parse(a, req, len, why, why_len);
    if (!r) return -1;
    if (r->k != OV_MAP) { ag_say(why, why_len, "the request is not a JSON object"); return -1; }
    const ov *msgs = ov_field(r, "messages"), *tools = ov_field(r, "tools");
    if (openai) {
        if (openai_messages(a, msgs && msgs->k == OV_LIST ? msgs : NULL, &out->msgs, &out->n, why, why_len)) return -1;
        ostr effort = {"", 0};
        const ov *ro = ov_field(r, "reasoning");
        if (ro && ro->k == OV_MAP) effort = field_str(ro, "effort");
        else effort = field_str(r, "reasoning_effort");
        if (think_of(ov_field(r, "think"), &out->think, why, why_len)) return -1;
        const ov *kw = ov_field(r, "chat_template_kwargs"), *et = kw ? ov_get(kw, OSL("enable_thinking")) : NULL;
        if (et && et->k == OV_BOOL) out->think.k = OT_BOOL, out->think.b = et->b;
        oa_think eff;
        if (effort_think(a, effort, t, &eff, why, why_len)) return -1;
        if (effort.n) out->think = eff;
    } else {
        if (msgs && msgs->k == OV_LIST) {
            out->msgs = jarena_alloc(a, sizeof(*out->msgs) * (msgs->na + 1));
            for (size_t i = 0; i < msgs->na; i++) {
                oa_msg *m = oa_message(a, msgs->a[i], why, why_len);
                if (!m) return -1;
                out->msgs[out->n++] = *m;
            }
        }
        if (think_of(ov_field(r, "think"), &out->think, why, why_len)) return -1;
    }
    out->tools_nil = !tools || tools->k != OV_LIST;
    oa_tools(a, tools, &out->tools, &out->n_tools);
    return 0;
}
