#include "ollama_tmpl.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "jinja.h"

void ag_say(char *why, size_t why_len, const char *fmt, ...);

typedef struct { char *s; size_t n, cap; } obuf;
static void put(obuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2 + 64;
        b->s = realloc(b->s, b->cap);
    }
    if (n) memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}
static void puts_(obuf *b, const char *s) { put(b, s, strlen(s)); }
static void putf(obuf *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    put(b, tmp, k < 0 ? 0 : (size_t)k < sizeof(tmp) ? (size_t)k : sizeof(tmp) - 1);
}

enum { V_NIL, V_BOOL, V_INT, V_FLOAT, V_STR, V_LIST, V_MAP, V_STRUCT };
enum { G_ANY, G_TOP, G_MSG, G_TC, G_TCF, G_ARGS, G_TOOLS, G_TOOL, G_TOOLFN, G_PARAMS, G_PROPS, G_PROP, G_PTYPE, G_STRS, G_IMGS, G_MSGS, G_TCS };
typedef struct gv gv;
struct gv {
    int k, g;
    int b;
    long long i;
    double f;
    const char *s;
    size_t n;
    gv **a;
    const char **key;
    size_t na;
    int null;
};
typedef struct { jarena *a; char *why; size_t why_len; int err; } octx;
static gv NIL_ = {V_NIL, G_ANY, 0, 0, 0, NULL, 0, NULL, NULL, 0, 0};
static gv *gnil(void) { return &NIL_; }
static gv *gnew(octx *c, int k, int g) {
    gv *v = jarena_alloc(c->a, sizeof(*v));
    v->k = k, v->g = g;
    return v;
}
static gv *gstr(octx *c, const char *s, size_t n) { gv *v = gnew(c, V_STR, G_ANY); v->s = jarena_strndup(c->a, s, n); v->n = n; return v; }
static gv *gint(octx *c, long long i) { gv *v = gnew(c, V_INT, G_ANY); v->i = i; return v; }
static gv *gflt(octx *c, double f) { gv *v = gnew(c, V_FLOAT, G_ANY); v->f = f; return v; }
static gv *gbool(octx *c, int b) { gv *v = gnew(c, V_BOOL, G_ANY); v->b = b != 0; return v; }
static void gpush(octx *c, gv *l, gv *x) {
    if ((l->na & (l->na - 1)) == 0) {
        size_t cap = l->na ? l->na * 2 : 1;
        gv **a = jarena_alloc(c->a, sizeof(*a) * cap);
        const char **k = jarena_alloc(c->a, sizeof(*k) * cap);
        if (l->na) { memcpy(a, l->a, sizeof(*a) * l->na); if (l->key) memcpy(k, l->key, sizeof(*k) * l->na); }
        l->a = a, l->key = k;
    }
    l->a[l->na++] = x;
}
static void gset(octx *c, gv *m, const char *key, gv *x) {
    gpush(c, m, x);
    m->key[m->na - 1] = jarena_strndup(c->a, key, strlen(key));
}
static gv *gfield_of(const gv *v, const char *name) {
    for (size_t i = 0; i < v->na; i++) if (!strcmp(v->key[i], name)) return v->a[i];
    return NULL;
}
static int fail(octx *c, const char *fmt, ...) {
    if (c->err) return -1;
    c->err = 1;
    char tmp[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    ag_say(c->why, c->why_len, "its Ollama template could not be rendered: %s", tmp);
    return -1;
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
static void fmt_e(obuf *b, const char *dig, int dp, int two_digit_exp) {
    const int nd = (int)strlen(dig), exp = dp - 1;
    put(b, dig, 1);
    if (nd > 1) { put(b, ".", 1); put(b, dig + 1, (size_t)(nd - 1)); }
    putf(b, two_digit_exp ? "e%c%02d" : "e%c%d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
}
static void fmt_f(obuf *b, const char *dig, int dp) {
    const int nd = (int)strlen(dig);
    if (dp <= 0) { put(b, "0.", 2); for (int i = 0; i < -dp; i++) put(b, "0", 1); put(b, dig, (size_t)nd); return; }
    if (dp >= nd) { put(b, dig, (size_t)nd); for (int i = nd; i < dp; i++) put(b, "0", 1); return; }
    put(b, dig, (size_t)dp);
    put(b, ".", 1);
    put(b, dig + dp, (size_t)(nd - dp));
}
static void go_float(obuf *b, double f, int json) {
    if (f == 0) { put(b, signbit(f) && !json ? "-0" : "0", signbit(f) && !json ? 2 : 1); return; }
    if (isnan(f)) { puts_(b, "NaN"); return; }
    if (isinf(f)) { puts_(b, f > 0 ? "+Inf" : "-Inf"); return; }
    if (f < 0) { put(b, "-", 1); f = -f; }
    char dig[32];
    int dp;
    shortest(f, dig, &dp);
    if (json) { if (f < 1e-6 || f >= 1e21) fmt_e(b, dig, dp, 0); else fmt_f(b, dig, dp); return; }
    const int exp = dp - 1;
    if (exp < -4 || exp >= 6) fmt_e(b, dig, dp, 1);
    else fmt_f(b, dig, dp);
}

static void json_str(obuf *b, const char *s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    put(b, "\"", 1);
    for (size_t i = 0; i < n;) {
        const unsigned char ch = (unsigned char)s[i];
        if (ch < 0x80) {
            if (ch == '"' || ch == '\\') { char t[2] = {'\\', (char)ch}; put(b, t, 2); }
            else if (ch == '\n') put(b, "\\n", 2);
            else if (ch == '\r') put(b, "\\r", 2);
            else if (ch == '\t') put(b, "\\t", 2);
            else if (ch < 0x20 || ch == '<' || ch == '>' || ch == '&') { char t[6] = {'\\', 'u', '0', '0', hex[ch >> 4], hex[ch & 15]}; put(b, t, 6); }
            else put(b, (const char *)&ch, 1);
            i++;
            continue;
        }
        int len = ch >= 0xF0 ? 4 : ch >= 0xE0 ? 3 : ch >= 0xC0 ? 2 : 1;
        if (i + (size_t)len > n || len == 1) { put(b, "\\ufffd", 6); i++; continue; }
        if (len == 3 && ch == 0xE2 && (unsigned char)s[i + 1] == 0x80 && ((unsigned char)s[i + 2] == 0xA8 || (unsigned char)s[i + 2] == 0xA9)) {
            put(b, (unsigned char)s[i + 2] == 0xA8 ? "\\u2028" : "\\u2029", 6);
        } else put(b, s + i, (size_t)len);
        i += (size_t)len;
    }
    put(b, "\"", 1);
}
static int keycmp(const void *x, const void *y) { return strcmp(**(const char *const *const *)x, **(const char *const *const *)y); }
static size_t *sorted_idx(const gv *m) {
    size_t *ix = malloc(sizeof(*ix) * (m->na + 1));
    const char ***pk = malloc(sizeof(*pk) * (m->na + 1));
    for (size_t i = 0; i < m->na; i++) pk[i] = &m->key[i];
    qsort(pk, m->na, sizeof(*pk), keycmp);
    for (size_t i = 0; i < m->na; i++) ix[i] = (size_t)(pk[i] - m->key);
    free(pk);
    return ix;
}
static void gjson(obuf *b, const gv *v);
static int json_empty(const gv *v) {
    return !v || v->k == V_NIL || (v->k == V_BOOL && !v->b) || (v->k == V_INT && !v->i) || (v->k == V_FLOAT && v->f == 0) ||
           (v->k == V_STR && !v->n) || ((v->k == V_LIST || v->k == V_MAP) && !v->na);
}
static void json_field(obuf *b, int *first, const char *name, const gv *v) {
    if (!*first) put(b, ",", 1);
    *first = 0;
    json_str(b, name, strlen(name));
    put(b, ":", 1);
    gjson(b, v);
}
static void gjson(obuf *b, const gv *v) {
    if (!v || v->k == V_NIL || ((v->k == V_LIST || v->k == V_MAP) && v->null)) { puts_(b, "null"); return; }
    int first = 1;
    switch (v->g) {
        case G_TOOL: {
            put(b, "{", 1);
            json_field(b, &first, "type", gfield_of(v, "Type"));
            const gv *it = gfield_of(v, "Items");
            if (it && it->k != V_NIL) json_field(b, &first, "items", it);
            json_field(b, &first, "function", gfield_of(v, "Function"));
            put(b, "}", 1);
            return;
        }
        case G_TOOLFN:
            put(b, "{", 1);
            json_field(b, &first, "name", gfield_of(v, "Name"));
            json_field(b, &first, "description", gfield_of(v, "Description"));
            json_field(b, &first, "parameters", gfield_of(v, "Parameters"));
            put(b, "}", 1);
            return;
        case G_PARAMS: {
            put(b, "{", 1);
            json_field(b, &first, "type", gfield_of(v, "Type"));
            const gv *d = gfield_of(v, "Defs"), *it = gfield_of(v, "Items"), *rq = gfield_of(v, "Required");
            if (d && d->k != V_NIL) json_field(b, &first, "$defs", d);
            if (it && it->k != V_NIL) json_field(b, &first, "items", it);
            if (!json_empty(rq)) json_field(b, &first, "required", rq);
            json_field(b, &first, "properties", gfield_of(v, "Properties"));
            put(b, "}", 1);
            return;
        }
        case G_PROP: {
            put(b, "{", 1);
            static const char *const known[] = {"anyOf", "type", "items", "description", "enum", "properties", "required"};
            static const char *const field[] = {"AnyOf", "Type", "Items", "Description", "Enum", "Properties", "Required"};
            for (int i = 0; i < 7; i++) {
                const gv *f = gfield_of(v, field[i]);
                if (!f || f->k == V_NIL || (i != 2 && i != 5 && json_empty(f))) continue;
                json_field(b, &first, known[i], f);
            }
            const gv *ex = gfield_of(v, "Extra");
            if (ex && ex->na) {
                size_t *ix = sorted_idx(ex);
                for (size_t i = 0; i < ex->na; i++) {
                    int modelled = 0;
                    for (int j = 0; j < 7; j++) if (!strcmp(ex->key[ix[i]], known[j])) modelled = 1;
                    if (!modelled) json_field(b, &first, ex->key[ix[i]], ex->a[ix[i]]);
                }
                free(ix);
            }
            put(b, "}", 1);
            return;
        }
        case G_PTYPE:
            if (v->na == 1) { gjson(b, v->a[0]); return; }
            break;
        default:
            break;
    }
    switch (v->k) {
        case V_BOOL: puts_(b, v->b ? "true" : "false"); return;
        case V_INT: putf(b, "%lld", v->i); return;
        case V_FLOAT: go_float(b, v->f, 1); return;
        case V_STR: json_str(b, v->s, v->n); return;
        case V_LIST:
            put(b, "[", 1);
            for (size_t i = 0; i < v->na; i++) { if (i) put(b, ",", 1); gjson(b, v->a[i]); }
            put(b, "]", 1);
            return;
        case V_MAP: {
            put(b, "{", 1);
            size_t *ix = sorted_idx(v);
            for (size_t i = 0; i < v->na; i++) json_field(b, &first, v->key[ix[i]], v->a[ix[i]]);
            free(ix);
            put(b, "}", 1);
            return;
        }
        case V_STRUCT:
            put(b, "{", 1);
            for (size_t i = 0; i < v->na; i++) json_field(b, &first, v->key[i], v->a[i]);
            put(b, "}", 1);
            return;
        default: puts_(b, "null"); return;
    }
}

static void gprint_v(obuf *b, const gv *v, int top) {
    if (!v || v->k == V_NIL) { puts_(b, top ? "<no value>" : "<nil>"); return; }
    switch (v->g) {
        case G_TOOLS: case G_TOOL: gjson(b, v); return;
        case G_ARGS: case G_PROPS: if (v->null) puts_(b, "{}"); else gjson(b, v); return;
        case G_PTYPE:
            if (v->na == 1) { put(b, v->a[0]->s, v->a[0]->n); return; }
            if (!v->na) return;
            break;
        default: break;
    }
    switch (v->k) {
        case V_BOOL: puts_(b, v->b ? "true" : "false"); return;
        case V_INT: putf(b, "%lld", v->i); return;
        case V_FLOAT: go_float(b, v->f, 0); return;
        case V_STR: put(b, v->s, v->n); return;
        case V_LIST:
            put(b, "[", 1);
            for (size_t i = 0; i < v->na; i++) { if (i) put(b, " ", 1); gprint_v(b, v->a[i], 0); }
            put(b, "]", 1);
            return;
        case V_MAP: {
            puts_(b, "map[");
            size_t *ix = sorted_idx(v);
            for (size_t i = 0; i < v->na; i++) {
                if (i) put(b, " ", 1);
                puts_(b, v->key[ix[i]]);
                put(b, ":", 1);
                gprint_v(b, v->a[ix[i]], 0);
            }
            free(ix);
            put(b, "]", 1);
            return;
        }
        case V_STRUCT:
            if (v->g == G_MSG) put(b, "&", 1);
            put(b, "{", 1);
            for (size_t i = 0; i < v->na; i++) { if (i) put(b, " ", 1); gprint_v(b, v->a[i], 0); }
            put(b, "}", 1);
            return;
    }
}
static void gprint(obuf *b, const gv *v) { gprint_v(b, v, 1); }

static int truth(const gv *v) {
    if (!v) return 0;
    switch (v->k) {
        case V_NIL: return 0;
        case V_BOOL: return v->b;
        case V_INT: return v->i != 0;
        case V_FLOAT: return v->f != 0;
        case V_STR: return v->n != 0;
        case V_LIST: case V_MAP: return v->na != 0;
        default: return 1;
    }
}
static int basic(const gv *v) { return !v || v->k == V_NIL ? 0 : v->k == V_BOOL ? 1 : v->k == V_INT ? 2 : v->k == V_FLOAT ? 3 : v->k == V_STR ? 4 : 5; }
static int geq(octx *c, const gv *x, const gv *y, int *out) {
    const int k1 = basic(x), k2 = basic(y);
    if (k1 != k2) {
        if (k1 && k2) return fail(c, "incompatible types for comparison");
        *out = 0;
        return 0;
    }
    switch (k1) {
        case 0: *out = 1; return 0;
        case 1: *out = x->b == y->b; return 0;
        case 2: *out = x->i == y->i; return 0;
        case 3: *out = x->f == y->f; return 0;
        case 4: *out = x->n == y->n && !memcmp(x->s, y->s, x->n); return 0;
        default: *out = x == y; return 0;
    }
}
static int glt(octx *c, const gv *x, const gv *y, int *out) {
    const int k1 = basic(x), k2 = basic(y);
    if (k1 != k2 || k1 < 2 || k1 > 4) return fail(c, k1 != k2 ? "incompatible types for comparison" : "invalid type for comparison");
    if (k1 == 2) *out = x->i < y->i;
    else if (k1 == 3) *out = x->f < y->f;
    else { const int r = memcmp(x->s, y->s, x->n < y->n ? x->n : y->n); *out = r < 0 || (r == 0 && x->n < y->n); }
    return 0;
}

enum { N_TEXT, N_ACTION, N_IF, N_RANGE, N_WITH, N_BREAK, N_CONTINUE };
enum { A_FIELD, A_DOT, A_VAR, A_STR, A_INT, A_FLOAT, A_BOOL, A_NIL, A_FUNC, A_PIPE };
typedef struct onode onode;
typedef struct opipe opipe;
typedef struct {
    int kind;
    const char *name;
    const char *s;
    size_t n;
    long long i;
    double f;
    opipe *pipe;
    const char **fields;
    int nfields;
} oarg;
typedef struct { oarg *args; int nargs; } ocmd;
struct opipe { const char *vars[2]; int nvars, assign; ocmd *cmds; int ncmds; };
struct onode {
    int kind;
    const char *text;
    size_t n;
    opipe *pipe;
    onode **list, **elses;
    int nlist, nelses;
};
struct ag_otmpl {
    jarena *a;
    onode **root;
    int nroot;
    int messages;
};

static int ws(char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; }
static int idch(char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'; }

enum { K_EOF, K_IDENT, K_FIELD, K_VAR, K_STR, K_NUM, K_LPAREN, K_RPAREN, K_PIPE, K_DECL, K_ASSIGN, K_COMMA, K_DOT };
typedef struct { int k; const char *s; size_t n; } otok;
typedef struct { otok *t; int n, at; octx *c; jarena *a; } oparse;

static int utf8_put(char *u, unsigned cp) {
    if (cp < 0x80) { u[0] = (char)cp; return 1; }
    if (cp < 0x800) { u[0] = (char)(0xC0 | (cp >> 6)); u[1] = (char)(0x80 | (cp & 63)); return 2; }
    if (cp < 0x10000) { u[0] = (char)(0xE0 | (cp >> 12)); u[1] = (char)(0x80 | ((cp >> 6) & 63)); u[2] = (char)(0x80 | (cp & 63)); return 3; }
    u[0] = (char)(0xF0 | (cp >> 18)); u[1] = (char)(0x80 | ((cp >> 12) & 63)); u[2] = (char)(0x80 | ((cp >> 6) & 63)); u[3] = (char)(0x80 | (cp & 63));
    return 4;
}
static int act_tokens(octx *c, jarena *a, const char *s, size_t n, otok **out, int *nout) {
    int cap = 16, k = 0;
    otok *t = malloc(sizeof(*t) * (size_t)cap);
    for (size_t i = 0; i < n;) {
        if (k + 2 > cap) t = realloc(t, sizeof(*t) * (size_t)(cap *= 2));
        const char ch = s[i];
        if (ws(ch)) { i++; continue; }
        if (ch == '(') { t[k++] = (otok){K_LPAREN, s + i, 1}; i++; continue; }
        if (ch == ')') { t[k++] = (otok){K_RPAREN, s + i, 1}; i++; continue; }
        if (ch == '|') { t[k++] = (otok){K_PIPE, s + i, 1}; i++; continue; }
        if (ch == ',') { t[k++] = (otok){K_COMMA, s + i, 1}; i++; continue; }
        if (ch == ':' && i + 1 < n && s[i + 1] == '=') { t[k++] = (otok){K_DECL, s + i, 2}; i += 2; continue; }
        if (ch == '=') { t[k++] = (otok){K_ASSIGN, s + i, 1}; i++; continue; }
        if (ch == '"' || ch == '`') {
            obuf b = {0};
            size_t j = i + 1;
            if (ch == '`') { while (j < n && s[j] != '`') j++; put(&b, s + i + 1, j - i - 1); }
            else {
                while (j < n && s[j] != '"') {
                    if (s[j] == '\\' && j + 1 < n) {
                        const char e = s[++j];
                        static const char map[] = "n\nt\tr\r\\\\\"\"''a\ab\bf\fv\v";
                        const char *m = NULL;
                        for (size_t q = 0; q + 1 < sizeof(map) - 1; q += 2) if (map[q] == e) { m = map + q; break; }
                        if (e == 'u' || e == 'U' || e == 'x') {
                            const int len = e == 'u' ? 4 : e == 'U' ? 8 : 2;
                            unsigned cp = 0;
                            for (int q = 1; q <= len && j + (size_t)q < n; q++) {
                                const char h = s[j + (size_t)q];
                                cp = cp * 16 + (unsigned)(h <= '9' ? h - '0' : (h | 32) - 'a' + 10);
                            }
                            j += (size_t)len;
                            char u[4];
                            const int ul = e == 'x' ? (u[0] = (char)cp, 1) : utf8_put(u, cp);
                            put(&b, u, (size_t)ul);
                        } else if (m) put(&b, m + 1, 1);
                        else { free(b.s); free(t); return fail(c, "an unknown escape \\%c in a string", e); }
                        j++;
                        continue;
                    }
                    put(&b, s + j, 1);
                    j++;
                }
            }
            if (j >= n) { free(b.s); free(t); return fail(c, "a string is not closed"); }
            t[k++] = (otok){K_STR, jarena_strndup(a, b.s ? b.s : "", b.n), b.n};
            free(b.s);
            i = j + 1;
            continue;
        }
        if (ch == '.' && (i + 1 >= n || !idch(s[i + 1]))) { t[k++] = (otok){K_DOT, s + i, 1}; i++; continue; }
        if (ch == '.') {
            size_t j = i;
            while (j < n && s[j] == '.' && j + 1 < n && idch(s[j + 1])) { j++; while (j < n && idch(s[j])) j++; }
            t[k++] = (otok){K_FIELD, s + i, j - i};
            i = j;
            continue;
        }
        if (ch == '$') {
            size_t j = i + 1;
            while (j < n && idch(s[j])) j++;
            while (j < n && s[j] == '.' && j + 1 < n && idch(s[j + 1])) { j++; while (j < n && idch(s[j])) j++; }
            t[k++] = (otok){K_VAR, s + i, j - i};
            i = j;
            continue;
        }
        if ((ch >= '0' && ch <= '9') || ((ch == '-' || ch == '+') && i + 1 < n && s[i + 1] >= '0' && s[i + 1] <= '9')) {
            size_t j = i + 1;
            while (j < n && (idch(s[j]) || s[j] == '.' || ((s[j] == '-' || s[j] == '+') && (s[j - 1] | 32) == 'e'))) j++;
            t[k++] = (otok){K_NUM, s + i, j - i};
            i = j;
            continue;
        }
        if (idch(ch)) {
            size_t j = i;
            while (j < n && idch(s[j])) j++;
            t[k++] = (otok){K_IDENT, s + i, j - i};
            i = j;
            continue;
        }
        free(t);
        return fail(c, "an action uses '%c', which AIGearbox does not read yet", ch);
    }
    t[k++] = (otok){K_EOF, NULL, 0};
    *out = t, *nout = k;
    return 0;
}

static const char *const FUNCS[] = {"eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not", "len", "slice", "index", "print", "printf",
                                    "println", "json", "currentDate", "yesterdayDate", "toTypeScriptType"};
static int is_func(const char *s, size_t n) {
    for (size_t i = 0; i < sizeof(FUNCS) / sizeof(*FUNCS); i++) if (strlen(FUNCS[i]) == n && !memcmp(FUNCS[i], s, n)) return 1;
    return 0;
}
static int tok_is(const otok *t, const char *w) { return t->k == K_IDENT && t->n == strlen(w) && !memcmp(t->s, w, t->n); }

static opipe *parse_pipe(oparse *p, int in_paren);
static void split_fields(oparse *p, const char *s, size_t n, oarg *a) {
    int cap = 4;
    a->fields = jarena_alloc(p->a, sizeof(*a->fields) * (size_t)cap);
    for (size_t i = 0; i < n;) {
        if (s[i] != '.') { i++; continue; }
        size_t j = i + 1;
        while (j < n && idch(s[j])) j++;
        if (a->nfields == cap) {
            const char **f = jarena_alloc(p->a, sizeof(*f) * (size_t)(cap *= 2));
            memcpy(f, a->fields, sizeof(*f) * (size_t)a->nfields);
            a->fields = f;
        }
        a->fields[a->nfields++] = jarena_strndup(p->a, s + i + 1, j - i - 1);
        i = j;
    }
}
static int parse_arg(oparse *p, oarg *a) {
    otok *t = &p->t[p->at];
    memset(a, 0, sizeof(*a));
    switch (t->k) {
        case K_FIELD: a->kind = A_FIELD; split_fields(p, t->s, t->n, a); p->at++; return 0;
        case K_DOT: a->kind = A_DOT; p->at++; return 0;
        case K_VAR: {
            size_t nm = 1;
            while (nm < t->n && t->s[nm] != '.') nm++;
            a->kind = A_VAR;
            a->name = jarena_strndup(p->a, t->s, nm);
            split_fields(p, t->s + nm, t->n - nm, a);
            p->at++;
            return 0;
        }
        case K_STR: a->kind = A_STR; a->s = t->s; a->n = t->n; p->at++; return 0;
        case K_NUM: {
            char tmp[64];
            snprintf(tmp, sizeof(tmp), "%.*s", (int)(t->n < 63 ? t->n : 63), t->s);
            char *end;
            long long i = strtoll(tmp, &end, 0);
            if (!*end) { a->kind = A_INT; a->i = i; }
            else { a->kind = A_FLOAT; a->f = strtod(tmp, &end); if (*end) return fail(p->c, "the number %s is not read", tmp); }
            p->at++;
            return 0;
        }
        case K_LPAREN:
            p->at++;
            a->kind = A_PIPE;
            if (!(a->pipe = parse_pipe(p, 1))) return -1;
            if (p->t[p->at].k != K_RPAREN) return fail(p->c, "a ( is not closed");
            p->at++;
            if (p->t[p->at].k == K_FIELD && p->t[p->at].s == p->t[p->at - 1].s + 1) { split_fields(p, p->t[p->at].s, p->t[p->at].n, a); p->at++; }
            return 0;
        case K_IDENT:
            if (tok_is(t, "true") || tok_is(t, "false")) { a->kind = A_BOOL; a->i = tok_is(t, "true"); p->at++; return 0; }
            if (tok_is(t, "nil")) { a->kind = A_NIL; p->at++; return 0; }
            if (!is_func(t->s, t->n)) return fail(p->c, "the function %.*s is not one AIGearbox reads yet", (int)t->n, t->s);
            a->kind = A_FUNC;
            a->name = jarena_strndup(p->a, t->s, t->n);
            p->at++;
            return 0;
        default: return fail(p->c, "an action is not one AIGearbox reads yet");
    }
}
static opipe *parse_pipe(oparse *p, int in_paren) {
    opipe *pp = jarena_alloc(p->a, sizeof(*pp));
    if (p->t[p->at].k == K_VAR) {
        int at = p->at, nv = 0;
        const char *vars[2] = {0};
        while (p->t[at].k == K_VAR && nv < 2) {
            vars[nv++] = jarena_strndup(p->a, p->t[at].s, p->t[at].n);
            at++;
            if (p->t[at].k == K_COMMA) at++;
            else break;
        }
        if (p->t[at].k == K_DECL || p->t[at].k == K_ASSIGN) {
            pp->vars[0] = vars[0], pp->vars[1] = vars[1], pp->nvars = nv, pp->assign = p->t[at].k == K_ASSIGN;
            p->at = at + 1;
        }
    }
    int cap = 2;
    pp->cmds = jarena_alloc(p->a, sizeof(*pp->cmds) * (size_t)cap);
    for (;;) {
        if (pp->ncmds == cap) {
            ocmd *cm = jarena_alloc(p->a, sizeof(*cm) * (size_t)(cap *= 2));
            memcpy(cm, pp->cmds, sizeof(*cm) * (size_t)pp->ncmds);
            pp->cmds = cm;
        }
        ocmd *cm = &pp->cmds[pp->ncmds++];
        int acap = 4;
        cm->args = jarena_alloc(p->a, sizeof(*cm->args) * (size_t)acap);
        while (p->t[p->at].k != K_EOF && p->t[p->at].k != K_PIPE && !(in_paren && p->t[p->at].k == K_RPAREN)) {
            if (cm->nargs == acap) {
                oarg *na = jarena_alloc(p->a, sizeof(*na) * (size_t)(acap *= 2));
                memcpy(na, cm->args, sizeof(*na) * (size_t)cm->nargs);
                cm->args = na;
            }
            if (parse_arg(p, &cm->args[cm->nargs++])) return NULL;
        }
        if (!cm->nargs) { fail(p->c, "an empty command in a pipeline"); return NULL; }
        if (p->t[p->at].k != K_PIPE) break;
        p->at++;
    }
    return pp;
}

typedef struct { int kind; const char *s; size_t n; } oitem;
static int items_of(octx *c, const char *src, size_t n, oitem **out, int *nout) {
    int cap = 32, k = 0, trim_next = 0;
    oitem *it = malloc(sizeof(*it) * (size_t)cap);
    size_t pos = 0;
    for (;;) {
        const char *open = NULL;
        for (size_t i = pos; i + 1 < n; i++) if (src[i] == '{' && src[i + 1] == '{') { open = src + i; break; }
        const size_t at = open ? (size_t)(open - src) : n;
        const int ltrim = open && at + 3 < n && src[at + 2] == '-' && ws(src[at + 3]);
        size_t ts = pos, te = at;
        if (trim_next) while (ts < te && ws(src[ts])) ts++;
        if (ltrim) while (te > ts && ws(src[te - 1])) te--;
        if (k + 2 > cap) it = realloc(it, sizeof(*it) * (size_t)(cap *= 2));
        if (te > ts) it[k++] = (oitem){0, src + ts, te - ts};
        if (!open) break;
        size_t start = at + 2 + (ltrim ? 1 : 0), close = start;
        char q = 0;
        while (close + 1 < n) {
            const char ch = src[close];
            if (q) { if (ch == '\\' && q == '"') close++; else if (ch == q) q = 0; close++; continue; }
            if (ch == '"' || ch == '`') { q = ch; close++; continue; }
            if (ch == '}' && src[close + 1] == '}') break;
            close++;
        }
        if (close + 1 >= n) { free(it); return fail(c, "an action is not closed with }}"); }
        const int rtrim = close >= start + 2 && src[close - 1] == '-' && ws(src[close - 2]);
        size_t cs = start, ce = rtrim ? close - 1 : close;
        while (cs < ce && ws(src[cs])) cs++;
        while (ce > cs && ws(src[ce - 1])) ce--;
        if (!(ce - cs >= 4 && !memcmp(src + cs, "/*", 2) && !memcmp(src + ce - 2, "*/", 2))) it[k++] = (oitem){1, src + cs, ce - cs};
        trim_next = rtrim;
        pos = close + 2;
    }
    *out = it, *nout = k;
    return 0;
}

typedef struct { oitem *it; int n, at; octx *c; jarena *a; int reads_messages, reads_response; } otree;
static int starts_word(const oitem *i, const char *w) {
    const size_t k = strlen(w);
    return i->kind == 1 && i->n >= k && !memcmp(i->s, w, k) && (i->n == k || ws(i->s[k]) || i->s[k] == '(');
}
static opipe *pipe_of(otree *tr, const char *s, size_t n) {
    otok *toks = NULL;
    int nt = 0;
    if (act_tokens(tr->c, tr->a, s, n, &toks, &nt)) return NULL;
    for (int i = 0; i < nt; i++) {
        if (toks[i].k != K_FIELD && toks[i].k != K_VAR) continue;
        for (size_t q = 0; q < toks[i].n;) {
            size_t e = q;
            while (e < toks[i].n && toks[i].s[e] != '.') e++;
            if (e - q == 8 && !strncasecmp(toks[i].s + q, "messages", 8)) tr->reads_messages = 1;
            if (e - q == 8 && !strncasecmp(toks[i].s + q, "response", 8)) tr->reads_response = 1;
            q = e + 1;
        }
    }
    oparse p = {toks, nt, 0, tr->c, tr->a};
    opipe *pp = parse_pipe(&p, 0);
    if (pp && toks[p.at].k != K_EOF) { fail(tr->c, "an action has more than one pipeline"); pp = NULL; }
    free(toks);
    return pp;
}
static int parse_list(otree *tr, onode ***out, int *nout, int *term);
static onode *node(otree *tr, int kind) { onode *o = jarena_alloc(tr->a, sizeof(*o)); o->kind = kind; return o; }
enum { TERM_EOF, TERM_END, TERM_ELSE };
static onode *parse_control(otree *tr, int kind, const char *s, size_t n) {
    onode *o = node(tr, kind);
    if (!(o->pipe = pipe_of(tr, s, n))) return NULL;
    int term;
    if (parse_list(tr, &o->list, &o->nlist, &term)) return NULL;
    if (term == TERM_ELSE) {
        const oitem *e = &tr->it[tr->at - 1];
        const char *r = e->s + 4;
        size_t rn = e->n - 4;
        while (rn && ws(*r)) r++, rn--;
        if (rn) {
            const int k2 = rn >= 2 && !strncmp(r, "if", 2) && (rn == 2 || ws(r[2]) || r[2] == '(') ? N_IF
                         : rn >= 4 && !strncmp(r, "with", 4) && (rn == 4 || ws(r[4]) || r[4] == '(') ? N_WITH : -1;
            if (k2 < 0) { fail(tr->c, "an {{ else %.*s }} is not one AIGearbox reads yet", (int)(rn > 40 ? 40 : rn), r); return NULL; }
            const size_t skip = k2 == N_IF ? 2 : 4;
            onode *inner = parse_control(tr, k2, r + skip, rn - skip);
            if (!inner) return NULL;
            o->elses = jarena_alloc(tr->a, sizeof(*o->elses));
            o->elses[0] = inner;
            o->nelses = 1;
            return o;
        }
        if (parse_list(tr, &o->elses, &o->nelses, &term)) return NULL;
    }
    if (term != TERM_END) { fail(tr->c, "an {{ if }}, {{ range }} or {{ with }} has no {{ end }}"); return NULL; }
    return o;
}
static int parse_list(otree *tr, onode ***out, int *nout, int *term) {
    int cap = 8, k = 0;
    onode **l = jarena_alloc(tr->a, sizeof(*l) * (size_t)cap);
    for (;;) {
        if (tr->at >= tr->n) { *term = TERM_EOF; break; }
        const oitem *i = &tr->it[tr->at++];
        onode *o = NULL;
        if (i->kind == 0) { o = node(tr, N_TEXT); o->text = i->s; o->n = i->n; }
        else if (i->n == 3 && !memcmp(i->s, "end", 3)) { *term = TERM_END; break; }
        else if (starts_word(i, "else")) { *term = TERM_ELSE; break; }
        else if (starts_word(i, "if")) { if (!(o = parse_control(tr, N_IF, i->s + 2, i->n - 2))) return -1; }
        else if (starts_word(i, "range")) { if (!(o = parse_control(tr, N_RANGE, i->s + 5, i->n - 5))) return -1; }
        else if (starts_word(i, "with")) { if (!(o = parse_control(tr, N_WITH, i->s + 4, i->n - 4))) return -1; }
        else if (i->n == 5 && !memcmp(i->s, "break", 5)) o = node(tr, N_BREAK);
        else if (i->n == 8 && !memcmp(i->s, "continue", 8)) o = node(tr, N_CONTINUE);
        else if (starts_word(i, "define") || starts_word(i, "template") || starts_word(i, "block")) {
            return fail(tr->c, "it uses {{ %.*s }}, which AIGearbox does not read yet", (int)(i->n > 40 ? 40 : i->n), i->s);
        } else {
            o = node(tr, N_ACTION);
            if (!(o->pipe = pipe_of(tr, i->s, i->n))) return -1;
        }
        if (k == cap) {
            onode **nl = jarena_alloc(tr->a, sizeof(*nl) * (size_t)(cap *= 2));
            memcpy(nl, l, sizeof(*nl) * (size_t)k);
            l = nl;
        }
        l[k++] = o;
    }
    *out = l, *nout = k;
    return 0;
}

ag_otmpl *ag_otmpl_parse(const char *text, size_t n, char *why, size_t why_len) {
    ag_otmpl *t = calloc(1, sizeof(*t));
    t->a = jarena_new();
    octx c = {t->a, why, why_len, 0};
    oitem *items = NULL;
    int ni = 0;
    if (items_of(&c, text, n, &items, &ni)) { ag_otmpl_free(t); return NULL; }
    otree tr = {items, ni, 0, &c, t->a, 0, 0};
    int term = TERM_EOF;
    const int bad = parse_list(&tr, &t->root, &t->nroot, &term);
    free(items);
    if (bad || term != TERM_EOF) {
        if (!bad) ag_say(why, why_len, "its Ollama template has an {{ %s }} with no {{ if }}", term == TERM_END ? "end" : "else");
        else if (c.err) {
            char inner[400];
            snprintf(inner, sizeof(inner), "%s", why);
            const char *p = strstr(inner, "rendered: ");
            ag_say(why, why_len, "its Ollama template could not be read: %s", p ? p + 10 : inner);
        }
        ag_otmpl_free(t);
        return NULL;
    }
    t->messages = tr.reads_messages;
    if (!tr.reads_messages && !tr.reads_response) {
        onode **l = jarena_alloc(t->a, sizeof(*l) * (size_t)(t->nroot + 1));
        memcpy(l, t->root, sizeof(*l) * (size_t)t->nroot);
        onode *o = jarena_alloc(t->a, sizeof(*o));
        o->kind = N_ACTION;
        o->pipe = jarena_alloc(t->a, sizeof(*o->pipe));
        o->pipe->ncmds = 1;
        o->pipe->cmds = jarena_alloc(t->a, sizeof(ocmd));
        o->pipe->cmds[0].nargs = 1;
        o->pipe->cmds[0].args = jarena_alloc(t->a, sizeof(oarg));
        o->pipe->cmds[0].args[0].kind = A_FIELD;
        o->pipe->cmds[0].args[0].nfields = 1;
        o->pipe->cmds[0].args[0].fields = jarena_alloc(t->a, sizeof(char *));
        o->pipe->cmds[0].args[0].fields[0] = "Response";
        l[t->nroot++] = o;
        t->root = l;
    }
    return t;
}
int ag_otmpl_reads_messages(const ag_otmpl *t) { return t && t->messages; }
void ag_otmpl_free(ag_otmpl *t) {
    if (!t) return;
    jarena_free(t->a);
    free(t);
}

typedef struct { const char *name; gv *v; } ovar;
typedef struct { octx *c; gv *root; ovar *vars; int nvars, cap; obuf *out; int brk, cont; } orun;
static void var_push(orun *r, const char *name, gv *v) {
    if (r->nvars == r->cap) r->vars = realloc(r->vars, sizeof(*r->vars) * (size_t)(r->cap = r->cap ? r->cap * 2 : 16));
    r->vars[r->nvars++] = (ovar){name, v};
}
static gv *var_get(orun *r, const char *name) {
    for (int i = r->nvars - 1; i >= 0; i--) if (!strcmp(r->vars[i].name, name)) return r->vars[i].v;
    fail(r->c, "undefined variable %s", name);
    return NULL;
}
static gv *field(orun *r, gv *v, const char *name) {
    if (!v || v->k == V_NIL) { fail(r->c, "nil pointer evaluating interface {}.%s", name); return NULL; }
    if (v->k == V_MAP) {
        for (size_t i = 0; i < v->na; i++) if (!strcmp(v->key[i], name)) return v->a[i];
        return gnil();
    }
    if (v->k == V_STRUCT) {
        for (size_t i = 0; i < v->na; i++) if (!strcmp(v->key[i], name)) return v->a[i];
        fail(r->c, "can't evaluate field %s", name);
        return NULL;
    }
    fail(r->c, "can't evaluate field %s in a %s", name, v->k == V_STR ? "string" : v->k == V_LIST ? "slice" : "value");
    return NULL;
}
static gv *eval_pipe(orun *r, gv *dot, const opipe *p);
static gv *eval_arg(orun *r, gv *dot, const oarg *a) {
    gv *v = NULL;
    switch (a->kind) {
        case A_DOT: case A_FIELD: v = dot; break;
        case A_VAR: v = !strcmp(a->name, "$") ? r->root : var_get(r, a->name); break;
        case A_STR: v = gstr(r->c, a->s, a->n); break;
        case A_INT: v = gint(r->c, a->i); break;
        case A_FLOAT: v = gflt(r->c, a->f); break;
        case A_BOOL: v = gbool(r->c, (int)a->i); break;
        case A_NIL: v = gnil(); break;
        case A_PIPE: v = eval_pipe(r, dot, a->pipe); break;
        default: fail(r->c, "a function %s given where a value is", a->name); return NULL;
    }
    for (int i = 0; v && i < a->nfields; i++) v = field(r, v, a->fields[i]);
    return v;
}
static void sprint(obuf *b, gv **args, int n, int ln) {
    for (int i = 0; i < n; i++) {
        if (i && (ln || (args[i]->k != V_STR && args[i - 1]->k != V_STR))) put(b, " ", 1);
        gprint_v(b, args[i], 0);
    }
    if (ln) put(b, "\n", 1);
}
static gv *call(orun *r, gv *dot, const char *fn, const ocmd *cm, gv *piped) {
    octx *c = r->c;
    if (!strcmp(fn, "and") || !strcmp(fn, "or")) {
        const int is_and = fn[0] == 'a';
        const int total = cm->nargs - 1 + (piped ? 1 : 0);
        if (!total) { fail(c, "wrong number of args for %s: want at least 1 got 0", fn); return NULL; }
        gv *x = NULL;
        for (int i = 1; i <= total; i++) {
            x = i < cm->nargs ? eval_arg(r, dot, &cm->args[i]) : piped;
            if (!x) return NULL;
            if (is_and ? !truth(x) : truth(x)) return x;
        }
        return x;
    }
    gv *args[16];
    int n = 0;
    for (int i = 1; i < cm->nargs && n < 15; i++) if (!(args[n++] = eval_arg(r, dot, &cm->args[i]))) return NULL;
    if (piped) args[n++] = piped;
    if (!strcmp(fn, "eq")) {
        if (n < 2) { fail(c, "missing argument for comparison"); return NULL; }
        for (int i = 1; i < n; i++) { int t; if (geq(c, args[0], args[i], &t)) return NULL; if (t) return gbool(c, 1); }
        return gbool(c, 0);
    }
    if (!strcmp(fn, "ne")) { int t; if (n != 2) { fail(c, "wrong number of args for ne"); return NULL; } if (geq(c, args[0], args[1], &t)) return NULL; return gbool(c, !t); }
    if (!strcmp(fn, "lt") || !strcmp(fn, "le") || !strcmp(fn, "gt") || !strcmp(fn, "ge")) {
        if (n != 2) { fail(c, "wrong number of args for %s", fn); return NULL; }
        int lt = 0, eq = 0;
        if (glt(c, args[0], args[1], &lt) || geq(c, args[0], args[1], &eq)) return NULL;
        return gbool(c, !strcmp(fn, "lt") ? lt : !strcmp(fn, "le") ? lt || eq : !strcmp(fn, "gt") ? !lt && !eq : !lt);
    }
    if (!strcmp(fn, "not")) { if (n != 1) { fail(c, "wrong number of args for not"); return NULL; } return gbool(c, !truth(args[0])); }
    if (!strcmp(fn, "len")) {
        if (n != 1) { fail(c, "wrong number of args for len"); return NULL; }
        const gv *x = args[0];
        if (x->k == V_STR) return gint(c, (long long)x->n);
        if (x->k == V_LIST || x->k == V_MAP) return gint(c, (long long)x->na);
        fail(c, "error calling len: len of %s", x->k == V_NIL ? "nil pointer" : "type");
        return NULL;
    }
    if (!strcmp(fn, "slice")) {
        if (n < 1 || n > 4) { fail(c, "wrong number of args for slice"); return NULL; }
        gv *x = args[0];
        if (x->k != V_STR && x->k != V_LIST) { fail(c, "error calling slice: can't slice item of this type"); return NULL; }
        const long long len = x->k == V_STR ? (long long)x->n : (long long)x->na;
        long long ix[2] = {0, len};
        for (int i = 1; i < n && i < 3; i++) {
            if (args[i]->k != V_INT) { fail(c, "error calling slice: cannot index slice/array with type"); return NULL; }
            ix[i - 1] = args[i]->i;
        }
        if (ix[0] < 0 || ix[1] < ix[0] || ix[1] > len) { fail(c, "error calling slice: index out of range"); return NULL; }
        if (x->k == V_STR) return gstr(c, x->s + ix[0], (size_t)(ix[1] - ix[0]));
        gv *l = gnew(c, V_LIST, x->g);
        for (long long i = ix[0]; i < ix[1]; i++) gpush(c, l, x->a[i]);
        return l;
    }
    if (!strcmp(fn, "index")) {
        if (n < 1) { fail(c, "wrong number of args for index"); return NULL; }
        gv *x = args[0];
        for (int i = 1; i < n; i++) {
            if (x->k == V_LIST || x->k == V_STR) {
                if (args[i]->k != V_INT) { fail(c, "error calling index: cannot index slice/array with type"); return NULL; }
                const long long len = x->k == V_STR ? (long long)x->n : (long long)x->na;
                if (args[i]->i < 0 || args[i]->i >= len) { fail(c, "error calling index: index out of range: %lld", args[i]->i); return NULL; }
                x = x->k == V_STR ? gint(c, (unsigned char)x->s[args[i]->i]) : x->a[args[i]->i];
            } else if (x->k == V_MAP) {
                if (args[i]->k != V_STR) { fail(c, "error calling index: value has type; should be string"); return NULL; }
                gv *y = NULL;
                for (size_t j = 0; j < x->na; j++) if (strlen(x->key[j]) == args[i]->n && !memcmp(x->key[j], args[i]->s, args[i]->n)) y = x->a[j];
                x = y ? y : gnil();
            } else { fail(c, "error calling index: can't index item of this type"); return NULL; }
        }
        return x;
    }
    if (!strcmp(fn, "print") || !strcmp(fn, "println")) {
        obuf b = {0};
        sprint(&b, args, n, fn[5] == 'l');
        gv *s = gstr(c, b.s ? b.s : "", b.n);
        free(b.s);
        return s;
    }
    if (!strcmp(fn, "printf")) {
        if (n < 1 || args[0]->k != V_STR) { fail(c, "printf needs its format first"); return NULL; }
        obuf b = {0};
        const gv *f = args[0];
        int ai = 1;
        for (size_t i = 0; i < f->n; i++) {
            if (f->s[i] != '%' || i + 1 >= f->n) { put(&b, f->s + i, 1); continue; }
            i++;
            int minus = 0, zero = 0, plus = 0, width = -1, prec = -1;
            for (; i < f->n && strchr("-+# 0", f->s[i]); i++) { if (f->s[i] == '-') minus = 1; else if (f->s[i] == '0') zero = 1; else if (f->s[i] == '+') plus = 1; }
            if (i < f->n && f->s[i] == '*') { i++; if (ai < n && args[ai]->k == V_INT) width = (int)args[ai++]->i; else { puts_(&b, "%!(BADWIDTH)"); ai++; } if (width < 0) { minus = 1; width = -width; } }
            else { if (i < f->n && f->s[i] >= '0' && f->s[i] <= '9') width = 0; while (i < f->n && f->s[i] >= '0' && f->s[i] <= '9') width = width * 10 + (f->s[i++] - '0'); }
            if (i < f->n && f->s[i] == '.') {
                i++;
                prec = 0;
                if (i < f->n && f->s[i] == '*') { i++; if (ai < n && args[ai]->k == V_INT) prec = (int)args[ai++]->i; else { puts_(&b, "%!(BADPREC)"); ai++; } }
                else while (i < f->n && f->s[i] >= '0' && f->s[i] <= '9') prec = prec * 10 + (f->s[i++] - '0');
            }
            if (i >= f->n) { puts_(&b, "%!(NOVERB)"); break; }
            const char verb = f->s[i];
            if (verb == '%') { put(&b, "%", 1); continue; }
            if (ai >= n) { putf(&b, "%%!%c(MISSING)", verb); continue; }
            const gv *x = args[ai++];
            obuf one = {0};
            if (verb == 'q' && x->k == V_STR) json_str(&one, x->s, x->n);
            else if (verb == 'd' && x->k == V_INT) putf(&one, plus ? "%+lld" : "%lld", x->i);
            else if (verb == 'f' && (x->k == V_FLOAT || x->k == V_INT)) putf(&one, "%.*f", prec < 0 ? 6 : prec, x->k == V_FLOAT ? x->f : (double)x->i);
            else if (verb == 't' && x->k == V_BOOL) puts_(&one, x->b ? "true" : "false");
            else if (verb == 's' || verb == 'v') {
                gprint_v(&one, x, 0);
                if (verb == 's' && prec >= 0 && x->k == V_STR && one.n > (size_t)prec) one.n = (size_t)prec;
            } else putf(&one, "%%!%c(", verb), gprint_v(&one, x, 0), put(&one, ")", 1);
            size_t chars = 0;
            for (size_t q = 0; q < one.n; q++) if (((unsigned char)one.s[q] & 0xC0) != 0x80) chars++;
            const int pad = width > 0 && (size_t)width > chars ? width - (int)chars : 0;
            if (!minus) for (int q = 0; q < pad; q++) put(&b, zero && verb != 's' && verb != 'v' ? "0" : " ", 1);
            if (one.n) put(&b, one.s, one.n);
            if (minus) for (int q = 0; q < pad; q++) put(&b, " ", 1);
            free(one.s);
        }
        gv *s = gstr(c, b.s ? b.s : "", b.n);
        free(b.s);
        return s;
    }
    if (!strcmp(fn, "json")) {
        if (n != 1) { fail(c, "wrong number of args for json"); return NULL; }
        obuf b = {0};
        gjson(&b, args[0]);
        gv *s = gstr(c, b.s, b.n);
        free(b.s);
        return s;
    }
    if (!strcmp(fn, "currentDate") || !strcmp(fn, "yesterdayDate")) {
        time_t now = time(NULL);
        struct tm tm;
        localtime_r(&now, &tm);
        if (fn[0] == 'y') { tm.tm_mday -= 1; mktime(&tm); }
        char d[16];
        strftime(d, sizeof(d), "%Y-%m-%d", &tm);
        return gstr(c, d, strlen(d));
    }
    if (!strcmp(fn, "toTypeScriptType")) {
        if (n != 1) { fail(c, "wrong number of args for toTypeScriptType"); return NULL; }
        const gv *p = args[0];
        if (p->g != G_PROP) return gstr(c, "any", 3);
        obuf b = {0};
        const gv *any = gfield_of(p, "AnyOf"), *ty = gfield_of(p, "Type");
        if (any && any->na) {
            for (size_t i = 0; i < any->na; i++) {
                if (i) puts_(&b, " | ");
                gv *sub[1] = {any->a[i]};
                ocmd fake = {NULL, 0};
                (void)fake;
                const gv *mt = gfield_of(sub[0], "Type");
                const char *t = mt && mt->na ? mt->a[0]->s : "any";
                puts_(&b, !strcmp(t, "string") ? "string" : !strcmp(t, "number") || !strcmp(t, "integer") ? "number" : !strcmp(t, "boolean") ? "boolean"
                          : !strcmp(t, "array") ? "any[]" : !strcmp(t, "object") ? "Record<string, any>" : !strcmp(t, "null") ? "null" : "any");
            }
        } else if (!ty || !ty->na) put(&b, "any", 3);
        else for (size_t i = 0; i < ty->na; i++) {
            if (i) puts_(&b, " | ");
            const char *t = ty->a[i]->s;
            puts_(&b, !strcmp(t, "string") ? "string" : !strcmp(t, "number") || !strcmp(t, "integer") ? "number" : !strcmp(t, "boolean") ? "boolean"
                      : !strcmp(t, "array") ? "any[]" : !strcmp(t, "object") ? "Record<string, any>" : !strcmp(t, "null") ? "null" : "any");
        }
        gv *s = gstr(c, b.s ? b.s : "", b.n);
        free(b.s);
        return s;
    }
    fail(c, "the function %s is not one AIGearbox reads yet", fn);
    return NULL;
}
static gv *eval_cmd(orun *r, gv *dot, const ocmd *cm, gv *piped) {
    if (cm->args[0].kind == A_FUNC) return call(r, dot, cm->args[0].name, cm, piped);
    if (cm->nargs > 1 || piped) { fail(r->c, "can't give argument to non-function"); return NULL; }
    return eval_arg(r, dot, &cm->args[0]);
}
static gv *eval_pipe(orun *r, gv *dot, const opipe *p) {
    gv *v = NULL;
    for (int i = 0; i < p->ncmds; i++) if (!(v = eval_cmd(r, dot, &p->cmds[i], v))) return NULL;
    if (p->nvars && !p->assign) var_push(r, p->vars[0], v);
    else if (p->nvars) {
        for (int i = r->nvars - 1; i >= 0; i--) if (!strcmp(r->vars[i].name, p->vars[0])) { r->vars[i].v = v; return v; }
        fail(r->c, "undefined variable %s", p->vars[0]);
        return NULL;
    }
    return v;
}
static int run_list(orun *r, gv *dot, onode **l, int n);
static int run_node(orun *r, gv *dot, onode *o) {
    switch (o->kind) {
        case N_TEXT: put(r->out, o->text, o->n); return 0;
        case N_BREAK: r->brk = 1; return 0;
        case N_CONTINUE: r->cont = 1; return 0;
        case N_ACTION: {
            gv *v = eval_pipe(r, dot, o->pipe);
            if (!v) return -1;
            if (!o->pipe->nvars) gprint(r->out, v);
            return 0;
        }
        case N_IF: case N_WITH: {
            const int mark = r->nvars;
            gv *v = eval_pipe(r, dot, o->pipe);
            if (!v) return -1;
            const int rc = truth(v) ? run_list(r, o->kind == N_WITH ? v : dot, o->list, o->nlist) : run_list(r, dot, o->elses, o->nelses);
            r->nvars = mark;
            return rc;
        }
        case N_RANGE: {
            const int mark = r->nvars;
            opipe tmp = *o->pipe;
            tmp.nvars = 0;
            gv *v = eval_pipe(r, dot, &tmp);
            if (!v) return -1;
            int rc = 0;
            long long count = 0;
            size_t *ix = NULL;
            if (v->k == V_LIST || v->k == V_MAP) count = (long long)v->na;
            else if (v->k == V_INT) count = v->i;
            else if (v->k != V_NIL) return fail(r->c, "range can't iterate over this value");
            if (v->k == V_MAP) ix = sorted_idx(v);
            for (long long i = 0; i < count && !rc; i++) {
                const int inner = r->nvars;
                gv *el = v->k == V_LIST ? v->a[i] : v->k == V_MAP ? v->a[ix[i]] : gint(r->c, i);
                gv *k = v->k == V_MAP ? gstr(r->c, v->key[ix[i]], strlen(v->key[ix[i]])) : gint(r->c, i);
                if (o->pipe->nvars == 1) var_push(r, o->pipe->vars[0], el);
                else if (o->pipe->nvars == 2) { var_push(r, o->pipe->vars[0], k); var_push(r, o->pipe->vars[1], el); }
                rc = run_list(r, el, o->list, o->nlist);
                r->nvars = inner;
                r->cont = 0;
                if (r->brk) { r->brk = 0; break; }
            }
            free(ix);
            if (!rc && !count) rc = run_list(r, dot, o->elses, o->nelses);
            r->nvars = mark;
            return rc;
        }
    }
    return 0;
}
static int run_list(orun *r, gv *dot, onode **l, int n) {
    for (int i = 0; i < n; i++) {
        if (run_node(r, dot, l[i])) return -1;
        if (r->brk || r->cont) return 0;
    }
    return 0;
}

typedef struct { int cut; jarena *a; } oprune;
static onode **prune_list(oprune *p, onode **l, int n, int *nout);
static onode *prune(oprune *p, onode *o) {
    if (p->cut) return NULL;
    onode *c = jarena_alloc(p->a, sizeof(*c));
    *c = *o;
    if (o->kind == N_IF || o->kind == N_RANGE || o->kind == N_WITH) {
        c->list = prune_list(p, o->list, o->nlist, &c->nlist);
        if (o->elses) c->elses = prune_list(p, o->elses, o->nelses, &c->nelses);
        return c;
    }
    if (o->kind != N_ACTION) return c;
    opipe *pp = jarena_alloc(p->a, sizeof(*pp));
    *pp = *o->pipe;
    pp->cmds = jarena_alloc(p->a, sizeof(*pp->cmds) * (size_t)(o->pipe->ncmds + 1));
    pp->ncmds = 0;
    for (int i = 0; i < o->pipe->ncmds && !p->cut; i++) {
        const ocmd *cm = &o->pipe->cmds[i];
        ocmd nc = {jarena_alloc(p->a, sizeof(oarg) * (size_t)(cm->nargs + 1)), 0};
        for (int j = 0; j < cm->nargs && !p->cut; j++) {
            nc.args[nc.nargs++] = cm->args[j];
            const oarg *a = &cm->args[j];
            if (a->kind == A_FIELD) for (int f = 0; f < a->nfields; f++) if (!strcmp(a->fields[f], "Response")) p->cut = 1;
        }
        if (nc.nargs) pp->cmds[pp->ncmds++] = nc;
    }
    if (!pp->ncmds) return NULL;
    c->pipe = pp;
    return c;
}
static onode **prune_list(oprune *p, onode **l, int n, int *nout) {
    onode **out = jarena_alloc(p->a, sizeof(*out) * (size_t)(n + 1));
    int k = 0;
    for (int i = 0; i < n; i++) {
        onode *c = prune(p, l[i]);
        if (c) out[k++] = c;
    }
    *nout = k;
    return out;
}

typedef struct { onode **l; int n; } olist;
typedef struct { olist lists[64]; int nl; const onode *ranges[64]; int nr; char *open, *close; size_t on, cn; } otags;
static void trim_copy(char *dst, size_t cap, const char *s, size_t n) {
    while (n && (unsigned char)*s <= ' ') s++, n--;
    while (n && (unsigned char)s[n - 1] <= ' ') n--;
    snprintf(dst, cap, "%.*s", (int)n, s);
}
static int pipe_has_field(const opipe *p, const char *name) {
    for (int i = 0; p && i < p->ncmds; i++)
        for (int j = 0; j < p->cmds[i].nargs; j++) {
            const oarg *a = &p->cmds[i].args[j];
            if (a->kind == A_FIELD && a->nfields && !strcmp(a->fields[0], name)) return 1;
            if (a->kind == A_PIPE && pipe_has_field(a->pipe, name)) return 1;
        }
    return 0;
}
static void tags_found(otags *g) {
    const onode *rg = g->nr ? g->ranges[g->nr - 1] : NULL;
    if (!rg || !pipe_has_field(rg->pipe, "Messages") || !g->nl) return;
    const olist *l = &g->lists[g->nl - 1];
    g->open[0] = g->close[0] = 0;
    if (l->n && l->l[0]->kind == N_TEXT) trim_copy(g->open, g->on, l->l[0]->text, l->l[0]->n);
    if (l->n && l->l[l->n - 1]->kind == N_TEXT) trim_copy(g->close, g->cn, l->l[l->n - 1]->text, l->l[l->n - 1]->n);
}
static void tags_pipe(otags *g, const opipe *p) {
    for (int i = 0; p && i < p->ncmds; i++)
        for (int j = 0; j < p->cmds[i].nargs; j++) {
            const oarg *a = &p->cmds[i].args[j];
            if (a->kind == A_FIELD && a->nfields && !strcmp(a->fields[0], "Thinking")) tags_found(g);
            if (a->kind == A_PIPE) tags_pipe(g, a->pipe);
        }
}
static void tags_list(otags *g, onode **l, int n) {
    if (g->nl == 64) return;
    g->lists[g->nl++] = (olist){l, n};
    for (int i = 0; i < n; i++) {
        const onode *o = l[i];
        const int ranged = o->kind == N_RANGE && g->nr < 64;
        if (ranged) g->ranges[g->nr++] = o;
        if (o->pipe) tags_pipe(g, o->pipe);
        if (o->kind == N_IF || o->kind == N_RANGE || o->kind == N_WITH) {
            tags_list(g, o->list, o->nlist);
            if (o->elses) tags_list(g, o->elses, o->nelses);
        }
        if (ranged) g->nr--;
    }
    g->nl--;
}
int ag_otmpl_think_tags(const ag_otmpl *t, char *open, size_t open_len, char *close, size_t close_len) {
    otags g = {.open = open, .close = close, .on = open_len, .cn = close_len};
    open[0] = close[0] = 0;
    if (t) tags_list(&g, t->root, t->nroot);
    return open[0] && close[0];
}

static gv *any_of(octx *c, const jv *j) {
    if (!j) return gnil();
    switch (j->t) {
        case J_BOOL: return gbool(c, j->u.b);
        case J_INT: return gflt(c, (double)j->u.i);
        case J_FLOAT: return gflt(c, j->u.f);
        case J_STR: return gstr(c, j->u.s.s, j->u.s.n);
        case J_LIST: {
            gv *l = gnew(c, V_LIST, G_ANY);
            for (size_t i = 0; i < j->u.l.n; i++) gpush(c, l, any_of(c, j->u.l.a[i]));
            return l;
        }
        case J_MAP: {
            gv *m = gnew(c, V_MAP, G_ANY);
            for (size_t i = 0; i < j->u.m.n; i++) {
                const jv *k = j->u.m.k[i];
                char *key = jarena_strndup(c->a, k->u.s.s, k->u.s.n);
                gset(c, m, key, any_of(c, j->u.m.v[i]));
            }
            return m;
        }
        default: return gnil();
    }
}
static gv *str_of(octx *c, const jv *j) { return j && j->t == J_STR ? gstr(c, j->u.s.s, j->u.s.n) : gstr(c, "", 0); }
static gv *strs_of(octx *c, const jv *j) {
    gv *l = gnew(c, V_LIST, G_STRS);
    if (!j || j->t != J_LIST) { l->null = 1; return l; }
    for (size_t i = 0; i < j->u.l.n; i++) gpush(c, l, str_of(c, j->u.l.a[i]));
    return l;
}
static gv *prop_of(octx *c, const jv *j);
static gv *props_of(octx *c, const jv *j, int g) {
    gv *m = gnew(c, V_MAP, g);
    if (!j || j->t != J_MAP) { m->null = 1; return m; }
    for (size_t i = 0; i < j->u.m.n; i++) gset(c, m, jarena_strndup(c->a, j->u.m.k[i]->u.s.s, j->u.m.k[i]->u.s.n), prop_of(c, j->u.m.v[i]));
    return m;
}
static gv *prop_of(octx *c, const jv *j) {
    const int map = j && j->t == J_MAP;
    gv *p = gnew(c, V_STRUCT, G_PROP);
    const jv *any = map ? jv_get(j, "anyOf") : NULL, *ty = map ? jv_get(j, "type") : NULL;
    gv *anyl = gnew(c, V_LIST, G_ANY);
    if (any && any->t == J_LIST) for (size_t i = 0; i < any->u.l.n; i++) gpush(c, anyl, prop_of(c, any->u.l.a[i]));
    else anyl->null = 1;
    gset(c, p, "AnyOf", anyl);
    gv *pt = gnew(c, V_LIST, G_PTYPE);
    if (ty && ty->t == J_STR) gpush(c, pt, str_of(c, ty));
    else if (ty && ty->t == J_LIST) for (size_t i = 0; i < ty->u.l.n; i++) gpush(c, pt, str_of(c, ty->u.l.a[i]));
    else pt->null = 1;
    gset(c, p, "Type", pt);
    gset(c, p, "Items", map && jv_get(j, "items") ? any_of(c, jv_get(j, "items")) : gnil());
    gset(c, p, "Description", str_of(c, map ? jv_get(j, "description") : NULL));
    const jv *en = map ? jv_get(j, "enum") : NULL;
    gv *el = en && en->t == J_LIST ? any_of(c, en) : gnew(c, V_LIST, G_ANY);
    if (!en || en->t != J_LIST) el->null = 1;
    gset(c, p, "Enum", el);
    const jv *pr = map ? jv_get(j, "properties") : NULL;
    gset(c, p, "Properties", pr ? props_of(c, pr, G_ANY) : gnil());
    gset(c, p, "Required", strs_of(c, map ? jv_get(j, "required") : NULL));
    gv *ex = gnew(c, V_MAP, G_ANY);
    static const char *const known[] = {"anyOf", "type", "items", "description", "enum", "properties", "required"};
    for (size_t i = 0; map && i < j->u.m.n; i++) {
        const char *key = jarena_strndup(c->a, j->u.m.k[i]->u.s.s, j->u.m.k[i]->u.s.n);
        int k = 0;
        for (int q = 0; q < 7; q++) if (!strcmp(key, known[q])) k = 1;
        if (!k) gset(c, ex, key, any_of(c, j->u.m.v[i]));
    }
    if (!ex->na) ex->null = 1;
    gset(c, p, "Extra", ex);
    return p;
}
static gv *tools_of(octx *c, const jv *tools) {
    gv *l = gnew(c, V_LIST, G_TOOLS);
    if (!tools || tools->t != J_LIST) { l->null = 1; return l; }
    for (size_t i = 0; i < tools->u.l.n; i++) {
        const jv *t = tools->u.l.a[i], *fn = jv_get(t, "function"), *pa = fn ? jv_get(fn, "parameters") : NULL;
        gv *tool = gnew(c, V_STRUCT, G_TOOL), *f = gnew(c, V_STRUCT, G_TOOLFN), *ps = gnew(c, V_STRUCT, G_PARAMS);
        gset(c, tool, "Type", str_of(c, jv_get(t, "type")));
        gset(c, tool, "Items", jv_get(t, "items") ? any_of(c, jv_get(t, "items")) : gnil());
        gset(c, f, "Name", str_of(c, fn ? jv_get(fn, "name") : NULL));
        gset(c, f, "Description", str_of(c, fn ? jv_get(fn, "description") : NULL));
        gset(c, ps, "Type", str_of(c, pa ? jv_get(pa, "type") : NULL));
        gset(c, ps, "Defs", pa && jv_get(pa, "$defs") ? any_of(c, jv_get(pa, "$defs")) : gnil());
        gset(c, ps, "Items", pa && jv_get(pa, "items") ? any_of(c, jv_get(pa, "items")) : gnil());
        gset(c, ps, "Required", strs_of(c, pa ? jv_get(pa, "required") : NULL));
        gset(c, ps, "Properties", props_of(c, pa ? jv_get(pa, "properties") : NULL, G_PROPS));
        gset(c, f, "Parameters", ps);
        gset(c, tool, "Function", f);
        gpush(c, l, tool);
    }
    return l;
}
typedef struct { const char *role; obuf content, thinking; gv *calls; const char *tool_name, *tool_call_id; } omsg;
static gv *message_of(octx *c, const omsg *m) {
    gv *v = gnew(c, V_STRUCT, G_MSG);
    gset(c, v, "Role", gstr(c, m->role, strlen(m->role)));
    gset(c, v, "Content", gstr(c, m->content.s ? m->content.s : "", m->content.n));
    gset(c, v, "Thinking", gstr(c, m->thinking.s ? m->thinking.s : "", m->thinking.n));
    gv *img = gnew(c, V_LIST, G_IMGS);
    img->null = 1;
    gset(c, v, "Images", img);
    gset(c, v, "ToolCalls", m->calls);
    gset(c, v, "ToolName", gstr(c, m->tool_name ? m->tool_name : "", m->tool_name ? strlen(m->tool_name) : 0));
    gset(c, v, "ToolCallID", gstr(c, m->tool_call_id ? m->tool_call_id : "", m->tool_call_id ? strlen(m->tool_call_id) : 0));
    return v;
}
static gv *calls_of(octx *c, const jv *tcs, int openai) {
    gv *l = gnew(c, V_LIST, G_TCS);
    if (!tcs || tcs->t != J_LIST || !tcs->u.l.n) { l->null = 1; return l; }
    for (size_t i = 0; i < tcs->u.l.n; i++) {
        const jv *tc = tcs->u.l.a[i], *fn = jv_get(tc, "function"), *ar = fn ? jv_get(fn, "arguments") : NULL;
        gv *t = gnew(c, V_STRUCT, G_TC), *f = gnew(c, V_STRUCT, G_TCF);
        gset(c, t, "ID", str_of(c, jv_get(tc, "id")));
        const jv *ix = fn ? jv_get(fn, "index") : NULL;
        gset(c, f, "Index", gint(c, !openai && ix && ix->t == J_INT ? ix->u.i : 0));
        gset(c, f, "Name", str_of(c, fn ? jv_get(fn, "name") : NULL));
        gv *args;
        if (openai && ar && ar->t == J_STR) {
            char w[128];
            jv *parsed = jv_from_json(c->a, ar->u.s.s, ar->u.s.n, w, sizeof(w));
            if (!parsed || (parsed->t != J_MAP && parsed->t != J_NONE)) { ag_say(c->why, c->why_len, "invalid tool call arguments"); return NULL; }
            args = parsed->t == J_MAP ? any_of(c, parsed) : gnew(c, V_MAP, G_ANY);
            if (parsed->t == J_NONE) args->null = 1;
        } else {
            args = ar && ar->t == J_MAP ? any_of(c, ar) : gnew(c, V_MAP, G_ANY);
            if (!ar || ar->t != J_MAP) args->null = 1;
        }
        args->g = G_ARGS;
        gset(c, f, "Arguments", args);
        gset(c, t, "Function", f);
        gpush(c, l, t);
    }
    return l;
}
static const char *name_from_id(const jv *msgs, const jv *id) {
    for (size_t i = msgs->u.l.n; i-- > 0;) {
        const jv *tcs = jv_get(msgs->u.l.a[i], "tool_calls");
        for (size_t k = 0; tcs && tcs->t == J_LIST && k < tcs->u.l.n; k++) {
            const jv *tid = jv_get(tcs->u.l.a[k], "id"), *fn = jv_get(tcs->u.l.a[k], "function"), *nm = fn ? jv_get(fn, "name") : NULL;
            if (tid && tid->t == J_STR && tid->u.s.n == id->u.s.n && !memcmp(tid->u.s.s, id->u.s.s, id->u.s.n) && nm && nm->t == J_STR) return nm->u.s.s;
        }
    }
    return "";
}
static char *cstr(octx *c, const jv *j) { return j && j->t == J_STR ? jarena_strndup(c->a, j->u.s.s, j->u.s.n) : NULL; }

static int messages_of(octx *c, const jv *msgs, int openai, omsg **out, size_t *nout) {
    size_t cap = 4;
    for (size_t i = 0; i < msgs->u.l.n; i++) {
        const jv *co = jv_get(msgs->u.l.a[i], "content");
        cap += co && co->t == J_LIST ? co->u.l.n + 1 : 1;
    }
    omsg *m = calloc(cap, sizeof(*m));
    size_t k = 0;
    for (size_t i = 0; i < msgs->u.l.n; i++) {
        const jv *x = msgs->u.l.a[i], *co = jv_get(x, "content");
        const char *role = cstr(c, jv_get(x, "role"));
        if (!role) role = "";
        const char *tool_name = NULL, *tool_call_id = cstr(c, jv_get(x, "tool_call_id"));
        if (!openai) tool_name = cstr(c, jv_get(x, "tool_name"));
        else if (!strcmp(role, "tool")) {
            tool_name = cstr(c, jv_get(x, "name"));
            const jv *id = jv_get(x, "tool_call_id");
            if ((!tool_name || !*tool_name) && id && id->t == J_STR) { const char *nm = name_from_id(msgs, id); tool_name = jarena_strndup(c->a, nm, strlen(nm)); }
        }
        const jv *th = jv_get(x, openai ? "reasoning" : "thinking");
        if (!th && openai) th = jv_get(x, "reasoning_content");
        gv *calls = calls_of(c, jv_get(x, "tool_calls"), openai);
        if (!calls) { for (size_t q = 0; q < k; q++) { free(m[q].content.s); free(m[q].thinking.s); } free(m); return -1; }
        const int parts = openai && co && co->t == J_LIST;
        const size_t np = parts ? co->u.l.n : 1;
        int added = 0;
        for (size_t p = 0; p < np; p++) {
            obuf text = {0};
            if (parts) {
                const jv *ty = jv_get(co->u.l.a[p], "type"), *tx = jv_get(co->u.l.a[p], "text");
                if (!(ty && ty->t == J_STR && ty->u.s.n == 4 && !memcmp(ty->u.s.s, "text", 4) && tx && tx->t == J_STR)) continue;
                put(&text, tx->u.s.s, tx->u.s.n);
            } else if (co && co->t == J_STR) put(&text, co->u.s.s, co->u.s.n);
            added = 1;
            if (k && !strcmp(m[k - 1].role, role) && strcmp(role, "tool")) {
                put(&m[k - 1].content, "\n\n", 2);
                put(&m[k - 1].content, text.s ? text.s : "", text.n);
                free(text.s);
                continue;
            }
            m[k].role = role;
            m[k].content = text;
            if (th && th->t == J_STR) put(&m[k].thinking, th->u.s.s, th->u.s.n);
            m[k].calls = calls;
            m[k].tool_name = tool_name, m[k].tool_call_id = tool_call_id;
            k++;
        }
        if (!added) {
            if (k && !strcmp(m[k - 1].role, role) && strcmp(role, "tool")) { put(&m[k - 1].content, "\n\n", 2); continue; }
            m[k].role = role;
            if (th && th->t == J_STR) put(&m[k].thinking, th->u.s.s, th->u.s.n);
            m[k].calls = calls;
            m[k].tool_name = tool_name, m[k].tool_call_id = tool_call_id;
            k++;
        }
    }
    *out = m, *nout = k;
    return 0;
}

static int render(const ag_otmpl *t, const char *request, size_t request_len, int openai, char **out, size_t *out_len, char *why, size_t why_len) {
    jarena *a = jarena_new();
    octx c = {a, why, why_len, 0};
    jv *r = jv_from_json(a, request, request_len, why, why_len), *ms = r && r->t == J_MAP ? jv_get(r, "messages") : NULL;
    if (!ms || ms->t != J_LIST) {
        if (r) ag_say(why, why_len, "the request has no \"messages\" array");
        jarena_free(a);
        return -1;
    }
    omsg *m = NULL;
    size_t nm = 0;
    if (messages_of(&c, ms, openai, &m, &nm)) { jarena_free(a); return -1; }
    const jv *think = jv_get(r, "think"), *kw = jv_get(r, "chat_template_kwargs"), *re = openai ? jv_get(r, "reasoning_effort") : NULL;
    const jv *ro = openai ? jv_get(r, "reasoning") : NULL;
    if (ro && ro->t == J_MAP && jv_get(ro, "effort")) re = jv_get(ro, "effort");
    if (openai && kw && kw->t == J_MAP && jv_get(kw, "enable_thinking")) think = jv_get(kw, "enable_thinking");
    int think_set = think && think->t == J_BOOL, think_on = think_set && think->u.b;
    const char *level = "";
    if (re && re->t == J_STR && re->u.s.n) {
        think_set = 1, think_on = strncmp(re->u.s.s, "none", re->u.s.n) != 0 || re->u.s.n != 4;
        if (think_on) level = !strncmp(re->u.s.s, "minimal", re->u.s.n) ? "low" : !strncmp(re->u.s.s, "xhigh", re->u.s.n) || !strncmp(re->u.s.s, "ultra", re->u.s.n) ? "max"
                            : jarena_strndup(a, re->u.s.s, re->u.s.n);
    }
    obuf b = {0};
    put(&b, "", 0);
    orun run = {&c, NULL, NULL, 0, 0, &b, 0, 0};
    int rc = 0;
    if (t->messages) {
        gv *root = gnew(&c, V_MAP, G_TOP), *msgs = gnew(&c, V_LIST, G_MSGS);
        obuf sys = {0};
        for (size_t i = 0; i < nm; i++) {
            if (!strcmp(m[i].role, "system")) { if (sys.n) put(&sys, "\n\n", 2); put(&sys, m[i].content.s ? m[i].content.s : "", m[i].content.n); }
            gpush(&c, msgs, message_of(&c, &m[i]));
        }
        if (!nm) msgs->null = 1;
        gset(&c, root, "System", gstr(&c, sys.s ? sys.s : "", sys.n));
        gset(&c, root, "Messages", msgs);
        gset(&c, root, "Tools", tools_of(&c, jv_get(r, "tools")));
        gset(&c, root, "Response", gstr(&c, "", 0));
        gset(&c, root, "Think", gbool(&c, think_on));
        gset(&c, root, "ThinkLevel", gstr(&c, level, strlen(level)));
        gset(&c, root, "IsThinkSet", gbool(&c, think_set));
        free(sys.s);
        run.root = root;
        rc = run_list(&run, root, t->root, t->nroot);
    } else {
        const char *system = "", *prompt = "", *response = "";
        gv *root = NULL;
#define LEGACY_ROOT() do { root = gnew(&c, V_MAP, G_TOP); gset(&c, root, "System", gstr(&c, system, strlen(system))); \
        gset(&c, root, "Prompt", gstr(&c, prompt, strlen(prompt))); gset(&c, root, "Response", gstr(&c, response, strlen(response))); \
        gset(&c, root, "Think", gbool(&c, think_on)); gset(&c, root, "ThinkLevel", gstr(&c, level, strlen(level))); gset(&c, root, "IsThinkSet", gbool(&c, think_set)); \
        run.root = root; run.nvars = 0; } while (0)
        for (size_t i = 0; i < nm && !rc; i++) {
            const char *cc = m[i].content.s ? m[i].content.s : "";
            if (!strcmp(m[i].role, "system")) {
                if (*prompt || *response) { LEGACY_ROOT(); rc = run_list(&run, root, t->root, t->nroot); prompt = response = ""; }
                system = cc;
            } else if (!strcmp(m[i].role, "user")) {
                if (*response) { LEGACY_ROOT(); rc = run_list(&run, root, t->root, t->nroot); system = prompt = response = ""; }
                prompt = cc;
            } else if (!strcmp(m[i].role, "assistant")) response = cc;
        }
        if (!rc) {
            oprune p = {0, a};
            int n = 0;
            onode **cut = prune_list(&p, t->root, t->nroot, &n);
            LEGACY_ROOT();
            rc = run_list(&run, root, cut, n);
        }
#undef LEGACY_ROOT
    }
    free(run.vars);
    for (size_t i = 0; i < nm; i++) { free(m[i].content.s); free(m[i].thinking.s); }
    free(m);
    jarena_free(a);
    if (rc || c.err) { free(b.s); return -1; }
    *out = b.s, *out_len = b.n;
    return 0;
}
int ag_otmpl_render(const ag_otmpl *t, const char *request, size_t request_len, char **out, size_t *out_len, char *why, size_t why_len) {
    return render(t, request, request_len, 1, out, out_len, why, why_len);
}
int ag_otmpl_render_native(const ag_otmpl *t, const char *request, size_t request_len, char **out, size_t *out_len, char *why, size_t why_len) {
    return render(t, request, request_len, 0, out, out_len, why, why_len);
}
