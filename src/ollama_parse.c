#include "ollama_parse.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

void ag_say(char *why, size_t why_len, const char *fmt, ...);

enum { P_PASS, P_QWEN3_CODER, P_QWEN35, P_GEMMA4, P_LFM2, P_MINISTRAL, P_QWEN3, P_QWEN3VL, P_FUNCTIONGEMMA, P_DEEPSEEK, P_OLMO3, P_NEMO3, P_GLM47 };

typedef struct {
    int collecting;
    osb acc;
    const oa_tool *tools;
    int n_tools;
    int call_index;
} q3c;
enum { Q35_THINKING, Q35_EATING_WS, Q35_CONTENT };
typedef struct {
    q3c tool;
    int state;
    osb buf;
    int allow_open, trim_space, closed_prefill;
} q35;

struct ag_oparser {
    int kind;
    jarena *a;
    q3c c;
    q35 q;
    void *g4;
    void *l2;
    void *mi;
    void *q3;
    void *vl;
    void *fg;
    void *ds;
    void *o3;
    void *n3;
    void *gl;
};

enum { EV_CONTENT, EV_THINKING, EV_CALL };
typedef struct { int k; ostr s; } ev;
typedef struct { ev *e; int n, cap; } evs;
static void ev_add(jarena *a, evs *l, int k, ostr s) {
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 8;
        ev *ne = jarena_alloc(a, sizeof(*ne) * (size_t)l->cap);
        if (l->n) memcpy(ne, l->e, sizeof(*ne) * (size_t)l->n);
        l->e = ne;
    }
    l->e[l->n].k = k;
    l->e[l->n++].s = os_dup(a, s);
}
static void buf_set(osb *b, ostr s) {
    osb t = {0};
    sb_os(&t, s);
    sb_free(b);
    *b = t;
    if (!b->s) sb_put(b, "", 0);
}
static void split_at(jarena *a, osb *b, ostr tag, int trim_after, ostr *before, ostr *after) {
    const ostr cur = sb_str(b);
    const long at = os_index(cur, tag);
    if (at < 0) { *before = os_dup(a, cur); *after = (ostr){"", 0}; sb_reset(b); return; }
    *before = os_dup(a, os_trim_right_space(os_to(cur, (size_t)at)));
    ostr af = os_from(cur, (size_t)at + tag.n);
    if (trim_after) af = os_trim_left_space(af);
    *after = os_dup(a, af);
    buf_set(b, *after);
}

static int in_xml_range(uint32_t r) {
    return r == 0x09 || r == 0x0A || r == 0x0D || (r >= 0x20 && r <= 0xD7FF) || (r >= 0xE000 && r <= 0xFFFD) || (r >= 0x10000 && r <= 0x10FFFF);
}
static void xml_escape_text(osb *b, ostr s) {
    for (size_t i = 0; i < s.n;) {
        size_t sz;
        const uint32_t r = os_rune(s, i, &sz);
        switch (r) {
            case '"': sb_puts(b, "&#34;"); break;
            case '\'': sb_puts(b, "&#39;"); break;
            case '&': sb_puts(b, "&amp;"); break;
            case '<': sb_puts(b, "&lt;"); break;
            case '>': sb_puts(b, "&gt;"); break;
            case '\t': sb_puts(b, "&#x9;"); break;
            case '\n': sb_puts(b, "&#xA;"); break;
            case '\r': sb_puts(b, "&#xD;"); break;
            default:
                if (!in_xml_range(r) || (r == 0xFFFD && sz == 1)) sb_puts(b, "\xEF\xBF\xBD");
                else sb_put(b, s.s + i, sz);
        }
        i += sz;
    }
}
static void escape_text_node(osb *b, ostr s) {
    for (size_t i = 0; i < s.n; i++) {
        const char c = s.s[i];
        if (c == '&') sb_puts(b, "&amp;");
        else if (c == '<') sb_puts(b, "&lt;");
        else if (c == '>') sb_puts(b, "&gt;");
        else sb_putc(b, c);
    }
}
static int is_word(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
static int re_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\f' || c == '\r'; }
static size_t xml_tag_at(ostr s, size_t i) {
    if (s.s[i] != '<') return 0;
    size_t j = i + 1;
    if (j < s.n && s.s[j] == '/') j++;
    if (os_has_prefix(os_from(s, j), OSL("function"))) j += 8;
    else if (os_has_prefix(os_from(s, j), OSL("parameter"))) j += 9;
    else return 0;
    if (j < s.n && re_space(s.s[j])) {
        size_t k = j;
        while (k < s.n && re_space(s.s[k])) k++;
        if (os_has_prefix(os_from(s, k), OSL("name=\""))) {
            k += 6;
            while (k < s.n && s.s[k] != '"') k++;
            if (k < s.n && k + 1 < s.n && s.s[k + 1] == '>') return k + 2;
        }
    }
    return j < s.n && s.s[j] == '>' ? j + 1 : 0;
}
static void to_xml(osb *out, ostr raw) {
    osb t = {0};
    sb_put(&t, "", 0);
    for (size_t i = 0; i < raw.n;) {
        if (raw.s[i] == '<') {
            size_t j = i + 1;
            while (j < raw.n && is_word(raw.s[j])) j++;
            if (j > i + 1 && j < raw.n && raw.s[j] == '=') {
                size_t k = j + 1;
                while (k < raw.n && raw.s[k] != '>') k++;
                if (k > j + 1 && k < raw.n) {
                    sb_putc(&t, '<');
                    sb_put(&t, raw.s + i + 1, j - i - 1);
                    sb_puts(&t, " name=\"");
                    xml_escape_text(&t, (ostr){raw.s + j + 1, k - j - 1});
                    sb_puts(&t, "\">");
                    i = k + 1;
                    continue;
                }
            }
        }
        sb_putc(&t, raw.s[i++]);
    }
    const ostr s = sb_str(&t);
    size_t last = 0;
    int depth = 0;
    for (size_t i = 0; i < s.n;) {
        const size_t e = xml_tag_at(s, i);
        if (!e) { i++; continue; }
        if (i > last) escape_text_node(out, (ostr){s.s + last, i - last});
        const ostr tag = {s.s + i, e - i};
        if (os_has_prefix(tag, OSL("<parameter"))) depth++;
        else if (os_eqz(tag, "</parameter>") && depth > 0) depth--;
        if (os_eqz(tag, "</function>") && depth > 0) escape_text_node(out, tag);
        else sb_os(out, tag);
        last = i = e;
    }
    if (last < s.n) escape_text_node(out, os_from(s, last));
    sb_free(&t);
}
typedef struct { ostr s; size_t i; int line; char *why; size_t why_len; } xr;
static int xml_err(xr *x, const char *fmt, const char *arg) {
    char m[200];
    snprintf(m, sizeof(m), fmt, arg);
    ag_say(x->why, x->why_len, "XML syntax error on line %d: %s", x->line, m);
    return -1;
}
static int xml_text(xr *x, osb *out, int stop_quote) {
    while (x->i < x->s.n) {
        const char c = x->s.s[x->i];
        if (stop_quote ? c == '"' : c == '<') return 0;
        if (!stop_quote && c == ']' && x->i + 2 < x->s.n && x->s.s[x->i + 1] == ']' && x->s.s[x->i + 2] == '>') {
            x->i += 3;
            return xml_err(x, "unescaped ]]> not in CDATA section%s", "");
        }
        if (c == '&') {
            const size_t st = ++x->i;
            while (x->i < x->s.n && x->s.s[x->i] != ';' && x->i - st < 64) x->i++;
            if (x->i >= x->s.n || x->s.s[x->i] != ';') return xml_err(x, "invalid character entity &%s", "");
            const ostr name = {x->s.s + st, x->i - st};
            x->i++;
            if (os_eqz(name, "lt")) sb_putc(out, '<');
            else if (os_eqz(name, "gt")) sb_putc(out, '>');
            else if (os_eqz(name, "amp")) sb_putc(out, '&');
            else if (os_eqz(name, "apos")) sb_putc(out, '\'');
            else if (os_eqz(name, "quot")) sb_putc(out, '"');
            else if (name.n > 1 && name.s[0] == '#') {
                char *end;
                char num[80];
                snprintf(num, sizeof(num), "%.*s", (int)name.n - 1, name.s + 1);
                const unsigned long v = num[0] == 'x' ? strtoul(num + 1, &end, 16) : strtoul(num, &end, 10);
                if (*end || (num[0] == 'x' && !num[1]) || !in_xml_range((uint32_t)v)) {
                    char e[100];
                    snprintf(e, sizeof(e), "%.*s;", (int)name.n, name.s);
                    return xml_err(x, "invalid character entity &%s", e);
                }
                sb_rune(out, (uint32_t)v);
            } else {
                char e[100];
                snprintf(e, sizeof(e), "%.*s;", (int)name.n, name.s);
                return xml_err(x, "invalid character entity &%s", e);
            }
            continue;
        }
        if (c == '\r') {
            sb_putc(out, '\n');
            x->i++;
            if (x->i < x->s.n && x->s.s[x->i] == '\n') x->i++;
            x->line++;
            continue;
        }
        size_t sz;
        const uint32_t r = os_rune(x->s, x->i, &sz);
        if (r == 0xFFFD && sz == 1) return xml_err(x, "invalid UTF-8%s", "");
        if (!in_xml_range(r)) { char h[16]; snprintf(h, sizeof(h), "U+%04X", r); return xml_err(x, "illegal character code %s", h); }
        if (c == '\n') x->line++;
        sb_put(out, x->s.s + x->i, sz);
        x->i += sz;
    }
    return 0;
}
typedef struct { int end; ostr name; ostr attr; int has_attr; } xtag;
static int xml_tag(xr *x, jarena *a, xtag *t) {
    const size_t e = xml_tag_at(x->s, x->i);
    if (!e) return xml_err(x, "expected element name after <%s", "");
    const ostr tag = {x->s.s + x->i, e - x->i};
    memset(t, 0, sizeof(*t));
    size_t j = 1;
    if (tag.s[1] == '/') t->end = 1, j = 2;
    t->name = os_has_prefix(os_from(tag, j), OSL("function")) ? OSL("function") : OSL("parameter");
    j += t->name.n;
    if (tag.s[j] != '>') {
        if (t->end) { x->i = e; return xml_err(x, "invalid characters between </%s and >", t->name.s); }
        while (re_space(tag.s[j])) { if (tag.s[j] == '\n') x->line++; j++; }
        j += 6;
        xr ax = {{tag.s + j, tag.n - j - 2}, 0, x->line, x->why, x->why_len};
        osb v = {0};
        sb_put(&v, "", 0);
        if (xml_text(&ax, &v, 1)) { sb_free(&v); return -1; }
        t->attr = sb_take(a, &v), t->has_attr = 1;
        sb_free(&v);
        x->line = ax.line;
    }
    x->i = e;
    return 0;
}
typedef struct { ostr name; ostr *pn, *pv; int np, cap; } xcall;
static int xml_skip(xr *x, jarena *a, ostr name) {
    for (;;) {
        osb ignore = {0};
        const int rc = xml_text(x, &ignore, 0);
        sb_free(&ignore);
        if (rc) return -1;
        if (x->i >= x->s.n) return xml_err(x, "unexpected EOF%s", "");
        xtag t;
        if (xml_tag(x, a, &t)) return -1;
        if (t.end) {
            if (!os_eq(t.name, name)) { char m[64]; snprintf(m, sizeof(m), "<%.*s> closed by </%.*s>", (int)name.n, name.s, (int)t.name.n, t.name.s); return xml_err(x, "element %s", m); }
            return 0;
        }
        if (xml_skip(x, a, t.name)) return -1;
    }
}
static int xml_call(jarena *a, ostr s, xcall *c, char *why, size_t why_len) {
    xr x = {s, 0, 1, why, why_len};
    memset(c, 0, sizeof(*c));
    xtag t;
    for (;;) {
        osb ignore = {0};
        const int rc = xml_text(&x, &ignore, 0);
        sb_free(&ignore);
        if (rc) return -1;
        if (x.i >= s.n) { ag_say(why, why_len, "EOF"); return -1; }
        if (xml_tag(&x, a, &t)) return -1;
        if (t.end) { char m[64]; snprintf(m, sizeof(m), "</%.*s>", (int)t.name.n, t.name.s); return xml_err(&x, "unexpected end element %s", m); }
        break;
    }
    if (!os_eqz(t.name, "function")) { ag_say(why, why_len, "expected element type <function> but have <%.*s>", (int)t.name.n, t.name.s); return -1; }
    c->name = t.attr;
    for (;;) {
        osb ignore = {0};
        const int rc = xml_text(&x, &ignore, 0);
        sb_free(&ignore);
        if (rc) return -1;
        if (x.i >= s.n) return xml_err(&x, "unexpected EOF%s", "");
        xtag k;
        if (xml_tag(&x, a, &k)) return -1;
        if (k.end) {
            if (!os_eqz(k.name, "function")) return xml_err(&x, "element <function> closed by </%s>", k.name.s);
            return 0;
        }
        if (!os_eqz(k.name, "parameter")) { if (xml_skip(&x, a, k.name)) return -1; continue; }
        osb val = {0};
        sb_put(&val, "", 0);
        for (;;) {
            if (xml_text(&x, &val, 0)) { sb_free(&val); return -1; }
            if (x.i >= s.n) { sb_free(&val); return xml_err(&x, "unexpected EOF%s", ""); }
            xtag e;
            if (xml_tag(&x, a, &e)) { sb_free(&val); return -1; }
            if (e.end) {
                if (!os_eqz(e.name, "parameter")) { sb_free(&val); return xml_err(&x, "element <parameter> closed by </%s>", e.name.s); }
                break;
            }
            if (xml_skip(&x, a, e.name)) { sb_free(&val); return -1; }
        }
        if (c->np == c->cap) {
            c->cap = c->cap ? c->cap * 2 : 8;
            ostr *nn = jarena_alloc(a, sizeof(*nn) * (size_t)c->cap), *nv = jarena_alloc(a, sizeof(*nv) * (size_t)c->cap);
            if (c->np) { memcpy(nn, c->pn, sizeof(*nn) * (size_t)c->np); memcpy(nv, c->pv, sizeof(*nv) * (size_t)c->np); }
            c->pn = nn, c->pv = nv;
        }
        c->pn[c->np] = k.attr;
        c->pv[c->np++] = sb_take(a, &val);
        sb_free(&val);
    }
}

static int parse_int(ostr s, long long *out) {
    size_t i = 0;
    int neg = 0;
    if (i < s.n && (s.s[i] == '+' || s.s[i] == '-')) neg = s.s[i] == '-', i++;
    if (i >= s.n) return 0;
    unsigned long long v = 0;
    for (; i < s.n; i++) {
        if (s.s[i] < '0' || s.s[i] > '9') return 0;
        const unsigned d = (unsigned)(s.s[i] - '0');
        if (v > (~0ULL - d) / 10) return 0;
        v = v * 10 + d;
    }
    if (neg ? v > 9223372036854775808ULL : v > 9223372036854775807ULL) return 0;
    *out = neg ? (long long)(0 - v) : (long long)v;
    return 1;
}
static int parse_float(ostr s, double *out) {
    if (!s.n) return 0;
    size_t i = 0;
    int neg = 0;
    if (s.s[i] == '+' || s.s[i] == '-') neg = s.s[i] == '-', i++;
    const ostr rest = os_from(s, i);
    char low[16] = "";
    if (rest.n <= 8) { for (size_t k = 0; k < rest.n; k++) low[k] = (char)(rest.s[k] >= 'A' && rest.s[k] <= 'Z' ? rest.s[k] + 32 : rest.s[k]); low[rest.n] = 0; }
    if (!strcmp(low, "inf") || !strcmp(low, "infinity")) { *out = neg ? -INFINITY : INFINITY; return 1; }
    if (!strcmp(low, "nan") && i == 0) { *out = NAN; return 1; }
    size_t digits = 0, k = i;
    while (k < s.n && s.s[k] >= '0' && s.s[k] <= '9') k++, digits++;
    if (k < s.n && s.s[k] == '.') { k++; while (k < s.n && s.s[k] >= '0' && s.s[k] <= '9') k++, digits++; }
    if (!digits) return 0;
    if (k < s.n && (s.s[k] == 'e' || s.s[k] == 'E')) {
        k++;
        if (k < s.n && (s.s[k] == '+' || s.s[k] == '-')) k++;
        const size_t st = k;
        while (k < s.n && s.s[k] >= '0' && s.s[k] <= '9') k++;
        if (k == st) return 0;
    }
    if (k != s.n) return 0;
    char tmp[512];
    if (s.n >= sizeof(tmp)) return 0;
    memcpy(tmp, s.s, s.n);
    tmp[s.n] = 0;
    *out = strtod(tmp, NULL);
    return !isinf(*out);
}
static int has_type(const ostr *t, size_t n, const char *x) { for (size_t i = 0; i < n; i++) if (os_eqz(t[i], x)) return 1; return 0; }
static ov *typed_value(jarena *a, ostr raw, const ostr *t, size_t n) {
    if (os_eqz(os_lower(a, raw), "null")) return ov_new(a, OV_NIL);
    if (!n) return ov_str(a, raw);
    if (has_type(t, n, "boolean")) {
        const ostr l = os_lower(a, raw);
        if (os_eqz(l, "true")) return ov_bool(a, 1);
        if (os_eqz(l, "false")) return ov_bool(a, 0);
        if (n == 1) return ov_bool(a, 0);
    }
    if (has_type(t, n, "integer")) {
        long long v;
        if (parse_int(raw, &v)) return ov_int(a, v);
        if (n == 1) return ov_str(a, raw);
    }
    if (has_type(t, n, "number")) {
        double f;
        if (parse_float(raw, &f)) {
            if (f == trunc(f)) {
                if (isinf(f) || f >= 9223372036854775808.0 || f < -9223372036854775808.0) return ov_int(a, (long long)0x8000000000000000ULL);
                return ov_int(a, (long long)f);
            }
            return ov_f64(a, f);
        }
        if (n == 1) return ov_str(a, raw);
    }
    if (has_type(t, n, "array")) {
        char w[64];
        const ov *v = ov_parse(a, raw.s, raw.n, w, sizeof(w));
        if (v && (v->k == OV_LIST || v->k == OV_NIL)) return v->k == OV_NIL ? ov_new(a, OV_NIL) : ov_any(a, v, 0);
        if (n == 1) return ov_str(a, raw);
    }
    if (has_type(t, n, "object")) {
        char w[64];
        const ov *v = ov_parse(a, raw.s, raw.n, w, sizeof(w));
        if (v && (v->k == OV_MAP || v->k == OV_NIL)) return v->k == OV_NIL ? ov_new(a, OV_NIL) : ov_any(a, v, 0);
        if (n == 1) return ov_str(a, raw);
    }
    return ov_str(a, raw);
}
static int tool_call(jarena *a, ostr raw, const oa_tool *tools, int n_tools, oa_call *out, char *why, size_t why_len) {
    osb x = {0};
    sb_put(&x, "", 0);
    to_xml(&x, raw);
    xcall c;
    const int rc = xml_call(a, sb_str(&x), &c, why, why_len);
    sb_free(&x);
    if (rc) return -1;
    memset(out, 0, sizeof(*out));
    out->name = c.name;
    const oa_tool *match = NULL;
    for (int i = 0; i < n_tools && !match; i++) if (os_eq(tools[i].name, c.name)) match = &tools[i];
    out->args = ov_new(a, OV_MAP);
    out->args->ordered = 1;
    for (int i = 0; i < c.np; i++) {
        const ostr *ty = NULL;
        size_t nt = 0;
        const oa_prop *pr = match ? oa_find_prop(match->props, c.pn[i]) : NULL;
        if (pr && pr->n_any_of) {
            size_t total = 0;
            for (size_t k = 0; k < pr->n_any_of; k++) total += pr->any_of[k]->n_type;
            ostr *all = jarena_alloc(a, sizeof(*all) * (total + 1));
            for (size_t k = 0; k < pr->n_any_of; k++) for (size_t q = 0; q < pr->any_of[k]->n_type; q++) all[nt++] = pr->any_of[k]->type[q];
            ty = all;
        } else if (pr) ty = pr->type, nt = pr->n_type;
        ostr v = os_trim_suffix(os_trim_prefix(c.pv[i], OSL("\n")), OSL("\n"));
        ov_set(a, out->args, c.pn[i], typed_value(a, v, ty, nt));
    }
    return 0;
}

static void q3c_init(q3c *c, const oa_tool *tools, int n_tools) {
    sb_free(&c->acc);
    sb_put(&c->acc, "", 0);
    c->collecting = 0;
    c->tools = tools, c->n_tools = n_tools < 0 ? 0 : n_tools;
    c->call_index = 0;
}
static int q3c_eat(q3c *c, jarena *a, evs *e) {
    const ostr acc = sb_str(&c->acc);
    if (!c->collecting) {
        const long at = os_index(acc, OSL("<tool_call>"));
        if (at >= 0) {
            const ostr before = os_trim_right_space(os_to(acc, (size_t)at));
            if (before.n) ev_add(a, e, EV_CONTENT, before);
            buf_set(&c->acc, os_from(acc, (size_t)at + 11));
            c->collecting = 1;
            return 1;
        }
        const size_t ov_ = os_overlap(acc, OSL("<tool_call>"));
        const size_t end = acc.n - ov_ - os_trailing_ws(os_to(acc, acc.n - ov_));
        if (end) ev_add(a, e, EV_CONTENT, os_to(acc, end));
        buf_set(&c->acc, os_from(acc, end));
        return 0;
    }
    const long at = os_index(acc, OSL("</tool_call>"));
    if (at < 0) return 0;
    ev_add(a, e, EV_CALL, os_to(acc, (size_t)at));
    buf_set(&c->acc, os_trim_left_space(os_from(acc, (size_t)at + 12)));
    c->collecting = 0;
    return 1;
}
typedef struct { osb content, thinking; oa_call *calls; int n_calls, cap_calls; } acc_t;
static void add_call(jarena *a, acc_t *r, const oa_call *c) {
    if (r->n_calls == r->cap_calls) {
        r->cap_calls = r->cap_calls ? r->cap_calls * 2 : 4;
        oa_call *nc = jarena_alloc(a, sizeof(*nc) * (size_t)r->cap_calls);
        if (r->n_calls) memcpy(nc, r->calls, sizeof(*nc) * (size_t)r->n_calls);
        r->calls = nc;
    }
    r->calls[r->n_calls++] = *c;
}
static int q3c_add(q3c *c, jarena *a, ostr s, int done, acc_t *r, char *why, size_t why_len) {
    sb_os(&c->acc, s);
    evs e = {0};
    while (q3c_eat(c, a, &e)) {}
    if (done) {
        if (!c->collecting) { if (c->acc.n) ev_add(a, &e, EV_CONTENT, sb_str(&c->acc)); }
        else {
            osb t = {0};
            sb_puts(&t, "<tool_call>");
            sb_os(&t, sb_str(&c->acc));
            ev_add(a, &e, EV_CONTENT, sb_str(&t));
            sb_free(&t);
        }
        sb_reset(&c->acc);
        c->collecting = 0;
    }
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CALL) {
            oa_call call;
            if (tool_call(a, e.e[i].s, c->tools, c->n_tools, &call, why, why_len)) return -1;
            call.index = c->call_index++;
            add_call(a, r, &call);
        } else sb_os(&r->content, e.e[i].s);
    }
    return 0;
}

static int q35_eat(q35 *q, jarena *a, evs *e) {
    switch (q->state) {
        case Q35_THINKING: {
            ostr acc = sb_str(&q->buf);
            if (q->allow_open) {
                const ostr t = os_trim_left_space(acc);
                if (os_has_prefix(t, OSL("<think>"))) {
                    const ostr after = os_trim_left_space(os_from(t, 7));
                    q->allow_open = 0;
                    q->trim_space = after.n == 0;
                    buf_set(&q->buf, after);
                    return after.n != 0;
                }
                if (os_has_prefix(OSL("<think>"), t)) return 0;
                q->allow_open = 0;
            }
            if (q->trim_space) {
                acc = os_trim_left_space(acc);
                buf_set(&q->buf, acc);
                acc = sb_str(&q->buf);
                if (!acc.n) return 0;
                q->trim_space = 0;
            }
            if (os_contains(acc, OSL("</think>"))) {
                ostr thinking, rest;
                split_at(a, &q->buf, OSL("</think>"), 1, &thinking, &rest);
                if (thinking.n) ev_add(a, e, EV_THINKING, thinking);
                q->state = rest.n ? Q35_CONTENT : Q35_EATING_WS;
                return 1;
            }
            const size_t o1 = os_overlap(acc, OSL("</think>")), o2 = os_overlap(acc, OSL("<tool_call>")), o = o1 > o2 ? o1 : o2;
            if (o > 0) {
                const ostr before = os_to(acc, acc.n - o);
                const size_t st = before.n - os_trailing_ws(before);
                const ostr un = os_dup(a, os_to(acc, st));
                buf_set(&q->buf, os_from(acc, st));
                if (un.n) ev_add(a, e, EV_THINKING, un);
                return 0;
            }
            if (os_contains(acc, OSL("<tool_call>"))) {
                ostr thinking, tooling;
                split_at(a, &q->buf, OSL("<tool_call>"), 1, &thinking, &tooling);
                osb t = {0};
                sb_os(&t, thinking);
                sb_puts(&t, "</think><tool_call>");
                sb_os(&t, tooling);
                sb_free(&q->buf);
                q->buf = t;
                return 1;
            }
            const size_t st = acc.n - os_trailing_ws(acc);
            const ostr un = os_dup(a, os_to(acc, st));
            buf_set(&q->buf, os_from(acc, st));
            if (un.n) ev_add(a, e, EV_THINKING, un);
            return 0;
        }
        case Q35_EATING_WS: {
            const ostr t = os_trim_left_space(sb_str(&q->buf));
            if (!t.n) { sb_reset(&q->buf); return 0; }
            q->state = Q35_CONTENT;
            buf_set(&q->buf, t);
            return 1;
        }
        default: {
            if (!q->buf.n) return 0;
            ev_add(a, e, EV_CONTENT, sb_str(&q->buf));
            sb_reset(&q->buf);
            return 0;
        }
    }
}
static int q35_add(q35 *q, jarena *a, ostr s, int done, acc_t *r, char *why, size_t why_len) {
    sb_os(&q->buf, s);
    evs e = {0};
    while (q35_eat(q, a, &e)) {}
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CONTENT) {
            acc_t sub = {0};
            if (q3c_add(&q->tool, a, e.e[i].s, done, &sub, why, why_len)) { sb_free(&sub.content); return -1; }
            sb_os(&r->content, sb_str(&sub.content));
            for (int k = 0; k < sub.n_calls; k++) add_call(a, r, &sub.calls[k]);
            sb_free(&sub.content);
        } else sb_os(&r->thinking, e.e[i].s);
    }
    return 0;
}

#define G4_OPEN "<|channel>"
#define G4_CLOSE "<channel|>"
#define G4_CALL "<|tool_call>"
#define G4_CALL_END "<tool_call|>"
#define G4_RESP "<|tool_response>"
#define G4_Q "<|\"|>"
enum { G4_CONTENT, G4_THINKING, G4_TOOL, G4_NOISE };
typedef struct {
    int state;
    osb buf;
    const oa_tool *tools;
    int n_tools, call_index, support, enabled, prefill, strip_name;
} g4p;
static size_t g4_skip_space(ostr s, size_t i) {
    while (i < s.n) { size_t sz; const uint32_t r = os_rune(s, i, &sz); if (!os_is_space(r)) return i; i += sz; }
    return i;
}
static size_t g4_trim_right_index(ostr s) {
    size_t i = s.n;
    while (i > 0) {
        size_t st = i - 1;
        while (st > 0 && ((unsigned char)s.s[st] & 0xC0) == 0x80 && i - st < 4) st--;
        size_t sz;
        uint32_t r = os_rune(s, st, &sz);
        if (st + sz != i) r = 0xFFFD, st = i - 1;
        if (!os_is_space(r)) return i;
        i = st;
    }
    return i;
}
static long g4_json_quoted_end(ostr s, size_t start) {
    int esc = 0;
    for (size_t i = start + 1; i < s.n; i++) {
        if (s.s[i] == '"' && !esc) return (long)i + 1;
        esc = s.s[i] == '\\' && !esc;
        if (s.s[i] != '\\') esc = 0;
    }
    return -1;
}
static size_t g4_bare_key_end(ostr s, size_t i) {
    while (i < s.n) {
        size_t sz;
        const uint32_t r = os_rune(s, i, &sz);
        if (!(r == '_' || os_is_letter(r) || os_is_digit(r))) break;
        i += sz;
    }
    return i;
}
static void g4_quote_bare_keys(osb *b, ostr s) {
    for (size_t i = 0; i < s.n;) {
        if (s.s[i] == '"') {
            const long end = g4_json_quoted_end(s, i);
            if (end != -1) { sb_put(b, s.s + i, (size_t)end - i); i = (size_t)end; continue; }
        }
        if (s.s[i] != '{' && s.s[i] != ',') { sb_putc(b, s.s[i++]); continue; }
        sb_putc(b, s.s[i++]);
        const size_t sp = i;
        i = g4_skip_space(s, i);
        sb_put(b, s.s + sp, i - sp);
        const size_t ke = g4_bare_key_end(s, i);
        if (ke > i && ke < s.n && s.s[ke] == ':') {
            sb_putc(b, '"');
            sb_put(b, s.s + i, ke - i);
            sb_puts(b, "\":");
            i = ke + 1;
        }
    }
}
static void g4_args_to_json(jarena *a, osb *out, ostr s) {
    ostr *q = NULL;
    size_t nq = 0, cap = 0;
    osb t = {0};
    sb_put(&t, "", 0);
    for (size_t i = 0; i < s.n;) {
        if (os_has_prefix(os_from(s, i), OSL(G4_Q))) {
            const long end = os_index(os_from(s, i + 5), OSL(G4_Q));
            if (end >= 0) {
                if (nq == cap) { cap = cap ? cap * 2 : 8; ostr *nn = jarena_alloc(a, sizeof(*nn) * cap); if (nq) memcpy(nn, q, sizeof(*nn) * nq); q = nn; }
                q[nq++] = (ostr){s.s + i + 5, (size_t)end};
                sb_putc(&t, 0);
                sb_rune(&t, (uint32_t)(nq - 1));
                sb_putc(&t, 0);
                i += 5 + (size_t)end + 5;
                continue;
            }
        }
        sb_putc(&t, s.s[i++]);
    }
    osb k = {0};
    sb_put(&k, "", 0);
    g4_quote_bare_keys(&k, sb_str(&t));
    sb_free(&t);
    for (size_t i = 0; i < nq; i++) {
        osb ph = {0}, js = {0}, nk = {0};
        sb_putc(&ph, 0); sb_rune(&ph, (uint32_t)i); sb_putc(&ph, 0);
        oj_str(&js, q[i], 1);
        const ostr cur = sb_str(&k), pat = sb_str(&ph);
        sb_put(&nk, "", 0);
        for (size_t j = 0; j < cur.n;) {
            if (j + pat.n <= cur.n && !memcmp(cur.s + j, pat.s, pat.n)) { sb_os(&nk, sb_str(&js)); j += pat.n; }
            else sb_putc(&nk, cur.s[j++]);
        }
        sb_free(&k);
        k = nk;
        sb_free(&ph);
        sb_free(&js);
    }
    sb_os(out, sb_str(&k));
    sb_free(&k);
}
static long g4_string_end(ostr s, size_t i) {
    if (os_has_prefix(os_from(s, i), OSL(G4_Q))) {
        const long e = os_index(os_from(s, i + 5), OSL(G4_Q));
        return e >= 0 ? (long)(i + 5) + e + 5 : -1;
    }
    if (s.s[i] == '"') return g4_json_quoted_end(s, i);
    return -1;
}
static int g4_unclosed_in_array(jarena *a, ostr s, ostr *out) {
    char *open = jarena_alloc(a, s.n + 1);
    size_t n = 0;
    for (size_t i = 0; i < s.n; i++) {
        const long end = g4_string_end(s, i);
        if (end != -1) { i = (size_t)end - 1; continue; }
        const char c = s.s[i];
        if (c == '{' || c == '[') open[n++] = c;
        else if (c == '}' || c == ']') {
            if (c == ']' && n >= 2 && open[n - 1] == '{' && open[n - 2] == '[') {
                osb b = {0};
                sb_put(&b, s.s, i); sb_putc(&b, '}'); sb_os(&b, os_from(s, i));
                *out = sb_take(a, &b);
                sb_free(&b);
                return 1;
            }
            if (!n) return 0;
            n--;
        }
    }
    return 0;
}
static ostr g4_missing_delim(jarena *a, ostr s) {
    if (os_count(s, OSL(G4_Q)) % 2 == 0) return s;
    size_t at = g4_trim_right_index(s);
    if (at > 0 && (s.s[at - 1] == '}' || s.s[at - 1] == ']')) at--;
    osb b = {0};
    sb_put(&b, s.s, at); sb_puts(&b, G4_Q); sb_os(&b, os_from(s, at));
    const ostr r = sb_take(a, &b);
    sb_free(&b);
    return r;
}
static ostr g4_missing_close(jarena *a, ostr s) {
    if (!os_has_prefix(os_trim_left_space(s), OSL("{"))) return s;
    const size_t end = g4_trim_right_index(s);
    if (end > 0 && s.s[end - 1] == '}') return s;
    osb b = {0};
    sb_put(&b, s.s, end); sb_putc(&b, '}'); sb_os(&b, os_from(s, end));
    const ostr r = sb_take(a, &b);
    sb_free(&b);
    return r;
}
static ostr g4_single_quoted(jarena *a, ostr s) {
    osb b = {0};
    sb_put(&b, "", 0);
    for (size_t i = 0; i < s.n;) {
        if (os_has_prefix(os_from(s, i), OSL(G4_Q))) {
            const long e = os_index(os_from(s, i + 5), OSL(G4_Q));
            if (e < 0) { sb_os(&b, os_from(s, i)); break; }
            const size_t end = i + 5 + (size_t)e + 5;
            sb_put(&b, s.s + i, end - i);
            i = end;
            continue;
        }
        if (s.s[i] == '"') {
            const long end = g4_json_quoted_end(s, i);
            if (end != -1) { sb_put(&b, s.s + i, (size_t)end - i); i = (size_t)end; continue; }
        }
        if (s.s[i] != ':') { sb_putc(&b, s.s[i++]); continue; }
        sb_putc(&b, s.s[i++]);
        const size_t se = g4_skip_space(s, i);
        sb_put(&b, s.s + i, se - i);
        i = se;
        if (i >= s.n || s.s[i] != '\'') continue;
        osb v = {0};
        sb_put(&v, "", 0);
        int esc = 0, ok = 0;
        size_t j = i + 1;
        for (; j < s.n; j++) {
            if (s.s[j] == '\'' && !esc) { ok = 1; break; }
            sb_putc(&v, s.s[j]);
            esc = s.s[j] == '\\' && !esc;
            if (s.s[j] != '\\') esc = 0;
        }
        if (!ok) { sb_free(&v); continue; }
        sb_puts(&b, G4_Q); sb_os(&b, sb_str(&v)); sb_puts(&b, G4_Q);
        sb_free(&v);
        i = j + 1;
        if (os_has_prefix(os_from(s, i), OSL(G4_Q))) i += 5;
    }
    const ostr r = sb_take(a, &b);
    sb_free(&b);
    return r;
}
static int g4_accepts_string(const oa_prop *p) {
    for (size_t i = 0; i < p->n_type; i++) if (p->type[i].n == 6 && !strncasecmp(p->type[i].s, "string", 6)) return 1;
    for (size_t i = 0; i < p->n_any_of; i++) if (g4_accepts_string(p->any_of[i])) return 1;
    return 0;
}
static int g4_find_value_start(ostr s, ostr key, size_t from, size_t *out) {
    for (size_t i = from; i < s.n; i++) {
        if (os_has_prefix(os_from(s, i), OSL(G4_Q))) {
            const long e = os_index(os_from(s, i + 5), OSL(G4_Q));
            if (e < 0) return 0;
            i += 5 + (size_t)e + 5 - 1;
            continue;
        }
        if (s.s[i] == '"') { const long end = g4_json_quoted_end(s, i); if (end != -1) { i = (size_t)end - 1; continue; } }
        if (s.s[i] != '{' && s.s[i] != ',') continue;
        const size_t ks = g4_skip_space(s, i + 1);
        if (!os_has_prefix(os_from(s, ks), key)) continue;
        const size_t colon = g4_skip_space(s, ks + key.n);
        if (colon < s.n && s.s[colon] == ':') { *out = colon + 1; return 1; }
    }
    return 0;
}
static size_t g4_raw_value_end(ostr s, size_t start, const oa_props *props) {
    for (size_t i = start; i < s.n; i++) {
        if (s.s[i] != ',') continue;
        const size_t ks = g4_skip_space(s, i + 1), ke = g4_bare_key_end(s, ks);
        if (ke == ks) continue;
        const size_t colon = g4_skip_space(s, ke);
        if (colon < s.n && s.s[colon] == ':' && oa_find_prop(props, (ostr){s.s + ks, ke - ks})) return i;
    }
    const size_t end = g4_trim_right_index(s);
    if (end > start && s.s[end - 1] == '}') return end - 1;
    return s.n;
}
static int g4_structured(ostr s, size_t pos) {
    if (pos >= s.n) return 0;
    if (os_has_prefix(os_from(s, pos), OSL(G4_Q))) return 1;
    const char c = s.s[pos];
    return c == '\'' || c == '"' || c == '{' || c == '[' || c == '-' || (c >= '0' && c <= '9') || c == 't' || c == 'f' || c == 'n';
}
static int g4_raw_terminal(jarena *a, ostr s, ostr name, const oa_tool *tools, int n_tools, ostr *out) {
    const oa_props *props = NULL;
    for (int i = 0; i < n_tools; i++) if (os_eq(tools[i].name, name)) { props = tools[i].props; break; }
    if (!props) return 0;
    for (size_t k = 0; k < props->n; k++) {
        if (!g4_accepts_string(props->v[k])) continue;
        for (size_t from = 0; from < s.n;) {
            size_t vs;
            if (!g4_find_value_start(s, props->k[k], from, &vs)) break;
            const size_t vc = g4_skip_space(s, vs);
            if (vc < s.n && g4_structured(s, vc)) { from = vs; continue; }
            const size_t ve = g4_raw_value_end(s, vs, props);
            osb b = {0};
            sb_put(&b, s.s, vs); sb_puts(&b, G4_Q); sb_put(&b, s.s + vs, ve - vs); sb_puts(&b, G4_Q); sb_os(&b, os_from(s, ve));
            *out = sb_take(a, &b);
            sb_free(&b);
            return 1;
        }
    }
    return 0;
}
static int g4_args(jarena *a, ostr js, ov **args) {
    char w[64];
    const ov *v = ov_parse(a, js.s, js.n, w, sizeof(w));
    if (!v || v->k != OV_MAP) return -1;
    *args = ov_ordered(a, v);
    return 0;
}
static int g4_call(jarena *a, ostr content, const oa_tool *tools, int n_tools, oa_call *out, char *why, size_t why_len) {
    if (!os_has_prefix(content, OSL("call:"))) { ag_say(why, why_len, "expected 'call:' prefix"); return -1; }
    content = os_from(content, 5);
    const long brace = os_index(content, OSL("{"));
    if (brace < 0) { ag_say(why, why_len, "expected '{' in tool call"); return -1; }
    memset(out, 0, sizeof(*out));
    out->name = os_dup(a, os_trim_space(os_to(content, (size_t)brace)));
    const ostr args = os_from(content, (size_t)brace);
    osb j = {0};
    g4_args_to_json(a, &j, args);
    const int ok = !g4_args(a, sb_str(&j), &out->args);
    sb_free(&j);
    if (ok) return 0;
    ostr cands[3];
    int allow[3], nc = 0;
    cands[nc] = args, allow[nc++] = 0;
    ostr x;
    if (g4_unclosed_in_array(a, args, &x)) cands[nc] = x, allow[nc++] = 0;
    if (g4_raw_terminal(a, args, out->name, tools, n_tools, &x)) cands[nc] = x, allow[nc++] = 1;
    ostr seen[3];
    int ns = 0;
    for (int c = 0; c < nc; c++) {
        ostr cand = g4_missing_delim(a, g4_single_quoted(a, cands[c]));
        if (allow[c] || !os_eq(cand, cands[c])) cand = g4_missing_close(a, cand);
        int dup = 0;
        for (int q = 0; q < ns; q++) if (os_eq(seen[q], cand)) dup = 1;
        if (dup) continue;
        seen[ns++] = cand;
    }
    for (int c = 0; c < ns; c++) {
        osb jj = {0};
        g4_args_to_json(a, &jj, seen[c]);
        const int good = !g4_args(a, sb_str(&jj), &out->args);
        sb_free(&jj);
        if (good) return 0;
    }
    ag_say(why, why_len, "invalid arguments in call to tool \"%.*s\": repair failed to produce valid JSON arguments", (int)out->name.n, out->name.s);
    return -1;
}
static int g4_eat(g4p *p, jarena *a, evs *e, int done) {
    ostr buf = sb_str(&p->buf);
    if (!buf.n) return 0;
    switch (p->state) {
        case G4_CONTENT: {
            long at = os_index(buf, OSL(G4_OPEN));
            if (at >= 0) {
                const ostr before = os_trim_right_space(os_to(buf, (size_t)at));
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                buf_set(&p->buf, os_from(buf, (size_t)at + 10));
                p->state = G4_THINKING;
                p->strip_name = 1;
                return 1;
            }
            at = os_index(buf, OSL(G4_CALL));
            if (at >= 0) {
                const ostr before = os_trim_right_space(os_to(buf, (size_t)at));
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                buf_set(&p->buf, os_from(buf, (size_t)at + 12));
                p->state = G4_TOOL;
                return 1;
            }
            if (!done) {
                const size_t o1 = os_overlap(buf, OSL(G4_OPEN)), o2 = os_overlap(buf, OSL(G4_CALL)), o = o1 > o2 ? o1 : o2;
                if (o > 0) {
                    const ostr before = os_to(buf, buf.n - o);
                    const size_t st = before.n - os_trailing_ws(before);
                    if (st) ev_add(a, e, EV_CONTENT, os_to(buf, st));
                    buf_set(&p->buf, os_from(buf, st));
                    return 0;
                }
            }
            ev_add(a, e, EV_CONTENT, buf);
            sb_reset(&p->buf);
            return 0;
        }
        case G4_THINKING: {
            if (p->strip_name) {
                if (os_has_prefix(buf, OSL("thought\n"))) {
                    buf_set(&p->buf, os_from(buf, 8));
                    buf = sb_str(&p->buf);
                    p->strip_name = 0;
                } else if (!done && (os_eqz(buf, "thought") || os_has_prefix(OSL("thought\n"), buf))) return 0;
                else p->strip_name = 0;
            }
            const long at = os_index(buf, OSL(G4_CLOSE));
            if (at >= 0) {
                const ostr thinking = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)at + 10)));
                p->state = G4_CONTENT;
                if (thinking.n) ev_add(a, e, EV_THINKING, thinking);
                return 1;
            }
            if (!done) {
                const size_t o = os_overlap(buf, OSL(G4_CLOSE));
                if (o > 0) {
                    const ostr before = os_to(buf, buf.n - o);
                    const size_t st = before.n - os_trailing_ws(before);
                    if (st) ev_add(a, e, EV_THINKING, os_to(buf, st));
                    buf_set(&p->buf, os_from(buf, st));
                    return 0;
                }
                const size_t st = buf.n - os_trailing_ws(buf);
                if (st) ev_add(a, e, EV_THINKING, os_to(buf, st));
                buf_set(&p->buf, os_from(buf, st));
            } else {
                ev_add(a, e, EV_THINKING, buf);
                sb_reset(&p->buf);
            }
            return 0;
        }
        case G4_TOOL: {
            const long at = os_index(buf, OSL(G4_CALL_END));
            if (at >= 0) {
                ev_add(a, e, EV_CALL, os_to(buf, (size_t)at));
                buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)at + 12)));
                p->state = G4_NOISE;
                return 1;
            }
            if (done && buf.n) {
                ev_add(a, e, EV_CALL, buf);
                sb_reset(&p->buf);
                p->state = G4_CONTENT;
            }
            return 0;
        }
        default: {
            ostr b = os_trim_left_space(buf);
            for (;;) {
                if (os_has_prefix(b, OSL(G4_CALL_END))) b = os_trim_left_space(os_from(b, 12));
                else if (os_has_prefix(b, OSL(G4_RESP))) b = os_trim_left_space(os_from(b, 16));
                else break;
            }
            buf_set(&p->buf, b);
            b = sb_str(&p->buf);
            if (!b.n) return 0;
            if (os_has_prefix(OSL(G4_CALL_END), b) || os_has_prefix(OSL(G4_RESP), b)) {
                if (done) { sb_reset(&p->buf); p->state = G4_CONTENT; }
                return 0;
            }
            p->state = G4_CONTENT;
            return 1;
        }
    }
}
static int g4_add(g4p *p, jarena *a, ostr s, int done, acc_t *r, char *why, size_t why_len) {
    sb_os(&p->buf, s);
    evs e = {0};
    while (g4_eat(p, a, &e, done)) {}
    acc_t tmp = {0};
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CALL) {
            oa_call c;
            if (g4_call(a, e.e[i].s, p->tools, p->n_tools, &c, why, why_len)) return -1;
            add_call(a, &tmp, &c);
        } else if (e.e[i].k == EV_THINKING) { if (p->enabled) sb_os(&r->thinking, e.e[i].s); }
        else sb_os(&r->content, e.e[i].s);
    }
    for (int i = 0; i < tmp.n_calls; i++) { tmp.calls[i].index = p->call_index++; add_call(a, r, &tmp.calls[i]); }
    return 0;
}

enum { L2_LOOKING, L2_THINKING, L2_CONTENT, L2_TOOLS };
typedef struct {
    int state, support, trim_thinking, trim_content, has_tools, call_index;
    int watching;
    int clean;
    osb buf;
    ostr *names;
    int n_names;
} l2p;
static int byte_space(unsigned char b) { return os_is_space(b); }
static long l2_matching_paren(ostr s, size_t open) {
    int depth = 1;
    size_t i = open + 1;
    while (i < s.n && depth > 0) {
        const char c = s.s[i];
        if (c == '(') depth++;
        else if (c == ')') { if (--depth == 0) return (long)i; }
        else if (c == '\'' || c == '"') {
            const char q = c;
            i++;
            while (i < s.n && s.s[i] != q) { if (s.s[i] == '\\' && i + 1 < s.n) i++; i++; }
        }
        i++;
    }
    return -1;
}
static int l2_python_to_json(osb *out, ostr s) {
    int in = 0, esc = 0;
    char q = 0;
    for (size_t i = 0; i < s.n; i++) {
        const char c = s.s[i];
        if (in) {
            if (esc) { sb_putc(out, c); esc = 0; continue; }
            if (c == '\\') { sb_putc(out, c); esc = 1; continue; }
            if (c == q) { sb_putc(out, '"'); in = 0; continue; }
            if (q == '\'' && c == '"') { sb_puts(out, "\\\""); continue; }
            sb_putc(out, c);
            continue;
        }
        if (c == '\'' || c == '"') { in = 1, q = c, esc = 0; sb_putc(out, '"'); continue; }
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_') {
            size_t j = i + 1;
            while (j < s.n && ((s.s[j] >= 'A' && s.s[j] <= 'Z') || (s.s[j] >= 'a' && s.s[j] <= 'z') || s.s[j] == '_' || (s.s[j] >= '0' && s.s[j] <= '9'))) j++;
            const ostr id = {s.s + i, j - i};
            if (os_eqz(id, "True")) sb_puts(out, "true");
            else if (os_eqz(id, "False")) sb_puts(out, "false");
            else if (os_eqz(id, "None")) sb_puts(out, "null");
            else sb_os(out, id);
            i = j - 1;
            continue;
        }
        sb_putc(out, c);
    }
    return in ? -1 : 0;
}
static ov *l2_literal(jarena *a, ostr t) {
    if (!t.n) return ov_str(a, t);
    if (os_eqz(t, "true") || os_eqz(t, "True")) return ov_bool(a, 1);
    if (os_eqz(t, "false") || os_eqz(t, "False")) return ov_bool(a, 0);
    if (os_eqz(t, "null") || os_eqz(t, "None")) return ov_new(a, OV_NIL);
    long long iv;
    if (parse_int(t, &iv)) return ov_int(a, iv);
    double f;
    if (parse_float(t, &f)) return ov_f64(a, f);
    if (os_has_prefix(t, OSL("[")) || os_has_prefix(t, OSL("{"))) {
        char w[64];
        const ov *v = ov_parse(a, t.s, t.n, w, sizeof(w));
        if (v) return ov_any(a, v, 0);
        osb j = {0};
        sb_put(&j, "", 0);
        if (!l2_python_to_json(&j, t)) {
            v = ov_parse(a, j.s, j.n, w, sizeof(w));
            sb_free(&j);
            if (v) return ov_any(a, v, 0);
        } else sb_free(&j);
    }
    return ov_str(a, t);
}
static int l2_arg_value(jarena *a, ostr s, size_t i, ov **out, size_t *next) {
    if (i >= s.n) return -1;
    if (s.s[i] == '\'' || s.s[i] == '"') {
        const char q = s.s[i++];
        const size_t st = i;
        while (i < s.n) {
            if (s.s[i] == '\\' && i + 1 < s.n) { i += 2; continue; }
            if (s.s[i] == q) { *out = ov_str(a, (ostr){s.s + st, i - st}); *next = i + 1; return 0; }
            i++;
        }
        return -1;
    }
    const size_t st = i;
    int dp = 0, ds = 0, dc = 0, in = 0, esc = 0;
    char q = 0;
    for (; i < s.n; i++) {
        const char c = s.s[i];
        if (in) {
            if (esc) esc = 0;
            else if (c == '\\') esc = 1;
            else if (c == q) in = 0;
            continue;
        }
        switch (c) {
            case '\'': case '"': in = 1, q = c; break;
            case '(': dp++; break;
            case ')': if (dp > 0) dp--; break;
            case '[': ds++; break;
            case ']': if (ds > 0) ds--; break;
            case '{': dc++; break;
            case '}': if (dc > 0) dc--; break;
            case ',':
                if (!dp && !ds && !dc) { *out = l2_literal(a, os_trim_space((ostr){s.s + st, i - st})); *next = i; return 0; }
                break;
        }
    }
    *out = l2_literal(a, os_trim_space((ostr){s.s + st, i - st}));
    *next = i;
    return 0;
}
static int l2_args(jarena *a, ostr s, ov *args) {
    size_t i = 0;
    while (i < s.n) {
        while (i < s.n && (s.s[i] == ',' || byte_space((unsigned char)s.s[i]))) i++;
        if (i >= s.n) break;
        const size_t ks = i;
        while (i < s.n && s.s[i] != '=' && s.s[i] != ',') i++;
        if (i >= s.n || s.s[i] != '=') return -1;
        const ostr key = os_trim_space((ostr){s.s + ks, i - ks});
        if (!key.n) return -1;
        i++;
        while (i < s.n && byte_space((unsigned char)s.s[i])) i++;
        if (i >= s.n) return -1;
        ov *v;
        size_t nx;
        if (l2_arg_value(a, s, i, &v, &nx)) return -1;
        ov_set(a, args, key, v);
        i = nx;
        if (i < s.n && s.s[i] == ',') i++;
    }
    return 0;
}
static int l2_calls(jarena *a, ostr content, acc_t *out) {
    content = os_trim_space(content);
    content = os_trim_space(os_trim_prefix(content, OSL("<|tool_call_start|>")));
    content = os_trim_space(os_trim_suffix(content, OSL("<|tool_call_end|>")));
    content = os_trim_space(content);
    if (os_has_prefix(content, OSL("[")) && os_has_suffix(content, OSL("]")) && content.n >= 2) content = (ostr){content.s + 1, content.n - 2};
    acc_t r = {0};
    while (content.n) {
        content = os_trim_space(content);
        if (!content.n) break;
        if (os_has_prefix(content, OSL(","))) { content = os_trim_space(os_from(content, 1)); if (!content.n) break; }
        const long pi = os_index(content, OSL("("));
        if (pi < 0) return -1;
        const ostr name = os_trim_space(os_to(content, (size_t)pi));
        if (!name.n) return -1;
        const long ci = l2_matching_paren(content, (size_t)pi);
        if (ci < 0) return -1;
        const ostr args = {content.s + pi + 1, (size_t)(ci - pi - 1)};
        oa_call c;
        memset(&c, 0, sizeof(c));
        c.name = os_dup(a, name);
        c.args = ov_new(a, OV_MAP);
        c.args->ordered = 1;
        if (args.n && l2_args(a, args, c.args)) return -1;
        add_call(a, &r, &c);
        content = os_from(content, (size_t)ci + 1);
    }
    if (!r.n_calls) return -1;
    for (int i = 0; i < r.n_calls; i++) add_call(a, out, &r.calls[i]);
    return 0;
}
static int l2_eat(l2p *p, jarena *a, evs *e, acc_t *calls) {
    ostr buf = sb_str(&p->buf);
    if (!buf.n) return 0;
    switch (p->state) {
        case L2_LOOKING: {
            const ostr t = os_trim_left_space(buf);
            if (os_has_prefix(t, OSL("<think>"))) { buf_set(&p->buf, os_from(t, 7)); p->state = L2_THINKING; p->trim_thinking = 1; return 1; }
            if (!t.n || os_has_prefix(OSL("<think>"), t)) return 0;
            buf_set(&p->buf, t);
            p->state = L2_CONTENT;
            return 1;
        }
        case L2_THINKING: {
            if (os_has_prefix(buf, OSL("<think>"))) { buf_set(&p->buf, os_from(buf, 7)); buf = sb_str(&p->buf); p->trim_thinking = 1; }
            if (p->trim_thinking) {
                const ostr t = os_trim_left_space(buf);
                if (t.n != buf.n) { buf_set(&p->buf, t); buf = sb_str(&p->buf); }
                if (buf.n) p->trim_thinking = 0;
            }
            const long at = os_index(buf, OSL("</think>"));
            if (at >= 0) {
                const ostr th = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                const ostr rest = os_dup(a, os_trim_left_space(os_from(buf, (size_t)at + 8)));
                buf_set(&p->buf, rest);
                p->state = L2_CONTENT;
                p->trim_thinking = 0;
                p->trim_content = rest.n == 0;
                if (th.n) ev_add(a, e, EV_THINKING, th);
                return 1;
            }
            const size_t o = os_overlap(buf, OSL("</think>"));
            const ostr before = os_to(buf, buf.n - o);
            const size_t st = before.n - os_trailing_ws(before);
            if (st) ev_add(a, e, EV_THINKING, os_to(buf, st));
            buf_set(&p->buf, os_from(buf, st));
            return 0;
        }
        case L2_CONTENT: {
            if (p->clean && (os_index(buf, OSL("<think>")) >= 0 || os_index(buf, OSL("</think>")) >= 0)) {
                osb o = {0};
                sb_put(&o, "", 0);
                for (size_t i = 0; i < buf.n;) {
                    const ostr at = os_from(buf, i);
                    if (os_has_prefix(at, OSL("</think>"))) { i += 8; continue; }
                    if (os_has_prefix(at, OSL("<think>"))) { i += 7; continue; }
                    sb_put(&o, buf.s + i, 1), i++;
                }
                buf_set(&p->buf, sb_str(&o));
                sb_free(&o);
                buf = sb_str(&p->buf);
            }
            if (p->trim_content) {
                const ostr t = os_trim_left_space(buf);
                if (t.n != buf.n) { buf_set(&p->buf, t); buf = sb_str(&p->buf); }
                if (buf.n) p->trim_content = 0;
            }
            const long at = os_index(buf, OSL("<|tool_call_start|>"));
            if (at >= 0) {
                const ostr before = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                buf_set(&p->buf, os_from(buf, (size_t)at + 19));
                p->state = L2_TOOLS;
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                return 1;
            }
            if (buf.n) ev_add(a, e, EV_CONTENT, buf);
            sb_reset(&p->buf);
            return 0;
        }
        default: {
            const long at = os_index(buf, OSL("<|tool_call_end|>"));
            if (at < 0) return 0;
            acc_t got = {0};
            if (l2_calls(a, os_to(buf, (size_t)at), &got)) return 0;
            ostr rest = os_from(buf, (size_t)at + 17);
            if (os_has_prefix(rest, OSL("<|tool_call_start|>"))) rest = os_from(rest, 19);
            else { rest = os_trim_left_space(rest); p->state = L2_CONTENT; }
            buf_set(&p->buf, rest);
            for (int i = 0; i < got.n_calls; i++) add_call(a, calls, &got.calls[i]);
            ev_add(a, e, EV_CALL, (ostr){"", 0});
            return 1;
        }
    }
}
static int l2_add(l2p *p, jarena *a, ostr s, int done, acc_t *r) {
    sb_os(&p->buf, s);
    if (done && p->state == L2_LOOKING) {
        const ostr t = os_trim_left_space(sb_str(&p->buf));
        if (!os_has_prefix(t, OSL("<think>"))) { buf_set(&p->buf, t); p->state = L2_CONTENT; }
    }
    evs e = {0};
    acc_t calls = {0};
    while (l2_eat(p, a, &e, &calls)) {}
    osb content = {0};
    sb_put(&content, "", 0);
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else if (e.e[i].k == EV_CONTENT) sb_os(&content, e.e[i].s);
    }
    if (done && !calls.n_calls && p->has_tools) {
        acc_t fb = {0};
        if (!l2_calls(a, os_trim_space(sb_str(&content)), &fb) && fb.n_calls) {
            int ok = 1;
            for (int i = 0; p->n_names && i < fb.n_calls; i++) {
                int found = 0;
                for (int k = 0; k < p->n_names; k++) if (os_eq(p->names[k], fb.calls[i].name)) found = 1;
                if (!found) ok = 0;
            }
            if (ok) { sb_reset(&content); for (int i = 0; i < fb.n_calls; i++) add_call(a, &calls, &fb.calls[i]); }
        }
    }
    sb_os(&r->content, sb_str(&content));
    sb_free(&content);
    for (int i = 0; i < calls.n_calls; i++) { calls.calls[i].index = p->call_index++; add_call(a, r, &calls.calls[i]); }
    return 0;
}

enum { MI_CONTENT, MI_THINKING, MI_NAME, MI_ARGS };
typedef struct { int state, support, call_index; osb buf; ostr pending; const oa_tool *tools; int n_tools; } mip;
static long mi_json_end(ostr s) {
    int depth = 0, in = 0, esc = 0;
    for (size_t i = 0; i < s.n; i++) {
        const char c = s.s[i];
        if (in) { if (esc) esc = 0; else if (c == '\\') esc = 1; else if (c == '"') in = 0; continue; }
        if (c == '"') in = 1;
        else if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') { if (--depth == 0) return (long)i; }
    }
    return -1;
}
typedef struct { ostr name, args; } mi_call;
static int mi_eat(mip *p, jarena *a, evs *e, mi_call *calls, int *nc, int cap) {
    const ostr buf = sb_str(&p->buf);
    switch (p->state) {
        case MI_CONTENT: {
            long at = os_index(buf, OSL("[TOOL_CALLS]"));
            if (at >= 0) {
                const ostr before = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                buf_set(&p->buf, os_from(buf, (size_t)at + 12));
                p->state = MI_NAME;
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                return 1;
            }
            at = os_index(buf, OSL("[THINK]"));
            if (at >= 0) {
                const ostr before = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                buf_set(&p->buf, os_from(buf, (size_t)at + 7));
                p->state = MI_THINKING;
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                return 1;
            }
            const size_t o1 = os_overlap(buf, OSL("[TOOL_CALLS]")), o2 = os_overlap(buf, OSL("[THINK]")), o = o1 > o2 ? o1 : o2;
            const ostr before = os_to(buf, buf.n - o);
            const size_t st = o ? before.n - os_trailing_ws(before) : buf.n - os_trailing_ws(buf);
            if (st) ev_add(a, e, EV_CONTENT, os_to(buf, st));
            buf_set(&p->buf, os_from(buf, st));
            return 0;
        }
        case MI_THINKING: {
            const long at = os_index(buf, OSL("[/THINK]"));
            if (at >= 0) {
                const ostr th = os_dup(a, os_to(buf, (size_t)at));
                buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)at + 8)));
                if (th.n) ev_add(a, e, EV_THINKING, th);
                p->state = MI_CONTENT;
                return 1;
            }
            const size_t o = os_overlap(buf, OSL("[/THINK]"));
            if (buf.n - o) ev_add(a, e, EV_THINKING, os_to(buf, buf.n - o));
            buf_set(&p->buf, os_from(buf, buf.n - o));
            return 0;
        }
        case MI_NAME: {
            const long at = os_index(buf, OSL("[ARGS]"));
            if (at < 0) return 0;
            p->pending = os_dup(a, os_to(buf, (size_t)at));
            buf_set(&p->buf, os_from(buf, (size_t)at + 6));
            p->state = MI_ARGS;
            return 1;
        }
        default: {
            const long end = mi_json_end(buf);
            if (end < 0) return 0;
            if (*nc < cap) { calls[*nc].name = p->pending; calls[*nc].args = os_dup(a, os_to(buf, (size_t)end + 1)); (*nc)++; }
            ev_add(a, e, EV_CALL, (ostr){"", 0});
            p->pending = (ostr){"", 0};
            buf_set(&p->buf, os_from(buf, (size_t)end + 1));
            p->state = MI_CONTENT;
            return 1;
        }
    }
}
static int mi_add(mip *p, jarena *a, ostr s, acc_t *r, char *why, size_t why_len) {
    sb_os(&p->buf, s);
    evs e = {0};
    mi_call calls[64];
    int nc = 0;
    while (mi_eat(p, a, &e, calls, &nc, 64)) {}
    acc_t got = {0};
    int ci = 0;
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CONTENT) sb_os(&r->content, e.e[i].s);
        else if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else if (ci < nc) {
            const mi_call *mc = &calls[ci++];
            const oa_tool *t = NULL;
            for (int k = 0; k < p->n_tools && !t; k++) if (os_eq(p->tools[k].name, mc->name)) t = &p->tools[k];
            if (!t) { ag_say(why, why_len, "tool '%.*s' not found", (int)mc->name.n, mc->name.s); return -1; }
            oa_call c;
            memset(&c, 0, sizeof(c));
            c.name = t->name;
            if (g4_args(a, mc->args, &c.args)) { ag_say(why, why_len, "invalid tool call arguments"); return -1; }
            add_call(a, &got, &c);
        }
    }
    for (int i = 0; i < got.n_calls; i++) { got.calls[i].index = p->call_index++; add_call(a, r, &got.calls[i]); }
    return 0;
}

static int json_call(jarena *a, ostr raw, int vl, oa_call *out, char *why, size_t why_len) {
    char w[160];
    const ov *v = ov_parse(a, raw.s, raw.n, w, sizeof(w));
    memset(out, 0, sizeof(*out));
    if (!v) { ag_say(why, why_len, vl ? "%s" : "failed to parse JSON: %s", w); return -1; }
    if (v->k != OV_MAP && v->k != OV_NIL) { ag_say(why, why_len, vl ? "json: cannot unmarshal into Go value of type api.ToolCallFunction" : "failed to parse JSON: json: cannot unmarshal into a call"); return -1; }
    for (size_t i = 0; v->k == OV_MAP && i < v->na; i++) {
        const ostr k = v->key[i];
        const ov *x = v->a[i];
        const int is_name = k.n == 4 && !strncasecmp(k.s, "name", 4), is_args = k.n == 9 && !strncasecmp(k.s, "arguments", 9);
        const int is_index = vl && k.n == 5 && !strncasecmp(k.s, "index", 5);
        if (is_name) {
            if (x->k == OV_STR) out->name = x->s;
            else if (x->k != OV_NIL) { ag_say(why, why_len, "json: cannot unmarshal into Go struct field of type string"); return -1; }
        } else if (is_args) {
            if (x->k == OV_MAP) out->args = ov_ordered(a, x);
            else if (x->k == OV_NIL) out->args = ov_new(a, OV_NIL);
            else { ag_say(why, why_len, "invalid tool call arguments"); return -1; }
        } else if (is_index) {
            if (x->k == OV_NUM && (os_contains(x->s, OSL(".")) || os_contains(x->s, OSL("e")) || os_contains(x->s, OSL("E")))) {
                ag_say(why, why_len, "json: cannot unmarshal number %.*s into Go struct field of type int", (int)x->s.n, x->s.s);
                return -1;
            }
            if (x->k != OV_NUM && x->k != OV_NIL) { ag_say(why, why_len, "json: cannot unmarshal into Go struct field of type int"); return -1; }
        }
    }
    if (!vl && !out->name.n) { ag_say(why, why_len, "empty function name"); return -1; }
    return 0;
}
enum { Q3_LOOKING, Q3_THINK_WS, Q3_THINKING, Q3_THINK_DONE_WS, Q3_CONTENT, Q3_TOOL_WS, Q3_TOOL };
typedef struct { int state, support, def, maybe_open, call_index; osb buf; } q3p;
static int q3_eat_ws(osb *b, int *state, int next) {
    const ostr t = os_trim_left_space(sb_str(b));
    if (!t.n) { sb_reset(b); return 0; }
    buf_set(b, t);
    *state = next;
    return 1;
}
static int q3_tail(jarena *a, osb *b, evs *e, int kind, ostr acc, size_t o) {
    const ostr before = os_to(acc, acc.n - o);
    const size_t st = before.n - os_trailing_ws(before);
    const ostr un = os_dup(a, os_to(acc, st));
    buf_set(b, os_from(acc, st));
    if (un.n) ev_add(a, e, kind, un);
    return 0;
}
static int q3_eat(q3p *p, jarena *a, evs *e) {
    const ostr acc = sb_str(&p->buf);
    switch (p->state) {
        case Q3_LOOKING: {
            const ostr t = os_trim_left_space(acc);
            if (os_has_prefix(t, OSL("<think>"))) {
                const ostr after = os_trim_left_space(os_from(t, 7));
                p->state = after.n ? Q3_THINKING : Q3_THINK_WS;
                buf_set(&p->buf, after);
                return 1;
            }
            if (os_has_prefix(OSL("<think>"), t) || !t.n) return 0;
            p->state = Q3_CONTENT;
            return 1;
        }
        case Q3_THINK_WS: return q3_eat_ws(&p->buf, &p->state, Q3_THINKING);
        case Q3_THINKING: {
            if (p->maybe_open) {
                const ostr t = os_trim_left_space(acc);
                if (os_has_prefix(t, OSL("<think>"))) {
                    const ostr after = os_trim_left_space(os_from(t, 7));
                    buf_set(&p->buf, after);
                    if (!after.n) return 0;
                    p->maybe_open = 0;
                    return 1;
                }
                if (os_has_prefix(OSL("<think>"), t)) return 0;
                p->maybe_open = 0;
            }
            const long ci = os_index(acc, OSL("</think>")), ti = os_index(acc, OSL("<tool_call>"));
            if (ti >= 0 && (ci < 0 || ti < ci)) {
                ostr before, after;
                split_at(a, &p->buf, OSL("<tool_call>"), 1, &before, &after);
                if (before.n) ev_add(a, e, EV_THINKING, before);
                p->state = after.n ? Q3_TOOL : Q3_TOOL_WS;
                return 1;
            }
            if (ci >= 0) {
                ostr th, rest;
                split_at(a, &p->buf, OSL("</think>"), 1, &th, &rest);
                if (th.n) ev_add(a, e, EV_THINKING, th);
                p->state = rest.n ? Q3_CONTENT : Q3_THINK_DONE_WS;
                return 1;
            }
            const size_t o1 = os_overlap(acc, OSL("</think>")), o2 = os_overlap(acc, OSL("<tool_call>"));
            return q3_tail(a, &p->buf, e, EV_THINKING, acc, o1 > o2 ? o1 : o2);
        }
        case Q3_THINK_DONE_WS: return q3_eat_ws(&p->buf, &p->state, Q3_CONTENT);
        case Q3_CONTENT: {
            if (os_contains(acc, OSL("<tool_call>"))) {
                ostr before, after;
                split_at(a, &p->buf, OSL("<tool_call>"), 1, &before, &after);
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                p->state = after.n ? Q3_TOOL : Q3_TOOL_WS;
                return 1;
            }
            return q3_tail(a, &p->buf, e, EV_CONTENT, acc, os_overlap(acc, OSL("<tool_call>")));
        }
        case Q3_TOOL_WS: return q3_eat_ws(&p->buf, &p->state, Q3_TOOL);
        default: {
            if (!os_contains(acc, OSL("</tool_call>"))) return 0;
            ostr call, rest;
            split_at(a, &p->buf, OSL("</tool_call>"), 1, &call, &rest);
            ev_add(a, e, EV_CALL, call);
            p->state = Q3_CONTENT;
            return 1;
        }
    }
}
static int q3_add(q3p *p, jarena *a, ostr s, acc_t *r, char *why, size_t why_len) {
    sb_os(&p->buf, s);
    evs e = {0};
    while (q3_eat(p, a, &e)) {}
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CALL) {
            oa_call c;
            if (json_call(a, e.e[i].s, 0, &c, why, why_len)) return -1;
            c.index = p->call_index++;
            add_call(a, r, &c);
        } else if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else sb_os(&r->content, e.e[i].s);
    }
    return 0;
}
enum { VL_THINKING, VL_CONTENT, VL_TOOL, VL_THINK_DONE_WS, VL_CALL_DONE_WS };
typedef struct { int state, support, call_index; osb buf; } vlp;
static void vl_split(jarena *a, osb *b, ostr tag, ostr *before) {
    ostr after;
    split_at(a, b, tag, 0, before, &after);
}
static int vl_eat(vlp *p, jarena *a, evs *e) {
    const ostr acc = sb_str(&p->buf);
    switch (p->state) {
        case VL_CONTENT: {
            if (os_contains(acc, OSL("<tool_call>"))) {
                ostr before;
                vl_split(a, &p->buf, OSL("<tool_call>"), &before);
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                p->state = VL_TOOL;
                return 1;
            }
            return q3_tail(a, &p->buf, e, EV_CONTENT, acc, os_overlap(acc, OSL("<tool_call>")));
        }
        case VL_TOOL: {
            const long at = os_index(acc, OSL("</tool_call>"));
            if (at < 0) return 0;
            ev_add(a, e, EV_CALL, os_to(acc, (size_t)at));
            buf_set(&p->buf, os_from(acc, (size_t)at + 12));
            p->state = VL_CALL_DONE_WS;
            return 1;
        }
        case VL_THINKING: {
            const long ci = os_index(acc, OSL("</think>")), ti = os_index(acc, OSL("<tool_call>"));
            if (ti >= 0 && (ci < 0 || ti < ci)) {
                ostr before;
                vl_split(a, &p->buf, OSL("<tool_call>"), &before);
                if (before.n) ev_add(a, e, EV_THINKING, before);
                p->state = VL_TOOL;
                return 1;
            }
            if (ci >= 0) {
                ostr th, rest;
                split_at(a, &p->buf, OSL("</think>"), 1, &th, &rest);
                if (th.n) ev_add(a, e, EV_THINKING, th);
                p->state = rest.n ? VL_CONTENT : VL_THINK_DONE_WS;
                return 1;
            }
            const size_t o1 = os_overlap(acc, OSL("</think>")), o2 = os_overlap(acc, OSL("<tool_call>"));
            return q3_tail(a, &p->buf, e, EV_THINKING, acc, o1 > o2 ? o1 : o2);
        }
        case VL_THINK_DONE_WS: return q3_eat_ws(&p->buf, &p->state, VL_CONTENT);
        default: return q3_eat_ws(&p->buf, &p->state, VL_CONTENT);
    }
}
static int vl_add(vlp *p, jarena *a, ostr s, acc_t *r, char *why, size_t why_len) {
    sb_os(&p->buf, s);
    evs e = {0};
    while (vl_eat(p, a, &e)) {}
    acc_t got = {0};
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CALL) {
            oa_call c;
            if (json_call(a, e.e[i].s, 1, &c, why, why_len)) return -1;
            add_call(a, &got, &c);
        } else if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else sb_os(&r->content, e.e[i].s);
    }
    for (int i = 0; i < got.n_calls; i++) { got.calls[i].index = p->call_index++; add_call(a, r, &got.calls[i]); }
    return 0;
}

typedef struct { int calls, call_index; osb buf; } fgp;
static ov *fg_number(jarena *a, ostr s) {
    size_t i = 0;
    while (i < s.n && (s.s[i] == ' ' || s.s[i] == '\t' || s.s[i] == '\r')) i++;
    if (i < s.n && s.s[i] == '\n') return NULL;
    {
        size_t j = i;
        if (j < s.n && (s.s[j] == '+' || s.s[j] == '-')) j++;
        const size_t d0 = j;
        while (j < s.n && s.s[j] >= '0' && s.s[j] <= '9') j++;
        long long v;
        if (j > d0 && parse_int((ostr){s.s + i, j - i}, &v)) {
            char t[32];
            snprintf(t, sizeof(t), "%lld", v);
            if (os_eqz(s, t)) return ov_int(a, v);
        }
    }
    size_t j = i;
    if (j + 3 <= s.n && (s.s[j] == 'n' || s.s[j] == 'N') && (s.s[j + 1] == 'a' || s.s[j + 1] == 'A') && (s.s[j + 2] == 'n' || s.s[j + 2] == 'N'))
        return ov_f64(a, NAN);
    if (j < s.n && (s.s[j] == '+' || s.s[j] == '-')) j++;
    if (j + 3 <= s.n && (s.s[j] == 'i' || s.s[j] == 'I') && (s.s[j + 1] == 'n' || s.s[j + 1] == 'N') && (s.s[j + 2] == 'f' || s.s[j + 2] == 'F'))
        return ov_f64(a, s.s[i] == '-' ? -INFINITY : INFINITY);
    while (j < s.n && ((s.s[j] >= '0' && s.s[j] <= '9') || s.s[j] == '_')) j++;
    if (j < s.n && s.s[j] == '.') { j++; while (j < s.n && ((s.s[j] >= '0' && s.s[j] <= '9') || s.s[j] == '_')) j++; }
    if (j < s.n && (s.s[j] == 'e' || s.s[j] == 'E')) {
        j++;
        if (j < s.n && (s.s[j] == '+' || s.s[j] == '-')) j++;
        while (j < s.n && ((s.s[j] >= '0' && s.s[j] <= '9') || s.s[j] == '_')) j++;
    }
    double f;
    if (!parse_float((ostr){s.s + i, j - i}, &f)) return NULL;
    return ov_f64(a, f);
}
static int fg_split(jarena *a, ostr s, ostr **parts, int *np) {
    osb cur = {0};
    sb_put(&cur, "", 0);
    int n = 0, cap = 8, depth = 0, esc = 0;
    ostr *p = jarena_alloc(a, sizeof(*p) * (size_t)cap);
    for (size_t i = 0; i < s.n; i++) {
        const char c = s.s[i];
        if (i + 8 <= s.n && !memcmp(s.s + i, "<escape>", 8)) { esc = !esc; sb_puts(&cur, "<escape>"); i += 7; continue; }
        if (!esc) {
            if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') depth--;
            else if (c == ',' && depth == 0) {
                if (cur.n) {
                    if (n == cap) { cap *= 2; ostr *q = jarena_alloc(a, sizeof(*q) * (size_t)cap); memcpy(q, p, sizeof(*q) * (size_t)n); p = q; }
                    p[n++] = sb_take(a, &cur);
                    sb_reset(&cur);
                }
                continue;
            }
        }
        sb_putc(&cur, c);
    }
    if (cur.n) {
        if (n == cap) { cap *= 2; ostr *q = jarena_alloc(a, sizeof(*q) * (size_t)cap); memcpy(q, p, sizeof(*q) * (size_t)n); p = q; }
        p[n++] = sb_take(a, &cur);
    }
    sb_free(&cur);
    *parts = p, *np = n;
    return 0;
}
static ov *fg_value(jarena *a, ostr v, int *bad) {
    if (os_has_prefix(v, OSL("<escape>")) && os_has_suffix(v, OSL("<escape>"))) {
        if (v.n < 16) { *bad = 1; return ov_new(a, OV_NIL); }
        return ov_str(a, (ostr){v.s + 8, v.n - 16});
    }
    if (os_eqz(v, "true")) return ov_bool(a, 1);
    if (os_eqz(v, "false")) return ov_bool(a, 0);
    ov *num = fg_number(a, v);
    if (num) return num;
    if (v.n >= 2 && v.s[0] == '[' && v.s[v.n - 1] == ']') {
        ostr *parts;
        int np;
        fg_split(a, (ostr){v.s + 1, v.n - 2}, &parts, &np);
        if (!np) return ov_new(a, OV_NIL);
        ov *l = ov_new(a, OV_LIST);
        for (int i = 0; i < np; i++) ov_push(a, l, fg_value(a, parts[i], bad));
        return l;
    }
    if (v.n >= 2 && v.s[0] == '{' && v.s[v.n - 1] == '}') {
        ostr *parts;
        int np;
        fg_split(a, (ostr){v.s + 1, v.n - 2}, &parts, &np);
        ov *m = ov_new(a, OV_MAP);
        for (int i = 0; i < np; i++) {
            const long c = os_index(parts[i], OSL(":"));
            if (c < 0) continue;
            ov_set(a, m, os_to(parts[i], (size_t)c), fg_value(a, os_from(parts[i], (size_t)c + 1), bad));
        }
        m->ordered = 0;
        return m;
    }
    return ov_str(a, v);
}
static int fg_call(jarena *a, ostr content, oa_call *out) {
    memset(out, 0, sizeof(*out));
    for (size_t i = 0; i + 5 <= content.n; i++) {
        if (memcmp(content.s + i, "call:", 5)) continue;
        size_t k = i + 5;
        while (k < content.n && content.s[k] != '{') k++;
        if (k == i + 5 || k >= content.n) continue;
        size_t le = k + 1;
        while (le < content.n && content.s[le] != '\n') le++;
        long last = -1;
        for (size_t q = k + 1; q < le; q++) if (content.s[q] == '}') last = (long)q;
        if (last < 0) continue;
        out->name = os_dup(a, (ostr){content.s + i + 5, k - i - 5});
        out->args = ov_new(a, OV_MAP);
        out->args->ordered = 1;
        const ostr args = {content.s + k + 1, (size_t)last - k - 1};
        if (!args.n) return 0;
        ostr *parts;
        int np, bad = 0;
        fg_split(a, args, &parts, &np);
        for (int p = 0; p < np; p++) {
            const long c = os_index(parts[p], OSL(":"));
            if (c < 0) continue;
            ov_set(a, out->args, os_to(parts[p], (size_t)c), fg_value(a, os_from(parts[p], (size_t)c + 1), &bad));
        }
        return bad ? -1 : 0;
    }
    return 0;
}
static int fg_eat(fgp *p, jarena *a, evs *e) {
    const ostr buf = sb_str(&p->buf);
    if (!buf.n) return 0;
    if (!p->calls) {
        const long at = os_index(buf, OSL("<start_function_call>"));
        if (at >= 0) {
            const ostr before = os_dup(a, os_to(buf, (size_t)at));
            buf_set(&p->buf, os_from(buf, (size_t)at + 21));
            p->calls = 1;
            if (before.n) ev_add(a, e, EV_CONTENT, before);
            return 1;
        }
        const size_t o = os_overlap(buf, OSL("<start_function_call>"));
        if (buf.n - o) ev_add(a, e, EV_CONTENT, os_to(buf, buf.n - o));
        buf_set(&p->buf, os_from(buf, buf.n - o));
        return 0;
    }
    const long at = os_index(buf, OSL("<end_function_call>"));
    if (at < 0) return 0;
    ev_add(a, e, EV_CALL, os_to(buf, (size_t)at));
    const ostr rest = os_dup(a, os_from(buf, (size_t)at + 19));
    buf_set(&p->buf, rest);
    if (!os_contains(rest, OSL("<start_function_call>"))) p->calls = 0;
    return 1;
}
static int fg_add(fgp *p, jarena *a, ostr s, acc_t *r, char *why, size_t why_len) {
    sb_os(&p->buf, s);
    evs e = {0};
    while (fg_eat(p, a, &e)) {}
    acc_t got = {0};
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CALL) {
            oa_call c;
            if (fg_call(a, e.e[i].s, &c)) { ag_say(why, why_len, "the model's call holds an empty <escape> value"); return -1; }
            if (!c.args) c.args = NULL;
            add_call(a, &got, &c);
        } else sb_os(&r->content, e.e[i].s);
    }
    for (int i = 0; i < got.n_calls; i++) { got.calls[i].index = p->call_index++; add_call(a, r, &got.calls[i]); }
    return 0;
}

#define DSP_CALLS_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DSP_CALLS_END "<\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>"
#define DSP_CALL_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DSP_CALL_END "<\xef\xbd\x9ctool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>"
#define DSP_SEP "<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>"
#define DSP_OUTS_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81outputs\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DSP_OUTS_END "<\xef\xbd\x9ctool\xe2\x96\x81outputs\xe2\x96\x81" "end\xef\xbd\x9c>"
#define DSP_OUT_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81output\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DSP_OUT_END "<\xef\xbd\x9ctool\xe2\x96\x81output\xe2\x96\x81" "end\xef\xbd\x9c>"
enum { DSP_THINKING, DSP_CONTENT, DSP_CALLS, DSP_OUTPUT };
typedef struct { int state, cogito, call_index; osb buf; } dsp;
static int dsp_args(jarena *a, ostr js, ov **out) {
    char w[64];
    const ov *v = ov_parse(a, js.s, js.n, w, sizeof(w));
    if (!v || (v->k != OV_MAP && v->k != OV_NIL)) return -1;
    *out = v->k == OV_MAP ? ov_ordered(a, v) : ov_new(a, OV_NIL);
    return 0;
}
static int dsp_call(jarena *a, int cogito, ostr content, oa_call *out) {
    memset(out, 0, sizeof(*out));
    const long sep = os_index(content, OSL(DSP_SEP));
    if (sep < 0) return -1;
    if (!cogito) {
        out->name = os_dup(a, os_trim_space(os_to(content, (size_t)sep)));
        return dsp_args(a, os_trim_space(os_from(content, (size_t)sep + strlen(DSP_SEP))), &out->args);
    }
    const ostr na = os_from(content, (size_t)sep + strlen(DSP_SEP));
    const long js = os_index(na, OSL("\n```json\n"));
    if (js < 0) return -1;
    out->name = os_dup(a, os_trim_space(os_to(na, (size_t)js)));
    const ostr jc = os_from(na, (size_t)js + 9);
    const long je = os_index(jc, OSL("\n```"));
    if (je < 0) return -1;
    return dsp_args(a, os_to(jc, (size_t)je), &out->args);
}
static int dsp_eat(dsp *p, jarena *a, evs *e, acc_t *calls) {
    const ostr buf = sb_str(&p->buf);
    if (!buf.n) return 0;
    switch (p->state) {
        case DSP_THINKING: {
            const long at = os_index(buf, OSL("</think>"));
            if (at >= 0) {
                const ostr th = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)at + 8)));
                p->state = DSP_CONTENT;
                if (th.n) ev_add(a, e, EV_THINKING, th);
                return 1;
            }
            return q3_tail(a, &p->buf, e, EV_THINKING, buf, os_overlap(buf, OSL("</think>")));
        }
        case DSP_CONTENT: {
            long at = os_index(buf, OSL(DSP_CALLS_BEGIN));
            if (at >= 0) {
                const ostr before = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
                buf_set(&p->buf, os_from(buf, (size_t)at + strlen(DSP_CALLS_BEGIN)));
                p->state = DSP_CALLS;
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                return 1;
            }
            const char *ob = p->cogito ? DSP_OUTS_BEGIN : DSP_OUT_BEGIN;
            at = os_index(buf, os_z(ob));
            if (at >= 0) {
                const ostr before = os_dup(a, p->cogito ? os_trim_right_space(os_to(buf, (size_t)at)) : os_to(buf, (size_t)at));
                buf_set(&p->buf, os_from(buf, (size_t)at + strlen(ob)));
                p->state = DSP_OUTPUT;
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                return 1;
            }
            ev_add(a, e, EV_CONTENT, buf);
            sb_reset(&p->buf);
            return 0;
        }
        case DSP_CALLS: {
            const long cb = os_index(buf, OSL(DSP_CALL_BEGIN));
            if (cb >= 0) {
                const size_t st = (size_t)cb + strlen(DSP_CALL_BEGIN);
                const long ce = os_index(os_from(buf, st), OSL(DSP_CALL_END));
                if (ce >= 0) {
                    oa_call c;
                    if (!dsp_call(a, p->cogito, (ostr){buf.s + st, (size_t)ce}, &c)) {
                        buf_set(&p->buf, os_trim_left_space(os_from(buf, st + (size_t)ce + strlen(DSP_CALL_END))));
                        add_call(a, calls, &c);
                        ev_add(a, e, EV_CALL, (ostr){"", 0});
                        return 1;
                    }
                }
            }
            const long end = os_index(buf, OSL(DSP_CALLS_END));
            if (end >= 0) {
                buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)end + strlen(DSP_CALLS_END))));
                p->state = DSP_CONTENT;
                return 1;
            }
            return 0;
        }
        default: {
            if (p->cogito) {
                const long ob = os_index(buf, OSL(DSP_OUT_BEGIN));
                if (ob >= 0) {
                    const size_t st = (size_t)ob + strlen(DSP_OUT_BEGIN);
                    const long oe = os_index(os_from(buf, st), OSL(DSP_OUT_END));
                    if (oe >= 0) { buf_set(&p->buf, os_trim_left_space(os_from(buf, st + (size_t)oe + strlen(DSP_OUT_END)))); return 1; }
                }
                const long end = os_index(buf, OSL(DSP_OUTS_END));
                if (end >= 0) {
                    buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)end + strlen(DSP_OUTS_END))));
                    p->state = DSP_CONTENT;
                    return 1;
                }
                return 0;
            }
            const long oe = os_index(buf, OSL(DSP_OUT_END));
            if (oe < 0) return 0;
            const ostr out = os_dup(a, os_to(buf, (size_t)oe));
            buf_set(&p->buf, os_from(buf, (size_t)oe + strlen(DSP_OUT_END)));
            p->state = DSP_CONTENT;
            if (out.n) ev_add(a, e, EV_CONTENT, out);
            return 1;
        }
    }
}
static int dsp_add(dsp *p, jarena *a, ostr s, acc_t *r) {
    sb_os(&p->buf, s);
    evs e = {0};
    acc_t calls = {0};
    while (dsp_eat(p, a, &e, &calls)) {}
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else if (e.e[i].k == EV_CONTENT) sb_os(&r->content, e.e[i].s);
    }
    for (int i = 0; i < calls.n_calls; i++) { calls.calls[i].index = p->call_index++; add_call(a, r, &calls.calls[i]); }
    return 0;
}

enum { O3_CONTENT, O3_CALLS, O3_CALLS_DONE };
typedef struct { int think, state, call_index; osb buf; } o3p;
static void o3_split(jarena *a, ostr s, ostr **parts, int *np) {
    osb cur = {0};
    sb_put(&cur, "", 0);
    int n = 0, cap = 8, depth = 0, in = 0, esc = 0;
    char q = 0;
    ostr *p = jarena_alloc(a, sizeof(*p) * (size_t)cap);
#define PUSH() do { if (n == cap) { cap *= 2; ostr *t = jarena_alloc(a, sizeof(*t) * (size_t)cap); memcpy(t, p, sizeof(*t) * (size_t)n); p = t; } \
                     p[n++] = sb_take(a, &cur); sb_reset(&cur); } while (0)
    for (size_t i = 0; i < s.n; i++) {
        const char c = s.s[i];
        if (esc) { sb_putc(&cur, c); esc = 0; continue; }
        if (c == '\\' && in) { sb_putc(&cur, c); esc = 1; continue; }
        if ((c == '"' || c == '\'') && !in) { in = 1, q = c; sb_putc(&cur, c); continue; }
        if (in && c == q) { in = 0, q = 0; sb_putc(&cur, c); continue; }
        if (!in) {
            if (c == '(' || c == '[' || c == '{') depth++;
            else if (c == ')' || c == ']' || c == '}') depth--;
            else if (c == ',' && depth == 0) { PUSH(); continue; }
        }
        sb_putc(&cur, c);
    }
    if (cur.n) PUSH();
#undef PUSH
    sb_free(&cur);
    *parts = p, *np = n;
}
static ostr o3_unescape(jarena *a, ostr s) {
    static const char *const from[] = {"\\\\", "\\\"", "\\'", "\\n", "\\t", "\\r", "\x01"};
    static const char *const to[] = {"\x01", "\"", "'", "\n", "\t", "\r", "\\"};
    ostr cur = s;
    for (int k = 0; k < 7; k++) {
        osb b = {0};
        sb_put(&b, "", 0);
        const size_t fl = strlen(from[k]);
        for (size_t i = 0; i < cur.n;) {
            if (i + fl <= cur.n && !memcmp(cur.s + i, from[k], fl)) { sb_puts(&b, to[k]); i += fl; }
            else sb_putc(&b, cur.s[i++]);
        }
        cur = sb_take(a, &b);
        sb_free(&b);
    }
    return cur;
}
static ov *o3_value(jarena *a, ostr s, int *bad);
static ov *o3_value(jarena *a, ostr s, int *bad) {
    s = os_trim_space(s);
    if (s.n >= 1 && ((s.s[0] == '"' && s.s[s.n - 1] == '"') || (s.s[0] == '\'' && s.s[s.n - 1] == '\''))) {
        if (s.n < 2) { *bad = 1; return ov_new(a, OV_NIL); }
        return ov_str(a, o3_unescape(a, (ostr){s.s + 1, s.n - 2}));
    }
    if (os_eqz(s, "true") || os_eqz(s, "True")) return ov_bool(a, 1);
    if (os_eqz(s, "false") || os_eqz(s, "False")) return ov_bool(a, 0);
    if (os_eqz(s, "null") || os_eqz(s, "None") || os_eqz(s, "nil")) return ov_new(a, OV_NIL);
    long long iv;
    if (parse_int(s, &iv)) return ov_int(a, iv);
    double f;
    if (parse_float(s, &f)) return ov_f64(a, f);
    if (s.n >= 2 && s.s[0] == '[' && s.s[s.n - 1] == ']') {
        const ostr in = os_trim_space((ostr){s.s + 1, s.n - 2});
        ov *l = ov_new(a, OV_LIST);
        if (!in.n) return l;
        ostr *parts;
        int np;
        o3_split(a, in, &parts, &np);
        for (int i = 0; i < np && !*bad; i++) ov_push(a, l, o3_value(a, parts[i], bad));
        return l;
    }
    if (s.n >= 2 && s.s[0] == '{' && s.s[s.n - 1] == '}') {
        const ostr in = os_trim_space((ostr){s.s + 1, s.n - 2});
        ov *m = ov_new(a, OV_MAP);
        if (!in.n) return m;
        ostr *parts;
        int np;
        o3_split(a, in, &parts, &np);
        for (int i = 0; i < np && !*bad; i++) {
            const ostr part = os_trim_space(parts[i]);
            if (!part.n) continue;
            const long c = os_index(part, OSL(":"));
            if (c < 0) { *bad = 1; break; }
            ostr key = os_trim_space(os_to(part, (size_t)c));
            if (key.n >= 1 && ((key.s[0] == '"' && key.s[key.n - 1] == '"') || (key.s[0] == '\'' && key.s[key.n - 1] == '\''))) {
                if (key.n < 2) { *bad = 1; break; }
                key = (ostr){key.s + 1, key.n - 2};
            }
            ov_set(a, m, key, o3_value(a, os_from(part, (size_t)c + 1), bad));
        }
        m->ordered = 0;
        return m;
    }
    return ov_str(a, s);
}
static int o3_calls(jarena *a, ostr s, acc_t *out) {
    s = os_trim_space(s);
    acc_t got = {0};
    while (s.n) {
        const long nl = os_index(s, OSL("\n"));
        const ostr line = os_trim_space(nl >= 0 ? os_to(s, (size_t)nl) : s);
        s = nl >= 0 ? os_from(s, (size_t)nl + 1) : (ostr){"", 0};
        if (!line.n) continue;
        size_t w = 0;
        while (w < line.n && ((line.s[w] >= 'a' && line.s[w] <= 'z') || (line.s[w] >= 'A' && line.s[w] <= 'Z') || (line.s[w] >= '0' && line.s[w] <= '9') || line.s[w] == '_')) w++;
        if (!w || w >= line.n || line.s[w] != '(' || line.s[line.n - 1] != ')' || line.n < w + 2) return -1;
        oa_call c;
        memset(&c, 0, sizeof(c));
        c.name = os_dup(a, os_to(line, w));
        c.args = ov_new(a, OV_MAP);
        c.args->ordered = 1;
        const ostr args = os_trim_space((ostr){line.s + w + 1, line.n - w - 2});
        if (args.n) {
            ostr *parts;
            int np, bad = 0;
            o3_split(a, args, &parts, &np);
            for (int i = 0; i < np; i++) {
                const ostr part = os_trim_space(parts[i]);
                if (!part.n) continue;
                const long eq = os_index(part, OSL("="));
                if (eq < 0) return -1;
                ov *v = o3_value(a, os_from(part, (size_t)eq + 1), &bad);
                if (bad) return -1;
                ov_set(a, c.args, os_trim_space(os_to(part, (size_t)eq)), v);
            }
        }
        add_call(a, &got, &c);
    }
    for (int i = 0; i < got.n_calls; i++) add_call(a, out, &got.calls[i]);
    return 0;
}
static int o3_eat(o3p *p, jarena *a, evs *e, acc_t *calls) {
    const ostr buf = sb_str(&p->buf);
    if (!buf.n) return 0;
    if (p->think) {
        if (p->state == O3_CONTENT) { ev_add(a, e, EV_CONTENT, buf); sb_reset(&p->buf); return 0; }
        const long at = os_index(buf, OSL("</think>"));
        if (at >= 0) {
            const ostr th = os_dup(a, os_trim_right_space(os_to(buf, (size_t)at)));
            buf_set(&p->buf, os_trim_left_space(os_from(buf, (size_t)at + 8)));
            p->state = O3_CONTENT;
            if (th.n) ev_add(a, e, EV_THINKING, th);
            return 1;
        }
        return q3_tail(a, &p->buf, e, EV_THINKING, buf, os_overlap(buf, OSL("</think>")));
    }
    switch (p->state) {
        case O3_CONTENT: {
            const long at = os_index(buf, OSL("<function_calls>"));
            if (at >= 0) {
                const ostr before = os_dup(a, os_to(buf, (size_t)at));
                buf_set(&p->buf, os_from(buf, (size_t)at + 16));
                p->state = O3_CALLS;
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                return 1;
            }
            const size_t o = os_overlap(buf, OSL("<function_calls>"));
            if (buf.n - o) ev_add(a, e, EV_CONTENT, os_to(buf, buf.n - o));
            buf_set(&p->buf, os_from(buf, buf.n - o));
            return 0;
        }
        case O3_CALLS: {
            const long at = os_index(buf, OSL("</function_calls>"));
            if (at < 0) return 0;
            const ostr body = os_dup(a, os_to(buf, (size_t)at));
            buf_set(&p->buf, os_from(buf, (size_t)at + 17));
            p->state = O3_CALLS_DONE;
            acc_t got = {0};
            if (!o3_calls(a, body, &got) && got.n_calls) { for (int i = 0; i < got.n_calls; i++) add_call(a, calls, &got.calls[i]); ev_add(a, e, EV_CALL, (ostr){"", 0}); }
            return 1;
        }
        default:
            ev_add(a, e, EV_CONTENT, buf);
            sb_reset(&p->buf);
            p->state = O3_CONTENT;
            return 0;
    }
}
static int o3_add(o3p *p, jarena *a, ostr s, int done, acc_t *r) {
    sb_os(&p->buf, s);
    if (!p->think && done) {
        const ostr b = sb_str(&p->buf);
        if (p->state == O3_CONTENT && b.n) sb_os(&r->content, b);
        sb_reset(&p->buf);
        return 0;
    }
    evs e = {0};
    acc_t calls = {0};
    while (o3_eat(p, a, &e, &calls)) {}
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else if (e.e[i].k == EV_CONTENT) sb_os(&r->content, e.e[i].s);
    }
    for (int i = 0; i < calls.n_calls; i++) { calls.calls[i].index = p->call_index++; add_call(a, r, &calls.calls[i]); }
    return 0;
}

enum { N3_THINKING, N3_SKIP_WS, N3_CONTENT };
typedef struct {
    int state, maybe_open, skip_ws;
    osb buf;
    q3c tool;
} n3p;
static void n3_set(n3p *p, ostr s) { buf_set(&p->buf, s); }
static int n3_strip_open(n3p *p) {
    if (!p->maybe_open) return 0;
    const ostr b = sb_str(&p->buf), t = os_trim_left_space(b);
    if (!t.n) { sb_reset(&p->buf); return 0; }
    if (os_has_prefix(t, OSL("<think>"))) {
        n3_set(p, os_trim_left_space(os_from(t, 7)));
        p->maybe_open = 0, p->skip_ws = 1;
        return 1;
    }
    if (os_overlap(t, OSL("<think>")) == t.n) {
        if (t.n != b.n) n3_set(p, t);
        return 0;
    }
    p->maybe_open = 0;
    return 0;
}
static ostr n3_emit(n3p *p, jarena *a, ostr b) {
    const size_t o1 = os_overlap(b, OSL("</think>")), o2 = os_overlap(b, OSL("<tool_call>")), o = o1 > o2 ? o1 : o2;
    if (o > 0) {
        const ostr before = os_to(b, b.n - o);
        const size_t st = before.n - os_trailing_ws(before);
        const ostr un = os_dup(a, os_to(b, st));
        n3_set(p, os_from(b, st));
        return un;
    }
    const size_t ws = os_trailing_ws(b);
    if (ws > 0) {
        const ostr un = os_dup(a, os_to(b, b.n - ws));
        n3_set(p, os_from(b, b.n - ws));
        return un;
    }
    const ostr un = os_dup(a, b);
    sb_reset(&p->buf);
    return un;
}
static int n3_add(n3p *p, jarena *a, ostr s, int done, acc_t *r, char *why, size_t why_len) {
    if (p->state == N3_CONTENT) return q3c_add(&p->tool, a, s, done, r, why, why_len);
    if (p->state == N3_SKIP_WS) {
        s = os_trim_left_space(s);
        if (!s.n) return 0;
        p->state = N3_CONTENT;
        return q3c_add(&p->tool, a, s, done, r, why, why_len);
    }
    sb_os(&p->buf, s);
    if (p->skip_ws) {
        const ostr t = os_trim_left_space(sb_str(&p->buf));
        n3_set(p, t);
        if (!p->buf.n) return 0;
        p->skip_ws = 0;
    }
    if (n3_strip_open(p)) return n3_add(p, a, (ostr){"", 0}, done, r, why, why_len);
    if (p->maybe_open) {
        const ostr b = sb_str(&p->buf), t = os_trim_left_space(b);
        if (!t.n || os_overlap(t, OSL("<think>")) == t.n) {
            if (t.n != b.n) n3_set(p, t);
            if (done) {
                sb_os(&r->thinking, sb_str(&p->buf));
                sb_reset(&p->buf);
                p->maybe_open = 0;
            }
            return 0;
        }
    }
    const ostr b = os_dup(a, sb_str(&p->buf));
    const long ti = os_index(b, OSL("</think>")), ci = os_index(b, OSL("<tool_call>"));
    long end = -1;
    ostr rest = {"", 0};
    if (ti != -1 && (ci == -1 || ti < ci)) end = ti, rest = os_trim_left_space(os_from(b, (size_t)ti + 8));
    else if (ci != -1) end = ci, rest = os_from(b, (size_t)ci);
    if (end != -1) {
        sb_os(&r->thinking, os_trim_right_space(os_to(b, (size_t)end)));
        sb_reset(&p->buf);
        if (!rest.n) { p->state = N3_SKIP_WS; return 0; }
        p->state = N3_CONTENT;
        return q3c_add(&p->tool, a, rest, done, r, why, why_len);
    }
    sb_os(&r->thinking, n3_emit(p, a, b));
    if (done) {
        sb_os(&r->thinking, sb_str(&p->buf));
        sb_reset(&p->buf);
    }
    return 0;
}

static const char *const GLM_TAGS[6] = {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"};
static void glm_escape(osb *out, ostr s) {
    int in = 0;
    for (size_t i = 0; i < s.n; i++) {
        const char c = s.s[i];
        if (c == '<') for (int k = 2; k < 6; k++) if (os_has_prefix(os_from(s, i), os_z(GLM_TAGS[k]))) in = 1;
        if (in) { sb_putc(out, c); if (c == '>') in = 0; continue; }
        if (c == '&') sb_puts(out, "&amp;");
        else if (c == '<') sb_puts(out, "&lt;");
        else if (c == '>') sb_puts(out, "&gt;");
        else sb_putc(out, c);
    }
}
static size_t glm_tag(ostr s, size_t i, int *end, int *kind) {
    for (int k = 0; k < 6; k++)
        if (os_has_prefix(os_from(s, i), os_z(GLM_TAGS[k]))) { *end = k & 1, *kind = k / 2; return strlen(GLM_TAGS[k]); }
    return 0;
}
static const char *GLM_NAMES[3] = {"tool_call", "arg_key", "arg_value"};
static int glm_skip(xr *x, int kind) {
    for (;;) {
        osb ignore = {0};
        const int rc = xml_text(x, &ignore, 0);
        sb_free(&ignore);
        if (rc) return -1;
        if (x->i >= x->s.n) return xml_err(x, "unexpected EOF%s", "");
        int end, k;
        const size_t l = glm_tag(x->s, x->i, &end, &k);
        if (!l) return xml_err(x, "expected element name after <%s", "");
        x->i += l;
        if (end) { if (k != kind) return xml_err(x, "element closed by </%s>", GLM_NAMES[k]); return 0; }
        if (glm_skip(x, k)) return -1;
    }
}
typedef struct { ostr content; ostr *keys, *vals; int nk, nv; } gxml;
static void glm_push(jarena *a, ostr **l, int *n, ostr v) {
    ostr *nl = jarena_alloc(a, sizeof(*nl) * (size_t)(*n + 1));
    if (*n) memcpy(nl, *l, sizeof(*nl) * (size_t)*n);
    nl[(*n)++] = v;
    *l = nl;
}
static int glm_xml(jarena *a, ostr inner, gxml *g, char *why, size_t why_len) {
    memset(g, 0, sizeof(*g));
    osb doc = {0}, content = {0};
    sb_puts(&doc, "<tool_call>");
    sb_os(&doc, inner);
    sb_puts(&doc, "</tool_call>");
    sb_put(&content, "", 0);
    xr x = {sb_str(&doc), 11, 1, why, why_len};
    int rc = -1;
    for (;;) {
        if (xml_text(&x, &content, 0)) goto out;
        if (x.i >= x.s.n) { xml_err(&x, "unexpected EOF%s", ""); goto out; }
        int end, kind;
        const size_t l = glm_tag(x.s, x.i, &end, &kind);
        if (!l) { xml_err(&x, "expected element name after <%s", ""); goto out; }
        x.i += l;
        if (end) {
            if (kind) { xml_err(&x, "element <tool_call> closed by </%s>", GLM_NAMES[kind]); goto out; }
            rc = 0;
            break;
        }
        if (!kind) { if (glm_skip(&x, 0)) goto out; continue; }
        osb val = {0};
        sb_put(&val, "", 0);
        for (;;) {
            if (xml_text(&x, &val, 0)) { sb_free(&val); goto out; }
            if (x.i >= x.s.n) { sb_free(&val); xml_err(&x, "unexpected EOF%s", ""); goto out; }
            int e2, k2;
            const size_t l2 = glm_tag(x.s, x.i, &e2, &k2);
            if (!l2) { sb_free(&val); xml_err(&x, "expected element name after <%s", ""); goto out; }
            x.i += l2;
            if (e2) {
                if (k2 != kind) { sb_free(&val); xml_err(&x, "element closed by </%s>", GLM_NAMES[k2]); goto out; }
                break;
            }
            if (glm_skip(&x, k2)) { sb_free(&val); goto out; }
        }
        if (kind == 1) glm_push(a, &g->keys, &g->nk, sb_take(a, &val));
        else glm_push(a, &g->vals, &g->nv, sb_take(a, &val));
        sb_free(&val);
    }
    g->content = sb_take(a, &content);
out:
    sb_free(&doc);
    sb_free(&content);
    return rc;
}
static int glm_next_tag(ostr s, int *which) {
    long best = -1;
    *which = -1;
    for (int k = 0; k < 4; k++) {
        const long at = os_index(s, os_z(GLM_TAGS[k + 2]));
        if (at != -1 && (best == -1 || at < best)) best = at, *which = k;
    }
    return (int)best;
}
static void glm_repair(osb *out, ostr s) {
    int first, idx = glm_next_tag(s, &first);
    if (idx == -1) { sb_os(out, s); return; }
    const ostr prefix = os_to(s, (size_t)idx);
    s = os_from(s, (size_t)idx);
    int phase = 0;
    if (first != 0) {
        long sp = -1;
        for (size_t i = 0; i < prefix.n && sp < 0;) {
            size_t sz;
            if (os_is_space(os_rune(prefix, i, &sz))) sp = (long)i;
            i += sz;
        }
        if (sp != -1) {
            sb_os(out, os_to(prefix, (size_t)sp));
            sb_puts(out, GLM_TAGS[2]);
            sb_os(out, os_trim_left_space(os_from(prefix, (size_t)sp)));
            phase = 1;
        } else sb_os(out, prefix);
    } else sb_os(out, prefix);
    while (s.n > 0) {
        int found;
        idx = glm_next_tag(s, &found);
        const char *expected = GLM_TAGS[phase + 2];
        const int is_open = phase % 2 == 0;
        if (idx == -1) {
            if (is_open) break;
            sb_os(out, s);
            sb_puts(out, expected);
            phase = (phase + 1) % 4;
            break;
        }
        if (found == phase) {
            sb_os(out, os_to(s, (size_t)idx));
            sb_puts(out, expected);
            s = os_from(s, (size_t)idx + strlen(expected));
            phase = (phase + 1) % 4;
            continue;
        }
        if (is_open && idx > 0) {
            sb_puts(out, expected);
            sb_os(out, os_to(s, (size_t)idx));
            phase = (phase + 1) % 4;
            s = os_from(s, (size_t)idx);
            continue;
        }
        while (phase != found) {
            if (phase % 2 == 0) sb_puts(out, GLM_TAGS[phase + 2]);
            else {
                if ((phase + 1) % 4 == found && idx > 0) {
                    sb_os(out, os_to(s, (size_t)idx));
                    s = os_from(s, (size_t)idx);
                    idx = 0;
                }
                sb_puts(out, GLM_TAGS[phase + 2]);
            }
            phase = (phase + 1) % 4;
        }
    }
    if (phase == 1) sb_puts(out, "</arg_key><arg_value></arg_value>");
    else if (phase == 2) sb_puts(out, "<arg_value></arg_value>");
    else if (phase == 3) sb_puts(out, "</arg_value>");
}
static int glm_call(jarena *a, ostr raw, const oa_tool *tools, int n_tools, oa_call *out, char *why, size_t why_len) {
    osb esc = {0};
    sb_put(&esc, "", 0);
    glm_escape(&esc, raw);
    gxml g;
    if (glm_xml(a, sb_str(&esc), &g, why, why_len)) {
        char first[300];
        snprintf(first, sizeof(first), "%s", why);
        osb rep = {0};
        sb_put(&rep, "", 0);
        glm_repair(&rep, sb_str(&esc));
        const int rc = glm_xml(a, sb_str(&rep), &g, why, why_len);
        sb_free(&rep);
        if (rc) { sb_free(&esc); ag_say(why, why_len, "failed to parse XML: %s", first); return -1; }
    }
    sb_free(&esc);
    const ostr name = os_trim_space(g.content);
    if (!name.n) { ag_say(why, why_len, "empty function name"); return -1; }
    if (g.nk != g.nv) { ag_say(why, why_len, "mismatched arg_key and arg_value counts: %d keys, %d values", g.nk, g.nv); return -1; }
    const oa_tool *match = NULL;
    for (int i = 0; i < n_tools && !match; i++) if (os_eq(tools[i].name, name)) match = &tools[i];
    memset(out, 0, sizeof(*out));
    out->name = os_dup(a, name);
    out->args = ov_new(a, OV_MAP);
    out->args->ordered = 1;
    for (int i = 0; i < g.nk; i++) {
        const ostr key = os_trim_space(g.keys[i]);
        const ostr *ty = NULL;
        size_t nt = 0;
        const oa_prop *pr = match ? oa_find_prop(match->props, key) : NULL;
        if (pr && pr->n_any_of) {
            size_t total = 0;
            for (size_t k = 0; k < pr->n_any_of; k++) total += pr->any_of[k]->n_type;
            ostr *all = jarena_alloc(a, sizeof(*all) * (total + 1));
            for (size_t k = 0; k < pr->n_any_of; k++) for (size_t q = 0; q < pr->any_of[k]->n_type; q++) all[nt++] = pr->any_of[k]->type[q];
            ty = all;
        } else if (pr) ty = pr->type, nt = pr->n_type;
        const ostr v = os_trim_suffix(os_trim_prefix(g.vals[i], OSL("\n")), OSL("\n"));
        ov_set(a, out->args, key, typed_value(a, v, ty, nt));
    }
    return 0;
}
enum { GL_LOOKING, GL_THINK_WS, GL_THINKING, GL_DONE_WS, GL_CONTENT, GL_TOOL_WS, GL_TOOL };
typedef struct {
    int state, call_index, thinking;
    osb buf;
    const oa_tool *tools;
    int n_tools;
} glp;
static int glm_eat_ws(glp *p, int next) {
    const ostr t = os_trim_left_space(sb_str(&p->buf));
    buf_set(&p->buf, t);
    if (!p->buf.n) return 0;
    p->state = next;
    return 1;
}
static void glm_split(glp *p, jarena *a, const char *tag, ostr *before, ostr *after) {
    const ostr b = sb_str(&p->buf);
    const long at = os_index(b, os_z(tag));
    *before = os_dup(a, os_trim_right_space(os_to(b, (size_t)at)));
    *after = os_dup(a, os_trim_left_space(os_from(b, (size_t)at + strlen(tag))));
    buf_set(&p->buf, *after);
}
static void glm_hold(glp *p, jarena *a, evs *e, int kind, const char *tag) {
    const ostr b = sb_str(&p->buf);
    const size_t o = tag ? os_overlap(b, os_z(tag)) : 0;
    const ostr before = os_to(b, b.n - o);
    const size_t st = before.n - os_trailing_ws(before);
    const ostr un = os_dup(a, os_to(b, st));
    buf_set(&p->buf, os_from(b, st));
    if (un.n) ev_add(a, e, kind, un);
}
static int glm_eat(glp *p, jarena *a, evs *e) {
    switch (p->state) {
        case GL_LOOKING: {
            const ostr t = os_trim_left_space(sb_str(&p->buf));
            if (os_has_prefix(t, OSL("<think>"))) {
                const ostr after = os_trim_left_space(os_from(t, 7));
                buf_set(&p->buf, after);
                p->state = after.n ? GL_THINKING : GL_THINK_WS;
                return 1;
            }
            if (os_has_prefix(OSL("<think>"), t)) return 0;
            p->state = GL_CONTENT;
            return 1;
        }
        case GL_THINK_WS: return glm_eat_ws(p, GL_THINKING);
        case GL_THINKING:
            if (os_contains(sb_str(&p->buf), OSL("</think>"))) {
                ostr thinking, rest;
                glm_split(p, a, "</think>", &thinking, &rest);
                if (thinking.n) ev_add(a, e, EV_THINKING, thinking);
                p->state = rest.n ? GL_CONTENT : GL_DONE_WS;
                return 1;
            }
            glm_hold(p, a, e, EV_THINKING, "</think>");
            return 0;
        case GL_DONE_WS: return glm_eat_ws(p, GL_CONTENT);
        case GL_CONTENT:
            if (os_contains(sb_str(&p->buf), OSL("<tool_call>"))) {
                ostr before, after;
                glm_split(p, a, "<tool_call>", &before, &after);
                if (before.n) ev_add(a, e, EV_CONTENT, before);
                p->state = after.n ? GL_TOOL : GL_TOOL_WS;
                return 1;
            }
            glm_hold(p, a, e, EV_CONTENT, "<tool_call>");
            return 0;
        case GL_TOOL_WS: return glm_eat_ws(p, GL_TOOL);
        default:
            if (os_contains(sb_str(&p->buf), OSL("</tool_call>"))) {
                ostr call, rest;
                glm_split(p, a, "</tool_call>", &call, &rest);
                ev_add(a, e, EV_CALL, call);
                p->state = GL_CONTENT;
                return 1;
            }
            return 0;
    }
}
static int glm_final(glp *p, jarena *a, evs *e, char *why, size_t why_len) {
    ostr raw = os_dup(a, sb_str(&p->buf));
    const size_t o = os_overlap(raw, OSL("</tool_call>"));
    if (o > 0) raw = os_trim_right_space(os_to(raw, raw.n - o));
    osb esc = {0};
    sb_put(&esc, "", 0);
    glm_escape(&esc, raw);
    gxml g;
    const int rc = glm_xml(a, sb_str(&esc), &g, why, why_len);
    sb_free(&esc);
    if (rc) { char m[300]; snprintf(m, sizeof(m), "incomplete GLM tool call: %s", why); ag_say(why, why_len, "%s", m); return -1; }
    const ostr name = os_trim_space(g.content);
    const char *bad = NULL;
    const oa_tool *decl = NULL;
    for (int i = 0; i < p->n_tools && !decl; i++) if (os_eq(p->tools[i].name, name)) decl = &p->tools[i];
    if (!name.n) bad = "empty function name";
    else if (g.nk != g.nv) bad = "mismatched arg_key and arg_value counts";
    else if (!decl) bad = "the tool is not declared";
    for (int i = 0; !bad && i < g.nk; i++) if (!os_trim_space(g.keys[i]).n) bad = "empty argument name";
    for (size_t r = 0; !bad && r < decl->n_required; r++) {
        int seen = 0;
        for (int i = 0; i < g.nk; i++) if (os_eq(os_trim_space(g.keys[i]), decl->required[r])) seen = 1;
        if (!seen) bad = "a required argument is missing";
    }
    if (bad) { ag_say(why, why_len, "incomplete GLM tool call: %s", bad); return -1; }
    sb_reset(&p->buf);
    p->state = GL_CONTENT;
    ev_add(a, e, EV_CALL, raw);
    return 0;
}
static int glm_add(glp *p, jarena *a, ostr s, int done, acc_t *r, char *why, size_t why_len) {
    sb_os(&p->buf, s);
    evs e = {0};
    while (glm_eat(p, a, &e)) {}
    if (done && (p->state == GL_TOOL_WS || p->state == GL_TOOL) && glm_final(p, a, &e, why, why_len)) return -1;
    for (int i = 0; i < e.n; i++) {
        if (e.e[i].k == EV_CALL) {
            oa_call call;
            if (glm_call(a, e.e[i].s, p->tools, p->n_tools, &call, why, why_len)) return -1;
            call.index = p->call_index++;
            add_call(a, r, &call);
        } else if (e.e[i].k == EV_THINKING) sb_os(&r->thinking, e.e[i].s);
        else sb_os(&r->content, e.e[i].s);
    }
    return 0;
}

static int kind_of(const char *name, int *closed_prefill) {
    *closed_prefill = 0;
    if (!name) return -1;
    if (!strcmp(name, "passthrough")) return P_PASS;
    if (!strcmp(name, "qwen3-coder") || !strcmp(name, "lfm3-omni")) return P_QWEN3_CODER;
    if (!strcmp(name, "qwen3.5") || !strcmp(name, "ornith")) return P_QWEN35;
    if (!strcmp(name, "qwen4")) { *closed_prefill = 1; return P_QWEN35; }
    if (!strcmp(name, "gemma4")) { *closed_prefill = 1; return P_GEMMA4; }
    if (!strcmp(name, "gemma4-no-thinking")) return P_GEMMA4;
    if (!strcmp(name, "lfm2-thinking")) { *closed_prefill = 1; return P_LFM2; }
    if (!strcmp(name, "lfm2")) return P_LFM2;
    if (!strcmp(name, "ministral")) return P_MINISTRAL;
    if (!strcmp(name, "qwen3")) return P_QWEN3;
    if (!strcmp(name, "qwen3-thinking")) { *closed_prefill = 1; return P_QWEN3; }
    if (!strcmp(name, "qwen3-vl-instruct")) return P_QWEN3VL;
    if (!strcmp(name, "functiongemma")) return P_FUNCTIONGEMMA;
    if (!strcmp(name, "cogito")) { *closed_prefill = 1; return P_DEEPSEEK; }
    if (!strcmp(name, "deepseek3")) return P_DEEPSEEK;
    if (!strcmp(name, "olmo3")) return P_OLMO3;
    if (!strcmp(name, "olmo3-think")) { *closed_prefill = 1; return P_OLMO3; }
    if (!strcmp(name, "qwen3-vl-thinking")) { *closed_prefill = 1; return P_QWEN3VL; }
    if (!strcmp(name, "nemotron-3-nano") || !strcmp(name, "nemotron-3.5-nano")) return P_NEMO3;
    if (!strcmp(name, "glm-4.7")) return P_GLM47;
    return -1;
}
int ag_oparser_known(const char *name) { int c; return kind_of(name, &c) >= 0; }
ag_oparser *ag_oparser_new(const char *name) {
    int closed;
    const int k = kind_of(name, &closed);
    if (k < 0) return NULL;
    ag_oparser *p = calloc(1, sizeof(*p));
    p->kind = k;
    p->a = jarena_new();
    p->q.closed_prefill = closed;
    if (k == P_GEMMA4) { g4p *g = calloc(1, sizeof(*g)); g->support = closed; p->g4 = g; }
    if (k == P_LFM2) { l2p *l = calloc(1, sizeof(*l)); l->support = closed; p->l2 = l; }
    if (k == P_MINISTRAL) p->mi = calloc(1, sizeof(mip));
    if (k == P_QWEN3) { q3p *q = calloc(1, sizeof(*q)); q->support = q->def = closed; p->q3 = q; }
    if (k == P_QWEN3VL) { vlp *v = calloc(1, sizeof(*v)); v->support = closed; p->vl = v; }
    if (k == P_FUNCTIONGEMMA) p->fg = calloc(1, sizeof(fgp));
    if (k == P_DEEPSEEK) { dsp *d = calloc(1, sizeof(*d)); d->cogito = closed; p->ds = d; }
    if (k == P_OLMO3) { o3p *o = calloc(1, sizeof(*o)); o->think = closed; p->o3 = o; }
    if (k == P_NEMO3) p->n3 = calloc(1, sizeof(n3p));
    if (k == P_GLM47) p->gl = calloc(1, sizeof(glp));
    return p;
}
void ag_oparser_init(ag_oparser *p, jarena *a, const oa_tool *tools, int n_tools, const oa_msg *last, const oa_think *think) {
    (void)a;
    switch (p->kind) {
        case P_QWEN3_CODER: q3c_init(&p->c, tools, n_tools); break;
        case P_GLM47: {
            glp *g = p->gl;
            g->tools = tools, g->n_tools = n_tools < 0 ? 0 : n_tools, g->call_index = 0;
            g->thinking = !think || think->k == OT_NIL || oa_think_bool(think);
            if (!g->buf.n) sb_put(&g->buf, "", 0);
            if (g->thinking) g->state = GL_THINKING;
            break;
        }
        case P_NEMO3: {
            n3p *n = p->n3;
            q3c_init(&n->tool, tools, n_tools);
            sb_free(&n->buf);
            sb_put(&n->buf, "", 0);
            n->maybe_open = n->skip_ws = 0;
            const int on = !think || think->k == OT_NIL || oa_think_bool(think);
            const int prefill = last && os_eqz(last->role, "assistant");
            if (!on || (prefill && last->content.n)) n->state = N3_CONTENT;
            else n->state = N3_THINKING, n->maybe_open = 1;
            break;
        }
        case P_QWEN35: {
            sb_free(&p->q.buf);
            sb_put(&p->q.buf, "", 0);
            q3c_init(&p->q.tool, tools, n_tools);
            const int on = !think || think->k == OT_NIL ? 1 : oa_think_bool(think);
            const int prefill = last && os_eqz(last->role, "assistant") && (last->content.n || p->q.closed_prefill);
            p->q.state = on && !prefill ? Q35_THINKING : Q35_CONTENT;
            p->q.allow_open = on && !prefill;
            p->q.trim_space = 0;
            break;
        }
        case P_GEMMA4: {
            g4p *g = p->g4;
            sb_free(&g->buf);
            sb_put(&g->buf, "", 0);
            g->tools = tools, g->n_tools = n_tools < 0 ? 0 : n_tools, g->call_index = 0;
            g->prefill = last && os_eqz(last->role, "assistant") && last->content.n;
            g->enabled = g->support && oa_think_bool(think);
            g->state = g->enabled && last && os_eqz(last->role, "tool") ? G4_THINKING : G4_CONTENT;
            g->strip_name = 0;
            break;
        }
        case P_LFM2: {
            l2p *l = p->l2;
            sb_free(&l->buf);
            sb_put(&l->buf, "", 0);
            l->call_index = 0;
            l->has_tools = n_tools > 0;
            l->names = jarena_alloc(p->a, sizeof(ostr) * (size_t)(n_tools > 0 ? n_tools : 1));
            l->n_names = 0;
            for (int i = 0; i < n_tools; i++) if (tools[i].name.n) l->names[l->n_names++] = os_dup(p->a, tools[i].name);
            const int on = l->support && oa_think_bool(think);
            l->state = !on ? L2_CONTENT : last && os_eqz(last->role, "assistant") && last->content.n ? L2_CONTENT : L2_LOOKING;
            l->trim_thinking = l->trim_content = l->watching = l->clean = 0;
            break;
        }
        case P_QWEN3: {
            q3p *q = p->q3;
            sb_free(&q->buf);
            sb_put(&q->buf, "", 0);
            q->call_index = 0;
            const int on = !think || think->k == OT_NIL ? q->def : oa_think_bool(think);
            q->state = q->support && on ? Q3_THINKING : Q3_CONTENT;
            q->maybe_open = q->support && on;
            (void)tools, (void)n_tools, (void)last;
            break;
        }
        case P_OLMO3: {
            o3p *o = p->o3;
            sb_free(&o->buf);
            sb_put(&o->buf, "", 0);
            o->call_index = 0;
            o->state = !o->think ? O3_CONTENT : last && os_eqz(last->role, "assistant") && last->content.n ? O3_CONTENT : O3_CALLS;
            break;
        }
        case P_DEEPSEEK: {
            dsp *d = p->ds;
            sb_free(&d->buf);
            sb_put(&d->buf, "", 0);
            d->call_index = 0;
            const int on = oa_think_bool(think);
            d->state = !on ? DSP_CONTENT : last && os_eqz(last->role, "assistant") && last->content.n ? DSP_CONTENT
                     : d->cogito && n_tools > 0 ? DSP_CONTENT : DSP_THINKING;
            break;
        }
        case P_FUNCTIONGEMMA: {
            fgp *f = p->fg;
            sb_free(&f->buf);
            sb_put(&f->buf, "", 0);
            f->calls = 0, f->call_index = 0;
            break;
        }
        case P_QWEN3VL: {
            vlp *v = p->vl;
            sb_free(&v->buf);
            sb_put(&v->buf, "", 0);
            v->call_index = 0;
            v->state = !v->support ? VL_CONTENT : last && os_eqz(last->role, "assistant") && last->content.n ? VL_CONTENT : VL_THINKING;
            break;
        }
        case P_MINISTRAL: {
            mip *m = p->mi;
            sb_free(&m->buf);
            sb_put(&m->buf, "", 0);
            m->tools = tools, m->n_tools = n_tools < 0 ? 0 : n_tools, m->call_index = 0;
            m->state = !m->support ? MI_CONTENT : last && os_eqz(last->role, "assistant") && last->content.n ? MI_CONTENT : MI_THINKING;
            (void)think;
            break;
        }
        default: break;
    }
}
int ag_oparser_add(ag_oparser *p, const char *s, size_t n, int done, ag_oparsed *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    acc_t r = {0};
    sb_put(&r.content, "", 0);
    sb_put(&r.thinking, "", 0);
    const ostr in = {s ? s : "", n};
    int rc = 0;
    switch (p->kind) {
        case P_PASS: sb_os(&r.content, in); break;
        case P_QWEN3_CODER: rc = q3c_add(&p->c, p->a, in, done, &r, why, why_len); break;
        case P_QWEN35: rc = q35_add(&p->q, p->a, in, done, &r, why, why_len); break;
        case P_GEMMA4: rc = g4_add(p->g4, p->a, in, done, &r, why, why_len); break;
        case P_LFM2: rc = l2_add(p->l2, p->a, in, done, &r); break;
        case P_MINISTRAL: rc = mi_add(p->mi, p->a, in, &r, why, why_len); break;
        case P_QWEN3: rc = q3_add(p->q3, p->a, in, &r, why, why_len); break;
        case P_QWEN3VL: rc = vl_add(p->vl, p->a, in, &r, why, why_len); break;
        case P_FUNCTIONGEMMA: rc = fg_add(p->fg, p->a, in, &r, why, why_len); break;
        case P_DEEPSEEK: rc = dsp_add(p->ds, p->a, in, &r); break;
        case P_OLMO3: rc = o3_add(p->o3, p->a, in, done, &r); break;
        case P_NEMO3: rc = n3_add(p->n3, p->a, in, done, &r, why, why_len); break;
        case P_GLM47: rc = glm_add(p->gl, p->a, in, done, &r, why, why_len); break;
    }
    if (!rc) {
        out->content = sb_take(p->a, &r.content);
        out->thinking = sb_take(p->a, &r.thinking);
        out->calls = r.calls, out->n_calls = r.n_calls;
    }
    sb_free(&r.content);
    sb_free(&r.thinking);
    return rc;
}
static const char *const QWEN35_KEEP[] = {"<think>", "</think>", "<tool_call>", "</tool_call>"};
static const char *const GLM_KEEP[] = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"};
static const char *const CLOSE_THINK[] = {"</think>"};
static const char *const COGITO_KEEP[] = {"</think>", DSP_CALLS_BEGIN, DSP_CALLS_END, DSP_CALL_BEGIN, DSP_CALL_END, DSP_SEP, DSP_OUT_BEGIN, DSP_OUT_END,
                                          DSP_OUTS_BEGIN, DSP_OUTS_END};
static const char *const O3_KEEP[] = {"<function_calls>", "</function_calls>"};
static const char *const FG_KEEP[] = {"<start_function_call>", "<end_function_call>"};
static const char *const VL_KEEP[] = {"</think>", "<tool_call>", "</tool_call>"};
static const char *const MI_KEEP[] = {"[TOOL_CALLS]", "[THINK]", "[/THINK]", "[ARGS]"};
static const char *const L2_KEEP[] = {"<think>", "</think>", "<|tool_call_start|>", "<|tool_call_end|>"};
static const char *const G4_KEEP[] = {G4_OPEN, G4_CLOSE, G4_CALL, G4_CALL_END, G4_RESP, G4_Q};
void ag_oparser_read_thought(ag_oparser *p, const oa_msg *last) {
    if (p->kind != P_LFM2) return;
    l2p *l = p->l2;
    l->clean = 1;
    if (l->state == L2_CONTENT && !(last && os_eqz(last->role, "assistant") && last->content.n)) l->state = L2_LOOKING, l->watching = 1;
}
int ag_oparser_thinking_close(const ag_oparser *p, const char *const **out) {
    *out = NULL;
    if (p->kind == P_QWEN35 && p->q.state == Q35_THINKING) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_GEMMA4 && ((g4p *)p->g4)->enabled && !((g4p *)p->g4)->prefill) { *out = G4_KEEP + 1; return 1; }
    if (p->kind == P_MINISTRAL && ((mip *)p->mi)->state == MI_THINKING) { *out = MI_KEEP + 2; return 1; }
    if (p->kind == P_QWEN3 && ((q3p *)p->q3)->state == Q3_THINKING) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_QWEN3VL && ((vlp *)p->vl)->state == VL_THINKING) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_DEEPSEEK && ((dsp *)p->ds)->state == DSP_THINKING) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_OLMO3 && ((o3p *)p->o3)->think && ((o3p *)p->o3)->state != O3_CONTENT) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_NEMO3 && ((n3p *)p->n3)->state == N3_THINKING) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_GLM47 && ((glp *)p->gl)->thinking) { *out = CLOSE_THINK; return 1; }
    if (p->kind == P_LFM2 && !((l2p *)p->l2)->watching && (((l2p *)p->l2)->state == L2_LOOKING || ((l2p *)p->l2)->state == L2_THINKING)) {
        *out = L2_KEEP + 1;
        return 1;
    }
    return 0;
}
int ag_oparser_preserved(const ag_oparser *p, const char *const **out) {
    *out = NULL;
    if (p->kind == P_QWEN35) { *out = QWEN35_KEEP; return 4; }
    if (p->kind == P_QWEN3_CODER) { *out = QWEN35_KEEP + 2; return 2; }
    if (p->kind == P_GEMMA4) { *out = G4_KEEP; return 6; }
    if (p->kind == P_LFM2) { *out = L2_KEEP; return 4; }
    if (p->kind == P_MINISTRAL) { *out = MI_KEEP; return 4; }
    if (p->kind == P_QWEN3) { *out = QWEN35_KEEP; return 4; }
    if (p->kind == P_QWEN3VL) { *out = VL_KEEP; return 3; }
    if (p->kind == P_FUNCTIONGEMMA) { *out = FG_KEEP; return 2; }
    if (p->kind == P_DEEPSEEK) { *out = COGITO_KEEP; return ((dsp *)p->ds)->cogito ? 10 : 8; }
    if (p->kind == P_OLMO3) { if (((o3p *)p->o3)->think) { *out = CLOSE_THINK; return 1; } *out = O3_KEEP; return 2; }
    if (p->kind == P_NEMO3) { *out = QWEN35_KEEP; return 4; }
    if (p->kind == P_GLM47) { *out = GLM_KEEP; return 8; }
    return 0;
}
int ag_oparser_tool_support(const ag_oparser *p) { return p->kind != P_PASS && !(p->kind == P_OLMO3 && ((o3p *)p->o3)->think); }
int ag_oparser_thinking_support(const ag_oparser *p) {
    return p->kind == P_QWEN35 || (p->kind == P_GEMMA4 && ((g4p *)p->g4)->support) || (p->kind == P_LFM2 && ((l2p *)p->l2)->support)
        || (p->kind == P_QWEN3 && ((q3p *)p->q3)->support) || (p->kind == P_QWEN3VL && ((vlp *)p->vl)->support) || p->kind == P_DEEPSEEK
        || (p->kind == P_OLMO3 && ((o3p *)p->o3)->think) || p->kind == P_NEMO3 || p->kind == P_GLM47;
}
void ag_oparser_free(ag_oparser *p) {
    if (!p) return;
    sb_free(&p->c.acc);
    sb_free(&p->q.buf);
    sb_free(&p->q.tool.acc);
    if (p->g4) { sb_free(&((g4p *)p->g4)->buf); free(p->g4); }
    if (p->l2) { sb_free(&((l2p *)p->l2)->buf); free(p->l2); }
    if (p->mi) { sb_free(&((mip *)p->mi)->buf); free(p->mi); }
    if (p->q3) { sb_free(&((q3p *)p->q3)->buf); free(p->q3); }
    if (p->vl) { sb_free(&((vlp *)p->vl)->buf); free(p->vl); }
    if (p->fg) { sb_free(&((fgp *)p->fg)->buf); free(p->fg); }
    if (p->ds) { sb_free(&((dsp *)p->ds)->buf); free(p->ds); }
    if (p->o3) { sb_free(&((o3p *)p->o3)->buf); free(p->o3); }
    if (p->n3) { sb_free(&((n3p *)p->n3)->buf); sb_free(&((n3p *)p->n3)->tool.acc); free(p->n3); }
    if (p->gl) { sb_free(&((glp *)p->gl)->buf); free(p->gl); }
    jarena_free(p->a);
    free(p);
}
