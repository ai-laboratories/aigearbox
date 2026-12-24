#include "yaml.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    size_t len;
    jv *v;
} anchor_t;

typedef struct {
    const char *s;
    size_t n, i;
    jarena *a;
    char *why;
    size_t why_len;
    int failed;
    anchor_t *anch;
    size_t n_anch, cap_anch;
    char *tmp;
    size_t tmp_n, tmp_cap;
} yp;

static jv *node_at(yp *p, int col, int parent);
static jv *block(yp *p, int parent);
static jv *flow_node(yp *p);

static int line_of(const yp *p, size_t i) {
    int l = 1;
    for (size_t k = 0; k < i && k < p->n; k++) l += p->s[k] == '\n';
    return l;
}

static jv *fail(yp *p, const char *what) {
    if (!p->failed) {
        p->failed = 1;
        snprintf(p->why, p->why_len, "the YAML at line %d: %s", line_of(p, p->i), what);
    }
    return jv_none();
}

static int ch(const yp *p, size_t i) { return i < p->n ? (unsigned char)p->s[i] : 0; }
static int is_eol_at(const yp *p, size_t i) { return i >= p->n || p->s[i] == '\n' || (p->s[i] == '\r' && ch(p, i + 1) == '\n'); }
static int is_space(int c) { return c == ' ' || c == '\t'; }
static int is_blank_or_end(const yp *p, size_t i) { return is_eol_at(p, i) || is_space(ch(p, i)); }

static size_t line_start(const yp *p, size_t i) {
    while (i > 0 && p->s[i - 1] != '\n') i--;
    return i;
}
static int col_of(const yp *p, size_t i) { return (int)(i - line_start(p, i)); }

static void skip_sp(yp *p) {
    while (is_space(ch(p, p->i))) p->i++;
}
static void to_eol(yp *p) {
    while (p->i < p->n && p->s[p->i] != '\n') p->i++;
}
static void next_line(yp *p) {
    to_eol(p);
    if (p->i < p->n) p->i++;
}
static void end_line(yp *p) {
    skip_sp(p);
    if (ch(p, p->i) == '#' || is_eol_at(p, p->i)) {
        next_line(p);
        return;
    }
    fail(p, "something after a value on its line");
}
static int at_end(const yp *p) {
    size_t i = p->i;
    while (is_space(ch(p, i))) i++;
    return is_eol_at(p, i) || ch(p, i) == '#';
}

static int peek_indent(yp *p) {
    for (;;) {
        if (p->i >= p->n) return -1;
        size_t j = p->i;
        while (ch(p, j) == ' ') j++;
        const int c = ch(p, j);
        const int sp = (int)(j - p->i);
        if (is_eol_at(p, j) || c == '#' || (sp == 0 && c == '%') ||
            (sp == 0 && ((!strncmp(p->s + j, "---", 3) || !strncmp(p->s + j, "...", 3)) && is_blank_or_end(p, j + 3)))) {
            next_line(p);
            continue;
        }
        return sp;
    }
}

static void tmp_reset(yp *p) { p->tmp_n = 0; }
static void tmp_add(yp *p, const char *s, size_t n) {
    if (p->tmp_n + n + 1 > p->tmp_cap) {
        size_t c = p->tmp_cap ? p->tmp_cap : 256;
        while (c < p->tmp_n + n + 1) c *= 2;
        p->tmp = realloc(p->tmp, c);
        p->tmp_cap = c;
    }
    memcpy(p->tmp + p->tmp_n, s, n);
    p->tmp_n += n;
}
static void tmp_c(yp *p, char c) { tmp_add(p, &c, 1); }
static void tmp_utf8(yp *p, unsigned long cp) {
    char b[4];
    if (cp < 0x80) { tmp_c(p, (char)cp); return; }
    if (cp < 0x800) { b[0] = (char)(0xC0 | (cp >> 6)); b[1] = (char)(0x80 | (cp & 0x3F)); tmp_add(p, b, 2); return; }
    if (cp < 0x10000) {
        b[0] = (char)(0xE0 | (cp >> 12)); b[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); b[2] = (char)(0x80 | (cp & 0x3F));
        tmp_add(p, b, 3);
        return;
    }
    b[0] = (char)(0xF0 | (cp >> 18)); b[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); b[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    b[3] = (char)(0x80 | (cp & 0x3F));
    tmp_add(p, b, 4);
}
static jv *tmp_str(yp *p) { return jv_str(p->a, p->tmp ? p->tmp : "", p->tmp_n); }

static void anchor_set(yp *p, const char *name, size_t len, jv *v) {
    for (size_t k = 0; k < p->n_anch; k++)
        if (p->anch[k].len == len && !memcmp(p->anch[k].name, name, len)) { p->anch[k].v = v; return; }
    if (p->n_anch == p->cap_anch) {
        p->cap_anch = p->cap_anch ? p->cap_anch * 2 : 32;
        p->anch = realloc(p->anch, sizeof(anchor_t) * p->cap_anch);
    }
    p->anch[p->n_anch++] = (anchor_t){name, len, v};
}

static jv *alias(yp *p) {
    const size_t s = ++p->i;
    while (p->i < p->n && !is_blank_or_end(p, p->i) && !strchr(",[]{}", p->s[p->i])) p->i++;
    for (size_t k = p->n_anch; k-- > 0;)
        if (p->anch[k].len == p->i - s && !memcmp(p->anch[k].name, p->s + s, p->i - s)) return p->anch[k].v;
    return fail(p, "an alias to no anchor");
}

static int all_digits(const char *s, size_t n, const char *set) {
    if (!n) return 0;
    for (size_t k = 0; k < n; k++)
        if (!strchr(set, s[k])) return 0;
    return 1;
}

static jv *resolve(yp *p, const char *s, size_t n) {
#define IS(lit) (n == sizeof(lit) - 1 && !memcmp(s, lit, n))
    if (!n || IS("~") || IS("null") || IS("Null") || IS("NULL")) return jv_none();
    if (IS("true") || IS("True") || IS("TRUE")) return jv_bool(1);
    if (IS("false") || IS("False") || IS("FALSE")) return jv_bool(0);
    if (IS(".inf") || IS(".Inf") || IS(".INF") || IS("+.inf") || IS("+.Inf") || IS("+.INF")) return jv_float(p->a, INFINITY);
    if (IS("-.inf") || IS("-.Inf") || IS("-.INF")) return jv_float(p->a, -INFINITY);
    if (IS(".nan") || IS(".NaN") || IS(".NAN")) return jv_float(p->a, NAN);
#undef IS
    char buf[64];
    if (n < sizeof(buf)) {
        memcpy(buf, s, n);
        buf[n] = 0;
        const size_t sg = (s[0] == '-' || s[0] == '+');
        if (all_digits(s + sg, n - sg, "0123456789")) return jv_int(p->a, strtoll(buf, NULL, 10));
        if (n > 2 && s[0] == '0' && s[1] == 'o' && all_digits(s + 2, n - 2, "01234567")) return jv_int(p->a, strtoll(buf + 2, NULL, 8));
        if (n > 2 && s[0] == '0' && s[1] == 'x' && all_digits(s + 2, n - 2, "0123456789abcdefABCDEF")) return jv_int(p->a, strtoll(buf + 2, NULL, 16));
        size_t k = sg, d1 = 0, d2 = 0;
        while (k < n && s[k] >= '0' && s[k] <= '9') k++, d1++;
        int dot = 0;
        if (k < n && s[k] == '.') {
            dot = 1;
            k++;
            while (k < n && s[k] >= '0' && s[k] <= '9') k++, d2++;
        }
        int ok = (d1 > 0 || d2 > 0);
        int ex = 0;
        if (ok && k < n && (s[k] == 'e' || s[k] == 'E')) {
            ex = 1;
            k++;
            if (k < n && (s[k] == '-' || s[k] == '+')) k++;
            size_t de = 0;
            while (k < n && s[k] >= '0' && s[k] <= '9') k++, de++;
            ok = de > 0;
        }
        if (ok && k == n && (dot || ex)) return jv_float(p->a, strtod(buf, NULL));
    }
    return jv_str(p->a, s, n);
}

static jv *dquoted(yp *p) {
    p->i++;
    tmp_reset(p);
    for (;;) {
        if (p->i >= p->n) return fail(p, "a \" text never closed");
        const char c = p->s[p->i];
        if (c == '"') { p->i++; break; }
        if (c == '\\') {
            const char e = (char)ch(p, p->i + 1);
            p->i += 2;
            switch (e) {
                case 'n': tmp_c(p, '\n'); break;
                case 't': case '\t': tmp_c(p, '\t'); break;
                case 'r': tmp_c(p, '\r'); break;
                case '0': tmp_c(p, '\0'); break;
                case 'a': tmp_c(p, '\a'); break;
                case 'b': tmp_c(p, '\b'); break;
                case 'e': tmp_c(p, 0x1b); break;
                case 'f': tmp_c(p, '\f'); break;
                case 'v': tmp_c(p, '\v'); break;
                case ' ': tmp_c(p, ' '); break;
                case '"': tmp_c(p, '"'); break;
                case '/': tmp_c(p, '/'); break;
                case '\\': tmp_c(p, '\\'); break;
                case 'N': tmp_utf8(p, 0x85); break;
                case '_': tmp_utf8(p, 0xA0); break;
                case 'L': tmp_utf8(p, 0x2028); break;
                case 'P': tmp_utf8(p, 0x2029); break;
                case 'x': case 'u': case 'U': {
                    const int len = e == 'x' ? 2 : e == 'u' ? 4 : 8;
                    char hx[9] = {0};
                    for (int k = 0; k < len; k++) hx[k] = (char)ch(p, p->i + (size_t)k);
                    if (!all_digits(hx, (size_t)len, "0123456789abcdefABCDEF")) return fail(p, "a bad \\x, \\u or \\U escape");
                    p->i += (size_t)len;
                    tmp_utf8(p, strtoul(hx, NULL, 16));
                    break;
                }
                case '\r': case '\n':
                    if (e == '\r' && ch(p, p->i) == '\n') p->i++;
                    while (is_space(ch(p, p->i))) p->i++;
                    break;
                default: return fail(p, "an unknown escape in a \" text");
            }
            continue;
        }
        if (c == '\n' || c == '\r') {
            while (p->tmp_n && is_space(p->tmp[p->tmp_n - 1])) p->tmp_n--;
            int empties = 0;
            next_line(p);
            for (;;) {
                while (is_space(ch(p, p->i))) p->i++;
                if (p->i < p->n && (p->s[p->i] == '\n' || p->s[p->i] == '\r')) { empties++; next_line(p); continue; }
                break;
            }
            if (empties) for (int k = 0; k < empties; k++) tmp_c(p, '\n');
            else tmp_c(p, ' ');
            continue;
        }
        tmp_c(p, c);
        p->i++;
    }
    return tmp_str(p);
}

static jv *squoted(yp *p) {
    p->i++;
    tmp_reset(p);
    for (;;) {
        if (p->i >= p->n) return fail(p, "a ' text never closed");
        const char c = p->s[p->i];
        if (c == '\'') {
            if (ch(p, p->i + 1) == '\'') { tmp_c(p, '\''); p->i += 2; continue; }
            p->i++;
            break;
        }
        if (c == '\n' || c == '\r') {
            while (p->tmp_n && is_space(p->tmp[p->tmp_n - 1])) p->tmp_n--;
            int empties = 0;
            next_line(p);
            for (;;) {
                while (is_space(ch(p, p->i))) p->i++;
                if (p->i < p->n && (p->s[p->i] == '\n' || p->s[p->i] == '\r')) { empties++; next_line(p); continue; }
                break;
            }
            if (empties) for (int k = 0; k < empties; k++) tmp_c(p, '\n');
            else tmp_c(p, ' ');
            continue;
        }
        tmp_c(p, c);
        p->i++;
    }
    return tmp_str(p);
}

static jv *block_text(yp *p, int parent) {
    const char style = p->s[p->i++];
    int chomp = 0, explicit_ind = 0;
    for (int k = 0; k < 2; k++) {
        const int c = ch(p, p->i);
        if (c == '-' || c == '+') { chomp = c == '-' ? -1 : 1; p->i++; }
        else if (c >= '1' && c <= '9') { explicit_ind = c - '0'; p->i++; }
    }
    end_line(p);
    if (p->failed) return jv_none();
    int ci = explicit_ind ? (parent < 0 ? 0 : parent) + explicit_ind : -1;
    if (ci < 0) {
        size_t j = p->i;
        int most = 0;
        for (;;) {
            size_t k = j;
            while (ch(p, k) == ' ') k++;
            if (k >= p->n) { ci = parent + 1; break; }
            if (is_eol_at(p, k)) {
                if ((int)(k - j) > most) most = (int)(k - j);
                j = k;
                while (j < p->n && p->s[j] != '\n') j++;
                if (j < p->n) j++;
                continue;
            }
            ci = (int)(k - j);
            break;
        }
        if (ci <= parent) ci = parent + 1;
    }
    tmp_reset(p);
    int lines = 0, empties = 0, prev_more = 0;
    for (;;) {
        if (p->i >= p->n) break;
        size_t k = p->i;
        while (ch(p, k) == ' ') k++;
        const int sp = (int)(k - p->i);
        if (is_eol_at(p, k)) {
            if (sp > ci && style == '|') {
                for (int e = 0; e < empties + (lines ? 1 : 0); e++) tmp_c(p, '\n');
                tmp_add(p, p->s + p->i + ci, (size_t)(sp - ci));
                empties = 0;
                lines++;
                prev_more = 1;
            } else {
                empties++;
            }
            next_line(p);
            continue;
        }
        if (sp < ci) break;
        const size_t cs = p->i + (size_t)ci;
        size_t ce = cs;
        while (ce < p->n && p->s[ce] != '\n') ce++;
        size_t ce2 = ce;
        if (ce2 > cs && p->s[ce2 - 1] == '\r') ce2--;
        const int more = is_space(ch(p, cs));
        if (lines) {
            if (style == '|' || more || prev_more) {
                for (int e = 0; e < empties + 1; e++) tmp_c(p, '\n');
            } else if (empties) {
                for (int e = 0; e < empties; e++) tmp_c(p, '\n');
            } else {
                tmp_c(p, ' ');
            }
        } else {
            for (int e = 0; e < empties; e++) tmp_c(p, '\n');
        }
        tmp_add(p, p->s + cs, ce2 - cs);
        lines++;
        empties = 0;
        prev_more = more;
        p->i = ce;
        if (p->i < p->n) p->i++;
    }
    if (lines) {
        if (chomp == 0) tmp_c(p, '\n');
        else if (chomp == 1) for (int e = 0; e < empties + 1; e++) tmp_c(p, '\n');
    } else if (chomp == 1) {
        for (int e = 0; e < empties; e++) tmp_c(p, '\n');
    }
    p->i = line_start(p, p->i < p->n ? p->i : p->n);
    return tmp_str(p);
}

static jv *plain(yp *p, int parent) {
    tmp_reset(p);
    int multi = 0;
    for (;;) {
        const size_t s = p->i;
        while (p->i < p->n && !is_eol_at(p, p->i) && !(p->s[p->i] == '#' && p->i > s && is_space(p->s[p->i - 1]))) p->i++;
        size_t e = p->i;
        while (e > s && is_space(p->s[e - 1])) e--;
        tmp_add(p, p->s + s, e - s);
        const int commented = ch(p, p->i) == '#';
        next_line(p);
        if (commented) break;
        const size_t save = p->i;
        int empties = 0;
        for (;;) {
            if (p->i >= p->n) break;
            size_t k = p->i;
            while (ch(p, k) == ' ') k++;
            if (is_eol_at(p, k)) { empties++; next_line(p); continue; }
            break;
        }
        size_t k = p->i;
        while (ch(p, k) == ' ') k++;
        if (p->i >= p->n || (int)(k - p->i) <= parent || ch(p, k) == '#') {
            p->i = save;
            break;
        }
        multi = 1;
        if (empties) for (int x = 0; x < empties; x++) tmp_c(p, '\n');
        else tmp_c(p, ' ');
        p->i = k;
    }
    return multi ? tmp_str(p) : resolve(p, p->tmp ? p->tmp : "", p->tmp_n);
}

static void flow_ws(yp *p) {
    for (;;) {
        const int c = ch(p, p->i);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p->i++; continue; }
        if (c == '#') { to_eol(p); continue; }
        break;
    }
}

static jv *flow_plain(yp *p) {
    const size_t s = p->i;
    for (;;) {
        const int c = ch(p, p->i);
        if (!c || c == '\n' || c == '\r' || strchr(",[]{}", c)) break;
        if (c == ':' && (is_blank_or_end(p, p->i + 1) || strchr(",[]{}", ch(p, p->i + 1)))) break;
        if (c == '#' && p->i > s && is_space(p->s[p->i - 1])) break;
        p->i++;
    }
    size_t e = p->i;
    while (e > s && is_space(p->s[e - 1])) e--;
    return resolve(p, p->s + s, e - s);
}

static jv *flow_node(yp *p) {
    flow_ws(p);
    const int c = ch(p, p->i);
    const char *anchor = NULL;
    size_t anchor_len = 0;
    if (c == '&') {
        const size_t s = ++p->i;
        while (p->i < p->n && !is_blank_or_end(p, p->i) && !strchr(",[]{}", p->s[p->i])) p->i++;
        anchor = p->s + s;
        anchor_len = p->i - s;
        flow_ws(p);
    }
    while (ch(p, p->i) == '!') {
        while (p->i < p->n && !is_blank_or_end(p, p->i)) p->i++;
        flow_ws(p);
    }
    jv *v;
    const int d = ch(p, p->i);
    if (d == '[') {
        p->i++;
        v = jv_list(p->a);
        for (;;) {
            flow_ws(p);
            if (ch(p, p->i) == ']') { p->i++; break; }
            jv *item = flow_node(p);
            if (p->failed) return jv_none();
            flow_ws(p);
            if (ch(p, p->i) == ':') {
                p->i++;
                jv *m = jv_map(p->a);
                jv *val = flow_node(p);
                if (item->t == J_STR) {
                    char *k = strndup(item->u.s.s, item->u.s.n);
                    jv_set(p->a, m, k, val);
                    free(k);
                }
                item = m;
                flow_ws(p);
            }
            jv_push(p->a, v, item);
            if (ch(p, p->i) == ',') { p->i++; continue; }
            if (ch(p, p->i) == ']') { p->i++; break; }
            return fail(p, "a flow list not closed");
        }
    } else if (d == '{') {
        p->i++;
        v = jv_map(p->a);
        for (;;) {
            flow_ws(p);
            if (ch(p, p->i) == '}') { p->i++; break; }
            jv *key = flow_node(p);
            if (p->failed) return jv_none();
            flow_ws(p);
            jv *val = jv_none();
            if (ch(p, p->i) == ':') {
                p->i++;
                flow_ws(p);
                if (ch(p, p->i) != ',' && ch(p, p->i) != '}') val = flow_node(p);
            }
            char kb[64];
            if (key->t == J_INT) snprintf(kb, sizeof(kb), "%lld", key->u.i);
            else if (key->t == J_BOOL) snprintf(kb, sizeof(kb), "%s", key->u.b ? "true" : "false");
            else snprintf(kb, sizeof(kb), "null");
            char *ks = key->t == J_STR ? strndup(key->u.s.s, key->u.s.n) : strdup(kb);
            jv_set(p->a, v, ks, val);
            free(ks);
            flow_ws(p);
            if (ch(p, p->i) == ',') { p->i++; continue; }
            if (ch(p, p->i) == '}') { p->i++; break; }
            return fail(p, "a flow map not closed");
        }
    } else if (d == '"') {
        v = dquoted(p);
    } else if (d == '\'') {
        v = squoted(p);
    } else if (d == '*') {
        v = alias(p);
    } else {
        v = flow_plain(p);
    }
    if (anchor) anchor_set(p, anchor, anchor_len, v);
    return v;
}

static int key_line(const yp *p) {
    size_t i = p->i;
    if (ch(p, i) == '!') {
        while (i < p->n && !is_blank_or_end(p, i)) i++;
        while (is_space(ch(p, i))) i++;
    }
    const int c = ch(p, i);
    if (!c || strchr("[]{}&*|>%@`", c) || (c == '-' && is_blank_or_end(p, i + 1)) || (c == '?' && is_blank_or_end(p, i + 1))) return 0;
    if (c == '"' || c == '\'') {
        i++;
        while (i < p->n && p->s[i] != '\n') {
            if (p->s[i] == '\\' && c == '"') { i += 2; continue; }
            if (p->s[i] == c) {
                if (c == '\'' && ch(p, i + 1) == '\'') { i += 2; continue; }
                break;
            }
            i++;
        }
        i++;
        while (is_space(ch(p, i))) i++;
        return ch(p, i) == ':' && is_blank_or_end(p, i + 1);
    }
    for (; i < p->n && !is_eol_at(p, i); i++) {
        if (p->s[i] == ':' && is_blank_or_end(p, i + 1)) return 1;
        if (p->s[i] == '#' && i > p->i && is_space(p->s[i - 1])) return 0;
    }
    return 0;
}

static jv *read_key(yp *p) {
    if (ch(p, p->i) == '!') {
        while (p->i < p->n && !is_blank_or_end(p, p->i)) p->i++;
        skip_sp(p);
    }
    jv *k;
    if (ch(p, p->i) == '"') k = dquoted(p);
    else if (ch(p, p->i) == '\'') k = squoted(p);
    else {
        const size_t s = p->i;
        while (p->i < p->n && !(p->s[p->i] == ':' && is_blank_or_end(p, p->i + 1))) p->i++;
        size_t e = p->i;
        while (e > s && is_space(p->s[e - 1])) e--;
        k = jv_str(p->a, p->s + s, e - s);
    }
    skip_sp(p);
    if (ch(p, p->i) != ':') return fail(p, "a key with no ':'");
    p->i++;
    return k;
}

static jv *value_inline(yp *p, int col, int parent) {
    const char *anchor = NULL;
    size_t anchor_len = 0;
    for (;;) {
        skip_sp(p);
        const int c = ch(p, p->i);
        if (c == '&') {
            const size_t s = ++p->i;
            while (p->i < p->n && !is_blank_or_end(p, p->i)) p->i++;
            anchor = p->s + s;
            anchor_len = p->i - s;
        } else if (c == '!') {
            while (p->i < p->n && !is_blank_or_end(p, p->i)) p->i++;
        } else {
            break;
        }
    }
    jv *v;
    if (at_end(p)) {
        next_line(p);
        const size_t save = p->i;
        const int ind = peek_indent(p);
        if (ind == col && ch(p, p->i + (size_t)ind) == '-' && is_blank_or_end(p, p->i + (size_t)ind + 1)) {
            p->i += (size_t)ind;
            v = node_at(p, ind, parent);
        } else {
            p->i = save;
            v = block(p, parent);
        }
    } else {
        const int c = ch(p, p->i);
        if (c == '*') { v = alias(p); end_line(p); }
        else if (c == '|' || c == '>') v = block_text(p, parent);
        else if (c == '"') { v = dquoted(p); end_line(p); }
        else if (c == '\'') { v = squoted(p); end_line(p); }
        else if (c == '[' || c == '{') { v = flow_node(p); end_line(p); }
        else v = plain(p, parent);
    }
    if (anchor) anchor_set(p, anchor, anchor_len, v);
    return v;
}

static jv *map_at(yp *p, int col) {
    jv *own = jv_map(p->a);
    jv **merges = NULL;
    size_t n_merges = 0;
    for (;;) {
        jv *key = read_key(p);
        if (p->failed) break;
        jv *val = value_inline(p, col, col);
        if (p->failed) break;
        if (key->u.s.n == 2 && !memcmp(key->u.s.s, "<<", 2)) {
            if (val->t == J_MAP) {
                merges = realloc(merges, sizeof(jv *) * (n_merges + 1));
                merges[n_merges++] = val;
            } else if (val->t == J_LIST) {
                for (size_t k = 0; k < val->u.l.n; k++) {
                    if (val->u.l.a[k]->t != J_MAP) continue;
                    merges = realloc(merges, sizeof(jv *) * (n_merges + 1));
                    merges[n_merges++] = val->u.l.a[k];
                }
            }
        } else {
            char *ks = strndup(key->u.s.s, key->u.s.n);
            jv_set(p->a, own, ks, val);
            free(ks);
        }
        const size_t save = p->i;
        const int ind = peek_indent(p);
        if (ind != col) { p->i = save; break; }
        p->i += (size_t)ind;
        if (!key_line(p)) { p->i = line_start(p, p->i); break; }
    }
    if (!n_merges) return own;
    jv *m = jv_map(p->a);
    for (size_t k = n_merges; k-- > 0;)
        for (size_t e = 0; e < merges[k]->u.m.n; e++) {
            char *ks = strndup(merges[k]->u.m.k[e]->u.s.s, merges[k]->u.m.k[e]->u.s.n);
            jv_set(p->a, m, ks, merges[k]->u.m.v[e]);
            free(ks);
        }
    for (size_t e = 0; e < own->u.m.n; e++) {
        char *ks = strndup(own->u.m.k[e]->u.s.s, own->u.m.k[e]->u.s.n);
        jv_set(p->a, m, ks, own->u.m.v[e]);
        free(ks);
    }
    free(merges);
    return m;
}

static jv *seq_at(yp *p, int col) {
    jv *l = jv_list(p->a);
    for (;;) {
        p->i++;
        skip_sp(p);
        jv *item;
        if (at_end(p)) {
            next_line(p);
            item = block(p, col);
        } else {
            item = node_at(p, col_of(p, p->i), col);
        }
        if (p->failed) break;
        jv_push(p->a, l, item);
        const size_t save = p->i;
        const int ind = peek_indent(p);
        if (ind != col || ch(p, p->i + (size_t)ind) != '-' || !is_blank_or_end(p, p->i + (size_t)ind + 1)) {
            p->i = save;
            break;
        }
        p->i += (size_t)ind;
    }
    return l;
}

static jv *node_at(yp *p, int col, int parent) {
    const int c = ch(p, p->i);
    if (c == '-' && is_blank_or_end(p, p->i + 1)) return seq_at(p, col);
    if (key_line(p)) return map_at(p, col);
    return value_inline(p, col, parent);
}

static jv *block(yp *p, int parent) {
    const int ind = peek_indent(p);
    if (ind < 0 || ind <= parent) return jv_none();
    p->i += (size_t)ind;
    return node_at(p, ind, parent);
}

jv *yaml_parse(jarena *a, const char *s, size_t n, char *why, size_t why_len) {
    yp p = {.s = s, .n = n, .a = a, .why = why, .why_len = why_len};
    if (n >= 3 && !memcmp(s, "\xEF\xBB\xBF", 3)) p.i = 3;
    jv *v = block(&p, -1);
    if (!p.failed && peek_indent(&p) >= 0) fail(&p, "something past the document's end (an indent out of place?)");
    free(p.anch);
    free(p.tmp);
    return p.failed ? NULL : v;
}

typedef struct {
    char *s;
    size_t n, cap;
} ob_t;

static void ob_add(ob_t *o, const char *s, size_t n) {
    if (o->n + n + 1 > o->cap) {
        size_t c = o->cap ? o->cap : 1024;
        while (c < o->n + n + 1) c *= 2;
        o->s = realloc(o->s, c);
        o->cap = c;
    }
    memcpy(o->s + o->n, s, n);
    o->n += n;
    o->s[o->n] = 0;
}
static void ob_puts(ob_t *o, const char *s) { ob_add(o, s, strlen(s)); }
static void ob_indent(ob_t *o, int n) {
    for (int i = 0; i < n; i++) ob_add(o, " ", 1);
}

static int is_letter(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
static int is_digit(int c) { return c >= '0' && c <= '9'; }

static int key_less(const jv *ka, const jv *kb) {
    const unsigned char *a = (const unsigned char *)ka->u.s.s, *b = (const unsigned char *)kb->u.s.s;
    const size_t na = ka->u.s.n, nb = kb->u.s.n;
    int digits = 0;
    for (size_t i = 0; i < na && i < nb; i++) {
        if (a[i] == b[i]) { digits = is_digit(a[i]); continue; }
        const int al = is_letter(a[i]), bl = is_letter(b[i]);
        if (al && bl) return a[i] < b[i];
        if (al || bl) return digits ? al : bl;
        long long an = 0, bn = 0;
        if (a[i] == '0' || b[i] == '0')
            for (size_t j = i; j-- > 0 && is_digit(a[j]);)
                if (a[j] != '0') { an = 1, bn = 1; break; }
        size_t ai = i, bi = i;
        for (; ai < na && is_digit(a[ai]); ai++) an = an * 10 + (a[ai] - '0');
        for (; bi < nb && is_digit(b[bi]); bi++) bn = bn * 10 + (b[bi] - '0');
        if (an != bn) return an < bn;
        if (ai != bi) return ai < bi;
        return a[i] < b[i];
    }
    return na < nb;
}

static void go_float(double f, char out[40]) {
    if (isnan(f)) { snprintf(out, 40, ".nan"); return; }
    if (isinf(f)) { snprintf(out, 40, f > 0 ? ".inf" : "-.inf"); return; }
    if (f == 0) { snprintf(out, 40, signbit(f) ? "-0" : "0"); return; }
    char e[40];
    int prec = 1;
    for (; prec <= 17; prec++) {
        snprintf(e, sizeof(e), "%.*e", prec - 1, f);
        if (strtod(e, NULL) == f) break;
    }
    const char *ep = strchr(e, 'e');
    const int exp = atoi(ep + 1);
    if (exp < -4 || exp >= 6) {
        char mant[40];
        snprintf(mant, sizeof(mant), "%.*s", (int)(ep - e), e);
        if (strchr(mant, '.')) {
            size_t m = strlen(mant);
            while (m > 1 && mant[m - 1] == '0') mant[--m] = 0;
            if (mant[m - 1] == '.') mant[--m] = 0;
        }
        snprintf(out, 40, "%se%c%02d", mant, exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
        return;
    }
    const int decimals = prec - 1 - exp;
    snprintf(out, 40, "%.*f", decimals > 0 ? decimals : 0, f);
}

static int text_style(yp *p, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s[i] == '\n') return 3;
    jv *r = resolve(p, s, n);
    if (r->t != J_STR) return 2;
    static const char *old[] = {"y", "Y", "yes", "Yes", "YES", "n", "N", "no", "No", "NO", "on", "On", "ON", "off", "Off", "OFF"};
    for (size_t k = 0; k < sizeof(old) / sizeof(*old); k++)
        if (strlen(old[k]) == n && !memcmp(old[k], s, n)) return 2;
    int plain = 1, single = 1;
    if ((n >= 3 && (!memcmp(s, "---", 3) || !memcmp(s, "...", 3)))) plain = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        const int next_ws = i + 1 >= n || s[i + 1] == ' ' || s[i + 1] == '\t';
        const int prev_ws = i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t');
        if (c < 0x20 && c != '\t') { plain = 0; single = 0; }
        if (c == 0x7f) { plain = 0; single = 0; }
        if (i == 0) {
            if (strchr("#,[]{}&*!|>'\"%@`", c)) plain = 0;
            if ((c == '?' || c == ':' || c == '-') && next_ws) plain = 0;
        } else {
            if (c == ':' && next_ws) plain = 0;
            if (c == '#' && prev_ws) plain = 0;
        }
    }
    if (n && (s[0] == ' ' || s[n - 1] == ' ' || s[0] == '\t' || s[n - 1] == '\t')) plain = 0;
    if (plain) return 0;
    return single ? 1 : 2;
}

static void put_text(yp *p, ob_t *o, const char *s, size_t n, int indent) {
    const int st = text_style(p, s, n);
    if (st == 0) { ob_add(o, s, n); return; }
    if (st == 1) {
        ob_puts(o, "'");
        for (size_t i = 0; i < n; i++) {
            if (s[i] == '\'') ob_puts(o, "''");
            else ob_add(o, s + i, 1);
        }
        ob_puts(o, "'");
        return;
    }
    if (st == 3) {
        const int ends = n && s[n - 1] == '\n';
        const int keep = n > 1 && ends && s[n - 2] == '\n';
        ob_puts(o, keep ? "|+" : ends ? "|" : "|-");
        if (n && s[0] == ' ') { char d[4]; snprintf(d, sizeof(d), "%d", 4); ob_puts(o, d); }
        size_t i = 0;
        const size_t end = ends ? n - 1 : n;
        while (i <= end) {
            size_t j = i;
            while (j < end && s[j] != '\n') j++;
            ob_puts(o, "\n");
            if (j > i) { ob_indent(o, indent); ob_add(o, s + i, j - i); }
            if (j >= end) break;
            i = j + 1;
        }
        return;
    }
    ob_puts(o, "\"");
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        char b[8];
        switch (c) {
            case '"': ob_puts(o, "\\\""); break;
            case '\\': ob_puts(o, "\\\\"); break;
            case '\t': ob_puts(o, "\\t"); break;
            case '\r': ob_puts(o, "\\r"); break;
            case '\0': ob_puts(o, "\\0"); break;
            default:
                if (c < 0x20 || c == 0x7f) { snprintf(b, sizeof(b), "\\x%02X", c); ob_puts(o, b); }
                else ob_add(o, s + i, 1);
        }
    }
    ob_puts(o, "\"");
}

static void put_scalar(yp *p, ob_t *o, const jv *v, int indent) {
    char b[48];
    switch (v->t) {
        case J_NONE: case J_UNDEF: ob_puts(o, "null"); break;
        case J_BOOL: ob_puts(o, v->u.b ? "true" : "false"); break;
        case J_INT: snprintf(b, sizeof(b), "%lld", v->u.i); ob_puts(o, b); break;
        case J_FLOAT: go_float(v->u.f, b); ob_puts(o, b); break;
        case J_STR: put_text(p, o, v->u.s.s, v->u.s.n, indent); break;
        default: ob_puts(o, "null");
    }
}

static int is_coll(const jv *v) { return (v->t == J_MAP && v->u.m.n) || (v->t == J_LIST && v->u.l.n); }

static void put_node(yp *p, ob_t *o, const jv *v, int indent, int sorted);

static void put_map(yp *p, ob_t *o, const jv *v, int indent, int sorted, int first_inline) {
    size_t n = v->u.m.n;
    size_t *ord = malloc(sizeof(size_t) * (n ? n : 1));
    for (size_t i = 0; i < n; i++) ord[i] = i;
    if (sorted)
        for (size_t i = 1; i < n; i++)
            for (size_t j = i; j > 0 && key_less(v->u.m.k[ord[j]], v->u.m.k[ord[j - 1]]); j--) {
                const size_t t = ord[j];
                ord[j] = ord[j - 1];
                ord[j - 1] = t;
            }
    for (size_t e = 0; e < n; e++) {
        const jv *k = v->u.m.k[ord[e]], *val = v->u.m.v[ord[e]];
        if (!(first_inline && e == 0)) ob_indent(o, indent);
        put_text(p, o, k->u.s.s, k->u.s.n, indent + 4);
        ob_puts(o, ":");
        if (is_coll(val)) {
            ob_puts(o, "\n");
            put_node(p, o, val, indent + 4, sorted);
        } else {
            ob_puts(o, " ");
            if (val->t == J_MAP) ob_puts(o, "{}");
            else if (val->t == J_LIST) ob_puts(o, "[]");
            else put_scalar(p, o, val, indent + 4);
            ob_puts(o, "\n");
        }
    }
    free(ord);
}

static void put_node(yp *p, ob_t *o, const jv *v, int indent, int sorted) {
    if (v->t == J_MAP && v->u.m.n) { put_map(p, o, v, indent, sorted, 0); return; }
    if (v->t == J_LIST && v->u.l.n) {
        for (size_t i = 0; i < v->u.l.n; i++) {
            const jv *it = v->u.l.a[i];
            ob_indent(o, indent);
            ob_puts(o, "- ");
            if (it->t == J_MAP && it->u.m.n) put_map(p, o, it, indent + 2, sorted, 1);
            else if (it->t == J_LIST && it->u.l.n) { ob_puts(o, "\n"); put_node(p, o, it, indent + 4, sorted); }
            else {
                if (it->t == J_MAP) ob_puts(o, "{}");
                else if (it->t == J_LIST) ob_puts(o, "[]");
                else put_scalar(p, o, it, indent + 2);
                ob_puts(o, "\n");
            }
        }
        return;
    }
    ob_indent(o, indent);
    if (v->t == J_MAP) ob_puts(o, "{}");
    else if (v->t == J_LIST) ob_puts(o, "[]");
    else put_scalar(p, o, v, indent);
    ob_puts(o, "\n");
}

char *yaml_dump(jarena *a, const jv *v, int sorted, size_t *len) {
    yp p = {.a = a};
    ob_t o = {0};
    put_node(&p, &o, v, 0, sorted);
    jv *s = jv_str(a, o.s ? o.s : "", o.n);
    free(o.s);
    if (len) *len = s->u.s.n;
    return (char *)s->u.s.s;
}
