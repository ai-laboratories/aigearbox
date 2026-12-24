#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"
#include "direct_calls.h"
#include "jinja.h"

static int opens_call(const char *t, size_t n) {
    if (!n || n > 48 || memchr(t, '/', n)) return 0;
    if (n >= 3 && t[0] == '<' && t[1] != '|' && t[n - 2] == '|' && t[n - 1] == '>') return 0;
    char w[64];
    size_t k = 0;
    for (size_t i = 0; i < n && k < sizeof(w) - 1; i++)
        if (!(t[i] & 0x80) && isalpha((unsigned char)t[i])) w[k++] = (char)tolower((unsigned char)t[i]);
    w[k] = 0;
    static const char *const no[] = {"end", "result", "response", "output", "argument", "args", "sep", "delim"};
    for (size_t i = 0; i < sizeof(no) / sizeof(*no); i++)
        if (strstr(w, no[i])) return 0;
    static const char *const yes[] = {"toolcall", "functioncall", "pythonstart", "pythontag", "startaction"};
    for (size_t i = 0; i < sizeof(yes) / sizeof(*yes); i++)
        if (strstr(w, yes[i])) return 1;
    return 0;
}

int ag_direct_markers(const struct ag_model *m, jarena *a, const char ***text, size_t **len, int32_t **id) {
    const int nv = ag_model_n_vocab(m);
    int n = 0, cap = 8;
    const char **t = jarena_alloc(a, sizeof(char *) * (size_t)cap);
    size_t *l = jarena_alloc(a, sizeof(size_t) * (size_t)cap);
    int32_t *d = jarena_alloc(a, sizeof(int32_t) * (size_t)cap);
    for (int32_t i = 0; i < nv && n < cap; i++) {
        const char *s;
        size_t sl;
        const int ty = ag_token_type(m, i, &s, &sl);
        if ((ty != 3 && ty != 4) || !opens_call(s, sl)) continue;
        int seen = 0;
        for (int j = 0; j < n && !seen; j++) seen = l[j] == sl && !memcmp(t[j], s, sl);
        if (seen) continue;
        t[n] = jarena_strndup(a, s, sl), l[n] = sl, d[n] = i;
        n++;
    }
    *text = t, *len = l, *id = d;
    return n;
}

enum { LOOK, CALL, PASS };

struct ag_direct {
    const char *const *names;
    const size_t *name_len;
    int n_names;
    const char *const *mk;
    const size_t *mk_len;
    int n_mk;
    size_t longest;
    int state;
    int bare;
    int begun;
    char *h;
    size_t hn, hcap;
    size_t from;
    size_t at;
    pc_str content;
    pc_call *calls;
    int n_calls, cap_calls;
    jarena *a;
};

ag_direct *ag_direct_new(const char *const *names, const size_t *name_len, int n_names, const char *const *markers,
                         const size_t *marker_len, int n_markers) {
    ag_direct *d = calloc(1, sizeof(*d));
    d->names = names, d->name_len = name_len, d->n_names = n_names;
    d->mk = markers, d->mk_len = marker_len, d->n_mk = n_markers;
    for (int i = 0; i < n_names; i++)
        if (name_len[i] > d->longest) d->longest = name_len[i];
    d->a = jarena_new();
    return d;
}

static void held_add(ag_direct *d, const char *s, size_t n) {
    if (d->hn + n + 1 > d->hcap) {
        d->hcap = (d->hn + n + 1) * 2;
        d->h = realloc(d->h, d->hcap);
    }
    if (n) memcpy(d->h + d->hn, s, n);
    d->hn += n;
    d->h[d->hn] = 0;
}
static void held_drop(ag_direct *d, size_t k) {
    if (k > d->hn) k = d->hn;
    memmove(d->h, d->h + k, d->hn - k);
    d->hn -= k;
    if (d->h) d->h[d->hn] = 0;
}

static int say(ag_direct *d, const char *s, size_t n, ag_reader_emit emit, void *ud) {
    if (!n) return 0;
    pc_str_add(&d->content, s, n);
    for (size_t i = 0; i < n && !d->begun; i++) d->begun = !isspace((unsigned char)s[i]);
    return emit && emit(AG_READ_CONTENT, s, n, ud) ? 1 : 0;
}

static size_t find_marker(const ag_direct *d, size_t *ml) {
    size_t best = (size_t)-1;
    for (int i = 0; i < d->n_mk; i++) {
        const char *p = d->hn >= d->mk_len[i] ? memmem(d->h, d->hn, d->mk[i], d->mk_len[i]) : NULL;
        if (!p) continue;
        const size_t at = (size_t)(p - d->h);
        if (at < best || (at == best && d->mk_len[i] > *ml)) best = at, *ml = d->mk_len[i];
    }
    return best;
}
static size_t partial_marker(const ag_direct *d) {
    size_t cut = d->hn;
    for (int i = 0; i < d->n_mk; i++)
        for (size_t k = d->mk_len[i] - 1; k > 0; k--)
            if (k <= d->hn && !memcmp(d->h + d->hn - k, d->mk[i], k)) {
                if (d->hn - k < cut) cut = d->hn - k;
                break;
            }
    return cut;
}

static int find_tool(const ag_direct *d, const char *s, size_t n, int done, size_t *end) {
    if (!n) return -1;
    if (!done)
        for (size_t i = 1; i <= n && i <= d->longest; i++)
            for (int t = 0; t < d->n_names; t++)
                if (i < d->name_len[t] && !memcmp(d->names[t], s + n - i, i)) return -2;
    int best = -1;
    size_t at = 0;
    for (int t = 0; t < d->n_names; t++) {
        const char *p = d->name_len[t] <= n ? memmem(s, n, d->names[t], d->name_len[t]) : NULL;
        if (!p) continue;
        const size_t pos = (size_t)(p - s);
        if (best >= 0 && (pos > at || (pos == at && d->name_len[t] <= d->name_len[best]))) continue;
        best = t, at = pos;
    }
    if (best >= 0) *end = at + d->name_len[best];
    return best;
}

static jv *first_object(ag_direct *d, const char *s, size_t n, size_t *e) {
    long start = -1;
    int braces = 0, in_str = 0, esc = 0;
    for (size_t i = 0; i < n; i++) {
        const char c = s[i];
        if (esc) { esc = 0; continue; }
        if (c == '\\') { esc = 1; continue; }
        if (c == '"') { in_str = !in_str; continue; }
        if (in_str) continue;
        if (c == '{') {
            if (braces == 0) start = (long)i;
            braces++;
        } else if (c == '}') {
            braces--;
            if (braces == 0 && start >= 0) {
                char why[64];
                jv *v = jv_from_json(d->a, s + start, i + 1 - (size_t)start, why, sizeof(why));
                if (v && v->t == J_MAP) { *e = i + 1; return v; }
                start = -1;
                continue;
            }
            if (braces < 0) braces = 0;
        }
    }
    return NULL;
}

static const jv *as_args(ag_direct *d, const jv *v) {
    if (v && v->t == J_MAP) return v;
    if (v && v->t == J_STR) {
        char why[64];
        const jv *p = jv_from_json(d->a, v->u.s.s, v->u.s.n, why, sizeof(why));
        if (p && p->t == J_MAP) return p;
    }
    return NULL;
}
static const jv *name_of(const jv *o) {
    const jv *nm = jv_get(o, "name");
    if (!nm || nm->t != J_STR) nm = jv_get(o, "tool_name");
    return nm && nm->t == J_STR ? nm : NULL;
}
static const jv *holder(ag_direct *d, const jv *o, const char *tool, size_t tl, const jv **args) {
    if (!o || o->t != J_MAP) return NULL;
    if (name_of(o)) {
        const jv *x = as_args(d, jv_get(o, "arguments"));
        if (!x) x = as_args(d, jv_get(o, "parameters"));
        *args = x;
        return o;
    }
    char key[256];
    if (tl < sizeof(key)) {
        memcpy(key, tool, tl), key[tl] = 0;
        const jv *x = as_args(d, jv_get(o, key));
        if (x) { *args = x; return o; }
    }
    for (size_t i = 0; i < o->u.m.n; i++) {
        const jv *c = o->u.m.v[i];
        if (c->t == J_MAP) {
            const jv *h = holder(d, c, tool, tl, args);
            if (h) return h;
        } else if (c->t == J_LIST) {
            for (size_t j = 0; j < c->u.l.n; j++) {
                const jv *h = holder(d, c->u.l.a[j], tool, tl, args);
                if (h) return h;
            }
        }
    }
    return NULL;
}

static void add_call(ag_direct *d, const char *name, size_t nl, const jv *args) {
    if (d->n_calls == d->cap_calls) {
        d->cap_calls = d->cap_calls ? d->cap_calls * 2 : 4;
        d->calls = realloc(d->calls, sizeof(pc_call) * (size_t)d->cap_calls);
    }
    pc_call *c = &d->calls[d->n_calls++];
    memset(c, 0, sizeof(*c));
    pc_str_add(&c->name, name, nl);
    size_t al = 0;
    const char *aj = args ? jv_dump(d->a, args, &al) : "{}";
    pc_str_add(&c->arguments, aj, args ? al : 2);
}

static int read_call(ag_direct *d, size_t lim, int done) {
    if (d->at >= lim) return 0;
    const char *s = d->h + d->at;
    const size_t n = lim - d->at;
    size_t tend = 0, oend = 0;
    int t = find_tool(d, s, n, done, &tend);
    if (t < 0) return 0;
    const jv *o = first_object(d, s, n, &oend);
    if (!o) return 0;
    const jv *args = NULL;
    const jv *h = holder(d, o, d->names[t], d->name_len[t], &args);
    if (h && name_of(h)) {
        const jv *nm = name_of(h);
        t = -1;
        for (int i = 0; i < d->n_names && t < 0; i++)
            if (nm->u.s.n == d->name_len[i] && !memcmp(nm->u.s.s, d->names[i], nm->u.s.n)) t = i;
    } else if (!h) {
        args = o;
    }
    if (t >= 0) add_call(d, d->names[t], d->name_len[t], args);
    d->at += oend > tend ? oend : tend;
    return 1;
}

static size_t value_end(const char *s, size_t n) {
    int depth = 0, in_str = 0, esc = 0;
    for (size_t i = 0; i < n; i++) {
        const char c = s[i];
        if (esc) { esc = 0; continue; }
        if (c == '\\') { esc = 1; continue; }
        if (c == '"') { in_str = !in_str; continue; }
        if (in_str) continue;
        if (c == '{' || c == '[') depth++;
        else if ((c == '}' || c == ']') && --depth == 0) return i + 1;
    }
    return 0;
}

int ag_direct_add(ag_direct *d, const char *s, size_t n, int done, ag_reader_emit emit, void *ud) {
    held_add(d, s, n);
    for (;;) {
        if (d->state == PASS) {
            const int rc = say(d, d->h, d->hn, emit, ud);
            d->hn = 0;
            return rc;
        }
        if (d->state == LOOK) {
            if (!d->begun) {
                size_t k = 0;
                while (k < d->hn && isspace((unsigned char)d->h[k])) k++;
                if (k == d->hn) {
                    int rc = 0;
                    if (done) rc = say(d, d->h, d->hn, emit, ud), d->hn = 0;
                    return rc;
                }
                int mark = 0;
                for (int i = 0; i < d->n_mk && !mark; i++) {
                    const size_t rest = d->hn - k;
                    if (rest >= d->mk_len[i] ? !memcmp(d->h + k, d->mk[i], d->mk_len[i]) : !memcmp(d->h + k, d->mk[i], rest)) {
                        if (rest < d->mk_len[i] && !done) return 0;
                        mark = rest >= d->mk_len[i];
                    }
                }
                if (!mark && (d->h[k] == '{' || d->h[k] == '[')) {
                    d->state = CALL, d->bare = 1, d->from = d->at = k;
                    continue;
                }
            }
            size_t ml = 0;
            const size_t i = find_marker(d, &ml);
            if (i != (size_t)-1) {
                const int rc = say(d, d->h, i, emit, ud);
                held_drop(d, i);
                d->state = CALL, d->bare = 0, d->at = 0;
                if (rc) return rc;
                continue;
            }
            const size_t p = done ? d->hn : partial_marker(d);
            const int rc = say(d, d->h, p, emit, ud);
            held_drop(d, p);
            return rc;
        }
        const size_t z = d->bare ? value_end(d->h + d->from, d->hn - d->from) : 0;
        while (read_call(d, z ? d->from + z : d->hn, done || z)) {}
        if (d->bare) {
            if (z) {
                if (d->n_calls) held_drop(d, d->from + z);
                d->state = PASS;
                continue;
            }
        }
        if (!done) return 0;
        if (!d->n_calls) {
            d->state = PASS;
            continue;
        }
        d->hn = 0;
        return 0;
    }
}

const pc_str *ag_direct_content(const ag_direct *d) { return &d->content; }
int ag_direct_calls(const ag_direct *d, const pc_call **calls) {
    *calls = d->calls;
    return d->n_calls;
}

void ag_direct_free(ag_direct *d) {
    if (!d) return;
    for (int i = 0; i < d->n_calls; i++) free(d->calls[i].name.s), free(d->calls[i].arguments.s), free(d->calls[i].id.s);
    free(d->calls);
    free(d->content.s);
    free(d->h);
    jarena_free(d->a);
    free(d);
}
