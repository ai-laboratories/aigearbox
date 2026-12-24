#define _GNU_SOURCE
#include "autoparser.h"

#include <ctype.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "peg.h"

#define NPOS ((size_t)-1)

typedef struct {
    jarena *a;
    const char *src;
    ap_render_fn render;
    void *ud;
    jmp_buf fail;
    char *why;
    size_t why_len;
} ctx_t;

static void throw_(ctx_t *c, const char *fmt, ...) __attribute__((format(printf, 2, 3), noreturn));
static void throw_(ctx_t *c, const char *fmt, ...) {
    if (c->why && c->why_len) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(c->why, c->why_len, fmt, ap);
        va_end(ap);
    }
    longjmp(c->fail, 1);
}

static char *S(ctx_t *c, const char *s) { return jarena_strndup(c->a, s, strlen(s)); }
static char *SN(ctx_t *c, const char *s, size_t n) { return jarena_strndup(c->a, s, n); }
static char *cat(ctx_t *c, const char *x, const char *y) {
    const size_t a = strlen(x), b = strlen(y);
    char *r = jarena_strndup(c->a, x, a + b);
    memcpy(r + a, y, b + 1);
    return r;
}
static int eq(const char *x, const char *y) { return strcmp(x, y) == 0; }
static int empty(const char *s) { return !s || !*s; }
static size_t find_from(const char *s, const char *t, size_t from) {
    const size_t n = strlen(s), m = strlen(t);
    if (from > n) return NPOS;
    const char *p = memmem(s + from, n - from, t, m);
    return p ? (size_t)(p - s) : NPOS;
}
static size_t find(const char *s, const char *t) { return find_from(s, t, 0); }
static size_t rfind(const char *s, const char *t) {
    const size_t n = strlen(s), m = strlen(t);
    if (m > n) return NPOS;
    for (size_t i = n - m + 1; i-- > 0;)
        if (!memcmp(s + i, t, m)) return i;
    return NPOS;
}
static int contains(const char *s, const char *t) { return find(s, t) != NPOS; }
static char *substr(ctx_t *c, const char *s, size_t pos, size_t n) {
    const size_t len = strlen(s);
    if (pos > len) throw_(c, "basic_string::substr: __pos (which is %zu) > this->size() (which is %zu)", pos, len);
    if (n > len - pos) n = len - pos;
    return SN(c, s + pos, n);
}
static int ends_with(const char *s, const char *t) {
    const size_t n = strlen(s), m = strlen(t);
    return m <= n && !memcmp(s + n - m, t, m);
}
static int is_space(char ch) { return isspace((unsigned char)ch) != 0; }

static char *trim_ws(ctx_t *c, const char *s) {
    size_t st = 0, n = strlen(s);
    while (st < n && is_space(s[st])) st++;
    if (st == n) return S(c, "");
    size_t end = n - 1;
    while (end > st && is_space(s[end])) end--;
    return SN(c, s + st, end - st + 1);
}
static char *trim_lead(ctx_t *c, const char *s) {
    size_t st = 0, n = strlen(s);
    while (st < n && is_space(s[st])) st++;
    return SN(c, s + st, n - st);
}
static __attribute__((unused)) char *trim_trail(ctx_t *c, const char *s) {
    const size_t n = strlen(s);
    if (!n) return S(c, "");
    size_t end = n - 1;
    while (end > 0 && is_space(s[end])) end--;
    if (end == 0 && is_space(s[0])) return S(c, "");
    return SN(c, s, end + 1);
}
static __attribute__((unused)) char *trim_trailing_newlines(ctx_t *c, const char *s) {
    size_t end = strlen(s);
    while (end > 0 && s[end - 1] == '\n') end--;
    return SN(c, s, end);
}

enum { SEG_TEXT, SEG_MARKER };
typedef struct { int type; const char *v; } seg_t;
typedef struct { seg_t *s; size_t n, cap; } segs_t;

static void seg_push(ctx_t *c, segs_t *l, int type, const char *v) {
    if (l->n == l->cap) {
        const size_t cap = l->cap ? l->cap * 2 : 16;
        seg_t *ns = jarena_alloc(c->a, sizeof(seg_t) * cap);
        if (l->n) memcpy(ns, l->s, sizeof(seg_t) * l->n);
        l->s = ns, l->cap = cap;
    }
    l->s[l->n++] = (seg_t){type, v};
}

static segs_t segmentize_markers(ctx_t *c, const char *text) {
    segs_t r = {0};
    int in_marker = 0;
    char opener = 0;
    size_t last = 0;
    const size_t n = strlen(text);
    for (size_t i = 0; i < n; i++) {
        if (!in_marker && (text[i] == '<' || text[i] == '[')) {
            if (last < i) seg_push(c, &r, SEG_TEXT, SN(c, text + last, i - last));
            last = i, in_marker = 1, opener = text[i];
        } else if (in_marker && ((opener == '<' && text[i] == '>') || (opener == '[' && text[i] == ']'))) {
            seg_push(c, &r, SEG_MARKER, SN(c, text + last, i - last + 1));
            last = i + 1, in_marker = 0, opener = 0;
        }
    }
    if (last < n) seg_push(c, &r, SEG_TEXT, SN(c, text + last, n - last));
    return r;
}

static segs_t prune_whitespace_segments(ctx_t *c, segs_t in) {
    segs_t r = {0};
    for (size_t i = 0; i < in.n; i++)
        if (!empty(trim_ws(c, in.s[i].v))) seg_push(c, &r, in.s[i].type, in.s[i].v);
    return r;
}

static int seg_eq(const seg_t *x, const seg_t *y) { return x->type == y->type && eq(x->v, y->v); }

typedef struct { const char *prefix, *suffix, *left, *right; } diff_t;

static size_t common_prefix_len(const char *l, size_t ln, const char *r, size_t rn) {
    size_t k = 0;
    while (k < ln && k < rn && l[k] == r[k]) k++;
    return k;
}
static size_t common_suffix_len(const char *l, size_t ln, const char *r, size_t rn) {
    size_t k = 0;
    while (k < ln && k < rn && l[ln - 1 - k] == r[rn - 1 - k]) k++;
    return k;
}

static char *join(ctx_t *c, const segs_t *l, size_t from, size_t to) {
    size_t total = 0;
    for (size_t i = from; i < to; i++) total += strlen(l->s[i].v);
    char *r = jarena_alloc(c->a, total + 1);
    size_t at = 0;
    for (size_t i = from; i < to; i++) { const size_t k = strlen(l->s[i].v); memcpy(r + at, l->s[i].v, k); at += k; }
    r[at] = 0;
    return r;
}

static diff_t calculate_diff_split(ctx_t *c, const char *left, const char *right) {
    diff_t d = {"", "", "", ""};
    segs_t ls = segmentize_markers(c, left), rs = segmentize_markers(c, right);
    if (!ls.n) { d.right = right; return d; }
    if (!rs.n) { d.left = left; return d; }
    size_t lst = 0, len_ = ls.n - 1, rst = 0, ren = rs.n - 1;
    int l_done = 0, r_done = 0;
    char *prefix = S(c, ""), *suffix = S(c, "");
    while (lst != len_ && rst != ren) {
        int advanced = 0;
        if (seg_eq(&ls.s[lst], &rs.s[rst])) {
            prefix = cat(c, prefix, ls.s[lst].v);
            lst++, rst++;
            advanced = 1;
        }
        if (seg_eq(&ls.s[len_], &rs.s[ren])) {
            suffix = cat(c, ls.s[len_].v, suffix);
            if (lst != len_) len_--; else l_done = 1;
            if (rst != ren) ren--; else r_done = 1;
            advanced = 1;
        }
        if (!advanced) break;
    }
    if (lst == len_ && rst != ren) {
        if (seg_eq(&ls.s[lst], &rs.s[ren])) { suffix = cat(c, rs.s[ren].v, suffix); ren--; l_done = 1; }
        else if (seg_eq(&ls.s[lst], &rs.s[rst])) { prefix = cat(c, prefix, rs.s[rst].v); rst++; l_done = 1; }
    } else if (rst == ren && lst != len_) {
        if (seg_eq(&ls.s[len_], &rs.s[rst])) { suffix = cat(c, ls.s[len_].v, suffix); len_--; r_done = 1; }
        else if (seg_eq(&ls.s[lst], &rs.s[rst])) { prefix = cat(c, prefix, ls.s[lst].v); lst++; r_done = 1; }
    } else if (lst == len_ && rst == ren && seg_eq(&ls.s[lst], &rs.s[rst]) && ls.s[lst].type == SEG_MARKER) {
        prefix = cat(c, prefix, rs.s[rst].v);
        l_done = r_done = 1;
    }
    const int text_suffix = ls.s[len_].type == SEG_TEXT && rs.s[ren].type == SEG_TEXT;
    const int text_prefix = rs.s[rst].type == SEG_TEXT && ls.s[lst].type == SEG_TEXT;
    const char *rl = join(c, &ls, lst, l_done ? len_ : len_ + 1), *rr = join(c, &rs, rst, r_done ? ren : ren + 1);
    const size_t rln = strlen(rl), rrn = strlen(rr);
    const size_t suf = text_suffix ? common_suffix_len(rl, rln, rr, rrn) : 0;
    const size_t pre = text_prefix ? common_prefix_len(rl, rln - suf, rr, rrn - suf) : 0;
    prefix = cat(c, prefix, SN(c, rl, pre));
    suffix = cat(c, SN(c, rl + rln - suf, suf), suffix);
    d.prefix = prefix, d.suffix = suffix;
    d.left = SN(c, rl + pre, rln - pre - suf);
    d.right = SN(c, rr + pre, rrn - pre - suf);
    if (empty(d.left) && empty(d.right)) d.prefix = left, d.suffix = "";
    const size_t ln = strlen(left);
    if (empty(d.left) && !empty(d.right) && ln <= strlen(right) && !strncmp(right, left, ln)) d.prefix = left, d.suffix = "", d.right = S(c, right + ln);
    return d;
}

static char *until_common_prefix(ctx_t *c, const char *full, const char *left, const char *right) {
    const size_t k = common_prefix_len(left, strlen(left), right, strlen(right));
    if (!k) return S(c, "");
    const size_t pos = find(full, SN(c, left, k));
    return pos == NPOS ? S(c, "") : SN(c, full, pos);
}

static char *after_common_suffix(ctx_t *c, const char *full, const char *left, const char *right) {
    const size_t ln = strlen(left), k = common_suffix_len(left, ln, right, strlen(right));
    if (!k) return S(c, "");
    const size_t pos = rfind(full, left + ln - k);
    return pos == NPOS ? S(c, "") : S(c, full + pos + k);
}

typedef struct {
    jv *messages, *tools, *extra;
    int add_generation_prompt, enable_thinking;
} tparams_t;

typedef struct { diff_t diff; const char *a, *b; } cmp_t;

static const char *apply_template(ctx_t *c, const tparams_t *p) {
    return c->render(c->ud, c->a, p->messages, p->tools && p->tools->t == J_LIST && p->tools->u.l.n ? p->tools : NULL, p->add_generation_prompt,
                     p->enable_thinking, p->extra);
}

static int compare_variants(ctx_t *c, const tparams_t *A, const tparams_t *B, cmp_t *out) {
    const char *oa = apply_template(c, A), *ob = apply_template(c, B);
    if (!oa || !ob) return 0;
    out->diff = calculate_diff_split(c, oa, ob);
    out->a = oa, out->b = ob;
    return 1;
}

#define FUN_FIRST "FFF_FIRST_FUN_F"
#define FUN_SECOND "SSS_SECOND_FUN_S"
#define ARG_FIRST "AA_ARG_FST_AA"
#define ARG_SECOND "BB_ARG_SND_BB"
#define USER_MSG "U_USER_MSG Hello END_U"
#define USER_MSG_TWO "V_USER_MSG Hello END_V"
#define ASSISTANT_MSG "A_ASST_MSG I can help END_A"
#define THINKING_CONTENT "REASON_PART I am thinking END_R"
#define CALL_ID_001 "call00001"
#define CALL_ID_002 "call00002"
#define CALL_ID_999 "call99999"

static jv *js(ctx_t *c, const char *s) { return jv_str(c->a, s, strlen(s)); }
static jv *jparse(ctx_t *c, const char *json) {
    char w[128];
    jv *v = jv_from_json(c->a, json, strlen(json), w, sizeof(w));
    if (!v) throw_(c, "%s", w);
    return v;
}
static jv *msg(ctx_t *c, const char *role, const char *content, const char *reasoning, jv *calls) {
    jv *m = jv_map(c->a);
    jv_set(c->a, m, "role", js(c, role));
    jv_set(c->a, m, "content", content ? js(c, content) : jv_none());
    if (reasoning) jv_set(c->a, m, "reasoning_content", js(c, reasoning));
    if (calls) jv_set(c->a, m, "tool_calls", calls);
    return m;
}
static jv *list(ctx_t *c, int n, ...) {
    jv *l = jv_list(c->a);
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; i++) jv_push(c->a, l, va_arg(ap, jv *));
    va_end(ap);
    return l;
}
static jv *tool_call(ctx_t *c, const char *name, const char *args_json, const char *id) {
    jv *t = jv_map(c->a), *f = jv_map(c->a);
    jv_set(c->a, t, "id", js(c, id));
    jv_set(c->a, t, "type", js(c, "function"));
    jv_set(c->a, f, "name", js(c, name));
    jv_set(c->a, f, "arguments", jparse(c, args_json));
    jv_set(c->a, t, "function", f);
    return t;
}
static jv *tools_fixture(ctx_t *c) {
    return jparse(c,
                  "[{\"type\": \"function\", \"function\": {\"name\": \"" FUN_FIRST "\", \"description\": \"Test function foo\", \"parameters\": "
                  "{\"type\": \"object\", \"properties\": {\"" ARG_FIRST "\": {\"type\": \"string\", \"description\": \"First argument\"}, \"" ARG_SECOND
                  "\": {\"type\": \"string\", \"description\": \"Second argument\"}}, \"required\": []}}}, "
                  "{\"type\": \"function\", \"function\": {\"name\": \"" FUN_SECOND "\", \"description\": \"Test function bar\", \"parameters\": "
                  "{\"type\": \"object\", \"properties\": {\"" ARG_FIRST "\": {\"type\": \"string\", \"description\": \"First argument\"}, \"" ARG_SECOND
                  "\": {\"type\": \"string\", \"description\": \"Second argument\"}}, \"required\": []}}}]");
}
static jv *user_msg(ctx_t *c) { return msg(c, "user", USER_MSG, NULL, NULL); }
static jv *first_tool_call(ctx_t *c) { return tool_call(c, FUN_FIRST, "{\"" ARG_FIRST "\": \"XXXX\", \"" ARG_SECOND "\": \"YYYY\"}", CALL_ID_001); }
static jv *second_tool_call(ctx_t *c) { return tool_call(c, FUN_SECOND, "{\"" ARG_FIRST "\": \"XXXX\", \"" ARG_SECOND "\": \"YYYY\"}", CALL_ID_002); }

static tparams_t params(jv *messages, jv *tools, int add_generation_prompt, int enable_thinking) {
    return (tparams_t){messages, tools, NULL, add_generation_prompt, enable_thinking};
}

typedef struct { const char *tag[16], *text[16]; int n; int ok; } tags_t;

static const char *tg(const tags_t *t, const char *name) {
    for (int i = 0; i < t->n; i++)
        if (eq(t->tag[i], name)) return t->text[i];
    return "";
}

typedef struct { ctx_t *c; tags_t *t; const char *input; } visit_t;
static void visit_tag(const peg_ctx *ctx, const peg_ast *n, void *ud) {
    (void)ctx;
    visit_t *v = ud;
    if (!n->tag || !*n->tag) return;
    const char *text = SN(v->c, v->input + n->start, n->end - n->start);
    for (int i = 0; i < v->t->n; i++)
        if (eq(v->t->tag[i], n->tag)) { v->t->text[i] = text; return; }
    if (v->t->n < 16) v->t->tag[v->t->n] = n->tag, v->t->text[v->t->n++] = text;
}

static tags_t parse_at(ctx_t *c, peg_arena *A, const char *input, size_t at) {
    tags_t t = {0};
    peg_ctx px;
    peg_ctx_init(&px, c->a, input, strlen(input), NULL, 0, 0);
    peg_result r = peg_parse(A, &px, at);
    t.ok = r.type == PEG_SUCCESS;
    visit_t v = {c, &t, input};
    peg_visit(&px, &r, visit_tag, &v);
    return t;
}
static tags_t parse_and_extract(ctx_t *c, peg_arena *A, const char *input) { return parse_at(c, A, input, 0); }
static tags_t parse_anywhere(ctx_t *c, peg_arena *A, const char *input) {
    const size_t n = strlen(input);
    if (!n) return parse_and_extract(c, A, input);
    for (size_t i = 0; i < n; i++) {
        tags_t t = parse_at(c, A, input, i);
        if (t.ok || i == n - 1) return t;
    }
    return (tags_t){0};
}

static peg_arena *arena_new(ctx_t *c) {
    peg_arena *A = jarena_alloc(c->a, sizeof(peg_arena));
    memset(A, 0, sizeof(*A));
    peg_init(A, c->a, NULL);
    return A;
}
static void arena_done(ctx_t *c, peg_arena *A, size_t root) {
    peg_set_root(A, root);
    if (peg_build(A) != 0 || A->failed) throw_(c, "%s", A->err);
}
#define SEQ(A, ...) peg_seq((A), (size_t[]){__VA_ARGS__}, (int)(sizeof((size_t[]){__VA_ARGS__}) / sizeof(size_t)))
#define CHOICE(A, ...) peg_choice((A), (size_t[]){__VA_ARGS__}, (int)(sizeof((size_t[]){__VA_ARGS__}) / sizeof(size_t)))
#define LIT(A, s) peg_literal((A), (s))

static void compare_reasoning_presence(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", ASSISTANT_MSG, NULL, NULL)), NULL, 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", ASSISTANT_MSG, THINKING_CONTENT, NULL));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    if (empty(cmp.diff.right) || !contains(cmp.diff.right, THINKING_CONTENT)) return;
    peg_arena *D = arena_new(c);
    arena_done(c, D, SEQ(D, LIT(D, THINKING_CONTENT), peg_space(D), peg_optional(D, SEQ(D, peg_tag(D, "post", SEQ(D, peg_marker(D), peg_space(D))), peg_rest(D)))));
    peg_arena *W = arena_new(c);
    arena_done(c, W, SEQ(W, peg_tag(W, "pre", SEQ(W, peg_marker(W), peg_space(W))), LIT(W, THINKING_CONTENT),
                         peg_tag(W, "post", SEQ(W, peg_space(W), peg_marker(W), peg_space(W))), peg_rest(W)));
    tags_t r = parse_anywhere(c, W, cmp.b);
    if (!r.ok) r = parse_anywhere(c, D, cmp.b);
    if (!r.ok) return;
    if (!empty(tg(&r, "pre")) && !empty(tg(&r, "post"))) ap->reasoning.mode = AP_REASONING_TAG_BASED, ap->reasoning.start = tg(&r, "pre"), ap->reasoning.end = tg(&r, "post");
    else if (!empty(tg(&r, "post"))) ap->reasoning.mode = AP_REASONING_TAG_BASED, ap->reasoning.end = tg(&r, "post");
}

static void compare_thinking_enabled(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(list(c, 1, user_msg(c)), NULL, 1, 0), B = A;
    B.enable_thinking = 1;
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    const diff_t *d = &cmp.diff;
    const char *lt = trim_ws(c, d->left), *rt = trim_ws(c, d->right);
    if (empty(lt) && !empty(d->right)) {
        if (!empty(rt) && ends_with(cmp.b, rt) && empty(ap->reasoning.start)) ap->reasoning.start = d->right, ap->reasoning.mode = AP_REASONING_TAG_BASED;
    } else if (empty(rt) && !empty(d->left)) {
        if (!empty(lt) && ends_with(cmp.a, lt) && empty(ap->reasoning.end)) {
            segs_t sg = prune_whitespace_segments(c, segmentize_markers(c, cmp.a));
            if (sg.n >= 2 && eq(sg.s[sg.n - 1].v, lt) && sg.s[sg.n - 2].type == SEG_MARKER) ap->reasoning.start = sg.s[sg.n - 2].v;
            ap->reasoning.end = d->left, ap->reasoning.mode = AP_REASONING_TAG_BASED;
        }
    } else if (!empty(lt) && !empty(rt)) {
        const size_t anchor_len = 64;
        for (int dir = 0; dir < 2; dir++) {
            const char *base = dir == 0 ? cmp.b : cmp.a, *ext = dir == 0 ? cmp.a : cmp.b;
            const size_t bl = strlen(base), len = bl < anchor_len ? bl : anchor_len, el = strlen(ext);
            const char *anchor = S(c, base + bl - len);
            const size_t pos = rfind(ext, anchor);
            if (pos == NPOS || pos + len >= el) continue;
            const char *extra = trim_ws(c, ext + pos + len);
            if (empty(extra)) continue;
            segs_t sg = prune_whitespace_segments(c, segmentize_markers(c, extra));
            if (sg.n == 2 && sg.s[0].type == SEG_MARKER && sg.s[1].type == SEG_MARKER) {
                if (empty(ap->reasoning.start)) ap->reasoning.start = sg.s[0].v;
                if (empty(ap->reasoning.end)) ap->reasoning.end = sg.s[1].v;
                ap->reasoning.mode = AP_REASONING_TAG_BASED;
                break;
            }
        }
    }
    if (ap->reasoning.mode == AP_REASONING_NONE && empty(ap->reasoning.start) && !empty(ap->reasoning.end)) ap->reasoning.mode = AP_REASONING_TAG_BASED;
}

static void compare_reasoning_scope(ctx_t *c, ag_autoparser *ap) {
    jv *call = tool_call(c, FUN_FIRST, "{\"" ARG_FIRST "\": \"VVVV\", \"" ARG_SECOND "\": \"XXXX\"}", CALL_ID_001);
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", ASSISTANT_MSG, THINKING_CONTENT, NULL)), tools_fixture(c), 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", NULL, THINKING_CONTENT, list(c, 1, call)));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    if (contains(cmp.a, THINKING_CONTENT) || !contains(cmp.b, THINKING_CONTENT)) return;
    ap->reasoning.mode = AP_REASONING_TOOLS_ONLY;
    peg_arena *W = arena_new(c);
    arena_done(c, W, SEQ(W, peg_tag(W, "pre", SEQ(W, peg_marker(W), peg_space(W))), LIT(W, THINKING_CONTENT), peg_space(W),
                         peg_tag(W, "post", SEQ(W, peg_marker(W), peg_space(W)))));
    tags_t r = parse_anywhere(c, W, cmp.b);
    if (r.ok) { ap->reasoning.start = tg(&r, "pre"), ap->reasoning.end = tg(&r, "post"); return; }
    peg_arena *D = arena_new(c);
    arena_done(c, D, SEQ(D, LIT(D, THINKING_CONTENT), peg_space(D), peg_optional(D, peg_tag(D, "post", SEQ(D, peg_marker(D), peg_space(D))))));
    r = parse_anywhere(c, D, cmp.b);
    if (r.ok) ap->reasoning.end = tg(&r, "post");
    else ap->reasoning.mode = AP_REASONING_NONE;
}

static void analyze_content(ctx_t *c, ag_autoparser *ap) {
    jv *with_tools = msg(c, "assistant", "", NULL, list(c, 1, tool_call(c, "test_func", "{\"arg1\": \"value1\"}", CALL_ID_001)));
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", ASSISTANT_MSG, NULL, NULL)), tools_fixture(c), 0, 1), Bt = A, Br = A;
    Bt.messages = list(c, 2, user_msg(c), with_tools);
    Br.messages = list(c, 2, user_msg(c), msg(c, "assistant", "", THINKING_CONTENT, NULL));
    cmp_t ct, cr;
    const int ok_t = compare_variants(c, &A, &Bt, &ct), ok_r = compare_variants(c, &A, &Br, &cr);
    if (!ok_t || !ok_r) return;
    const diff_t *dt = &ct.diff, *dr = &cr.diff;
    int plain = 0;
    if (eq(trim_ws(c, dt->left), ASSISTANT_MSG)) {
        peg_arena *P = arena_new(c);
        arena_done(c, P, SEQ(P, peg_space(P), LIT(P, dr->left), peg_space(P), peg_optional(P, peg_marker(P)), peg_space(P), peg_end(P)));
        if (parse_and_extract(c, P, dr->left).ok) {
            ap->content.mode = AP_CONTENT_PLAIN, plain = 1;
        } else if (ap->reasoning.mode != AP_REASONING_NONE && !empty(ap->reasoning.end)) {
            peg_arena *R = arena_new(c);
            arena_done(c, R, SEQ(R, LIT(R, ap->reasoning.end), peg_space(R), LIT(R, ASSISTANT_MSG)));
            if (parse_anywhere(c, R, dr->left).ok) ap->content.mode = AP_CONTENT_PLAIN, plain = 1;
        }
    }
    if (!plain) {
        const char *rdiff = dr->left;
        if (!empty(ap->reasoning.end) && contains(rdiff, ap->reasoning.end)) rdiff = substr(c, rdiff, find(rdiff, ap->reasoning.end) + strlen(ap->reasoning.end), NPOS);
        const char *pure = strlen(rdiff) > strlen(dt->left) ? rdiff : dt->left;
        peg_arena *W = arena_new(c);
        arena_done(c, W, SEQ(W, peg_tag(W, "pre", SEQ(W, peg_marker(W), peg_space(W))), LIT(W, ASSISTANT_MSG), peg_space(W),
                             peg_tag(W, "post", SEQ(W, peg_marker(W), peg_space(W))), peg_rest(W)));
        tags_t r = parse_anywhere(c, W, pure);
        ap->content.start = tg(&r, "pre"), ap->content.end = tg(&r, "post");
    }
    if (!empty(ap->content.start) || !empty(ap->content.end)) ap->content.mode = AP_CONTENT_ALWAYS_WRAPPED;
}

static int in_json_haystack(ctx_t *c, const char *haystack, const char *needle) {
    peg_arena *P = arena_new(c);
    const size_t open = CHOICE(P, LIT(P, "{"), LIT(P, ":"));
    const size_t q = CHOICE(P, peg_tag(P, "dq", SEQ(P, LIT(P, "\""), LIT(P, needle), LIT(P, "\""))));
    arena_done(c, P, SEQ(P, open, peg_space(P), q));
    return parse_anywhere(c, P, haystack).ok;
}

typedef struct { size_t pos; const char *name; } located_t;
static int by_pos(const void *x, const void *y) {
    const located_t *a = x, *b = y;
    if (a->pos != b->pos) return a->pos < b->pos ? -1 : 1;
    return strcmp(a->name, b->name);
}

static const char *dotted(ctx_t *c, const char *prefix, const char *key) { return !empty(prefix) ? cat(c, cat(c, prefix, "."), key) : S(c, key); }

static void tool_format_json_native(ctx_t *c, ag_autoparser *ap, const char *hay, const char *fun_needle, const char *arg_needle) {
    const char *lb = strchr(hay, '{'), *rb = strrchr(hay, '}');
    long json_start = lb ? (long)(lb - hay) : -1, json_end = rb ? (long)(rb - hay) : -1;
    const char *cut = substr(c, hay, (size_t)json_start, (size_t)(json_end - json_start + 1));
    jv *call = jparse(c, cut);
    if (call->t != J_MAP) throw_(c, "the tool call is not a JSON object");
    for (size_t i = 0; i < call->u.m.n; i++) {
        const char *key = call->u.m.k[i]->u.s.s;
        jv *val = call->u.m.v[i];
#define REGISTER(prefix, k, v) do { \
            size_t dl_; char *dump_ = jv_dump(c->a, (v), &dl_); \
            if ((v)->t == J_STR && contains((v)->u.s.s, "call0000")) ap->format.id_field = dotted(c, (prefix), (k)); \
            else if ((v)->t == J_STR && eq((v)->u.s.s, fun_needle)) ap->format.name_field = dotted(c, (prefix), (k)); \
            else if (contains(dump_, arg_needle)) ap->format.args_field = dotted(c, (prefix), (k)); \
            else if (contains((k), "id")) ap->format.gen_id_field = dotted(c, (prefix), (k)); \
        } while (0)
        if (eq(key, fun_needle)) {
            ap->format.fun_name_is_key = 1;
            ap->format.name_field = "", ap->format.args_field = "";
        } else {
            size_t dl;
            char *dump = jv_dump(c->a, val, &dl);
            if (val->t == J_MAP && !contains(dump, arg_needle)) {
                ap->format.function_field = S(c, key);
                for (size_t k = 0; k < val->u.m.n; k++) REGISTER(key, val->u.m.k[k]->u.s.s, val->u.m.v[k]);
            }
            REGISTER("", key, val);
        }
#undef REGISTER
    }
    peg_arena *P = arena_new(c);
    arena_done(c, P, SEQ(P, peg_tag(P, "pre", SEQ(P, LIT(P, "["), peg_space(P))), LIT(P, cut), peg_tag(P, "post", SEQ(P, peg_space(P), LIT(P, "]")))));
    tags_t ar = parse_anywhere(c, P, hay);
    if (ar.ok) {
        ap->format.tools_array_wrapped = 1;
        json_start -= (long)strlen(tg(&ar, "pre"));
        json_end += (long)strlen(tg(&ar, "post"));
    }
    json_end++;
    located_t loc[4];
    int nl = 0;
    if (!empty(ap->format.name_field)) loc[nl++] = (located_t){find(hay, ap->format.name_field), ap->format.name_field};
    if (!empty(ap->format.args_field)) loc[nl++] = (located_t){find(hay, ap->format.args_field), ap->format.args_field};
    if (!empty(ap->format.id_field)) loc[nl++] = (located_t){find(hay, ap->format.id_field), ap->format.id_field};
    if (!empty(ap->format.gen_id_field)) loc[nl++] = (located_t){find(hay, ap->format.gen_id_field), ap->format.gen_id_field};
    qsort(loc, (size_t)nl, sizeof(*loc), by_pos);
    for (int i = 0; i < nl && ap->format.n_parameter_order < 8; i++) ap->format.parameter_order[ap->format.n_parameter_order++] = loc[i].name;
    ap->format.section_start = trim_lead(c, substr(c, hay, 0, (size_t)json_start));
    ap->format.section_end = trim_ws(c, substr(c, hay, (size_t)json_end, NPOS));
    if (ap->format.tools_array_wrapped && eq(ap->format.section_end, "]")) ap->format.section_end = "";
}

static void json_native_parallel_calls(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 1, first_tool_call(c)))), tools_fixture(c), 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 2, first_tool_call(c), second_tool_call(c))));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    if (!empty(ap->format.section_start) && contains(cmp.diff.right, ap->format.section_start)) {
        ap->format.per_call_start = ap->format.section_start, ap->format.per_call_end = ap->format.section_end;
        ap->format.section_start = "", ap->format.section_end = "";
    }
}

static void tool_format_non_json(ctx_t *c, ag_autoparser *ap, const char *hay, const char *fun_needle);

static void tool_call_format(ctx_t *c, ag_autoparser *ap, const char *hay, const char *fun_needle, const char *arg_needle, int parallel) {
    if (empty(fun_needle) || empty(arg_needle) || empty(hay)) return;
    const int fun_quote = in_json_haystack(c, hay, fun_needle), arg_quote = in_json_haystack(c, hay, arg_needle);
    ap->format.mode = fun_quote ? AP_TOOLS_JSON_NATIVE : arg_quote ? AP_TOOLS_TAG_WITH_JSON : AP_TOOLS_TAG_WITH_TAGGED;
    const char *clean = hay;
    if (!empty(ap->reasoning.start)) {
        const size_t pos = find(hay, ap->reasoning.start);
        if (pos != NPOS) clean = cat(c, substr(c, hay, 0, pos), substr(c, hay, pos + strlen(ap->reasoning.start), NPOS));
    }
    if (!empty(ap->reasoning.end)) {
        const size_t pos = find(clean, ap->reasoning.end);
        if (pos != NPOS) clean = cat(c, substr(c, clean, 0, pos), substr(c, clean, pos + strlen(ap->reasoning.end), NPOS));
    }
    if (ap->format.mode == AP_TOOLS_JSON_NATIVE) {
        tool_format_json_native(c, ap, clean, fun_needle, arg_needle);
        if (parallel) json_native_parallel_calls(c, ap);
    } else {
        tool_format_non_json(c, ap, clean, fun_needle);
    }
    ap->format.section_end = trim_ws(c, ap->format.section_end);
    ap->format.per_call_end = trim_ws(c, ap->format.per_call_end);
}

static void analyze_tool_calls(ctx_t *c, ag_autoparser *ap, int parallel) {
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", ASSISTANT_MSG, NULL, NULL)), tools_fixture(c), 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 1, first_tool_call(c))));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    if (empty(cmp.diff.right)) return;
    tool_call_format(c, ap, cmp.diff.right, FUN_FIRST, ARG_FIRST, parallel);
}

static void tool_format_non_json(ctx_t *c, ag_autoparser *ap, const char *hay, const char *fun_needle) {
    peg_arena *F = arena_new(c);
    {
        const char *d1[2] = {">", fun_needle}, *d2[2] = {"]", fun_needle};
        const size_t a1 = SEQ(F, peg_tag(F, "fun_pre", SEQ(F, LIT(F, "<"), peg_until_one_of(F, d1, 2))), LIT(F, fun_needle),
                              peg_tag(F, "fun_post", SEQ(F, peg_negate(F, SEQ(F, peg_space(F), LIT(F, "<"))), peg_until_str(F, ">"), LIT(F, ">"))),
                              peg_space(F));
        const size_t a2 = SEQ(F, peg_tag(F, "fun_pre", SEQ(F, LIT(F, "["), peg_until_one_of(F, d2, 2))), LIT(F, fun_needle),
                              peg_tag(F, "fun_post", SEQ(F, peg_negate(F, SEQ(F, peg_space(F), LIT(F, "["), peg_until_str(F, "]"), LIT(F, "]"))),
                                                         peg_space(F))));
        arena_done(c, F, peg_tag(F, "fun_marker", CHOICE(F, a1, a2)));
    }
    tags_t fr = parse_anywhere(c, F, hay);
    const char *fun_marker = fun_needle;
    if (fr.ok) fun_marker = tg(&fr, "fun_marker");
    peg_arena *T = arena_new(c), *Sp = arena_new(c);
    arena_done(c, T, SEQ(T, peg_tag(T, "sec_start", SEQ(T, peg_marker(T), peg_space(T))), peg_tag(T, "call_start", SEQ(T, peg_marker(T), peg_space(T))),
                         peg_tag(T, "fun_pre", peg_until_str(T, fun_marker)), LIT(T, fun_marker), peg_tag(T, "rest", peg_rest(T))));
    arena_done(c, Sp, SEQ(Sp, peg_tag(Sp, "sec_start", SEQ(Sp, peg_marker(Sp), peg_space(Sp))), LIT(Sp, fun_marker), peg_tag(Sp, "rest", peg_rest(Sp))));
    tags_t r = parse_anywhere(c, T, hay), re = {0};
    if (r.ok) {
        peg_arena *E = arena_new(c);
        arena_done(c, E, SEQ(E, peg_tag(E, "call_end", SEQ(E, peg_marker(E), peg_space(E))), peg_tag(E, "sec_end", SEQ(E, peg_marker(E), peg_space(E))), peg_end(E)));
        re = parse_anywhere(c, E, tg(&r, "rest"));
        ap->function.name_prefix = cat(c, tg(&fr, "fun_pre"), ap->function.name_prefix);
    } else {
        r = parse_anywhere(c, Sp, hay);
        peg_arena *E = arena_new(c);
        arena_done(c, E, SEQ(E, peg_tag(E, "sec_end", SEQ(E, peg_marker(E), peg_space(E))), peg_end(E)));
        re = parse_anywhere(c, E, tg(&r, "rest"));
    }
    ap->format.per_call_start = tg(&r, "call_start");
    ap->format.per_call_end = tg(&re, "call_end");
    ap->format.section_start = tg(&r, "sec_start");
    ap->format.section_end = tg(&re, "sec_end");
}

static size_t count_occurrences(const char *hay, const char *needle) {
    size_t n = 0;
    for (size_t pos = find(hay, needle); pos != NPOS; pos = find_from(hay, needle, pos + strlen(needle))) n++;
    return n;
}

static void check_per_call_markers(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 1, first_tool_call(c)))), tools_fixture(c), 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 2, first_tool_call(c), second_tool_call(c))));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    diff_t f = calculate_diff_split(c, cmp.diff.suffix, cmp.diff.right);
    const char *second = trim_lead(c, f.right);
    if (!empty(ap->format.section_start) && find(second, ap->format.section_start) == 0) {
        ap->format.per_call_start = ap->format.section_start, ap->format.per_call_end = ap->format.section_end;
        ap->format.section_start = "", ap->format.section_end = "";
    }
    if (!empty(ap->format.per_call_end)) {
        const size_t one = count_occurrences(cmp.a, ap->format.per_call_end), two = count_occurrences(cmp.b, ap->format.per_call_end);
        if (one > 0 && one == two) ap->format.section_end = ap->format.per_call_end, ap->format.per_call_end = "";
    }
}

static void extract_function_markers(ctx_t *c, ag_autoparser *ap) {
    jv *nocall = msg(c, "assistant", ASSISTANT_MSG, NULL, NULL);
    tparams_t A = params(list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 1, first_tool_call(c)))), tools_fixture(c), 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, list(c, 1, second_tool_call(c))));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    const diff_t *d = &cmp.diff;
    if (!contains(d->left, FUN_FIRST) || !contains(d->right, FUN_SECOND)) return;
    const char *prefix_marker = !empty(ap->format.per_call_start) ? ap->format.per_call_start : ap->format.section_start;
    if (!empty(prefix_marker) && rfind(d->prefix, prefix_marker) != NPOS)
        ap->function.name_prefix = substr(c, d->prefix, rfind(d->prefix, prefix_marker) + strlen(prefix_marker), NPOS);
    peg_arena *N = arena_new(c);
    arena_done(c, N, SEQ(N, peg_tag(N, "pre", peg_until_str(N, FUN_FIRST)), LIT(N, FUN_FIRST),
                         peg_tag(N, "post", peg_zero_or_more(N, SEQ(N, peg_negate(N, peg_marker(N)), peg_any(N))))));
    tags_t nr = parse_and_extract(c, N, d->left);
    if (nr.ok) ap->function.name_prefix = cat(c, ap->function.name_prefix, tg(&nr, "pre")), ap->function.name_suffix = tg(&nr, "post");
    if (ap->format.mode == AP_TOOLS_TAG_WITH_JSON) {
        peg_arena *P = arena_new(c);
        const size_t non_json = CHOICE(P, peg_marker(P), SEQ(P, peg_negate(P, LIT(P, "{")), peg_negate(P, LIT(P, "[")), peg_any(P)));
        const size_t after = SEQ(P, peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_any(P))), peg_marker(P));
        arena_done(c, P, SEQ(P, peg_tag(P, "ext", peg_zero_or_more(P, non_json)), after));
        tags_t sr = parse_and_extract(c, P, d->suffix);
        if (sr.ok) ap->function.name_suffix = cat(c, ap->function.name_suffix, tg(&sr, "ext"));
    } else {
        peg_arena *P = arena_new(c);
        arena_done(c, P, peg_tag(P, "ext", peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_any(P)))));
        tags_t sr = parse_and_extract(c, P, d->suffix);
        if (sr.ok) {
            ap->function.name_suffix = cat(c, ap->function.name_suffix, tg(&sr, "ext"));
            peg_arena *Q = arena_new(c);
            const size_t as1 = SEQ(Q, peg_marker(Q), peg_space(Q), CHOICE(Q, LIT(Q, ARG_FIRST), LIT(Q, ARG_SECOND)));
            const size_t as2 = SEQ(Q, peg_marker(Q), peg_space(Q), CHOICE(Q, LIT(Q, ARG_FIRST), LIT(Q, ARG_SECOND)));
            arena_done(c, Q, SEQ(Q, peg_tag(Q, "sep", peg_zero_or_more(Q, SEQ(Q, peg_negate(Q, as1), peg_any(Q)))), as2));
            tags_t sp = parse_and_extract(c, Q, substr(c, d->suffix, strlen(tg(&sr, "ext")), NPOS));
            if (sp.ok) ap->function.args_separator = trim_ws(c, tg(&sp, "sep"));
        }
    }
    const char *suffix_marker = !empty(ap->format.per_call_end) ? ap->format.per_call_end : ap->format.section_end;
    const char *closer = "";
    if (empty(suffix_marker)) {
        tparams_t Bn = A;
        Bn.messages = list(c, 2, user_msg(c), nocall);
        cmp_t nt;
        if (compare_variants(c, &A, &Bn, &nt)) closer = substr(c, nt.diff.left, find(nt.diff.left, "YYYY") + 4, NPOS);
    } else {
        closer = substr(c, d->suffix, 0, find(d->suffix, suffix_marker));
    }
    if (!empty(closer)) {
        if (ap->format.mode == AP_TOOLS_TAG_WITH_TAGGED) {
            peg_arena *P = arena_new(c);
            arena_done(c, P, SEQ(P, peg_until_str(P, "YYYY"), LIT(P, "YYYY"), peg_space(P), peg_marker(P), peg_space(P), peg_tag(P, "close", peg_rest(P))));
            tags_t cr = parse_and_extract(c, P, closer);
            if (cr.ok) ap->function.close = tg(&cr, "close");
        } else if (ap->format.mode == AP_TOOLS_TAG_WITH_JSON) {
            peg_arena *P = arena_new(c);
            arena_done(c, P, SEQ(P, peg_until_str(P, "YYYY"), LIT(P, "YYYY"), peg_tag(P, "post_val", peg_rest(P))));
            tags_t cr = parse_and_extract(c, P, closer);
            if (cr.ok) {
                const char *post = tg(&cr, "post_val");
                const size_t pl = strlen(post);
                size_t pos = NPOS;
                for (size_t i = pl; i-- > 0;)
                    if (post[i] == '}' || post[i] == ']') { pos = i; break; }
                if (pos != NPOS && pos < pl - 1) ap->function.close = trim_lead(c, substr(c, post, pos + 1, NPOS));
            }
        }
    }
    ap->function.close = trim_lead(c, ap->function.close);
}

static jv *call_one_arg(ctx_t *c) { return tool_call(c, FUN_FIRST, "{\"" ARG_FIRST "\": \"XXXX\"}", CALL_ID_001); }
static jv *call_one_arg_other_val(ctx_t *c) { return tool_call(c, FUN_FIRST, "{\"" ARG_FIRST "\": \"YYYY\"}", CALL_ID_001); }
static jv *call_other_arg(ctx_t *c) { return tool_call(c, FUN_FIRST, "{\"" ARG_SECOND "\": \"YYYY\"}", CALL_ID_001); }
static jv *call_zero_args(ctx_t *c) { return tool_call(c, FUN_FIRST, "{}", CALL_ID_001); }

static jv *with_calls(ctx_t *c, jv *calls) { return list(c, 2, user_msg(c), msg(c, "assistant", "", NULL, calls)); }

static tags_t last_marker(ctx_t *c, const char *name, const char *input) {
    peg_arena *P = arena_new(c);
    const size_t l1 = SEQ(P, peg_marker(P), peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_any(P))), peg_end(P));
    const size_t l2 = SEQ(P, peg_marker(P), peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_any(P))), peg_end(P));
    arena_done(c, P, SEQ(P, peg_zero_or_more(P, SEQ(P, peg_negate(P, l1), peg_any(P))), peg_tag(P, name, l2)));
    return parse_and_extract(c, P, input);
}

static void extract_argument_name_markers(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(with_calls(c, list(c, 1, call_one_arg(c))), tools_fixture(c), 0, 1), B = A;
    B.messages = with_calls(c, list(c, 1, call_other_arg(c)));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    const diff_t *d = &cmp.diff;
    if (empty(d->left) || empty(d->right)) return;
    peg_arena *L = arena_new(c), *R = arena_new(c);
    {
        const char *dl[2] = {"\"", "X"}, *dr[2] = {"\"", "Y"};
        arena_done(c, L, SEQ(L, peg_tag(L, "pre", peg_until_str(L, ARG_FIRST)), LIT(L, ARG_FIRST), peg_tag(L, "suffix", peg_until_one_of(L, dl, 2))));
        arena_done(c, R, SEQ(R, peg_tag(R, "pre", peg_until_str(R, ARG_SECOND)), LIT(R, ARG_SECOND), peg_tag(R, "suffix", peg_until_one_of(R, dr, 2))));
    }
    tags_t lr = parse_anywhere(c, L, d->left), rr = parse_anywhere(c, R, d->right);
    if (lr.ok && rr.ok && !empty(tg(&lr, "pre")) && eq(tg(&lr, "pre"), tg(&rr, "pre")) && eq(tg(&lr, "suffix"), tg(&rr, "suffix"))) {
        ap->arguments.name_prefix = tg(&lr, "pre"), ap->arguments.name_suffix = tg(&lr, "suffix");
    } else if (!strncmp(d->left, ARG_FIRST, strlen(ARG_FIRST)) && !strncmp(d->right, ARG_SECOND, strlen(ARG_SECOND))) {
        tags_t pr = last_marker(c, "name_prefix", d->prefix);
        ap->arguments.name_prefix = pr.ok ? tg(&pr, "name_prefix") : d->prefix;
        const char *after_first = cat(c, substr(c, d->left, strlen(ARG_FIRST), NPOS), d->suffix);
        peg_arena *P = arena_new(c);
        arena_done(c, P, peg_tag(P, "suffix", SEQ(P, peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_any(P))), peg_marker(P), peg_space(P))));
        tags_t sr = parse_anywhere(c, P, after_first);
        if (sr.ok) ap->arguments.name_suffix = tg(&sr, "suffix");
    }
}

static void extract_argument_value_markers(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(with_calls(c, list(c, 1, call_one_arg(c))), tools_fixture(c), 0, 1), B = A;
    B.messages = with_calls(c, list(c, 1, call_one_arg_other_val(c)));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    const diff_t *d = &cmp.diff;
    if (!eq(d->left, "XXXX") || !eq(d->right, "YYYY")) return;
    const char *ending = cat(c, ARG_FIRST, ap->arguments.name_suffix), *prefix = d->prefix;
    if (rfind(prefix, ending) != NPOS) prefix = substr(c, prefix, rfind(prefix, ending) + strlen(ending), NPOS);
    if (!empty(prefix)) {
        tags_t pr = last_marker(c, "val_prefix", prefix);
        ap->arguments.value_prefix = pr.ok ? tg(&pr, "val_prefix") : prefix;
    }
    const char *value_suffix = d->suffix;
    if (!empty(ap->function.close)) {
        const size_t pos = find(value_suffix, ap->function.close);
        if (pos != NPOS) value_suffix = substr(c, value_suffix, 0, pos);
    } else if (!empty(ap->format.per_call_end) || !empty(ap->format.section_end)) {
        const char *end_marker = !empty(ap->format.per_call_end) ? ap->format.per_call_end : ap->format.section_end;
        const size_t pos = find(value_suffix, end_marker);
        if (pos != NPOS) value_suffix = substr(c, value_suffix, 0, pos);
    }
    if (!empty(trim_ws(c, value_suffix))) ap->arguments.value_suffix = value_suffix;
}

static void extract_argument_separator(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(with_calls(c, list(c, 1, call_one_arg(c))), tools_fixture(c), 0, 1), B = A;
    B.messages = with_calls(c, list(c, 1, first_tool_call(c)));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    if (!empty(cmp.diff.right)) ap->arguments.separator = until_common_prefix(c, cmp.diff.right, ARG_FIRST, ARG_SECOND);
}

static void extract_args_markers(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(with_calls(c, list(c, 1, call_zero_args(c))), tools_fixture(c), 0, 1), B = A;
    B.messages = with_calls(c, list(c, 1, call_one_arg(c)));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    const diff_t *d = &cmp.diff;
    if (ap->format.mode != AP_TOOLS_JSON_NATIVE) return;
    const char *pm = !empty(ap->format.section_start) ? ap->format.section_start : ap->format.per_call_start;
    const char *sm = !empty(ap->format.section_end) ? ap->format.section_end : ap->format.per_call_end;
    size_t ppos = empty(pm) ? 0 : rfind(d->prefix, pm), spos = empty(sm) ? strlen(d->suffix) : find(d->suffix, sm);
    if (ppos == NPOS) ppos = 0;
    if (spos == NPOS) spos = strlen(d->suffix);
    const char *pcut = substr(c, d->prefix, ppos + strlen(pm), NPOS), *scut = substr(c, d->suffix, 0, spos);
    const char *args_start = until_common_prefix(c, pcut, "{}", "{\"first\":"), *args_end = after_common_suffix(c, scut, "{}", "\"XXXX\"}");
    if (empty(args_start) && empty(args_end)) return;
    size_t at = find(args_start, FUN_FIRST);
    if (at != NPOS) args_start = substr(c, args_start, at + strlen(FUN_FIRST), strlen(args_start) - at - strlen(FUN_FIRST));
    at = find(args_start, CALL_ID_001);
    if (at != NPOS) args_start = substr(c, args_start, at + strlen(CALL_ID_001), strlen(args_start) - at - strlen(CALL_ID_001));
    ap->arguments.start = args_start, ap->arguments.end = args_end;
}

static const char *find_last_marker(ctx_t *c, const char *s) {
    peg_arena *P = arena_new(c);
    const size_t last = SEQ(P, peg_marker(P), peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_any(P))), peg_end(P));
    arena_done(c, P, SEQ(P, peg_zero_or_more(P, SEQ(P, peg_negate(P, last), peg_any(P))), peg_tag(P, "m", peg_marker(P))));
    tags_t r = parse_anywhere(c, P, s);
    return r.ok ? tg(&r, "m") : "";
}
static const char *find_first_marker(ctx_t *c, const char *s) {
    peg_arena *P = arena_new(c);
    arena_done(c, P, peg_tag(P, "m", peg_marker(P)));
    tags_t r = parse_anywhere(c, P, s);
    return r.ok ? tg(&r, "m") : "";
}

static void extract_call_id_markers(ctx_t *c, ag_autoparser *ap) {
    jv *alt = tool_call(c, FUN_FIRST, "{\"" ARG_FIRST "\": \"XXXX\", \"" ARG_SECOND "\": \"YYYY\"}", CALL_ID_999);
    tparams_t A = params(with_calls(c, list(c, 1, first_tool_call(c))), tools_fixture(c), 0, 1), B = A;
    B.messages = with_calls(c, list(c, 1, alt));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return;
    const diff_t *d = &cmp.diff;
    if (empty(d->left) && empty(d->right)) return;
    const char *common_id = SN(c, CALL_ID_001, common_prefix_len(CALL_ID_001, strlen(CALL_ID_001), CALL_ID_999, strlen(CALL_ID_999)));
    const size_t in_prefix = rfind(d->prefix, FUN_FIRST), in_suffix = find(d->suffix, FUN_FIRST);
    if (in_prefix != NPOS && in_suffix == NPOS) {
        const size_t args_in_prefix = find_from(d->prefix, "{", in_prefix), args_in_suffix = find(d->suffix, "{");
        if (args_in_suffix != NPOS && (args_in_prefix == NPOS || args_in_prefix > strlen(d->prefix))) {
            ap->call_id.pos = AP_CALL_ID_BETWEEN_FUNC_AND_ARGS;
            const char *after_func = substr(c, d->prefix, in_prefix + strlen(FUN_FIRST), NPOS);
            peg_arena *P = arena_new(c);
            arena_done(c, P, SEQ(P, peg_tag(P, "prefix", peg_marker(P)),
                                 peg_zero_or_more(P, SEQ(P, peg_negate(P, peg_marker(P)), peg_negate(P, LIT(P, common_id)), peg_any(P))), LIT(P, common_id)));
            tags_t ir = parse_anywhere(c, P, after_func);
            ap->call_id.prefix = ir.ok ? tg(&ir, "prefix") : find_last_marker(c, after_func);
            peg_arena *Q = arena_new(c);
            arena_done(c, Q, SEQ(Q, peg_zero_or_more(Q, SEQ(Q, peg_negate(Q, peg_marker(Q)), peg_negate(Q, LIT(Q, "{")), peg_any(Q))), peg_tag(Q, "suffix", peg_marker(Q))));
            tags_t sr = parse_anywhere(c, Q, d->suffix);
            if (sr.ok) ap->call_id.suffix = tg(&sr, "suffix");
        } else if (args_in_prefix != NPOS) {
            ap->call_id.pos = AP_CALL_ID_POST_ARGS;
            const char *after_args = substr(c, d->prefix, args_in_prefix, NPOS);
            const char *rb = strrchr(after_args, '}');
            if (rb) ap->call_id.prefix = find_last_marker(c, rb + 1);
            ap->call_id.suffix = find_first_marker(c, d->suffix);
        }
    } else if (in_suffix != NPOS && in_prefix == NPOS) {
        ap->call_id.pos = AP_CALL_ID_PRE_FUNC_NAME;
        ap->call_id.prefix = find_last_marker(c, d->prefix);
        ap->call_id.suffix = find_first_marker(c, substr(c, d->suffix, 0, in_suffix));
    }
    if (eq(ap->call_id.prefix, ap->arguments.end)) ap->call_id.prefix = "";
    if (eq(ap->call_id.suffix, ap->arguments.start)) ap->call_id.suffix = "";
    if (ap->call_id.pos != AP_CALL_ID_NONE && !empty(ap->call_id.suffix) && find(ap->format.per_call_end, ap->call_id.suffix) == 0) ap->format.per_call_end = "";
}

static const char *detect_assistant_start(ctx_t *c, ag_autoparser *ap) {
    tparams_t A = params(list(c, 1, user_msg(c)), NULL, 0, 1), B = A;
    B.messages = list(c, 2, user_msg(c), msg(c, "assistant", ASSISTANT_MSG, NULL, NULL));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) return "";
    const char *usermsg = cmp.diff.right;
    const char *ast = substr(c, usermsg, 0, find(usermsg, ASSISTANT_MSG));
    if (!empty(ap->reasoning.start) && contains(ast, trim_ws(c, ap->reasoning.start))) ast = substr(c, ast, 0, find(ast, trim_ws(c, ap->reasoning.start)));
    if (!empty(ap->reasoning.end) && contains(ast, trim_ws(c, ap->reasoning.end))) ast = substr(c, ast, 0, find(ast, trim_ws(c, ap->reasoning.end)));
    return trim_ws(c, ast);
}

static const char *detect_user_start(ctx_t *c) {
    tparams_t A = params(jv_list(c->a), NULL, 0, 1), B = A;
    B.messages = list(c, 1, user_msg(c));
    cmp_t cmp;
    if (!compare_variants(c, &A, &B, &cmp)) {
        jv *two = msg(c, "user", USER_MSG_TWO, NULL, NULL), *asst = msg(c, "assistant", ASSISTANT_MSG, NULL, NULL);
        A.messages = list(c, 2, two, asst);
        B = A;
        B.messages = list(c, 3, two, asst, user_msg(c));
        if (!compare_variants(c, &A, &B, &cmp)) return "";
    }
    const char *usermsg = cmp.diff.right;
    if (contains(usermsg, ASSISTANT_MSG)) usermsg = substr(c, usermsg, find(usermsg, ASSISTANT_MSG) + strlen(ASSISTANT_MSG), NPOS);
    const char *cand = substr(c, usermsg, 0, find(usermsg, USER_MSG));
    segs_t sg = segmentize_markers(c, cand);
    char *res = S(c, "");
    int met = 0;
    for (size_t i = 0; i < sg.n; i++) {
        char *lower = S(c, sg.s[i].v);
        for (char *q = lower; *q; q++) *q = (char)tolower((unsigned char)*q);
        if (sg.s[i].type == SEG_MARKER && !met && (contains(lower, "end") || contains(lower, "close"))) continue;
        if (sg.s[i].type == SEG_TEXT && !met && empty(trim_ws(c, sg.s[i].v))) continue;
        met |= sg.s[i].type == SEG_MARKER;
        res = cat(c, res, sg.s[i].v);
    }
    return trim_ws(c, res);
}

static void add_preserved(ctx_t *c, ag_autoparser *ap, const char *tok) {
    const char *t = trim_ws(c, tok);
    if (empty(t)) return;
    for (int i = 0; i < ap->n_preserved; i++)
        if (eq(ap->preserved[i], t)) return;
    if (ap->n_preserved < 64) ap->preserved[ap->n_preserved++] = t;
}
static void push_preserved(ag_autoparser *ap, const char *t) {
    if (ap->n_preserved < 64) ap->preserved[ap->n_preserved++] = t;
}

static void collect_preserved_tokens(ctx_t *c, ag_autoparser *ap) {
    const char *all[] = {ap->reasoning.start, ap->reasoning.end, ap->content.start, ap->content.end, ap->format.section_start,
                         ap->format.section_end, ap->format.per_call_start, ap->format.per_call_end, ap->function.name_prefix,
                         ap->function.name_suffix, ap->function.args_separator, ap->function.close, ap->arguments.start, ap->arguments.end,
                         ap->arguments.name_prefix, ap->arguments.name_suffix, ap->arguments.separator, ap->arguments.value_prefix,
                         ap->arguments.value_suffix, ap->call_id.prefix, ap->call_id.suffix};
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++) add_preserved(c, ap, all[i]);
}

static void workarounds(ctx_t *c, ag_autoparser *ap) {
    const char *src = c->src;
    if (contains(src, "content.split('</think>')") && !contains(src, "reasoning_content") && !contains(src, "<SPECIAL_12>") &&
        ap->reasoning.mode == AP_REASONING_NONE) {
        ap->reasoning.mode = AP_REASONING_TAG_BASED, ap->reasoning.start = "<think>", ap->reasoning.end = "</think>";
        push_preserved(ap, "<think>"), push_preserved(ap, "</think>");
    }
    if (contains(src, "Write your thoughts between <think></think> and write your response between <response></response>")) {
        ap->reasoning.mode = AP_REASONING_TAG_BASED, ap->reasoning.start = "<think>", ap->reasoning.end = "</think>";
        push_preserved(ap, "<think>"), push_preserved(ap, "</think>");
        ap->content.mode = AP_CONTENT_WRAPPED_WITH_REASONING, ap->content.start = "<response>", ap->content.end = "</response>";
        push_preserved(ap, "<response>"), push_preserved(ap, "</response>");
    }
    if (contains(src, "<|CHATBOT_TOKEN|>") && contains(src, "<|END_OF_TURN_TOKEN|>") && empty(ap->content.start)) {
        ap->content.mode = AP_CONTENT_ALWAYS_WRAPPED, ap->content.start = "<|CHATBOT_TOKEN|>", ap->content.end = "<|END_OF_TURN_TOKEN|>";
        push_preserved(ap, "<|CHATBOT_TOKEN|>"), push_preserved(ap, "<|END_OF_TURN_TOKEN|>");
        ap->user_start = "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>";
    }
    if (contains(src, "set has_code_interpreter = tools | selectattr(\"type\", \"equalto\", \"code_interpreter\") | list | length > 0")) {
        ap->content.mode = AP_CONTENT_PLAIN, ap->content.end = "";
        ap->function.name_prefix = "", ap->format.section_start = "", ap->format.section_end = "";
        ap->format.per_call_start = "<function=", ap->format.per_call_end = "</function>", ap->function.close = "";
        ap->n_preserved = 0;
        push_preserved(ap, "<|eot_id|>"), push_preserved(ap, "<|eom_id|>"), push_preserved(ap, "<function="), push_preserved(ap, ">");
        push_preserved(ap, "</function>");
    }
    if (contains(src, "{{'<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c><\xef\xbd\x9ctool\xe2\x96\x81"
                      "call\xe2\x96\x81" "begin\xef\xbd\x9c>' + tool['type'] + '<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>'")) {
        ap->format.section_start = "<\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>";
        ap->format.section_end = "<\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>";
        ap->format.per_call_start = "<\xef\xbd\x9ctool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>function";
        ap->function.name_prefix = "<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>";
        ap->format.per_call_end = "<\xef\xbd\x9ctool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>";
        ap->function.close = "```";
    }
    if (contains(src, "<SPECIAL_10>") && contains(src, "<SPECIAL_11>") && contains(src, "<SPECIAL_12>") && contains(src, "<TOOL_RESPONSE>")) {
        ap->format.mode = AP_TOOLS_JSON_NATIVE, ap->format.section_start = "", ap->format.section_end = "";
        ap->format.per_call_start = "<TOOLCALL>", ap->format.per_call_end = "</TOOLCALL>", ap->format.tools_array_wrapped = 1;
        ap->content.mode = AP_CONTENT_PLAIN, ap->content.start = "", ap->content.end = "";
        ap->reasoning.mode = AP_REASONING_TAG_BASED, ap->reasoning.start = "<think>\n", ap->reasoning.end = "</think>";
        ap->assistant_start = "<SPECIAL_11>Assistant", ap->user_start = "<SPECIAL_11>User";
        ap->n_preserved = 0;
        push_preserved(ap, "<SPECIAL_11>"), push_preserved(ap, "</think>"), push_preserved(ap, "<TOOLCALL>"), push_preserved(ap, "</TOOLCALL>");
    }
    if (contains(src, "{%- set system_prompt = '<|start_header_id|>' + 'system' + '<|end_header_id|>\\n\\n' + message['content'] | trim + '\\n' + "
                      "system_prompt_suffix + '<|eot_id|>' -%}")) {
        ap->assistant_start = "<|start_header_id|>assistant<|end_header_id|>", ap->user_start = "<|start_header_id|>user<|end_header_id|>";
    }
    if (contains(src, "<|begin|>assistant<|think|><|end|>")) ap->assistant_start = "<|begin|>assistant";
    if (contains(src, "if not loop.last and '[BEGIN FINAL RESPONSE]' in asst_text")) ap->user_start = "<|begin_user|>", ap->assistant_start = "<|begin_assistant|>";
    if (contains(src, "Respond in the format {\"name\": function name") && contains(src, "Do not use variables.")) ap->format.openai_wrapper_trigger = 1;
    if (contains(src, "laguna_glm_thinking")) {
        ap->reasoning.start = trim_ws(c, ap->reasoning.start), ap->reasoning.end = trim_ws(c, ap->reasoning.end);
        ap->arguments.value_prefix = trim_ws(c, ap->arguments.value_prefix), ap->arguments.value_suffix = trim_ws(c, ap->arguments.value_suffix);
        ap->arguments.separator = trim_ws(c, ap->arguments.separator);
        ap->arguments.tolerate_intertag_whitespace = 1;
        if (ap->n_stops < 8) ap->stops[ap->n_stops++] = "</assistant>";
    }
    if (contains(src, "Bailing V3 chat template")) {
        ap->arguments.value_suffix = trim_ws(c, ap->arguments.value_suffix);
        ap->arguments.tolerate_intertag_whitespace = 1;
    }
}

static void defaults(ag_autoparser *ap) {
    ap->user_start = ap->assistant_start = "";
    ap->reasoning.start = ap->reasoning.end = "";
    ap->content.start = ap->content.end = "";
    ap->format.section_start = ap->format.section_end = ap->format.per_call_start = ap->format.per_call_end = "";
    ap->format.function_field = "function", ap->format.name_field = "name", ap->format.args_field = "arguments";
    ap->format.id_field = ap->format.gen_id_field = "";
    ap->function.name_prefix = ap->function.name_suffix = ap->function.args_separator = ap->function.close = "";
    ap->arguments.start = ap->arguments.end = ap->arguments.name_prefix = ap->arguments.name_suffix = "";
    ap->arguments.value_prefix = ap->arguments.value_suffix = ap->arguments.separator = "";
    ap->call_id.prefix = ap->call_id.suffix = "";
}

static int analyze(ctx_t *c, ag_autoparser *ap) {
    if (setjmp(c->fail)) return -1;
    compare_reasoning_presence(c, ap);
    compare_thinking_enabled(c, ap);
    if (ap->caps.tool_calls) compare_reasoning_scope(c, ap);
    analyze_content(c, ap);
    if (ap->caps.tool_calls) {
        analyze_tool_calls(c, ap, ap->caps.parallel_tool_calls);
        if (ap->format.mode != AP_TOOLS_NONE && ap->format.mode != AP_TOOLS_JSON_NATIVE) {
            if (ap->caps.parallel_tool_calls) check_per_call_markers(c, ap);
            extract_function_markers(c, ap);
            if (ap->format.mode == AP_TOOLS_TAG_WITH_TAGGED) extract_argument_name_markers(c, ap), extract_argument_value_markers(c, ap);
            extract_argument_separator(c, ap);
            extract_args_markers(c, ap);
            extract_call_id_markers(c, ap);
        }
    }
    ap->assistant_start = detect_assistant_start(c, ap);
    ap->user_start = detect_user_start(c);
    collect_preserved_tokens(c, ap);
    workarounds(c, ap);
    ap->complete = 1;
    return 0;
}

int ag_autoparser_analyze(ag_autoparser *ap, const char *tmpl_src, const ag_tmpl_caps *caps, ap_render_fn render, void *ud, char *why, size_t why_len) {
    memset(ap, 0, sizeof(*ap));
    ap->a = jarena_new();
    ap->caps = *caps;
    defaults(ap);
    ctx_t c;
    memset(&c, 0, sizeof(c));
    c.a = ap->a, c.src = tmpl_src, c.render = render, c.ud = ud, c.why = why, c.why_len = why_len;
    if (why && why_len) why[0] = 0;
    return analyze(&c, ap);
}

void ag_autoparser_free(ag_autoparser *ap) {
    if (ap && ap->a) jarena_free(ap->a);
    if (ap) ap->a = NULL;
}

static void jstr(FILE *f, const char *s) {
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '"') fputs("\\\"", f);
        else if (*p == '\\') fputs("\\\\", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p == '\b') fputs("\\b", f);
        else if (*p == '\f') fputs("\\f", f);
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}
static void kv(FILE *f, const char *k, const char *v) { fprintf(f, "%s ", k); jstr(f, v); fputc('\n', f); }

void ag_autoparser_print(const ag_autoparser *ap, FILE *f) {
    static const char *const rm[] = {"NONE", "TAG_BASED", "TOOLS_ONLY"}, *const cm[] = {"PLAIN", "ALWAYS_WRAPPED", "WRAPPED_WITH_REASONING"};
    static const char *const tm[] = {"NONE", "JSON_NATIVE", "TAG_WITH_JSON", "TAG_WITH_TAGGED"};
    static const char *const im[] = {"NONE", "PRE_FUNC_NAME", "BETWEEN_FUNC_AND_ARGS", "POST_ARGS"};
    kv(f, "user_start", ap->user_start), kv(f, "assistant_start", ap->assistant_start);
    kv(f, "reasoning.mode", rm[ap->reasoning.mode]), kv(f, "reasoning.start", ap->reasoning.start), kv(f, "reasoning.end", ap->reasoning.end);
    kv(f, "content.mode", cm[ap->content.mode]), kv(f, "content.start", ap->content.start), kv(f, "content.end", ap->content.end);
    fprintf(f, "content.requires_nonnull_content %d\n", ap->content.requires_nonnull_content);
    kv(f, "tools.mode", tm[ap->format.mode]), kv(f, "section_start", ap->format.section_start), kv(f, "section_end", ap->format.section_end);
    kv(f, "per_call_start", ap->format.per_call_start), kv(f, "per_call_end", ap->format.per_call_end);
    fprintf(f, "fun_name_is_key %d tools_array_wrapped %d openai_wrapper_trigger %d\n", ap->format.fun_name_is_key, ap->format.tools_array_wrapped,
            ap->format.openai_wrapper_trigger);
    kv(f, "function_field", ap->format.function_field), kv(f, "name_field", ap->format.name_field), kv(f, "args_field", ap->format.args_field);
    kv(f, "id_field", ap->format.id_field), kv(f, "gen_id_field", ap->format.gen_id_field);
    fputs("parameter_order [", f);
    for (int i = 0; i < ap->format.n_parameter_order; i++) { if (i) fputc(',', f); jstr(f, ap->format.parameter_order[i]); }
    fputs("]\n", f);
    kv(f, "function.name_prefix", ap->function.name_prefix), kv(f, "function.name_suffix", ap->function.name_suffix);
    kv(f, "function.args_separator", ap->function.args_separator), kv(f, "function.close", ap->function.close);
    kv(f, "args.start", ap->arguments.start), kv(f, "args.end", ap->arguments.end), kv(f, "args.name_prefix", ap->arguments.name_prefix);
    kv(f, "args.name_suffix", ap->arguments.name_suffix), kv(f, "args.value_prefix", ap->arguments.value_prefix);
    kv(f, "args.value_suffix", ap->arguments.value_suffix), kv(f, "args.separator", ap->arguments.separator);
    kv(f, "call_id.pos", im[ap->call_id.pos]), kv(f, "call_id.prefix", ap->call_id.prefix), kv(f, "call_id.suffix", ap->call_id.suffix);
    fputs("preserved_tokens [", f);
    for (int i = 0; i < ap->n_preserved; i++) { if (i) fputc(',', f); jstr(f, ap->preserved[i]); }
    fputs("]\nadditional_stops [", f);
    for (int i = 0; i < ap->n_stops; i++) { if (i) fputc(',', f); jstr(f, ap->stops[i]); }
    fputs("]\n", f);
}
