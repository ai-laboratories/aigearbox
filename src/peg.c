#include <ctype.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"
#include "peg.h"

#define RULE_RECURSIVE_LIMIT 64

static void *agrow(jarena *a, void *p, size_t n, size_t *cap, size_t want, size_t each) {
    if (want <= *cap) return p;
    size_t c = *cap ? *cap * 2 : 8;
    while (c < want) c *= 2;
    void *q = jarena_alloc(a, c * each);
    if (n) memcpy(q, p, n * each);
    *cap = c;
    return q;
}
#define APUSH(a, arr, n, cap, item)                                                         \
    do {                                                                                    \
        (arr) = agrow((a), (arr), (n), &(cap), (n) + 1, sizeof(*(arr)));                    \
        (arr)[(n)++] = (item);                                                              \
    } while (0)

typedef struct { const char *text; size_t len; int32_t id; } tok_entry;
static int tok_cmp(const void *a, const void *b) {
    const tok_entry *x = a, *y = b;
    const size_t n = x->len < y->len ? x->len : y->len;
    const int c = memcmp(x->text, y->text, n);
    if (c) return c;
    if (x->len != y->len) return x->len < y->len ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id;
}

void peg_tokens_of(const struct ag_model *m, jarena *a, peg_tokens *t) {
    memset(t, 0, sizeof(*t));
    const int nv = ag_model_n_vocab(m);
    tok_entry *e = malloc(sizeof(tok_entry) * (size_t)(nv ? nv : 1));
    int n = 0;
    for (int32_t id = 0; id < nv; id++) {
        const char *text;
        size_t len;
        const int type = ag_token_type(m, id, &text, &len);
        if (type == 3 || type == 4) e[n++] = (tok_entry){text, len, id};
    }
    qsort(e, (size_t)n, sizeof(tok_entry), tok_cmp);
    t->text = jarena_alloc(a, sizeof(char *) * (size_t)(n ? n : 1));
    t->len = jarena_alloc(a, sizeof(size_t) * (size_t)(n ? n : 1));
    t->id = jarena_alloc(a, sizeof(int32_t) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) {
        if (t->n && t->len[t->n - 1] == e[i].len && !memcmp(t->text[t->n - 1], e[i].text, e[i].len)) continue;
        t->text[t->n] = jarena_strndup(a, e[i].text, e[i].len), t->len[t->n] = e[i].len, t->id[t->n] = e[i].id;
        t->n++;
    }
    free(e);
}

int32_t peg_token_id(const peg_tokens *t, const char *text, size_t len) {
    int lo = 0, hi = t->n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const size_t n = t->len[mid] < len ? t->len[mid] : len;
        int c = memcmp(t->text[mid], text, n);
        if (!c && t->len[mid] != len) c = t->len[mid] < len ? -1 : 1;
        if (!c) return t->id[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return -1;
}

static int is_hex_digit(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

static size_t parse_hex_escape(const char *s, size_t len, size_t pos, int hex_count, uint32_t *value) {
    if (pos + (size_t)hex_count > len) return 0;
    uint32_t v = 0;
    for (int i = 0; i < hex_count; i++) {
        const char c = s[pos + (size_t)i];
        if (!is_hex_digit(c)) return 0;
        v <<= 4;
        v += (uint32_t)(c >= 'a' ? c - 'a' + 10 : c >= 'A' ? c - 'A' + 10 : c - '0');
    }
    *value = v;
    return (size_t)hex_count;
}

static size_t parse_char_class_char(const char *s, size_t len, size_t pos, uint32_t *out) {
    if (s[pos] == '\\' && pos + 1 < len) {
        uint32_t v;
        size_t k;
        switch (s[pos + 1]) {
            case 'x': if ((k = parse_hex_escape(s, len, pos + 2, 2, &v))) { *out = v; return 2 + k; } *out = 'x'; return 2;
            case 'u': if ((k = parse_hex_escape(s, len, pos + 2, 4, &v))) { *out = v; return 2 + k; } *out = 'u'; return 2;
            case 'U': if ((k = parse_hex_escape(s, len, pos + 2, 8, &v))) { *out = v; return 2 + k; } *out = 'U'; return 2;
            case 'n': *out = '\n'; return 2;
            case 't': *out = '\t'; return 2;
            case 'r': *out = '\r'; return 2;
            case '\\': *out = '\\'; return 2;
            case ']': *out = ']'; return 2;
            case '[': *out = '['; return 2;
            default: *out = (uint32_t)(unsigned char)s[pos + 1]; return 2;
        }
    }
    *out = (uint32_t)(unsigned char)s[pos];
    return 1;
}

static void parse_char_classes(jarena *a, const char *classes, peg_range **ranges, int *n_ranges, int *negated) {
    const char *c = classes;
    size_t len = strlen(c);
    if (len && c[0] == '[') c++, len--;
    if (len && c[len - 1] == ']') len--;
    *negated = 0;
    if (len && c[0] == '^') { *negated = 1; c++, len--; }
    size_t cap = 0, n = 0;
    peg_range *r = NULL;
    for (size_t i = 0; i < len;) {
        uint32_t start, end;
        i += parse_char_class_char(c, len, i, &start);
        if (i + 1 < len && c[i] == '-') {
            const size_t el = parse_char_class_char(c, len, i + 1, &end);
            APUSH(a, r, n, cap, ((peg_range){start, end}));
            i += 1 + el;
        } else {
            APUSH(a, r, n, cap, ((peg_range){start, start}));
        }
    }
    *ranges = r, *n_ranges = (int)n;
}

void peg_init(peg_arena *A, jarena *a, const peg_tokens *tokens) {
    memset(A, 0, sizeof(*A));
    A->a = a;
    A->root = PEG_NONE;
    if (tokens) A->tokens = *tokens;
}

void peg_fail(peg_arena *A, const char *fmt, ...) {
    if (A->failed) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(A->err, sizeof(A->err), fmt, ap);
    va_end(ap);
    A->failed = 1;
}

size_t peg_add(peg_arena *A, peg_parser p) {
    APUSH(A->a, A->p, A->n, A->cap, p);
    return A->n - 1;
}

static peg_parser mk(int kind) {
    peg_parser p;
    memset(&p, 0, sizeof(p));
    p.kind = kind;
    p.child = p.content = p.rstart = p.rrest = PEG_NONE;
    return p;
}

static void add_rule_name(peg_arena *A, const char *name, size_t id) {
    for (size_t i = 0; i < A->n_rules; i++)
        if (!strcmp(A->rule_name[i], name)) { A->rule_id[i] = id; return; }
    size_t cap = A->cap_rules;
    APUSH(A->a, A->rule_name, A->n_rules, A->cap_rules, name);
    A->cap_rules = cap;
    size_t n = A->n_rules - 1;
    APUSH(A->a, A->rule_id, n, A->cap_rules, id);
}

size_t peg_get_rule(const peg_arena *A, const char *name) {
    for (size_t i = 0; i < A->n_rules; i++)
        if (!strcmp(A->rule_name[i], name)) return A->rule_id[i];
    return PEG_NONE;
}

size_t peg_eps(peg_arena *A) { return peg_add(A, mk(PEG_EPS)); }
size_t peg_start(peg_arena *A) { return peg_add(A, mk(PEG_START)); }
size_t peg_end(peg_arena *A) { return peg_add(A, mk(PEG_END)); }
size_t peg_literal_n(peg_arena *A, const char *s, size_t n) {
    peg_parser p = mk(PEG_LITERAL);
    p.str = jarena_strndup(A->a, s, n), p.str_len = n;
    return peg_add(A, p);
}
size_t peg_literal(peg_arena *A, const char *s) { return peg_literal_n(A, s, strlen(s)); }

size_t peg_token(peg_arena *A, const char *piece) {
    const int32_t id = peg_token_id(&A->tokens, piece, strlen(piece));
    if (id < 0) return peg_literal(A, piece);
    peg_parser p = mk(PEG_TOKEN);
    p.token = id;
    p.str = jarena_strndup(A->a, piece, strlen(piece)), p.str_len = strlen(piece);
    return peg_add(A, p);
}

size_t peg_tokens_choice(peg_arena *A, const char *const *pieces, int n, int negate) {
    if (!negate) {
        size_t *alts = malloc(sizeof(size_t) * (size_t)(n ? n : 1));
        for (int i = 0; i < n; i++) alts[i] = peg_token(A, pieces[i]);
        const size_t r = peg_choice(A, alts, n);
        free(alts);
        return r;
    }
    peg_parser p = mk(PEG_TOKEN_NOT);
    p.tokens = jarena_alloc(A->a, sizeof(int32_t) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) {
        const int32_t id = peg_token_id(&A->tokens, pieces[i], strlen(pieces[i]));
        if (id < 0) peg_fail(A, "token is not registered with the builder: %s", pieces[i]);
        p.tokens[p.n_tokens++] = id;
    }
    return peg_add(A, p);
}

static size_t flat(peg_arena *A, int kind, const size_t *ids, int n) {
    peg_parser p = mk(kind);
    size_t cap = 0, k = 0;
    for (int i = 0; i < n; i++) {
        const peg_parser *c = &A->p[ids[i]];
        if (c->kind == kind)
            for (int j = 0; j < c->n_kids; j++) APUSH(A->a, p.kids, k, cap, c->kids[j]);
        else
            APUSH(A->a, p.kids, k, cap, ids[i]);
    }
    p.n_kids = (int)k;
    return peg_add(A, p);
}
size_t peg_seq(peg_arena *A, const size_t *ids, int n) { return flat(A, PEG_SEQ, ids, n); }
size_t peg_choice(peg_arena *A, const size_t *ids, int n) { return flat(A, PEG_CHOICE, ids, n); }

size_t peg_repeat(peg_arena *A, size_t c, int min, int max) {
    peg_parser p = mk(PEG_REPEAT);
    p.child = c, p.min = min, p.max = max;
    return peg_add(A, p);
}
size_t peg_optional(peg_arena *A, size_t c) { return peg_repeat(A, c, 0, 1); }
size_t peg_zero_or_more(peg_arena *A, size_t c) { return peg_repeat(A, c, 0, -1); }
size_t peg_one_or_more(peg_arena *A, size_t c) { return peg_repeat(A, c, 1, -1); }
size_t peg_peek(peg_arena *A, size_t c) {
    peg_parser p = mk(PEG_AND);
    p.child = c;
    return peg_add(A, p);
}
size_t peg_negate(peg_arena *A, size_t c) {
    peg_parser p = mk(PEG_NOT);
    p.child = c;
    return peg_add(A, p);
}
size_t peg_any(peg_arena *A) { return peg_add(A, mk(PEG_ANY)); }
size_t peg_space(peg_arena *A) { return peg_add(A, mk(PEG_SPACE)); }

size_t peg_chars(peg_arena *A, const char *classes, int min, int max) {
    peg_parser p = mk(PEG_CHARS);
    p.str = jarena_strndup(A->a, classes, strlen(classes)), p.str_len = strlen(classes);
    parse_char_classes(A->a, classes, &p.ranges, &p.n_ranges, &p.negated);
    p.min = min, p.max = max;
    return peg_add(A, p);
}

size_t peg_ref(peg_arena *A, const char *name) {
    peg_parser p = mk(PEG_REF);
    p.str = jarena_strndup(A->a, name, strlen(name)), p.str_len = strlen(name);
    return peg_add(A, p);
}

typedef struct { size_t *v; size_t n, cap; } nset;
static void nset_add(jarena *a, nset *s, size_t x) {
    size_t lo = 0, hi = s->n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (s->v[mid] == x) return;
        if (s->v[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    s->v = agrow(a, s->v, s->n, &s->cap, s->n + 1, sizeof(size_t));
    memmove(s->v + lo + 1, s->v + lo, sizeof(size_t) * (s->n - lo));
    s->v[lo] = x;
    s->n++;
}

static nset insert_delimiter(peg_arena *A, ag_trie *trie, size_t id, nset from) {
    const peg_parser *p = &A->p[id];
    nset ends = {0};
    switch (p->kind) {
        case PEG_TAG: case PEG_ATOMIC: return insert_delimiter(A, trie, p->child, from);
        case PEG_LITERAL:
            for (size_t k = 0; k < from.n; k++) {
                size_t node = from.v[k], pos = 0;
                while (pos < p->str_len) {
                    const utf8_parse_result r = common_parse_utf8_codepoint(p->str, p->str_len, pos);
                    if (r.status != UTF8_SUCCESS) break;
                    node = trie_extend(trie, node, (trie_sym){TRIE_CODEPOINT, r.codepoint});
                    pos += r.bytes_consumed;
                }
                nset_add(A->a, &ends, node);
            }
            return ends;
        case PEG_TOKEN:
            for (size_t k = 0; k < from.n; k++) nset_add(A->a, &ends, trie_extend(trie, from.v[k], (trie_sym){TRIE_TOKEN, (uint32_t)p->token}));
            return ends;
        case PEG_CHOICE:
            for (int i = 0; i < p->n_kids; i++) {
                const nset e = insert_delimiter(A, trie, p->kids[i], from);
                for (size_t k = 0; k < e.n; k++) nset_add(A->a, &ends, e.v[k]);
            }
            return ends;
        case PEG_SEQ:
            for (int i = 0; i < p->n_kids; i++) from = insert_delimiter(A, trie, p->kids[i], from);
            return from;
        default:
            peg_fail(A, "a delimiter may only be a sequence of literals, tokens, and choices of them, possibly wrapped in tags and atomics");
            return ends;
    }
}

static nset root_set(jarena *a) {
    nset s = {0};
    nset_add(a, &s, 0);
    return s;
}

static void build_until_matcher(peg_arena *A, peg_parser *p) {
    trie_init(&p->matcher);
    for (int b = 0; b < p->n_branches; b++) {
        const nset ends = insert_delimiter(A, &p->matcher, p->branches[b].delimiter, root_set(A->a));
        for (size_t k = 0; k < ends.n; k++) {
            if (ends.v[k] == 0) { peg_fail(A, "delimiter must not match the empty string"); continue; }
            const int32_t owner = trie_mark(&p->matcher, ends.v[k], b);
            if (owner != b && p->include) peg_fail(A, "until branches %d and %d must not share a delimiter", owner, b);
        }
    }
}

size_t peg_until_one_of(peg_arena *A, const char *const *delims, int n) {
    peg_parser p = mk(PEG_UNTIL);
    p.branches = jarena_alloc(A->a, sizeof(peg_branch) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) p.branches[p.n_branches++] = (peg_branch){peg_literal(A, delims[i]), PEG_NONE};
    build_until_matcher(A, &p);
    return peg_add(A, p);
}
size_t peg_until_str(peg_arena *A, const char *delim) { return peg_until_one_of(A, &delim, 1); }
size_t peg_until(peg_arena *A, size_t delimiter) {
    peg_parser p = mk(PEG_UNTIL);
    p.branches = jarena_alloc(A->a, sizeof(peg_branch));
    p.branches[0] = (peg_branch){delimiter, PEG_NONE}, p.n_branches = 1;
    build_until_matcher(A, &p);
    return peg_add(A, p);
}
size_t peg_rest(peg_arena *A) { return peg_until_one_of(A, NULL, 0); }

size_t peg_through(peg_arena *A, size_t content, const peg_branch *branches, int n, int optional) {
    if (n == 0) peg_fail(A, "through requires at least one branch");
    peg_parser p = mk(PEG_UNTIL);
    p.branches = jarena_alloc(A->a, sizeof(peg_branch) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) p.branches[i] = branches[i];
    p.n_branches = n;
    p.include = 1, p.optional = optional, p.content = content;
    build_until_matcher(A, &p);
    return peg_add(A, p);
}

size_t peg_schema(peg_arena *A, size_t c, const char *name, const sch *node, int raw) {
    peg_parser p = mk(PEG_SCHEMA);
    p.child = c, p.node = node, p.raw = raw;
    p.str = jarena_strndup(A->a, name, strlen(name)), p.str_len = strlen(name);
    return peg_add(A, p);
}

size_t peg_rule(peg_arena *A, const char *name, size_t c, int trigger) {
    const char *clean = gbnf_format_rule_name(A->a, name);
    peg_parser p = mk(PEG_RULE);
    p.str = clean, p.str_len = strlen(clean), p.child = c, p.trigger = trigger;
    add_rule_name(A, clean, peg_add(A, p));
    return peg_ref(A, clean);
}

size_t peg_rule_fn(peg_arena *A, const char *name, size_t (*fn)(peg_arena *, void *), void *ud, int trigger) {
    const char *clean = gbnf_format_rule_name(A->a, name);
    if (peg_get_rule(A, clean) != PEG_NONE) return peg_ref(A, clean);
    const size_t placeholder = peg_any(A);
    peg_parser ph = mk(PEG_RULE);
    ph.str = clean, ph.str_len = strlen(clean), ph.child = placeholder, ph.trigger = trigger;
    add_rule_name(A, clean, peg_add(A, ph));
    const size_t body = fn(A, ud);
    peg_parser p = mk(PEG_RULE);
    p.str = clean, p.str_len = strlen(clean), p.child = body, p.trigger = trigger;
    add_rule_name(A, clean, peg_add(A, p));
    return peg_ref(A, clean);
}

size_t peg_trigger_rule(peg_arena *A, const char *name, size_t start, size_t rest) {
    ag_trie scratch;
    trie_init(&scratch);
    const nset ends = insert_delimiter(A, &scratch, start, root_set(A->a));
    trie_free(&scratch);
    for (size_t k = 0; k < ends.n; k++)
        if (ends.v[k] == 0) peg_fail(A, "trigger start must not match the empty string");
    const char *clean = gbnf_format_rule_name(A->a, name);
    const size_t both[2] = {start, rest};
    const size_t seq = peg_seq(A, both, 2);
    peg_parser p = mk(PEG_RULE);
    p.str = clean, p.str_len = strlen(clean), p.child = seq, p.trigger = 1, p.rstart = start, p.rrest = rest;
    add_rule_name(A, clean, peg_add(A, p));
    return peg_ref(A, clean);
}

size_t peg_atomic(peg_arena *A, size_t c) {
    peg_parser p = mk(PEG_ATOMIC);
    p.child = c;
    return peg_add(A, p);
}
size_t peg_tag(peg_arena *A, const char *tag, size_t c) {
    peg_parser p = mk(PEG_TAG);
    p.child = c, p.str = jarena_strndup(A->a, tag, strlen(tag)), p.str_len = strlen(tag);
    return peg_add(A, p);
}
size_t peg_gbnf(peg_arena *A, size_t c, const char *grammar) {
    peg_parser p = mk(PEG_GBNF);
    p.child = c, p.str = jarena_strndup(A->a, grammar, strlen(grammar)), p.str_len = strlen(grammar);
    return peg_add(A, p);
}
void peg_set_root(peg_arena *A, size_t p) { A->root = p; }

static size_t resolve_ref(peg_arena *A, size_t id) {
    if (id == PEG_NONE || A->p[id].kind != PEG_REF) return id;
    const size_t r = peg_get_rule(A, A->p[id].str);
    if (r == PEG_NONE) { peg_fail(A, "Rule not found: %s", A->p[id].str); return id; }
    return r;
}

int peg_build(peg_arena *A) {
    for (size_t i = 0; i < A->n; i++) {
        peg_parser *p = &A->p[i];
        switch (p->kind) {
            case PEG_SEQ: case PEG_CHOICE:
                for (int k = 0; k < p->n_kids; k++) p->kids[k] = resolve_ref(A, p->kids[k]);
                break;
            case PEG_REPEAT: case PEG_AND: case PEG_NOT: case PEG_TAG: case PEG_ATOMIC: case PEG_GBNF: case PEG_SCHEMA:
                p->child = resolve_ref(A, p->child);
                break;
            case PEG_UNTIL:
                if (p->content != PEG_NONE) p->content = resolve_ref(A, p->content);
                for (int b = 0; b < p->n_branches; b++) {
                    p->branches[b].delimiter = resolve_ref(A, p->branches[b].delimiter);
                    if (p->branches[b].rest != PEG_NONE) p->branches[b].rest = resolve_ref(A, p->branches[b].rest);
                }
                break;
            case PEG_RULE:
                p->child = resolve_ref(A, p->child);
                if (p->rstart != PEG_NONE) { p->rstart = resolve_ref(A, p->rstart); p->rrest = resolve_ref(A, p->rrest); }
                break;
            default: break;
        }
    }
    if (A->root != PEG_NONE) A->root = resolve_ref(A, A->root);
    return A->failed ? -1 : 0;
}

#define SEQ(A, ...) ({ const size_t _ids[] = {__VA_ARGS__}; peg_seq((A), _ids, (int)(sizeof(_ids) / sizeof(*_ids))); })
#define CHOICE(A, ...) ({ const size_t _ids[] = {__VA_ARGS__}; peg_choice((A), _ids, (int)(sizeof(_ids) / sizeof(*_ids))); })

size_t peg_string_content(peg_arena *A, char delimiter) {
    peg_parser p = mk(PEG_STRING);
    p.delimiter = delimiter;
    return peg_add(A, p);
}

static size_t dq_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_literal(A, "\""), b = peg_string_content(A, '"'), c = peg_literal(A, "\"");
    return SEQ(A, a, b, c);
}
size_t peg_double_quoted_string(peg_arena *A) { return peg_rule_fn(A, "double-quoted-string", dq_body, NULL, 0); }
static size_t sq_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_literal(A, "'"), b = peg_string_content(A, '\''), c = peg_literal(A, "'");
    return SEQ(A, a, b, c);
}
size_t peg_single_quoted_string(peg_arena *A) { return peg_rule_fn(A, "single-quoted-string", sq_body, NULL, 0); }
static size_t quoted_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_double_quoted_string(A), b = peg_single_quoted_string(A);
    return CHOICE(A, a, b);
}
size_t peg_quoted_string(peg_arena *A) { return peg_rule_fn(A, "quoted-string", quoted_body, NULL, 0); }

static size_t number_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t digit1_9 = peg_chars(A, "[1-9]", 1, 1);
    const size_t digits = peg_chars(A, "[0-9]", 1, -1);
    const size_t zero = peg_literal(A, "0");
    const size_t rest_digits = peg_chars(A, "[0-9]", 0, -1);
    const size_t int_part = CHOICE(A, zero, SEQ(A, digit1_9, rest_digits));
    const size_t dot = peg_literal(A, ".");
    const size_t frac = SEQ(A, dot, digits);
    const size_t e1 = peg_literal(A, "e"), e2 = peg_literal(A, "E");
    const size_t ech = CHOICE(A, e1, e2);
    const size_t sign = peg_optional(A, peg_chars(A, "[+-]", 1, 1));
    const size_t exp = SEQ(A, ech, sign, digits);
    const size_t not_number_continuation = peg_negate(A, peg_chars(A, "[0-9.eE+-]", 1, 1));
    const size_t minus = peg_optional(A, peg_literal(A, "-"));
    const size_t of = peg_optional(A, frac);
    const size_t oe = peg_optional(A, exp);
    return SEQ(A, minus, int_part, of, oe, not_number_continuation);
}
size_t peg_json_number(peg_arena *A) { return peg_rule_fn(A, "json-number", number_body, NULL, 0); }

static size_t json_string_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_literal(A, "\""), b = peg_string_content(A, '"'), c = peg_literal(A, "\"");
    return SEQ(A, a, b, c);
}
size_t peg_json_string(peg_arena *A) { return peg_rule_fn(A, "json-string", json_string_body, NULL, 0); }
static size_t json_bool_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_literal(A, "true"), b = peg_literal(A, "false");
    return CHOICE(A, a, b);
}
size_t peg_json_bool(peg_arena *A) { return peg_rule_fn(A, "json-bool", json_bool_body, NULL, 0); }
static size_t json_null_body(peg_arena *A, void *ud) { (void)ud; return peg_literal(A, "null"); }
size_t peg_json_null(peg_arena *A) { return peg_rule_fn(A, "json-null", json_null_body, NULL, 0); }

static size_t json_object_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t ws = peg_space(A);
    const size_t js = peg_json_string(A);
    const size_t colon = peg_literal(A, ":");
    const size_t jv_ = peg_json(A);
    const size_t member = SEQ(A, js, ws, colon, ws, jv_);
    const size_t comma = peg_literal(A, ",");
    const size_t more = peg_zero_or_more(A, SEQ(A, ws, comma, ws, member));
    const size_t members = SEQ(A, member, more);
    const size_t open = peg_literal(A, "{");
    const size_t close1 = peg_literal(A, "}");
    const size_t close2 = peg_literal(A, "}");
    const size_t full = SEQ(A, members, ws, close2);
    return SEQ(A, open, ws, CHOICE(A, close1, full));
}
size_t peg_json_object(peg_arena *A) { return peg_rule_fn(A, "json-object", json_object_body, NULL, 0); }

static size_t json_array_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t ws = peg_space(A);
    const size_t j1 = peg_json(A);
    const size_t comma = peg_literal(A, ",");
    const size_t j2 = peg_json(A);
    const size_t more = peg_zero_or_more(A, SEQ(A, ws, comma, ws, j2));
    const size_t elements = SEQ(A, j1, more);
    const size_t open = peg_literal(A, "[");
    const size_t close1 = peg_literal(A, "]");
    const size_t close2 = peg_literal(A, "]");
    const size_t full = SEQ(A, elements, ws, close2);
    return SEQ(A, open, ws, CHOICE(A, close1, full));
}
size_t peg_json_array(peg_arena *A) { return peg_rule_fn(A, "json-array", json_array_body, NULL, 0); }

static size_t json_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t o = peg_json_object(A), a = peg_json_array(A), s = peg_json_string(A), n = peg_json_number(A), b = peg_json_bool(A),
                 z = peg_json_null(A);
    return CHOICE(A, o, a, s, n, b, z);
}
size_t peg_json(peg_arena *A) { return peg_rule_fn(A, "json-value", json_body, NULL, 0); }

static size_t python_string_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_double_quoted_string(A), b = peg_single_quoted_string(A);
    return CHOICE(A, a, b);
}
size_t peg_python_string(peg_arena *A) { return peg_rule_fn(A, "python-string", python_string_body, NULL, 0); }
size_t peg_python_number(peg_arena *A) { return peg_json_number(A); }
static size_t python_bool_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t a = peg_literal(A, "True"), b = peg_literal(A, "False");
    return CHOICE(A, a, b);
}
size_t peg_python_bool(peg_arena *A) { return peg_rule_fn(A, "python-bool", python_bool_body, NULL, 0); }
static size_t python_null_body(peg_arena *A, void *ud) { (void)ud; return peg_literal(A, "None"); }
size_t peg_python_null(peg_arena *A) { return peg_rule_fn(A, "python-none", python_null_body, NULL, 0); }

static size_t python_dict_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t ws = peg_space(A);
    const size_t ps = peg_python_string(A);
    const size_t colon = peg_literal(A, ":");
    const size_t pv = peg_python_value(A);
    const size_t member = SEQ(A, ps, ws, colon, ws, pv);
    const size_t comma = peg_literal(A, ",");
    const size_t more = peg_zero_or_more(A, SEQ(A, ws, comma, ws, member));
    const size_t members = SEQ(A, member, more);
    const size_t open = peg_literal(A, "{");
    const size_t close1 = peg_literal(A, "}");
    const size_t close2 = peg_literal(A, "}");
    const size_t full = SEQ(A, members, ws, close2);
    return SEQ(A, open, ws, CHOICE(A, close1, full), ws);
}
size_t peg_python_dict(peg_arena *A) { return peg_rule_fn(A, "python-dict", python_dict_body, NULL, 0); }

static size_t python_array_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t ws = peg_space(A);
    const size_t v1 = peg_python_value(A);
    const size_t comma = peg_literal(A, ",");
    const size_t v2 = peg_python_value(A);
    const size_t more = peg_zero_or_more(A, SEQ(A, comma, ws, v2));
    const size_t elements = SEQ(A, v1, more);
    const size_t open = peg_literal(A, "[");
    const size_t close1 = peg_literal(A, "]");
    const size_t close2 = peg_literal(A, "]");
    const size_t full = SEQ(A, elements, ws, close2);
    return SEQ(A, open, ws, CHOICE(A, close1, full), ws);
}
size_t peg_python_array(peg_arena *A) { return peg_rule_fn(A, "python-array", python_array_body, NULL, 0); }

static size_t python_value_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t d = peg_python_dict(A), a = peg_python_array(A), s = peg_python_string(A), n = peg_python_number(A), b = peg_python_bool(A),
                 z = peg_python_null(A);
    return CHOICE(A, d, a, s, n, b, z);
}
size_t peg_python_value(peg_arena *A) { return peg_rule_fn(A, "python-value", python_value_body, NULL, 0); }

size_t peg_marker(peg_arena *A) {
    const size_t gt = peg_literal(A, ">");
    const size_t u1 = peg_until_str(A, ">");
    const size_t lt = peg_literal(A, "<");
    const size_t s1 = SEQ(A, lt, u1);
    const size_t sharp = SEQ(A, s1, gt);
    const size_t rb = peg_literal(A, "]");
    const size_t u2 = peg_until_str(A, "]");
    const size_t lb = peg_literal(A, "[");
    const size_t s2 = SEQ(A, lb, u2);
    const size_t square = SEQ(A, s2, rb);
    return CHOICE(A, sharp, square);
}

size_t peg_json_member(peg_arena *A, const char *key, size_t p) {
    const size_t ws = peg_space(A);
    const size_t k = peg_literal(A, jfmt(A->a, "\"%s\"", key));
    const size_t colon = peg_literal(A, ":");
    return SEQ(A, k, ws, colon, ws, p);
}

void peg_ctx_init(peg_ctx *ctx, jarena *a, const char *input, size_t len, const int32_t *tokens, size_t n_tokens, int flags) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->a = a, ctx->input = input, ctx->len = len, ctx->tokens = tokens, ctx->n_tokens = n_tokens, ctx->flags = flags;
}

static peg_result R(int type, size_t start, size_t end) { return (peg_result){type, start, end, NULL, 0, NULL, 0}; }
static int lenient(const peg_ctx *c) { return c->flags & PEG_FLAG_LENIENT; }
static int complete(const peg_ctx *c) { return c->flags & PEG_FLAG_COMPLETE; }

static void nodes_append(jarena *a, size_t **v, int *n, const size_t *add, int k) {
    if (!k) return;
    size_t *nv = jarena_alloc(a, sizeof(size_t) * (size_t)(*n + k));
    if (*n) memcpy(nv, *v, sizeof(size_t) * (size_t)*n);
    memcpy(nv + *n, add, sizeof(size_t) * (size_t)k);
    *v = nv, *n += k;
}
static void bad_append(jarena *a, peg_bad **v, int *n, const peg_bad *add, int k) {
    if (!k) return;
    peg_bad *nv = jarena_alloc(a, sizeof(peg_bad) * (size_t)(*n + k));
    if (*n) memcpy(nv, *v, sizeof(peg_bad) * (size_t)*n);
    memcpy(nv + *n, add, sizeof(peg_bad) * (size_t)k);
    *v = nv, *n += k;
}

static size_t ast_add(peg_ctx *c, const char *rule, const char *tag, size_t start, size_t end, size_t *kids, int n_kids, int partial, peg_bad *bad,
                      int n_bad) {
    const size_t id = c->n_ast;
    c->ast = agrow(c->a, c->ast, c->n_ast, &c->cap_ast, c->n_ast + 1, sizeof(peg_ast));
    c->ast[c->n_ast++] = (peg_ast){id, rule, tag, start, end, kids, n_kids, partial, bad, n_bad};
    return id;
}

static peg_result escape_sequence(peg_ctx *c, size_t start, size_t *pos, char delimiter);

static peg_result unicode_escape(peg_ctx *c, size_t start, size_t *pos) {
    ++*pos;
    for (int i = 0; i < 4; ++i) {
        if (*pos >= c->len) {
            if (!lenient(c)) return R(PEG_FAIL, start, start);
            return R(PEG_NEED_MORE, start, *pos);
        }
        if (!is_hex_digit(c->input[*pos])) return R(PEG_FAIL, start, start);
        ++*pos;
    }
    return R(PEG_SUCCESS, start, *pos);
}

static peg_result escape_sequence(peg_ctx *c, size_t start, size_t *pos, char delimiter) {
    const size_t save = *pos;
    ++*pos;
    if (*pos >= c->len) {
        if (!lenient(c)) return R(PEG_FAIL, start, start);
        *pos = save;
        return R(PEG_NEED_MORE, start, *pos);
    }
    const char ch = c->input[*pos];
    if (ch == delimiter || ch == '\\' || ch == '/' || ch == 'b' || ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
        ++*pos;
        return R(PEG_SUCCESS, start, *pos);
    }
    if (ch == 'u') {
        peg_result r = unicode_escape(c, start, pos);
        if (r.type == PEG_NEED_MORE) {
            *pos = save;
            return R(PEG_NEED_MORE, start, *pos);
        }
        return r;
    }
    return R(PEG_FAIL, start, start);
}

static peg_result parse_through(const peg_arena *A, const peg_parser *p, peg_ctx *c, size_t start_pos) {
    peg_result content = peg_parse_at(A, p->content, c, start_pos);
    if (content.type == PEG_FAIL || content.type == PEG_NEED_MORE) return content;
    const size_t pos = content.end;
    for (int b = 0; b < p->n_branches; b++) {
        size_t *nodes = content.nodes;
        int n_nodes = content.n_nodes;
        peg_bad *bad = content.bad;
        int n_bad = content.n_bad;
        size_t end = pos;
        int matched = 1;
        const size_t ids[2] = {p->branches[b].delimiter, p->branches[b].rest};
        for (int k = 0; k < 2; k++) {
            if (ids[k] == PEG_NONE) continue;
            peg_result r = peg_parse_at(A, ids[k], c, end);
            if (r.type == PEG_FAIL) { matched = 0; break; }
            nodes_append(c->a, &nodes, &n_nodes, r.nodes, r.n_nodes);
            bad_append(c->a, &bad, &n_bad, r.bad, r.n_bad);
            end = r.end;
            if (r.type == PEG_NEED_MORE) return (peg_result){PEG_NEED_MORE, start_pos, end, nodes, n_nodes, bad, n_bad};
        }
        if (matched) return (peg_result){PEG_SUCCESS, start_pos, end, nodes, n_nodes, bad, n_bad};
    }
    if (p->optional && pos == c->len)
        return (peg_result){lenient(c) ? PEG_NEED_MORE : PEG_SUCCESS, start_pos, pos, content.nodes, content.n_nodes, content.bad, content.n_bad};
    return R(PEG_FAIL, start_pos, pos);
}

static peg_result exec(const peg_arena *A, const peg_parser *p, peg_ctx *c, size_t start_pos) {
    switch (p->kind) {
        case PEG_EPS: return R(PEG_SUCCESS, start_pos, start_pos);
        case PEG_START: return R(start_pos == 0 ? PEG_SUCCESS : PEG_FAIL, start_pos, start_pos);
        case PEG_END: return R(start_pos >= c->len ? PEG_SUCCESS : PEG_FAIL, start_pos, start_pos);
        case PEG_LITERAL: {
            size_t pos = start_pos;
            for (size_t i = 0; i < p->str_len; ++i) {
                if (pos >= c->len) {
                    if (!lenient(c)) return R(PEG_FAIL, start_pos, start_pos);
                    return R(PEG_NEED_MORE, start_pos, pos);
                }
                if (c->input[pos] != p->str[i]) return R(PEG_FAIL, start_pos, start_pos);
                ++pos;
            }
            return R(PEG_SUCCESS, start_pos, pos);
        }
        case PEG_TOKEN:
        case PEG_TOKEN_NOT: {
            if (start_pos >= c->len) {
                if (!lenient(c)) return R(PEG_FAIL, start_pos, start_pos);
                return R(PEG_NEED_MORE, start_pos, start_pos);
            }
            if (p->kind == PEG_TOKEN) {
                if (start_pos >= c->n_tokens || c->tokens[start_pos] != p->token) return R(PEG_FAIL, start_pos, start_pos);
            } else {
                if (start_pos >= c->n_tokens || c->tokens[start_pos] < 0) return R(PEG_FAIL, start_pos, start_pos);
                for (int i = 0; i < p->n_tokens; i++)
                    if (c->tokens[start_pos] == p->tokens[i]) return R(PEG_FAIL, start_pos, start_pos);
            }
            size_t pos = start_pos + 1;
            while (pos < c->len && c->tokens[pos] < 0) ++pos;
            return R(PEG_SUCCESS, start_pos, pos);
        }
        case PEG_SEQ: {
            c->depth++;
            size_t pos = start_pos, *nodes = NULL;
            int n_nodes = 0, n_bad = 0;
            peg_bad *bad = NULL;
            for (int i = 0; i < p->n_kids; i++) {
                peg_result r = peg_parse_at(A, p->kids[i], c, pos);
                if (r.type == PEG_FAIL) { c->depth--; return R(PEG_FAIL, start_pos, r.end); }
                nodes_append(c->a, &nodes, &n_nodes, r.nodes, r.n_nodes);
                bad_append(c->a, &bad, &n_bad, r.bad, r.n_bad);
                if (r.type == PEG_NEED_MORE) { c->depth--; return (peg_result){PEG_NEED_MORE, start_pos, r.end, nodes, n_nodes, bad, n_bad}; }
                pos = r.end;
            }
            c->depth--;
            return (peg_result){PEG_SUCCESS, start_pos, pos, nodes, n_nodes, bad, n_bad};
        }
        case PEG_CHOICE: {
            c->depth++;
            for (int i = 0; i < p->n_kids; i++) {
                peg_result r = peg_parse_at(A, p->kids[i], c, start_pos);
                if (r.type != PEG_FAIL) { c->depth--; return r; }
            }
            c->depth--;
            return R(PEG_FAIL, start_pos, start_pos);
        }
        case PEG_REPEAT: {
            c->depth++;
            size_t pos = start_pos, *nodes = NULL;
            int count = 0, n_nodes = 0, n_bad = 0;
            peg_bad *bad = NULL;
            while (p->max == -1 || count < p->max) {
                if (pos >= c->len) break;
                peg_result r = peg_parse_at(A, p->child, c, pos);
                if (r.type == PEG_SUCCESS) {
                    if (r.end == pos) break;
                    nodes_append(c->a, &nodes, &n_nodes, r.nodes, r.n_nodes);
                    bad_append(c->a, &bad, &n_bad, r.bad, r.n_bad);
                    pos = r.end;
                    count++;
                    continue;
                }
                if (r.type == PEG_NEED_MORE) {
                    nodes_append(c->a, &nodes, &n_nodes, r.nodes, r.n_nodes);
                    bad_append(c->a, &bad, &n_bad, r.bad, r.n_bad);
                    c->depth--;
                    return (peg_result){PEG_NEED_MORE, start_pos, r.end, nodes, n_nodes, bad, n_bad};
                }
                break;
            }
            if (p->min > 0 && count < p->min) {
                c->depth--;
                if (pos >= c->len && lenient(c)) return (peg_result){PEG_NEED_MORE, start_pos, pos, nodes, n_nodes, bad, n_bad};
                return R(PEG_FAIL, start_pos, pos);
            }
            c->depth--;
            return (peg_result){PEG_SUCCESS, start_pos, pos, nodes, n_nodes, bad, n_bad};
        }
        case PEG_AND: {
            peg_result r = peg_parse_at(A, p->child, c, start_pos);
            return R(r.type, start_pos, start_pos);
        }
        case PEG_NOT: {
            peg_result r = peg_parse_at(A, p->child, c, start_pos);
            if (r.type == PEG_SUCCESS) return R(PEG_FAIL, start_pos, start_pos);
            if (r.type == PEG_NEED_MORE) return R(PEG_NEED_MORE, start_pos, start_pos);
            return R(PEG_SUCCESS, start_pos, start_pos);
        }
        case PEG_ANY: {
            const utf8_parse_result r = common_parse_utf8_codepoint(c->input, c->len, start_pos);
            if (r.status == UTF8_INCOMPLETE) {
                if (!lenient(c)) return R(PEG_FAIL, start_pos, start_pos);
                return R(PEG_NEED_MORE, start_pos, start_pos);
            }
            if (r.status == UTF8_INVALID) return R(PEG_FAIL, start_pos, start_pos);
            return R(PEG_SUCCESS, start_pos, start_pos + r.bytes_consumed);
        }
        case PEG_SPACE: {
            size_t pos = start_pos;
            while (pos < c->len && isspace((unsigned char)c->input[pos])) ++pos;
            return R(PEG_SUCCESS, start_pos, pos);
        }
        case PEG_CHARS: {
            size_t pos = start_pos;
            int count = 0;
            while (p->max == -1 || count < p->max) {
                const utf8_parse_result r = common_parse_utf8_codepoint(c->input, c->len, pos);
                if (r.status == UTF8_INCOMPLETE) {
                    if (count >= p->min) return R(PEG_SUCCESS, start_pos, pos);
                    if (!lenient(c)) return R(PEG_FAIL, start_pos, start_pos);
                    return R(PEG_NEED_MORE, start_pos, pos);
                }
                if (r.status == UTF8_INVALID) {
                    if (count >= p->min) return R(PEG_SUCCESS, start_pos, pos);
                    return R(PEG_FAIL, start_pos, start_pos);
                }
                int matches = 0;
                for (int k = 0; k < p->n_ranges && !matches; k++) matches = r.codepoint >= p->ranges[k].start && r.codepoint <= p->ranges[k].end;
                if (p->negated) matches = !matches;
                if (!matches) break;
                pos += r.bytes_consumed;
                ++count;
            }
            if (count < p->min) {
                if (pos >= c->len && lenient(c)) return R(PEG_NEED_MORE, start_pos, pos);
                return R(PEG_FAIL, start_pos, pos);
            }
            return R(PEG_SUCCESS, start_pos, pos);
        }
        case PEG_STRING: {
            size_t pos = start_pos;
            while (pos < c->len) {
                const char ch = c->input[pos];
                if (ch == p->delimiter) return R(PEG_SUCCESS, start_pos, pos);
                if (ch == '\\') {
                    peg_result r = escape_sequence(c, start_pos, &pos, p->delimiter);
                    if (r.type != PEG_SUCCESS) return r;
                } else {
                    const utf8_parse_result u = common_parse_utf8_codepoint(c->input, c->len, pos);
                    if (u.status == UTF8_INCOMPLETE) {
                        if (!lenient(c)) return R(PEG_FAIL, start_pos, start_pos);
                        return R(PEG_NEED_MORE, start_pos, pos);
                    }
                    if (u.status == UTF8_INVALID) return R(PEG_FAIL, start_pos, start_pos);
                    pos += u.bytes_consumed;
                }
            }
            if (!lenient(c)) return R(PEG_FAIL, start_pos, pos);
            return R(PEG_NEED_MORE, start_pos, pos);
        }
        case PEG_UNTIL: {
            if (p->include) return parse_through(A, p, c, start_pos);
            size_t pos = start_pos, last_valid = start_pos;
            peg_bad *bad = NULL;
            int n_bad = 0;
            while (pos < c->len) {
                const trie_step st = trie_next(&p->matcher, c->input, c->len, c->tokens, c->n_tokens, pos);
                if (st.status == UTF8_INCOMPLETE && lenient(c)) return (peg_result){PEG_NEED_MORE, start_pos, last_valid, NULL, 0, bad, n_bad};
                if (st.status != UTF8_SUCCESS) {
                    const peg_bad b = {pos, st.bytes_consumed};
                    bad_append(c->a, &bad, &n_bad, &b, 1);
                    pos += st.bytes_consumed;
                    last_valid = pos;
                    continue;
                }
                const int m = trie_check_at(&p->matcher, c->input, c->len, c->tokens, c->n_tokens, pos);
                if (m == TRIE_COMPLETE_MATCH) return (peg_result){PEG_SUCCESS, start_pos, pos, NULL, 0, bad, n_bad};
                if (m == TRIE_PARTIAL_MATCH && !complete(c)) return (peg_result){PEG_SUCCESS, start_pos, pos, NULL, 0, bad, n_bad};
                pos += st.bytes_consumed;
                last_valid = pos;
            }
            if (last_valid == c->len && lenient(c)) return (peg_result){PEG_NEED_MORE, start_pos, last_valid, NULL, 0, bad, n_bad};
            return (peg_result){PEG_SUCCESS, start_pos, last_valid, NULL, 0, bad, n_bad};
        }
        case PEG_SCHEMA: case PEG_GBNF: return peg_parse_at(A, p->child, c, start_pos);
        case PEG_RULE: {
            if (c->rule_depth[p->child] >= RULE_RECURSIVE_LIMIT) {
                snprintf(c->err, sizeof(c->err), "input is nested more than %d levels deep", RULE_RECURSIVE_LIMIT);
                longjmp(*c->fail, 1);
            }
            c->rule_depth[p->child]++;
            peg_result r = peg_parse_at(A, p->child, c, start_pos);
            c->rule_depth[p->child]--;
            if (r.type != PEG_FAIL) {
                const size_t node = ast_add(c, p->str, "", r.start, r.end, r.nodes, r.n_nodes, r.type == PEG_NEED_MORE, r.bad, r.n_bad);
                size_t *one = jarena_alloc(c->a, sizeof(size_t));
                one[0] = node;
                return (peg_result){r.type, r.start, r.end, one, 1, r.bad, r.n_bad};
            }
            return r;
        }
        case PEG_TAG: {
            peg_result r = peg_parse_at(A, p->child, c, start_pos);
            if (r.type != PEG_FAIL) {
                const size_t node = ast_add(c, "", p->str, r.start, r.end, r.nodes, r.n_nodes, r.type == PEG_NEED_MORE, r.bad, r.n_bad);
                size_t *one = jarena_alloc(c->a, sizeof(size_t));
                one[0] = node;
                return (peg_result){r.type, r.start, r.end, one, 1, r.bad, r.n_bad};
            }
            return r;
        }
        case PEG_REF: {
            const size_t id = peg_get_rule(A, p->str);
            if (id == PEG_NONE) { snprintf(c->err, sizeof(c->err), "Rule not found: %s", p->str); longjmp(*c->fail, 1); }
            return peg_parse_at(A, id, c, start_pos);
        }
        case PEG_ATOMIC: {
            peg_result r = peg_parse_at(A, p->child, c, start_pos);
            if (r.type == PEG_NEED_MORE) r.nodes = NULL, r.n_nodes = 0;
            return r;
        }
    }
    return R(PEG_FAIL, start_pos, start_pos);
}

peg_result peg_parse_at(const peg_arena *A, size_t id, peg_ctx *ctx, size_t start) { return exec(A, &A->p[id], ctx, start); }

peg_result peg_parse(const peg_arena *A, peg_ctx *ctx, size_t start) {
    jmp_buf here;
    ctx->fail = &here;
    ctx->rule_depth = jarena_alloc(ctx->a, sizeof(int) * (A->n ? A->n : 1));
    if (A->root == PEG_NONE) { snprintf(ctx->err, sizeof(ctx->err), "No root parser set"); return R(PEG_FAIL, start, start); }
    if (setjmp(here)) return R(PEG_FAIL, start, start);
    return peg_parse_at(A, A->root, ctx, start);
}

void peg_visit(const peg_ctx *ctx, const peg_result *r, void (*fn)(const peg_ctx *, const peg_ast *, void *), void *ud) {
    size_t *stack = NULL, n = 0, cap = 0;
    for (int k = 0; k < r->n_nodes; k++) {
        n = 0;
        stack = agrow(ctx->a, stack, n, &cap, 1, sizeof(size_t));
        stack[n++] = r->nodes[k];
        while (n) {
            const size_t cur = stack[--n];
            if (cur == PEG_NONE) continue;
            const peg_ast *node = &ctx->ast[cur];
            fn(ctx, node, ud);
            stack = agrow(ctx->a, stack, n, &cap, n + (size_t)node->n_kids, sizeof(size_t));
            for (int i = node->n_kids - 1; i >= 0; i--) stack[n++] = node->kids[i];
        }
    }
}

char *peg_sanitized_text(const peg_ctx *ctx, const peg_ast *n, size_t *len) {
    const size_t s = n->start < ctx->len ? n->start : ctx->len, e = n->start < ctx->len ? n->end : ctx->len;
    if (!n->n_bad) {
        *len = e - s;
        return jarena_strndup(ctx->a, ctx->input + s, e - s);
    }
    size_t cap = (e - s) + 3 * (size_t)n->n_bad + 1, k = 0, seg = n->start;
    char *out = jarena_alloc(ctx->a, cap);
    for (int i = 0; i < n->n_bad; i++) {
        memcpy(out + k, ctx->input + seg, n->bad[i].pos - seg), k += n->bad[i].pos - seg;
        memcpy(out + k, "\xEF\xBF\xBD", 3), k += 3;
        seg = n->bad[i].pos + n->bad[i].len;
    }
    memcpy(out + k, ctx->input + seg, n->end - seg), k += n->end - seg;
    out[k] = 0;
    *len = k;
    return out;
}

typedef struct { size_t *v; size_t n, cap; } vis_t;
static int vis_has(vis_t *v, size_t id) {
    for (size_t i = 0; i < v->n; i++)
        if (v->v[i] == id) return 1;
    return 0;
}

static char *dump_impl(const peg_arena *A, size_t id, vis_t *visited) {
    jarena *a = A->a;
    if (vis_has(visited, id)) return "[cycle]";
    APUSH(a, visited->v, visited->n, visited->cap, id);
    const peg_parser *p = &A->p[id];
    switch (p->kind) {
        case PEG_EPS: return "Epsilon";
        case PEG_START: return "Start";
        case PEG_END: return "End";
        case PEG_LITERAL: return jfmt(a, "Literal(%.*s)", (int)p->str_len, p->str);
        case PEG_TOKEN: return jfmt(a, "Token(%s, %d)", p->str, p->token);
        case PEG_TOKEN_NOT: {
            char *s = "";
            for (int i = 0; i < p->n_tokens; i++) s = jfmt(a, "%s%s%d", s, i ? ", " : "", p->tokens[i]);
            return jfmt(a, "TokenNot(%s)", s);
        }
        case PEG_SEQ: case PEG_CHOICE: {
            char *s = "";
            for (int i = 0; i < p->n_kids; i++) s = jfmt(a, "%s%s%s", s, i ? ", " : "", dump_impl(A, p->kids[i], visited));
            return jfmt(a, "%s(%s)", p->kind == PEG_SEQ ? "Sequence" : "Choice", s);
        }
        case PEG_REPEAT:
            if (p->max == -1) return jfmt(a, "Repetition(%s, %d, unbounded)", dump_impl(A, p->child, visited), p->min);
            return jfmt(a, "Repetition(%s, %d, %d)", dump_impl(A, p->child, visited), p->min, p->max);
        case PEG_AND: return jfmt(a, "And(%s)", dump_impl(A, p->child, visited));
        case PEG_NOT: return jfmt(a, "Not(%s)", dump_impl(A, p->child, visited));
        case PEG_ATOMIC: return jfmt(a, "Atomic(%s)", dump_impl(A, p->child, visited));
        case PEG_GBNF: return jfmt(a, "Gbnf(%s, %s)", p->str, dump_impl(A, p->child, visited));
        case PEG_ANY: return "Any";
        case PEG_SPACE: return "Space";
        case PEG_CHARS:
            if (p->max == -1) return jfmt(a, "CharRepeat(%s, %d, unbounded)", p->str, p->min);
            return jfmt(a, "CharRepeat(%s, %d, %d)", p->str, p->min, p->max);
        case PEG_STRING: return jfmt(a, "String(%c)", p->delimiter);
        case PEG_UNTIL: {
            char *s = "";
            for (int b = 0; b < p->n_branches; b++) {
                char *t = dump_impl(A, p->branches[b].delimiter, visited);
                if (p->branches[b].rest != PEG_NONE) t = jfmt(a, "%s %s", t, dump_impl(A, p->branches[b].rest, visited));
                s = jfmt(a, "%s%s%s", s, b ? " | " : "", t);
            }
            if (p->include) return jfmt(a, "Until(%s, %s%s)", dump_impl(A, p->content, visited), s, p->optional ? ", optional" : "");
            return jfmt(a, "Until(%s)", s);
        }
        case PEG_SCHEMA: return jfmt(a, "Schema(%s, %s)", dump_impl(A, p->child, visited), p->node ? sch_kind_name(p->node->kind) : "null");
        case PEG_RULE: return jfmt(a, "Rule(%s, %s)", p->str, dump_impl(A, p->child, visited));
        case PEG_REF: return jfmt(a, "Ref(%s)", p->str);
        case PEG_TAG: return jfmt(a, "Tag(%s, %s)", p->str, dump_impl(A, p->child, visited));
    }
    return "Unknown";
}

char *peg_dump(const peg_arena *A, size_t id) {
    vis_t v = {0};
    return dump_impl(A, id, &v);
}

static char *escape_char_class(jarena *a, uint32_t c) {
    if (c == '-' || c == ']' || c == '[' || c == '\\') return jfmt(a, "\\%c", (char)c);
    if (c == '\n') return "\\n";
    if (c == '\t') return "\\t";
    if (c == '\r') return "\\r";
    if (c >= 0x20 && c <= 0x7E) return jfmt(a, "%c", (char)c);
    if (c <= 0xFF) return jfmt(a, "\\x%02X", c);
    if (c <= 0xFFFF) return jfmt(a, "\\u%04X", c);
    return jfmt(a, "\\U%08X", c);
}

typedef struct { uint32_t *v; size_t n, cap; } u32v;
static void u32_add(jarena *a, u32v *v, uint32_t x) { APUSH(a, v->v, v->n, v->cap, x); }

static char *char_class(jarena *a, const u32v *chars, int negate) {
    char *s = negate ? "[^" : "[";
    for (size_t i = 0; i < chars->n; i++) s = jfmt(a, "%s%s", s, escape_char_class(a, chars->v[i]));
    return jfmt(a, "%s]", s);
}

static char *token_set(jarena *a, const u32v *tokens, int negate) {
    char *s = negate ? "!<[" : "<[";
    for (size_t i = 0; i < tokens->n;) {
        size_t j = i;
        while (j + 1 < tokens->n && tokens->v[j + 1] == tokens->v[j] + 1) j++;
        s = jfmt(a, "%s%s%u", s, i == 0 ? "" : ",", tokens->v[i]);
        if (j > i) s = jfmt(a, "%s-%u", s, tokens->v[j]);
        i = j + 1;
    }
    return jfmt(a, "%s]>", s);
}

typedef struct { u32v chars, tokens; } ac_syms;
static void ac_add(jarena *a, ac_syms *s, trie_sym sym) { u32_add(a, sym.kind == TRIE_TOKEN ? &s->tokens : &s->chars, sym.value); }
static int ac_alts(jarena *a, const ac_syms *s, const char *next, char **out) {
    int n = 0;
    const char *tail = next && *next ? jfmt(a, " %s", next) : "";
    if (s->chars.n) out[n++] = jfmt(a, "%s%s", char_class(a, &s->chars, 0), tail);
    if (s->tokens.n) out[n++] = jfmt(a, "%s%s", token_set(a, &s->tokens, 0), tail);
    return n;
}

typedef struct { size_t state; ac_syms syms; } bucket;
typedef struct { bucket *v; size_t n, cap; } buckets_t;
static ac_syms *bucket_at(jarena *a, buckets_t *b, size_t state) {
    size_t lo = 0, hi = b->n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (b->v[mid].state == state) return &b->v[mid].syms;
        if (b->v[mid].state < state) lo = mid + 1;
        else hi = mid;
    }
    b->v = agrow(a, b->v, b->n, &b->cap, b->n + 1, sizeof(bucket));
    memmove(b->v + lo + 1, b->v + lo, sizeof(bucket) * (b->n - lo));
    memset(&b->v[lo], 0, sizeof(bucket));
    b->v[lo].state = state;
    b->n++;
    return &b->v[lo].syms;
}

typedef struct strv { char **v; size_t n, cap; } strv;
static void strv_add(jarena *a, strv *s, char *x) { APUSH(a, s->v, s->n, s->cap, x); }
static char *strv_join(jarena *a, const strv *s, const char *sep) {
    char *r = "";
    for (size_t i = 0; i < s->n; i++) r = jfmt(a, "%s%s%s", r, i ? sep : "", s->v[i]);
    return r;
}

typedef struct {
    const ag_aho_corasick *ac;
    const strv *rests;
    int optional;
    int excluding;
} ac_mode;

static char *state_name(jarena *a, const char *prefix, size_t s) {
    if (s == 0) return (char *)prefix;
    char num[32];
    snprintf(num, sizeof(num), "%s%zu", s < 10 ? "0" : "", s);
    return jfmt(a, "%s-%s", prefix, num);
}

static void rests_at(jarena *a, const ac_mode *m, size_t s, strv *alts, int *terminal) {
    *terminal = 0;
    for (; s != 0; s = m->ac->fail[s]) {
        const int32_t pattern = m->ac->t.nodes[s].pattern;
        if (pattern < 0) continue;
        const char *r = m->rests->v[pattern];
        if (!*r) {
            *terminal = 1;
        } else {
            int have = 0;
            for (size_t k = 0; k < alts->n && !have; k++) have = !strcmp(alts->v[k], r);
            if (!have) strv_add(a, alts, (char *)r);
        }
    }
}

static char *ac_grammar(jsg *c, jarena *a, const char *prefix, const ag_trie *trie, const u32v *opaque, const strv *rests, int optional, int excluding) {
    ag_aho_corasick ac;
    aho_build(&ac, trie);
    ac_mode m = {&ac, rests, optional, excluding};
    int token_only = 1;
    for (size_t i = 0; i < ac.n_alphabet; i++) token_only = token_only && ac.alphabet[i].kind == TRIE_TOKEN;
    for (size_t q = 0; q < ac.t.n; q++) {
        if (ac.match[q] >= 0) continue;
        buckets_t buckets = {0}, completing_to = {0};
        ac_syms completing = {0}, specific = {0};
        for (size_t i = 0; i < ac.n_alphabet; i++) {
            const trie_sym sym = ac.alphabet[i];
            const size_t d = aho_next(&ac, q, sym);
            if (ac.match[d] >= 0) {
                ac_add(a, &completing, sym);
                ac_add(a, bucket_at(a, &completing_to, d), sym);
                ac_add(a, &specific, sym);
            } else if (d != 0) {
                ac_add(a, bucket_at(a, &buckets, d), sym);
                ac_add(a, &specific, sym);
            }
        }
        char *fallback;
        if (token_only) {
            fallback = token_set(a, &specific.tokens, 1);
        } else {
            fallback = specific.chars.n == 0 ? "." : char_class(a, &specific.chars, 1);
            u32v others = {0};
            for (size_t k = 0; k < opaque->n; k++) {
                int in = 0;
                for (size_t j = 0; j < specific.tokens.n && !in; j++) in = specific.tokens.v[j] == opaque->v[k];
                if (!in) u32_add(a, &others, opaque->v[k]);
            }
            if (others.n) fallback = jfmt(a, "(%s | %s)", fallback, token_set(a, &others, 0));
        }
        fallback = jfmt(a, "%s %s", fallback, state_name(a, prefix, 0));
        char *rhs;
        char *alts_buf[2];
        if (m.excluding) {
            rhs = "|";
            for (size_t k = 0; k < buckets.n; k++) {
                const int na = ac_alts(a, &buckets.v[k].syms, state_name(a, prefix, buckets.v[k].state), alts_buf);
                for (int j = 0; j < na; j++) rhs = jfmt(a, "%s %s |", rhs, alts_buf[j]);
            }
            rhs = jfmt(a, "%s %s", rhs, fallback);
        } else {
            strv alts = {0};
            ac_syms terminating = {0};
            for (size_t k = 0; k < completing_to.n; k++) {
                strv rest = {0};
                int terminal;
                rests_at(a, &m, completing_to.v[k].state, &rest, &terminal);
                if (rest.n) {
                    const char *next = rest.n == 1 ? rest.v[0] : jfmt(a, "(%s)", strv_join(a, &rest, " | "));
                    const int na = ac_alts(a, &completing_to.v[k].syms, next, alts_buf);
                    for (int j = 0; j < na; j++) strv_add(a, &alts, alts_buf[j]);
                }
                if (terminal) {
                    for (size_t j = 0; j < completing_to.v[k].syms.chars.n; j++) u32_add(a, &terminating.chars, completing_to.v[k].syms.chars.v[j]);
                    for (size_t j = 0; j < completing_to.v[k].syms.tokens.n; j++) u32_add(a, &terminating.tokens, completing_to.v[k].syms.tokens.v[j]);
                }
            }
            int na = ac_alts(a, &terminating, "", alts_buf);
            for (int j = 0; j < na; j++) strv_add(a, &alts, alts_buf[j]);
            for (size_t k = 0; k < buckets.n; k++) {
                na = ac_alts(a, &buckets.v[k].syms, state_name(a, prefix, buckets.v[k].state), alts_buf);
                for (int j = 0; j < na; j++) strv_add(a, &alts, alts_buf[j]);
            }
            strv_add(a, &alts, fallback);
            rhs = jfmt(a, "%s%s", optional ? "| " : "", strv_join(a, &alts, " | "));
        }
        jsg_add_rule(c, state_name(a, prefix, q), rhs);
    }
    aho_free(&ac);
    return (char *)prefix;
}

typedef struct {
    strv rules;
    u32v tokens;
} reachable_t;
static void rset_add(jarena *a, strv *s, const char *x) {
    size_t lo = 0, hi = s->n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const int k = strcmp(s->v[mid], x);
        if (k == 0) return;
        if (k < 0) lo = mid + 1;
        else hi = mid;
    }
    s->v = agrow(a, s->v, s->n, &s->cap, s->n + 1, sizeof(char *));
    memmove(s->v + lo + 1, s->v + lo, sizeof(char *) * (s->n - lo));
    s->v[lo] = (char *)x;
    s->n++;
}
static int rset_has(const strv *s, const char *x) {
    size_t lo = 0, hi = s->n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const int k = strcmp(s->v[mid], x);
        if (k == 0) return 1;
        if (k < 0) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}
static void tset_add(jarena *a, u32v *s, uint32_t x) {
    size_t lo = 0, hi = s->n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (s->v[mid] == x) return;
        if (s->v[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    s->v = agrow(a, s->v, s->n, &s->cap, s->n + 1, sizeof(uint32_t));
    memmove(s->v + lo + 1, s->v + lo, sizeof(uint32_t) * (s->n - lo));
    s->v[lo] = x;
    s->n++;
}

static void collect_reachable(const peg_arena *A, size_t id, reachable_t *r, strv *visited) {
    const peg_parser *p = &A->p[id];
    switch (p->kind) {
        case PEG_TOKEN: tset_add(A->a, &r->tokens, (uint32_t)p->token); break;
        case PEG_TOKEN_NOT: for (int i = 0; i < p->n_tokens; i++) tset_add(A->a, &r->tokens, (uint32_t)p->tokens[i]); break;
        case PEG_UNTIL:
            if (p->content != PEG_NONE) collect_reachable(A, p->content, r, visited);
            for (int b = 0; b < p->n_branches; b++) {
                collect_reachable(A, p->branches[b].delimiter, r, visited);
                if (p->branches[b].rest != PEG_NONE) collect_reachable(A, p->branches[b].rest, r, visited);
            }
            break;
        case PEG_SEQ: case PEG_CHOICE: for (int i = 0; i < p->n_kids; i++) collect_reachable(A, p->kids[i], r, visited); break;
        case PEG_REPEAT: case PEG_AND: case PEG_NOT: case PEG_TAG: case PEG_ATOMIC: case PEG_GBNF: case PEG_SCHEMA:
            collect_reachable(A, p->child, r, visited);
            break;
        case PEG_RULE:
            if (!rset_has(visited, p->str)) {
                rset_add(A->a, visited, p->str);
                rset_add(A->a, &r->rules, p->str);
                collect_reachable(A, p->child, r, visited);
            }
            break;
        case PEG_REF: {
            const size_t rid = peg_get_rule(A, p->str);
            if (rid != PEG_NONE) collect_reachable(A, rid, r, visited);
            break;
        }
        default: break;
    }
}

typedef struct {
    const peg_arena *A;
    jsg *c;
    reachable_t *reachable;
    char *why;
    size_t why_len;
    int failed;
} gctx;

static int schema_delegates(const peg_parser *p) { return !p->node || (p->raw && sch_may_be_string(p->node)); }

static const peg_parser *effective(const peg_arena *A, size_t id) {
    for (;;) {
        const peg_parser *p = &A->p[id];
        if (p->kind == PEG_TAG || p->kind == PEG_ATOMIC) id = p->child;
        else if (p->kind == PEG_SCHEMA && schema_delegates(p)) id = p->child;
        else return p;
    }
}

static char *repeat_suffix(jarena *a, const char *inner, int min, int max) {
    if (min == 0 && max == 1) return jfmt(a, "%s?", inner);
    if (min == 0 && max == -1) return jfmt(a, "%s*", inner);
    if (min == 1 && max == -1) return jfmt(a, "%s+", inner);
    if (max == -1) return jfmt(a, "%s{%d,}", inner, min);
    if (min == max) return min == 1 ? jfmt(a, "%s", inner) : jfmt(a, "%s{%d}", inner, min);
    return jfmt(a, "%s{%d,%d}", inner, min, max);
}

static char *to_gbnf(gctx *g, size_t id) {
    const peg_arena *A = g->A;
    jarena *a = A->a;
    const peg_parser *p = &A->p[id];
    switch (p->kind) {
        case PEG_EPS: case PEG_START: case PEG_END: return "";
        case PEG_LITERAL: return gbnf_format_literal(a, p->str, p->str_len);
        case PEG_TOKEN: return jfmt(a, "<[%d]>", p->token);
        case PEG_TOKEN_NOT: {
            u32v t = {0};
            for (int i = 0; i < p->n_tokens; i++) u32_add(a, &t, (uint32_t)p->tokens[i]);
            return token_set(a, &t, 1);
        }
        case PEG_SEQ: {
            char *s = "";
            for (int i = 0; i < p->n_kids; i++) {
                char *cg = to_gbnf(g, p->kids[i]);
                if (!*cg) continue;
                if (*s) s = jfmt(a, "%s ", s);
                const int k = effective(A, p->kids[i])->kind;
                s = (k == PEG_CHOICE || k == PEG_SEQ) ? jfmt(a, "%s(%s)", s, cg) : jfmt(a, "%s%s", s, cg);
            }
            return s;
        }
        case PEG_CHOICE: {
            char *s = "";
            for (int i = 0; i < p->n_kids; i++) {
                if (*s) s = jfmt(a, "%s | ", s);
                char *cg = to_gbnf(g, p->kids[i]);
                s = effective(A, p->kids[i])->kind == PEG_CHOICE ? jfmt(a, "%s(%s)", s, cg) : jfmt(a, "%s%s", s, cg);
            }
            return s;
        }
        case PEG_REPEAT: {
            char *cg = to_gbnf(g, p->child);
            const int k = effective(A, p->child)->kind;
            if (k == PEG_CHOICE || k == PEG_SEQ) cg = jfmt(a, "(%s)", cg);
            return repeat_suffix(a, cg, p->min, p->max);
        }
        case PEG_AND: case PEG_NOT: return "";
        case PEG_ANY: return ".";
        case PEG_SPACE: return "space";
        case PEG_CHARS: return repeat_suffix(a, p->str, p->min, p->max);
        case PEG_STRING: return jfmt(a, "( [^%c\\\\] | \"\\\\\" ( [%c\\\\/ bfnrt] | \"u\" [0-9a-fA-F]{4} ) )*", p->delimiter, p->delimiter);
        case PEG_UNTIL: {
            const char *prefix = jfmt(a, "until-%zu", id);
            if (!p->include) {
                if (p->n_branches == 0) return ".*";
                return ac_grammar(g->c, a, prefix, &p->matcher, &g->reachable->tokens, NULL, 0, 1);
            }
            strv rests = {0};
            for (int b = 0; b < p->n_branches; b++) {
                if (p->branches[b].rest == PEG_NONE) { strv_add(a, &rests, ""); continue; }
                char *body = to_gbnf(g, p->branches[b].rest);
                strv_add(a, &rests, (char *)jsg_add_rule(g->c, jfmt(a, "%s-rest-%d", prefix, b), body));
            }
            return ac_grammar(g->c, a, prefix, &p->matcher, &g->reachable->tokens, &rests, p->optional, 0);
        }
        case PEG_SCHEMA: {
            if (schema_delegates(p)) return to_gbnf(g, p->child);
            const char *r = jsg_add_schema(g->c, p->str, p->node);
            if (!r) { g->failed = 1; return ""; }
            return (char *)r;
        }
        case PEG_RULE: case PEG_REF: return (char *)p->str;
        case PEG_TAG: case PEG_ATOMIC: return to_gbnf(g, p->child);
        case PEG_GBNF: return (char *)p->str;
    }
    return "";
}

static int trig_cmp(const void *x, const void *y) { return strcmp((*(const peg_parser *const *)x)->str, (*(const peg_parser *const *)y)->str); }

int peg_build_grammar(const peg_arena *A, jsg *c, int lazy, char *why, size_t why_len) {
    jarena *a = A->a;
    reachable_t reachable = {{0}, {0}};
    gctx g = {A, c, &reachable, why, why_len, 0};
    const peg_parser **trig = NULL;
    size_t n_trig = 0, cap_trig = 0;
    for (size_t i = 0; i < A->n_rules; i++) {
        const peg_parser *r = &A->p[A->rule_id[i]];
        if (r->kind == PEG_RULE && r->trigger) APUSH(a, trig, n_trig, cap_trig, r);
    }
    if (n_trig) qsort(trig, n_trig, sizeof(*trig), trig_cmp);
    int scans = 0;
    for (size_t i = 0; i < n_trig; i++) scans = scans || trig[i]->rstart != PEG_NONE;
    if (scans)
        for (size_t i = 0; i < n_trig; i++)
            if (trig[i]->rstart == PEG_NONE) { snprintf(why, why_len, "trigger rule without a start in a scanning grammar: %s", trig[i]->str); return -1; }
    strv visited = {0};
    if (lazy && scans) {
        for (size_t i = 0; i < n_trig; i++) {
            collect_reachable(A, trig[i]->rstart, &reachable, &visited);
            collect_reachable(A, trig[i]->rrest, &reachable, &visited);
        }
    } else if (lazy) {
        for (size_t i = 0; i < n_trig; i++) collect_reachable(A, peg_get_rule(A, trig[i]->str), &reachable, &visited);
    } else {
        collect_reachable(A, A->root, &reachable, &visited);
    }
    for (size_t i = 0; i < A->n_rules; i++) {
        if (!rset_has(&reachable.rules, A->rule_name[i])) continue;
        const peg_parser *r = &A->p[A->rule_id[i]];
        if (r->kind == PEG_RULE) jsg_add_rule(c, r->str, to_gbnf(&g, r->child));
    }
    if (lazy && scans) {
        ag_trie starts;
        trie_init(&starts);
        strv rests = {0};
        for (size_t i = 0; i < n_trig; i++) {
            const int32_t value = (int32_t)rests.n;
            strv_add(a, &rests, (char *)jsg_add_rule(c, jfmt(a, "%s-rest", trig[i]->str), to_gbnf(&g, trig[i]->rrest)));
            peg_arena *mA = (peg_arena *)A;
            const nset ends = insert_delimiter(mA, &starts, trig[i]->rstart, root_set(a));
            for (size_t k = 0; k < ends.n; k++) {
                const int32_t owner = trie_mark(&starts, ends.v[k], value);
                if (owner != value) {
                    snprintf(why, why_len, "trigger rules %s and %s must not share a start", trig[owner]->str, trig[i]->str);
                    trie_free(&starts);
                    return -1;
                }
            }
        }
        jsg_add_rule(c, "root", ac_grammar(c, a, "trigger", &starts, &reachable.tokens, &rests, 1, 0));
        trie_free(&starts);
    } else if (lazy) {
        strv names = {0};
        for (size_t i = 0; i < n_trig; i++) strv_add(a, &names, (char *)trig[i]->str);
        jsg_add_rule(c, "root", strv_join(a, &names, " | "));
    } else if (A->root != PEG_NONE) {
        jsg_add_rule(c, "root", to_gbnf(&g, A->root));
    }
    if (g.failed || A->failed) {
        snprintf(why, why_len, "%s", A->failed ? A->err : "a schema could not be made a grammar");
        return -1;
    }
    return 0;
}
