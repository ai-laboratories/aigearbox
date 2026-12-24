#define _GNU_SOURCE
#include "aigearbox/grammar.h"

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"
#include "ecma_regex.h"

#define MAX_REPETITION_THRESHOLD 2000
#define GRAMMAR_RECURSIVE_LIMIT 256

enum {
    GR_END = 0,
    GR_ALT = 1,
    GR_RULE_REF = 2,
    GR_CHAR = 3,
    GR_CHAR_NOT = 4,
    GR_CHAR_RNG_UPPER = 5,
    GR_CHAR_ALT = 6,
    GR_CHAR_ANY = 7,
    GR_TOKEN = 8,
    GR_TOKEN_NOT = 9,
    GR_TOKEN_RNG_UPPER = 10,
    GR_TOKEN_ALT = 11,
};

typedef struct { uint32_t type, value; } gel;
typedef struct { gel *e; size_t n, cap; } grule;
typedef struct { const gel **p; size_t n, cap; } gstack;
typedef struct { gstack *s; size_t n, cap; } gstacks;
typedef struct { uint32_t value; int n_remain; } partial_utf8;

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static void *grow(void *p, size_t *cap, size_t want, size_t each) {
    if (want <= *cap) return p;
    size_t c = *cap ? *cap : 8;
    while (c < want) c *= 2;
    void *q = realloc(p, c * each);
    if (!q) abort();
    *cap = c;
    return q;
}

static void rule_push(grule *r, uint32_t type, uint32_t value) {
    r->e = grow(r->e, &r->cap, r->n + 1, sizeof(gel));
    r->e[r->n++] = (gel){type, value};
}
static void rule_append(grule *r, const gel *e, size_t n) {
    r->e = grow(r->e, &r->cap, r->n + n, sizeof(gel));
    memcpy(r->e + r->n, e, n * sizeof(gel));
    r->n += n;
}
static grule rule_copy(const gel *e, size_t n) {
    grule r = {0};
    rule_append(&r, e, n);
    return r;
}

static void stack_push(gstack *s, const gel *p) {
    s->p = grow(s->p, &s->cap, s->n + 1, sizeof(*s->p));
    s->p[s->n++] = p;
}
static gstack stack_copy(const gstack *s, size_t n) {
    gstack c = {0};
    if (n) {
        c.p = grow(NULL, &c.cap, n, sizeof(*c.p));
        memcpy(c.p, s->p, n * sizeof(*c.p));
    }
    c.n = n;
    return c;
}
static int stack_eq(const gstack *a, const gstack *b) { return a->n == b->n && (a->n == 0 || memcmp(a->p, b->p, a->n * sizeof(*a->p)) == 0); }
static void stacks_push(gstacks *ss, gstack s) {
    ss->s = grow(ss->s, &ss->cap, ss->n + 1, sizeof(gstack));
    ss->s[ss->n++] = s;
}
static int stacks_has(const gstacks *ss, const gstack *s) {
    for (size_t i = 0; i < ss->n; i++)
        if (stack_eq(&ss->s[i], s)) return 1;
    return 0;
}
static void stacks_free(gstacks *ss) {
    for (size_t i = 0; i < ss->n; i++) free(ss->s[i].p);
    free(ss->s);
    *ss = (gstacks){0};
}
static gstacks stacks_copy(const gstacks *ss) {
    gstacks c = {0};
    for (size_t i = 0; i < ss->n; i++) stacks_push(&c, stack_copy(&ss->s[i], ss->s[i].n));
    return c;
}

typedef struct { uint32_t *v; size_t n, cap; } u32s;
static void u32_push(u32s *a, uint32_t x) {
    a->v = grow(a->v, &a->cap, a->n + 1, sizeof(uint32_t));
    a->v[a->n++] = x;
}

static const char *decode_utf8(const char *src, uint32_t *out) {
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    const uint8_t first = (uint8_t)*src, highbits = first >> 4;
    const int len = lookup[highbits];
    const uint8_t mask = (uint8_t)((1 << (8 - len)) - 1);
    uint32_t value = first & mask;
    const char *end = src + len, *pos = src + 1;
    for (; pos < end && *pos; pos++) value = (value << 6) + ((uint8_t)*pos & 0x3F);
    *out = value;
    return pos;
}

static uint32_t *decode_utf8_partial(const char *src, partial_utf8 start, partial_utf8 *end, size_t *n) {
    static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4};
    const size_t len = strlen(src);
    uint32_t *cp = malloc(sizeof(uint32_t) * (len + 2));
    size_t k = 0;
    const char *pos = src;
    uint32_t value = start.value;
    int n_remain = start.n_remain;
    while (*pos != 0 && n_remain > 0) {
        const uint8_t next = (uint8_t)*pos;
        if ((next >> 6) != 2) {
            cp[k++] = 0;
            *end = (partial_utf8){0, -1};
            *n = k;
            return cp;
        }
        value = (value << 6) + (next & 0x3F);
        ++pos;
        --n_remain;
    }
    if (start.n_remain > 0 && n_remain == 0) cp[k++] = value;
    while (*pos != 0) {
        const uint8_t first = (uint8_t)*pos, highbits = first >> 4;
        n_remain = lookup[highbits] - 1;
        if (n_remain < 0) {
            k = 0;
            cp[k++] = 0;
            *end = (partial_utf8){0, n_remain};
            *n = k;
            return cp;
        }
        const uint8_t mask = (uint8_t)((1 << (7 - n_remain)) - 1);
        value = first & mask;
        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + ((uint8_t)*pos & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) cp[k++] = value;
    }
    cp[k++] = 0;
    *end = (partial_utf8){value, n_remain};
    *n = k;
    return cp;
}

struct ag_grammar_vocab {
    const struct ag_model *m;
    int n;
    char **piece;
    uint8_t *eog;
};

ag_grammar_vocab *ag_grammar_vocab_new(const struct ag_model *m) {
    ag_grammar_vocab *v = calloc(1, sizeof(*v));
    v->m = m;
    v->n = ag_model_n_vocab(m);
    v->piece = calloc((size_t)v->n, sizeof(char *));
    v->eog = calloc((size_t)v->n, 1);
    char buf[256];
    for (int id = 0; id < v->n; id++) {
        int len = ag_token_piece(m, id, 1, buf, sizeof(buf));
        char *p;
        if (len >= (int)sizeof(buf)) {
            p = malloc((size_t)len + 1);
            ag_token_piece(m, id, 1, p, (size_t)len + 1);
        } else {
            if (len < 0) len = 0;
            p = malloc((size_t)len + 1);
            memcpy(p, buf, (size_t)len);
        }
        p[len] = 0;
        v->piece[id] = p;
        v->eog[id] = (uint8_t)ag_token_is_eog(m, id);
    }
    return v;
}

void ag_grammar_vocab_free(ag_grammar_vocab *v) {
    if (!v) return;
    for (int i = 0; i < v->n; i++) free(v->piece[i]);
    free(v->piece);
    free(v->eog);
    free(v);
}

typedef struct {
    const ag_grammar_vocab *vocab;
    char **names;
    size_t n_names, cap_names;
    grule *rules;
    size_t n_rules, cap_rules;
    char err[256];
} parser_t;

static int is_digit_char(char c) { return '0' <= c && c <= '9'; }
static int is_word_char(char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c); }

static const char *fail(parser_t *P, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static const char *fail(parser_t *P, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(P->err, sizeof(P->err), fmt, ap);
    va_end(ap);
    return NULL;
}
#define FAIL fail

static const char *parse_hex(parser_t *P, const char *src, int size, uint32_t *out) {
    const char *pos = src, *end = src + size;
    uint32_t value = 0;
    for (; pos < end && *pos; pos++) {
        value <<= 4;
        const char c = *pos;
        if ('a' <= c && c <= 'f') value += (uint32_t)(c - 'a' + 10);
        else if ('A' <= c && c <= 'F') value += (uint32_t)(c - 'A' + 10);
        else if ('0' <= c && c <= '9') value += (uint32_t)(c - '0');
        else break;
    }
    if (pos != end) return FAIL(P, "expecting %d hex chars at %.40s", size, src);
    *out = value;
    return pos;
}

static const char *parse_space(const char *src, int newline_ok) {
    const char *pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#')
            while (*pos && *pos != '\r' && *pos != '\n') pos++;
        else
            pos++;
    }
    return pos;
}

static const char *parse_name(parser_t *P, const char *src) {
    const char *pos = src;
    while (is_word_char(*pos)) pos++;
    if (pos == src) return FAIL(P, "expecting name at %.40s", src);
    return pos;
}

static const char *parse_int(parser_t *P, const char *src) {
    const char *pos = src;
    while (is_digit_char(*pos)) pos++;
    if (pos == src) return FAIL(P, "expecting integer at %.40s", src);
    return pos;
}

static const char *parse_char(parser_t *P, const char *src, uint32_t *out) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex(P, src + 2, 2, out);
            case 'u': return parse_hex(P, src + 2, 4, out);
            case 'U': return parse_hex(P, src + 2, 8, out);
            case 't': *out = '\t'; return src + 2;
            case 'r': *out = '\r'; return src + 2;
            case 'n': *out = '\n'; return src + 2;
            case '\\': case '"': case '[': case ']': case '-': *out = (uint32_t)(uint8_t)src[1]; return src + 2;
            default: return FAIL(P, "unknown escape at %.40s", src);
        }
    } else if (*src) {
        return decode_utf8(src, out);
    }
    return FAIL(P, "unexpected end of input");
}

static const char *parse_token_id(parser_t *P, const char *src, uint32_t *out) {
    const char *int_end = parse_int(P, src);
    if (!int_end) return NULL;
    char num[32];
    const size_t len = (size_t)(int_end - src);
    if (len >= sizeof(num)) return FAIL(P, "parsed token id is too big at %.40s", src);
    memcpy(num, src, len);
    num[len] = 0;
    const unsigned long long id = strtoull(num, NULL, 10);
    if (id > UINT32_MAX) return FAIL(P, "parsed token id is too big at %.40s", src);
    *out = (uint32_t)id;
    return int_end;
}

static const char *parse_token(parser_t *P, const char *src, uint32_t type, grule *rule) {
    const char *pos = src;
    if (*pos != '<') return FAIL(P, "expecting '<' at %.40s", pos);
    pos++;
    if (*pos == '[') {
        pos++;
        const size_t start = rule->n;
        for (;;) {
            uint32_t token_id;
            if (!(pos = parse_token_id(P, pos, &token_id))) return NULL;
            rule_push(rule, rule->n == start ? type : GR_TOKEN_ALT, token_id);
            if (*pos == '-') {
                pos++;
                uint32_t end_id;
                const char *at = pos;
                if (!(pos = parse_token_id(P, pos, &end_id))) return NULL;
                if (end_id < token_id) return FAIL(P, "invalid token range at %.40s", at);
                rule_push(rule, GR_TOKEN_RNG_UPPER, end_id);
            }
            if (*pos != ',') break;
            pos++;
        }
        if (*pos != ']') return FAIL(P, "expecting ']' at %.40s", pos);
        pos++;
        if (*pos != '>') return FAIL(P, "expecting '>' at %.40s", pos);
        return pos + 1;
    }
    if (!P->vocab) return FAIL(P, "no vocab to parse token at %.40s", src);
    while (*pos != 0 && *pos != '>') pos++;
    if (*pos != '>') return FAIL(P, "expecting '>' at %.40s", pos);
    pos++;
    int32_t ids[2];
    char why[128];
    const int n = ag_tokenize(P->vocab->m, src, (size_t)(pos - src), 1, ids, 2, why, sizeof(why));
    if (n != 1) return FAIL(P, "invalid token '%.*s'", (int)(pos - src), src);
    rule_push(rule, type, (uint32_t)ids[0]);
    return pos;
}

static uint32_t get_symbol_id(parser_t *P, const char *src, size_t len) {
    for (size_t i = 0; i < P->n_names; i++)
        if (strlen(P->names[i]) == len && memcmp(P->names[i], src, len) == 0) return (uint32_t)i;
    P->names = grow(P->names, &P->cap_names, P->n_names + 1, sizeof(char *));
    P->names[P->n_names] = strndup(src, len);
    return (uint32_t)P->n_names++;
}

static uint32_t generate_symbol_id(parser_t *P, const char *base) {
    const uint32_t next_id = (uint32_t)P->n_names;
    char *nm = NULL;
    if (asprintf(&nm, "%s_%u", base, next_id) < 0) abort();
    P->names = grow(P->names, &P->cap_names, P->n_names + 1, sizeof(char *));
    P->names[P->n_names++] = nm;
    return next_id;
}

static void add_rule(parser_t *P, uint32_t rule_id, grule rule) {
    if (P->n_rules <= rule_id) {
        P->rules = grow(P->rules, &P->cap_rules, rule_id + 1, sizeof(grule));
        memset(P->rules + P->n_rules, 0, (rule_id + 1 - P->n_rules) * sizeof(grule));
        P->n_rules = rule_id + 1;
    }
    free(P->rules[rule_id].e);
    P->rules[rule_id] = rule;
}

static const char *parse_sequence(parser_t *P, const char *src, const char *rule_name, grule *rule, int is_nested, uint32_t depth);

static const char *parse_alternates(parser_t *P, const char *src, const char *rule_name, uint32_t rule_id, int is_nested, uint32_t depth) {
    grule rule = {0};
    const char *pos = parse_sequence(P, src, rule_name, &rule, is_nested, depth);
    while (pos && *pos == '|') {
        rule_push(&rule, GR_ALT, 0);
        pos = parse_space(pos + 1, 1);
        pos = parse_sequence(P, pos, rule_name, &rule, is_nested, depth);
    }
    if (!pos) { free(rule.e); return NULL; }
    rule_push(&rule, GR_END, 0);
    add_rule(P, rule_id, rule);
    return pos;
}

static int handle_repetitions(parser_t *P, const char *pos, const char *rule_name, grule *rule, size_t last_sym_start, uint64_t *n_prev_rules,
                              uint64_t min_times, uint64_t max_times) {
    const int no_max = max_times == UINT64_MAX;
    if (last_sym_start == rule->n) { FAIL(P, "expecting preceding item to */+/?/{ at %.40s", pos); return -1; }
    grule prev_rule = rule_copy(rule->e + last_sym_start, rule->n - last_sym_start);
    uint64_t total_rules = 1;
    if (!no_max && max_times > 0) total_rules = max_times;
    else if (min_times > 0) total_rules = min_times;
    if (*n_prev_rules * total_rules > MAX_REPETITION_THRESHOLD) {
        free(prev_rule.e);
        FAIL(P, "number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the "
                "number of repetitions or rule complexity");
        return -1;
    }
    if (min_times == 0) rule->n = last_sym_start;
    else
        for (uint64_t i = 1; i < min_times; i++) rule_append(rule, prev_rule.e, prev_rule.n);
    uint32_t last_rec_rule_id = 0;
    const uint64_t n_opt = no_max ? 1 : max_times - min_times;
    for (uint64_t i = 0; i < n_opt; i++) {
        grule rec_rule = rule_copy(prev_rule.e, prev_rule.n);
        const uint32_t rec_rule_id = generate_symbol_id(P, rule_name);
        if (i > 0 || no_max) rule_push(&rec_rule, GR_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id);
        rule_push(&rec_rule, GR_ALT, 0);
        rule_push(&rec_rule, GR_END, 0);
        add_rule(P, rec_rule_id, rec_rule);
        last_rec_rule_id = rec_rule_id;
    }
    if (n_opt > 0) rule_push(rule, GR_RULE_REF, last_rec_rule_id);
    *n_prev_rules *= total_rules;
    free(prev_rule.e);
    return 0;
}

static const char *parse_sequence(parser_t *P, const char *src, const char *rule_name, grule *rule, int is_nested, uint32_t depth) {
    size_t last_sym_start = rule->n;
    const char *pos = src;
    uint64_t n_prev_rules = 1;
    while (*pos) {
        if (*pos == '"') {
            pos++;
            last_sym_start = rule->n;
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) return FAIL(P, "unexpected end of input");
                uint32_t c;
                if (!(pos = parse_char(P, pos, &c))) return NULL;
                rule_push(rule, GR_CHAR, c);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') {
            pos++;
            uint32_t start_type = GR_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = GR_CHAR_NOT;
            }
            last_sym_start = rule->n;
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) return FAIL(P, "unexpected end of input");
                uint32_t c;
                if (!(pos = parse_char(P, pos, &c))) return NULL;
                const uint32_t type = last_sym_start < rule->n ? GR_CHAR_ALT : start_type;
                rule_push(rule, type, c);
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) return FAIL(P, "unexpected end of input");
                    uint32_t e;
                    if (!(pos = parse_char(P, pos + 1, &e))) return NULL;
                    rule_push(rule, GR_CHAR_RNG_UPPER, e);
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') {
            uint32_t type = GR_TOKEN;
            if (*pos == '!') {
                type = GR_TOKEN_NOT;
                pos++;
            }
            last_sym_start = rule->n;
            n_prev_rules = 1;
            const char *token_end = parse_token(P, pos, type, rule);
            if (!token_end) return NULL;
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) {
            const char *name_end = parse_name(P, pos);
            if (!name_end) return NULL;
            const uint32_t ref_rule_id = get_symbol_id(P, pos, (size_t)(name_end - pos));
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule->n;
            n_prev_rules = 1;
            rule_push(rule, GR_RULE_REF, ref_rule_id);
        } else if (*pos == '(') {
            if (depth >= GRAMMAR_RECURSIVE_LIMIT)
                return FAIL(P, "grammar recursion depth limit exceeded (max %d), please reduce nesting depth", GRAMMAR_RECURSIVE_LIMIT);
            pos = parse_space(pos + 1, 1);
            const uint32_t n_rules_before = (uint32_t)P->n_names;
            const uint32_t sub_rule_id = generate_symbol_id(P, rule_name);
            if (!(pos = parse_alternates(P, pos, rule_name, sub_rule_id, 1, depth + 1))) return NULL;
            const uint32_t made = (uint32_t)P->n_names - n_rules_before;
            n_prev_rules = made > 1 ? made : 1;
            last_sym_start = rule->n;
            rule_push(rule, GR_RULE_REF, sub_rule_id);
            if (*pos != ')') return FAIL(P, "expecting ')' at %.40s", pos);
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') {
            last_sym_start = rule->n;
            n_prev_rules = 1;
            rule_push(rule, GR_CHAR_ANY, 0);
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            if (handle_repetitions(P, pos, rule_name, rule, last_sym_start, &n_prev_rules, 0, UINT64_MAX)) return NULL;
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            if (handle_repetitions(P, pos, rule_name, rule, last_sym_start, &n_prev_rules, 1, UINT64_MAX)) return NULL;
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            if (handle_repetitions(P, pos, rule_name, rule, last_sym_start, &n_prev_rules, 0, 1)) return NULL;
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);
            if (!is_digit_char(*pos)) return FAIL(P, "expecting an int at %.40s", pos);
            const char *int_end = parse_int(P, pos);
            const uint64_t min_times = strtoull(pos, NULL, 10);
            pos = parse_space(int_end, is_nested);
            uint64_t max_times = UINT64_MAX;
            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);
                if (is_digit_char(*pos)) {
                    const char *e2 = parse_int(P, pos);
                    max_times = strtoull(pos, NULL, 10);
                    pos = parse_space(e2, is_nested);
                }
                if (*pos != '}') return FAIL(P, "expecting '}' at %.40s", pos);
                pos = parse_space(pos + 1, is_nested);
            } else {
                return FAIL(P, "expecting ',' at %.40s", pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD) return FAIL(P, "number of repetitions exceeds sane defaults, please reduce the number of repetitions");
            if (max_times != UINT64_MAX && max_times > MAX_REPETITION_THRESHOLD) max_times = UINT64_MAX;
            if (max_times < min_times) return FAIL(P, "incorrect number of repetitions");
            if (handle_repetitions(P, pos, rule_name, rule, last_sym_start, &n_prev_rules, min_times, max_times)) return NULL;
        } else {
            break;
        }
    }
    return pos;
}

static const char *parse_rule(parser_t *P, const char *src) {
    const char *name_end = parse_name(P, src);
    if (!name_end) return NULL;
    const char *pos = parse_space(name_end, 0);
    const size_t name_len = (size_t)(name_end - src);
    const uint32_t rule_id = get_symbol_id(P, src, name_len);
    char *name = strndup(src, name_len);
    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) { free(name); return FAIL(P, "expecting ::= at %.40s", pos); }
    pos = parse_space(pos + 3, 1);
    pos = parse_alternates(P, pos, name, rule_id, 0, 0);
    free(name);
    if (!pos) return NULL;
    if (*pos == '\r') pos += pos[1] == '\n' ? 2 : 1;
    else if (*pos == '\n') pos++;
    else if (*pos) return FAIL(P, "expecting newline or end at %.40s", pos);
    return parse_space(pos, 1);
}

static void parser_free(parser_t *P) {
    for (size_t i = 0; i < P->n_names; i++) free(P->names[i]);
    free(P->names);
    for (size_t i = 0; i < P->n_rules; i++) free(P->rules[i].e);
    free(P->rules);
    memset(P, 0, sizeof(*P));
}

static int parse(parser_t *P, const char *src) {
    const char *pos = parse_space(src, 1);
    while (pos && *pos) pos = parse_rule(P, pos);
    if (pos) {
        for (size_t r = 0; r < P->n_rules && pos; r++) {
            if (P->rules[r].n == 0) { FAIL(P, "Undefined rule"); pos = NULL; break; }
            for (size_t i = 0; i < P->rules[r].n; i++) {
                const gel e = P->rules[r].e[i];
                if (e.type == GR_RULE_REF && (e.value >= P->n_rules || P->rules[e.value].n == 0)) {
                    FAIL(P, "Undefined rule identifier '%s'", e.value < P->n_names ? P->names[e.value] : "?");
                    pos = NULL;
                    break;
                }
            }
        }
    }
    if (!pos) {
        for (size_t i = 0; i < P->n_rules; i++) free(P->rules[i].e);
        free(P->rules);
        P->rules = NULL, P->n_rules = P->cap_rules = 0;
        return -1;
    }
    return 0;
}

static void print_grammar_char(FILE *f, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) fprintf(f, "%c", (char)c);
    else fprintf(f, "<U+%04X>", c);
}
static int is_token_element(gel e) { return e.type == GR_TOKEN || e.type == GR_TOKEN_NOT || e.type == GR_TOKEN_ALT || e.type == GR_TOKEN_RNG_UPPER; }
static int is_char_element(gel e) {
    return e.type == GR_CHAR || e.type == GR_CHAR_NOT || e.type == GR_CHAR_ALT || e.type == GR_CHAR_RNG_UPPER || e.type == GR_CHAR_ANY;
}

static int print_rule(FILE *f, uint32_t rule_id, const grule *rule, char **names, char *why, size_t why_len) {
    if (rule->n == 0 || rule->e[rule->n - 1].type != GR_END) { say(why, why_len, "malformed rule, does not end with LLAMA_GRETYPE_END: %u", rule_id); return -1; }
    fprintf(f, "%s ::= ", names[rule_id]);
    for (size_t i = 0, end = rule->n - 1; i < end; i++) {
        const gel e = rule->e[i];
        switch (e.type) {
            case GR_END: say(why, why_len, "unexpected end of rule: %u,%zu", rule_id, i); return -1;
            case GR_ALT: fprintf(f, "| "); break;
            case GR_RULE_REF: fprintf(f, "%s ", names[e.value]); break;
            case GR_CHAR: fprintf(f, "["); print_grammar_char(f, e.value); break;
            case GR_CHAR_NOT: fprintf(f, "[^"); print_grammar_char(f, e.value); break;
            case GR_CHAR_RNG_UPPER:
                if (i == 0 || !is_char_element(rule->e[i - 1])) { say(why, why_len, "LLAMA_GRETYPE_CHAR_RNG_UPPER without preceding char: %u,%zu", rule_id, i); return -1; }
                fprintf(f, "-");
                print_grammar_char(f, e.value);
                break;
            case GR_CHAR_ALT:
                if (i == 0 || !is_char_element(rule->e[i - 1])) { say(why, why_len, "LLAMA_GRETYPE_CHAR_ALT without preceding char: %u,%zu", rule_id, i); return -1; }
                print_grammar_char(f, e.value);
                break;
            case GR_CHAR_ANY: fprintf(f, "."); break;
            case GR_TOKEN: fprintf(f, "<[%u", e.value); break;
            case GR_TOKEN_NOT: fprintf(f, "!<[%u", e.value); break;
            case GR_TOKEN_RNG_UPPER:
                if (i == 0 || !is_token_element(rule->e[i - 1])) { say(why, why_len, "LLAMA_GRETYPE_TOKEN_RNG_UPPER without preceding token: %u,%zu", rule_id, i); return -1; }
                fprintf(f, "-%u", e.value);
                break;
            case GR_TOKEN_ALT:
                if (i == 0 || !is_token_element(rule->e[i - 1])) { say(why, why_len, "LLAMA_GRETYPE_TOKEN_ALT without preceding token: %u,%zu", rule_id, i); return -1; }
                fprintf(f, ",%u", e.value);
                break;
        }
        if (is_token_element(e) && rule->e[i + 1].type != GR_TOKEN_ALT && rule->e[i + 1].type != GR_TOKEN_RNG_UPPER) fprintf(f, "]> ");
        if (is_char_element(e)) {
            const uint32_t t = rule->e[i + 1].type;
            if (t != GR_CHAR_ALT && t != GR_CHAR_RNG_UPPER && t != GR_CHAR_ANY) fprintf(f, "] ");
        }
    }
    fprintf(f, "\n");
    return 0;
}

int ag_grammar_print(const ag_grammar_vocab *v, const char *gbnf, FILE *out, char *why, size_t why_len) {
    parser_t P = {0};
    P.vocab = v;
    if (parse(&P, gbnf) != 0) {
        say(why, why_len, "error parsing grammar: %s", P.err);
        parser_free(&P);
        return -1;
    }
    for (size_t i = 0; i < P.n_rules; i++)
        if (print_rule(out, (uint32_t)i, &P.rules[i], P.names, why, why_len) != 0) { parser_free(&P); return -1; }
    parser_free(&P);
    return 0;
}

typedef struct { uint32_t lo, hi; } urange;

typedef struct {
    int refs;
    grule *r;
    size_t n;
    urange *opaque;
    size_t n_opaque;
} rules_t;

struct ag_grammar {
    const ag_grammar_vocab *vocab;
    rules_t *rules;
    gstacks stacks;
    partial_utf8 partial;
    int lazy, awaiting_trigger;
    char *trigger_buffer;
    size_t trigger_len, trigger_cap;
    struct { int32_t tok; size_t start, end; } *trigger_pos;
    size_t n_trigger_pos, cap_trigger_pos;
    int32_t *trigger_tokens;
    size_t n_trigger_tokens;
    ag_regex **patterns;
    char **pattern_src;
    size_t n_patterns;
};

static int is_end_of_sequence(const gel *pos) { return pos->type == GR_END || pos->type == GR_ALT; }

static int match_char(const gel *pos, uint32_t chr, const gel **after) {
    int found = 0;
    const int is_positive_char = pos->type == GR_CHAR || pos->type == GR_CHAR_ANY;
    do {
        if (pos[1].type == GR_CHAR_RNG_UPPER) {
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == GR_CHAR_ANY) {
            found = 1;
            pos += 1;
        } else {
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == GR_CHAR_ALT);
    if (after) *after = pos;
    return found == is_positive_char;
}

static int match_partial_char(const gel *pos, partial_utf8 p) {
    const int is_positive_char = pos->type == GR_CHAR || pos->type == GR_CHAR_ANY;
    const uint32_t partial_value = p.value;
    const int n_remain = p.n_remain;
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) return 0;
    uint32_t low = partial_value << (n_remain * 6);
    const uint32_t high = low | ((1u << (n_remain * 6)) - 1);
    if (low == 0) {
        if (n_remain == 2) low = 1u << 11;
        else if (n_remain == 3) low = 1u << 16;
    }
    do {
        if (pos[1].type == GR_CHAR_RNG_UPPER) {
            if (pos->value <= high && low <= pos[1].value) return is_positive_char;
            pos += 2;
        } else if (pos->type == GR_CHAR_ANY) {
            return 1;
        } else {
            if (low <= pos->value && pos->value <= high) return is_positive_char;
            pos += 1;
        }
    } while (pos->type == GR_CHAR_ALT);
    return !is_positive_char;
}

static int match_token(const gel *pos, int32_t token, const gel **after) {
    const int is_positive_token = pos->type == GR_TOKEN;
    const uint32_t id = (uint32_t)token;
    int found = 0;
    do {
        if (pos[1].type == GR_TOKEN_RNG_UPPER) {
            found = found || (pos->value <= id && id <= pos[1].value);
            pos += 2;
        } else {
            found = found || pos->value == id;
            pos += 1;
        }
    } while (pos->type == GR_TOKEN_ALT);
    if (after) *after = pos;
    return found == is_positive_token;
}

static int cmp_range(const void *a, const void *b) {
    const urange *x = a, *y = b;
    return x->lo != y->lo ? (x->lo < y->lo ? -1 : 1) : x->hi != y->hi ? (x->hi < y->hi ? -1 : 1) : 0;
}

static void opaque_tokens(rules_t *R) {
    urange *ranges = NULL;
    size_t n = 0, cap = 0;
    for (size_t r = 0; r < R->n; r++)
        for (size_t i = 0; i < R->r[r].n; i++) {
            const uint32_t t = R->r[r].e[i].type;
            if (t == GR_TOKEN || t == GR_TOKEN_NOT || t == GR_TOKEN_ALT) {
                const int is_range = i + 1 < R->r[r].n && R->r[r].e[i + 1].type == GR_TOKEN_RNG_UPPER;
                ranges = grow(ranges, &cap, n + 1, sizeof(urange));
                ranges[n++] = (urange){R->r[r].e[i].value, is_range ? R->r[r].e[i + 1].value : R->r[r].e[i].value};
            }
        }
    if (n) qsort(ranges, n, sizeof(urange), cmp_range);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (m && (uint64_t)ranges[i].lo <= (uint64_t)ranges[m - 1].hi + 1) {
            if (ranges[i].hi > ranges[m - 1].hi) ranges[m - 1].hi = ranges[i].hi;
        } else {
            ranges[m++] = ranges[i];
        }
    }
    R->opaque = ranges, R->n_opaque = m;
}

static int is_opaque(const ag_grammar *g, int32_t token) {
    const uint32_t id = (uint32_t)token;
    size_t lo = 0, hi = g->rules->n_opaque;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (g->rules->opaque[mid].lo <= id) lo = mid + 1;
        else hi = mid;
    }
    return lo > 0 && g->rules->opaque[lo - 1].hi >= id;
}

typedef struct { gstack *slot; size_t cap, n; } stackset;
static uint64_t stack_hash(const gstack *s) {
    uint64_t h = 1469598103934665603ULL ^ s->n;
    for (size_t i = 0; i < s->n; i++) h = (h ^ (uint64_t)(uintptr_t)s->p[i]) * 1099511628211ULL;
    return h;
}
static int stackset_insert(stackset *S, gstack *s) {
    if ((S->n + 1) * 2 > S->cap) {
        const size_t ncap = S->cap ? S->cap * 2 : 64;
        gstack *ns = calloc(ncap, sizeof(gstack));
        for (size_t i = 0; i < S->cap; i++)
            if (S->slot[i].cap || S->slot[i].p || S->slot[i].n) {
                size_t k = stack_hash(&S->slot[i]) & (ncap - 1);
                while (ns[k].cap) k = (k + 1) & (ncap - 1);
                ns[k] = S->slot[i];
            }
        free(S->slot);
        S->slot = ns, S->cap = ncap;
    }
    size_t k = stack_hash(s) & (S->cap - 1);
    while (S->slot[k].cap) {
        if (stack_eq(&S->slot[k], s)) return 0;
        k = (k + 1) & (S->cap - 1);
    }
    if (!s->cap) s->cap = 1;
    S->slot[k] = *s;
    S->n++;
    return 1;
}
static void stackset_free(stackset *S) {
    for (size_t i = 0; i < S->cap; i++) free(S->slot[i].p);
    free(S->slot);
}

static void advance_stack(const rules_t *R, const gstack *stack, gstacks *new_stacks) {
    gstacks todo = {0};
    stacks_push(&todo, stack_copy(stack, stack->n));
    stackset seen = {0};
    while (todo.n) {
        gstack cur = todo.s[--todo.n];
        if (!stackset_insert(&seen, &cur)) { free(cur.p); continue; }
        if (cur.n == 0) {
            if (!stacks_has(new_stacks, &cur)) stacks_push(new_stacks, stack_copy(&cur, 0));
            continue;
        }
        const gel *pos = cur.p[cur.n - 1];
        switch (pos->type) {
            case GR_RULE_REF: {
                const gel *subpos = R->r[pos->value].e;
                for (;;) {
                    gstack next = stack_copy(&cur, cur.n - 1);
                    if (!is_end_of_sequence(pos + 1)) stack_push(&next, pos + 1);
                    if (!is_end_of_sequence(subpos)) stack_push(&next, subpos);
                    stacks_push(&todo, next);
                    while (!is_end_of_sequence(subpos)) subpos++;
                    if (subpos->type == GR_ALT) subpos++;
                    else break;
                }
                break;
            }
            case GR_CHAR: case GR_CHAR_NOT: case GR_CHAR_ANY: case GR_TOKEN: case GR_TOKEN_NOT:
                if (!stacks_has(new_stacks, &cur)) stacks_push(new_stacks, stack_copy(&cur, cur.n));
                break;
            default:
                abort();
        }
    }
    free(todo.s);
    stackset_free(&seen);
}

static void left_factor(rules_t *R) {
    const size_t n_rules_original = R->n;
    size_t cap = R->n;
    int changed = 1;
    while (changed) {
        changed = 0;
        const size_t n_rules = R->n;
        for (size_t ri = 0; ri < n_rules; ri++) {
            const grule *rule = &R->r[ri];
            size_t (*alt)[2] = NULL, n_alt = 0, cap_alt = 0, alt_start = 0;
            for (size_t j = 0; j < rule->n; j++)
                if (rule->e[j].type == GR_ALT || rule->e[j].type == GR_END) {
                    alt = grow(alt, &cap_alt, n_alt + 1, sizeof(*alt));
                    alt[n_alt][0] = alt_start, alt[n_alt][1] = j, n_alt++;
                    alt_start = j + 1;
                }
            if (n_alt < 4) { free(alt); continue; }
            struct { size_t rule_idx, start, end; } *res = malloc(sizeof(*res) * n_alt);
            int all_single_refs = 1;
            for (size_t a = 0; a < n_alt; a++) {
                const size_t astart = alt[a][0], aend = alt[a][1], len = aend - astart;
                if (ri < n_rules_original && len == 1 && rule->e[astart].type == GR_RULE_REF) {
                    const size_t ref_id = rule->e[astart].value;
                    if (ref_id < R->n) {
                        size_t ref_end = 0;
                        for (size_t k = 0; k < R->r[ref_id].n; k++)
                            if (R->r[ref_id].e[k].type == GR_ALT || R->r[ref_id].e[k].type == GR_END) { ref_end = k; break; }
                        if (R->r[ref_id].e[ref_end].type == GR_END) {
                            res[a].rule_idx = ref_id, res[a].start = 0, res[a].end = ref_end;
                            continue;
                        }
                    }
                }
                all_single_refs = 0;
                res[a].rule_idx = ri, res[a].start = astart, res[a].end = aend;
            }
            if (!all_single_refs)
                for (size_t a = 0; a < n_alt; a++) res[a].rule_idx = ri, res[a].start = alt[a][0], res[a].end = alt[a][1];
            size_t prefix_len = 0;
            for (int prefix_match = 1; prefix_match;) {
                if (res[0].start + prefix_len >= res[0].end) break;
                const gel ref = R->r[res[0].rule_idx].e[res[0].start + prefix_len];
                for (size_t a = 1; a < n_alt; a++) {
                    const gel x = res[a].start + prefix_len < res[a].end ? R->r[res[a].rule_idx].e[res[a].start + prefix_len] : (gel){0, 0};
                    if (res[a].start + prefix_len >= res[a].end || x.type != ref.type || x.value != ref.value) { prefix_match = 0; break; }
                }
                if (prefix_match) prefix_len++;
            }
            for (size_t a = 0; a < n_alt; a++)
                while (prefix_len > 0) {
                    const uint32_t t = R->r[res[a].rule_idx].e[res[a].start + prefix_len].type;
                    if (t != GR_CHAR_ALT && t != GR_CHAR_RNG_UPPER) break;
                    prefix_len--;
                }
            if (prefix_len == 0) { free(alt), free(res); continue; }
            const uint32_t suffix_choice_id = (uint32_t)R->n;
            grule suffix = {0};
            for (size_t a = 0; a < n_alt; a++) {
                if (a > 0) rule_push(&suffix, GR_ALT, 0);
                rule_append(&suffix, R->r[res[a].rule_idx].e + res[a].start + prefix_len, res[a].end - res[a].start - prefix_len);
            }
            rule_push(&suffix, GR_END, 0);
            grule nrule = rule_copy(R->r[res[0].rule_idx].e + res[0].start, prefix_len);
            rule_push(&nrule, GR_RULE_REF, suffix_choice_id);
            rule_push(&nrule, GR_END, 0);
            R->r = grow(R->r, &cap, R->n + 1, sizeof(grule));
            R->r[R->n++] = suffix;
            free(R->r[ri].e);
            R->r[ri] = nrule;
            changed = 1;
            free(alt), free(res);
        }
    }
}

static int detect_left_recursion(const rules_t *R, size_t ri, uint8_t *visited, uint8_t *in_progress, uint8_t *may_be_empty, uint32_t depth) {
    if (in_progress[ri]) return 1;
    if (depth > GRAMMAR_RECURSIVE_LIMIT) return -1;
    in_progress[ri] = 1;
    const grule *rule = &R->r[ri];
    int at_rule_start = 1;
    for (size_t i = 0; i < rule->n; i++) {
        if (is_end_of_sequence(&rule->e[i])) {
            if (at_rule_start) { may_be_empty[ri] = 1; break; }
            at_rule_start = 1;
        } else {
            at_rule_start = 0;
        }
    }
    int recurse = 1;
    for (size_t i = 0; i < rule->n; i++) {
        if (rule->e[i].type == GR_RULE_REF && recurse) {
            const int rc = detect_left_recursion(R, rule->e[i].value, visited, in_progress, may_be_empty, depth + 1);
            if (rc) return rc;
            if (!may_be_empty[rule->e[i].value]) recurse = 0;
        } else if (is_end_of_sequence(&rule->e[i])) {
            recurse = 1;
        } else {
            recurse = 0;
        }
    }
    in_progress[ri] = 0;
    visited[ri] = 1;
    return 0;
}

static void accept_chr(const rules_t *R, const gstack *stack, uint32_t chr, gstacks *new_stacks) {
    if (stack->n == 0) return;
    const gel *pos = stack->p[stack->n - 1];
    if (pos->type == GR_TOKEN || pos->type == GR_TOKEN_NOT) return;
    const gel *after;
    if (match_char(pos, chr, &after)) {
        gstack ns = stack_copy(stack, stack->n - 1);
        if (!is_end_of_sequence(after)) stack_push(&ns, after);
        advance_stack(R, &ns, new_stacks);
        free(ns.p);
    }
}

typedef struct {
    size_t index;
    const uint32_t *code_points;
    partial_utf8 partial;
    int32_t id;
    int opaque;
} cand_t;

static int reject_step(const rules_t *R, const gstack *stack, const cand_t *cands, size_t depth, const u32s *cur, u32s *rejects, u32s *next,
                       gstacks *next_stacks) {
    if (stack->n == 0) {
        for (size_t k = 0; k < cur->n; k++) {
            const cand_t *t = &cands[cur->v[k]];
            if (t->code_points[depth] != 0 || t->partial.n_remain != 0) u32_push(rejects, cur->v[k]);
        }
        return 0;
    }
    const gel *pos = stack->p[stack->n - 1];
    if (pos->type == GR_TOKEN || pos->type == GR_TOKEN_NOT) {
        for (size_t k = 0; k < cur->n; k++) {
            const cand_t *t = &cands[cur->v[k]];
            if (depth > 0) {
                if (t->code_points[depth] != 0 || t->partial.n_remain != 0) u32_push(rejects, cur->v[k]);
            } else if (t->partial.n_remain < 0 || !match_token(pos, t->id, NULL)) {
                u32_push(rejects, cur->v[k]);
            }
        }
        return 0;
    }
    for (size_t k = 0; k < cur->n; k++) {
        const cand_t *t = &cands[cur->v[k]];
        if (t->opaque) {
            u32_push(rejects, cur->v[k]);
        } else if (t->code_points[depth] == 0) {
            if (t->partial.n_remain != 0 && !match_partial_char(pos, t->partial)) u32_push(rejects, cur->v[k]);
        } else if (match_char(pos, t->code_points[depth], NULL)) {
            u32_push(next, cur->v[k]);
        } else {
            u32_push(rejects, cur->v[k]);
        }
    }
    const gel *after;
    match_char(pos, 0, &after);
    gstack sa = stack_copy(stack, stack->n - 1);
    if (!is_end_of_sequence(after)) stack_push(&sa, after);
    advance_stack(R, &sa, next_stacks);
    free(sa.p);
    return 1;
}

static u32s reject_candidates(const rules_t *R, const gstacks *stacks, const cand_t *cands, size_t n_cands) {
    typedef struct {
        gstacks stacks;
        int own;
        size_t i;
        u32s cur;
        u32s rejects;
    } level;
    level *lv = NULL;
    size_t n_lv = 0, cap_lv = 0;
    lv = grow(lv, &cap_lv, 1, sizeof(level));
    lv[0] = (level){*stacks, 0, 0, {0}, {0}};
    for (size_t i = 0; i < n_cands; i++) u32_push(&lv[0].cur, (uint32_t)i);
    n_lv = 1;
    for (;;) {
        level *L = &lv[n_lv - 1];
        if (L->i == L->stacks.n || L->cur.n == 0) {
            if (n_lv == 1) break;
            level *parent = &lv[n_lv - 2];
            for (size_t k = 0; k < L->cur.n; k++) u32_push(&parent->rejects, L->cur.v[k]);
            free(L->cur.v), free(L->rejects.v);
            if (L->own) stacks_free(&L->stacks);
            n_lv--;
            free(parent->cur.v);
            parent->cur = parent->rejects;
            parent->rejects = (u32s){0};
            parent->i++;
            continue;
        }
        u32s rejects = {0}, next = {0};
        gstacks next_stacks = {0};
        if (!reject_step(R, &L->stacks.s[L->i], cands, n_lv - 1, &L->cur, &rejects, &next, &next_stacks)) {
            free(L->cur.v);
            L->cur = rejects;
            L->i++;
            free(next.v);
            stacks_free(&next_stacks);
            continue;
        }
        free(L->rejects.v);
        L->rejects = rejects;
        lv = grow(lv, &cap_lv, n_lv + 1, sizeof(level));
        lv[n_lv++] = (level){next_stacks, 1, 0, next, {0}};
    }
    u32s out = lv[0].cur;
    free(lv[0].rejects.v);
    free(lv);
    return out;
}

static void rules_release(rules_t *R) {
    if (!R || --R->refs > 0) return;
    for (size_t i = 0; i < R->n; i++) free(R->r[i].e);
    free(R->r);
    free(R->opaque);
    free(R);
}

ag_grammar *ag_grammar_new(const ag_grammar_vocab *v, const char *gbnf, const char *root, int lazy, const char *const *patterns, size_t n_patterns,
                           const int32_t *trigger_tokens, size_t n_trigger_tokens, char *why, size_t why_len) {
    parser_t P = {0};
    P.vocab = v;
    if (parse(&P, gbnf) != 0 || P.n_rules == 0) {
        say(why, why_len, "failed to parse grammar: %s", P.err[0] ? P.err : "no rules");
        parser_free(&P);
        return NULL;
    }
    size_t start = SIZE_MAX;
    for (size_t i = 0; i < P.n_names; i++)
        if (!strcmp(P.names[i], root)) { start = i; break; }
    if (start == SIZE_MAX) {
        say(why, why_len, "grammar does not contain a '%s' symbol", root);
        parser_free(&P);
        return NULL;
    }
    rules_t *R = calloc(1, sizeof(*R));
    R->refs = 1;
    R->r = P.rules, R->n = P.n_rules;
    P.rules = NULL, P.n_rules = 0;
    parser_free(&P);
    left_factor(R);
    uint8_t *visited = calloc(R->n, 1), *in_progress = calloc(R->n, 1), *may_be_empty = calloc(R->n, 1);
    int rc = 0;
    size_t bad = 0;
    for (size_t i = 0; i < R->n && rc == 0; i++)
        if (!visited[i] && (rc = detect_left_recursion(R, i, visited, in_progress, may_be_empty, 0)) != 0) bad = i;
    free(visited), free(in_progress), free(may_be_empty);
    if (rc) {
        if (rc > 0) say(why, why_len, "unsupported grammar, left recursion detected for nonterminal at index %zu", bad);
        else say(why, why_len, "unsupported grammar: grammar rules are chained more than %d levels deep", GRAMMAR_RECURSIVE_LIMIT);
        rules_release(R);
        return NULL;
    }
    ag_grammar *g = calloc(1, sizeof(*g));
    g->vocab = v;
    g->rules = R;
    const gel *pos = R->r[start].e;
    for (;;) {
        gstack s = {0};
        if (!is_end_of_sequence(pos)) stack_push(&s, pos);
        advance_stack(R, &s, &g->stacks);
        free(s.p);
        while (!is_end_of_sequence(pos)) pos++;
        if (pos->type == GR_ALT) pos++;
        else break;
    }
    g->lazy = g->awaiting_trigger = lazy;
    if (n_trigger_tokens) {
        g->trigger_tokens = malloc(sizeof(int32_t) * n_trigger_tokens);
        memcpy(g->trigger_tokens, trigger_tokens, sizeof(int32_t) * n_trigger_tokens);
        g->n_trigger_tokens = n_trigger_tokens;
    }
    if (n_patterns) {
        g->patterns = calloc(n_patterns, sizeof(ag_regex *));
        g->pattern_src = calloc(n_patterns, sizeof(char *));
        for (size_t i = 0; i < n_patterns; i++) {
            char rwhy[160];
            g->pattern_src[i] = strdup(patterns[i]);
            if (!(g->patterns[i] = ag_regex_new(patterns[i], rwhy, sizeof(rwhy)))) {
                say(why, why_len, "the trigger pattern %s is not one this engine reads: %s", patterns[i], rwhy);
                g->n_patterns = i + 1;
                ag_grammar_free(g);
                return NULL;
            }
        }
        g->n_patterns = n_patterns;
    }
    opaque_tokens(R);
    return g;
}

ag_grammar *ag_grammar_clone(const ag_grammar *g) {
    ag_grammar *c = calloc(1, sizeof(*c));
    *c = *g;
    c->rules->refs++;
    c->stacks = stacks_copy(&g->stacks);
    c->trigger_buffer = g->trigger_len ? strndup(g->trigger_buffer, g->trigger_len) : NULL;
    c->trigger_cap = g->trigger_len ? g->trigger_len + 1 : 0;
    c->trigger_pos = NULL, c->cap_trigger_pos = 0, c->n_trigger_pos = 0;
    if (g->n_trigger_pos) {
        c->trigger_pos = grow(NULL, &c->cap_trigger_pos, g->n_trigger_pos, sizeof(*g->trigger_pos));
        memcpy(c->trigger_pos, g->trigger_pos, sizeof(*g->trigger_pos) * g->n_trigger_pos);
        c->n_trigger_pos = g->n_trigger_pos;
    }
    if (g->n_trigger_tokens) {
        c->trigger_tokens = malloc(sizeof(int32_t) * g->n_trigger_tokens);
        memcpy(c->trigger_tokens, g->trigger_tokens, sizeof(int32_t) * g->n_trigger_tokens);
    }
    if (g->n_patterns) {
        c->patterns = calloc(g->n_patterns, sizeof(ag_regex *));
        c->pattern_src = calloc(g->n_patterns, sizeof(char *));
        for (size_t i = 0; i < g->n_patterns; i++) {
            c->pattern_src[i] = strdup(g->pattern_src[i]);
            c->patterns[i] = ag_regex_new(g->pattern_src[i], NULL, 0);
        }
    }
    return c;
}

void ag_grammar_free(ag_grammar *g) {
    if (!g) return;
    rules_release(g->rules);
    stacks_free(&g->stacks);
    free(g->trigger_buffer);
    free(g->trigger_pos);
    free(g->trigger_tokens);
    for (size_t i = 0; i < g->n_patterns; i++) {
        ag_regex_free(g->patterns[i]);
        free(g->pattern_src[i]);
    }
    free(g->patterns);
    free(g->pattern_src);
    free(g);
}

int ag_grammar_awaiting(const ag_grammar *g) { return g->awaiting_trigger; }

void ag_grammar_apply(const ag_grammar *g, const int32_t *ids, float *logits, size_t n) {
    if (g->awaiting_trigger) return;
    int allow_eog = 0;
    for (size_t i = 0; i < g->stacks.n; i++)
        if (g->stacks.s[i].n == 0) { allow_eog = 1; break; }
    cand_t *cands = malloc(sizeof(cand_t) * (n ? n : 1));
    uint32_t **decoded = malloc(sizeof(uint32_t *) * (n ? n : 1));
    size_t nc = 0;
    for (size_t i = 0; i < n; i++) {
        const int32_t id = ids[i];
        const char *piece = id >= 0 && id < g->vocab->n ? g->vocab->piece[id] : "";
        if (id >= 0 && id < g->vocab->n && g->vocab->eog[id]) {
            if (!allow_eog) logits[i] = -INFINITY;
        } else if (piece[0] == 0) {
            logits[i] = -INFINITY;
        } else {
            partial_utf8 end;
            size_t ncp;
            decoded[nc] = decode_utf8_partial(piece, g->partial, &end, &ncp);
            cands[nc] = (cand_t){i, decoded[nc], end, id, is_opaque(g, id)};
            nc++;
        }
    }
    if (nc) {
        u32s rej = reject_candidates(g->rules, &g->stacks, cands, nc);
        for (size_t k = 0; k < rej.n; k++) logits[cands[rej.v[k]].index] = -INFINITY;
        free(rej.v);
    }
    for (size_t i = 0; i < nc; i++) free(decoded[i]);
    free(decoded);
    free(cands);
}

int ag_grammar_takes(const ag_grammar *g, int32_t id) {
    float l = 1.0f;
    ag_grammar_apply(g, &id, &l, 1);
    return l != -INFINITY;
}

static int accept_token(ag_grammar *g, int32_t token, const char *piece, char *why, size_t why_len) {
    partial_utf8 end;
    size_t ncp;
    uint32_t *cp = decode_utf8_partial(piece, g->partial, &end, &ncp);
    if (end.n_remain < 0) {
        say(why, why_len, "Invalid UTF-8 continuation in piece: %s (%d)", piece, token);
        free(cp);
        return -1;
    }
    const int opaque = is_opaque(g, token);
    gstacks stacks_new = {0};
    for (size_t si = 0; si < g->stacks.n; si++) {
        const gstack *stack = &g->stacks.s[si];
        if (stack->n == 0) continue;
        const gel *pos = stack->p[stack->n - 1];
        if (pos->type == GR_TOKEN || pos->type == GR_TOKEN_NOT) {
            const gel *after;
            if (match_token(pos, token, &after)) {
                gstack ns = stack_copy(stack, stack->n - 1);
                if (!is_end_of_sequence(after)) stack_push(&ns, after);
                advance_stack(g->rules, &ns, &stacks_new);
                free(ns.p);
            }
        } else if (!opaque) {
            gstacks current = {0};
            stacks_push(&current, stack_copy(stack, stack->n));
            for (size_t k = 0; k + 1 < ncp; k++) {
                gstacks next = {0};
                for (size_t c = 0; c < current.n; c++) accept_chr(g->rules, &current.s[c], cp[k], &next);
                stacks_free(&current);
                current = next;
                if (current.n == 0) break;
            }
            for (size_t c = 0; c < current.n; c++)
                if (!stacks_has(&stacks_new, &current.s[c])) stacks_push(&stacks_new, stack_copy(&current.s[c], current.s[c].n));
            stacks_free(&current);
        }
    }
    free(cp);
    stacks_free(&g->stacks);
    g->stacks = stacks_new;
    g->partial = end;
    if (g->stacks.n == 0) {
        say(why, why_len, "Unexpected empty grammar stack after accepting piece: %s (%d)", piece, token);
        return -1;
    }
    return 0;
}

int ag_grammar_accept_str(ag_grammar *g, const char *text, char *why, size_t why_len) {
    partial_utf8 end;
    size_t ncp;
    uint32_t *cp = decode_utf8_partial(text, g->partial, &end, &ncp);
    for (size_t k = 0; k + 1 < ncp; k++) {
        gstacks next = {0};
        for (size_t i = 0; i < g->stacks.n; i++) accept_chr(g->rules, &g->stacks.s[i], cp[k], &next);
        stacks_free(&g->stacks);
        g->stacks = next;
    }
    free(cp);
    g->partial = end;
    if (g->stacks.n == 0) {
        say(why, why_len, "Unexpected empty grammar stack after accepting piece: %s", text);
        return -1;
    }
    return 0;
}

int ag_grammar_accept(ag_grammar *g, int32_t token, char *why, size_t why_len) {
    const char *piece = token >= 0 && token < g->vocab->n ? g->vocab->piece[token] : "";
    if (g->awaiting_trigger) {
        for (size_t i = 0; i < g->n_trigger_tokens; i++)
            if (g->trigger_tokens[i] == token) {
                g->awaiting_trigger = 0;
                g->trigger_len = 0;
                return accept_token(g, token, piece, why, why_len);
            }
        const size_t plen = strlen(piece);
        g->trigger_pos = grow(g->trigger_pos, &g->cap_trigger_pos, g->n_trigger_pos + 1, sizeof(*g->trigger_pos));
        g->trigger_pos[g->n_trigger_pos].tok = token;
        g->trigger_pos[g->n_trigger_pos].start = g->trigger_len;
        g->trigger_pos[g->n_trigger_pos].end = g->trigger_len + plen;
        g->n_trigger_pos++;
        g->trigger_buffer = grow(g->trigger_buffer, &g->trigger_cap, g->trigger_len + plen + 1, 1);
        memcpy(g->trigger_buffer + g->trigger_len, piece, plen);
        g->trigger_len += plen;
        g->trigger_buffer[g->trigger_len] = 0;
        for (size_t p = 0; p < g->n_patterns; p++) {
            const size_t start = ag_regex_trigger_find(g->patterns[p], g->pattern_src[p], g->trigger_buffer, g->trigger_len);
            if (start == SIZE_MAX) continue;
            g->awaiting_trigger = 0;
            int rc = 0;
            for (size_t k = 0; k < g->n_trigger_pos && rc == 0; k++) {
                const size_t ts = g->trigger_pos[k].start, te = g->trigger_pos[k].end;
                if (te <= start) continue;
                const size_t ps = ts < start ? start : ts;
                char *sub = strndup(g->trigger_buffer + ps, te - ps);
                rc = accept_token(g, g->trigger_pos[k].tok, sub, why, why_len);
                free(sub);
            }
            g->trigger_len = 0;
            g->n_trigger_pos = 0;
            return rc;
        }
        return 0;
    }
    if (token >= 0 && token < g->vocab->n && g->vocab->eog[token]) {
        for (size_t i = 0; i < g->stacks.n; i++)
            if (g->stacks.s[i].n == 0) return 0;
        say(why, why_len, "the grammar does not end where the words did");
        return -1;
    }
    return accept_token(g, token, piece, why, why_len);
}
