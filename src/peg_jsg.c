#include <limits.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "peg.h"

char *jfmt(jarena *a, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    char *s = jarena_alloc(a, (size_t)(n > 0 ? n : 0) + 1);
    vsnprintf(s, (size_t)(n > 0 ? n : 0) + 1, fmt, ap2);
    va_end(ap2);
    return s;
}

typedef struct { char *s; size_t n, cap; } sbuf;
static void sb_add(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t c = b->cap ? b->cap : 64;
        while (c < b->n + n + 1) c *= 2;
        b->s = realloc(b->s, c);
        b->cap = c;
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}
static void sb_str(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_chr(sbuf *b, char c) { sb_add(b, &c, 1); }
static void sb_int(sbuf *b, long long v) {
    char t[32];
    sb_str(b, (snprintf(t, sizeof(t), "%lld", v), t));
}
static char *sb_take(sbuf *b, jarena *a) {
    char *s = jarena_strndup(a, b->s ? b->s : "", b->n);
    free(b->s);
    *b = (sbuf){0};
    return s;
}

static char *build_repetition(jarena *a, const char *item_rule, int min_items, int max_items, const char *separator_rule) {
    const int has_max = max_items != INT_MAX;
    if (max_items == 0) return jfmt(a, "%s", "");
    if (min_items == 0 && max_items == 1) return jfmt(a, "%s?", item_rule);
    if (!separator_rule || !*separator_rule) {
        if (min_items == 1 && !has_max) return jfmt(a, "%s+", item_rule);
        if (min_items == 0 && !has_max) return jfmt(a, "%s*", item_rule);
        if (has_max) return jfmt(a, "%s{%d,%d}", item_rule, min_items, max_items);
        return jfmt(a, "%s{%d,}", item_rule, min_items);
    }
    char *result = jfmt(a, "%s %s", item_rule,
                        build_repetition(a, jfmt(a, "(%s %s)", separator_rule, item_rule), min_items == 0 ? 0 : min_items - 1, has_max ? max_items - 1 : max_items, ""));
    if (min_items == 0) result = jfmt(a, "(%s)?", result);
    return result;
}

static void digit_range(sbuf *out, char from, char to) {
    sb_chr(out, '[');
    if (from == to) sb_chr(out, from);
    else sb_chr(out, from), sb_chr(out, '-'), sb_chr(out, to);
    sb_chr(out, ']');
}
static void more_digits(sbuf *out, int min_digits, int max_digits) {
    sb_str(out, "[0-9]");
    if (min_digits == max_digits && min_digits == 1) return;
    sb_chr(out, '{');
    sb_int(out, min_digits);
    if (max_digits != min_digits) {
        sb_chr(out, ',');
        if (max_digits != INT_MAX) sb_int(out, max_digits);
    }
    sb_chr(out, '}');
}
static void repeat_char(char *dst, char c, size_t n) { memset(dst, c, n), dst[n] = 0; }

static void uniform_range(sbuf *out, const char *from, size_t fl, const char *to, size_t tl) {
    size_t i = 0;
    while (i < fl && i < tl && from[i] == to[i]) i++;
    if (i > 0) { sb_chr(out, '"'); sb_add(out, from, i); sb_chr(out, '"'); }
    if (i < fl && i < tl) {
        if (i > 0) sb_chr(out, ' ');
        const size_t sub_len = fl - i - 1;
        if (sub_len > 0) {
            const char *from_sub = from + i + 1, *to_sub = to + i + 1;
            const size_t to_sub_len = tl - i - 1;
            char *zeros = malloc(sub_len + 1), *nines = malloc(sub_len + 1);
            repeat_char(zeros, '0', sub_len), repeat_char(nines, '9', sub_len);
            int to_reached = 0;
            sb_chr(out, '(');
            if (!memcmp(from_sub, zeros, sub_len)) {
                digit_range(out, from[i], (char)(to[i] - 1));
                sb_chr(out, ' ');
                more_digits(out, (int)sub_len, (int)sub_len);
            } else {
                sb_chr(out, '['), sb_chr(out, from[i]), sb_str(out, "] (");
                uniform_range(out, from_sub, sub_len, nines, sub_len);
                sb_chr(out, ')');
                if (from[i] < to[i] - 1) {
                    sb_str(out, " | ");
                    if (to_sub_len == sub_len && !memcmp(to_sub, nines, sub_len)) {
                        digit_range(out, (char)(from[i] + 1), to[i]);
                        to_reached = 1;
                    } else {
                        digit_range(out, (char)(from[i] + 1), (char)(to[i] - 1));
                    }
                    sb_chr(out, ' ');
                    more_digits(out, (int)sub_len, (int)sub_len);
                }
            }
            if (!to_reached) {
                sb_str(out, " | ");
                digit_range(out, to[i], to[i]);
                sb_chr(out, ' ');
                uniform_range(out, zeros, sub_len, to_sub, to_sub_len);
            }
            sb_chr(out, ')');
            free(zeros), free(nines);
        } else {
            sb_chr(out, '['), sb_chr(out, from[i]), sb_chr(out, '-'), sb_chr(out, to[i]), sb_chr(out, ']');
        }
    }
}

static int build_min_max_int(int64_t min_value, int64_t max_value, sbuf *out, int decimals_left, int top_level) {
    const int has_min = min_value != INT64_MIN, has_max = max_value != INT64_MAX;
    if (has_min && has_max) {
        if (min_value < 0 && max_value < 0) {
            sb_str(out, "\"-\" (");
            build_min_max_int(-max_value, -min_value, out, decimals_left, 1);
            sb_chr(out, ')');
            return 0;
        }
        if (min_value < 0) {
            sb_str(out, "\"-\" (");
            build_min_max_int(0, -min_value, out, decimals_left, 1);
            sb_str(out, ") | ");
            min_value = 0;
        }
        char min_s[48], max_s[48];
        snprintf(min_s, sizeof(min_s), "%lld", (long long)min_value);
        snprintf(max_s, sizeof(max_s), "%lld", (long long)max_value);
        const size_t min_digits = strlen(min_s), max_digits = strlen(max_s);
        for (size_t digits = min_digits; digits < max_digits; digits++) {
            char nines[48];
            repeat_char(nines, '9', digits);
            uniform_range(out, min_s, strlen(min_s), nines, digits);
            min_s[0] = '1';
            repeat_char(min_s + 1, '0', digits);
            sb_str(out, " | ");
        }
        uniform_range(out, min_s, strlen(min_s), max_s, strlen(max_s));
        return 0;
    }
    const int less_decimals = decimals_left - 1 > 1 ? decimals_left - 1 : 1;
    if (has_min) {
        if (min_value < 0) {
            sb_str(out, "\"-\" (");
            build_min_max_int(INT64_MIN, -min_value, out, decimals_left, 0);
            sb_str(out, ") | [0] | [1-9] ");
            more_digits(out, 0, decimals_left - 1);
        } else if (min_value == 0) {
            if (top_level) {
                sb_str(out, "[0] | [1-9] ");
                more_digits(out, 0, less_decimals);
            } else {
                more_digits(out, 1, decimals_left);
            }
        } else if (min_value <= 9) {
            const char c = (char)('0' + min_value), range_start = top_level ? '1' : '0';
            if (c > range_start) {
                digit_range(out, range_start, (char)(c - 1));
                sb_chr(out, ' ');
                more_digits(out, 1, less_decimals);
                sb_str(out, " | ");
            }
            digit_range(out, c, '9');
            sb_chr(out, ' ');
            more_digits(out, 0, less_decimals);
        } else {
            char min_s[48];
            snprintf(min_s, sizeof(min_s), "%lld", (long long)min_value);
            const int len = (int)strlen(min_s);
            const char c = min_s[0];
            if (c > '1') {
                digit_range(out, top_level ? '1' : '0', (char)(c - 1));
                sb_chr(out, ' ');
                more_digits(out, len, less_decimals);
                sb_str(out, " | ");
            }
            digit_range(out, c, c);
            sb_str(out, " (");
            build_min_max_int(strtoll(min_s + 1, NULL, 10), INT64_MAX, out, less_decimals, 0);
            sb_chr(out, ')');
            if (c < '9') {
                sb_str(out, " | ");
                digit_range(out, (char)(c + 1), '9');
                sb_chr(out, ' ');
                more_digits(out, len - 1, less_decimals);
            }
        }
        return 0;
    }
    if (has_max) {
        if (max_value >= 0) {
            if (top_level) {
                sb_str(out, "\"-\" [1-9] ");
                more_digits(out, 0, less_decimals);
                sb_str(out, " | ");
            }
            build_min_max_int(0, max_value, out, decimals_left, 1);
        } else {
            sb_str(out, "\"-\" (");
            build_min_max_int(-max_value, INT64_MAX, out, decimals_left, 0);
            sb_chr(out, ')');
        }
        return 0;
    }
    return -1;
}

static const char *SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

typedef struct { const char *name, *content, *deps[7]; } builtin;
static const builtin PRIMITIVE_RULES[] = {
    {"boolean", "(\"true\" | \"false\")", {NULL}},
    {"decimal-part", "[0-9]{1,16}", {NULL}},
    {"integral-part", "[0] | [1-9] [0-9]{0,15}", {NULL}},
    {"number", "(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", {"integral-part", "decimal-part", NULL}},
    {"integer", "(\"-\"? integral-part)", {"integral-part", NULL}},
    {"value", "object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null", NULL}},
    {"object", "\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", {"string", "value", NULL}},
    {"array", "\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value", NULL}},
    {"uuid", "\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", {NULL}},
    {"char", "[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {NULL}},
    {"string", "\"\\\"\" char* \"\\\"\"", {"char", NULL}},
    {"null", "\"null\"", {NULL}},
};
static const builtin STRING_FORMAT_RULES[] = {
    {"date", "[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {NULL}},
    {"time", "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {NULL}},
    {"date-time", "date \"T\" time", {"date", "time", NULL}},
    {"date-string", "\"\\\"\" date \"\\\"\"", {"date", NULL}},
    {"time-string", "\"\\\"\" time \"\\\"\"", {"time", NULL}},
    {"date-time-string", "\"\\\"\" date-time \"\\\"\"", {"date-time", NULL}},
};
#define N_OF(x) (sizeof(x) / sizeof(*(x)))

static const builtin *primitive(const char *name) {
    for (size_t i = 0; i < N_OF(PRIMITIVE_RULES); i++)
        if (!strcmp(PRIMITIVE_RULES[i].name, name)) return &PRIMITIVE_RULES[i];
    return NULL;
}
static const builtin *string_format(const char *name) {
    for (size_t i = 0; i < N_OF(STRING_FORMAT_RULES); i++)
        if (!strcmp(STRING_FORMAT_RULES[i].name, name)) return &STRING_FORMAT_RULES[i];
    return NULL;
}
static int is_reserved_name(const char *name) { return !strcmp(name, "root") || primitive(name) || string_format(name); }

char *gbnf_format_literal(jarena *a, const char *literal, size_t n) {
    sbuf b = {0};
    sb_chr(&b, '"');
    for (size_t i = 0; i < n; i++) {
        const char c = literal[i];
        if (c == '\r') sb_str(&b, "\\r");
        else if (c == '\n') sb_str(&b, "\\n");
        else if (c == '"') sb_str(&b, "\\\"");
        else if (c == '\\') sb_str(&b, "\\\\");
        else sb_chr(&b, c);
    }
    sb_chr(&b, '"');
    return sb_take(&b, a);
}
static char *format_literal(jarena *a, const char *s) { return gbnf_format_literal(a, s, strlen(s)); }

char *gbnf_format_rule_name(jarena *a, const char *name) {
    sbuf b = {0};
    int in_invalid = 0;
    for (const char *p = name; *p; p++) {
        const char c = *p;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
            sb_chr(&b, c);
            in_invalid = 0;
        } else if (!in_invalid) {
            sb_chr(&b, '-');
            in_invalid = 1;
        }
    }
    return sb_take(&b, a);
}

static size_t gbnf_escape_length(const char *pattern, size_t len, size_t pos) {
    if (pos + 1 >= len || pattern[pos] != '\\') return 0;
    size_t n_hex = 0;
    switch (pattern[pos + 1]) {
        case 'x': n_hex = 2; break;
        case 'u': n_hex = 4; break;
        case 'U': n_hex = 8; break;
        case 't': case 'r': case 'n': case '\\': case '"': case '[': case ']': case '-': return 2;
        default: return 0;
    }
    if (pos + 2 + n_hex > len) return 0;
    for (size_t i = pos + 2; i < pos + 2 + n_hex; i++) {
        const char h = pattern[i];
        if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return 0;
    }
    return 2 + n_hex;
}

static int in_set(const char *set, char c) { return c && strchr(set, c) != NULL; }
#define NON_LITERAL_SET "|.()[]{}*+?^$"
#define ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS "^$.[]()|{}*+?"

typedef struct { const char **v; int n, cap; } strs;
static void strs_push(strs *s, const char *x) {
    if (s->n == s->cap) { s->cap = s->cap ? s->cap * 2 : 8; s->v = realloc(s->v, sizeof(char *) * (size_t)s->cap); }
    s->v[s->n++] = x;
}
static int strs_has(const strs *s, const char *x) {
    for (int i = 0; i < s->n; i++)
        if (!strcmp(s->v[i], x)) return 1;
    return 0;
}
static void strs_del(strs *s, const char *x) {
    for (int i = 0; i < s->n; i++)
        if (!strcmp(s->v[i], x)) { memmove(s->v + i, s->v + i + 1, sizeof(char *) * (size_t)(s->n - i - 1)); s->n--; return; }
}
static char *strs_join(jarena *a, const strs *s, const char *sep) {
    sbuf b = {0};
    for (int i = 0; i < s->n; i++) {
        if (i) sb_str(&b, sep);
        sb_str(&b, s->v[i]);
    }
    return sb_take(&b, a);
}

struct jsg {
    jarena *a;
    int dotall;
    const char **rn, **rv;
    int n_rules, cap_rules;
    strs resolving, errors, warnings;
    int depth;
    jmp_buf *fatal;
    char fatal_why[512];
    int failed;
    jmp_buf *pat;
    int pat_kind;
    char pat_msg[256];
};

static void fatal(jsg *c, const char *fmt, ...) __attribute__((noreturn, format(printf, 2, 3)));
static void fatal(jsg *c, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->fatal_why, sizeof(c->fatal_why), fmt, ap);
    va_end(ap);
    c->failed = 1;
    longjmp(*c->fatal, 1);
}
static void pattern_fail(jsg *c, int kind, const char *fmt, ...) __attribute__((noreturn, format(printf, 3, 4)));
static void pattern_fail(jsg *c, int kind, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->pat_msg, sizeof(c->pat_msg), fmt, ap);
    va_end(ap);
    c->pat_kind = kind;
    longjmp(*c->pat, 1);
}

static int rule_find(const jsg *c, const char *name, int *at) {
    int lo = 0, hi = c->n_rules;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const int k = strcmp(c->rn[mid], name);
        if (k == 0) { *at = mid; return 1; }
        if (k < 0) lo = mid + 1;
        else hi = mid;
    }
    *at = lo;
    return 0;
}
static const char *rule_get(const jsg *c, const char *name) {
    int at;
    return rule_find(c, name, &at) ? c->rv[at] : NULL;
}
static void rule_set(jsg *c, const char *name, const char *rule) {
    int at;
    if (rule_find(c, name, &at)) { c->rv[at] = rule; return; }
    if (c->n_rules == c->cap_rules) {
        c->cap_rules = c->cap_rules ? c->cap_rules * 2 : 32;
        c->rn = realloc(c->rn, sizeof(char *) * (size_t)c->cap_rules);
        c->rv = realloc(c->rv, sizeof(char *) * (size_t)c->cap_rules);
    }
    memmove(c->rn + at + 1, c->rn + at, sizeof(char *) * (size_t)(c->n_rules - at));
    memmove(c->rv + at + 1, c->rv + at, sizeof(char *) * (size_t)(c->n_rules - at));
    c->rn[at] = name, c->rv[at] = rule;
    c->n_rules++;
}

jsg *jsg_new(jarena *a, int dotall) {
    jsg *c = jarena_alloc(a, sizeof(jsg));
    c->a = a;
    c->dotall = dotall;
    rule_set(c, "space", SPACE_RULE);
    return c;
}

static void jsg_release(jsg *c) {
    free(c->rn), free(c->rv), free(c->resolving.v), free(c->errors.v), free(c->warnings.v);
    c->rn = c->rv = NULL, c->n_rules = c->cap_rules = 0;
}

const char *jsg_add_rule(jsg *c, const char *name, const char *rule) {
    const char *esc = gbnf_format_rule_name(c->a, name);
    const char *have = rule_get(c, esc);
    if (!have || !strcmp(have, rule)) {
        rule_set(c, esc, jarena_strndup(c->a, rule, strlen(rule)));
        return esc;
    }
    for (int i = 0;; i++) {
        const char *key = jfmt(c->a, "%s%d", esc, i);
        const char *h = rule_get(c, key);
        if (!h || !strcmp(h, rule)) {
            rule_set(c, key, jarena_strndup(c->a, rule, strlen(rule)));
            return key;
        }
    }
}

static const char *add_primitive(jsg *c, const char *name, const builtin *rule) {
    const char *n = jsg_add_rule(c, name, rule->content);
    for (int d = 0; rule->deps[d]; d++) {
        const char *dep = rule->deps[d];
        const builtin *it = primitive(dep);
        if (!it) it = string_format(dep);
        if (!it) { strs_push(&c->errors, jfmt(c->a, "Rule %s not known", dep)); continue; }
        if (!rule_get(c, dep)) add_primitive(c, dep, it);
    }
    return n;
}

static const char *visit(jsg *c, const sch *s, const char *name);

static const char *sub_of(jsg *c, const char *name, const char *suffix) { return jfmt(c->a, "%s%s%s", name, *name ? "-" : "", suffix); }

static const char *generate_union_rule(jsg *c, const char *name, sch *const *alts, int n) {
    strs rules = {0};
    for (int i = 0; i < n; i++) strs_push(&rules, visit(c, alts[i], jfmt(c->a, "%s%s%d", name, *name ? "-" : "alternative-", i)));
    char *r = strs_join(c->a, &rules, " | ");
    free(rules.v);
    return r;
}

static const char *json_dump(jsg *c, const jv *v) {
    size_t n;
    char *d = jv_dump(c->a, v, &n);
    return jarena_strndup(c->a, d, n);
}
static const char *generate_constant_rule(jsg *c, const jv *value) { return format_literal(c->a, json_dump(c, value)); }

typedef struct { const char *s; int lit; } lor;
typedef struct { lor *v; int n, cap; } lors;
static void lors_push(lors *l, const char *s, int lit) {
    if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 8; l->v = realloc(l->v, sizeof(lor) * (size_t)l->cap); }
    l->v[l->n++] = (lor){s, lit};
}

typedef struct {
    jsg *c;
    const char *p;
    size_t i, length;
    int paren_depth;
    const char *name;
    strs sub_keys, sub_ids;
    lors *open[COMMON_RECURSIVE_LIMIT + 2];
    int n_open;
} pat_t;

static const char *to_rule(jarena *a, lor ls) { return ls.lit ? jfmt(a, "\"%s\"", ls.s) : ls.s; }

static lor join_seq(pat_t *P, lors *seq) {
    jarena *a = P->c->a;
    lors ret = {0};
    sbuf literal = {0};
    for (int k = 0; k < seq->n; k++) {
        if (seq->v[k].lit) {
            sb_str(&literal, seq->v[k].s);
        } else {
            if (literal.n) lors_push(&ret, sb_take(&literal, a), 1);
            lors_push(&ret, seq->v[k].s, 0);
        }
    }
    if (literal.n) lors_push(&ret, sb_take(&literal, a), 1);
    free(literal.s);
    sbuf out = {0};
    for (int k = 0; k < ret.n; k++) {
        if (k) sb_chr(&out, ' ');
        sb_str(&out, to_rule(a, ret.v[k]));
    }
    free(ret.v);
    return (lor){sb_take(&out, a), 0};
}

static lor transform(pat_t *P) {
    jsg *c = P->c;
    jarena *a = c->a;
    lors seq = {0};
    P->open[P->n_open++] = &seq;
    const char *sp = P->p;
    while (P->i < P->length) {
        const char ch = sp[P->i];
        if (ch == '.') {
            lors_push(&seq, jsg_add_rule(c, "dot", c->dotall ? "[\\U00000000-\\U0010FFFF]" : "[^\\x0A\\x0D]"), 0);
            P->i++;
        } else if (ch == '(') {
            P->i++;
            if (P->i < P->length && sp[P->i] == '?') {
                if (P->i + 1 < P->length && sp[P->i + 1] == ':') P->i += 2;
                else pattern_fail(c, 1, "unsupported group syntax");
            }
            if (++P->paren_depth > COMMON_RECURSIVE_LIMIT) pattern_fail(c, 1, "pattern nesting too deep");
            const lor in = transform(P);
            lors_push(&seq, jfmt(a, "(%s)", to_rule(a, in)), 0);
        } else if (ch == ')') {
            P->i++;
            if (P->paren_depth == 0) pattern_fail(c, 2, "unbalanced parentheses");
            P->paren_depth--;
            const lor r = join_seq(P, &seq);
            P->n_open--;
            free(seq.v);
            return r;
        } else if (ch == '^' || ch == '$') {
            pattern_fail(c, 1, "anchor inside the pattern");
        } else if (ch == '[') {
            sbuf sq = {0};
            sb_chr(&sq, ch);
            P->i++;
            while (P->i < P->length && sp[P->i] != ']') {
                if (sp[P->i] == '\\') {
                    const size_t el = gbnf_escape_length(sp, P->length, P->i);
                    if (el == 0) { free(sq.s); pattern_fail(c, 1, "unsupported escape in character class: %.*s", (int)(P->i + 2 <= P->length ? 2 : 1), sp + P->i); }
                    sb_add(&sq, sp + P->i, el);
                    P->i += el;
                } else {
                    sb_chr(&sq, sp[P->i]);
                    P->i++;
                }
            }
            if (P->i >= P->length) { free(sq.s); pattern_fail(c, 2, "unterminated character class"); }
            sb_chr(&sq, ']');
            P->i++;
            lors_push(&seq, sb_take(&sq, a), 0);
        } else if (ch == '|') {
            lors_push(&seq, "|", 0);
            P->i++;
        } else if (ch == '*' || ch == '+' || ch == '?') {
            if (!seq.n) pattern_fail(c, 2, "nothing to repeat");
            seq.v[seq.n - 1] = (lor){jfmt(a, "%s%c", to_rule(a, seq.v[seq.n - 1]), ch), 0};
            P->i++;
        } else if (ch == '{') {
            sbuf cb = {0};
            sb_chr(&cb, ch);
            P->i++;
            while (P->i < P->length && sp[P->i] != '}') sb_chr(&cb, sp[P->i++]);
            if (P->i >= P->length) { free(cb.s); pattern_fail(c, 1, "unterminated curly brackets"); }
            sb_chr(&cb, '}');
            P->i++;
            char *inner = jarena_strndup(a, cb.s + 1, cb.n - 2);
            free(cb.s);
            const char *comma = strchr(inner, ',');
            if (comma && strchr(comma + 1, ',')) pattern_fail(c, 1, "wrong number of values in curly brackets");
            int min_times = 0, max_times = INT_MAX;
            const char *parts[2] = {inner, comma ? comma + 1 : NULL};
            size_t lens[2] = {comma ? (size_t)(comma - inner) : strlen(inner), comma ? strlen(comma + 1) : 0};
            for (int k = 0; k < (comma ? 2 : 1); k++) {
                if (comma && lens[k] == 0) continue;
                char *num = jarena_strndup(a, parts[k], lens[k]), *end;
                const char *q = num;
                while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r' || *q == '\f' || *q == '\v') q++;
                const long v = strtol(q, &end, 10);
                if (end == q || v > INT_MAX || v < INT_MIN) pattern_fail(c, 1, "invalid number in curly brackets");
                if (!comma) min_times = max_times = (int)v;
                else if (k == 0) min_times = (int)v;
                else max_times = (int)v;
            }
            if (!seq.n) pattern_fail(c, 2, "nothing to repeat");
            lor *last = &seq.v[seq.n - 1];
            const char *sub = last->s;
            const int sub_is_literal = last->lit;
            if (!sub_is_literal) {
                int found = -1;
                for (int k = 0; k < P->sub_keys.n; k++)
                    if (!strcmp(P->sub_keys.v[k], sub)) { found = k; break; }
                if (found < 0) {
                    strs_push(&P->sub_keys, sub);
                    strs_push(&P->sub_ids, "");
                    found = P->sub_keys.n - 1;
                }
                if (!*P->sub_ids.v[found]) P->sub_ids.v[found] = jsg_add_rule(c, jfmt(a, "%s-%d", P->name, P->sub_keys.n), sub);
                sub = P->sub_ids.v[found];
            }
            last->s = build_repetition(a, sub_is_literal ? jfmt(a, "\"%s\"", sub) : sub, min_times, max_times, "");
            last->lit = 0;
        } else {
            sbuf literal = {0};
            while (P->i < P->length) {
                if (sp[P->i] == '\\') {
                    if (P->i == P->length - 1) { free(literal.s); pattern_fail(c, 2, "trailing backslash"); }
                    const char next = sp[P->i + 1];
                    if (in_set(ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS, next)) {
                        P->i++;
                        sb_chr(&literal, sp[P->i]);
                        P->i++;
                    } else {
                        const size_t el = gbnf_escape_length(sp, P->length, P->i);
                        if (el == 0) { free(literal.s); pattern_fail(c, 1, "unsupported escape: %.2s", sp + P->i); }
                        sb_add(&literal, sp + P->i, el);
                        P->i += el;
                    }
                } else if (sp[P->i] == '"') {
                    sb_str(&literal, "\\\"");
                    P->i++;
                } else if (!in_set(NON_LITERAL_SET, sp[P->i]) &&
                           (P->i == P->length - 1 || literal.n == 0 || sp[P->i + 1] == '.' || !in_set(NON_LITERAL_SET, sp[P->i + 1]))) {
                    sb_chr(&literal, sp[P->i]);
                    P->i++;
                } else {
                    break;
                }
            }
            if (!literal.n) { free(literal.s); pattern_fail(c, 1, "unsupported character: %c", ch); }
            lors_push(&seq, sb_take(&literal, a), 1);
        }
    }
    const lor r = join_seq(P, &seq);
    P->n_open--;
    free(seq.v);
    return r;
}

static const char *pattern_to_rule(jsg *c, const char *pattern, const char *name, pat_t *P) {
    const size_t pl = strlen(pattern);
    if (pl < 2 || pattern[0] != '^' || pattern[pl - 1] != '$') pattern_fail(c, 1, "not anchored with '^' and '$'");
    P->p = jarena_strndup(c->a, pattern + 1, pl - 2);
    P->length = pl - 2;
    const lor r = transform(P);
    const char *rule = to_rule(c->a, r);
    if (P->paren_depth != 0) pattern_fail(c, 2, "unbalanced parentheses");
    return jsg_add_rule(c, name, jfmt(c->a, "\"\\\"\" (%s) \"\\\"\"", rule));
}

static const char *visit_pattern(jsg *c, const char *pattern, const char *name) {
    const int n_snap = c->n_rules;
    const char **sn = malloc(sizeof(char *) * (size_t)(n_snap ? n_snap : 1)), **sv = malloc(sizeof(char *) * (size_t)(n_snap ? n_snap : 1));
    memcpy(sn, c->rn, sizeof(char *) * (size_t)n_snap);
    memcpy(sv, c->rv, sizeof(char *) * (size_t)n_snap);
    pat_t P;
    memset(&P, 0, sizeof(P));
    P.c = c, P.name = name;
    jmp_buf here, *outer = c->pat;
    c->pat = &here;
    const char *result;
    if (setjmp(here) == 0) {
        result = pattern_to_rule(c, pattern, name, &P);
    } else {
        for (int k = 0; k < P.n_open; k++) free(P.open[k]->v);
        c->n_rules = n_snap;
        memcpy(c->rn, sn, sizeof(char *) * (size_t)n_snap);
        memcpy(c->rv, sv, sizeof(char *) * (size_t)n_snap);
        if (c->pat_kind == 1) {
            strs_push(&c->warnings, jfmt(c->a, "pattern %s is not supported (%s), accepting any string", pattern, c->pat_msg));
            result = jsg_add_rule(c, name, add_primitive(c, "string", primitive("string")));
        } else {
            strs_push(&c->errors, jfmt(c->a, "Invalid pattern %s: %s", pattern, c->pat_msg));
            result = "";
        }
    }
    c->pat = outer;
    free(sn), free(sv), free(P.sub_keys.v), free(P.sub_ids.v);
    return result;
}

static void not_strings_visit(jsg *c, const ag_trie *trie, size_t idx, int depth, const char *char_rule, sbuf *out) {
    if (depth >= COMMON_RECURSIVE_LIMIT) fatal(c, "JSON schema property name is longer than %d chars", COMMON_RECURSIVE_LIMIT);
    const trie_node *node = &trie->nodes[idx];
    sbuf rejects = {0};
    for (size_t k = 0; k < node->n; k++) {
        char u[4];
        const int ul = common_unicode_cpt_to_utf8(node->e[k].sym.value, u);
        sb_add(&rejects, u, (size_t)ul);
        if (k) sb_str(out, " | ");
        sb_chr(out, '['), sb_add(out, u, (size_t)ul), sb_chr(out, ']');
        const size_t child = node->e[k].child;
        if (trie->nodes[child].n) {
            sb_str(out, " (");
            not_strings_visit(c, trie, child, depth + 1, char_rule, out);
            sb_chr(out, ')');
        } else {
            sb_chr(out, ' '), sb_str(out, char_rule), sb_chr(out, '+');
        }
    }
    if (node->n) {
        sb_str(out, " | [^\""), sb_add(out, rejects.s, rejects.n), sb_str(out, "] "), sb_str(out, char_rule), sb_chr(out, '*');
    }
    free(rejects.s);
}

static const char *not_strings(jsg *c, const strs *strings) {
    ag_trie trie;
    trie_init(&trie);
    for (int i = 0; i < strings->n; i++) trie_insert_word(&trie, strings->v[i], strlen(strings->v[i]));
    const char *char_rule = add_primitive(c, "char", primitive("char"));
    sbuf out = {0};
    sb_str(&out, "[\"] ( ");
    not_strings_visit(c, &trie, 0, 0, char_rule, &out);
    sb_str(&out, " )");
    if (trie.nodes[0].pattern < 0) sb_chr(&out, '?');
    sb_str(&out, " [\"]");
    trie_free(&trie);
    return sb_take(&out, c->a);
}

static const char *resolve_ref(jsg *c, const sch *s) {
    const char *hash = strchr(s->ref, '#');
    const char *fragment = hash ? hash + 1 : s->ref;
    const char *ref_name = jfmt(c->a, "ref%s", gbnf_format_rule_name(c->a, fragment));
    if (!rule_get(c, ref_name) && !strs_has(&c->resolving, s->ref)) {
        if (!s->target) {
            strs_push(&c->errors, jfmt(c->a, "Unresolved $ref %s", s->ref));
            return "";
        }
        strs_push(&c->resolving, s->ref);
        ref_name = visit(c, s->target, ref_name);
        strs_del(&c->resolving, s->ref);
    }
    return ref_name;
}

typedef struct { const char *name; const sch *schema; } prop_t;
typedef struct { strs keys, rules; } kvmap;
static void kv_set(kvmap *m, const char *k, const char *r) {
    for (int i = 0; i < m->keys.n; i++)
        if (!strcmp(m->keys.v[i], k)) { m->rules.v[i] = r; return; }
    strs_push(&m->keys, k);
    strs_push(&m->rules, r);
}
static const char *kv_get(const kvmap *m, const char *k) {
    for (int i = 0; i < m->keys.n; i++)
        if (!strcmp(m->keys.v[i], k)) return m->rules.v[i];
    return "";
}

static const char *build_object_rule(jsg *c, const prop_t *props, int n_props, const strs *required, const char *name, const sch *additional) {
    strs required_props = {0}, optional_props = {0}, prop_names = {0};
    kvmap kv = {{0}, {0}};
    for (int i = 0; i < n_props; i++) {
        const char *prop_name = props[i].name;
        const char *prop_rule_name = visit(c, props[i].schema, sub_of(c, name, prop_name));
        jv *key = jv_str(c->a, prop_name, strlen(prop_name));
        kv_set(&kv, prop_name,
               jsg_add_rule(c, sub_of(c, name, jfmt(c->a, "%s-kv", prop_name)), jfmt(c->a, "%s space \":\" space %s", format_literal(c->a, json_dump(c, key)), prop_rule_name)));
        if (strs_has(required, prop_name)) strs_push(&required_props, prop_name);
        else strs_push(&optional_props, prop_name);
        strs_push(&prop_names, prop_name);
    }
    if (additional) {
        const char *sub_name = sub_of(c, name, "additional");
        const char *value_rule = additional->kind != SK_ANY ? visit(c, additional, jfmt(c->a, "%s-value", sub_name)) : add_primitive(c, "value", primitive("value"));
        const char *key_rule = prop_names.n == 0 ? add_primitive(c, "string", primitive("string"))
                                                 : jsg_add_rule(c, jfmt(c->a, "%s-k", sub_name), not_strings(c, &prop_names));
        kv_set(&kv, "*", jsg_add_rule(c, jfmt(c->a, "%s-kv", sub_name), jfmt(c->a, "%s \":\" space %s", key_rule, value_rule)));
        strs_push(&optional_props, "*");
    }
    const char *result;
    if (required_props.n == 0 && optional_props.n == 0) {
        result = "\"{\" space \"}\"";
    } else {
        sbuf rule = {0};
        sb_str(&rule, "\"{\" space ");
        for (int i = 0; i < required_props.n; i++) {
            if (i > 0) sb_str(&rule, " \",\" space ");
            sb_str(&rule, kv_get(&kv, required_props.v[i]));
        }
        if (optional_props.n) {
            sbuf any = {0};
            for (int i = 0; i < optional_props.n; i++) {
                if (i > 0) sb_str(&any, " | ");
                sb_str(&any, kv_get(&kv, optional_props.v[i]));
            }
            const char *opt = jsg_add_rule(c, sub_of(c, name, "opt"), sb_take(&any, c->a));
            const int most = optional_props.n - (required_props.n ? 0 : 1);
            if (!required_props.n) sb_str(&rule, jfmt(c->a, "( %s", opt));
            if (additional) sb_str(&rule, jfmt(c->a, " ( \",\" space %s )*", opt));
            else if (most) sb_str(&rule, jfmt(c->a, " ( \",\" space %s ){0,%d}", opt, most));
            if (!required_props.n) sb_str(&rule, " )?");
        }
        sb_str(&rule, " space \"}\"");
        result = sb_take(&rule, c->a);
    }
    free(required_props.v), free(optional_props.v), free(prop_names.v), free(kv.keys.v), free(kv.rules.v);
    return result;
}

static const char *visit_primitive(jsg *c, const char *rule_name, const char *type) {
    return add_primitive(c, !strcmp(rule_name, "root") ? "root" : type, primitive(type));
}

typedef struct { const sch *s; int is_required; } leaf_t;

static void all_of_component(jsg *c, const sch *comp, int is_required, int depth, prop_t **props, int *n_props, int *cap_props, strs *required,
                             strs *enum_keys, int **enum_counts, const sch ***leaves, int *n_leaves) {
    if (depth >= COMMON_RECURSIVE_LIMIT) fatal(c, "JSON schema is nested more than %d levels deep", COMMON_RECURSIVE_LIMIT);
    if (comp->kind == SK_REF) {
        if (comp->target) all_of_component(c, comp->target, is_required, depth + 1, props, n_props, cap_props, required, enum_keys, enum_counts, leaves, n_leaves);
    } else if (comp->kind == SK_OBJECT) {
        for (int i = 0; i < comp->n_props; i++) {
            if (*n_props == *cap_props) { *cap_props = *cap_props ? *cap_props * 2 : 8; *props = realloc(*props, sizeof(prop_t) * (size_t)*cap_props); }
            (*props)[(*n_props)++] = (prop_t){comp->props[i].name, comp->props[i].schema};
            if (is_required && !strs_has(required, comp->props[i].name)) strs_push(required, comp->props[i].name);
        }
    } else if (comp->kind == SK_ENUM) {
        for (int i = 0; i < comp->n_values; i++) {
            const char *k = generate_constant_rule(c, comp->values[i]);
            int lo = 0, hi = enum_keys->n, found = -1;
            while (lo < hi) {
                const int mid = (lo + hi) / 2, cmp = strcmp(enum_keys->v[mid], k);
                if (cmp == 0) { found = mid; break; }
                if (cmp < 0) lo = mid + 1;
                else hi = mid;
            }
            if (found >= 0) { (*enum_counts)[found]++; continue; }
            strs_push(enum_keys, k);
            *enum_counts = realloc(*enum_counts, sizeof(int) * (size_t)enum_keys->n);
            memmove(enum_keys->v + lo + 1, enum_keys->v + lo, sizeof(char *) * (size_t)(enum_keys->n - 1 - lo));
            memmove(*enum_counts + lo + 1, *enum_counts + lo, sizeof(int) * (size_t)(enum_keys->n - 1 - lo));
            enum_keys->v[lo] = k, (*enum_counts)[lo] = 1;
        }
    } else if (is_required && comp->kind != SK_ANY) {
        *leaves = realloc(*leaves, sizeof(sch *) * (size_t)(*n_leaves + 1));
        (*leaves)[(*n_leaves)++] = comp;
    }
}

static const char *visit_all_of(jsg *c, const sch *s, const char *name, const char *rule_name) {
    prop_t *props = NULL;
    int n_props = 0, cap_props = 0, n_leaves = 0, *enum_counts = NULL;
    strs required = {0}, enum_keys = {0};
    const sch **leaves = NULL;
    for (int i = 0; i < s->n_kids; i++) {
        if (s->kids[i]->kind == SK_ANY_OF)
            for (int k = 0; k < s->kids[i]->n_kids; k++)
                all_of_component(c, s->kids[i]->kids[k], 0, 0, &props, &n_props, &cap_props, &required, &enum_keys, &enum_counts, &leaves, &n_leaves);
        else
            all_of_component(c, s->kids[i], 1, 0, &props, &n_props, &cap_props, &required, &enum_keys, &enum_counts, &leaves, &n_leaves);
    }
    const char *result = NULL;
    if (enum_keys.n) {
        strs inter = {0};
        for (int i = 0; i < enum_keys.n; i++)
            if (enum_counts[i] == s->n_kids) strs_push(&inter, enum_keys.v[i]);
        if (inter.n) result = jsg_add_rule(c, rule_name, jfmt(c->a, "(%s)", strs_join(c->a, &inter, " | ")));
        free(inter.v);
    }
    if (!result && n_props == 0 && n_leaves) {
        if (n_leaves == 1) {
            result = visit(c, leaves[0], name);
        } else {
            int all_numeric = 1, any_integer = 0;
            int64_t lo = INT64_MIN, hi = INT64_MAX;
            for (int i = 0; i < n_leaves; i++) {
                if (leaves[i]->kind == SK_INTEGER) {
                    any_integer = 1;
                    if (leaves[i]->minimum > lo) lo = leaves[i]->minimum;
                    if (leaves[i]->maximum < hi) hi = leaves[i]->maximum;
                } else if (leaves[i]->kind != SK_NUMBER) {
                    all_numeric = 0;
                }
            }
            if (all_numeric) {
                if (lo > hi) {
                    free(props), free(enum_counts), free(leaves), free(required.v), free(enum_keys.v);
                    fatal(c, "allOf has an empty numeric range");
                }
                if (any_integer) {
                    sch *merged = jarena_alloc(c->a, sizeof(sch));
                    merged->kind = SK_INTEGER, merged->minimum = lo, merged->maximum = hi;
                    result = visit(c, merged, name);
                } else {
                    result = visit(c, leaves[0], name);
                }
            }
        }
    }
    if (!result) result = jsg_add_rule(c, rule_name, build_object_rule(c, props, n_props, &required, name, NULL));
    free(props), free(enum_counts), free(leaves), free(required.v), free(enum_keys.v);
    return result;
}

static const char *visit(jsg *c, const sch *s, const char *name) {
    if (++c->depth > COMMON_RECURSIVE_LIMIT) fatal(c, "JSON schema is nested more than %d levels deep", COMMON_RECURSIVE_LIMIT);
    const char *rule_name = is_reserved_name(name) ? jfmt(c->a, "%s-", name) : !*name ? "root" : name;
    const char *sub_name = jfmt(c->a, "%s%s", name, *name ? "-" : "");
    const char *r = "";
    switch (s->kind) {
        case SK_REF: r = jsg_add_rule(c, rule_name, resolve_ref(c, s)); break;
        case SK_ANY_OF: r = jsg_add_rule(c, rule_name, generate_union_rule(c, name, s->kids, s->n_kids)); break;
        case SK_ALL_OF: r = visit_all_of(c, s, name, rule_name); break;
        case SK_CONST: r = jsg_add_rule(c, rule_name, generate_constant_rule(c, s->value)); break;
        case SK_ENUM: {
            strs vals = {0};
            for (int i = 0; i < s->n_values; i++) strs_push(&vals, generate_constant_rule(c, s->values[i]));
            r = jsg_add_rule(c, rule_name, jfmt(c->a, "(%s)", strs_join(c->a, &vals, " | ")));
            free(vals.v);
            break;
        }
        case SK_OBJECT: {
            if (s->n_props == 0 && s->additional && s->additional->kind == SK_ANY) {
                r = jsg_add_rule(c, rule_name, add_primitive(c, "object", primitive("object")));
                break;
            }
            prop_t *props = malloc(sizeof(prop_t) * (size_t)(s->n_props ? s->n_props : 1));
            strs required = {0};
            for (int i = 0; i < s->n_props; i++) {
                props[i] = (prop_t){s->props[i].name, s->props[i].schema};
                if (s->props[i].required && !strs_has(&required, s->props[i].name)) strs_push(&required, s->props[i].name);
            }
            r = jsg_add_rule(c, rule_name, build_object_rule(c, props, s->n_props, &required, name, s->additional));
            free(props), free(required.v);
            break;
        }
        case SK_TUPLE: {
            sbuf rule = {0};
            sb_str(&rule, "\"[\" space ");
            for (int i = 0; i < s->n_kids; i++) {
                if (i > 0) sb_str(&rule, " \",\" space ");
                sb_str(&rule, visit(c, s->kids[i], jfmt(c->a, "%stuple-%d", sub_name, i)));
            }
            sb_str(&rule, " space \"]\"");
            r = jsg_add_rule(c, rule_name, sb_take(&rule, c->a));
            break;
        }
        case SK_ARRAY: {
            if (s->items->kind == SK_ANY && s->min_items == 0 && s->max_items < 0) { r = visit_primitive(c, rule_name, "array"); break; }
            const char *item_rule_name = visit(c, s->items, jfmt(c->a, "%sitem", sub_name));
            const int max_items = s->max_items < 0 ? INT_MAX : s->max_items;
            r = jsg_add_rule(c, rule_name, jfmt(c->a, "\"[\" space %s space \"]\"", build_repetition(c->a, item_rule_name, s->min_items, max_items, "\",\" space")));
            break;
        }
        case SK_STRING: {
            if (s->pattern && *s->pattern) { r = visit_pattern(c, s->pattern, rule_name); break; }
            if (s->format == SF_UUID) { r = visit_primitive(c, rule_name, "uuid"); break; }
            if (s->format != SF_NONE) {
                const char *prim = s->format == SF_DATE ? "date-string" : s->format == SF_TIME ? "time-string" : "date-time-string";
                r = jsg_add_rule(c, rule_name, add_primitive(c, prim, string_format(prim)));
                break;
            }
            if (s->min_length > 0 || s->max_length >= 0) {
                const char *char_rule = add_primitive(c, "char", primitive("char"));
                const int max_len = s->max_length < 0 ? INT_MAX : s->max_length;
                r = jsg_add_rule(c, rule_name, jfmt(c->a, "\"\\\"\" %s \"\\\"\"", build_repetition(c->a, char_rule, s->min_length, max_len, "")));
                break;
            }
            r = visit_primitive(c, rule_name, "string");
            break;
        }
        case SK_INTEGER: {
            if (s->minimum == INT64_MIN && s->maximum == INT64_MAX) { r = visit_primitive(c, rule_name, "integer"); break; }
            sbuf out = {0};
            sb_chr(&out, '(');
            build_min_max_int(s->minimum, s->maximum, &out, 16, 1);
            sb_chr(&out, ')');
            r = jsg_add_rule(c, rule_name, sb_take(&out, c->a));
            break;
        }
        case SK_NUMBER: r = visit_primitive(c, rule_name, "number"); break;
        case SK_BOOLEAN: r = visit_primitive(c, rule_name, "boolean"); break;
        case SK_NULL: r = visit_primitive(c, rule_name, "null"); break;
        case SK_ANY: r = jsg_add_rule(c, rule_name, add_primitive(c, "value", primitive("value"))); break;
    }
    c->depth--;
    return r;
}

const char *jsg_add_schema(jsg *c, const char *name, const sch *schema) {
    if (c->failed) return NULL;
    jmp_buf here, *outer = c->fatal;
    const char *r = NULL;
    c->fatal = &here;
    if (setjmp(here) == 0) r = visit(c, schema, !strcmp(name, "root") ? "" : name);
    else r = NULL;
    c->fatal = outer;
    return r;
}

int jsg_finish(jsg *c, char **out, char *why, size_t why_len) {
    if (c->failed) {
        snprintf(why, why_len, "%s", c->fatal_why);
        jsg_release(c);
        return -1;
    }
    if (c->errors.n) {
        snprintf(why, why_len, "JSON schema conversion failed:\n%s", strs_join(c->a, &c->errors, "\n"));
        jsg_release(c);
        return -1;
    }
    if (c->warnings.n) fprintf(stderr, "WARNING: JSON schema conversion was incomplete: %s\n", strs_join(c->a, &c->warnings, "; "));
    sbuf b = {0};
    for (int i = 0; i < c->n_rules; i++) sb_str(&b, c->rn[i]), sb_str(&b, " ::= "), sb_str(&b, c->rv[i]), sb_chr(&b, '\n');
    *out = sb_take(&b, c->a);
    jsg_release(c);
    return 0;
}

int json_schema_to_grammar(jarena *a, const jv *schema, char **out, char *why, size_t why_len) {
    sch_doc doc;
    char swhy[512];
    if (sch_from_json(a, schema, &doc, swhy, sizeof(swhy)) != 0) {
        snprintf(why, why_len, "JSON schema conversion failed:\n%s", swhy);
        return -1;
    }
    jsg *c = jsg_new(a, 0);
    if (!jsg_add_schema(c, "", doc.root) && c->failed) {
        snprintf(why, why_len, "%s", c->fatal_why);
        jsg_release(c);
        return -1;
    }
    return jsg_finish(c, out, why, why_len);
}
