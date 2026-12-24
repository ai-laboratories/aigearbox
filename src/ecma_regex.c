#define _GNU_SOURCE
#include "ecma_regex.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_CHAR, N_ANY, N_CLASS, N_BOL, N_EOL, N_WORDB, N_NWORDB, N_GROUP, N_LOOK, N_CAT, N_ALT, N_REP, N_EMPTY };

typedef struct node {
    int type;
    int c;
    uint8_t set[32];
    int neg;
    int group;
    int min, max, greedy;
    struct node **kids;
    int n_kids;
} node;

enum { I_CHAR, I_ANY, I_CLASS, I_SPLIT, I_JMP, I_SAVE, I_BOL, I_EOL, I_WORDB, I_NWORDB, I_LOOK, I_MATCH, I_MARK, I_CHECK };

typedef struct {
    int op;
    int x, y, z;
    uint8_t set[32];
    int neg;
} inst;

struct ag_regex {
    inst *prog;
    int n, cap;
    int n_groups;
    int n_regs;
    int anchored;
};

typedef struct {
    const char *p, *s;
    int n_groups, n_loops;
    char err[160];
} reader;

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static node *mk(int type) {
    node *n = calloc(1, sizeof(*n));
    n->type = type;
    n->group = -1;
    return n;
}
static void add_kid(node *n, node *k) {
    n->kids = realloc(n->kids, sizeof(node *) * (size_t)(n->n_kids + 1));
    n->kids[n->n_kids++] = k;
}
static void node_free(node *n) {
    if (!n) return;
    for (int i = 0; i < n->n_kids; i++) node_free(n->kids[i]);
    free(n->kids);
    free(n);
}

static void set_add(uint8_t *set, int c) { set[c >> 3] |= (uint8_t)(1u << (c & 7)); }
static int set_has(const uint8_t *set, int c) { return (set[c >> 3] >> (c & 7)) & 1; }
static int is_space(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }
static int is_digit(int c) { return c >= '0' && c <= '9'; }
static int is_word(int c) { return is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
static void set_kind(uint8_t *set, int kind) {
    for (int c = 0; c < 256; c++) {
        const int in = kind == 'd' || kind == 'D' ? is_digit(c) : kind == 's' || kind == 'S' ? is_space(c) : is_word(c);
        if (kind >= 'a' ? in : !in) set_add(set, c);
    }
}
static int hexval(int c) { return is_digit(c) ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }

static int escape_byte(reader *R) {
    const int c = (unsigned char)*R->p++;
    switch (c) {
        case 't': return '\t';
        case 'n': return '\n';
        case 'v': return '\v';
        case 'f': return '\f';
        case 'r': return '\r';
        case '0': return 0;
        case 'c': {
            const int l = (unsigned char)*R->p;
            if ((l >= 'a' && l <= 'z') || (l >= 'A' && l <= 'Z')) { R->p++; return l % 32; }
            return 'c';
        }
        case 'x': {
            const int h1 = hexval((unsigned char)R->p[0]), h2 = h1 >= 0 ? hexval((unsigned char)R->p[1]) : -1;
            if (h1 < 0 || h2 < 0) { snprintf(R->err, sizeof(R->err), "\\x wants two hex digits"); return -1; }
            R->p += 2;
            return h1 * 16 + h2;
        }
        case 'u': snprintf(R->err, sizeof(R->err), "\\u is not taken over bytes"); return -1;
        case 0: snprintf(R->err, sizeof(R->err), "a pattern ends with a backslash"); return -1;
        default:
            if (is_word(c) && !(c == '_')) { snprintf(R->err, sizeof(R->err), "unknown escape \\%c", c); return -1; }
            return c;
    }
}

static node *parse_alt(reader *R);

static node *parse_class(reader *R) {
    node *n = mk(N_CLASS);
    if (*R->p == '^') { n->neg = 1; R->p++; }
    int first = 1;
    while (*R->p && (*R->p != ']' || first)) {
        first = 0;
        int lo;
        if (*R->p == '\\') {
            R->p++;
            const int k = (unsigned char)*R->p;
            if (k == 'd' || k == 'D' || k == 's' || k == 'S' || k == 'w' || k == 'W') { R->p++; set_kind(n->set, k); continue; }
            if (k == 'b') { R->p++; lo = '\b'; }
            else if ((lo = escape_byte(R)) < 0) { node_free(n); return NULL; }
        } else {
            lo = (unsigned char)*R->p++;
        }
        if (*R->p == '-' && R->p[1] && R->p[1] != ']') {
            R->p++;
            int hi;
            if (*R->p == '\\') {
                R->p++;
                if ((hi = escape_byte(R)) < 0) { node_free(n); return NULL; }
            } else {
                hi = (unsigned char)*R->p++;
            }
            if (hi < lo) { snprintf(R->err, sizeof(R->err), "a class's range goes backwards"); node_free(n); return NULL; }
            for (int c = lo; c <= hi; c++) set_add(n->set, c);
        } else {
            set_add(n->set, lo);
        }
    }
    if (*R->p != ']') { snprintf(R->err, sizeof(R->err), "a class is not closed"); node_free(n); return NULL; }
    R->p++;
    return n;
}

static node *parse_atom(reader *R) {
    const int c = (unsigned char)*R->p;
    if (c == '(') {
        R->p++;
        node *g;
        if (R->p[0] == '?' && (R->p[1] == '=' || R->p[1] == '!')) {
            g = mk(N_LOOK);
            g->neg = R->p[1] == '!';
            R->p += 2;
        } else if (R->p[0] == '?' && R->p[1] == ':') {
            g = mk(N_GROUP);
            R->p += 2;
        } else if (R->p[0] == '?') {
            snprintf(R->err, sizeof(R->err), "a group (?%c is not taken", R->p[1]);
            return NULL;
        } else {
            g = mk(N_GROUP);
            g->group = ++R->n_groups;
        }
        node *in = parse_alt(R);
        if (!in) { node_free(g); return NULL; }
        add_kid(g, in);
        if (*R->p != ')') { snprintf(R->err, sizeof(R->err), "a group is not closed"); node_free(g); return NULL; }
        R->p++;
        return g;
    }
    if (c == '[') { R->p++; return parse_class(R); }
    if (c == '.') { R->p++; return mk(N_ANY); }
    if (c == '^') { R->p++; return mk(N_BOL); }
    if (c == '$') { R->p++; return mk(N_EOL); }
    if (c == '\\') {
        R->p++;
        const int k = (unsigned char)*R->p;
        if (k == 'd' || k == 'D' || k == 's' || k == 'S' || k == 'w' || k == 'W') {
            R->p++;
            node *n = mk(N_CLASS);
            set_kind(n->set, k);
            return n;
        }
        if (k == 'b') { R->p++; return mk(N_WORDB); }
        if (k == 'B') { R->p++; return mk(N_NWORDB); }
        if (k >= '1' && k <= '9') { snprintf(R->err, sizeof(R->err), "back references are not taken"); return NULL; }
        const int b = escape_byte(R);
        if (b < 0) return NULL;
        node *n = mk(N_CHAR);
        n->c = b;
        return n;
    }
    if (c == '*' || c == '+' || c == '?') { snprintf(R->err, sizeof(R->err), "nothing to repeat at %.20s", R->p); return NULL; }
    R->p++;
    node *n = mk(N_CHAR);
    n->c = c;
    return n;
}

static int read_braces(reader *R, int *mn, int *mx) {
    const char *q = R->p + 1;
    if (!is_digit((unsigned char)*q)) return 0;
    long a = 0, b;
    while (is_digit((unsigned char)*q)) a = a * 10 + (*q++ - '0');
    if (*q == '}') { b = a; q++; }
    else if (*q == ',' && q[1] == '}') { b = -1; q += 2; }
    else if (*q == ',' && is_digit((unsigned char)q[1])) {
        q++;
        b = 0;
        while (is_digit((unsigned char)*q)) b = b * 10 + (*q++ - '0');
        if (*q != '}') return 0;
        q++;
    } else {
        return 0;
    }
    if (a > 1000 || b > 1000) return 0;
    *mn = (int)a, *mx = (int)b;
    R->p = q;
    return 1;
}

static node *parse_seq(reader *R) {
    node *cat = mk(N_CAT);
    while (*R->p && *R->p != '|' && *R->p != ')') {
        node *a = parse_atom(R);
        if (!a) { node_free(cat); return NULL; }
        for (;;) {
            int mn, mx;
            if (*R->p == '*') { mn = 0, mx = -1; R->p++; }
            else if (*R->p == '+') { mn = 1, mx = -1; R->p++; }
            else if (*R->p == '?') { mn = 0, mx = 1; R->p++; }
            else if (*R->p == '{' && read_braces(R, &mn, &mx)) {}
            else break;
            if (mx >= 0 && mx < mn) { snprintf(R->err, sizeof(R->err), "a quantifier's range goes backwards"); node_free(a); node_free(cat); return NULL; }
            node *r = mk(N_REP);
            r->min = mn, r->max = mx, r->greedy = 1;
            if (*R->p == '?') { r->greedy = 0; R->p++; }
            add_kid(r, a);
            a = r;
        }
        add_kid(cat, a);
    }
    return cat;
}

static node *parse_alt(reader *R) {
    node *first = parse_seq(R);
    if (!first) return NULL;
    if (*R->p != '|') return first;
    node *alt = mk(N_ALT);
    add_kid(alt, first);
    while (*R->p == '|') {
        R->p++;
        node *s = parse_seq(R);
        if (!s) { node_free(alt); return NULL; }
        add_kid(alt, s);
    }
    return alt;
}

static int emit(ag_regex *re, int op) {
    if (re->n == re->cap) {
        re->cap = re->cap ? re->cap * 2 : 64;
        re->prog = realloc(re->prog, sizeof(inst) * (size_t)re->cap);
    }
    memset(&re->prog[re->n], 0, sizeof(inst));
    re->prog[re->n].op = op;
    return re->n++;
}

static void gen(ag_regex *re, const node *n, int *loops);

static void gen_once(ag_regex *re, const node *body, int *loops) { gen(re, body, loops); }

static void gen(ag_regex *re, const node *n, int *loops) {
    switch (n->type) {
        case N_CHAR: re->prog[emit(re, I_CHAR)].x = n->c; break;
        case N_ANY: emit(re, I_ANY); break;
        case N_CLASS: { const int i = emit(re, I_CLASS); memcpy(re->prog[i].set, n->set, 32); re->prog[i].neg = n->neg; break; }
        case N_BOL: emit(re, I_BOL); break;
        case N_EOL: emit(re, I_EOL); break;
        case N_WORDB: emit(re, I_WORDB); break;
        case N_NWORDB: emit(re, I_NWORDB); break;
        case N_EMPTY: break;
        case N_CAT: for (int i = 0; i < n->n_kids; i++) gen(re, n->kids[i], loops); break;
        case N_GROUP:
            if (n->group >= 0) re->prog[emit(re, I_SAVE)].x = 2 * n->group;
            gen(re, n->kids[0], loops);
            if (n->group >= 0) re->prog[emit(re, I_SAVE)].x = 2 * n->group + 1;
            break;
        case N_LOOK: {
            const int l = emit(re, I_LOOK);
            re->prog[l].neg = n->neg;
            re->prog[l].x = l + 1;
            gen(re, n->kids[0], loops);
            emit(re, I_MATCH);
            re->prog[l].z = re->n;
            break;
        }
        case N_ALT: {
            int *jumps = malloc(sizeof(int) * (size_t)n->n_kids);
            for (int i = 0; i < n->n_kids; i++) {
                if (i < n->n_kids - 1) {
                    const int s = emit(re, I_SPLIT);
                    re->prog[s].x = s + 1;
                    gen(re, n->kids[i], loops);
                    jumps[i] = emit(re, I_JMP);
                    re->prog[s].y = re->n;
                } else {
                    gen(re, n->kids[i], loops);
                    jumps[i] = -1;
                }
            }
            for (int i = 0; i < n->n_kids; i++)
                if (jumps[i] >= 0) re->prog[jumps[i]].x = re->n;
            free(jumps);
            break;
        }
        case N_REP: {
            const node *b = n->kids[0];
            for (int i = 0; i < n->min; i++) gen_once(re, b, loops);
            if (n->max < 0) {
                const int slot = (*loops)++;
                const int s = emit(re, I_SPLIT);
                const int body = re->n;
                re->prog[emit(re, I_MARK)].x = slot;
                gen_once(re, b, loops);
                re->prog[emit(re, I_CHECK)].x = slot;
                re->prog[emit(re, I_JMP)].x = s;
                const int out = re->n;
                re->prog[s].x = n->greedy ? body : out;
                re->prog[s].y = n->greedy ? out : body;
            } else {
                const int k = n->max - n->min;
                int *splits = malloc(sizeof(int) * (size_t)(k > 0 ? k : 1));
                for (int i = 0; i < k; i++) {
                    splits[i] = emit(re, I_SPLIT);
                    const int body = re->n;
                    gen_once(re, b, loops);
                    re->prog[splits[i]].x = body;
                }
                const int out = re->n;
                for (int i = 0; i < k; i++) {
                    const int body = splits[i] + 1;
                    re->prog[splits[i]].x = n->greedy ? body : out;
                    re->prog[splits[i]].y = n->greedy ? out : body;
                }
                free(splits);
            }
            break;
        }
    }
}

ag_regex *ag_regex_new(const char *pattern, char *why, size_t why_len) {
    reader R = {pattern, pattern, 0, 0, {0}};
    node *root = parse_alt(&R);
    if (root && *R.p) { snprintf(R.err, sizeof(R.err), "unexpected ) at %.20s", R.p); node_free(root); root = NULL; }
    if (!root) { say(why, why_len, "%s", R.err[0] ? R.err : "not a pattern"); return NULL; }
    ag_regex *re = calloc(1, sizeof(*re));
    re->n_groups = R.n_groups + 1;
    re->anchored = pattern[0] == '^';
    int loops = 0;
    re->prog = NULL;
    const int s0 = emit(re, I_SAVE);
    re->prog[s0].x = 0;
    gen(re, root, &loops);
    re->prog[emit(re, I_SAVE)].x = 1;
    emit(re, I_MATCH);
    node_free(root);
    re->n_regs = 2 * re->n_groups + loops;
    for (int i = 0; i < re->n; i++)
        if (re->prog[i].op == I_MARK || re->prog[i].op == I_CHECK) re->prog[i].x += 2 * re->n_groups;
    return re;
}

void ag_regex_free(ag_regex *re) {
    if (!re) return;
    free(re->prog);
    free(re);
}

typedef struct { int pc; long pos; size_t regs; } thread;

static int run(const ag_regex *re, int pc0, const char *t, long len, long pos0, long *regs, int full) {
    const int nr = re->n_regs;
    thread *st = NULL;
    size_t n_st = 0, cap_st = 0;
    long *rs = NULL;
    size_t n_rs = 0, cap_rs = 0;
    long *cur = malloc(sizeof(long) * (size_t)(nr ? nr : 1));
    memcpy(cur, regs, sizeof(long) * (size_t)nr);
#define PUSH(PC, POS)                                                                                                  \
    do {                                                                                                               \
        if (n_st == cap_st) { cap_st = cap_st ? cap_st * 2 : 64; st = realloc(st, sizeof(thread) * cap_st); }          \
        if (n_rs + (size_t)nr > cap_rs) { while (n_rs + (size_t)nr > cap_rs) cap_rs = cap_rs ? cap_rs * 2 : 256; rs = realloc(rs, sizeof(long) * cap_rs); } \
        memcpy(rs + n_rs, cur, sizeof(long) * (size_t)nr);                                                             \
        st[n_st++] = (thread){(PC), (POS), n_rs};                                                                      \
        n_rs += (size_t)nr;                                                                                            \
    } while (0)
    PUSH(pc0, pos0);
    int found = 0;
    while (n_st && !found) {
        thread th = st[--n_st];
        memcpy(cur, rs + th.regs, sizeof(long) * (size_t)nr);
        n_rs = th.regs;
        int pc = th.pc;
        long pos = th.pos;
        for (;;) {
            const inst *I = &re->prog[pc];
            int ok = 1;
            switch (I->op) {
                case I_CHAR: ok = pos < len && (unsigned char)t[pos] == I->x; if (ok) pos++, pc++; break;
                case I_ANY: ok = pos < len && t[pos] != '\n' && t[pos] != '\r'; if (ok) pos++, pc++; break;
                case I_CLASS: ok = pos < len && set_has(I->set, (unsigned char)t[pos]) != I->neg; if (ok) pos++, pc++; break;
                case I_BOL: ok = pos == 0; pc++; break;
                case I_EOL: ok = pos == len; pc++; break;
                case I_WORDB:
                case I_NWORDB: {
                    const int a = pos > 0 && is_word((unsigned char)t[pos - 1]), b = pos < len && is_word((unsigned char)t[pos]);
                    ok = (a != b) == (I->op == I_WORDB);
                    pc++;
                    break;
                }
                case I_SAVE: cur[I->x] = pos; pc++; break;
                case I_MARK: cur[I->x] = pos; pc++; break;
                case I_CHECK: ok = cur[I->x] != pos; pc++; break;
                case I_JMP: pc = I->x; break;
                case I_SPLIT: PUSH(I->y, pos); pc = I->x; break;
                case I_LOOK: {
                    long *sub = malloc(sizeof(long) * (size_t)(nr ? nr : 1));
                    memcpy(sub, cur, sizeof(long) * (size_t)nr);
                    const int m = run(re, I->x, t, len, pos, sub, 0);
                    if (m && !I->neg) memcpy(cur, sub, sizeof(long) * (size_t)nr);
                    free(sub);
                    ok = m != I->neg;
                    pc = I->z;
                    break;
                }
                case I_MATCH:
                    if (full && pos != len) { ok = 0; break; }
                    memcpy(regs, cur, sizeof(long) * (size_t)nr);
                    found = 1;
                    break;
            }
            if (!ok || found) break;
        }
    }
#undef PUSH
    free(st), free(rs), free(cur);
    return found;
}

static int exec(const ag_regex *re, const char *text, size_t len, long *groups, int n_groups, int full) {
    long *regs = malloc(sizeof(long) * (size_t)(re->n_regs ? re->n_regs : 1));
    int found = 0;
    const long last = full || re->anchored ? 0 : (long)len;
    for (long start = 0; start <= last && !found; start++) {
        for (int i = 0; i < re->n_regs; i++) regs[i] = -1;
        found = run(re, 0, text, (long)len, start, regs, full);
    }
    if (found && groups)
        for (int g = 0; g < n_groups; g++) {
            const int in = g < re->n_groups;
            groups[2 * g] = in ? regs[2 * g] : -1;
            groups[2 * g + 1] = in ? regs[2 * g + 1] : -1;
            if (groups[2 * g] < 0 || groups[2 * g + 1] < 0) groups[2 * g] = groups[2 * g + 1] = -1;
        }
    free(regs);
    return found;
}

int ag_regex_search(const ag_regex *re, const char *text, size_t len, long *groups, int n_groups) { return exec(re, text, len, groups, n_groups, 0); }
int ag_regex_match(const ag_regex *re, const char *text, size_t len, long *groups, int n_groups) { return exec(re, text, len, groups, n_groups, 1); }

size_t ag_regex_trigger_find(const ag_regex *re, const char *pattern, const char *text, size_t len) {
    const size_t pl = strlen(pattern);
    const int whole = pl && pattern[0] == '^' && pattern[pl - 1] == '$';
    const int ng = re->n_groups;
    long *g = malloc(sizeof(long) * 2 * (size_t)ng);
    size_t at = SIZE_MAX;
    if (whole ? ag_regex_match(re, text, len, g, ng) : ag_regex_search(re, text, len, g, ng)) {
        for (int i = 1; i < ng && at == SIZE_MAX; i++)
            if (g[2 * i] >= 0 && g[2 * i + 1] > g[2 * i]) at = (size_t)g[2 * i];
        if (at == SIZE_MAX) at = (size_t)g[0];
    }
    free(g);
    return at;
}
