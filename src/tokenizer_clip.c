#define _GNU_SOURCE
#include "tokenizer_clip.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

extern const int ag_ucd_n_ranges;
extern const uint32_t ag_ucd_range_start[];
extern const uint16_t ag_ucd_range_flags[];
extern const int ag_ucd_n_whitespace;
extern const uint32_t ag_ucd_whitespace[];
extern const int ag_ucd_n_lower;
extern const uint32_t ag_ucd_lower_from[], ag_ucd_lower_to[];

enum { U_NUMBER = 0x02, U_LETTER = 0x04, U_CONTROL = 0x80, U_SPACE = 0x1000 };
enum { MERGES = 49152 - 256 - 2 };

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static unsigned cpt_flags(uint32_t c) {
    if (c > 0x10FFFF) return 0;
    int lo = 0, hi = ag_ucd_n_ranges - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (ag_ucd_range_start[mid] <= c) lo = mid; else hi = mid - 1;
    }
    unsigned f = ag_ucd_range_flags[lo];
    lo = 0, hi = ag_ucd_n_whitespace - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (ag_ucd_whitespace[mid] == c) { f |= U_SPACE; break; }
        if (ag_ucd_whitespace[mid] < c) lo = mid + 1; else hi = mid - 1;
    }
    return f;
}

static uint32_t cpt_lower(uint32_t c) {
    int lo = 0, hi = ag_ucd_n_lower - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (ag_ucd_lower_from[mid] == c) return ag_ucd_lower_to[mid];
        if (ag_ucd_lower_from[mid] < c) lo = mid + 1; else hi = mid - 1;
    }
    return c;
}

typedef struct { char *k; size_t n; int32_t v; } ent_t;
typedef struct { ent_t *t; size_t cap, used; } map_t;

static uint64_t hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ull;
    return h;
}

static int map_put(map_t *m, const char *k, size_t n, int32_t v) {
    if ((m->used + 1) * 2 > m->cap) {
        map_t b = {calloc(m->cap ? m->cap * 2 : 1024, sizeof(ent_t)), m->cap ? m->cap * 2 : 1024, 0};
        if (!b.t) return -1;
        for (size_t i = 0; i < m->cap; i++)
            if (m->t[i].k) {
                size_t j = hash(m->t[i].k, m->t[i].n) & (b.cap - 1);
                while (b.t[j].k) j = (j + 1) & (b.cap - 1);
                b.t[j] = m->t[i], b.used++;
            }
        free(m->t);
        *m = b;
    }
    size_t j = hash(k, n) & (m->cap - 1);
    while (m->t[j].k) {
        if (m->t[j].n == n && !memcmp(m->t[j].k, k, n)) return 0;
        j = (j + 1) & (m->cap - 1);
    }
    m->t[j].k = malloc(n + 1);
    if (!m->t[j].k) return -1;
    memcpy(m->t[j].k, k, n), m->t[j].k[n] = 0, m->t[j].n = n, m->t[j].v = v, m->used++;
    return 0;
}

static int map_get(const map_t *m, const char *k, size_t n, int32_t *v) {
    if (!m->cap) return 0;
    size_t j = hash(k, n) & (m->cap - 1);
    while (m->t[j].k) {
        if (m->t[j].n == n && !memcmp(m->t[j].k, k, n)) return *v = m->t[j].v, 1;
        j = (j + 1) & (m->cap - 1);
    }
    return 0;
}

static void map_free(map_t *m) {
    for (size_t i = 0; i < m->cap; i++) free(m->t[i].k);
    free(m->t);
    memset(m, 0, sizeof(*m));
}

struct ag_clip_tok {
    map_t vocab, ranks;
    int32_t bos, eos;
    char byte[256][4];
};

static int utf8_put(uint32_t c, char *o) {
    if (c < 0x80) return o[0] = (char)c, 1;
    if (c < 0x800) return o[0] = (char)(0xC0 | c >> 6), o[1] = (char)(0x80 | (c & 0x3F)), 2;
    if (c < 0x10000) return o[0] = (char)(0xE0 | c >> 12), o[1] = (char)(0x80 | ((c >> 6) & 0x3F)), o[2] = (char)(0x80 | (c & 0x3F)), 3;
    o[0] = (char)(0xF0 | c >> 18), o[1] = (char)(0x80 | ((c >> 12) & 0x3F)), o[2] = (char)(0x80 | ((c >> 6) & 0x3F)), o[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}

static uint32_t utf8_get(const unsigned char *s, size_t n, int *len) {
    const unsigned char c = s[0];
    int k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (!k || (size_t)k > n) return *len = 1, 0xFFFD;
    uint32_t v = k == 1 ? c : k == 2 ? c & 0x1F : k == 3 ? c & 0x0F : c & 0x07;
    for (int i = 1; i < k; i++) {
        if ((s[i] & 0xC0) != 0x80) return *len = 1, 0xFFFD;
        v = v << 6 | (s[i] & 0x3F);
    }
    return *len = k, v;
}

void ag_clip_tok_close(ag_clip_tok *t) {
    if (!t) return;
    map_free(&t->vocab), map_free(&t->ranks);
    free(t);
}

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = sz >= 0 ? malloc((size_t)sz + 1) : NULL;
    if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) free(b), b = NULL;
    fclose(f);
    if (b) b[sz] = 0, *n = (size_t)sz;
    return b;
}

ag_clip_tok *ag_clip_tok_open(const char *vocab_json, const char *merges_txt, char *why, size_t why_len) {
    ag_clip_tok *t = calloc(1, sizeof(*t));
    size_t n = 0;
    char *b = slurp(vocab_json, &n);
    if (!t || !b) { say(why, why_len, "%s could not be read", vocab_json); goto fail; }
    {
        ag_json j = {b, b + n, 0};
        char key[512];
        if (!ag_json_take(&j, '{')) { say(why, why_len, "%s is not CLIP's vocabulary", vocab_json); goto fail; }
        do {
            int64_t id;
            if (!ag_json_string(&j, key, sizeof(key)) || !ag_json_take(&j, ':') || !ag_json_int(&j, &id) ||
                map_put(&t->vocab, key, strlen(key), (int32_t)id) != 0) {
                say(why, why_len, "%s is not CLIP's vocabulary", vocab_json);
                goto fail;
            }
        } while (ag_json_take(&j, ','));
        if (j.bad) { say(why, why_len, "%s is not CLIP's vocabulary", vocab_json); goto fail; }
    }
    free(b);
    b = slurp(merges_txt, &n);
    if (!b) { say(why, why_len, "%s could not be read", merges_txt); goto fail; }
    {
        char *s = b, *e = b + n;
        while (s < e && (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t')) s++;
        int line = 0;
        while (s < e && line <= MERGES) {
            char *nl = memchr(s, '\n', (size_t)(e - s));
            char *end = nl ? nl : e;
            if (line >= 1) {
                char *sp = memchr(s, ' ', (size_t)(end - s));
                size_t ln = (size_t)(end - s);
                if (ln && s[ln - 1] == '\r') ln--;
                if (sp && map_put(&t->ranks, s, ln, line - 1) != 0) { say(why, why_len, "no memory for CLIP's merges"); goto fail; }
            }
            line++;
            s = nl ? nl + 1 : e;
        }
    }
    free(b), b = NULL;
    if (!map_get(&t->vocab, "<|startoftext|>", 15, &t->bos) || !map_get(&t->vocab, "<|endoftext|>", 13, &t->eos)) {
        say(why, why_len, "%s lacks CLIP's special tokens", vocab_json);
        goto fail;
    }
    {
        int k = 0;
        for (int c = 0; c < 256; c++) {
            const int printable = (c >= '!' && c <= '~') || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF);
            const uint32_t u = printable ? (uint32_t)c : 256u + (uint32_t)k++;
            memset(t->byte[c], 0, 4);
            utf8_put(u, t->byte[c]);
        }
    }
    return t;
fail:
    free(b);
    ag_clip_tok_close(t);
    return NULL;
}

typedef struct { char *s; size_t n; } sym_t;

static int bpe(const ag_clip_tok *t, const char *piece, size_t n, int32_t *ids, int cap) {
    sym_t *w = malloc(sizeof(sym_t) * (n + 1));
    int nw = 0;
    for (size_t i = 0; i < n;) {
        int len;
        utf8_get((const unsigned char *)piece + i, n - i, &len);
        w[nw].s = malloc((size_t)len + 5);
        memcpy(w[nw].s, piece + i, (size_t)len), w[nw].n = (size_t)len;
        nw++, i += (size_t)len;
    }
    if (nw) memcpy(w[nw - 1].s + w[nw - 1].n, "</w>", 4), w[nw - 1].n += 4;
    char *pair = malloc(n * 2 + 16);
    while (nw > 1) {
        int32_t best = -1, r;
        for (int i = 0; i + 1 < nw; i++) {
            memcpy(pair, w[i].s, w[i].n), pair[w[i].n] = ' ', memcpy(pair + w[i].n + 1, w[i + 1].s, w[i + 1].n);
            if (map_get(&t->ranks, pair, w[i].n + 1 + w[i + 1].n, &r) && (best < 0 || r < best)) best = r;
        }
        if (best < 0) break;
        int o = 0;
        for (int i = 0; i < nw;) {
            if (i + 1 < nw) {
                memcpy(pair, w[i].s, w[i].n), pair[w[i].n] = ' ', memcpy(pair + w[i].n + 1, w[i + 1].s, w[i + 1].n);
                if (map_get(&t->ranks, pair, w[i].n + 1 + w[i + 1].n, &r) && r == best) {
                    char *j = malloc(w[i].n + w[i + 1].n + 5);
                    memcpy(j, w[i].s, w[i].n), memcpy(j + w[i].n, w[i + 1].s, w[i + 1].n);
                    const size_t jn = w[i].n + w[i + 1].n;
                    free(w[i].s), free(w[i + 1].s);
                    w[o].s = j, w[o].n = jn, o++, i += 2;
                    continue;
                }
            }
            w[o++] = w[i++];
        }
        nw = o;
    }
    int k = 0;
    for (int i = 0; i < nw; i++) {
        int32_t id;
        if (!map_get(&t->vocab, w[i].s, w[i].n, &id)) id = t->eos;
        if (k < cap) ids[k] = id;
        k++;
        free(w[i].s);
    }
    free(w), free(pair);
    return k;
}

static int is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) ||
           (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

static int bert_space(uint32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || ((cpt_flags(c) & U_SPACE) && c != 0x85 && c > 0x7F && (cpt_flags(c) & 0x08)); }
static int bert_control(uint32_t c) { return c != '\t' && c != '\n' && c != '\r' && (cpt_flags(c) & U_CONTROL); }

int ag_clip_tokenize(const ag_clip_tok *t, const char *text, int32_t *ids, int len, char *why, size_t why_len) {
    if (len < 2) { say(why, why_len, "CLIP's ids need room for its two special tokens"); return -1; }
    const size_t n = strlen(text);
    uint32_t *cp = malloc(sizeof(uint32_t) * (n * 3 + 2));
    size_t m = 0;
    for (size_t i = 0; i < n;) {
        int l;
        const uint32_t c = utf8_get((const unsigned char *)text + i, n - i, &l);
        i += (size_t)l;
        if (c == 0 || c == 0xFFFD || bert_control(c)) continue;
        if (bert_space(c)) cp[m++] = ' ';
        else if (is_cjk(c)) cp[m++] = ' ', cp[m++] = c, cp[m++] = ' ';
        else cp[m++] = cpt_lower(c);
    }
    uint32_t *w = malloc(sizeof(uint32_t) * (m + 1));
    size_t k = 0;
    for (size_t i = 0; i < m; i++) {
        if (cp[i] == ' ') { if (k && w[k - 1] != ' ') w[k++] = ' '; }
        else w[k++] = cp[i];
    }
    if (k && w[k - 1] == ' ') k--;
    free(cp);
    int got = 0;
    int32_t *body = malloc(sizeof(int32_t) * (k * 4 + 8));
    char *piece = malloc(k * 16 + 64);
    size_t i = 0;
    static const char *const SPECIAL[2] = {"<|startoftext|>", "<|endoftext|>"};
    static const char *const SUFFIX[7] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    while (i < k) {
        if (w[i] == ' ') { i++; continue; }
        size_t e = i;
        int matched = 0;
        for (int s = 0; s < 2 && !matched; s++) {
            const size_t sl = strlen(SPECIAL[s]);
            size_t q = 0;
            while (q < sl && i + q < k && w[i + q] == (uint32_t)(unsigned char)SPECIAL[s][q]) q++;
            if (q == sl) e = i + sl, matched = 1;
        }
        for (int s = 0; s < 7 && !matched; s++) {
            const size_t sl = strlen(SUFFIX[s]);
            size_t q = 0;
            while (q < sl && i + q < k && w[i + q] == (uint32_t)(unsigned char)SUFFIX[s][q]) q++;
            if (q == sl) e = i + sl, matched = 1;
        }
        if (!matched) {
            const unsigned f = cpt_flags(w[i]);
            if (f & U_LETTER) { while (e < k && (cpt_flags(w[e]) & U_LETTER)) e++; }
            else if (f & U_NUMBER) e = i + 1;
            else { while (e < k && w[e] != ' ' && !(cpt_flags(w[e]) & (U_LETTER | U_NUMBER | U_SPACE))) e++; }
            if (e == i) e = i + 1;
        }
        size_t pn = 0;
        for (size_t q = i; q < e; q++) {
            char u[4];
            const int ul = utf8_put(w[q], u);
            for (int b = 0; b < ul; b++) {
                const char *bc = t->byte[(unsigned char)u[b]];
                const size_t bl = strlen(bc);
                memcpy(piece + pn, bc, bl), pn += bl;
            }
        }
        if (matched && piece[0] == '<' && (pn == 15 || pn == 13) && (!memcmp(piece, SPECIAL[0], pn) || !memcmp(piece, SPECIAL[1], pn)))
            body[got++] = pn == 15 ? t->bos : t->eos;
        else got += bpe(t, piece, pn, body + got, (int)(k * 4 + 8) - got);
        i = e;
    }
    free(w), free(piece);
    const int keep = got < len - 2 ? got : len - 2;
    ids[0] = t->bos;
    memcpy(ids + 1, body, sizeof(int32_t) * (size_t)keep);
    for (int q = keep + 1; q < len; q++) ids[q] = t->eos;
    free(body);
    return keep + 2;
}
