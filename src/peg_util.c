#include "peg.h"

#include <stdlib.h>
#include <string.h>

size_t common_utf8_sequence_length(unsigned char first_byte) {
    static const size_t lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return lookup[first_byte >> 4];
}

static utf8_parse_result res(int s, uint32_t cp, size_t bytes) { return (utf8_parse_result){cp, bytes, s}; }

utf8_parse_result common_parse_utf8_codepoint(const char *input, size_t len, size_t offset) {
    if (offset >= len) return res(UTF8_INCOMPLETE, 0, 0);
    const unsigned char *in = (const unsigned char *)input;
    if (!(in[offset] & 0x80)) return res(UTF8_SUCCESS, in[offset], 1);
    if (!(in[offset] & 0x40)) return res(UTF8_INVALID, 0, 1);
    if (!(in[offset] & 0x20)) {
        if (offset + 1 >= len) return res(UTF8_INCOMPLETE, 0, 1);
        if ((in[offset + 1] & 0xc0) != 0x80) return res(UTF8_INVALID, 0, 1);
        return res(UTF8_SUCCESS, ((uint32_t)(in[offset] & 0x1f) << 6) | (in[offset + 1] & 0x3f), 2);
    }
    if (!(in[offset] & 0x10)) {
        for (size_t i = 1; i < 3; i++) {
            if (offset + i >= len) return res(UTF8_INCOMPLETE, 0, i);
            if ((in[offset + i] & 0xc0) != 0x80) return res(UTF8_INVALID, 0, i);
        }
        return res(UTF8_SUCCESS, ((uint32_t)(in[offset] & 0x0f) << 12) | ((uint32_t)(in[offset + 1] & 0x3f) << 6) | (in[offset + 2] & 0x3f), 3);
    }
    if (!(in[offset] & 0x08)) {
        for (size_t i = 1; i < 4; i++) {
            if (offset + i >= len) return res(UTF8_INCOMPLETE, 0, i);
            if ((in[offset + i] & 0xc0) != 0x80) return res(UTF8_INVALID, 0, i);
        }
        return res(UTF8_SUCCESS,
                   ((uint32_t)(in[offset] & 0x07) << 18) | ((uint32_t)(in[offset + 1] & 0x3f) << 12) | ((uint32_t)(in[offset + 2] & 0x3f) << 6) |
                       (in[offset + 3] & 0x3f),
                   4);
    }
    return res(UTF8_INVALID, 0, 1);
}

int common_utf8_is_complete(const char *s, size_t n) {
    if (n == 0) return 1;
    for (int i = 1; i <= (n < 4 ? (int)n : 4); i++) {
        const unsigned char c = (unsigned char)s[n - (size_t)i];
        if ((c & 0xC0) != 0x80) {
            const int expected = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return i >= expected;
        }
    }
    return 0;
}

int common_unicode_cpt_to_utf8(uint32_t cpt, char *out) {
    if (cpt <= 0x7f) { out[0] = (char)cpt; return 1; }
    if (cpt <= 0x7ff) { out[0] = (char)(0xc0 | ((cpt >> 6) & 0x1f)); out[1] = (char)(0x80 | (cpt & 0x3f)); return 2; }
    if (cpt <= 0xffff) {
        out[0] = (char)(0xe0 | ((cpt >> 12) & 0x0f)), out[1] = (char)(0x80 | ((cpt >> 6) & 0x3f)), out[2] = (char)(0x80 | (cpt & 0x3f));
        return 3;
    }
    if (cpt <= 0x10ffff) {
        out[0] = (char)(0xf0 | ((cpt >> 18) & 0x07)), out[1] = (char)(0x80 | ((cpt >> 12) & 0x3f));
        out[2] = (char)(0x80 | ((cpt >> 6) & 0x3f)), out[3] = (char)(0x80 | (cpt & 0x3f));
        return 4;
    }
    return 0;
}

static void *grow(void *p, size_t *cap, size_t want, size_t each) {
    if (want <= *cap) return p;
    size_t c = *cap ? *cap : 4;
    while (c < want) c *= 2;
    void *q = realloc(p, c * each);
    if (!q) abort();
    *cap = c;
    return q;
}

int trie_sym_cmp(trie_sym a, trie_sym b) {
    if (a.kind != b.kind) return a.kind < b.kind ? -1 : 1;
    return a.value < b.value ? -1 : a.value > b.value ? 1 : 0;
}

static size_t create_node(ag_trie *t) {
    t->nodes = grow(t->nodes, &t->cap, t->n + 1, sizeof(trie_node));
    t->nodes[t->n] = (trie_node){NULL, 0, 0, -1};
    return t->n++;
}

void trie_init(ag_trie *t) {
    memset(t, 0, sizeof(*t));
    create_node(t);
}

void trie_free(ag_trie *t) {
    for (size_t i = 0; i < t->n; i++) free(t->nodes[i].e);
    free(t->nodes);
    free(t->tokens);
    memset(t, 0, sizeof(*t));
}

void trie_copy(ag_trie *dst, const ag_trie *src) {
    *dst = *src;
    dst->nodes = malloc(sizeof(trie_node) * (src->n ? src->n : 1));
    dst->cap = src->n;
    for (size_t i = 0; i < src->n; i++) {
        dst->nodes[i] = src->nodes[i];
        dst->nodes[i].e = src->nodes[i].n ? malloc(sizeof(trie_edge) * src->nodes[i].n) : NULL;
        if (src->nodes[i].n) memcpy(dst->nodes[i].e, src->nodes[i].e, sizeof(trie_edge) * src->nodes[i].n);
        dst->nodes[i].cap = src->nodes[i].n;
    }
    dst->tokens = src->n_tokens ? malloc(sizeof(int32_t) * src->n_tokens) : NULL;
    if (src->n_tokens) memcpy(dst->tokens, src->tokens, sizeof(int32_t) * src->n_tokens);
    dst->cap_tokens = src->n_tokens;
}

static int edge_find(const trie_node *nd, trie_sym ch, size_t *at) {
    size_t lo = 0, hi = nd->n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const int c = trie_sym_cmp(nd->e[mid].sym, ch);
        if (c == 0) { *at = mid; return 1; }
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    *at = lo;
    return 0;
}

size_t trie_child(const ag_trie *t, size_t node, trie_sym ch) {
    size_t at;
    return edge_find(&t->nodes[node], ch, &at) ? t->nodes[node].e[at].child : (size_t)-1;
}

int trie_has_token(const ag_trie *t, int32_t id) {
    size_t lo = 0, hi = t->n_tokens;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (t->tokens[mid] == id) return 1;
        if (t->tokens[mid] < id) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

static void tokens_add(ag_trie *t, int32_t id) {
    size_t lo = 0, hi = t->n_tokens;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (t->tokens[mid] == id) return;
        if (t->tokens[mid] < id) lo = mid + 1;
        else hi = mid;
    }
    t->tokens = grow(t->tokens, &t->cap_tokens, t->n_tokens + 1, sizeof(int32_t));
    memmove(t->tokens + lo + 1, t->tokens + lo, sizeof(int32_t) * (t->n_tokens - lo));
    t->tokens[lo] = id;
    t->n_tokens++;
}

size_t trie_extend(ag_trie *t, size_t node, trie_sym ch) {
    if (ch.kind == TRIE_TOKEN) tokens_add(t, (int32_t)ch.value);
    size_t at;
    if (edge_find(&t->nodes[node], ch, &at)) return t->nodes[node].e[at].child;
    const size_t child = create_node(t);
    trie_node *nd = &t->nodes[node];
    nd->e = grow(nd->e, &nd->cap, nd->n + 1, sizeof(trie_edge));
    memmove(nd->e + at + 1, nd->e + at, sizeof(trie_edge) * (nd->n - at));
    nd->e[at] = (trie_edge){ch, child};
    nd->n++;
    return child;
}

int32_t trie_mark(ag_trie *t, size_t node, int32_t value) {
    if (t->nodes[node].pattern < 0) t->nodes[node].pattern = value;
    return t->nodes[node].pattern;
}

int32_t trie_insert(ag_trie *t, const trie_sym *syms, size_t n) {
    size_t current = 0;
    for (size_t i = 0; i < n; i++) current = trie_extend(t, current, syms[i]);
    const int32_t pattern = trie_mark(t, current, t->n_patterns);
    if (pattern == t->n_patterns) t->n_patterns++;
    return pattern;
}

int32_t trie_insert_word(ag_trie *t, const char *word, size_t len) {
    trie_sym *syms = malloc(sizeof(trie_sym) * (len ? len : 1));
    size_t n = 0, pos = 0;
    while (pos < len) {
        const utf8_parse_result r = common_parse_utf8_codepoint(word, len, pos);
        if (r.status != UTF8_SUCCESS) break;
        syms[n++] = (trie_sym){TRIE_CODEPOINT, r.codepoint};
        pos += r.bytes_consumed;
    }
    const int32_t p = trie_insert(t, syms, n);
    free(syms);
    return p;
}

trie_step trie_next(const ag_trie *t, const char *sv, size_t len, const int32_t *token_map, size_t map_len, size_t pos) {
    if (t->n_tokens && pos < map_len) {
        const int32_t id = token_map[pos];
        if (id >= 0 && trie_has_token(t, id)) {
            size_t end = pos + 1;
            while (end < map_len && token_map[end] < 0) ++end;
            return (trie_step){UTF8_SUCCESS, {TRIE_TOKEN, (uint32_t)id}, end - pos};
        }
    }
    const utf8_parse_result r = common_parse_utf8_codepoint(sv, len, pos);
    return (trie_step){r.status, {TRIE_CODEPOINT, r.codepoint}, r.bytes_consumed};
}

int trie_check_at(const ag_trie *t, const char *sv, size_t len, const int32_t *token_map, size_t map_len, size_t start_pos) {
    size_t current = 0, pos = start_pos;
    while (pos < len) {
        const trie_step st = trie_next(t, sv, len, token_map, map_len, pos);
        if (st.status != UTF8_SUCCESS) break;
        const size_t child = trie_child(t, current, st.symbol);
        if (child == (size_t)-1) return TRIE_NO_MATCH;
        current = child;
        pos += st.bytes_consumed;
        if (t->nodes[current].pattern >= 0) return TRIE_COMPLETE_MATCH;
    }
    return current != 0 ? TRIE_PARTIAL_MATCH : TRIE_NO_MATCH;
}

void aho_build(ag_aho_corasick *a, const ag_trie *trie) {
    memset(a, 0, sizeof(*a));
    trie_copy(&a->t, trie);
    const trie_node *nodes = a->t.nodes;
    const size_t n = a->t.n;
    a->fail = calloc(n, sizeof(size_t));
    a->order = malloc(sizeof(size_t) * n);
    size_t *queue = malloc(sizeof(size_t) * n), qh = 0, qt = 0, no = 0;
    queue[qt++] = 0;
    while (qh < qt) {
        const size_t u = queue[qh++];
        a->order[no++] = u;
        for (size_t k = 0; k < nodes[u].n; k++) {
            const trie_sym ch = nodes[u].e[k].sym;
            const size_t v = nodes[u].e[k].child;
            if (u != 0) {
                size_t f = a->fail[u];
                while (f && trie_child(&a->t, f, ch) == (size_t)-1) f = a->fail[f];
                const size_t it = trie_child(&a->t, f, ch);
                a->fail[v] = it != (size_t)-1 && it != v ? it : 0;
            }
            queue[qt++] = v;
        }
    }
    free(queue);
    a->match = malloc(sizeof(int32_t) * n);
    for (size_t i = 0; i < n; i++) a->match[i] = -1;
    for (size_t i = 0; i < no; i++) {
        const size_t u = a->order[i];
        a->match[u] = nodes[u].pattern >= 0 ? nodes[u].pattern : u != 0 ? a->match[a->fail[u]] : -1;
    }
    size_t cap = 0;
    for (size_t u = 0; u < n; u++)
        for (size_t k = 0; k < nodes[u].n; k++) {
            const trie_sym ch = nodes[u].e[k].sym;
            size_t lo = 0, hi = a->n_alphabet;
            int found = 0;
            while (lo < hi) {
                const size_t mid = (lo + hi) / 2;
                const int c = trie_sym_cmp(a->alphabet[mid], ch);
                if (c == 0) { found = 1; break; }
                if (c < 0) lo = mid + 1;
                else hi = mid;
            }
            if (found) continue;
            a->alphabet = grow(a->alphabet, &cap, a->n_alphabet + 1, sizeof(trie_sym));
            memmove(a->alphabet + lo + 1, a->alphabet + lo, sizeof(trie_sym) * (a->n_alphabet - lo));
            a->alphabet[lo] = ch;
            a->n_alphabet++;
        }
}

void aho_free(ag_aho_corasick *a) {
    trie_free(&a->t);
    free(a->fail), free(a->order), free(a->match), free(a->alphabet);
    memset(a, 0, sizeof(*a));
}

size_t aho_next(const ag_aho_corasick *a, size_t state, trie_sym ch) {
    while (state && trie_child(&a->t, state, ch) == (size_t)-1) state = a->fail[state];
    const size_t it = trie_child(&a->t, state, ch);
    return it != (size_t)-1 ? it : 0;
}
