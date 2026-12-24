#include "json.h"

#include <string.h>

static void spaces(ag_json *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}

int ag_json_peek(ag_json *j, char c) {
    spaces(j);
    return j->p < j->end && *j->p == c;
}

int ag_json_take(ag_json *j, char c) {
    if (!ag_json_peek(j, c)) return 0;
    j->p++;
    return 1;
}

static int hex4(const char *s, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

static void put_utf8(char *out, size_t out_len, size_t *n, unsigned cp) {
    char b[4];
    size_t k;
    if (cp < 0x80) { b[0] = (char)cp; k = 1; }
    else if (cp < 0x800) { b[0] = (char)(0xC0 | (cp >> 6)); b[1] = (char)(0x80 | (cp & 0x3F)); k = 2; }
    else if (cp < 0x10000) { b[0] = (char)(0xE0 | (cp >> 12)); b[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); b[2] = (char)(0x80 | (cp & 0x3F)); k = 3; }
    else { b[0] = (char)(0xF0 | (cp >> 18)); b[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); b[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); b[3] = (char)(0x80 | (cp & 0x3F)); k = 4; }
    for (size_t i = 0; i < k; i++) if (*n + 1 < out_len) out[(*n)++] = b[i];
}

int ag_json_string(ag_json *j, char *out, size_t out_len) {
    size_t n = 0;
    if (!ag_json_take(j, '"')) return 0;
    while (j->p < j->end && *j->p != '"') {
        char c = *j->p++;
        if (c == '\\') {
            if (j->p >= j->end) { j->bad = 1; return 0; }
            char e = *j->p++;
            unsigned cp = 0;
            switch (e) {
                case '"': case '\\': case '/': cp = (unsigned char)e; break;
                case 'b': cp = '\b'; break;
                case 'f': cp = '\f'; break;
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'u':
                    if (j->end - j->p < 4 || !hex4(j->p, &cp)) { j->bad = 1; return 0; }
                    j->p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && j->end - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
                        unsigned lo;
                        if (hex4(j->p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            j->p += 6;
                        }
                    }
                    break;
                default: j->bad = 1; return 0;
            }
            if (out) put_utf8(out, out_len, &n, cp);
        } else if (out && n + 1 < out_len) {
            out[n++] = c;
        }
    }
    if (j->p >= j->end) { j->bad = 1; return 0; }
    j->p++;
    if (out && out_len) out[n] = '\0';
    return 1;
}

int ag_json_int(ag_json *j, int64_t *out) {
    spaces(j);
    int neg = 0;
    int64_t v = 0;
    const char *start = j->p;
    if (j->p < j->end && *j->p == '-') { neg = 1; j->p++; }
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
        int d = *j->p++ - '0';
        if (v > (INT64_MAX - d) / 10) { j->bad = 1; return 0; }
        v = v * 10 + d;
    }
    if (j->p == start || (neg && j->p == start + 1)) { j->p = start; return 0; }
    if (j->p < j->end && (*j->p == '.' || *j->p == 'e' || *j->p == 'E')) { j->bad = 1; return 0; }
    *out = neg ? -v : v;
    return 1;
}

static int word(ag_json *j, const char *w) {
    size_t k = strlen(w);
    if ((size_t)(j->end - j->p) < k || memcmp(j->p, w, k) != 0) return 0;
    j->p += k;
    return 1;
}

int ag_json_skip(ag_json *j) {
    spaces(j);
    if (j->p >= j->end) { j->bad = 1; return 0; }
    char c = *j->p;
    if (c == '"') return ag_json_string(j, NULL, 0);
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        j->p++;
        if (ag_json_take(j, close)) return 1;
        for (;;) {
            if (c == '{') {
                if (!ag_json_string(j, NULL, 0) || !ag_json_take(j, ':')) { j->bad = 1; return 0; }
            }
            if (!ag_json_skip(j)) return 0;
            if (ag_json_take(j, ',')) continue;
            if (ag_json_take(j, close)) return 1;
            j->bad = 1;
            return 0;
        }
    }
    if (word(j, "true") || word(j, "false") || word(j, "null")) return 1;
    const char *start = j->p;
    while (j->p < j->end && strchr("+-0123456789.eE", *j->p)) j->p++;
    if (j->p == start) { j->bad = 1; return 0; }
    return 1;
}
