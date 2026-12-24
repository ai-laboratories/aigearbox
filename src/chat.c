#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/chat.h"
#include "jinja.h"
#include "chat_caps.h"
#include "autoparser.h"
#include "model_internal.h"
#include "ollama_tmpl.h"
#include "ollama_api.h"
#include "ollama_parse.h"
#include "ollama_render.h"

struct ag_chat {
    char *tmpl;
    size_t tmpl_len;
    char bos[128], eos[128];
    int channel;
    char user_marker[128];
    int32_t user_ids[32];
    int n_user_ids;
    char reasoning_start[64];
    char reasoning_end[64];
    int add_bos;
    int add_eos;
    int gemma4;
    int gptoss;
    int inkling;
    struct ag_chat *tool_use;
    int qwen3_coder, think;
    jinja_prog *prog;
    ag_tmpl_caps caps;
    ag_autoparser ap;
    int has_ap;
    char ap_error[256];
    int supports_thinking;
    ag_otmpl *go;
    char orender[64];
    char oparser[64];
    oa_thinking othinking;
    int othinking_ok;
};

static char *ap_render(void *ud, jarena *a, jv *messages, jv *tools, int add_generation_prompt, int enable_thinking, jv *extra) {
    const ag_chat *c = ud;
    const int only_string = c->caps.string_content && !c->caps.typed_content, only_typed = !c->caps.string_content && c->caps.typed_content;
    jv *msgs = messages;
    if ((only_string || only_typed) && messages && messages->t == J_LIST) {
        msgs = jv_list(a);
        for (size_t i = 0; i < messages->u.l.n; i++) {
            jv *m = jv_copy(a, messages->u.l.a[i]), *content = jv_get(m, "content");
            if (only_typed && content && content->t == J_STR) {
                jv *part = jv_map(a), *l = jv_list(a);
                jv_set(a, part, "type", jv_str(a, "text", 4));
                jv_set(a, part, "text", content);
                jv_push(a, l, part);
                jv_set(a, m, "content", l);
            } else if (only_string && content && content->t == J_LIST) {
                size_t total = 1;
                for (size_t k = 0; k < content->u.l.n; k++) { jv *t = jv_get(content->u.l.a[k], "text"); total += (t && t->t == J_STR ? t->u.s.n : 0) + 1; }
                char *buf = jarena_alloc(a, total);
                size_t at = 0;
                int last_media = 0;
                for (size_t k = 0; k < content->u.l.n; k++) {
                    jv *p = content->u.l.a[k], *t = jv_get(p, "text"), *ty = jv_get(p, "type");
                    const int text = ty && ty->t == J_STR && ty->u.s.n == 4 && !memcmp(ty->u.s.s, "text", 4);
                    const int media = ty && ty->t == J_STR && ty->u.s.n == 12 && !memcmp(ty->u.s.s, "media_marker", 12);
                    if (!text && !media) continue;
                    if (text && !last_media && at > 0) buf[at++] = '\n';
                    last_media = media;
                    if (t && t->t == J_STR) { memcpy(buf + at, t->u.s.s, t->u.s.n); at += t->u.s.n; }
                }
                jv_set(a, m, "content", jv_str(a, buf, at));
            }
            jv_push(a, msgs, m);
        }
    }
    jv *ctx = jv_map(a);
    jv_set(a, ctx, "messages", msgs);
    jv_set(a, ctx, "bos_token", jv_str(a, c->bos, strlen(c->bos)));
    jv_set(a, ctx, "eos_token", jv_str(a, c->eos, strlen(c->eos)));
    jv_set(a, ctx, "enable_thinking", jv_bool(enable_thinking));
    if (tools) jv_set(a, ctx, "tools", tools);
    for (size_t i = 0; extra && extra->t == J_MAP && i < extra->u.m.n; i++) jv_set(a, ctx, extra->u.m.k[i]->u.s.s, extra->u.m.v[i]);
    jv_set(a, ctx, "enable_thinking", jv_bool(enable_thinking));
    if (add_generation_prompt) jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
    char why[256], *out = NULL;
    size_t n = 0;
    if (jinja_render_prog(a, c->prog, ctx, &out, &n, why, sizeof(why)) != 0) {
        if (getenv("AG_AUTOPARSER_TRACE")) fprintf(stderr, "render failed: %s\n", why);
        return NULL;
    }
    if (getenv("AG_AUTOPARSER_TRACE")) fprintf(stderr, "render (%zu bytes):\n%.*s\n--\n", n, (int)n, out);
    return out;
}

static int render_t(const ag_chat *c, jarena *a, jv *ctx, char **out, size_t *n, char *why, size_t why_len) {
    return jinja_render_prog(a, c->prog, ctx, out, n, why, why_len);
}
static int render_te(const ag_chat *c, jarena *a, jv *ctx, char **out, size_t *n, jinja_ends *ends, char *why, size_t why_len) {
    return jinja_render_prog_ends(a, c->prog, ctx, out, n, ends, why, why_len);
}

static void token_text(const ag_model *m, const char *key, char *buf, size_t len) {
    buf[0] = 0;
    int64_t k = gguf_find_key(m->gguf, key);
    if (k < 0) return;
    int32_t id = (int32_t)gguf_get_val_u32(m->gguf, k);
    int n = ag_token_piece(m, id, 1, buf, len - 1);
    buf[n > 0 && (size_t)n < len ? n : 0] = 0;
}

#define USER_MSG "U_USER_MSG Hello END_U"
#define USER_MSG_TWO "V_USER_MSG Hello END_V"
#define ASSISTANT_MSG "A_ASST_MSG I can help END_A"

typedef struct { int marker; const char *s; size_t n; } seg;

static size_t segmentize(const char *t, size_t len, seg *out, size_t max) {
    size_t made = 0, last = 0;
    int in_marker = 0;
    char opener = 0;
    for (size_t i = 0; i < len; i++) {
        if (!in_marker && (t[i] == '<' || t[i] == '[')) {
            if (last < i && made < max) out[made++] = (seg){0, t + last, i - last};
            last = i;
            in_marker = 1;
            opener = t[i];
        } else if (in_marker && ((opener == '<' && t[i] == '>') || (opener == '[' && t[i] == ']'))) {
            if (made < max) out[made++] = (seg){1, t + last, i - last + 1};
            last = i + 1;
            in_marker = 0;
        }
    }
    if (last < len && made < max) out[made++] = (seg){0, t + last, len - last};
    return made;
}

static int seg_eq(const seg *a, const seg *b) { return a->marker == b->marker && a->n == b->n && memcmp(a->s, b->s, a->n) == 0; }

static char *trimmed(const char *s, size_t n, size_t *out_n) {
    while (n && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\v' || *s == '\f')) { s++; n--; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == '\v' || s[n - 1] == '\f')) n--;
    char *r = malloc(n + 1);
    memcpy(r, s, n);
    r[n] = 0;
    *out_n = n;
    return r;
}

static char *dup_n(const char *s, size_t n) {
    char *r = malloc(n + 1);
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}

static void diff_split(const char *L, size_t ln, const char *R, size_t rn, char **left, size_t *left_len, char **right, size_t *right_len) {
    seg ls_[512], rs_[512];
    const size_t nl = segmentize(L, ln, ls_, 512), nr = segmentize(R, rn, rs_, 512);
    if (!nl || !nr) {
        *left = dup_n(L, nr ? 0 : ln), *left_len = nr ? 0 : ln;
        *right = dup_n(R, nl ? 0 : rn), *right_len = nl ? 0 : rn;
        return;
    }
    size_t a = 0, ae = nl - 1, b = 0, be = nr - 1;
    int l_done = 0, r_done = 0;
    while (a != ae && b != be) {
        int moved = 0;
        if (seg_eq(&ls_[a], &rs_[b])) { a++; b++; moved = 1; }
        if (seg_eq(&ls_[ae], &rs_[be])) {
            if (a != ae) ae--; else l_done = 1;
            if (b != be) be--; else r_done = 1;
            moved = 1;
        }
        if (!moved) break;
    }
    if (a == ae && b != be) {
        if (seg_eq(&ls_[a], &rs_[be])) { be--; l_done = 1; }
        else if (seg_eq(&ls_[a], &rs_[b])) { b++; l_done = 1; }
    } else if (b == be && a != ae) {
        if (seg_eq(&ls_[ae], &rs_[b])) { ae--; r_done = 1; }
        else if (seg_eq(&ls_[a], &rs_[b])) { a++; r_done = 1; }
    } else if (a == ae && b == be && seg_eq(&ls_[a], &rs_[b]) && ls_[a].marker) {
        l_done = r_done = 1;
    }
    const int text_suffix = !ls_[ae].marker && !rs_[be].marker, text_prefix = !rs_[b].marker && !ls_[a].marker;
    const size_t l_end = l_done ? ae : ae + 1, r_end = r_done ? be : be + 1;
    const char *lr = a < l_end ? ls_[a].s : L + ln, *rr = b < r_end ? rs_[b].s : R + rn;
    const size_t lrn = a < l_end ? (size_t)(ls_[l_end - 1].s + ls_[l_end - 1].n - lr) : 0;
    const size_t rrn = b < r_end ? (size_t)(rs_[r_end - 1].s + rs_[r_end - 1].n - rr) : 0;
    size_t suf = 0, pre = 0;
    if (text_suffix)
        while (suf < lrn && suf < rrn && lr[lrn - 1 - suf] == rr[rrn - 1 - suf]) suf++;
    if (text_prefix)
        while (pre < lrn - suf && pre < rrn - suf && lr[pre] == rr[pre]) pre++;
    const size_t left_n = lrn - pre - suf, right_n = rrn - pre - suf;
    if (!left_n && right_n && ln <= rn && memcmp(R, L, ln) == 0) {
        *left = dup_n("", 0), *left_len = 0;
        *right = dup_n(R + ln, rn - ln), *right_len = rn - ln;
        return;
    }
    *left = dup_n(lr + pre, left_n), *left_len = left_n;
    *right = dup_n(rr + pre, right_n), *right_len = right_n;
}

static char *diff_right(const char *L, size_t ln, const char *R, size_t rn, size_t *out_n) {
    char *l, *r;
    size_t lnn;
    diff_split(L, ln, R, rn, &l, &lnn, &r, out_n);
    free(l);
    return r;
}

static char *render_plain(const ag_chat *c, const char *messages_json, size_t *len) {
    jarena *a = jarena_new();
    char why[256], *out = NULL, *r = NULL;
    size_t n = 0;
    jv *msgs = jv_from_json(a, messages_json, strlen(messages_json), why, sizeof(why));
    jv *ctx = jv_map(a);
    jv_set(a, ctx, "messages", msgs);
    jv_set(a, ctx, "bos_token", jv_str(a, c->bos, strlen(c->bos)));
    jv_set(a, ctx, "eos_token", jv_str(a, c->eos, strlen(c->eos)));
    jv_set(a, ctx, "enable_thinking", jv_bool(1));
    if (msgs && render_t(c, a, ctx, &out, &n, why, sizeof(why)) == 0) {
        r = malloc(n + 1);
        memcpy(r, out, n + 1);
        *len = n;
    }
    jarena_free(a);
    return r;
}

static char *render_with(const ag_chat *c, const char *messages_json, int add_generation_prompt, int enable_thinking, size_t *len) {
    jarena *a = jarena_new();
    char why[256], *out = NULL, *r = NULL;
    size_t n = 0;
    jv *msgs = jv_from_json(a, messages_json, strlen(messages_json), why, sizeof(why));
    jv *ctx = jv_map(a);
    jv_set(a, ctx, "messages", msgs);
    jv_set(a, ctx, "bos_token", jv_str(a, c->bos, strlen(c->bos)));
    jv_set(a, ctx, "eos_token", jv_str(a, c->eos, strlen(c->eos)));
    jv_set(a, ctx, "enable_thinking", jv_bool(enable_thinking));
    if (add_generation_prompt) jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
    if (msgs && render_t(c, a, ctx, &out, &n, why, sizeof(why)) == 0) {
        r = dup_n(out, n);
        *len = n;
    }
    jarena_free(a);
    return r;
}

#define THINKING_CONTENT "REASON_PART I am thinking END_R"

static int is_ws(char ch) { return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f'; }
static size_t spaces_from(const char *s, size_t n, size_t i) { while (i < n && is_ws(s[i])) i++; return i; }
static size_t marker_from(const char *s, size_t n, size_t i) {
    if (i >= n || (s[i] != '<' && s[i] != '[')) return 0;
    const char *e = memchr(s + i + 1, s[i] == '<' ? '>' : ']', n - i - 1);
    return e ? (size_t)(e - s) + 1 : 0;
}
static int ends_with(const char *s, size_t n, const char *t, size_t tn) { return tn <= n && memcmp(s + n - tn, t, tn) == 0; }
static void set_marker(char *dst, const char *s, size_t n) {
    if (n >= 64) n = 63;
    memcpy(dst, s, n);
    dst[n] = 0;
}

static void find_reasoning_markers(ag_chat *c) {
    static const char *user = "{\"role\": \"user\", \"content\": \"" USER_MSG "\"}";
    char am[1024], bm[1024];
    size_t an = 0, bn = 0;
    snprintf(am, sizeof(am), "[%s, {\"role\": \"assistant\", \"content\": \"" ASSISTANT_MSG "\"}]", user);
    snprintf(bm, sizeof(bm), "[%s, {\"role\": \"assistant\", \"content\": \"" ASSISTANT_MSG "\", \"reasoning_content\": \"" THINKING_CONTENT "\"}]", user);
    char *A = render_with(c, am, 0, 1, &an), *B = render_with(c, bm, 0, 1, &bn);
    if (A && B) {
        char *l, *r;
        size_t ln, rn;
        diff_split(A, an, B, bn, &l, &ln, &r, &rn);
        const size_t tn = strlen(THINKING_CONTENT);
        if (rn && memmem(r, rn, THINKING_CONTENT, tn)) {
            int found = 0;
            for (size_t i = 0; i < bn && !found; i++) {
                const size_t m = marker_from(B, bn, i);
                if (!m) continue;
                const size_t j = spaces_from(B, bn, m);
                if (j + tn > bn || memcmp(B + j, THINKING_CONTENT, tn) != 0) continue;
                const size_t k = j + tn, m2 = marker_from(B, bn, spaces_from(B, bn, k));
                if (!m2) continue;
                const size_t e = spaces_from(B, bn, m2);
                set_marker(c->reasoning_start, B + i, j - i);
                set_marker(c->reasoning_end, B + k, e - k);
                found = 1;
            }
            if (!found) {
                const char *at = memmem(B, bn, THINKING_CONTENT, tn);
                const size_t k = (size_t)(at - B) + tn, p = spaces_from(B, bn, k), m2 = marker_from(B, bn, p);
                if (m2) set_marker(c->reasoning_end, B + p, spaces_from(B, bn, m2) - p);
            }
        }
        free(l);
        free(r);
    }
    free(A);
    free(B);
    snprintf(am, sizeof(am), "[%s]", user);
    A = render_with(c, am, 1, 0, &an);
    B = render_with(c, am, 1, 1, &bn);
    if (!A || !B) { free(A); free(B); return; }
    char *l, *r;
    size_t ln, rn, ltn, rtn;
    diff_split(A, an, B, bn, &l, &ln, &r, &rn);
    char *lt = trimmed(l, ln, &ltn), *rt = trimmed(r, rn, &rtn);
    if (!ltn && rn) {
        if (rtn && ends_with(B, bn, rt, rtn) && !c->reasoning_start[0]) set_marker(c->reasoning_start, r, rn);
    } else if (!rtn && ln) {
        if (ltn && ends_with(A, an, lt, ltn) && !c->reasoning_end[0]) {
            seg sg[512], kept[512];
            const size_t ns = segmentize(A, an, sg, 512);
            size_t nk = 0;
            for (size_t i = 0; i < ns; i++) {
                size_t tn2;
                char *tt = trimmed(sg[i].s, sg[i].n, &tn2);
                if (tn2) kept[nk++] = sg[i];
                free(tt);
            }
            if (nk >= 2 && kept[nk - 1].n == ltn && memcmp(kept[nk - 1].s, lt, ltn) == 0 && kept[nk - 2].marker)
                set_marker(c->reasoning_start, kept[nk - 2].s, kept[nk - 2].n);
            set_marker(c->reasoning_end, l, ln);
        }
    } else if (ltn && rtn) {
        for (int dir = 0; dir < 2; dir++) {
            const char *base = dir == 0 ? B : A, *ext = dir == 0 ? A : B;
            const size_t basen = dir == 0 ? bn : an, extn = dir == 0 ? an : bn, len = basen < 64 ? basen : 64;
            const char *pos = NULL;
            for (const char *p = ext; (p = memmem(p, (size_t)(ext + extn - p), base + basen - len, len)); p++) pos = p;
            if (!pos || (size_t)(pos - ext) + len >= extn) continue;
            size_t xn;
            char *extra = trimmed(pos + len, (size_t)(ext + extn - pos - len), &xn);
            seg sg[64], kept[64];
            const size_t ns = xn ? segmentize(extra, xn, sg, 64) : 0;
            size_t nk = 0;
            for (size_t i = 0; i < ns; i++) {
                size_t tn2;
                char *tt = trimmed(sg[i].s, sg[i].n, &tn2);
                if (tn2) kept[nk++] = sg[i];
                free(tt);
            }
            const int two = nk == 2 && kept[0].marker && kept[1].marker;
            if (two) {
                if (!c->reasoning_start[0]) set_marker(c->reasoning_start, kept[0].s, kept[0].n);
                if (!c->reasoning_end[0]) set_marker(c->reasoning_end, kept[1].s, kept[1].n);
            }
            free(extra);
            if (two) break;
        }
    }
    free(lt);
    free(rt);
    free(l);
    free(r);
    free(A);
    free(B);
}

static void find_user_marker(ag_chat *c) {
    static const char *user = "{\"role\": \"user\", \"content\": \"" USER_MSG "\"}";
    static const char *two = "{\"role\": \"user\", \"content\": \"" USER_MSG_TWO "\"}";
    static const char *asst = "{\"role\": \"assistant\", \"content\": \"" ASSISTANT_MSG "\"}";
    char am[512], bm[1024];
    size_t an = 0, bn = 0;
    snprintf(bm, sizeof(bm), "[%s]", user);
    char *A = render_plain(c, "[]", &an), *B = render_plain(c, bm, &bn);
    if (!A || !B) {
        free(A);
        free(B);
        snprintf(am, sizeof(am), "[%s, %s]", two, asst);
        snprintf(bm, sizeof(bm), "[%s, %s, %s]", two, asst, user);
        A = render_plain(c, am, &an);
        B = render_plain(c, bm, &bn);
        if (!A || !B) { free(A); free(B); return; }
    }
    size_t un = 0;
    char *u = diff_right(A, an, B, bn, &un);
    const char *from = u, *at = memmem(u, un, ASSISTANT_MSG, strlen(ASSISTANT_MSG));
    if (at) from = at + strlen(ASSISTANT_MSG);
    const char *upto = memmem(from, un - (size_t)(from - u), USER_MSG, strlen(USER_MSG));
    const size_t cn = upto ? (size_t)(upto - from) : un - (size_t)(from - u);
    seg segs[256];
    const size_t ns = segmentize(from, cn, segs, 256);
    char buf[sizeof(c->user_marker)];
    size_t bl = 0;
    int marker_seen = 0;
    for (size_t i = 0; i < ns; i++) {
        if (!marker_seen && segs[i].marker) {
            char low[256];
            size_t k = segs[i].n < sizeof(low) - 1 ? segs[i].n : sizeof(low) - 1;
            for (size_t j = 0; j < k; j++) low[j] = (char)((segs[i].s[j] >= 'A' && segs[i].s[j] <= 'Z') ? segs[i].s[j] + 32 : segs[i].s[j]);
            low[k] = 0;
            if (strstr(low, "end") || strstr(low, "close")) continue;
        }
        if (!marker_seen && !segs[i].marker) {
            size_t tn;
            char *t = trimmed(segs[i].s, segs[i].n, &tn);
            free(t);
            if (!tn) continue;
        }
        marker_seen |= segs[i].marker;
        if (bl + segs[i].n < sizeof(buf)) { memcpy(buf + bl, segs[i].s, segs[i].n); bl += segs[i].n; }
    }
    size_t tn;
    char *t = trimmed(buf, bl, &tn);
    if (tn < sizeof(c->user_marker)) memcpy(c->user_marker, t, tn + 1);
    free(t);
    free(u);
    free(A);
    free(B);
}

const char *ag_chat_user_marker(const ag_chat *c) { return c->user_marker; }
int ag_chat_gemma4(const ag_chat *c) { return c->gemma4; }
int ag_chat_parser(const ag_chat *c, int *think) {
    if (think) *think = c->think;
    if (c->oparser[0]) return AG_CHAT_PARSER_OLLAMA;
    return c->gemma4 ? AG_CHAT_PARSER_GEMMA4 : c->gptoss ? AG_CHAT_PARSER_GPT_OSS : c->inkling ? AG_CHAT_PARSER_INKLING : c->qwen3_coder ? AG_CHAT_PARSER_QWEN3_CODER
         : c->has_ap ? AG_CHAT_PARSER_AUTO : AG_CHAT_PARSER_NONE;
}
const struct ag_autoparser *ag_chat_autoparser(const ag_chat *c) { return !c->gemma4 && !c->gptoss && !c->inkling && !c->qwen3_coder && c->has_ap ? &c->ap : NULL; }

typedef struct { char *s; size_t n, cap; } cbuf;
static void cb_add(cbuf *b, const char *t, size_t tn) {
    if (b->n + tn + 1 > b->cap) {
        b->cap = (b->n + tn + 1) * 2;
        b->s = realloc(b->s, b->cap);
    }
    if (tn) memcpy(b->s + b->n, t, tn);
    b->n += tn;
    b->s[b->n] = 0;
}
static void str_add(char **s, size_t *n, const char *t, size_t tn) {
    *s = realloc(*s, *n + tn + 1);
    if (tn) memcpy(*s + *n, t, tn);
    *n += tn;
    (*s)[*n] = 0;
}

static size_t bos_cut(const ag_chat *c, const char *s, size_t n, const jinja_ends *e) {
    const size_t bl = strlen(c->bos);
    return c->add_bos && bl && e->n_parts && !e->first_input && e->first_len >= bl && n >= bl && memcmp(s, c->bos, bl) == 0 ? bl : 0;
}
static size_t eos_cut(const ag_chat *c, const char *s, size_t n, const jinja_ends *e) {
    const size_t el = strlen(c->eos);
    return c->add_eos && el && e->n_parts && !e->last_input && e->last_len >= el && n >= el && memcmp(s + n - el, c->eos, el) == 0 ? el : 0;
}

int ag_chat_user_starts(const ag_chat *c, const int32_t *ids, int n, int *starts, int max) {
    int made = 0;
    const int k = c->n_user_ids;
    if (k <= 0) return 0;
    for (int i = 0; i + k <= n; i++)
        if (memcmp(ids + i, c->user_ids, sizeof(int32_t) * (size_t)k) == 0) {
            if (made < max) starts[made] = i;
            made++;
        }
    return made;
}

ag_chat *ag_chat_for_model(const ag_model *m, char *why, size_t why_len) { return ag_chat_for_model_with(m, NULL, why, why_len); }

static void patch_gpt_oss(char *t, size_t *n) {
    static const char *from = "{%- if \"<|channel|>analysis<|message|>\" in message.content or \"<|channel|>final<|message|>\" in message.content %}",
                      *to = "{%- if false %}";
    if (!strstr(t, "<|channel|>") || !strstr(t, "in message.content or")) return;
    const size_t fl = strlen(from), tl = strlen(to);
    for (char *f = strstr(t, from); f; f = strstr(f + tl, from)) {
        memcpy(f, to, tl);
        memmove(f + tl, f + fl, *n - (size_t)(f + fl - t) + 1);
        *n -= fl - tl;
    }
}

const ag_chat *ag_chat_pick(const ag_chat *c, int has_tools) { return c && has_tools && c->tool_use ? c->tool_use : c; }

const ag_chat *ag_chat_for_request(const ag_chat *c, const char *request, size_t request_len) {
    if (!c || !c->tool_use || !request) return c;
    jarena *a = jarena_new();
    char w[64];
    jv *r = jv_from_json(a, request, request_len, w, sizeof(w)), *tools = r && r->t == J_MAP ? jv_get(r, "tools") : NULL;
    const int has = tools && tools->t == J_LIST && tools->u.l.n > 0;
    jarena_free(a);
    return ag_chat_pick(c, has);
}

static int harmony_words(const ag_model *m) {
    static const char *const want[] = {"<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|call|>"};
    int found = 0;
    for (int32_t i = 0, nv = ag_model_n_vocab(m); i < nv && found != (1 << 5) - 1; i++) {
        const char *s;
        size_t sl;
        const int ty = ag_token_type(m, i, &s, &sl);
        if (ty != 3 && ty != 4) continue;
        for (int w = 0; w < 5; w++)
            if (sl == strlen(want[w]) && !memcmp(s, want[w], sl)) found |= 1 << w;
    }
    return found == (1 << 5) - 1;
}

ag_chat *ag_chat_for_model_or_ollama(const ag_model *m, const char *tmpl, const char *ollama_tmpl, char *why, size_t why_len) {
    const int64_t k = gguf_find_key(m->gguf, "tokenizer.chat_template"), ku = gguf_find_key(m->gguf, "tokenizer.chat_template.tool_use");
    if (tmpl || k >= 0 || ku >= 0 || !ollama_tmpl) return ag_chat_for_model_with(m, tmpl, why, why_len);
    ag_otmpl *go = ag_otmpl_parse(ollama_tmpl, strlen(ollama_tmpl), why, why_len);
    if (!go) return NULL;
    ag_chat *c = calloc(1, sizeof(*c));
    c->go = go;
    if (harmony_words(m)) {
        c->gptoss = 1, c->supports_thinking = 1;
        snprintf(c->user_marker, sizeof(c->user_marker), "<|start|>user");
        snprintf(c->reasoning_start, sizeof(c->reasoning_start), "<|channel|>analysis<|message|>");
        snprintf(c->reasoning_end, sizeof(c->reasoning_end), "<|end|>");
        char inner[128];
        const int ku = ag_tokenize(m, c->user_marker, strlen(c->user_marker), 1, c->user_ids, 32, inner, sizeof(inner));
        c->n_user_ids = ku > 0 ? ku : 0;
    }
    char open[64], close[64];
    if (ag_otmpl_think_tags(go, open, sizeof(open), close, sizeof(close))) {
        c->ap.a = jarena_new();
        c->ap.reasoning.mode = AP_REASONING_TAG_BASED;
        c->ap.reasoning.start = jarena_strndup(c->ap.a, open, strlen(open));
        c->ap.reasoning.end = jarena_strndup(c->ap.a, close, strlen(close));
        c->ap.content.mode = AP_CONTENT_PLAIN;
        c->ap.format.mode = AP_TOOLS_NONE;
        c->ap.user_start = c->ap.assistant_start = "";
        c->ap.complete = 1;
        c->has_ap = 1;
        c->supports_thinking = 1;
        snprintf(c->reasoning_start, sizeof(c->reasoning_start), "%s", open);
        snprintf(c->reasoning_end, sizeof(c->reasoning_end), "%s", close);
    }
    token_text(m, "tokenizer.ggml.bos_token_id", c->bos, sizeof(c->bos));
    token_text(m, "tokenizer.ggml.eos_token_id", c->eos, sizeof(c->eos));
    c->add_bos = ag_token_bos_added(m) >= 0;
    c->add_eos = ag_token_eos_added(m) >= 0;
    return c;
}

static oa_think chat_othink(const ag_chat *c, const oa_think *req) {
    if (c->othinking_ok) return oa_resolve_thinking(req, &c->othinking);
    oa_think t = *req;
    if (t.k == OT_NIL && c->supports_thinking) t.k = OT_BOOL, t.b = 1;
    return t;
}
ag_chat *ag_chat_for_model_ollama(const ag_model *m, const char *tmpl, const char *ollama_tmpl, const char *renderer, const char *parser,
                                  int thinks, char *why, size_t why_len) {
    const int64_t k = gguf_find_key(m->gguf, "tokenizer.chat_template"), ku = gguf_find_key(m->gguf, "tokenizer.chat_template.tool_use");
    if (tmpl || k >= 0 || ku >= 0) return ag_chat_for_model_with(m, tmpl, why, why_len);
    ag_chat *c = NULL;
    if (renderer && *renderer) {
        if (!ag_orender_known(renderer) && !ollama_tmpl) {
            ag_say(why, why_len, "its chat is Ollama's built-in renderer \"%s\", which AIGearbox does not run yet", renderer);
            return NULL;
        }
        if (ag_orender_known(renderer)) {
            c = calloc(1, sizeof(*c));
            snprintf(c->orender, sizeof(c->orender), "%s", renderer);
            token_text(m, "tokenizer.ggml.bos_token_id", c->bos, sizeof(c->bos));
            token_text(m, "tokenizer.ggml.eos_token_id", c->eos, sizeof(c->eos));
            c->add_bos = ag_token_bos_added(m) >= 0;
            c->add_eos = ag_token_eos_added(m) >= 0;
        }
    }
    if (!c) c = ag_chat_for_model_or_ollama(m, NULL, ollama_tmpl, why, why_len);
    if (!c) return NULL;
    if (parser && *parser && ag_oparser_known(parser)) {
        snprintf(c->oparser, sizeof(c->oparser), "%s", parser);
        ag_oparser *p = ag_oparser_new(parser);
        if (ag_oparser_thinking_support(p)) thinks = 1;
        ag_oparser_free(p);
    }
    if (c->orender[0]) {
        c->supports_thinking = thinks;
        oa_thinking t;
        if (ag_orender_thinking(c->orender, &t)) {
            if (!thinks) {
                memset(&t, 0, sizeof(t));
                t.n = 1, t.v[0].k = OT_BOOL, t.v[0].b = 0, t.def = t.v[0];
            } else {
                const oa_think yes = {OT_BOOL, 1, {"", 0}};
                if (t.def.k == OT_BOOL && !t.def.b && oa_thinking_supports(&t, &yes)) t.def = yes;
                if (!strcmp(c->orender, "qwen3.8")) t.def.k = OT_STR, t.def.s = OSL("medium");
            }
            c->othinking = t, c->othinking_ok = 1;
        }
    }
    return c;
}

ag_chat *ag_chat_for_model_with(const ag_model *m, const char *tmpl, char *why, size_t why_len) {
    int64_t k = gguf_find_key(m->gguf, "tokenizer.chat_template"), ku = tmpl ? -1 : gguf_find_key(m->gguf, "tokenizer.chat_template.tool_use");
    const char *tool_use = ku >= 0 && gguf_get_kv_type(m->gguf, ku) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, ku) : NULL;
    const char *def = k >= 0 && gguf_get_kv_type(m->gguf, k) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, k) : NULL;
    if (!tmpl && (!def || !*def || !strcmp(def, "chatml")) && tool_use) def = tool_use, tool_use = NULL;
    if (!tmpl && !def) {
        ag_say(why, why_len, "the model has no chat template (tokenizer.chat_template)");
        return NULL;
    }
    ag_chat *c = calloc(1, sizeof(*c));
    const char *t = tmpl ? tmpl : def;
    c->tmpl_len = strlen(t);
    c->tmpl = malloc(c->tmpl_len + 1);
    memcpy(c->tmpl, t, c->tmpl_len + 1);
    if (!tmpl) patch_gpt_oss(c->tmpl, &c->tmpl_len);
    if (tool_use) {
        char w[256];
        c->tool_use = ag_chat_for_model_with(m, tool_use, w, sizeof(w));
        if (!c->tool_use) fprintf(stderr, "the model's tool_use chat template is left out: %s\n", w);
    }
    if (!(c->prog = jinja_compile(c->tmpl, c->tmpl_len, why, why_len))) { ag_chat_free(c); return NULL; }
    ag_tmpl_caps_get(c->tmpl, c->tmpl_len, &c->caps);
    if (getenv("AG_SAY_CAPS"))
        fprintf(stderr, "caps: object_arguments %d parallel_tool_calls %d preserve_reasoning %d reasoning_effort %d string_content %d "
                "system_role %d tool_calls %d tools %d typed_content %d\n", c->caps.object_arguments, c->caps.parallel_tool_calls,
                c->caps.preserve_reasoning, c->caps.reasoning_effort, c->caps.string_content, c->caps.system_role, c->caps.tool_calls,
                c->caps.tools, c->caps.typed_content);
    token_text(m, "tokenizer.ggml.bos_token_id", c->bos, sizeof(c->bos));
    token_text(m, "tokenizer.ggml.eos_token_id", c->eos, sizeof(c->eos));

    c->channel = strstr(c->tmpl, "<|channel|>") != NULL;
    find_user_marker(c);
    find_reasoning_markers(c);
    c->add_bos = ag_token_bos_added(m) >= 0;
    c->add_eos = ag_token_eos_added(m) >= 0;
    c->gemma4 = strstr(c->tmpl, "'<|tool_call>call:'") != NULL;
    c->gptoss = !c->gemma4 && c->channel && !strstr(c->tmpl, "chat_format=llm-jp-harmony-v1") &&
                !(strstr(c->tmpl, "<|constrain|>xml") && strstr(c->tmpl, "rfl:parameter"));
    c->inkling = !c->gemma4 && !c->gptoss && strstr(c->tmpl, "<|message_user|>") && strstr(c->tmpl, "<|content_image|>");
    c->qwen3_coder = !c->gemma4 && !c->gptoss && !c->inkling && strstr(c->tmpl, "<tool_call>") && strstr(c->tmpl, "<function=") && strstr(c->tmpl, "<parameter=") &&
                     !strstr(c->tmpl, "'<tool_call><function=' ~ tool_call.name ~ '>'");
    c->think = strstr(c->tmpl, "<think>") != NULL;
    const char *say_ap = getenv("AG_SAY_AUTOPARSER");
    if ((!c->gemma4 && !c->gptoss && !c->inkling && !c->qwen3_coder) || (say_ap && !strcmp(say_ap, "all"))) {
        c->has_ap = ag_autoparser_analyze(&c->ap, c->tmpl, &c->caps, ap_render, c, c->ap_error, sizeof(c->ap_error)) == 0;
        if (say_ap) {
            if (c->has_ap) ag_autoparser_print(&c->ap, stderr);
            else fprintf(stderr, "no analysis: %s\n", c->ap_error);
        }
        if (c->has_ap && !c->gemma4 && !c->gptoss && !c->inkling && !c->qwen3_coder) {
            snprintf(c->user_marker, sizeof(c->user_marker), "%s", c->ap.user_start);
            snprintf(c->reasoning_start, sizeof(c->reasoning_start), "%s", c->ap.reasoning.start);
            snprintf(c->reasoning_end, sizeof(c->reasoning_end), "%s", c->ap.reasoning.end);
        }
    }
    c->supports_thinking = c->gemma4 || c->gptoss || c->inkling ? 1 : c->qwen3_coder ? c->think : c->has_ap && c->ap.reasoning.mode != AP_REASONING_NONE;
    if (!c->gemma4 && !c->gptoss && !c->inkling && !c->qwen3_coder && !c->has_ap) {
        ag_say(why, why_len, "Unable to generate parser for this template. Automatic parser generation failed: %s", c->ap_error);
        ag_chat_free(c);
        return NULL;
    }
    {
        static const char *first = "{\"messages\": [{\"role\": \"user\", \"content\": \"test\"}], \"chat_template_kwargs\": "
                                    "{\"enable_thinking\": true}}";
        char *p = NULL;
        size_t pn = 0;
        if (ag_chat_render(c, first, strlen(first), &p, &pn, why, why_len) != 0) { ag_chat_free(c); return NULL; }
        free(p);
    }
    if (c->gemma4) snprintf(c->user_marker, sizeof(c->user_marker), "<|turn>user");
    if (c->inkling) {
        snprintf(c->user_marker, sizeof(c->user_marker), "<|message_user|>");
        snprintf(c->reasoning_start, sizeof(c->reasoning_start), "<|content_thinking|>");
        snprintf(c->reasoning_end, sizeof(c->reasoning_end), "<|end_message|>");
    }
    if (c->gptoss) {
        snprintf(c->user_marker, sizeof(c->user_marker), "<|start|>user");
        snprintf(c->reasoning_start, sizeof(c->reasoning_start), "<|channel|>analysis<|message|>");
        snprintf(c->reasoning_end, sizeof(c->reasoning_end), "<|end|>");
    }
    if (c->user_marker[0]) {
        char inner[128];
        int k = ag_tokenize(m, c->user_marker, strlen(c->user_marker), 1, c->user_ids, 32, inner, sizeof(inner));
        c->n_user_ids = k > 0 ? k : 0;
    }
    return c;
}

void ag_chat_free(ag_chat *c) {
    if (!c) return;
    ag_otmpl_free(c->go);
    ag_chat_free(c->tool_use);
    ag_autoparser_free(&c->ap);
    jinja_prog_free(c->prog);
    free(c->tmpl);
    free(c);
}

static int is_str(const jv *v) { return v && v->t == J_STR; }
static int str_eq(const jv *v, const char *s) { return is_str(v) && strlen(s) == v->u.s.n && memcmp(v->u.s.s, s, v->u.s.n) == 0; }

static jv *message_again(jarena *a, const jv *m, char *why, size_t why_len) {
    if (!m || m->t != J_MAP) { ag_say(why, why_len, "a message is not an object"); return NULL; }
    jv *role = jv_get(m, "role"), *content = jv_get(m, "content"), *tcs = jv_get(m, "tool_calls");
    if (!is_str(role)) { ag_say(why, why_len, "a message has no role"); return NULL; }
    if (!str_eq(role, "assistant") && !content) { ag_say(why, why_len, "All non-assistant messages must contain 'content'"); return NULL; }
    if (str_eq(role, "assistant") && !content && !tcs) {
        ag_say(why, why_len, "Assistant message must contain either 'content' or 'tool_calls'!");
        return NULL;
    }
    jv *out = jv_map(a);
    jv_set(a, out, "role", role);
    if (is_str(content) && content->u.s.n) jv_set(a, out, "content", content);
    else if (content && content->t == J_LIST && content->u.l.n) {
        jv *parts = jv_list(a);
        int media = 0;
        for (size_t i = 0; i < content->u.l.n; i++) {
            jv *p = content->u.l.a[i], *type = jv_get(p, "type"), *text = jv_get(p, "text");
            if (!is_str(type)) { ag_say(why, why_len, "Missing content part type"); return NULL; }
            if (!str_eq(type, "text") && !str_eq(type, "media_marker")) {
                ag_say(why, why_len, "Unsupported content part type: \"%s\"", type->u.s.s);
                return NULL;
            }
            if (!is_str(text)) { ag_say(why, why_len, "a content part has no text"); return NULL; }
            media |= str_eq(type, "media_marker");
            jv *np = jv_map(a);
            jv_set(a, np, "type", type);
            jv_set(a, np, "text", text);
            jv_push(a, parts, np);
        }
        if (media) {
            size_t total = 0;
            for (size_t i = 0; i < parts->u.l.n; i++) total += jv_get(parts->u.l.a[i], "text")->u.s.n + 1;
            char *buf = malloc(total + 1);
            size_t at = 0;
            int last_media = 0;
            for (size_t i = 0; i < parts->u.l.n; i++) {
                jv *p = parts->u.l.a[i], *text = jv_get(p, "text");
                int is_media = str_eq(jv_get(p, "type"), "media_marker");
                int nl = is_media ? 0 : (!last_media && at > 0);
                last_media = is_media;
                if (nl) buf[at++] = '\n';
                memcpy(buf + at, text->u.s.s, text->u.s.n);
                at += text->u.s.n;
            }
            jv_set(a, out, "content", jv_str(a, buf, at));
            free(buf);
        } else jv_set(a, out, "content", parts);
    } else if (content && content->t != J_STR && content->t != J_LIST && content->t != J_NONE) {
        ag_say(why, why_len, "Invalid 'content' type: expected string or array");
        return NULL;
    } else jv_set(a, out, "content", jv_str(a, "", 0));
    jv *rc = jv_get(m, "reasoning_content"), *name = jv_get(m, "name"), *tcid = jv_get(m, "tool_call_id");
    if (is_str(rc) && rc->u.s.n) jv_set(a, out, "reasoning_content", rc);
    if (is_str(name) && name->u.s.n) jv_set(a, out, "name", name);
    if (is_str(tcid) && tcid->u.s.n) jv_set(a, out, "tool_call_id", tcid);
    if (tcs && tcs->t == J_LIST && tcs->u.l.n) {
        jv *list = jv_list(a);
        for (size_t i = 0; i < tcs->u.l.n; i++) {
            jv *tc = tcs->u.l.a[i], *fn = jv_get(tc, "function");
            if (!str_eq(jv_get(tc, "type"), "function")) { ag_say(why, why_len, "Unsupported tool call type"); return NULL; }
            if (!fn || fn->t != J_MAP || !is_str(jv_get(fn, "name"))) { ag_say(why, why_len, "Missing tool call name"); return NULL; }
            jv *args = jv_get(fn, "arguments");
            if (!args) { ag_say(why, why_len, "a tool call has no arguments"); return NULL; }
            jv *nf = jv_map(a), *ntc = jv_map(a);
            jv_set(a, nf, "name", jv_get(fn, "name"));
            if (is_str(args)) jv_set(a, nf, "arguments", args);
            else {
                size_t dl = 0;
                char *dumped = jv_dump(a, args, &dl);
                jv_set(a, nf, "arguments", jv_str(a, dumped, dl));
            }
            jv_set(a, ntc, "type", jv_str(a, "function", 8));
            jv_set(a, ntc, "function", nf);
            jv *id = jv_get(tc, "id");
            if (is_str(id) && id->u.s.n) jv_set(a, ntc, "id", id);
            jv_push(a, list, ntc);
        }
        jv_set(a, out, "tool_calls", list);
    }
    return out;
}

int ag_chat_render(const ag_chat *c, const char *request, size_t request_len, char **prompt, size_t *prompt_len, char *why,
                   size_t why_len) {
    return ag_chat_render_ex(c, request, request_len, prompt, prompt_len, NULL, why, why_len);
}

static char *content_text(const jv *m, size_t *n) {
    const jv *content = jv_get(m, "content");
    if (is_str(content)) { *n = content->u.s.n; return dup_n(content->u.s.s, content->u.s.n); }
    size_t total = 0;
    for (size_t k = 0; content && content->t == J_LIST && k < content->u.l.n; k++) {
        const jv *t = jv_get(content->u.l.a[k], "text");
        if (str_eq(jv_get(content->u.l.a[k], "type"), "text") && is_str(t)) total += t->u.s.n + 2;
    }
    char *r = malloc(total + 1);
    size_t at = 0;
    for (size_t k = 0; content && content->t == J_LIST && k < content->u.l.n; k++) {
        const jv *t = jv_get(content->u.l.a[k], "text");
        if (!str_eq(jv_get(content->u.l.a[k], "type"), "text") || !is_str(t)) continue;
        if (at) { memcpy(r + at, "\n\n", 2); at += 2; }
        memcpy(r + at, t->u.s.s, t->u.s.n);
        at += t->u.s.n;
    }
    r[at] = 0;
    *n = at;
    return r;
}

struct ag_oparser *ag_chat_oparser(const ag_chat *c, const char *request, size_t request_len, struct jarena **arena, char *why, size_t why_len) {
    *arena = NULL;
    if (!c || !c->oparser[0]) { ag_say(why, why_len, "the model reads its answer with no Ollama parser"); return NULL; }
    jarena *a = jarena_new();
    oa_req q;
    if (oa_request(a, request, request_len, 1, c->othinking_ok ? &c->othinking : NULL, &q, why, why_len) != 0) { jarena_free(a); return NULL; }
    const oa_think think = chat_othink(c, &q.think);
    ag_oparser *p = ag_oparser_new(c->oparser);
    ag_oparser_init(p, a, q.tools, q.tools_nil ? -1 : q.n_tools, q.n ? &q.msgs[q.n - 1] : NULL, &think);
    ag_oparser_read_thought(p, q.n ? &q.msgs[q.n - 1] : NULL);
    *arena = a;
    return p;
}

static void cut_leading_bos(const ag_chat *c, char **prompt, size_t *prompt_len) {
    if (!c->add_bos) return;
    const char *lb = c->orender[0] ? ag_orender_bos(c->orender) : "";
    size_t n = *lb && *prompt_len >= strlen(lb) && !memcmp(*prompt, lb, strlen(lb)) ? strlen(lb) : 0;
    if (!n && *prompt_len >= 5 && !memcmp(*prompt, "<bos>", 5)) n = 5;
    if (n) { memmove(*prompt, *prompt + n, *prompt_len - n + 1); *prompt_len -= n; }
}

int ag_chat_render_ex(const ag_chat *c, const char *request, size_t request_len, char **prompt, size_t *prompt_len, ag_chat_continued *cont,
                      char *why, size_t why_len) {
    if (c->orender[0]) {
        if (cont) memset(cont, 0, sizeof(*cont));
        jarena *a = jarena_new();
        oa_req q;
        if (oa_request(a, request, request_len, 1, c->othinking_ok ? &c->othinking : NULL, &q, why, why_len) != 0) { jarena_free(a); return -1; }
        const oa_think think = chat_othink(c, &q.think);
        osb out = {0};
        if (ag_orender(c->orender, a, q.msgs, q.n, q.tools, q.tools_nil ? 0 : q.n_tools, &think, &out, why, why_len) != 0) {
            sb_free(&out);
            jarena_free(a);
            return -1;
        }
        jarena_free(a);
        *prompt = out.s ? out.s : calloc(1, 1), *prompt_len = out.n;
        cut_leading_bos(c, prompt, prompt_len);
        return 0;
    }
    if (c->go) {
        if (cont) memset(cont, 0, sizeof(*cont));
        if (ag_otmpl_render(c->go, request, request_len, prompt, prompt_len, why, why_len) != 0) return -1;
        cut_leading_bos(c, prompt, prompt_len);
        if (cont && c->gptoss) {
            static const char sa[] = "<|start|>assistant";
            const char *last = NULL;
            for (const char *f = memmem(*prompt, *prompt_len, sa, sizeof(sa) - 1); f;
                 f = memmem(f + 1, *prompt_len - (size_t)(f + 1 - *prompt), sa, sizeof(sa) - 1))
                last = f;
            if (last) {
                cont->opening = dup_n(last, *prompt_len - (size_t)(last - *prompt));
                cont->opening_len = *prompt_len - (size_t)(last - *prompt);
            }
            return 0;
        }
        if (cont && c->has_ap && c->ap.reasoning.start && *c->ap.reasoning.start) {
            size_t e = *prompt_len;
            while (e && ((unsigned char)(*prompt)[e - 1] <= ' ')) e--;
            const size_t tl = strlen(c->ap.reasoning.start);
            if (e >= tl && !memcmp(*prompt + e - tl, c->ap.reasoning.start, tl)) {
                cont->opening = dup_n(*prompt + e - tl, *prompt_len - (e - tl));
                cont->opening_len = *prompt_len - (e - tl);
            }
        }
        return 0;
    }
    jarena *a = jarena_new();
    char *cont_content = NULL, *cont_reasoning = NULL;
    size_t cont_content_n = 0, cont_reasoning_n = 0;
    if (cont) memset(cont, 0, sizeof(*cont));
    jv *r = jv_from_json(a, request, request_len, why, why_len);
    if (!r) goto fail;
    if (r->t != J_MAP) { ag_say(why, why_len, "the request is not a JSON object"); goto fail; }
    jv *msgs = jv_get(r, "messages");
    if (!msgs || msgs->t != J_LIST) { ag_say(why, why_len, "the request has no \"messages\" array"); goto fail; }
    jv *messages = jv_list(a);
    for (size_t i = 0; i < msgs->u.l.n; i++) {
        jv *m = message_again(a, msgs->u.l.a[i], why, why_len);
        if (!m) goto fail;
        jv_push(a, messages, m);
    }
    if (!c->channel)
        for (size_t i = 0; i < messages->u.l.n; i++)
            if (str_eq(jv_get(messages->u.l.a[i], "role"), "developer")) jv_set(a, messages->u.l.a[i], "role", jv_str(a, "system", 6));
    if (!c->caps.system_role && messages->u.l.n && str_eq(jv_get(messages->u.l.a[0], "role"), "system")) {
        jv *first = messages->u.l.a[0];
        if (messages->u.l.n > 1) {
            jv *second = messages->u.l.a[1], *c1 = jv_get(first, "content"), *c2 = jv_get(second, "content");
            if (!is_str(c1) || !is_str(c2)) { ag_say(why, why_len, "a system message to merge is not text"); goto fail; }
            size_t n = c1->u.s.n + 1 + c2->u.s.n;
            char *buf = malloc(n);
            memcpy(buf, c1->u.s.s, c1->u.s.n);
            buf[c1->u.s.n] = '\n';
            memcpy(buf + c1->u.s.n + 1, c2->u.s.s, c2->u.s.n);
            jv_set(a, second, "content", jv_str(a, buf, n));
            free(buf);
        }
        for (size_t i = 0; i + 1 < messages->u.l.n; i++) messages->u.l.a[i] = messages->u.l.a[i + 1];
        messages->u.l.n--;
    }
    if (c->caps.object_arguments)
        for (size_t i = 0; i < messages->u.l.n; i++) {
            jv *tcs = jv_get(messages->u.l.a[i], "tool_calls");
            for (size_t k = 0; tcs && k < tcs->u.l.n; k++) {
                jv *fn = jv_get(tcs->u.l.a[k], "function"), *args = jv_get(fn, "arguments");
                if (!is_str(args)) continue;
                char inner[256];
                jv *parsed = jv_from_json(a, args->u.s.s, args->u.s.n, inner, sizeof(inner));
                if (!parsed) { ag_say(why, why_len, "Failed to parse tool call arguments as JSON: %s", inner); goto fail; }
                jv_set(a, fn, "arguments", parsed);
            }
        }
    int only_string = c->caps.string_content && !c->caps.typed_content, only_typed = !c->caps.string_content && c->caps.typed_content;
    for (size_t i = 0; (only_string || only_typed) && i < messages->u.l.n; i++) {
        jv *m = messages->u.l.a[i], *content = jv_get(m, "content");
        if (only_typed && is_str(content)) {
            jv *part = jv_map(a), *l = jv_list(a);
            jv_set(a, part, "type", jv_str(a, "text", 4));
            jv_set(a, part, "text", content);
            jv_push(a, l, part);
            jv_set(a, m, "content", l);
        } else if (only_string && content && content->t == J_LIST) {
            size_t total = 1;
            for (size_t k = 0; k < content->u.l.n; k++) { jv *t = jv_get(content->u.l.a[k], "text"); total += (is_str(t) ? t->u.s.n : 0) + 1; }
            char *buf = malloc(total);
            size_t at = 0;
            int last_media = 0;
            for (size_t k = 0; k < content->u.l.n; k++) {
                jv *p = content->u.l.a[k], *t = jv_get(p, "text");
                int is_media = str_eq(jv_get(p, "type"), "media_marker");
                if (!is_media && !str_eq(jv_get(p, "type"), "text")) continue;
                if (!is_media && !last_media && at > 0) buf[at++] = '\n';
                last_media = is_media;
                if (is_str(t)) { memcpy(buf + at, t->u.s.s, t->u.s.n); at += t->u.s.n; }
            }
            jv_set(a, m, "content", jv_str(a, buf, at));
            free(buf);
        }
    }
    jv *tools_in = jv_get(r, "tools"), *tools = NULL;
    if (tools_in && tools_in->t != J_NONE) {
        if (tools_in->t != J_LIST) { ag_say(why, why_len, "Expected 'tools' to be an array"); goto fail; }
        if (tools_in->u.l.n) tools = jv_list(a);
        for (size_t i = 0; i < tools_in->u.l.n; i++) {
            jv *t = tools_in->u.l.a[i], *fn = jv_get(t, "function");
            if (!str_eq(jv_get(t, "type"), "function")) { ag_say(why, why_len, "Unsupported tool type"); goto fail; }
            if (!fn || fn->t != J_MAP || !is_str(jv_get(fn, "name"))) { ag_say(why, why_len, "Missing tool function"); goto fail; }
            jv *desc = jv_get(fn, "description"), *params = jv_get(fn, "parameters");
            jv *defer = jv_get(fn, "defer_loading");
            if (!defer) defer = jv_get(t, "defer_loading");
            jv *nf = jv_map(a), *nt = jv_map(a);
            jv_set(a, nf, "name", jv_get(fn, "name"));
            jv_set(a, nf, "description", is_str(desc) ? desc : jv_str(a, "", 0));
            jv_set(a, nf, "parameters", params ? jv_copy(a, params) : jv_map(a));
            if (defer && defer->t == J_BOOL && defer->u.b) jv_set(a, nf, "defer_loading", jv_bool(1));
            jv_set(a, nt, "type", jv_str(a, "function", 8));
            jv_set(a, nt, "function", nf);
            jv_push(a, tools, nt);
        }
    }
    jv *agp = jv_get(r, "add_generation_prompt");
    int add_generation_prompt = agp && agp->t == J_BOOL ? agp->u.b : 1, continued = 0;
    jv *cfm = jv_get(r, "continue_final_message");
    if (cfm && cfm->t != J_NONE) {
        if (cfm->t == J_BOOL) continued = cfm->u.b;
        else if (str_eq(cfm, "reasoning_content")) continued = 3;
        else if (str_eq(cfm, "content")) continued = 2;
        else { ag_say(why, why_len, "Invalid continue_final_message: expected a boolean, \"content\" or \"reasoning_content\""); goto fail; }
    }
    const size_t nm = msgs->u.l.n;
    const jv *last = nm ? msgs->u.l.a[nm - 1] : NULL;
    if (!continued && last && str_eq(jv_get(last, "role"), "assistant")) {
        if (nm >= 2 && str_eq(jv_get(msgs->u.l.a[nm - 2], "role"), "assistant")) {
            ag_say(why, why_len, "Cannot have 2 or more assistant messages at the end of the list.");
            goto fail;
        }
        continued = 1;
        add_generation_prompt = 0;
    }
    if (continued && add_generation_prompt) { ag_say(why, why_len, "Cannot set both add_generation_prompt and continue_final_message to true."); goto fail; }
    if (continued && last && str_eq(jv_get(last, "role"), "assistant")) {
        const jv *tcs = jv_get(last, "tool_calls");
        if (tcs && tcs->t == J_LIST && tcs->u.l.n) { ag_say(why, why_len, "Cannot continue an assistant message that contains tool calls."); goto fail; }
    }
    if (continued && nm) {
        cont_content = content_text(last, &cont_content_n);
        const jv *rc = jv_get(last, "reasoning_content");
        cont_reasoning = dup_n(is_str(rc) ? rc->u.s.s : "", is_str(rc) ? rc->u.s.n : 0);
        cont_reasoning_n = is_str(rc) ? rc->u.s.n : 0;
        if (continued == 1) continued = cont_reasoning_n && !cont_content_n ? 3 : 2;
        if (messages->u.l.n) messages->u.l.n--;
    }

    if (c->gptoss)
        for (size_t i = 0; i < messages->u.l.n; i++) {
            jv *m = messages->u.l.a[i], *rc = jv_get(m, "reasoning_content"), *tcs = jv_get(m, "tool_calls");
            if (!is_str(rc)) continue;
            jv_set(a, m, "thinking", rc);
            if (tcs && tcs->t == J_LIST && tcs->u.l.n) jv_del(m, "content");
        }

    jv *kwargs = jv_get(r, "chat_template_kwargs");
    int enable_thinking = c->supports_thinking;
    jv *et = kwargs ? jv_get(kwargs, "enable_thinking") : NULL;
    if (et && et->t == J_BOOL) enable_thinking = et->u.b;
    else if (et && et->t == J_STR) { ag_say(why, why_len, "invalid type for \"enable_thinking\" (expected boolean, got string)"); goto fail; }
    jv *kw = jv_map(a);
    jv_set(a, kw, "preserve_reasoning", jv_bool(1));
    for (size_t i = 0; kwargs && kwargs->t == J_MAP && i < kwargs->u.m.n; i++) jv_set(a, kw, kwargs->u.m.k[i]->u.s.s, kwargs->u.m.v[i]);
    const jv *effort = jv_get(r, "reasoning_effort");
    if (effort && effort->t == J_STR) {
        if (!strcmp(effort->u.s.s, "none")) {
            enable_thinking = 0;
            int known = 0;
            for (int i = 0; i < c->caps.n_effort_levels; i++) known |= !strcmp(c->caps.effort_levels[i], "none");
            if (known) jv_set(a, kw, "reasoning_effort", jv_str(a, "none", 4));
            else jv_del(kw, "reasoning_effort");
        } else if (effort->u.s.n) {
            for (int i = 0; i < c->caps.n_effort_rejected; i++)
                if (!strcmp(c->caps.effort_rejected[i], effort->u.s.s)) {
                    char lv[256] = "";
                    for (int k = 0; k < c->caps.n_effort_levels; k++)
                        snprintf(lv + strlen(lv), sizeof(lv) - strlen(lv), "%s%s", k ? ", " : "", c->caps.effort_levels[k]);
                    ag_say(why, why_len, "reasoning_effort \"%s\" is not supported by the chat template, supported levels: %s", effort->u.s.s, lv);
                    goto fail;
                }
            jv_set(a, kw, "reasoning_effort", (jv *)effort);
        }
    }
    kwargs = kw;

    jv *ctx = jv_map(a);
    const jv *pr = jv_get(kwargs, "preserve_reasoning"), *re = jv_get(kwargs, "reasoning_effort");
    if (pr && pr->t == J_BOOL) {
        jv_set(a, ctx, "preserve_thinking", jv_bool(pr->u.b));
        jv_set(a, ctx, "clear_thinking", jv_bool(!pr->u.b));
        jv_set(a, ctx, "truncate_history_thinking", jv_bool(!pr->u.b));
        jv_set(a, ctx, "drop_thinking", jv_bool(!pr->u.b));
    }
    if (re && re->t == J_STR && re->u.s.n) {
        jv_set(a, ctx, "reasoning_effort", (jv *)re);
        jv_set(a, ctx, "reasoning_strength", (jv *)re);
    }
    jv_set(a, ctx, "messages", messages);
    jv_set(a, ctx, "bos_token", jv_str(a, c->bos, strlen(c->bos)));
    jv_set(a, ctx, "eos_token", jv_str(a, c->eos, strlen(c->eos)));
    jv_set(a, ctx, "enable_thinking", jv_bool(enable_thinking));
    if (tools) jv_set(a, ctx, "tools", tools);
    char date[64];
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(date, sizeof(date), "%b %d %Y", &tm);
    jv_set(a, ctx, "datetime", jv_str(a, date, strlen(date)));
    strftime(date, sizeof(date), "%d %b %Y", &tm);
    jv_set(a, ctx, "date_string", jv_str(a, date, strlen(date)));
    for (size_t i = 0; kwargs && kwargs->t == J_MAP && i < kwargs->u.m.n; i++)
        jv_set(a, ctx, kwargs->u.m.k[i]->u.s.s, kwargs->u.m.v[i]);
    if (add_generation_prompt) jv_set(a, ctx, "add_generation_prompt", jv_bool(1));

    char *out;
    size_t n;
    jinja_ends ends;
    if (render_te(c, a, ctx, &out, &n, &ends, why, why_len) != 0) goto fail;
    const size_t ecut = eos_cut(c, out, n, &ends);
    n -= ecut;
    if (c->gptoss && !add_generation_prompt) {
        static const char *ret = "<|return|>", *endt = "<|end|>";
        char *last_ret = NULL;
        for (char *f = memmem(out, n, ret, 10); f; f = memmem(f + 1, n - (size_t)(f + 1 - out), ret, 10)) last_ret = f;
        if (last_ret) {
            memcpy(last_ret, endt, 7);
            memmove(last_ret + 7, last_ret + 10, n - (size_t)(last_ret + 10 - out));
            n -= 3;
        }
    }
    if (c->gptoss && continued) {
        const size_t cut = bos_cut(c, out, n, &ends);
        cbuf open = {0};
        static const char *an = "<|start|>assistant<|channel|>analysis<|message|>", *fin = "<|end|><|start|>assistant<|channel|>final<|message|>";
        cb_add(&open, an, strlen(an));
        cb_add(&open, cont_reasoning, cont_reasoning_n);
        if (continued == 2) { cb_add(&open, fin, strlen(fin)); cb_add(&open, cont_content, cont_content_n); }
        char *base = dup_n(out + cut, n - cut);
        size_t base_n = n - cut;
        str_add(&base, &base_n, open.s, open.n);
        *prompt = base;
        *prompt_len = base_n;
        if (cont) {
            cont->opening = open.s;
            cont->opening_len = open.n;
            cont->mode = continued == 2 ? AG_CONTINUE_CONTENT : AG_CONTINUE_REASONING;
            cont->content = continued == 2 ? cont_content : dup_n("", 0);
            cont->content_len = continued == 2 ? cont_content_n : 0;
            cont->reasoning = cont_reasoning;
            cont->reasoning_len = cont_reasoning_n;
            if (continued != 2) free(cont_content);
            cont_content = cont_reasoning = NULL;
        } else {
            free(open.s);
        }
        free(cont_content);
        free(cont_reasoning);
        jarena_free(a);
        return 0;
    }
    if (!continued && !c->gemma4) {
        const size_t cut = bos_cut(c, out, n, &ends);
        *prompt = dup_n(out + cut, n - cut);
        *prompt_len = n - cut;
        if (cont) {
            char *o1 = out, *o0;
            size_t n1 = n, n0;
            if (!add_generation_prompt) {
                jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
                if (render_t(c, a, ctx, &o1, &n1, why, why_len) != 0) { free(*prompt); *prompt = NULL; goto fail; }
            }
            jv_set(a, ctx, "add_generation_prompt", jv_bool(0));
            if (render_t(c, a, ctx, &o0, &n0, why, why_len) != 0) { free(*prompt); *prompt = NULL; goto fail; }
            size_t pre = 0;
            while (pre < n0 && pre < n1 && o0[pre] == o1[pre]) pre++;
            cont->opening = dup_n(o1 + pre, n1 - pre);
            cont->opening_len = n1 - pre;
        }
        jarena_free(a);
        return 0;
    }
    if (c->gemma4) {
        const size_t cut = bos_cut(c, out, n, &ends);
        char *base = dup_n(out + cut, n - cut);
        size_t base_n = n - cut;
        jv_set(a, ctx, "add_generation_prompt", jv_bool(0));
        char *o0;
        size_t n0;
        if (render_t(c, a, ctx, &o0, &n0, why, why_len) != 0) { free(base); goto fail; }
        jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
        char *o1;
        size_t n1;
        if (render_t(c, a, ctx, &o1, &n1, why, why_len) != 0) { free(base); goto fail; }
        size_t pre = 0;
        while (pre < n0 && pre < n1 && o0[pre] == o1[pre]) pre++;
        cbuf open = {0};
        cb_add(&open, o1 + pre, n1 - pre);
        static const char *turn_end = "<turn|>\n", *model_turn = "<|turn>model\n";
        const int after_turn = ends_with(base, base_n, turn_end, strlen(turn_end));
        if (!continued && add_generation_prompt && after_turn) {
            open.n = 0;
            cb_add(&open, model_turn, strlen(model_turn));
            str_add(&base, &base_n, model_turn, strlen(model_turn));
        }
        if (continued) {
            open.n = 0;
            if (after_turn) cb_add(&open, model_turn, strlen(model_turn));
            cb_add(&open, "<|channel>thought\n", 18);
            cb_add(&open, cont_reasoning, cont_reasoning_n);
            if (continued == 2) { cb_add(&open, "<channel|>", 10); cb_add(&open, cont_content, cont_content_n); }
            str_add(&base, &base_n, open.s, open.n);
        }
        *prompt = base;
        *prompt_len = base_n;
        if (cont) {
            cont->opening = open.s ? open.s : dup_n("", 0);
            cont->opening_len = open.n;
            if (continued) {
                cont->mode = continued == 2 ? AG_CONTINUE_CONTENT : AG_CONTINUE_REASONING;
                cont->content = continued == 2 ? cont_content : dup_n("", 0);
                cont->content_len = continued == 2 ? cont_content_n : 0;
                cont->reasoning = cont_reasoning;
                cont->reasoning_len = cont_reasoning_n;
                if (continued != 2) free(cont_content);
                cont_content = cont_reasoning = NULL;
            }
        } else {
            free(open.s);
        }
        free(cont_content);
        free(cont_reasoning);
        jarena_free(a);
        return 0;
    }
    const size_t cut0 = bos_cut(c, out, n, &ends);
    char *base = dup_n(out + cut0, n - cut0);
    const size_t base_n = n - cut0;
    jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
    if (render_te(c, a, ctx, &out, &n, &ends, why, why_len) != 0) { free(base); goto fail; }
    n -= eos_cut(c, out, n, &ends);
    const size_t cut1 = bos_cut(c, out, n, &ends);
    out += cut1, n -= cut1;
    size_t pre = 0;
    while (pre < base_n && pre < n && base[pre] == out[pre]) pre++;
    const char *gp = out + pre;
    size_t gp_n = n - pre;
    const size_t sn = strlen(c->reasoning_start), en = strlen(c->reasoning_end);
    const size_t total = base_n + gp_n + sn + cont_reasoning_n + en + cont_content_n;
    char *p = malloc(total + 1);
    size_t at = 0;
    memcpy(p + at, base, base_n), at += base_n;
    if (sn) {
        const char *s = memmem(gp, gp_n, c->reasoning_start, sn);
        const size_t keep = s ? (size_t)(s - gp) : gp_n;
        memcpy(p + at, gp, keep), at += keep;
        memcpy(p + at, c->reasoning_start, sn), at += sn;
        memcpy(p + at, cont_reasoning, cont_reasoning_n), at += cont_reasoning_n;
        if (continued == 2) memcpy(p + at, c->reasoning_end, en), at += en;
    } else {
        memcpy(p + at, gp, gp_n), at += gp_n;
    }
    if (continued == 2) memcpy(p + at, cont_content, cont_content_n), at += cont_content_n;
    p[at] = 0;
    *prompt = p;
    *prompt_len = at;
    if (cont) {
        cbuf open = {0};
        if (c->qwen3_coder) {
            cb_add(&open, "<|im_start|>assistant\n", 22);
            if (c->think) {
                cb_add(&open, "<think>\n", 8);
                cb_add(&open, cont_reasoning, cont_reasoning_n);
                if (continued == 2) cb_add(&open, "\n</think>\n\n", 11);
            }
            if (continued == 2) cb_add(&open, cont_content, cont_content_n);
        } else {
            cb_add(&open, p + base_n, at - base_n);
            cont->generation_prompt = dup_n(gp, gp_n);
            cont->generation_prompt_len = gp_n;
        }
        cont->opening = open.s ? open.s : dup_n("", 0);
        cont->opening_len = open.n;
        cont->mode = continued == 2 ? AG_CONTINUE_CONTENT : AG_CONTINUE_REASONING;
        cont->content = continued == 2 ? cont_content : dup_n("", 0);
        cont->content_len = continued == 2 ? cont_content_n : 0;
        cont->reasoning = sn ? cont_reasoning : dup_n("", 0);
        cont->reasoning_len = sn ? cont_reasoning_n : 0;
        if (continued != 2) free(cont_content);
        if (!sn) free(cont_reasoning);
    } else {
        free(cont_content);
        free(cont_reasoning);
    }
    free(base);
    jarena_free(a);
    return 0;
fail:
    free(cont_content);
    free(cont_reasoning);
    jarena_free(a);
    return -1;
}
