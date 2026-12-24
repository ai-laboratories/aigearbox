#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_reader.h"
#include "direct_calls.h"
#include "ollama_api.h"
#include "ollama_parse.h"

struct ag_reader {
    const peg_arena *A;
    int format, stream;
    pc_session s;
    pc_msg msg;
    char *gen;
    int32_t *gen_tok;
    size_t gen_n, gen_cap, n_sent;
    const char *const *stops;
    const size_t *stop_len;
    int n_stops;
    int stopped;
    int think_nl;
    int32_t think_close;
    struct ag_oparser *op;
    struct jarena *opa;
    int content_begun;
    char *held;
    size_t held_n;
    size_t close_scan;
    long close_at;
    ag_direct *dr;
    pc_msg out;
};

static void gen_add(ag_reader *r, const char *s, size_t n, int32_t tok) {
    if (r->gen_n + n + 1 > r->gen_cap) {
        size_t c = r->gen_cap ? r->gen_cap : 1024;
        while (c < r->gen_n + n + 1) c *= 2;
        r->gen = realloc(r->gen, c);
        r->gen_tok = realloc(r->gen_tok, sizeof(int32_t) * c);
        r->gen_cap = c;
    }
    for (size_t i = 0; i < n; i++) r->gen[r->gen_n + i] = s[i], r->gen_tok[r->gen_n + i] = i == 0 ? tok : -1;
    r->gen_n += n;
    r->gen[r->gen_n] = 0;
}

static size_t validate_utf8(const char *t, size_t len) {
    if (!len) return 0;
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        const unsigned char c = (unsigned char)t[len - i];
        if ((c & 0xE0) == 0xC0) { if (i < 2) return len - i; }
        else if ((c & 0xF0) == 0xE0) { if (i < 3) return len - i; }
        else if ((c & 0xF8) == 0xF0) { if (i < 4) return len - i; }
    }
    return len;
}

static size_t find_partial_stop(const char *str, size_t n, const char *stop, size_t sn) {
    if (!n || !sn) return (size_t)-1;
    const size_t max_len = n < sn ? n : sn;
    const char last = str[n - 1];
    for (size_t len = max_len; len > 0; --len)
        if (stop[len - 1] == last && !memcmp(str + n - len, stop, len)) return n - len;
    return (size_t)-1;
}

static size_t find_stopping_strings(const ag_reader *r, const char *text, size_t n, size_t last_token_size, int full) {
    size_t stop_pos = (size_t)-1;
    for (int i = 0; i < r->n_stops; i++) {
        const char *w = r->stops[i];
        const size_t wn = r->stop_len[i];
        if (!wn) continue;
        size_t pos = (size_t)-1;
        if (full) {
            const size_t tmp = wn + last_token_size, from = n > tmp ? n - tmp : 0;
            if (from + wn <= n) {
                const char *hit = memmem(text + from, n - from, w, wn);
                if (hit) pos = (size_t)(hit - text);
            }
        } else {
            pos = find_partial_stop(text, n, w, wn);
        }
        if (pos != (size_t)-1 && (stop_pos == (size_t)-1 || pos < stop_pos)) stop_pos = pos;
    }
    return stop_pos;
}

static void as_said(ag_reader *r, pc_msg *out) {
    pc_msg_copy(out, &r->s.result);
    if (!r->think_nl || r->think_close < 0 || !out->reasoning.n) return;
    for (; r->close_at < 0 && r->close_scan < r->s.len; r->close_scan++)
        if (r->s.tokens[r->close_scan] == r->think_close) r->close_at = (long)r->close_scan;
    if (r->close_at > 0 && r->s.text[r->close_at - 1] == '\n') pc_str_add(&out->reasoning, "\n", 1);
}

ag_reader *ag_reader_new_ollama(struct ag_oparser *p, struct jarena *pa, int stream, const char *const *stops, const size_t *stop_len,
                                int n_stops) {
    ag_reader *r = calloc(1, sizeof(*r));
    r->op = p, r->opa = pa, r->stream = stream;
    r->stops = stops, r->stop_len = stop_len, r->n_stops = n_stops;
    r->close_at = -1, r->think_close = -1;
    return r;
}

ag_reader *ag_reader_new(const peg_arena *A, int format, int stream, const char *gen, size_t gen_len, const int32_t *gen_tokens,
                         int continued, int think_nl, const char *const *stops, const size_t *stop_len, int n_stops, char *why, size_t why_len) {
    ag_reader *r = calloc(1, sizeof(*r));
    r->A = A, r->format = format, r->stream = stream;
    r->stops = stops, r->stop_len = stop_len, r->n_stops = n_stops;
    r->think_nl = think_nl, r->close_at = -1;
    r->think_close = A ? peg_token_id(&A->tokens, "</think>", 8) : -1;
    if (A) {
        pc_session_init(&r->s, A, format, gen, gen_len, gen_tokens);
        if (continued) {
            if (pc_session_parse(&r->s, 1, why, why_len) != 0) { ag_reader_free(r); return NULL; }
            as_said(r, &r->msg);
        }
    }
    return r;
}

static int say_new(ag_reader *r, ag_reader_emit emit, void *ud, char *why, size_t why_len) {
    pc_msg nm = {0};
    as_said(r, &nm);
    pc_diff *d = NULL;
    int nd = 0;
    if (pc_compute_diffs(&r->msg, &nm, &d, &nd, why, why_len) != 0) { pc_msg_free(&nm); return -1; }
    int rc = 0;
    for (int i = 0; i < nd && rc == 0; i++) {
        if (d[i].reasoning_delta.n && emit) rc = emit(AG_READ_REASONING, d[i].reasoning_delta.s, d[i].reasoning_delta.n, ud) ? 1 : 0;
        if (!rc && d[i].content_delta.n && r->dr) rc = ag_direct_add(r->dr, d[i].content_delta.s, d[i].content_delta.n, 0, emit, ud);
        else if (!rc && d[i].content_delta.n && emit) rc = emit(AG_READ_CONTENT, d[i].content_delta.s, d[i].content_delta.n, ud) ? 1 : 0;
    }
    pc_diffs_free(d, nd);
    pc_msg_free(&r->msg);
    r->msg = nm;
    return rc;
}

static int ollama_piece(ag_reader *r, const char *s, size_t n, int done, ag_reader_emit emit, void *ud, char *why, size_t why_len) {
    ag_oparsed res;
    if (ag_oparser_add(r->op, s, n, done, &res, why, why_len) != 0) return -1;
    int rc = 0;
    if (res.thinking.n) {
        pc_str_add(&r->msg.reasoning, res.thinking.s, res.thinking.n);
        if (emit && r->stream) rc = emit(AG_READ_REASONING, res.thinking.s, res.thinking.n, ud) ? 1 : 0;
    }
    if (!rc && res.content.n && !r->content_begun && !os_trim_space(res.content).n) {
        r->held = realloc(r->held, r->held_n + res.content.n);
        memcpy(r->held + r->held_n, res.content.s, res.content.n);
        r->held_n += res.content.n;
    } else if (!rc && res.content.n) {
        if (r->held_n) {
            pc_str_add(&r->msg.content, r->held, r->held_n);
            if (emit && r->stream) rc = emit(AG_READ_CONTENT, r->held, r->held_n, ud) ? 1 : 0;
            r->held_n = 0;
        }
        r->content_begun = 1;
        pc_str_add(&r->msg.content, res.content.s, res.content.n);
        if (!rc && emit && r->stream) rc = emit(AG_READ_CONTENT, res.content.s, res.content.n, ud) ? 1 : 0;
    }
    for (int i = 0; i < res.n_calls; i++)
        if (!ov_finite(res.calls[i].args)) {
            snprintf(why, why_len, "the model's call to %.*s holds a number JSON cannot hold (NaN or infinity)", (int)res.calls[i].name.n, res.calls[i].name.s);
            return -1;
        }
    for (int i = 0; i < res.n_calls; i++) {
        if (r->msg.n_calls == r->msg.cap_calls) {
            r->msg.cap_calls = r->msg.cap_calls ? r->msg.cap_calls * 2 : 4;
            r->msg.calls = realloc(r->msg.calls, sizeof(pc_call) * (size_t)r->msg.cap_calls);
        }
        pc_call *c = &r->msg.calls[r->msg.n_calls++];
        memset(c, 0, sizeof(*c));
        pc_str_add(&c->name, res.calls[i].name.s, res.calls[i].name.n);
        osb j = {0};
        oj_args(&j, res.calls[i].args, 0);
        pc_str_add(&c->arguments, j.s, j.n);
        sb_free(&j);
    }
    return rc;
}

static int send_piece(ag_reader *r, const char *s, size_t n, const int32_t *toks, ag_reader_emit emit, void *ud, char *why, size_t why_len) {
    if (r->op) return ollama_piece(r, s, n, 0, emit, ud, why, why_len);
    if (!r->A) {
        pc_str_add(&r->msg.content, s, n);
        if (r->dr) return ag_direct_add(r->dr, s, n, 0, emit, ud);
        return n && emit ? (emit(AG_READ_CONTENT, s, n, ud) ? 1 : 0) : 0;
    }
    pc_session_add(&r->s, s, n, toks);
    if (pc_session_parse(&r->s, 1, why, why_len) != 0) return -1;
    if (pc_msg_empty(&r->s.result)) return 0;
    return say_new(r, emit, ud, why, why_len);
}

int ag_reader_token(ag_reader *r, int32_t tok, const char *piece, size_t n, int is_eog, ag_reader_emit emit, void *ud, char *why,
                    size_t why_len) {
    gen_add(r, piece, n, tok);
    if (validate_utf8(r->gen, r->gen_n) < r->gen_n) return 0;
    size_t pos = r->n_sent < r->gen_n ? r->n_sent : r->gen_n;
    const char *test = r->gen + pos;
    const size_t tn = r->gen_n - pos;
    int send_text = 1, stopped = 0;
    size_t stop_pos = find_stopping_strings(r, test, tn, n, 1);
    if (stop_pos != (size_t)-1) {
        r->gen_n = pos + stop_pos;
        r->gen[r->gen_n] = 0;
        pos = r->n_sent < r->gen_n ? r->n_sent : r->gen_n;
        stopped = 1;
    } else if (!is_eog) {
        stop_pos = find_stopping_strings(r, test, tn, n, 0);
        send_text = stop_pos == (size_t)-1;
    }
    size_t send = 0;
    if (send_text) {
        send = r->gen_n - pos;
        r->n_sent += send;
    }
    r->stopped = stopped;
    if (!r->stream && !r->op) return stopped;
    const int rc = send_piece(r, r->gen + r->n_sent - send, send, r->gen_tok + r->n_sent - send, emit, ud, why, why_len);
    if (rc < 0) return -1;
    if (rc > 0) return 2;
    return stopped;
}

static int direct_end(ag_reader *r, const char *rest, size_t n, ag_reader_emit emit, void *ud) {
    if (!r->dr) return 0;
    const int rc = ag_direct_add(r->dr, rest, n, 1, emit, ud);
    pc_msg_free(&r->out);
    pc_msg_copy(&r->out, &r->msg);
    const pc_str *c = ag_direct_content(r->dr);
    pc_str_set(&r->out.content, c->s ? c->s : "", c->n);
    const pc_call *calls;
    const int nc = ag_direct_calls(r->dr, &calls);
    for (int i = 0; i < nc; i++) {
        if (r->out.n_calls == r->out.cap_calls) {
            r->out.cap_calls = r->out.cap_calls ? r->out.cap_calls * 2 : 4;
            r->out.calls = realloc(r->out.calls, sizeof(pc_call) * (size_t)r->out.cap_calls);
        }
        pc_call *o = &r->out.calls[r->out.n_calls++];
        memset(o, 0, sizeof(*o));
        pc_str_add(&o->name, calls[i].name.s, calls[i].name.n);
        pc_str_add(&o->arguments, calls[i].arguments.s, calls[i].arguments.n);
    }
    return rc;
}

void ag_reader_direct(ag_reader *r, ag_direct *d) {
    ag_direct_free(r->dr);
    r->dr = d;
}

int ag_reader_finish(ag_reader *r, ag_reader_emit emit, void *ud, char *why, size_t why_len) {
    if (r->op) return ollama_piece(r, "", 0, 1, r->stream ? emit : NULL, ud, why, why_len) < 0 ? -1 : 0;
    if (!r->A) {
        if (!r->stream) pc_str_set(&r->msg.content, r->gen, r->gen_n);
        direct_end(r, r->stream ? "" : r->gen, r->stream ? 0 : r->gen_n, r->stream ? emit : NULL, ud);
        return 0;
    }
    const size_t rest = r->stream ? 0 : r->gen_n;
    pc_session_add(&r->s, r->gen + (r->stream ? r->gen_n : 0), rest, r->gen_tok);
    if (getenv("AG_SAY_WORDS")) fprintf(stderr, "the words parsed (%zu bytes): [[%.*s]]\n", r->s.len, (int)r->s.len, r->s.text);
    if (pc_session_parse(&r->s, 0, why, why_len) != 0) return -1;
    const int rc = pc_msg_empty(&r->s.result) ? 0 : say_new(r, r->stream ? emit : NULL, ud, why, why_len);
    if (rc < 0) return -1;
    direct_end(r, "", 0, r->stream ? emit : NULL, ud);
    return 0;
}

int ag_reader_stopped(const ag_reader *r) { return r->stopped; }
const pc_msg *ag_reader_msg(const ag_reader *r) { return r->dr ? &r->out : &r->msg; }

void ag_reader_free(ag_reader *r) {
    if (!r) return;
    if (r->op) { ag_oparser_free(r->op); jarena_free(r->opa); }
    ag_direct_free(r->dr);
    pc_msg_free(&r->out);
    free(r->held);
    if (r->A) pc_session_free(&r->s);
    pc_msg_free(&r->msg);
    free(r->gen);
    free(r->gen_tok);
    free(r);
}
