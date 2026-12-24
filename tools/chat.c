#define _GNU_SOURCE
#include "chat_console.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "aigearbox/chat.h"
#include "aigearbox/sample.h"
#include "aigearbox/sched.h"
#include "jinja.h"
#include "library.h"

#define DIM "\033[2m"
#define BOLD "\033[1m"
#define PLAIN "\033[0m"

static volatile sig_atomic_t g_stop;
static void on_int(int s) { (void)s; g_stop = 1; }

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

typedef struct {
    const ag_model *m;
    int thinking, ended, why, words;
    double t0, t_first;
    char pend[64];
    size_t npend;
    char *content, *thought;
    size_t n_content, n_thought;
    int content_started, colour;
} turn_t;

static void add(char **s, size_t *n, const char *p, size_t k) {
    *s = realloc(*s, *n + k + 1);
    memcpy(*s + *n, p, k);
    *n += k;
    (*s)[*n] = 0;
}

static size_t whole(const char *s, size_t n) {
    size_t i = n;
    for (size_t k = 0; k < 4 && i > 0; k++) {
        const unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) == 0x80) { i--; continue; }
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return n - (i - 1) >= need ? n : i - 1;
    }
    return n;
}

static void on_id(int request, int32_t id, int done, void *ud) {
    (void)request;
    turn_t *t = ud;
    if (done) { t->ended = 1; t->why = id; return; }
    if (!t->words++) t->t_first = now_s();
    if (ag_token_is_eog(t->m, id)) return;
    char piece[256];
    const int k = ag_token_piece(t->m, id, 1, piece, sizeof(piece));
    if (k <= 0) return;
    if (k == 7 && !memcmp(piece, "<think>", 7)) { t->thinking = 1; return; }
    if (k == 8 && !memcmp(piece, "</think>", 8)) {
        t->thinking = 0;
        if (t->colour) fputs(PLAIN, stdout);
        fputs("\n", stdout);
        return;
    }
    if (t->npend + (size_t)k > sizeof(t->pend)) t->npend = 0;
    memcpy(t->pend + t->npend, piece, (size_t)k);
    t->npend += (size_t)k;
    size_t w = whole(t->pend, t->npend);
    if (!w) return;
    const char *s = t->pend;
    size_t n = w;
    if (t->thinking) {
        add(&t->thought, &t->n_thought, s, n);
    } else {
        if (!t->content_started) {
            while (n && (*s == '\n' || *s == ' ')) s++, n--;
            if (n) t->content_started = 1;
        }
        add(&t->content, &t->n_content, s, n);
    }
    if (n) {
        if (t->thinking && t->colour) fputs(DIM, stdout);
        fwrite(s, 1, n, stdout);
        fflush(stdout);
    }
    memmove(t->pend, t->pend + w, t->npend - w);
    t->npend -= w;
}

static char *request_of(jarena *a, jv *msgs, int think, size_t *len) {
    jv *o = jv_map(a), *kw = jv_map(a);
    jv_set(a, o, "messages", msgs);
    jv_set(a, o, "add_generation_prompt", jv_bool(1));
    jv_set(a, kw, "enable_thinking", jv_bool(think));
    jv_set(a, o, "chat_template_kwargs", kw);
    return jv_dump(a, o, len);
}

static void settings_for(const ag_model *m, const ag_entry *e, const char *name, ag_sampling *sp) {
    ag_sampling_defaults(sp, m);
    unsigned has = e ? e->has : 0;
    if (!has) {
        const ag_family_defaults *f = ag_library_family_of(name);
        if (f) {
            if (f->has & AG_FD_TEMPERATURE) sp->temp = (float)f->temperature;
            if (f->has & AG_FD_TOP_P) sp->top_p = (float)f->top_p;
            if (f->has & AG_FD_TOP_K) sp->top_k = f->top_k;
            if (f->has & AG_FD_MIN_P) sp->min_p = (float)f->min_p;
            if (f->has & AG_FD_REPEAT_PENALTY) sp->penalty_repeat = (float)f->repeat_penalty;
            if (f->has & AG_FD_PRESENCE_PENALTY) sp->penalty_present = (float)f->presence_penalty;
        }
        return;
    }
    if (has & AG_FD_TEMPERATURE) sp->temp = (float)e->temperature;
    if (has & AG_FD_TOP_P) sp->top_p = (float)e->top_p;
    if (has & AG_FD_TOP_K) sp->top_k = e->top_k;
    if (has & AG_FD_MIN_P) sp->min_p = (float)e->min_p;
    if (has & AG_FD_REPEAT_PENALTY) sp->penalty_repeat = (float)e->repeat_penalty;
    if (has & AG_FD_PRESENCE_PENALTY) sp->penalty_present = (float)e->presence_penalty;
    if (has & AG_FD_FREQUENCY_PENALTY) sp->penalty_freq = (float)e->frequency_penalty;
    if (has & AG_FD_REPEAT_LAST_N) sp->penalty_last_n = e->repeat_last_n;
}

int ag_console_chat(const ag_console_config *cfg) {
    char why[2048];
    ag_entry entry, *e = NULL;
    char file[4096];
    snprintf(file, sizeof(file), "%s", cfg->model);
    if (cfg->models[0]) {
        ag_library *lib = ag_library_open(cfg->models, why, sizeof(why));
        if (!lib || ag_library_find(lib, cfg->model, &entry) != 0) {
            fprintf(stderr, "aigearbox: no model called %s in %s\n", cfg->model, cfg->models);
            return 1;
        }
        e = &entry;
        snprintf(file, sizeof(file), "%s", entry.file);
        ag_library_close(lib);
    }
    ag_model *m = ag_model_open(file, why, sizeof(why));
    if (!m) { fprintf(stderr, "aigearbox: %s\n", why); return 1; }
    ag_chat *ct = ag_chat_for_model(m, why, sizeof(why));
    if (!ct) { fprintf(stderr, "aigearbox: %s\n", why); return 1; }
    ag_place pl = {0};
    pl.card = cfg->card;
    pl.placement = cfg->placement;
    pl.n_ctx = cfg->n_ctx;
    pl.n_threads = cfg->n_threads;
    pl.n_slots = 1;
    pl.keep_split = cfg->keep_split;
    pl.n_layers_experts_in_memory = cfg->n_layers_experts_in_memory;
    fprintf(stderr, "aigearbox: placing %s ...\n", file);
    if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "aigearbox: %s\n", why); return 1; }
    ag_session *s = ag_session_new_slots(m, 1, why, sizeof(why));
    if (!s) { fprintf(stderr, "aigearbox: %s\n", why); return 1; }
    ag_sched *q = ag_sched_new(m, s);
    const int colour = isatty(1);
    ag_sampling show;
    settings_for(m, e, cfg->model, &show);
    if (cfg->temp >= 0) show.temp = cfg->temp;
    fprintf(stderr, "aigearbox: placed (%.2f GiB on the card, %.2f in memory), a window of %d tokens, its sampling: temperature %g, top-k %d, "
            "top-p %g, min-p %g, presence %g%s. Type to talk; /new, /think on|off, /quit; Ctrl-C stops an answer.\n", pl.card_bytes / 1073741824.0,
            pl.memory_bytes / 1073741824.0, pl.n_ctx, show.temp, show.top_k, show.top_p, show.min_p, show.penalty_present,
            e ? " (its settings file's)" : " (its family's)");
    struct sigaction sa = {0};
    sa.sa_handler = on_int;
    sigaction(SIGINT, &sa, NULL);
    jarena *a = jarena_new();
    jv *msgs = jv_list(a);
    if (cfg->system[0]) {
        jv *sm = jv_map(a);
        jv_set(a, sm, "role", jv_str(a, "system", 6));
        jv_set(a, sm, "content", jv_str(a, cfg->system, strlen(cfg->system)));
        jv_push(a, msgs, sm);
    }
    int think = cfg->think;
    char line[16384];
    for (;;) {
        g_stop = 0;
        fputs(colour ? BOLD "you> " PLAIN : "you> ", stdout);
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin) || g_stop) { fputs("\n", stdout); break; }
        size_t ln = strlen(line);
        while (ln && (line[ln - 1] == '\n' || line[ln - 1] == '\r')) line[--ln] = 0;
        if (!ln) continue;
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/new")) {
            jarena_free(a);
            a = jarena_new();
            msgs = jv_list(a);
            if (cfg->system[0]) {
                jv *sm = jv_map(a);
                jv_set(a, sm, "role", jv_str(a, "system", 6));
                jv_set(a, sm, "content", jv_str(a, cfg->system, strlen(cfg->system)));
                jv_push(a, msgs, sm);
            }
            fputs("(a new conversation)\n", stdout);
            continue;
        }
        if (!strncmp(line, "/think", 6)) {
            think = !strstr(line, "off");
            printf("(thinking %s)\n", think ? "on" : "off");
            continue;
        }
        jv *um = jv_map(a);
        jv_set(a, um, "role", jv_str(a, "user", 4));
        jv_set(a, um, "content", jv_str(a, line, ln));
        jv_push(a, msgs, um);
        size_t rl = 0;
        char *req = request_of(a, msgs, think, &rl);
        char *prompt = NULL;
        size_t plen = 0;
        if (ag_chat_render(ct, req, rl, &prompt, &plen, why, sizeof(why)) != 0) {
            printf("(the template refused it: %s)\n", why);
            msgs->u.l.n--;
            continue;
        }
        const int n_ids = ag_tokenize(m, prompt, plen, 1, NULL, 0, why, sizeof(why));
        if (n_ids <= 0 || n_ids >= pl.n_ctx - 16) {
            printf("(the conversation is %d tokens, past its window of %d: /new to start again)\n", n_ids, pl.n_ctx);
            free(prompt);
            msgs->u.l.n--;
            continue;
        }
        int32_t *ids = malloc(sizeof(int32_t) * (size_t)n_ids);
        int *starts = malloc(sizeof(int) * (size_t)n_ids);
        ag_tokenize(m, prompt, plen, 1, ids, n_ids, why, sizeof(why));
        const int n_starts = ag_chat_user_starts(ct, ids, n_ids, starts, n_ids);
        turn_t t = {.m = m, .colour = colour, .t0 = now_s()};
        t.thinking = plen >= 8 && memmem(prompt + (plen > 16 ? plen - 16 : 0), plen > 16 ? 16 : plen, "<think>", 7) != NULL;
        free(prompt);
        ag_sampling sp;
        settings_for(m, e, cfg->model, &sp);
        if (cfg->temp >= 0) sp.temp = cfg->temp;
        int n_predict = pl.n_ctx - n_ids;
        if (cfg->max_words > 0 && cfg->max_words < n_predict) n_predict = cfg->max_words;
        const int req_id = ag_sched_add_sampled(q, ids, n_ids, starts, n_starts, n_predict, &sp, on_id, &t);
        free(ids);
        free(starts);
        if (req_id < 0) { printf("(the window cannot hold it: /new to start again)\n"); msgs->u.l.n--; continue; }
        int cancelled = 0;
        while (!t.ended) {
            if (g_stop && !cancelled) { ag_sched_cancel(q, req_id); cancelled = 1; }
            if (ag_sched_step(q, why, sizeof(why)) < 0) { printf("\n(%s)\n", why); break; }
        }
        const int cached = ag_sched_cached(q, req_id);
        const double t1 = now_s();
        if (colour) fputs(PLAIN, stdout);
        if (t.n_content == 0 && t.n_thought) fputs("\n", stdout);
        printf("\n");
        fprintf(stderr, "%s(%d words, %.1f a second, the first after %.2f s; %d of the prompt's %d tokens kept from before%s)%s\n",
                colour ? DIM : "", t.words, t.words > 1 ? (t.words - 1) / (t1 - t.t_first) : 0.0, t.t_first - t.t0, cached, n_ids,
                t.why == AG_END_LENGTH ? (n_predict < pl.n_ctx - n_ids ? "; cut at the answer's most words (--max)" : "; the window is full")
                : t.why == AG_END_CANCELLED ? "; stopped" : "", colour ? PLAIN : "");
        jv *am = jv_map(a);
        jv_set(a, am, "role", jv_str(a, "assistant", 9));
        jv_set(a, am, "content", jv_str(a, t.content ? t.content : "", t.n_content));
        if (t.n_thought) jv_set(a, am, "reasoning_content", jv_str(a, t.thought, t.n_thought));
        jv_push(a, msgs, am);
        free(t.content);
        free(t.thought);
    }
    jarena_free(a);
    ag_sched_free(q);
    return 0;
}
