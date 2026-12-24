#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/chat.h"
#include "aigearbox/model.h"
#include "aigearbox/sample.h"
#include "aigearbox/sched.h"

typedef struct { int32_t ids[4096]; int n, done; double t_add, t_first, t_last; } got;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void on_id(int req, int32_t id, int done, void *ud) {
    got *g = (got *)ud + req;
    if (done) { g->done = 1; return; }
    const double t = now_ms();
    if (g->n == 0) g->t_first = t;
    g->t_last = t;
    if (g->n < 4096) g->ids[g->n++] = id;
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: ag_slots <model.gguf> <card|memory|nvme> <threads> <n_slots> <n_predict> <request.json> ...\n"); return 2; }
    const int n_slots = atoi(argv[4]), n_predict = atoi(argv[5]), n_req = argc - 6;
    char why[1024];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    ag_chat *chat = ag_chat_for_model(m, why, sizeof(why));
    if (!chat) { fprintf(stderr, "%s\n", why); return 1; }
    ag_place pl = {0};
    pl.placement = strcmp(argv[2], "card") == 0 ? AG_PLACE_CARD : strcmp(argv[2], "memory") == 0 ? AG_PLACE_CARD_MEMORY : AG_PLACE_CARD_MEMORY_NVME;
    const char *nctx = getenv("AG_N_CTX");
    pl.n_ctx = nctx && *nctx ? atoi(nctx) : 4096;
    pl.n_slots = n_slots;
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { pl.keep_split = 1; pl.n_layers_experts_in_memory = atoi(ncm); }
    pl.n_threads = atoi(argv[3]);
    const char *mtp_file = getenv("AG_MTP_FILE");
    if (mtp_file && *mtp_file) pl.card_reserve = (size_t)512 << 20;
    if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
    if (mtp_file && *mtp_file && ag_model_add_mtp(m, mtp_file, why, sizeof(why)) != 0) { fprintf(stderr, "its MTP layer: %s\n", why); return 1; }
    ag_session *s = ag_session_new_slots(m, n_slots, why, sizeof(why));
    if (!s) { fprintf(stderr, "refused: %s\n", why); return 1; }
    fprintf(stderr, "placed: the first %d layers' experts in memory; %d slots of %d tokens; %.2f GiB on the card, its largest pass's working "
            "memory %.2f GiB measured\n", pl.n_layers_experts_in_memory, n_slots, pl.n_ctx, pl.card_bytes / 1073741824.0, pl.work_bytes / 1073741824.0);
    ag_sched *q = ag_sched_new(m, s);
    got *g = calloc((size_t)n_req, sizeof(got));
    const char *obo = getenv("AG_ONE_BY_ONE");
    const int one_by_one = obo && *obo == '1';
    int busy = 0, turns = 0;
    for (int r = 0; r < n_req; r++) {
        FILE *f = fopen(argv[6 + r], "rb");
        if (!f) { fprintf(stderr, "%s could not be read\n", argv[6 + r]); return 1; }
        static char req[1 << 20];
        size_t rl = fread(req, 1, sizeof(req) - 1, f);
        fclose(f);
        const size_t al = strlen(argv[6 + r]);
        const int raw = al > 4 && strcmp(argv[6 + r] + al - 4, ".txt") == 0;
        char *prompt = NULL;
        size_t plen = 0;
        if (raw) {
            prompt = malloc(rl + 1);
            memcpy(prompt, req, rl);
            prompt[rl] = 0;
            plen = rl;
        } else if (ag_chat_render(chat, req, rl, &prompt, &plen, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
        int n_ids = ag_tokenize(m, prompt, plen, 1, NULL, 0, why, sizeof(why));
        int32_t *ids = malloc(sizeof(int32_t) * (size_t)n_ids);
        int *starts = malloc(sizeof(int) * (size_t)n_ids);
        ag_tokenize(m, prompt, plen, 1, ids, n_ids, why, sizeof(why));
        int n_starts = raw ? 0 : ag_chat_user_starts(chat, ids, n_ids, starts, n_ids);
        fprintf(stderr, "request %d: %s, %d tokens, %d user's messages\n", r, argv[6 + r], n_ids, n_starts);
        g[r].t_add = now_ms();
        ag_sampling sp;
        const char *samp = getenv("AG_SAMPLING");
        if (samp) {
            for (int i = 0; i < r && strchr(samp, ';'); i++) samp = strchr(samp, ';') + 1;
            ag_sampling_defaults(&sp, m);
            char buf[512];
            snprintf(buf, sizeof(buf), "%.*s", (int)(strchr(samp, ';') ? (size_t)(strchr(samp, ';') - samp) : strlen(samp)), samp);
            for (char *kv = strtok(buf, ","); kv; kv = strtok(NULL, ",")) {
                char *eq = strchr(kv, '=');
                if (!eq) continue;
                *eq = '\0';
                const char *v = eq + 1;
                if (!strcmp(kv, "temp")) sp.temp = (float)atof(v);
                else if (!strcmp(kv, "top_k")) sp.top_k = atoi(v);
                else if (!strcmp(kv, "top_p")) sp.top_p = (float)atof(v);
                else if (!strcmp(kv, "min_p")) sp.min_p = (float)atof(v);
                else if (!strcmp(kv, "seed")) sp.seed = (uint32_t)strtoul(v, NULL, 10);
                else if (!strcmp(kv, "presence")) sp.penalty_present = (float)atof(v);
                else if (!strcmp(kv, "freq")) sp.penalty_freq = (float)atof(v);
                else if (!strcmp(kv, "repeat")) sp.penalty_repeat = (float)atof(v);
                else if (!strcmp(kv, "last_n")) sp.penalty_last_n = atoi(v);
            }
        }
        const int req_id = ag_sched_add_sampled(q, ids, n_ids, starts, n_starts, n_predict, samp ? &sp : NULL, on_id, g);
        if (req_id < 0) {
            fprintf(stderr, "request %d refused: its %d prompt tokens and %d words are more than the whole pool holds\n", r, n_ids, n_predict);
            g[r].done = 1;
        } else if (getenv("AG_SLOT_OF")) {
            const char *c = getenv("AG_SLOT_OF");
            for (int i = 0; i < r && c; i++) c = strchr(c, ',') ? strchr(c, ',') + 1 : NULL;
            if (c && *c) ag_sched_set_slot(q, req_id, atoi(c));
        }
        free(prompt);
        free(ids);
        free(starts);
        if (one_by_one || (r == 0 && getenv("AG_WARM"))) {
            while ((busy = ag_sched_step(q, why, sizeof(why))) > 0) turns++;
            if (busy < 0) { fprintf(stderr, "%s\n", why); return 1; }
        } else if (getenv("AG_STAGGER")) {
            for (int i = 0; i < atoi(getenv("AG_STAGGER")) && (busy = ag_sched_step(q, why, sizeof(why))) > 0; i++) turns++;
            if (busy < 0) { fprintf(stderr, "%s\n", why); return 1; }
        }
    }
    while ((busy = ag_sched_step(q, why, sizeof(why))) > 0) turns++;
    if (busy < 0) { fprintf(stderr, "%s\n", why); return 1; }
    fprintf(stderr, "all answered in %d turns of the loop\n", turns + 1);
    double t0 = 0, t1 = 0;
    int words = 0;
    for (int r = getenv("AG_WARM") ? 1 : 0; r < n_req; r++) {
        if (g[r].n == 0) continue;
        fprintf(stderr, "speed: request %d: its first word %.0f ms after it came, then %d words at %.1f a second\n", r,
                g[r].t_first - g[r].t_add, g[r].n - 1, g[r].n > 1 ? (g[r].n - 1) * 1000.0 / (g[r].t_last - g[r].t_first) : 0.0);
        if (t0 == 0 || g[r].t_add < t0) t0 = g[r].t_add;
        if (g[r].t_last > t1) t1 = g[r].t_last;
        words += g[r].n;
    }
    if (words > 0) fprintf(stderr, "speed: all: %d words in %.0f ms, %.1f a second together\n", words, t1 - t0, words * 1000.0 / (t1 - t0));
    fprintf(stderr, "the pool at the end: %d of its %d blocks held\n", ag_session_pool_cells(s) / 256 - ag_session_free_blocks(s),
            ag_session_pool_cells(s) / 256);
    for (int r = 0; r < n_req; r++) {
        printf("{\"request\": \"%s\", \"ids\": [", argv[6 + r]);
        for (int i = 0; i < g[r].n; i++) printf("%s%d", i ? ", " : "", g[r].ids[i]);
        printf("]}\n");
    }
    ag_sched_free(q);
    ag_session_free(s);
    ag_chat_free(chat);
    ag_model_close(m);
    return 0;
}
