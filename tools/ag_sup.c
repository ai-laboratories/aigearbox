#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/chat.h"
#include "aigearbox/model.h"
#include "aigearbox/sample.h"
#include "aigearbox/worker.h"

typedef struct {
    int32_t ids[8192];
    int n, why, done;
    char words[512];
} got_t;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int ended = 0;

static void on_word(int32_t id, void *ud) {
    got_t *g = ud;
    if (g->n < 8192) g->ids[g->n++] = id;
}

static void on_end(int why, const char *words, void *ud) {
    got_t *g = ud;
    pthread_mutex_lock(&mu);
    g->why = why;
    g->done = 1;
    snprintf(g->words, sizeof(g->words), "%s", words ? words : "");
    ended++;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&mu);
}

static void sampling_of(const char *spec, int r, const ag_model *m, ag_sampling *sp) {
    for (int i = 0; i < r && strchr(spec, ';'); i++) spec = strchr(spec, ';') + 1;
    ag_sampling_defaults(sp, m);
    char buf[512];
    snprintf(buf, sizeof(buf), "%.*s", (int)(strchr(spec, ';') ? (size_t)(strchr(spec, ';') - spec) : strlen(spec)), spec);
    for (char *kv = strtok(buf, ","); kv; kv = strtok(NULL, ",")) {
        char *eq = strchr(kv, '=');
        if (!eq) continue;
        *eq = '\0';
        const char *v = eq + 1;
        if (!strcmp(kv, "temp")) sp->temp = (float)atof(v);
        else if (!strcmp(kv, "top_k")) sp->top_k = atoi(v);
        else if (!strcmp(kv, "top_p")) sp->top_p = (float)atof(v);
        else if (!strcmp(kv, "min_p")) sp->min_p = (float)atof(v);
        else if (!strcmp(kv, "seed")) sp->seed = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(kv, "presence")) sp->penalty_present = (float)atof(v);
    }
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: ag_sup <model.gguf> <card|memory|nvme> <threads> <n_slots> <n_predict> <request> ...\n"); return 2; }
    const int n_req = argc - 6, n_predict = atoi(argv[5]);
    char why[1024];
    ag_worker_config cfg = {0};
    snprintf(cfg.model, sizeof(cfg.model), "%s", argv[1]);
    cfg.placement = strcmp(argv[2], "card") == 0 ? AG_PLACE_CARD : strcmp(argv[2], "memory") == 0 ? AG_PLACE_CARD_MEMORY : AG_PLACE_CARD_MEMORY_NVME;
    cfg.card = 0;
    const char *nctx = getenv("AG_N_CTX");
    cfg.n_ctx = nctx && *nctx ? atoi(nctx) : 4096;
    cfg.n_threads = atoi(argv[3]);
    cfg.n_slots = atoi(argv[4]);
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { cfg.keep_split = 1; cfg.n_layers_experts_in_memory = atoi(ncm); }
    cfg.ram_ok = getenv("AG_RAM_OK") != NULL;
    ag_supervisor *sv = ag_supervisor_start(&cfg, why, sizeof(why));
    if (!sv) { fprintf(stderr, "refused: %s\n", why); return 1; }
    const ag_place *pl = ag_supervisor_place(sv);
    fprintf(stderr, "placed through the supervisor: the first %d layers' experts in memory; %d slots of %d tokens\n",
            pl->n_layers_experts_in_memory, ag_supervisor_slots(sv), pl->n_ctx);
    const ag_model *m = ag_supervisor_model(sv);
    const ag_chat *chat = ag_supervisor_chat(sv);
    got_t *g = calloc((size_t)n_req, sizeof(got_t));
    ag_supervisor_hold(sv);
    for (int r = 0; r < n_req; r++) {
        FILE *f = fopen(argv[6 + r], "rb");
        if (!f) { fprintf(stderr, "%s could not be read\n", argv[6 + r]); return 1; }
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *text = malloc((size_t)n + 1);
        if (fread(text, 1, (size_t)n, f) != (size_t)n) return 1;
        text[n] = 0;
        fclose(f);
        const size_t al = strlen(argv[6 + r]);
        const int raw = al > 4 && strcmp(argv[6 + r] + al - 4, ".txt") == 0;
        char *prompt = text;
        size_t plen = (size_t)n;
        if (!raw && ag_chat_render(chat, text, (size_t)n, &prompt, &plen, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        const int n_ids = ag_tokenize(m, prompt, plen, 1, NULL, 0, why, sizeof(why));
        int32_t *ids = malloc(sizeof(int32_t) * (size_t)n_ids);
        int *starts = malloc(sizeof(int) * (size_t)n_ids);
        ag_tokenize(m, prompt, plen, 1, ids, n_ids, why, sizeof(why));
        const int n_starts = raw ? 0 : ag_chat_user_starts(chat, ids, n_ids, starts, n_ids);
        ag_sampling sp;
        const char *samp = getenv("AG_SAMPLING");
        if (samp) sampling_of(samp, r, m, &sp);
        if (ag_supervisor_submit(sv, ids, n_ids, starts, n_starts, n_predict, samp ? &sp : NULL, on_word, on_end, &g[r], why, sizeof(why)) < 0) {
            fprintf(stderr, "request %d refused: %s\n", r, why);
            g[r].done = 1;
            pthread_mutex_lock(&mu);
            ended++;
            pthread_mutex_unlock(&mu);
        }
        if (prompt != text) free(prompt);
        free(text);
        free(ids);
        free(starts);
    }
    ag_supervisor_go(sv);
    pthread_mutex_lock(&mu);
    while (ended < n_req) pthread_cond_wait(&cv, &mu);
    pthread_mutex_unlock(&mu);
    static const char *ends[] = {"", "a token that ends it", "its length", "cancelled", "failed"};
    for (int r = 0; r < n_req; r++) {
        printf("{\"request\": \"%s\", \"end\": \"%s\", \"ids\": [", argv[6 + r], g[r].why < 0 && g[r].why >= -4 ? ends[-g[r].why] : "?");
        for (int i = 0; i < g[r].n; i++) printf("%s%d", i ? ", " : "", g[r].ids[i]);
        printf("]}\n");
        if (g[r].words[0]) fprintf(stderr, "request %d: %s\n", r, g[r].words);
    }
    fprintf(stderr, "restarts %d, %s\n", ag_supervisor_restarts(sv), ag_supervisor_state(sv));
    ag_supervisor_stop(sv);
    free(g);
    return 0;
}
