#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/worker.h"

typedef struct { int32_t *ids; int n, cap; } got;

static void on_token(int32_t id, void *ud) {
    got *g = ud;
    if (g->n == g->cap) {
        g->cap = g->cap ? g->cap * 2 : 64;
        g->ids = realloc(g->ids, sizeof(int32_t) * (size_t)g->cap);
    }
    g->ids[g->n++] = id;
}

int main(int argc, char **argv) {
    if (argc != 7 || (strcmp(argv[2], "card") != 0 && strcmp(argv[2], "memory") != 0 && strcmp(argv[2], "nvme") != 0)) {
        fprintf(stderr, "usage: ag_heal <model.gguf> <card|memory|nvme> <threads> <n_ctx> <n_predict> <request.json>\n");
        return 2;
    }
    FILE *f = fopen(argv[6], "rb");
    if (!f) { fprintf(stderr, "%s could not be read\n", argv[6]); return 1; }
    fseek(f, 0, SEEK_END);
    long rl = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *req = malloc((size_t)rl + 1);
    size_t n = fread(req, 1, (size_t)rl, f);
    fclose(f);

    ag_worker_config cfg = {0};
    snprintf(cfg.model, sizeof(cfg.model), "%s", argv[1]);
    cfg.placement = strcmp(argv[2], "card") == 0 ? AG_PLACE_CARD : strcmp(argv[2], "memory") == 0 ? AG_PLACE_CARD_MEMORY
                                                                                               : AG_PLACE_CARD_MEMORY_NVME;
    cfg.n_threads = atoi(argv[3]);
    cfg.n_ctx = atoi(argv[4]);
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { cfg.keep_split = 1; cfg.n_layers_experts_in_memory = atoi(ncm); }
    char why[1024];
    ag_supervisor *sv = ag_supervisor_start(&cfg, why, sizeof(why));
    if (!sv) { fprintf(stderr, "refused: %s\n", why); return 1; }
    const ag_place *pl = ag_supervisor_place(sv);
    fprintf(stderr, "%s: %.2f GiB on the card, %.2f GiB in memory (the first %d layers' experts), for %d tokens\n", ag_supervisor_state(sv),
            pl->card_bytes / 1073741824.0, pl->memory_bytes / 1073741824.0, pl->n_layers_experts_in_memory, pl->n_ctx);
    got g = {0};
    int rc = ag_supervisor_answer(sv, req, n, atoi(argv[5]), on_token, &g, why, sizeof(why));
    if (rc != 0) fprintf(stderr, "refused: %s\n", why);
    printf("{\"ids\": [");
    for (int i = 0; i < g.n; i++) printf("%s%d", i ? ", " : "", g.ids[i]);
    printf("], \"restarts\": %d, \"state\": \"%s\"}\n", ag_supervisor_restarts(sv), ag_supervisor_state(sv));
    ag_supervisor_stop(sv);
    free(g.ids);
    free(req);
    return rc ? 1 : 0;
}
