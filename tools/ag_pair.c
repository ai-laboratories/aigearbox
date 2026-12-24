#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"

static int read_ids(const char *s, int32_t *out, int max) {
    int n = 0;
    for (const char *p = s; *p && n < max;) {
        out[n++] = (int32_t)strtol(p, (char **)&p, 10);
        while (*p == ',' || *p == ' ') p++;
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: ag_pair <model.gguf> <card|memory|nvme> <threads> <n_steps> <ids a> <ids b>\n"); return 2; }
    static int32_t a[4096], b[4096];
    const int na = read_ids(argv[5], a, 4096), nb = read_ids(argv[6], b, 4096), steps = atoi(argv[4]);
    if (na != nb || na < 1) { fprintf(stderr, "the two prompts must hold the same number of ids (%d and %d)\n", na, nb); return 2; }
    char why[1024];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    ag_place pl = {0};
    pl.placement = strcmp(argv[2], "card") == 0 ? AG_PLACE_CARD : strcmp(argv[2], "memory") == 0 ? AG_PLACE_CARD_MEMORY : AG_PLACE_CARD_MEMORY_NVME;
    pl.n_ctx = 4096;
    pl.n_slots = 2;
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { pl.keep_split = 1; pl.n_layers_experts_in_memory = atoi(ncm); }
    pl.n_threads = atoi(argv[3]);
    if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
    ag_session *s = ag_session_new_slots(m, 2, why, sizeof(why));
    if (!s) { fprintf(stderr, "refused: %s\n", why); return 1; }
    fprintf(stderr, "placed: the first %d layers' experts in memory; 2 slots of %d tokens\n", pl.n_layers_experts_in_memory, pl.n_ctx);
    const int nv = ag_model_n_vocab(m);
    float *logits = malloc(sizeof(float) * (size_t)nv * 2);
    int32_t *both = malloc(sizeof(int32_t) * (size_t)na * 2);
    memcpy(both, a, sizeof(int32_t) * (size_t)na);
    memcpy(both + na, b, sizeof(int32_t) * (size_t)na);
    static const int both_slots[2] = {0, 1};
    if (ag_session_pass(s, both_slots, 2, na, both, logits, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    int32_t *out[2] = {malloc(sizeof(int32_t) * (size_t)(steps + 1)), malloc(sizeof(int32_t) * (size_t)(steps + 1))};
    for (int k = 0; k <= steps; k++) {
        int32_t next[2];
        for (int q = 0; q < 2; q++) {
            const float *l = logits + (size_t)q * nv;
            int32_t best = 0;
            for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
            next[q] = out[q][k] = best;
        }
        if (k < steps && ag_session_pass(s, both_slots, 2, 1, next, logits, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    }
    for (int q = 0; q < 2; q++) {
        printf("ids %c:", 'a' + q);
        for (int k = 0; k <= steps; k++) printf("%s%d", k ? "," : " ", out[q][k]);
        printf("\n");
    }
    ag_session_free(s);
    ag_model_close(m);
    return 0;
}
