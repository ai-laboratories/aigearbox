#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "aigearbox/model.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

#define GiB(x) ((double)(x) / (1 << 30))

int main(int argc, char **argv) {
    if (argc != 6 || (strcmp(argv[2], "card") != 0 && strcmp(argv[2], "memory") != 0 && strcmp(argv[2], "nvme") != 0)) {
        fprintf(stderr, "usage: ag_greedy <model.gguf> <card|memory|nvme> <threads> <n_predict> <id,id,... | @file>\n");
        return 2;
    }
    int threads = atoi(argv[3]), n_predict = atoi(argv[4]);
    char *ids = NULL;
    if (argv[5][0] == '@') {
        FILE *f = fopen(argv[5] + 1, "rb");
        long sz = -1;
        if (f && fseek(f, 0, SEEK_END) == 0) sz = ftell(f);
        if (sz < 0 || fseek(f, 0, SEEK_SET) != 0 || !(ids = malloc((size_t)sz + 1)) || fread(ids, 1, (size_t)sz, f) != (size_t)sz) {
            fprintf(stderr, "ag_greedy: %s could not be read\n", argv[5] + 1);
            return 2;
        }
        ids[sz] = 0;
        fclose(f);
    } else {
        ids = strdup(argv[5]);
    }
    int n_prompt = 1;
    for (const char *c = ids; *c; c++) n_prompt += *c == ',';
    int32_t *prompt = malloc(sizeof(int32_t) * (size_t)n_prompt);
    int k = 0;
    for (char *t = strtok(ids, ","); t && k < n_prompt; t = strtok(NULL, ",")) prompt[k++] = (int32_t)atoi(t);
    n_prompt = k;

    ag_card cards[16];
    int n_cards = ag_cards(cards, 16);
    size_t mem_total = 0, mem_free = 0;
    ag_memory(&mem_total, &mem_free);
    for (int i = 0; i < n_cards && i < 16; i++)
        fprintf(stderr, "card %d: %s (%s), %.2f GiB of %.2f free\n", i, cards[i].description, cards[i].name, GiB(cards[i].memory_free),
                GiB(cards[i].memory_total));
    fprintf(stderr, "memory: %.2f GiB of %.2f available; %s on %s\n", GiB(mem_free), GiB(mem_total), argv[1],
            ag_on_nvme(argv[1]) ? "an NVMe drive" : "no NVMe drive");

    char why[1024];
    double t0 = now();
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    ag_place pl = {0};
    pl.card = 0;
    pl.placement = strcmp(argv[2], "card") == 0 ? AG_PLACE_CARD : strcmp(argv[2], "memory") == 0 ? AG_PLACE_CARD_MEMORY
                                                                                    : AG_PLACE_CARD_MEMORY_NVME;
    pl.n_ctx = getenv("AG_N_CTX") ? atoi(getenv("AG_N_CTX")) : 4096;
    pl.n_threads = threads;
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { pl.keep_split = 1; pl.n_layers_experts_in_memory = atoi(ncm); }
    if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
    fprintf(stderr, "placed: %.2f GiB on the card, %.2f GiB in memory (the first %d layers' experts), for %d tokens\n",
            GiB(pl.card_bytes), GiB(pl.memory_bytes), pl.n_layers_experts_in_memory, pl.n_ctx);
    ag_session *s = ag_session_new(m, why, sizeof(why));
    if (!s) { fprintf(stderr, "refused: %s\n", why); return 1; }
    double t1 = now();
    fprintf(stderr, "opened and placed %s (%s) in %.2f s\n", argv[1], ag_model_family(m), t1 - t0);

    int nv = ag_model_n_vocab(m), eos = ag_model_eos(m);
    float *logits = malloc(sizeof(float) * (size_t)nv);
    if (ag_session_eval(s, prompt, n_prompt, logits, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    double t2 = now();

    int written = 0;
    printf("ids:");
    for (; written < n_predict; written++) {
        int32_t best = 0;
        for (int i = 1; i < nv; i++)
            if (logits[i] > logits[best]) best = i;
        printf("%s%d", written ? "," : " ", best);
        if (getenv("AG_SAY_TOP")) {
            int32_t second = best == 0 ? 1 : 0;
            for (int i = 0; i < nv; i++)
                if (i != best && logits[i] > logits[second]) second = i;
            double z = 0;
            for (int i = 0; i < nv; i++) z += exp((double)logits[i] - logits[best]);
            fprintf(stderr, "top %d: %d %.6f, %d %.6f\n", written, best, 1.0 / z, second, exp((double)logits[second] - logits[best]) / z);
        }
        fflush(stdout);
        if (best == eos) { written++; break; }
        if (written + 1 < n_predict && ag_session_eval(s, &best, 1, logits, why, sizeof(why)) != 0) {
            fprintf(stderr, "\n%s\n", why);
            return 1;
        }
    }
    printf("\n");
    double t3 = now();
    fprintf(stderr, "read %d prompt tokens in %.2f s (%.1f tok/s); wrote %d tokens in %.2f s (%.1f tok/s)\n", n_prompt, t2 - t1,
            n_prompt / (t2 - t1), written, t3 - t2, written > 1 ? (written - 1) / (t3 - t2) : 0.0);
    free(logits);
    free(prompt);
    free(ids);
    ag_session_free(s);
    ag_model_close(m);
    return 0;
}
