#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/chat.h"
#include "aigearbox/model.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

static void json_str(const char *s, size_t n) {
    putchar('"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c == '\n') printf("\\n");
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    if (argc != 6 || (strcmp(argv[2], "card") != 0 && strcmp(argv[2], "memory") != 0 && strcmp(argv[2], "nvme") != 0)) {
        fprintf(stderr, "usage: ag_answer <model.gguf> <card|memory|nvme> <threads> <n_predict> <request.json>\n");
        return 2;
    }
    int threads = atoi(argv[3]), n_predict = atoi(argv[4]);
    FILE *f = fopen(argv[5], "rb");
    if (!f) { fprintf(stderr, "%s could not be read\n", argv[5]); return 1; }
    fseek(f, 0, SEEK_END);
    long rl = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *req = malloc((size_t)rl + 1);
    size_t got = fread(req, 1, (size_t)rl, f);
    fclose(f);

    char why[1024];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    ag_chat *chat = ag_chat_for_model(m, why, sizeof(why));
    if (!chat) { fprintf(stderr, "%s\n", why); return 1; }
    char *prompt = NULL;
    size_t plen = 0;
    if (ag_chat_render(chat, req, got, &prompt, &plen, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
    int n_ids = ag_tokenize(m, prompt, plen, 1, NULL, 0, why, sizeof(why));
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n_ids > 0 ? n_ids : 1));
    ag_tokenize(m, prompt, plen, 1, ids, n_ids, why, sizeof(why));

    ag_place pl = {0};
    pl.placement = strcmp(argv[2], "card") == 0 ? AG_PLACE_CARD : strcmp(argv[2], "memory") == 0 ? AG_PLACE_CARD_MEMORY
                                                                                    : AG_PLACE_CARD_MEMORY_NVME;
    pl.n_ctx = n_ids + n_predict + 16;
    pl.n_threads = threads;
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { pl.keep_split = 1; pl.n_layers_experts_in_memory = atoi(ncm); }
    if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
    ag_session *s = ag_session_new(m, why, sizeof(why));
    if (!s) { fprintf(stderr, "refused: %s\n", why); return 1; }
    fprintf(stderr, "placed: %.2f GiB on the card, %.2f GiB in memory (the first %d layers' experts)\n", pl.card_bytes / 1073741824.0,
            pl.memory_bytes / 1073741824.0, pl.n_layers_experts_in_memory);

    int nv = ag_model_n_vocab(m);
    float *logits = malloc(sizeof(float) * (size_t)nv);
    double t0 = now();
    int *starts = malloc(sizeof(int) * (size_t)n_ids);
    const int n_starts = ag_chat_user_starts(chat, ids, n_ids, starts, n_ids);
    int ends[64];
    const int n_batches = ag_prompt_batches(n_ids, starts, n_starts, ends, 64);
    fprintf(stderr, "the template's user marker \"%s\", %d user's messages; the prompt in %d batches, ending", ag_chat_user_marker(chat),
            n_starts, n_batches);
    for (int b = 0; b < n_batches && b < 64; b++) fprintf(stderr, " %d", ends[b]);
    fprintf(stderr, "\n");
    if (ag_session_read_prompt(s, ids, n_ids, starts, n_starts, logits, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    free(starts);
    double t1 = now();
    int32_t *out = malloc(sizeof(int32_t) * (size_t)(n_predict > 0 ? n_predict : 1));
    int written = 0;
    const char *margins = getenv("AG_MARGINS");
    while (written < n_predict) {
        int32_t best = 0, second = -1;
        for (int i = 1; i < nv; i++)
            if (logits[i] > logits[best]) { second = best; best = i; }
            else if (second < 0 || logits[i] > logits[second]) second = i;
        if (margins) {
            double z = 0;
            for (int i = 0; i < nv; i++) z += exp((double)logits[i] - logits[best]);
            fprintf(stderr, "step %d: %d by %.6f over %d; p %.6f and %.6f\n", written, best, logits[best] - logits[second], second, 1.0 / z,
                    exp((double)logits[second] - logits[best]) / z);
        }
        if (ag_token_is_eog(m, best)) break;
        out[written++] = best;
        if (written < n_predict && ag_session_eval(s, &best, 1, logits, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    }
    double t2 = now();

    printf("{\"prompt_tokens\": %d, \"ids\": [", n_ids);
    for (int i = 0; i < written; i++) printf("%s%d", i ? ", " : "", out[i]);
    printf("], \"text\": ");
    size_t cap = 64, tl = 0;
    char *text = malloc(cap);
    for (int i = 0; i < written; i++) {
        char piece[256];
        int pl2 = ag_token_piece(m, out[i], 0, piece, sizeof(piece));
        if (pl2 <= 0) continue;
        if (tl + (size_t)pl2 > cap) { while (tl + (size_t)pl2 > cap) cap *= 2; text = realloc(text, cap); }
        memcpy(text + tl, piece, (size_t)pl2);
        tl += (size_t)pl2;
    }
    json_str(text, tl);
    printf(", \"read_tok_s\": %.1f, \"write_tok_s\": %.1f}\n", n_ids / (t1 - t0), written > 1 ? (written - 1) / (t2 - t1) : 0.0);
    free(text);
    free(out);
    free(logits);
    free(ids);
    free(prompt);
    free(req);
    ag_session_free(s);
    ag_chat_free(chat);
    ag_model_close(m);
    return 0;
}
