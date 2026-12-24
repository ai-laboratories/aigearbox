#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/model.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

static const char *differ(const int32_t *a, int na, const int32_t *b, int nb) {
    static char say[64];
    int i = 0;
    while (i < na && i < nb && a[i] == b[i]) i++;
    snprintf(say, sizeof(say), "NO, from word %d of %d", i + 1, na);
    return say;
}

static double median(double *t, int n) {
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && t[j - 1] > t[j]; j--) { const double x = t[j]; t[j] = t[j - 1], t[j - 1] = x; }
    return t[(n - 1) / 2];
}

static int lookup(const int32_t *ctx, int n_ctx, int ngram, int least, int k, int32_t *draft) {
    for (int n = ngram; n >= least; n--) {
        if (n_ctx <= n) continue;
        const int32_t *tail = ctx + n_ctx - n;
        for (int at = n_ctx - n - 1; at >= 0; at--) {
            if (memcmp(ctx + at, tail, sizeof(int32_t) * (size_t)n) != 0) continue;
            int d = 0;
            for (int i = at + n; i < n_ctx && d < k; i++) draft[d++] = ctx[i];
            if (d > 0) return d;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ag_spec <model.gguf> <prompts file> <words> [K] [n-gram]\n"); return 2; }
    const int reps = getenv("REPEAT") && atoi(getenv("REPEAT")) > 0 ? (atoi(getenv("REPEAT")) < 16 ? atoi(getenv("REPEAT")) : 16) : 1;
    const int max_new = atoi(argv[3]), K = argc > 4 ? atoi(argv[4]) : 10, NG = argc > 5 ? atoi(argv[5]) : 3, G = argc > 6 ? atoi(argv[6]) : 1;
    char why[1024];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    ag_place pl = {0};
    pl.card = 0, pl.placement = AG_PLACE_CARD, pl.n_ctx = 8192, pl.n_threads = 4, pl.n_slots = 2;
    const char *place = getenv("AG_PLACE"), *ncm = getenv("AG_N_CPU_MOE");
    if (place && !strcmp(place, "memory")) pl.placement = AG_PLACE_CARD_MEMORY;
    if (ncm && *ncm) pl.keep_split = 1, pl.n_layers_experts_in_memory = atoi(ncm);
    const char *mtp = argc > 7 ? argv[7] : NULL;
    if (mtp) pl.card_reserve = (size_t)256 << 20;
    if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "refused: %s\n", why); return 1; }
    fprintf(stderr, "placed: %d layers' experts in memory, %.2f GiB on the card\n", pl.n_layers_experts_in_memory, pl.card_bytes / 1073741824.0);
    if (mtp && ag_model_add_mtp(m, strcmp(mtp, "self") ? mtp : "", why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    ag_session *s = ag_session_new_slots(m, 2, why, sizeof(why));
    if (!s) { fprintf(stderr, "refused: %s\n", why); return 1; }
    const size_t state_n = ag_session_slot_state_size(s);
    void *state = malloc(state_n ? state_n : 1);
    const int nv = ag_model_n_vocab(m);
    float *logits = malloc(sizeof(float) * (size_t)nv);

    FILE *f = fopen(argv[2], "rb");
    if (!f) { fprintf(stderr, "%s could not be read\n", argv[2]); return 1; }
    fseek(f, 0, SEEK_END);
    const long fl = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *all = malloc((size_t)fl + 1);
    if (fread(all, 1, (size_t)fl, f) != (size_t)fl) return 1;
    all[fl] = 0;
    fclose(f);
    double tot_base = 0, tot_spec = 0, tot_mtp = 0;
    long tot_words = 0;
    int idx = 0;
    for (char *p = all; p && *p; idx++) {
        char *sep = strstr(p, "\n=====\n");
        if (sep) *sep = 0;
        const size_t pl_n = strlen(p);
        int32_t *ctx = malloc(sizeof(int32_t) * (pl_n + (size_t)max_new + 16));
        const int n_prompt = ag_tokenize(m, p, pl_n, 1, ctx, (int)pl_n + 16, why, sizeof(why));
        if (n_prompt <= 0) { fprintf(stderr, "%s\n", why); return 1; }
        int32_t *base = malloc(sizeof(int32_t) * (size_t)max_new), *spec = malloc(sizeof(int32_t) * (size_t)max_new);
        int32_t *mout = malloc(sizeof(int32_t) * (size_t)max_new);
        int nb = 0, ns = 0, nm = 0;
        double t_base = 0, t_spec = 0, t_mtp = 0, tb[16], ts[16], tm[16];
        long drafts = 0, guessed = 0, landed = 0, passes = 0, replays = 0, m_passes = 0, m_hits = 0, m_guesses = 0;
        for (int r = 0; r < reps; r++) {
            drafts = guessed = landed = passes = replays = m_passes = m_hits = m_guesses = 0, nm = 0, t_mtp = 0;
            for (int way = 0; way < 2; way++) {
                ag_session_reset_slot(s, 0);
                if (ag_session_eval(s, ctx, n_prompt, logits, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                int32_t last = 0;
                for (int i = 1; i < nv; i++)
                    if (logits[i] > logits[last]) last = i;
                int32_t *out = way ? spec : base;
                int n = 0, n_ctx = n_prompt;
                out[n++] = last, ctx[n_ctx++] = last;
                const double t0 = now();
                while (n < max_new && !ag_token_is_eog(m, last)) {
                    int32_t draft[64], in[65], best[65];
                    const int d = way ? lookup(ctx, n_ctx, NG, G, K < max_new - n ? K : max_new - n, draft) : 0;
                    in[0] = last;
                    for (int i = 0; i < d; i++) in[1 + i] = draft[i];
                    const int past0 = ag_session_slot_past(s, 0);
                    if (d && ag_session_copy_state(s, 0, 1, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                    if (ag_session_pass_greedy_all(s, 0, d + 1, in, best, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                    passes += way;
                    int j = 0;
                    while (j < d && best[j] == draft[j] && !ag_token_is_eog(m, draft[j])) j++;
                    if (d) drafts++, guessed += d, landed += j;
                    if (j < d) {
                        if (ag_session_copy_state(s, 1, 0, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                        ag_session_truncate_slot(s, 0, past0);
                        if (ag_session_pass_greedy_all(s, 0, j + 1, in, best + 32, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                        replays++;
                    }
                    for (int i = 0; i < j && n < max_new; i++) out[n++] = draft[i], ctx[n_ctx++] = draft[i];
                    if (n < max_new) out[n++] = best[j], ctx[n_ctx++] = best[j];
                    last = out[n - 1];
                }
                const double t = now() - t0;
                if (way) ns = n, t_spec = t;
                else nb = n, t_base = t;
            }
            if (mtp) {
                ag_session_reset_slot(s, 0);
                int32_t *pb = malloc(sizeof(int32_t) * (size_t)n_prompt), *next = malloc(sizeof(int32_t) * (size_t)n_prompt);
                if (ag_session_pass_greedy_all(s, 0, n_prompt, ctx, pb, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                int32_t last = pb[n_prompt - 1], draft = -1;
                mout[nm++] = last;
                const double t0 = now();
                for (int i = 0; i + 1 < n_prompt; i++) next[i] = ctx[i + 1];
                next[n_prompt - 1] = last;
                if (ag_session_pass_mtp(s, 0, n_prompt, next, &draft, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                const int both = getenv("BOTH") != NULL;
                int32_t *hist = malloc(sizeof(int32_t) * ((size_t)n_prompt + (size_t)max_new + 2));
                memcpy(hist, ctx, sizeof(int32_t) * (size_t)n_prompt);
                int n_hist = n_prompt;
                hist[n_hist++] = last;
                while (nm < max_new && !ag_token_is_eog(m, last)) {
                    int32_t in[65], best[65], nx[65], dr[64];
                    int d = both ? lookup(hist, n_hist, NG, G, K < max_new - nm ? K : max_new - nm, dr) : 0;
                    if (!d) dr[0] = draft, d = 1;
                    in[0] = last;
                    for (int i = 0; i < d; i++) in[1 + i] = dr[i];
                    const int past0 = ag_session_slot_past(s, 0);
                    if (ag_session_copy_state(s, 0, 1, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                    if (ag_session_pass_greedy_all(s, 0, d + 1, in, best, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                    m_passes++, m_guesses++;
                    int j = 0;
                    while (j < d && best[j] == dr[j] && !ag_token_is_eog(m, dr[j])) j++;
                    if (j == d) m_hits++;
                    if (j < d) {
                        if (ag_session_copy_state(s, 1, 0, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                        ag_session_truncate_slot(s, 0, past0);
                        if (ag_session_pass_greedy_all(s, 0, j + 1, in, best + 32, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                        m_passes++;
                    }
                    for (int i = 0; i < j; i++) nx[i] = dr[i];
                    nx[j] = best[j];
                    for (int i = 0; i <= j && nm < max_new; i++) mout[nm++] = nx[i], hist[n_hist++] = nx[i];
                    last = best[j];
                    if (ag_session_pass_mtp(s, 0, j + 1, nx, &draft, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
                }
                free(hist);
                t_mtp = now() - t0;
                free(pb), free(next);
            }
            tb[r] = t_base, ts[r] = t_spec, tm[r] = t_mtp;
        }
        t_base = median(tb, reps), t_spec = median(ts, reps), t_mtp = median(tm, reps);
        const int same = nb == ns && memcmp(base, spec, sizeof(int32_t) * (size_t)nb) == 0;
        if (mtp) {
            const int msame = nb == nm && memcmp(base, mout, sizeof(int32_t) * (size_t)nb) == 0;
            printf("prompt %d %s: %.1f -> %.1f words/s, %.2fx; %ld passes (%.2f words a pass), %ld of %ld guesses landed (%.0f%%); the same "
                   "words: %s\n", idx, getenv("BOTH") ? "MTP and copied" : "MTP", nb / t_base, nm / t_mtp, (nb / t_base) > 0 ? (nm / t_mtp) / (nb / t_base) : 0.0, m_passes,
                   (double)nm / m_passes, m_hits, m_guesses, m_guesses ? 100.0 * m_hits / m_guesses : 0.0, msame ? "yes" : differ(base, nb, mout, nm));
            tot_mtp += t_mtp;
        }
        free(mout);
        printf("prompt %d (%d tokens): one word a pass %d words in %.2f s (%.1f words/s); guessed ahead %d words in %.2f s (%.1f words/s), "
               "%.2fx; %ld passes (%.2f words a pass), %ld guesses of %.1f words, %.0f%% of guessed words landed, %ld passes again; "
               "the same words: %s\n",
               idx, n_prompt, nb, t_base, nb / t_base, ns, t_spec, ns / t_spec, t_base / t_spec, passes, (double)ns / passes, drafts,
               drafts ? (double)guessed / drafts : 0.0, guessed ? 100.0 * landed / guessed : 0.0, replays, same ? "yes" : differ(base, nb, spec, ns));
        fflush(stdout);
        tot_base += t_base, tot_spec += t_spec, tot_words += nb;
        free(base), free(spec), free(ctx);
        p = sep ? sep + 7 : NULL;
    }
    printf("all: %ld words, one a pass %.1f words/s, guessed ahead %.1f words/s, %.2fx\n", tot_words, tot_words / tot_base, tot_words / tot_spec,
           tot_base / tot_spec);
    if (mtp) printf("all, %s: %.1f words/s, %.2fx\n", getenv("BOTH") ? "MTP and copied" : "MTP", tot_words / tot_mtp, tot_base / tot_mtp);
    free(state), free(logits), free(all);
    ag_session_free(s);
    ag_model_close(m);
    return 0;
}
