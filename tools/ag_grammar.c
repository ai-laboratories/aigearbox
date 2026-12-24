#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/grammar.h"
#include "aigearbox/model.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)len + 1);
    *n = fread(b, 1, (size_t)len, f);
    b[*n] = 0;
    fclose(f);
    return b;
}

static void step(const ag_grammar *g, int n_vocab, int32_t *ids, float *logits, int k) {
    for (int i = 0; i < n_vocab; i++) ids[i] = i, logits[i] = 0.0f;
    ag_grammar_apply(g, ids, logits, (size_t)n_vocab);
    unsigned long long h = 1469598103934665603ULL;
    int count = 0, shown = 0;
    char first[256] = "";
    for (int i = 0; i < n_vocab; i++)
        if (logits[i] != -INFINITY) {
            count++;
            for (int b = 0; b < 4; b++) h = (h ^ (((unsigned)i >> (8 * b)) & 0xff)) * 1099511628211ULL;
            if (shown < 8) { snprintf(first + strlen(first), sizeof(first) - strlen(first), " %d", i); shown++; }
        }
    printf("step %d: allowed %d hash %016llx first%s\n", k, count, h, first);
}

int main(int argc, char **argv) {
    if (argc < 3 || (argc < 4 && strcmp(argv[2], "pieces"))) { fprintf(stderr, "usage: ag_grammar <model.gguf> <grammar.gbnf> <ids file> [print] | ag_grammar <model.gguf> pieces\n"); return 2; }
    char why[512];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    if (!strcmp(argv[2], "pieces")) {
        char buf[512];
        for (int i = 0; i < ag_model_n_vocab(m); i++) {
            const int n = ag_token_piece(m, i, 1, buf, sizeof(buf));
            printf("%d %d %d %d\n", i, n, n > 0 ? (unsigned char)buf[0] : -1, ag_token_is_eog(m, i));
        }
        ag_model_close(m);
        return 0;
    }
    ag_grammar_vocab *v = ag_grammar_vocab_new(m);
    size_t gl = 0, il = 0;
    char *gbnf = slurp(argv[2], &gl), *idtext = slurp(argv[3], &il);
    if (!gbnf || !idtext) { fprintf(stderr, "a file could not be read\n"); return 1; }
    if (argc > 4 && !strcmp(argv[4], "print")) {
        printf("rules:\n");
        if (ag_grammar_print(v, gbnf, stdout, why, sizeof(why)) != 0) { printf("refused: %s\n", why); return 0; }
    }
    ag_grammar *g = ag_grammar_new(v, gbnf, "root", 0, NULL, 0, NULL, 0, why, sizeof(why));
    if (!g) { printf("refused: %s\n", why); return 0; }
    const int n_vocab = ag_model_n_vocab(m);
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)n_vocab);
    float *logits = malloc(sizeof(float) * (size_t)n_vocab);
    int k = 0;
    for (char *p = idtext;;) {
        step(g, n_vocab, ids, logits, k);
        while (*p && (*p == ',' || *p == ' ' || *p == '\n')) p++;
        if (!*p) break;
        const int32_t id = (int32_t)strtol(p, &p, 10);
        if (ag_grammar_accept(g, id, why, sizeof(why)) != 0) { printf("token %d refused: %s\n", id, why); break; }
        k++;
    }
    ag_grammar_free(g);
    ag_grammar_vocab_free(v);
    free(ids), free(logits), free(gbnf), free(idtext);
    ag_model_close(m);
    return 0;
}
