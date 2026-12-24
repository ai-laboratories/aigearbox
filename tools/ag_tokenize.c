#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"
#include "model_internal.h"

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ag_tokenize <model.gguf> <special 0|1> <file> ...\n"); return 2; }
    char why[512];
    const size_t al = strlen(argv[1]);
    if (al > 6 && !strcmp(argv[1] + al - 6, ".model")) {
        ag_vocab *v = ag_vocab_spiece(argv[1], why, sizeof(why));
        if (!v) { fprintf(stderr, "%s\n", why); return 1; }
        for (int a = 3; a < argc; a++) {
            FILE *f = fopen(argv[a], "rb");
            if (!f) { fprintf(stderr, "%s could not be read\n", argv[a]); return 1; }
            fseek(f, 0, SEEK_END);
            const long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            char *text = malloc((size_t)len + 1);
            const size_t got = fread(text, 1, (size_t)len, f);
            fclose(f);
            const int n = ag_vocab_tokenize(v, text, got, atoi(argv[2]), NULL, 0);
            int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n ? n : 1));
            ag_vocab_tokenize(v, text, got, atoi(argv[2]), ids, n);
            printf("%s:", argv[a]);
            for (int i = 0; i < n; i++) printf("%s%d", i ? "," : " ", ids[i]);
            printf("\n");
            free(ids), free(text);
        }
        ag_vocab_free(v);
        return 0;
    }
    struct gguf_context *keys = gguf_init_from_file(argv[1], (struct gguf_init_params){.no_alloc = true, .ctx = NULL});
    ag_model *m;
    if (keys && gguf_get_n_tensors(keys) == 0) {
        m = calloc(1, sizeof(*m));
        m->gguf = keys;
        if (ag_vocab_load(m, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    } else {
        if (keys) gguf_free(keys), keys = NULL;
        m = ag_model_open(argv[1], why, sizeof(why));
        if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    }
    int special = atoi(argv[2]);
    for (int a = 3; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        if (!f) { fprintf(stderr, "%s could not be read\n", argv[a]); return 1; }
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *text = malloc((size_t)len + 1);
        size_t got = fread(text, 1, (size_t)len, f);
        fclose(f);
        int n = ag_tokenize(m, text, got, special, NULL, 0, why, sizeof(why));
        if (n < 0) { fprintf(stderr, "%s: %s\n", argv[a], why); return 1; }
        int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n ? n : 1));
        ag_tokenize(m, text, got, special, ids, n, why, sizeof(why));
        char *back = malloc(got * 4 + 64);
        size_t bl = 0;
        int round = 1;
        printf("%s:", argv[a]);
        for (int i = 0; i < n; i++) {
            printf("%s%d", i ? "," : " ", ids[i]);
            int pl = ag_token_piece(m, ids[i], special, back + bl, got * 4 + 64 - bl);
            if (pl < 0 || bl + (size_t)pl > got * 4 + 64) round = 0; else bl += (size_t)pl;
        }
        printf(" %s\n", round && bl == got && memcmp(back, text, got) == 0 ? "round" : "not round");
        free(back);
        free(ids);
        free(text);
    }
    if (keys) ag_vocab_free(m->vocab), gguf_free(keys), free(m);
    else ag_model_close(m);
    return 0;
}
