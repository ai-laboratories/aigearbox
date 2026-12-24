#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/phonemize.h"

int ag_g2p_word(const char *word, char **out);

int main(int argc, char **argv) {
    const int words = argc > 1 && !strcmp(argv[1], "--fallback");
    char *line = NULL, why[256];
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&line, &cap, stdin)) >= 0) {
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (!n) continue;
        if (words) {
            char *o = NULL;
            if (ag_g2p_word(line, &o) != 0) { fprintf(stderr, "the fallback network is not there\n"); return 1; }
            printf("%s\t%s\n", line, o);
            free(o);
            continue;
        }
        char *ps = NULL, *ws = NULL;
        if (ag_phonemize_en(line, &ps, why, sizeof(why)) != 0 || ag_phonemize_en_words(line, &ws, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        printf("%s\n%s\n", ps, ws);
        free(ps), free(ws);
    }
    free(line);
    return 0;
}
