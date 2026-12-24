#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jinja.h"
#include "peg.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ag_jsg <schemas.jsonl>\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "%s could not be read\n", argv[1]); return 1; }
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    int i = 0;
    while ((n = getline(&line, &cap, f)) > 0) {
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (!n) continue;
        jarena *a = jarena_new();
        char why[2048];
        jv *schema = jv_from_json(a, line, (size_t)n, why, sizeof(why));
        printf("== %d\n", i++);
        char *out = NULL;
        if (!schema) printf("ERROR (not JSON): %s\n", why);
        else if (json_schema_to_grammar(a, schema, &out, why, sizeof(why)) != 0) printf("ERROR: %s\n", why);
        else fputs(out, stdout);
        fflush(stdout);
        jarena_free(a);
    }
    free(line);
    fclose(f);
    return 0;
}
