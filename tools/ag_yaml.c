#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jinja.h"
#include "yaml.h"

int main(int argc, char **argv) {
    const int as_yaml = argc == 3 && !strcmp(argv[1], "--yaml"), ordered = argc == 3 && !strcmp(argv[1], "--yaml-ordered");
    if (argc != 2 && !as_yaml && !ordered) { fprintf(stderr, "usage: ag_yaml [--yaml|--yaml-ordered] <file.yaml>\n"); return 2; }
    const char *path = argv[argc - 1];
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) { perror("read"); return 1; }
    fclose(f);
    jarena *a = jarena_new();
    char why[256];
    jv *v = yaml_parse(a, s, (size_t)n, why, sizeof(why));
    if (!v) { fprintf(stderr, "%s\n", why); return 1; }
    size_t len = 0;
    if (as_yaml || ordered) {
        char *y = yaml_dump(a, v, as_yaml, &len);
        fwrite(y, 1, len, stdout);
    } else {
        char *js = jv_dump(a, v, &len);
        fwrite(js, 1, len, stdout);
        putchar('\n');
    }
    jarena_free(a);
    free(s);
    return 0;
}
