#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/chat.h"
#include "aigearbox/model.h"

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
    if (argc < 3) { fprintf(stderr, "usage: ag_chat <model.gguf> <request.json> ...\n"); return 2; }
    char why[1024];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    const char *tf = getenv("AG_CHAT_TEMPLATE_FILE");
    char *tsrc = NULL;
    if (tf) {
        FILE *f = fopen(tf, "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", tf); return 1; }
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        tsrc = malloc((size_t)n + 1);
        if (!tsrc || fread(tsrc, 1, (size_t)n, f) != (size_t)n) { fclose(f); fprintf(stderr, "cannot read %s\n", tf); return 1; }
        tsrc[n] = 0; fclose(f);
    }
    ag_chat *c = tsrc ? ag_chat_for_model_with(m, tsrc, why, sizeof(why)) : ag_chat_for_model(m, why, sizeof(why));
    free(tsrc);
    if (!c) { fprintf(stderr, "%s\n", why); return 1; }
    for (int i = 2; i < argc; i++) {
        FILE *f = fopen(argv[i], "rb");
        if (!f) { fprintf(stderr, "%s could not be read\n", argv[i]); return 1; }
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *req = malloc((size_t)len + 1);
        size_t got = fread(req, 1, (size_t)len, f);
        fclose(f);
        char *prompt = NULL;
        size_t plen = 0;
        printf("{\"file\": ");
        json_str(argv[i], strlen(argv[i]));
        const char *times = getenv("AG_CHAT_TIMES");
        if (times && atoi(times) > 0) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            for (int k = 0; k < atoi(times); k++) {
                char *pk = NULL;
                size_t pn = 0;
                if (ag_chat_render(c, req, got, &pk, &pn, why, sizeof(why)) == 0) free(pk);
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            fprintf(stderr, "%s: %.3f ms a render\n", argv[i], ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / atoi(times));
        }
        if (ag_chat_render(c, req, got, &prompt, &plen, why, sizeof(why)) == 0) { printf(", \"prompt\": "); json_str(prompt, plen); }
        else { printf(", \"error\": "); json_str(why, strlen(why)); }
        printf("}\n");
        free(prompt);
        free(req);
    }
    ag_chat_free(c);
    ag_model_close(m);
    return 0;
}
