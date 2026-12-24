#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/hear.h"
#include "aigearbox/sound.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ag_hear <model> <recording> [language] [--translate]\n"); return 2; }
    char why[1024];
    FILE *f = fopen(argv[2], "rb");
    if (!f) { fprintf(stderr, "%s could not be opened\n", argv[2]); return 1; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "%s could not be read\n", argv[2]); return 1; }
    fclose(f);
    float *pcm = NULL;
    int ns = 0;
    if (ag_sound_read(b, (size_t)n, AG_HEAR_RATE, &pcm, &ns, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    ag_hear_ask ask = {0};
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--translate")) ask.translate = 1;
        else snprintf(ask.language, sizeof(ask.language), "%s", argv[i]);
    }
    double t0 = now_s();
    ag_hearer *h = ag_hearer_open(argv[1], 0, why, sizeof(why));
    if (!h) { fprintf(stderr, "%s\n", why); return 1; }
    fprintf(stderr, "opened (%s, %.1f MB on the card) in %.2f s\n", ag_hearer_family(h), ag_hearer_card_bytes(h) / 1e6, now_s() - t0);
    ag_heard out;
    const int runs = getenv("AG_HEAR_RUNS") && atoi(getenv("AG_HEAR_RUNS")) > 0 ? atoi(getenv("AG_HEAR_RUNS")) : 1;
    for (int r = 0; r < runs; r++) {
        if (r) ag_heard_free(&out);
        t0 = now_s();
        if (ag_hear(h, pcm, ns, &ask, &out, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        fprintf(stderr, "%d samples (%.1f s) heard in %.3f s\n", ns, ns / (double)AG_HEAR_RATE, now_s() - t0);
    }
    size_t jn = 0;
    char *js = ag_heard_json(&out, &jn);
    printf("%s\n", js);
    free(js);
    ag_heard_free(&out);
    ag_hearer_close(h);
    free(pcm), free(b);
    return 0;
}
