#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/lips.h"
extern size_t ag_ram_budget;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static unsigned char *whole(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "%s cannot be read\n", path); exit(1); }
    fseek(f, 0, SEEK_END), *n = (size_t)ftell(f), fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n);
    if (!b || fread(b, 1, *n, f) != *n) exit(1);
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: ag_lips <latentsync_unet.pt> <companions dir> <shot.mp4> <line.wav> <out.mp4> [--steps N] [--times N]\n"); return 2; }
    int times = 1;
    ag_lips_ask a = {0};
    for (int i = 6; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--steps")) a.steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--face")) a.face = !strcmp(argv[i + 1], "left") ? AG_LIPS_LEFT : AG_LIPS_RIGHT;
        else if (!strcmp(argv[i], "--times")) times = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ram")) ag_ram_budget = strtoull(argv[i + 1], NULL, 10);
    }
    char why[2048] = "";
    a.film = whole(argv[3], &a.film_len), a.voice = whole(argv[4], &a.voice_len);
    double t0 = now();
    ag_lips *l = ag_lips_open(argv[1], argv[2], 0, why, sizeof(why));
    if (!l) { fprintf(stderr, "%s\n", why); return 1; }
    printf("opened in %.2f s (%.0f MB of the card)\n", now() - t0, (double)ag_lips_card_bytes(l) / 1e6);
    unsigned char *mp4 = NULL;
    size_t n = 0;
    for (int t = 0; t < times; t++) {
        free(mp4), t0 = now();
        if (!(mp4 = ag_lips_film(l, &a, &n, why, sizeof(why)))) { fprintf(stderr, "%s\n", why); return 1; }
        printf("painted in %.2f s, %zu bytes\n", now() - t0, n);
    }
    FILE *f = fopen(argv[5], "wb");
    if (!f || fwrite(mp4, 1, n, f) != n) return 1;
    fclose(f);
    ag_lips_close(l);
    return 0;
}
