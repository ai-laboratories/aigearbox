#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/separate.h"
#include "aigearbox/sound.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void npy(const char *dir, const char *name, const float *x, int n) {
    char path[2048], head[128];
    snprintf(path, sizeof(path), "%s/%s.npy", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    int hl = snprintf(head, sizeof(head), "{'descr': '<f4', 'fortran_order': False, 'shape': (2, %d), }", n);
    while ((10 + hl + 1) % 64) head[hl++] = ' ';
    head[hl++] = '\n';
    const unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(hl & 255), (unsigned char)(hl >> 8)};
    fwrite(pre, 1, 10, f), fwrite(head, 1, (size_t)hl, f), fwrite(x, sizeof(float), 2 * (size_t)n, f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: ag_separate <htdemucs .th> <companions dir> <song.wav> <out dir> [--six] [--times N]\n"); return 2; }
    int six = 0, times = 2;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--six")) six = 1;
        else if (!strcmp(argv[i], "--times") && i + 1 < argc) times = atoi(argv[++i]);
    }
    char why[2048];
    FILE *f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "%s cannot be read\n", argv[3]); return 1; }
    fseek(f, 0, SEEK_END);
    const long bn = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *bytes = malloc((size_t)bn);
    if (fread(bytes, 1, (size_t)bn, f) != (size_t)bn) return 1;
    fclose(f);
    float *inter = NULL;
    int frames = 0;
    if (ag_sound_read_stereo(bytes, (size_t)bn, AG_SEPARATE_RATE, &inter, &frames, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
    float *song = malloc(sizeof(float) * 2 * (size_t)frames);
    for (int i = 0; i < frames; i++) song[i] = inter[2 * (size_t)i], song[frames + i] = inter[2 * (size_t)i + 1];
    double t0 = now();
    ag_separator *s = ag_separator_open(argv[1], argv[2], 0, why, sizeof(why));
    if (!s) { fprintf(stderr, "%s\n", why); return 1; }
    printf("opened in %.2f s (%.0f MB of the card), its parts: %s\n", now() - t0, (double)ag_separator_card_bytes(s) / 1e6, ag_separator_parts(s, six));
    float *out = NULL;
    int np = 0;
    for (int t = 0; t < times; t++) {
        free(out);
        t0 = now();
        if (ag_separate(s, six, song, frames, &out, &np, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        printf("run %d: %.2f s for %.1f s of song\n", t + 1, now() - t0, (double)frames / AG_SEPARATE_RATE);
    }
    const char *p = ag_separator_parts(s, six);
    for (int k = 0; k < np; k++) {
        char name[32];
        const size_t l = strcspn(p, " ");
        snprintf(name, sizeof(name), "%.*s", (int)l, p);
        npy(argv[4], name, out + (size_t)k * 2 * (size_t)frames, frames);
        p += l;
        while (*p == ' ') p++;
    }
    ag_separator_close(s);
    free(out), free(song), free(inter), free(bytes);
    return 0;
}
