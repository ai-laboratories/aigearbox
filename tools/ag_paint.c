#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/picture.h"
#include "aigearbox/vision.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: ag_paint <model.gguf> <companions dir> <prompt> <out.png> [--size WxH] [--steps N] [--seed S] [--dump DIR] [--times N] [--picture FILE]...\n"); return 2; }
    ag_paint_ask ask = {0};
    ag_paint_picture pics[AG_PAINT_PICTURES + 1];
    int times = 1;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--size") && i + 1 < argc) sscanf(argv[++i], "%dx%d", &ask.width, &ask.height);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) ask.steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) ask.seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) ask.dump = argv[++i];
        else if (!strcmp(argv[i], "--times") && i + 1 < argc) times = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--strength") && i + 1 < argc) ask.strength = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--picture") && i + 1 < argc && ask.n_pics <= AG_PAINT_PICTURES) {
            char bad[512];
            FILE *pf = fopen(argv[++i], "rb");
            static unsigned char raw[64 << 20];
            const size_t rn = pf ? fread(raw, 1, sizeof(raw), pf) : 0;
            if (pf) fclose(pf);
            ag_paint_picture *q = &pics[ask.n_pics];
            q->rgb = ag_picture_rgb(raw, rn, &q->w, &q->h, bad, sizeof(bad));
            if (!q->rgb) { fprintf(stderr, "%s: %s\n", argv[i], bad); return 1; }
            ask.n_pics++, ask.pics = pics;
        }
    }
    char why[1024];
    double t0 = now_s();
    ag_painter *p = ag_painter_open(argv[1], argv[2], 0, why, sizeof(why));
    if (!p) { fprintf(stderr, "%s\n", why); return 1; }
    fprintf(stderr, "opened (%s, %.1f MB on the card) in %.2f s\n", ag_painter_family(p), ag_painter_card_bytes(p) / 1e6, now_s() - t0);
    ag_painted out = {0};
    for (int r = 0; r < times; r++) {
        ag_painted_free(&out);
        t0 = now_s();
        if (ag_paint(p, argv[3], &ask, &out, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        fprintf(stderr, "a %dx%d picture made in %.3f s\n", out.width, out.height, now_s() - t0);
    }
    size_t n = 0;
    unsigned char *png = ag_painted_png(&out, &n, why, sizeof(why));
    if (!png) { fprintf(stderr, "%s\n", why); return 1; }
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(png, 1, n, f) != n) { fprintf(stderr, "%s could not be written\n", argv[4]); return 1; }
    fclose(f);
    free(png);
    ag_painted_free(&out);
    ag_painter_close(p);
    return 0;
}
