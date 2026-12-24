#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/video.h"
#include "aigearbox/vision.h"
extern size_t ag_ram_budget;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

static void step(void *ctx, int done, int of) {
    fprintf(stderr, "  step %d of %d at %.2f s\n", done, of, now_s() - *(double *)ctx);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ag_film <model.safetensors> <companions dir> <prompt> <out.mp4> [--width W] [--height H] [--frames N] [--fps F] "
                        "[--seed S] [--rgb out.raw] [--times N] [--picture file.png[@frame]]...\n");
        return 2;
    }
    double t_run = 0;
    ag_film_ask ask = {.frames = 241, .seed = 42, .step = step, .ctx = &t_run};
    const char *raw = NULL, *pictures[AG_FILM_PICTURES];
    int n_pictures = 0;
    int times = 1;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--width") && i + 1 < argc) ask.width = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--height") && i + 1 < argc) ask.height = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) ask.frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) ask.fps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) ask.seed = strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--rgb") && i + 1 < argc) raw = argv[++i];
        else if (!strcmp(argv[i], "--times") && i + 1 < argc) times = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ram") && i + 1 < argc) ag_ram_budget = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--picture") && i + 1 < argc && n_pictures < AG_FILM_PICTURES) pictures[n_pictures++] = argv[++i];
    }
    char why[1024];
    ag_film_picture pics[AG_FILM_PICTURES];
    for (int i = 0; i < n_pictures; i++) {
        char file[4096];
        snprintf(file, sizeof(file), "%s", pictures[i]);
        char *at = strrchr(file, '@');
        pics[i].frame = at ? atoi(at + 1) : 0;
        if (at) *at = 0;
        FILE *pf = fopen(file, "rb");
        if (!pf) { fprintf(stderr, "%s could not be read\n", file); return 1; }
        fseek(pf, 0, SEEK_END);
        const long pn = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        unsigned char *pb = pn > 0 ? malloc((size_t)pn) : NULL;
        if (!pb || fread(pb, 1, (size_t)pn, pf) != (size_t)pn) { fprintf(stderr, "%s could not be read\n", file); return 1; }
        fclose(pf);
        pics[i].rgb = ag_picture_rgb(pb, (size_t)pn, &pics[i].w, &pics[i].h, why, sizeof(why));
        free(pb);
        if (!pics[i].rgb) { fprintf(stderr, "%s\n", why); return 1; }
    }
    ask.pics = pics, ask.n_pics = n_pictures;
    double t0 = now_s();
    ag_filmer *v = ag_filmer_open(argv[1], argv[2], 0, why, sizeof(why));
    if (!v) { fprintf(stderr, "%s\n", why); return 1; }
    fprintf(stderr, "opened (%s, %.2f GB on the card) in %.2f s\n", ag_filmer_family(v), ag_filmer_card_bytes(v) / 1e9, now_s() - t0);
    ag_filmed out = {0};
    unsigned char *mp4 = NULL;
    size_t len = 0;
    for (int r = 0; r < times; r++) {
        ag_filmed_free(&out);
        free(mp4);
        t_run = now_s();
        mp4 = ag_film_mp4(v, argv[3], &ask, &len, raw ? &out : NULL, why, sizeof(why));
        if (!mp4) { fprintf(stderr, "%s\n", why); return 1; }
        if (!raw) { fprintf(stderr, "a clip of %d pictures made and written in %.2f s, %zu bytes\n", ask.frames, now_s() - t_run, len); continue; }
        fprintf(stderr, "a clip of %d pictures at %dx%d made and written in %.2f s: the prompt read in %.3f s, the steps in %.2f s, the "
                        "decoding (H.264 written beside it) in %.2f s, %zu bytes\n",
                out.frames, out.width, out.height, now_s() - t_run, out.ms[0] / 1e3, out.ms[1] / 1e3, out.ms[2] / 1e3, len);
    }
    if (raw) {
        FILE *f = fopen(raw, "wb");
        const size_t n = (size_t)out.frames * out.height * out.width * 3;
        if (!f || fwrite(out.rgb, 1, n, f) != n) { fprintf(stderr, "%s could not be written\n", raw); return 1; }
        fclose(f);
    }
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(mp4, 1, len, f) != len) { fprintf(stderr, "%s could not be written\n", argv[4]); return 1; }
    fclose(f);
    free(mp4);
    ag_filmed_free(&out);
    ag_filmer_close(v);
    return 0;
}
