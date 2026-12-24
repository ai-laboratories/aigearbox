#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/music.h"
#include "aigearbox/sound.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: ag_compose <model.gguf> <companions dir> <caption> <lyrics or -> <out.wav> [--seconds N] [--seed S] [--dump DIR] [--times N]\n");
        return 2;
    }
    ag_compose_ask ask = {.seed = 42};
    ask.lyrics = strcmp(argv[4], "-") ? argv[4] : "";
    int times = 1;
    const char *audio = NULL;
    const char *style_path = NULL;
    ask.strength = 0.5f;
    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--seconds") && i + 1 < argc) ask.seconds = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) ask.seed = strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) ask.dump = argv[++i];
        else if (!strcmp(argv[i], "--times") && i + 1 < argc) times = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--audio") && i + 1 < argc) audio = argv[++i];
        else if (!strcmp(argv[i], "--style") && i + 1 < argc) style_path = argv[++i];
        else if (!strcmp(argv[i], "--rework")) ask.audio_mode = AG_COMPOSE_REWORK;
        else if (!strcmp(argv[i], "--strength") && i + 1 < argc) ask.strength = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--redo") && i + 2 < argc) ask.audio_mode = AG_COMPOSE_REDO, ask.from = (float)atof(argv[i + 1]), ask.to = (float)atof(argv[i + 2]), i += 2;
        else if (!strcmp(argv[i], "--add") && i + 1 < argc) ask.audio_mode = AG_COMPOSE_ADD, ask.parts = argv[++i];
        else if (!strcmp(argv[i], "--pull-out") && i + 1 < argc) ask.audio_mode = AG_COMPOSE_PULL_OUT, ask.parts = argv[++i];
    }
    char why[1024];
    float *piece = NULL;
    if (audio) {
        FILE *af = fopen(audio, "rb");
        if (!af) { fprintf(stderr, "%s could not be read\n", audio); return 1; }
        fseek(af, 0, SEEK_END);
        const long an = ftell(af);
        fseek(af, 0, SEEK_SET);
        unsigned char *b = malloc((size_t)an);
        const size_t got = fread(b, 1, (size_t)an, af);
        fclose(af);
        if (ag_sound_read_stereo(b, got, ag_compose_piece_rate(ag_compose_family_of(argv[1])), &piece, &ask.audio_frames, why, sizeof(why)) != 0) {
            fprintf(stderr, "%s\n", why);
            return 1;
        }
        free(b);
        ask.audio = piece;
        if (!ask.audio_mode) ask.audio_mode = AG_COMPOSE_CONTINUE;
    }
    if (style_path) {
        FILE *sf = fopen(style_path, "rb");
        if (!sf) { fprintf(stderr, "%s could not be read\n", style_path); return 1; }
        fseek(sf, 0, SEEK_END);
        const long sn = ftell(sf);
        fseek(sf, 0, SEEK_SET);
        unsigned char *b = malloc((size_t)sn);
        const size_t got = fread(b, 1, (size_t)sn, sf);
        fclose(sf);
        float *st = NULL;
        if (ag_sound_read_stereo(b, got, ag_compose_piece_rate(ag_compose_family_of(argv[1])), &st, &ask.style_frames, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        free(b);
        ask.style = st;
    }
    double t0 = now_s();
    ag_composer *c = ag_composer_open(argv[1], argv[2], 0, why, sizeof(why));
    if (!c) { fprintf(stderr, "%s\n", why); return 1; }
    fprintf(stderr, "opened (%s, %.1f MB on the card) in %.2f s\n", ag_composer_family(c), ag_composer_card_bytes(c) / 1e6, now_s() - t0);
    ag_composed out = {0};
    for (int r = 0; r < times; r++) {
        ag_composed_free(&out);
        t0 = now_s();
        if (ag_compose(c, argv[3], &ask, &out, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        fprintf(stderr, "a tune of %.2f s made in %.3f s\n", (double)out.n / out.rate, now_s() - t0);
    }
    size_t len;
    unsigned char *wav = ag_composed_wav(&out, &len);
    FILE *f = fopen(argv[5], "wb");
    if (!f || !wav || fwrite(wav, 1, len, f) != len) { fprintf(stderr, "%s could not be written\n", argv[5]); return 1; }
    fclose(f);
    free(wav);
    ag_composed_free(&out);
    ag_composer_close(c);
    free(piece);
    return 0;
}
