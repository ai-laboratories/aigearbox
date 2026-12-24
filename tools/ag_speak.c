#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/speak.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: ag_speak <model.pth> <companions dir> <sounds> <out.wav> [--voice NAME] [--speed X] [--no-noise] [--dump DIR] [--times N]\n"); return 2; }
    ag_speak_ask ask = {0};
    int times = 1, text = 0;
    const char *mk_name = NULL, *mk_rec = NULL, *mk_words = NULL;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--voice") && i + 1 < argc) snprintf(ask.voice, sizeof(ask.voice), "%s", argv[++i]);
        else if (!strcmp(argv[i], "--speed") && i + 1 < argc) ask.speed = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-noise")) ask.no_noise = 1;
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) ask.dump = argv[++i];
        else if (!strcmp(argv[i], "--times") && i + 1 < argc) times = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--text")) text = 1;
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) ask.seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--language") && i + 1 < argc) snprintf(ask.language, sizeof(ask.language), "%s", argv[++i]);
        else if (!strcmp(argv[i], "--make-voice") && i + 3 < argc) mk_name = argv[i + 1], mk_rec = argv[i + 2], mk_words = argv[i + 3], i += 3;
    }
    char why[1024];
    double t0 = now_s();
    ag_speaker *s = ag_speaker_open(argv[1], argv[2], 0, why, sizeof(why));
    if (!s) { fprintf(stderr, "%s\n", why); return 1; }
    fprintf(stderr, "opened (%s, %.1f MB on the card) in %.2f s\n", ag_speaker_family(s), ag_speaker_card_bytes(s) / 1e6, now_s() - t0);
    if (mk_name) {
        size_t rn = 0, wn = 0;
        unsigned char *rec = NULL;
        char *words = NULL;
        for (int k = 0; k < 2; k++) {
            FILE *rf = fopen(k ? mk_words : mk_rec, "rb");
            if (!rf) { fprintf(stderr, "%s could not be read\n", k ? mk_words : mk_rec); return 1; }
            fseek(rf, 0, SEEK_END);
            const long sz = ftell(rf);
            fseek(rf, 0, SEEK_SET);
            char *b = malloc((size_t)sz + 1);
            if (fread(b, 1, (size_t)sz, rf) != (size_t)sz) { fprintf(stderr, "%s could not be read\n", k ? mk_words : mk_rec); return 1; }
            fclose(rf);
            b[sz] = 0;
            if (k) words = b, wn = (size_t)sz;
            else rec = (unsigned char *)b, rn = (size_t)sz;
        }
        while (wn && (words[wn - 1] == '\n' || words[wn - 1] == '\r')) words[--wn] = 0;
        int frames = 0;
        t0 = now_s();
        if (ag_speak_make_voice(s, rec, rn, mk_name, words, &frames, why, sizeof(why)) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        fprintf(stderr, "voice %s made: %d frames in %.3f s\n", mk_name, frames, now_s() - t0);
        free(rec), free(words);
    }
    ag_spoken out = {0};
    for (int r = 0; r < times; r++) {
        ag_spoken_free(&out);
        t0 = now_s();
        if ((text ? ag_speak_text(s, argv[3], &ask, &out, why, sizeof(why)) : ag_speak_sounds(s, argv[3], &ask, &out, why, sizeof(why))) != 0) { fprintf(stderr, "%s\n", why); return 1; }
        fprintf(stderr, "%.2f s of speech made in %.3f s\n", out.n / (double)out.rate, now_s() - t0);
    }
    size_t n = 0;
    unsigned char *wav = ag_spoken_wav(&out, &n);
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(wav, 1, n, f) != n) { fprintf(stderr, "%s could not be written\n", argv[4]); return 1; }
    fclose(f);
    free(wav);
    ag_spoken_free(&out);
    ag_speaker_close(s);
    return 0;
}
