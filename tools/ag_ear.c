#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/audio.h"
#include "aigearbox/decide.h"
#include "aigearbox/model.h"
#include "aigearbox/sound.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ag_ear <model.gguf> <mmproj.gguf> <sound> [--dump FILE]\n"); return 2; }
    const char *dump = argc > 5 && !strcmp(argv[4], "--dump") ? argv[5] : NULL;
    char why[1024];
    ag_audio_facts f;
    if (ag_audio_facts_of(argv[2], &f, why, sizeof(why)) != 0) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
    printf("sound tower: %d blocks of %d, %d heads, ff %d, %d mel bins, %d channels, out %d\n", f.n_layer, f.n_embd, f.n_head, f.n_ff, f.n_mel,
           f.n_ch, f.n_out);
    FILE *fp = fopen(argv[3], "rb");
    if (!fp) { fprintf(stderr, "ag_ear: %s could not be opened\n", argv[3]); return 1; }
    fseek(fp, 0, SEEK_END);
    const long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    unsigned char *bytes = malloc((size_t)n);
    if (fread(bytes, 1, (size_t)n, fp) != (size_t)n) { fprintf(stderr, "ag_ear: short read\n"); return 1; }
    fclose(fp);
    float *pcm = NULL;
    int n_samples = 0;
    if (ag_sound_read(bytes, (size_t)n, f.sample_rate, &pcm, &n_samples, why, sizeof(why)) != 0) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
    const int n_seg = ag_audio_segments(&f, n_samples);
    int total = 0;
    for (int s = 0; s < n_seg; s++) {
        const int len = n_samples - s * f.segment < f.segment ? n_samples - s * f.segment : f.segment;
        total += ag_audio_tokens(&f, len);
    }
    printf("sound: %d samples (%.2f s), %d segments, %d tokens\n", n_samples, (double)n_samples / f.sample_rate, n_seg, total);
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
    ag_place pl = {0};
    pl.card = 0, pl.placement = AG_PLACE_CARD_MEMORY, pl.n_ctx = 4096, pl.n_slots = 1, pl.n_threads = 4;
    {
        FILE *pf = fopen(argv[2], "rb");
        long long fsz = 0;
        if (pf) { fseeko(pf, 0, SEEK_END); fsz = (long long)ftello(pf); fclose(pf); }
        pl.card_reserve = (size_t)fsz + ag_audio_card_reserve(&f);
    }
    if (ag_decider_is(m)) {
        if (!ag_decider_open(m, 0, why, sizeof(why))) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
    } else if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
    ag_audio *a = ag_audio_open(argv[2], m, why, sizeof(why));
    if (!a) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
    printf("tower on the card: %.1f MB, its read's room kept %.1f MB\n", ag_audio_card_bytes(a) / 1e6, ag_audio_card_reserve(&f) / 1e6);
    if (getenv("AG_EAR_1010")) {
        const int frames = atoi(getenv("AG_EAR_1010"));
        int T = frames;
        if (f.kind == AG_AUDIO_LFM3A || f.kind == AG_AUDIO_CONFORMER) T = (((frames + 1) / 2 + 1) / 2 + 1) / 2;
        else for (int i = 0; i < 2; i++) T = (T - 1) / 2 + 1;
        float *mel = malloc(sizeof(float) * (size_t)f.n_mel * (size_t)frames), *e = malloc(sizeof(float) * (size_t)f.n_out * (size_t)T);
        for (int j = 0; j < f.n_mel; j++)
            for (int i = 0; i < frames; i++) mel[(size_t)j * frames + i] = (i % 2) ? 0.0f : 1.0f;
        if (ag_audio_encode(a, mel, frames, e, why, sizeof(why)) != 0) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
        double sum = 0;
        for (size_t i = 0; i < (size_t)f.n_out * T; i++) sum += e[i];
        const float *last = e + (size_t)(T - 1) * f.n_out;
        printf("1010 of %d frames: %d tokens, sum %.6f, token 0: %.4f %.4f %.4f ... %.4f %.4f %.4f, last token: %.4f %.4f %.4f\n", frames, T, sum,
               e[0], e[1], e[2], e[f.n_out - 3], e[f.n_out - 2], e[f.n_out - 1], last[0], last[1], last[2]);
        free(mel), free(e);
        ag_audio_close(a);
        ag_model_close(m);
        return 0;
    }
    float *out = malloc(sizeof(float) * (size_t)f.n_out * (size_t)(total > 0 ? total : 1));
    FILE *melf = getenv("AG_EAR_MEL") ? fopen(getenv("AG_EAR_MEL"), "wb") : NULL;
    for (int run = 0; run < 2; run++) {
        int at = 0;
        for (int s = 0; s < n_seg; s++) {
            const int len = n_samples - s * f.segment < f.segment ? n_samples - s * f.segment : f.segment;
            const int frames = ag_audio_frames(&f, len), T = ag_audio_tokens(&f, len);
            float *mel = malloc(sizeof(float) * (size_t)f.n_mel * (size_t)frames);
            double t0 = now_s();
            if (ag_audio_mel(a, pcm + (size_t)s * f.segment, len, mel, why, sizeof(why)) != 0) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
            const double t1 = now_s();
            if (ag_audio_encode(a, mel, frames, out + (size_t)at * f.n_out, why, sizeof(why)) != 0) { fprintf(stderr, "ag_ear: %s\n", why); return 1; }
            const double t2 = now_s();
            if (run == 1 && melf) fwrite(mel, sizeof(float), (size_t)f.n_mel * frames, melf);
            double sum = 0, asum = 0;
            const float *e = out + (size_t)at * f.n_out;
            for (size_t i = 0; i < (size_t)f.n_out * T; i++) sum += e[i], asum += fabs(e[i]);
            printf("segment %d: %d samples, %d frames, %d tokens; spectrum %.1f ms, tower %.1f ms; sum %.6f, mean |x| %.6f, token 0: %.5f %.5f %.5f %.5f\n",
                   s, len, frames, T, (t1 - t0) * 1e3, (t2 - t1) * 1e3, sum, asum / ((double)f.n_out * T), e[0], e[1], e[2], e[3]);
            free(mel);
            at += T;
        }
    }
    if (melf) fclose(melf);
    if (dump) {
        FILE *d = fopen(dump, "wb");
        if (d) { fwrite(out, sizeof(float), (size_t)f.n_out * total, d); fclose(d); printf("dumped %d x %d floats to %s\n", total, f.n_out, dump); }
    }
    ag_audio_close(a);
    ag_model_close(m);
    free(out), free(pcm), free(bytes);
    return 0;
}
