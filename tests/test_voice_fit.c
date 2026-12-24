#include <stdio.h>
#include <stdlib.h>

#include "aigearbox/sound.h"
#include "aigearbox/speak.h"

static unsigned char *read_all(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)sz);
    *n = b && fread(b, 1, (size_t)sz, f) == (size_t)sz ? (size_t)sz : 0;
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_voice_fit <omnivoice.gguf> <recording> [cut.wav]\n"); return 2; }
    size_t n = 0;
    unsigned char *rec = read_all(argv[2], &n);
    if (!rec || !n) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    char why[512] = "";
    double until = 0, all = 0;
    if (ag_speak_fit_voice(argv[1], rec, n, &until, &all, why, sizeof(why)) != 0) { printf("FAIL fit: %s\n", why); return 1; }
    printf("recording %.2f s, cut at %.2f s%s\n", all, until, until < all - 0.005 ? "" : " (it fits whole)");
    float *pcm = NULL;
    int ns = 0;
    if (ag_sound_read(rec, n, 24000, &pcm, &ns, why, sizeof(why)) != 0) { printf("FAIL read: %s\n", why); return 1; }
    int keep = (int)(until * 24000 + 0.5);
    if (keep > ns) keep = ns;
    unsigned char *wav = NULL;
    size_t wn = 0;
    const char *ct = NULL;
    if (ag_sound_write(pcm, keep, 24000, "wav", &wav, &wn, &ct, why, sizeof(why)) != 0) { printf("FAIL write: %s\n", why); return 1; }
    if (argc > 3) {
        FILE *o = fopen(argv[3], "wb");
        if (o) fwrite(wav, 1, wn, o), fclose(o);
    }
    double until2 = 0, all2 = 0;
    if (ag_speak_fit_voice(argv[1], wav, wn, &until2, &all2, why, sizeof(why)) != 0) { printf("FAIL fit of the cut: %s\n", why); return 1; }
    const int whole = until2 >= all2 - 0.005;
    printf("%s the cut, fitted again, is whole (%.2f s of %.2f s)\n", whole ? "PASS" : "FAIL", until2, all2);
    free(pcm), free(wav), free(rec);
    return whole ? 0 : 1;
}
