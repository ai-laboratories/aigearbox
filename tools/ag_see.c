#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aigearbox/decide.h"
#include "aigearbox/model.h"
#include "aigearbox/vision.h"

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ag_see <model.gguf> <mmproj.gguf> <picture> [--dump FILE]\n"); return 2; }
    const char *dump = argc > 5 && !strcmp(argv[4], "--dump") ? argv[5] : NULL;
    char why[1024];
    ag_vision_facts f;
    if (ag_vision_facts_of(argv[2], &f, why, sizeof(why)) != 0) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
    printf("tower: %d blocks of %d, %d heads, patches of %d, positions %dx%d, out %d\n", f.n_layer, f.n_embd, f.n_head, f.patch_size,
           f.n_pos_grid, f.n_pos_grid, f.n_out);
    FILE *fp = fopen(argv[3], "rb");
    if (!fp) { fprintf(stderr, "ag_see: %s could not be opened\n", argv[3]); return 1; }
    fseek(fp, 0, SEEK_END);
    const long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    unsigned char *bytes = malloc((size_t)n);
    if (fread(bytes, 1, (size_t)n, fp) != (size_t)n) { fprintf(stderr, "ag_see: short read\n"); return 1; }
    fclose(fp);
    ag_picture p;
    double t0 = now_s();
    if (ag_picture_read(&f, bytes, (size_t)n, &p, why, sizeof(why)) != 0) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
    const int pass = getenv("AG_SEE_PASS") ? atoi(getenv("AG_SEE_PASS")) : -1;
    ag_picture *use = pass >= 0 && pass < p.n_subs ? &p.subs[pass] : &p;
    if (getenv("AG_SEE_FILL")) {
        const float fill = (float)atof(getenv("AG_SEE_FILL"));
        for (size_t i = 0; i < (size_t)use->width * use->height * 3; i++) use->pixels[i] = fill;
    }
    if (getenv("AG_SEE_PIXELS")) {
        FILE *px = fopen(getenv("AG_SEE_PIXELS"), "wb");
        if (px) { fwrite(p.pixels, sizeof(float), (size_t)p.width * p.height * 3, px); fclose(px); }
    }
    for (int k = 0; k < p.n_subs; k++) {
        const ag_picture *sp = &p.subs[k];
        printf("pass %d: %dx%d, %d tokens\n", k, sp->width, sp->height, ag_picture_tokens(sp));
        if (getenv("AG_SEE_PIXELS")) {
            char nm[600];
            snprintf(nm, sizeof(nm), "%s.%d", getenv("AG_SEE_PIXELS"), k);
            FILE *px = fopen(nm, "wb");
            if (px) { fwrite(sp->pixels, sizeof(float), (size_t)sp->width * sp->height * 3, px); fclose(px); }
        }
    }
    printf("picture: sized %dx%d, %d tokens (%dx%d), positions %d, read in %.3f s, hash %016llx\n", p.width, p.height, ag_picture_tokens(&p),
           p.nx, p.ny, ag_picture_positions(&p), now_s() - t0, (unsigned long long)p.hash);
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
    ag_place pl = {0};
    pl.card = 0, pl.placement = AG_PLACE_CARD_MEMORY, pl.n_ctx = 4096, pl.n_slots = 1, pl.n_threads = 4;
    {
        FILE *pf = fopen(argv[2], "rb");
        long long fsz = 0;
        if (pf) { fseeko(pf, 0, SEEK_END); fsz = (long long)ftello(pf); fclose(pf); }
        pl.card_reserve = ag_vision_card_reserve(&f, fsz);
    }
    if (ag_decider_is(m)) {
        if (!ag_decider_open(m, 0, why, sizeof(why))) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
    } else if (ag_model_place(m, &pl, why, sizeof(why)) != 0) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
    ag_vision *v = ag_vision_open(argv[2], m, why, sizeof(why));
    if (!v) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
    printf("tower on the card: %.1f MB\n", ag_vision_card_bytes(v) / 1e6);
    const int T = ag_picture_tokens(use);
    float *out = malloc(sizeof(float) * (size_t)f.n_out * T);
    for (int run = 0; run < 2; run++) {
        t0 = now_s();
        if (ag_vision_encode(v, use, out, why, sizeof(why)) != 0) { fprintf(stderr, "ag_see: %s\n", why); return 1; }
        double sum = 0, asum = 0;
        for (size_t i = 0; i < (size_t)f.n_out * T; i++) sum += out[i], asum += fabs(out[i]);
        printf("encoded in %.3f s: sum %.6f, mean |x| %.6f, token 0: %.5f %.5f %.5f %.5f, last token: %.5f %.5f\n", now_s() - t0, sum,
               asum / ((double)f.n_out * T), out[0], out[1], out[2], out[3], out[(size_t)f.n_out * (T - 1)], out[(size_t)f.n_out * (T - 1) + 1]);
    }
    if (dump) {
        FILE *d = fopen(dump, "wb");
        if (d) { fwrite(out, sizeof(float), (size_t)f.n_out * T, d); fclose(d); printf("dumped %d x %d floats to %s\n", T, f.n_out, dump); }
    }
    ag_vision_close(v);
    ag_model_close(m);
    ag_picture_free(&p);
    free(out);
    free(bytes);
    return 0;
}
