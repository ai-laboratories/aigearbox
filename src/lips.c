#define _GNU_SOURCE
#include "aigearbox/lips.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aigearbox/sound.h"
#include "lips_torch.h"
#include "torch_module.h"

#define FPS 25
#define HELD ((size_t)4 << 30)

const char *ag_lips_family_of(const char *path) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return NULL;
    char b[512];
    const size_t n = fread(b, 1, sizeof(b), f);
    fclose(f);
    if (n < 5 || b[0] != 'P' || b[1] != 'K') return NULL;
    if (memmem(b, n, "latentsync_unet/", 16)) return memmem(b, n, "state_dictq\001}", 13) ? "latentsync-512" : "latentsync";
    return memmem(b, n, "unet-25000/", 11) && memmem(b, n, "conv_in.weight", 14) ? "musetalk" : NULL;
}

const char *const *ag_lips_companions(const char *family) {
    static const char *const BOTH[] = {"ByteDance/LatentSync-1.5/whisper/tiny.pt", "stabilityai/sd-vae-ft-mse/diffusion_pytorch_model.safetensors", NULL};
    return family && (!strncmp(family, "latentsync", 10) || !strcmp(family, "musetalk")) ? BOTH : NULL;
}

struct ag_lips {
    agt_lips *l;
    agt_lips_close_fn close;
    agt_lips_paint_fn paint;
    size_t card_bytes;
    int steps;
};

ag_lips *ag_lips_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    const char *family = ag_lips_family_of(path);
    if (!family) { snprintf(why, why_len, "%s is not a lip sync model AIGearbox reads", path); return NULL; }
    char home[1024], vae[4400], ear[4400], programs[1200], faces[1200];
    agt_lips_open_fn open = (agt_lips_open_fn)ag_torch_symbol("agt_lips_open", home, sizeof(home), why, why_len);
    if (!open) return NULL;
    snprintf(vae, sizeof(vae), "%s/diffusion_pytorch_model.safetensors", companions ? companions : ".");
    snprintf(ear, sizeof(ear), "%s/tiny.pt", companions ? companions : ".");
    if (access(vae, R_OK) != 0 || access(ear, R_OK) != 0) { snprintf(why, why_len, "%s needs %s beside it, which is not here: install it again", family, access(vae, R_OK) ? vae : ear); return NULL; }
    snprintf(programs, sizeof(programs), "%s/pytorch/%s", home, family);
    snprintf(faces, sizeof(faces), "%s/pytorch/faces", home);
    ag_torch_ram_ask();
    agt_lips *m = open(family, path, vae, ear, programs, faces, card, why, why_len);
    ag_torch_ram_took();
    if (!m) return NULL;
    ag_lips *l = calloc(1, sizeof(*l));
    if (!l) return NULL;
    l->l = m, l->steps = !strcmp(family, "latentsync-512") ? AG_LIPS_STEPS_512 : AG_LIPS_STEPS;
    l->close = (agt_lips_close_fn)ag_torch_symbol("agt_lips_close", NULL, 0, why, why_len);
    l->paint = (agt_lips_paint_fn)ag_torch_symbol("agt_lips_paint", NULL, 0, why, why_len);
    agt_lips_card_bytes_fn cb = (agt_lips_card_bytes_fn)ag_torch_symbol("agt_lips_card_bytes", NULL, 0, why, why_len);
    l->card_bytes = cb ? cb(m) : 0;
    if (!l->close || !l->paint) { free(l); return NULL; }
    return l;
}

void ag_lips_close(ag_lips *l) {
    if (!l) return;
    l->close(l->l);
    free(l);
}

size_t ag_lips_card_bytes(const ag_lips *l) { return l ? l->card_bytes : 0; }

static unsigned char *pictures(const unsigned char *film, size_t len, int *n, int *w, int *h, char *why, size_t why_len) {
    char most[32], err[600] = "";
    snprintf(most, sizeof(most), "%d", AG_LIPS_SECONDS);
    const char *const args[] = {"-map", "0:v:0", "-t", most, "-vf", "fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-f", "image2pipe", "-c:v", "ppm", "-", NULL};
    unsigned char *b = NULL;
    size_t bn = 0;
    const int rc = ag_ffmpeg_run(film, len, args, &b, &bn, err, sizeof(err), why, why_len);
    if (rc != 0 || !b) {
        snprintf(why, why_len, rc == 1 ? "reading a film needs ffmpeg, which is not on this machine" : "the film could not be read: %.300s", err);
        free(b);
        return NULL;
    }
    size_t at = 0, to = 0;
    for (*n = 0; at < bn; (*n)++) {
        int pw = 0, ph = 0, used = 0;
        char head[64];
        const size_t hn = bn - at < sizeof(head) - 1 ? bn - at : sizeof(head) - 1;
        memcpy(head, b + at, hn), head[hn] = 0;
        if (sscanf(head, "P6 %d %d 255%n", &pw, &ph, &used) != 2 || used <= 0 || pw < 64 || ph < 64) break;
        const size_t one = (size_t)pw * (size_t)ph * 3;
        if (*n && (pw != *w || ph != *h)) break;
        *w = pw, *h = ph, at += (size_t)used + 1;
        if (at + one > bn) break;
        memmove(b + to, b + at, one), at += one, to += one;
    }
    if (*n < 1) { snprintf(why, why_len, "the film holds no pictures"); free(b); return NULL; }
    if (to > HELD) { snprintf(why, why_len, "the shot is too long for lip sync at %dx%d: give it one shot at a time", *w, *h); free(b); return NULL; }
    return b;
}

unsigned char *ag_lips_film(ag_lips *l, const ag_lips_ask *ask, size_t *len, char *why, size_t why_len) {
    *len = 0;
    int n = 0, w = 0, h = 0, nv = 0;
    float *voice = NULL;
    unsigned char *rgb = pictures(ask->film, ask->film_len, &n, &w, &h, why, why_len), *out = NULL;
    if (!rgb) return NULL;
    if (ag_sound_read(ask->voice, ask->voice_len, 16000, &voice, &nv, why, why_len) != 0) { free(rgb); return NULL; }
    if (nv < 1600) { snprintf(why, why_len, "the line is too short: a tenth of a second at the least"); free(rgb), free(voice); return NULL; }
    const int rc = l->paint(l->l, rgb, n, w, h, voice, nv, ask->steps > 0 ? ask->steps : l->steps, ask->seed ? ask->seed : 1247, ask->face, ask->test, ask->step, ask->ctx, why, why_len);
    free(voice);
    char tmp[] = "/tmp/aigearbox-line-XXXXXX";
    const int fd = rc == 0 ? mkstemp(tmp) : -1;
    if (rc == 0 && (fd < 0 || write(fd, ask->voice, ask->voice_len) != (ssize_t)ask->voice_len)) snprintf(why, why_len, "the line could not be written beside the film");
    else if (rc == 0) {
        char size[32], err[600] = "", secs[32];
        snprintf(size, sizeof(size), "%dx%d", w, h), snprintf(secs, sizeof(secs), "%.3f", (double)n / FPS);
        const char *const in[] = {"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", "25", NULL};
        const char *const args[] = {"-i", tmp, "-map", "0:v:0", "-map", "1:a:0", "-af", "apad", "-t", secs, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", "-preset", "veryfast",
                                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", NULL};
        if (ag_ffmpeg_run_ex(rgb, (size_t)n * (size_t)w * (size_t)h * 3, in, args, "mp4", &out, len, err, sizeof(err), why, why_len) != 0) {
            snprintf(why, why_len, "the film could not be written: %.300s", err);
            free(out), out = NULL, *len = 0;
        }
    }
    if (fd >= 0) close(fd), unlink(tmp);
    free(rgb);
    return out;
}
