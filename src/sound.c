#define _GNU_SOURCE
#include "aigearbox/sound.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static uint32_t u32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t u16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }

static int wav_read_ch(const unsigned char *b, size_t n, int rate, int two, float **pcm, int *n_out, char *why, size_t why_len);
static int wav_read(const unsigned char *b, size_t n, int rate, float **pcm, int *n_out, char *why, size_t why_len) {
    return wav_read_ch(b, n, rate, 0, pcm, n_out, why, why_len);
}
static int wav_read_ch(const unsigned char *b, size_t n, int rate, int two, float **pcm, int *n_out, char *why, size_t why_len) {
    if (n < 12 || memcmp(b, "RIFF", 4) || memcmp(b + 8, "WAVE", 4)) return 0;
    int fmt = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    const unsigned char *data = NULL;
    size_t data_n = 0;
    for (size_t at = 12; at + 8 <= n;) {
        const uint32_t sz = u32(b + at + 4);
        const unsigned char *body = b + at + 8;
        const size_t have = n - at - 8 < sz ? n - at - 8 : sz;
        if (!memcmp(b + at, "fmt ", 4) && have >= 16) {
            fmt = u16(body), ch = u16(body + 2), sr = u32(body + 4), bits = u16(body + 14);
            if (fmt == 0xFFFE && have >= 26) fmt = u16(body + 24);
        } else if (!memcmp(b + at, "data", 4)) {
            data = body, data_n = have;
            break;
        }
        at += 8 + (size_t)sz + (sz & 1);
    }
    if (!data || ch < 1 || (int)sr != rate) return 0;
    if (!((fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && bits == 32))) return 0;
    const size_t frame = (size_t)ch * (size_t)(bits / 8), frames = data_n / frame;
    if (frames > (size_t)INT32_MAX) { say(why, why_len, "the recording is too long"); return -1; }
    float *out = malloc(sizeof(float) * (frames ? frames : 1) * (two ? 2 : 1));
    if (!out) { say(why, why_len, "no memory for the recording"); return -1; }
    for (size_t i = 0; i < frames; i++) {
        float sum = 0;
        for (int c = 0; c < ch; c++) {
            const unsigned char *s = data + i * frame + (size_t)c * (size_t)(bits / 8);
            float x;
            if (fmt == 3) { uint32_t u = u32(s); memcpy(&x, &u, 4); }
            else if (bits == 8) x = ((int)s[0] - 128) * (1.0f / 128.0f);
            else if (bits == 16) x = (int16_t)u16(s) * (1.0f / 32768.0f);
            else if (bits == 24) x = (float)((int32_t)((uint32_t)s[0] << 8 | (uint32_t)s[1] << 16 | (uint32_t)s[2] << 24) >> 8) * (1.0f / 8388608.0f);
            else x = (float)(int32_t)u32(s) * (1.0f / 2147483648.0f);
            if (two && ch == 2) out[i * 2 + (size_t)c] = x;
            sum += x;
        }
        if (!two) out[i] = ch == 1 ? sum : sum / (float)ch;
        else if (ch != 2) out[i * 2] = out[i * 2 + 1] = ch == 1 ? sum : sum / (float)ch;
    }
    *pcm = out, *n_out = (int)frames;
    return 1;
}

int ag_sound_is_audio(const unsigned char *b, size_t n) {
    if (n < 12) return 0;
    const int wav = memcmp(b, "RIFF", 4) == 0 && memcmp(b + 8, "WAVE", 4) == 0;
    const int mp3 = memcmp(b, "ID3", 3) == 0 || (b[0] == 0xFF && (b[1] & 0xE0) == 0xE0);
    const int flac = memcmp(b, "fLaC", 4) == 0;
    return wav || mp3 || flac;
}

int ag_ffmpeg_run(const unsigned char *b, size_t n, const char *const *args, unsigned char **out, size_t *out_len, char *err, size_t err_len,
                  char *why, size_t why_len) {
    return ag_ffmpeg_run_ex(b, n, NULL, args, NULL, out, out_len, err, err_len, why, why_len);
}

int ag_ffmpeg_run_ex(const unsigned char *b, size_t n, const char *const *in_args, const char *const *args, const char *out_ext,
                     unsigned char **out, size_t *out_len, char *err, size_t err_len, char *why, size_t why_len) {
    *out = NULL, *out_len = 0;
    if (err_len) err[0] = 0;
    const char *dir = getenv("TMPDIR");
    char path[512];
    snprintf(path, sizeof(path), "%s/aigearbox-ffmpeg-XXXXXX", dir && *dir ? dir : "/tmp");
    const int fd = mkstemp(path);
    if (fd < 0) { say(why, why_len, "the input could not be put aside for ffmpeg: %s", strerror(errno)); return -1; }
    for (size_t at = 0; at < n;) {
        const ssize_t w = write(fd, b + at, n - at);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) { say(why, why_len, "the input could not be put aside for ffmpeg: %s", strerror(errno)); close(fd); unlink(path); return -1; }
        at += (size_t)w;
    }
    close(fd);
    char opath[600] = "";
    if (out_ext) {
        snprintf(opath, sizeof(opath), "%s.%s", path, out_ext);
    }
    const char *argv[64] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"};
    int c = 5;
    for (int i = 0; in_args && in_args[i] && c < 40; i++) argv[c++] = in_args[i];
    argv[c++] = "-i", argv[c++] = path;
    for (int i = 0; args[i] && c < 60; i++) argv[c++] = args[i];
    if (out_ext) argv[c++] = "-y", argv[c++] = opath;
    argv[c] = NULL;
    int out_p[2], err_p[2];
    if (pipe(out_p) != 0 || pipe(err_p) != 0) { say(why, why_len, "no pipe to ffmpeg"); unlink(path); return -1; }
    const pid_t pid = fork();
    if (pid < 0) { say(why, why_len, "ffmpeg could not be started"); unlink(path); return -1; }
    if (pid == 0) {
        dup2(out_p[1], 1), dup2(err_p[1], 2);
        close(out_p[0]), close(out_p[1]), close(err_p[0]), close(err_p[1]);
        const int nul = open("/dev/null", O_RDONLY);
        if (nul >= 0) dup2(nul, 0);
        execvp("ffmpeg", (char *const *)argv);
        _exit(127);
    }
    close(out_p[1]), close(err_p[1]);
    size_t cap = 1 << 20, len = 0, elen = 0;
    unsigned char *raw = malloc(cap);
    struct pollfd pf[2] = {{out_p[0], POLLIN, 0}, {err_p[0], POLLIN, 0}};
    int open_fds = 2;
    while (open_fds > 0 && raw) {
        if (poll(pf, 2, -1) < 0) { if (errno == EINTR) continue; break; }
        for (int k = 0; k < 2; k++) {
            if (pf[k].fd < 0 || !(pf[k].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            ssize_t r;
            if (k == 0) {
                if (len == cap) { unsigned char *g = realloc(raw, cap * 2); if (!g) { free(raw); raw = NULL; break; } raw = g, cap *= 2; }
                r = read(pf[0].fd, raw + len, cap - len);
                if (r > 0) len += (size_t)r;
            } else {
                char tmp[512];
                r = read(pf[1].fd, tmp, sizeof(tmp));
                if (r > 0 && err_len && elen + 1 < err_len) {
                    const size_t take = (size_t)r < err_len - 1 - elen ? (size_t)r : err_len - 1 - elen;
                    memcpy(err + elen, tmp, take), elen += take, err[elen] = 0;
                }
            }
            if (r == 0 || (r < 0 && errno != EINTR && errno != EAGAIN)) { close(pf[k].fd); pf[k].fd = -1; open_fds--; }
        }
    }
    for (int k = 0; k < 2; k++) if (pf[k].fd >= 0) close(pf[k].fd);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    unlink(path);
    if (!raw) { if (out_ext) unlink(opath); say(why, why_len, "no memory for ffmpeg's output"); return -1; }
    if (WIFEXITED(st) && WEXITSTATUS(st) == 127) { free(raw); if (out_ext) unlink(opath); return 1; }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        free(raw);
        if (out_ext) unlink(opath);
        for (size_t i = elen; i > 0 && (err[i - 1] == '\n' || err[i - 1] == '\r'); i--) err[i - 1] = 0;
        return -1;
    }
    if (out_ext) {
        free(raw);
        raw = NULL, len = 0;
        FILE *f = fopen(opath, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            const long l = ftell(f);
            fseek(f, 0, SEEK_SET);
            raw = l > 0 ? malloc((size_t)l) : NULL;
            if (raw && fread(raw, 1, (size_t)l, f) == (size_t)l) len = (size_t)l;
            else free(raw), raw = NULL;
            fclose(f);
        }
        unlink(opath);
        if (!raw) { say(why, why_len, "ffmpeg's output could not be read back"); return -1; }
    }
    *out = raw, *out_len = len;
    return 0;
}

struct ag_ffmpeg_stream {
    pid_t pid;
    int in_fd, err_fd;
    char opath[600];
};

ag_ffmpeg_stream *ag_ffmpeg_open(const char *const *in_args, const char *const *args, const char *out_ext, int *missing, char *why,
                                 size_t why_len) {
    if (missing) *missing = 0;
    ag_ffmpeg_stream *f = calloc(1, sizeof(*f));
    if (!f) { say(why, why_len, "no memory for ffmpeg"); return NULL; }
    const char *dir = getenv("TMPDIR");
    char base[512];
    snprintf(base, sizeof(base), "%s/aigearbox-ffmpeg-XXXXXX", dir && *dir ? dir : "/tmp");
    const int fd = mkstemp(base);
    if (fd < 0) { free(f); say(why, why_len, "no file for ffmpeg's output: %s", strerror(errno)); return NULL; }
    close(fd);
    unlink(base);
    snprintf(f->opath, sizeof(f->opath), "%s.%s", base, out_ext);
    const char *argv[64] = {"ffmpeg", "-hide_banner", "-loglevel", "error"};
    int c = 4;
    for (int i = 0; in_args && in_args[i] && c < 40; i++) argv[c++] = in_args[i];
    argv[c++] = "-i", argv[c++] = "pipe:0";
    for (int i = 0; args[i] && c < 60; i++) argv[c++] = args[i];
    argv[c++] = "-y", argv[c++] = f->opath;
    argv[c] = NULL;
    int in_p[2], err_p[2];
    if (pipe(in_p) != 0 || pipe(err_p) != 0) { free(f); say(why, why_len, "no pipe to ffmpeg"); return NULL; }
    const pid_t pid = fork();
    if (pid < 0) { free(f); say(why, why_len, "ffmpeg could not be started"); return NULL; }
    if (pid == 0) {
        dup2(in_p[0], 0), dup2(err_p[1], 2);
        close(in_p[0]), close(in_p[1]), close(err_p[0]), close(err_p[1]);
        const int nul = open("/dev/null", O_WRONLY);
        if (nul >= 0) dup2(nul, 1);
        execvp("ffmpeg", (char *const *)argv);
        _exit(127);
    }
    close(in_p[0]), close(err_p[1]);
    f->pid = pid, f->in_fd = in_p[1], f->err_fd = err_p[0];
    signal(SIGPIPE, SIG_IGN);
    return f;
}

int ag_ffmpeg_write(ag_ffmpeg_stream *f, const void *b, size_t n) {
    const unsigned char *p = b;
    for (size_t at = 0; at < n;) {
        const ssize_t w = write(f->in_fd, p + at, n - at);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        at += (size_t)w;
    }
    return 0;
}

int ag_ffmpeg_close(ag_ffmpeg_stream *f, unsigned char **out, size_t *out_len, char *err, size_t err_len, char *why, size_t why_len) {
    *out = NULL, *out_len = 0;
    if (err_len) err[0] = 0;
    close(f->in_fd);
    size_t elen = 0;
    char tmp[512];
    for (;;) {
        const ssize_t r = read(f->err_fd, tmp, sizeof(tmp));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        if (err_len && elen + 1 < err_len) {
            const size_t take = (size_t)r < err_len - 1 - elen ? (size_t)r : err_len - 1 - elen;
            memcpy(err + elen, tmp, take), elen += take, err[elen] = 0;
        }
    }
    close(f->err_fd);
    int st = 0;
    while (waitpid(f->pid, &st, 0) < 0 && errno == EINTR) {}
    int rc = -1;
    if (WIFEXITED(st) && WEXITSTATUS(st) == 127) say(why, why_len, "ffmpeg is not on this machine");
    else if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        for (size_t i = elen; i > 0 && (err[i - 1] == '\n' || err[i - 1] == '\r'); i--) err[i - 1] = 0;
        say(why, why_len, "ffmpeg could not write it: %s", err_len ? err : "");
    } else {
        FILE *o = fopen(f->opath, "rb");
        if (o) {
            fseek(o, 0, SEEK_END);
            const long l = ftell(o);
            fseek(o, 0, SEEK_SET);
            unsigned char *b = l > 0 ? malloc((size_t)l) : NULL;
            if (b && fread(b, 1, (size_t)l, o) == (size_t)l) *out = b, *out_len = (size_t)l, rc = 0;
            else free(b);
            fclose(o);
        }
        if (rc != 0) say(why, why_len, "ffmpeg's output could not be read back");
    }
    unlink(f->opath);
    free(f);
    return rc;
}

static int ffmpeg_read(const unsigned char *b, size_t n, int rate, float **pcm, int *n_out, char *why, size_t why_len) {
    char ar[16], err[600];
    snprintf(ar, sizeof(ar), "%d", rate);
    const char *const args[] = {"-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", ar, "pipe:1", NULL};
    unsigned char *raw = NULL;
    size_t len = 0;
    why[0] = 0;
    const int rc = ag_ffmpeg_run(b, n, args, &raw, &len, err, sizeof(err), why, why_len);
    if (rc == 1) { say(why, why_len, "this recording is not a 16 kHz WAV, and reading it needs ffmpeg, which is not on this machine"); return -1; }
    if (rc < 0) {
        if (!why[0]) say(why, why_len, "the recording could not be read as sound%s%s", err[0] ? ": " : "", err);
        return -1;
    }
    const size_t frames = len / 2;
    if (frames > (size_t)INT32_MAX) { free(raw); say(why, why_len, "the recording is too long"); return -1; }
    float *out = malloc(sizeof(float) * (frames ? frames : 1));
    if (!out) { free(raw); say(why, why_len, "no memory for the recording"); return -1; }
    for (size_t i = 0; i < frames; i++) out[i] = (int16_t)u16(raw + 2 * i) * (1.0f / 32768.0f);
    free(raw);
    *pcm = out, *n_out = (int)frames;
    return 0;
}

static void s16_of(const float *pcm, int n, unsigned char *o) {
    for (int i = 0; i < n; i++) {
        float x = pcm[i];
        x = x > 1.0f ? 1.0f : x < -1.0f ? -1.0f : x;
        const int16_t q = (int16_t)lrintf(x * 32767.0f);
        o[2 * i] = (unsigned char)(q & 0xff), o[2 * i + 1] = (unsigned char)((uint16_t)q >> 8);
    }
}

static unsigned char *wav_of(const float *pcm, int n, int rate, size_t *len) {
    const size_t data = (size_t)n * 2, total = 44 + data;
    unsigned char *b = malloc(total);
    if (!b) return NULL;
    const uint32_t r = (uint32_t)rate, byte_rate = r * 2, riff = (uint32_t)(36 + data), dl = (uint32_t)data, fmt_len = 16;
    const uint16_t pcm1 = 1, ch = 1, align = 2, bits = 16;
    memcpy(b, "RIFF", 4), memcpy(b + 4, &riff, 4), memcpy(b + 8, "WAVEfmt ", 8), memcpy(b + 16, &fmt_len, 4), memcpy(b + 20, &pcm1, 2);
    memcpy(b + 22, &ch, 2), memcpy(b + 24, &r, 4), memcpy(b + 28, &byte_rate, 4), memcpy(b + 32, &align, 2), memcpy(b + 34, &bits, 2);
    memcpy(b + 36, "data", 4), memcpy(b + 40, &dl, 4);
    s16_of(pcm, n, b + 44);
    *len = total;
    return b;
}

int ag_sound_write(const float *pcm, int n, int rate, const char *format, unsigned char **out, size_t *out_len, const char **content_type,
                   char *why, size_t why_len) {
    *out = NULL, *out_len = 0;
    if (!format || !*format) format = "mp3";
    if (!strcmp(format, "pcm")) {
        *out = malloc((size_t)n * 2 + 1);
        if (!*out) { say(why, why_len, "no memory for the sound"); return -1; }
        s16_of(pcm, n, *out);
        *out_len = (size_t)n * 2, *content_type = "audio/pcm";
        return 0;
    }
    size_t wn = 0;
    unsigned char *wav = wav_of(pcm, n, rate, &wn);
    if (!wav) { say(why, why_len, "no memory for the sound"); return -1; }
    if (!strcmp(format, "wav")) { *out = wav, *out_len = wn, *content_type = "audio/wav"; return 0; }
    static const struct { const char *name, *ctype, *args[8]; } F[] = {
        {"mp3", "audio/mpeg", {"-f", "mp3", "-acodec", "libmp3lame", "-b:a", "128k", NULL}},
        {"opus", "audio/ogg", {"-f", "ogg", "-acodec", "libopus", "-b:a", "48k", NULL}},
        {"aac", "audio/aac", {"-f", "adts", "-acodec", "aac", "-b:a", "128k", NULL}},
        {"flac", "audio/flac", {"-f", "flac", "-acodec", "flac", NULL}},
    };
    for (size_t i = 0; i < sizeof(F) / sizeof(F[0]); i++) {
        if (strcmp(format, F[i].name)) continue;
        const char *args[12];
        int c = 0;
        for (int k = 0; F[i].args[k]; k++) args[c++] = F[i].args[k];
        args[c++] = "pipe:1", args[c] = NULL;
        char err[600];
        why[0] = 0;
        const int rc = ag_ffmpeg_run(wav, wn, args, out, out_len, err, sizeof(err), why, why_len);
        free(wav);
        if (rc == 1) { say(why, why_len, "%s is made by ffmpeg, which is not on this machine (wav and pcm are made without it)", format); return -1; }
        if (rc < 0) { if (!why[0]) say(why, why_len, "the sound could not be made %s%s%s", format, err[0] ? ": " : "", err); return -1; }
        *content_type = F[i].ctype;
        return 0;
    }
    free(wav);
    say(why, why_len, "response_format is mp3, opus, aac, flac, wav or pcm");
    return -1;
}

int ag_sound_read_stereo(const unsigned char *bytes, size_t n, int rate, float **pcm, int *frames, char *why, size_t why_len) {
    *pcm = NULL, *frames = 0;
    if (!bytes || !n) { say(why, why_len, "the recording is empty"); return -1; }
    const int w = wav_read_ch(bytes, n, rate, 1, pcm, frames, why, why_len);
    if (w < 0) return -1;
    if (w > 0) return 0;
    char ar[16], err[600];
    snprintf(ar, sizeof(ar), "%d", rate);
    const char *const args[] = {"-vn", "-acodec", "pcm_f32le", "-ar", ar, NULL};
    unsigned char *raw = NULL;
    size_t len = 0;
    why[0] = 0;
    const int rc = ag_ffmpeg_run_ex(bytes, n, NULL, args, "wav", &raw, &len, err, sizeof(err), why, why_len);
    if (rc == 1) { say(why, why_len, "this recording is not a WAV at %d Hz, and reading it needs ffmpeg, which is not on this machine", rate); return -1; }
    if (rc < 0) {
        if (!why[0]) say(why, why_len, "the recording could not be read as sound%s%s", err[0] ? ": " : "", err);
        return -1;
    }
    const int r = wav_read_ch(raw, len, rate, 1, pcm, frames, why, why_len);
    free(raw);
    if (r == 0) say(why, why_len, "the recording could not be read as sound");
    return r > 0 ? 0 : -1;
}

int ag_sound_read(const unsigned char *bytes, size_t n, int rate, float **pcm, int *n_samples, char *why, size_t why_len) {
    *pcm = NULL, *n_samples = 0;
    if (!bytes || !n) { say(why, why_len, "the recording is empty"); return -1; }
    const int w = wav_read(bytes, n, rate, pcm, n_samples, why, why_len);
    if (w < 0) return -1;
    if (w > 0) return 0;
    return ffmpeg_read(bytes, n, rate, pcm, n_samples, why, why_len);
}
