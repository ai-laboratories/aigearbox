#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "aigearbox/lips.h"
#include "aigearbox/separate.h"
#include "aigearbox/chat.h"
#include "aigearbox/sched.h"
#include "aigearbox/vision.h"
#include "aigearbox/audio.h"
#include "aigearbox/embed.h"
#include "aigearbox/hear.h"
#include "aigearbox/speak.h"
#include "aigearbox/talk.h"
#include "aigearbox/decide.h"
#include "aigearbox/clef.h"
#include "aigearbox/worker.h"
#include "card_ram.h"
#include "card_share.h"
#include "model_internal.h"

#define LINE_CAP 2048
#define BUF_CAP 65536

static int write_all(int fd, const void *p, size_t n) {
    const char *c = p;
    while (n) {
        ssize_t w = send(fd, c, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return -1;
        c += w;
        n -= (size_t)w;
    }
    return 0;
}

static int take_line(char *buf, size_t *len, char *out, size_t out_cap) {
    char *nl = memchr(buf, '\n', *len);
    if (!nl) return 0;
    size_t k = (size_t)(nl - buf), c = k < out_cap - 1 ? k : out_cap - 1;
    memcpy(out, buf, c);
    out[c] = 0;
    memmove(buf, nl + 1, *len - k - 1);
    *len -= k + 1;
    return 1;
}

static int read_line(int fd, char *buf, size_t *len, char *out, size_t out_cap) {
    for (;;) {
        if (take_line(buf, len, out, out_cap)) return 0;
        if (*len == BUF_CAP) return -1;
        ssize_t r = read(fd, buf + *len, BUF_CAP - *len);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        *len += (size_t)r;
    }
}

static int read_exact(int fd, char *buf, size_t *len, char *out, size_t n) {
    size_t first = *len < n ? *len : n, got = first;
    memcpy(out, buf, first);
    memmove(buf, buf + first, *len - first);
    *len -= first;
    while (got < n) {
        ssize_t r = read(fd, out + got, n - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static void say_line(int fd, const char *head, const char *text) {
    char msg[LINE_CAP];
    int k = snprintf(msg, sizeof(msg), "%s %s", head, text);
    if (k < 0) return;
    if ((size_t)k >= sizeof(msg) - 1) k = (int)sizeof(msg) - 2;
    for (int i = 0; i < k; i++) if (msg[i] == '\n') msg[i] = ' ';
    msg[k] = '\n';
    (void)write_all(fd, msg, (size_t)k + 1);
}

typedef struct {
    int fd;
    ag_sched *q;
    long *rid_of;
    int cap;
    long die_after, given;
    int held;
    ag_talk *talk;
    ag_session *s;
    struct talk_req { long rid; int32_t *ids; int n; ag_talk_ask ask; struct talk_req *next; } *talks;
    ag_clef *clef;
    struct joint_req { long rid; int32_t *ids, *order; int n, n_media; ag_media *media; struct joint_req *next; } *joints;
    ag_vision *vis;
    int down, busy;
} wctx_t;

static void w_on_id(int request, int32_t id, int done, void *ud) {
    wctx_t *w = ud;
    const long rid = request < w->cap ? w->rid_of[request] : 0;
    char line[128];
    const int k = done ? snprintf(line, sizeof(line), "end %ld %d %d%s\n", rid, id, ag_sched_cached(w->q, request),
                                  id == AG_END_FAILED ? " a picture of its prompt could not be read" : "")
                       : snprintf(line, sizeof(line), "word %ld %d\n", rid, id);
    if (done && getenv("AG_SAY_REUSE")) fprintf(stderr, "request %d ended: %s", request, line);
    if (write_all(w->fd, line, (size_t)k) != 0) _exit(0);
    if (!done && ++w->given == w->die_after) abort();
}

static void w_on_score(int request, const float *logits, int n, void *ud) {
    wctx_t *w = ud;
    const long rid = request < w->cap ? w->rid_of[request] : 0;
    char head[64];
    const int k = snprintf(head, sizeof(head), "vec %ld %d\n", rid, n);
    if (write_all(w->fd, head, (size_t)k) != 0 || write_all(w->fd, logits, sizeof(float) * (size_t)n) != 0) _exit(0);
}

static void w_map(wctx_t *w, int req, long rid) {
    if (req >= w->cap) {
        int c = w->cap ? w->cap : 64;
        while (c <= req) c *= 2;
        w->rid_of = realloc(w->rid_of, sizeof(long) * (size_t)c);
        memset(w->rid_of + w->cap, 0, sizeof(long) * (size_t)(c - w->cap));
        w->cap = c;
    }
    w->rid_of[req] = rid;
}

static int read_media(wctx_t *w, char *buf, size_t *len, int n_media, ag_media **out) {
    ag_media *media = n_media > 0 ? calloc((size_t)n_media, sizeof(ag_media)) : NULL;
    *out = media;
    for (int i = 0; i < n_media; i++) {
        int32_t hdr[10];
        uint64_t hash;
        if (read_exact(w->fd, buf, len, (char *)hdr, sizeof(hdr)) != 0 || read_exact(w->fd, buf, len, (char *)&hash, sizeof(hash)) != 0)
            return -1;
        if (hdr[8] == 1) {
            ag_sound_piece *snd = calloc(1, sizeof(*snd));
            snd->n = hdr[5], snd->hash = hash;
            snd->samples = malloc(sizeof(float) * (size_t)(snd->n > 0 ? snd->n : 1));
            if (!snd->samples || read_exact(w->fd, buf, len, (char *)snd->samples, sizeof(float) * (size_t)snd->n) != 0) return -1;
            media[i] = (ag_media){hdr[0], hdr[1], hdr[2], 0, NULL, snd};
            continue;
        }
        ag_picture *pic = calloc(1, sizeof(*pic));
        pic->nx = hdr[3], pic->ny = hdr[4], pic->width = hdr[5], pic->height = hdr[6], pic->plain = hdr[7], pic->parts = hdr[9], pic->hash = hash;
        const size_t nb = sizeof(float) * 3 * (size_t)pic->width * (size_t)pic->height * (size_t)(pic->parts > 1 ? pic->parts : 1);
        pic->pixels = malloc(nb);
        if (!pic->pixels || read_exact(w->fd, buf, len, (char *)pic->pixels, nb) != 0) return -1;
        media[i] = (ag_media){hdr[0], hdr[1], hdr[2], hdr[3], pic, NULL};
    }
    return 0;
}

static void media_free(ag_media *media, int n_media) {
    for (int i = 0; i < n_media; i++) {
        if (media[i].pic) { ag_picture_free(media[i].pic); free(media[i].pic); }
        if (media[i].snd) { ag_sound_piece_free(media[i].snd); free(media[i].snd); }
    }
    free(media);
}

static long long mono_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

typedef int (*warm_down_t)(ggml_backend_buffer_t const *, int, ggml_backend_buffer_t const *, const size_t *, const size_t *, int, size_t *,
                           size_t *, size_t *, char *, size_t);
#define WARM_PARTS_MOST 8192
typedef size_t (*warm_need_t)(void);
typedef int (*warm_up_t)(void *const *, const void *const *, const size_t *, int, char *, size_t);
static void *warm_call(const ag_model *m, const char *name) {
    ggml_backend_reg_t reg = m && m->card_dev ? ggml_backend_dev_backend_reg(m->card_dev) : NULL;
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : NULL;
}

static int warm_command(wctx_t *w, int down, size_t promised) {
    char line[700], why[512] = "";
    const long long t0 = mono_ms();
    int k = 0;
    const warm_down_t warm_down = (warm_down_t)warm_call(w->s->m, "ggml_backend_cuda_warm_down");
    const warm_need_t warm_need = (warm_need_t)warm_call(w->s->m, "ggml_backend_cuda_warm_need");
    const warm_up_t warm_up = (warm_up_t)warm_call(w->s->m, "ggml_backend_cuda_warm_up");
    if (!warm_down || !warm_need || !warm_up) {
        k = snprintf(line, sizeof(line), down ? "downfail its card's backend has no warm copy\n" : "upfail its card's backend has no warm copy\n");
    } else if (down) {
        size_t copied = 0, let_go = 0, kept = 0;
        if (ag_card_on_wsl()) snprintf(why, sizeof(why), "on WSL2 the card's free room is not known well enough to bring it back up");
        else if (w->busy > 0) snprintf(why, sizeof(why), "it has requests not yet ended");
        else {
            ggml_backend_buffer_t refill[1] = {w->s->m->card_weights};
            const int nr = w->s->m->n_refill > 0 && w->s->m->card_weights ? 1 : 0;
            size_t *po = malloc(sizeof(size_t) * WARM_PARTS_MOST), *pl = malloc(sizeof(size_t) * WARM_PARTS_MOST);
            ggml_backend_buffer_t *pb = malloc(sizeof(*pb) * WARM_PARTS_MOST);
            int np = po && pl && pb ? ag_session_warm_parts(w->s, po, pl, WARM_PARTS_MOST) : -1;
            if (np == 0) po[0] = 0, pl[0] = 0, np = 1;
            for (int i = 0; i < np; i++) pb[i] = w->s->state_buf;
            if (warm_down(refill, nr, pb, po, pl, np > 0 ? np : 0, &copied, &let_go, &kept, why, sizeof(why)) == 0) w->down = 1;
            free(po), free(pl), free(pb);
        }
        if (w->down) k = snprintf(line, sizeof(line), "down %zu %zu %zu %lld\n", copied, let_go, kept, mono_ms() - t0);
        else k = snprintf(line, sizeof(line), "downfail %s\n", why);
    } else if (!w->down) {
        k = snprintf(line, sizeof(line), "up 0\n");
    } else {
        ag_model *m = w->s->m;
        size_t card_free = 0, total = 0;
        ggml_backend_dev_memory(m->card_dev, &card_free, &total);
        const size_t need = warm_need(), keep = ag_card_room() + total / 20,
                     have = card_free > promised ? card_free - promised : 0;
        int rc = -1;
        if (have < need + keep)
            snprintf(why, sizeof(why), "its card has %.2f GiB free beside the others' work, its part needs %.2f GiB with %.2f GiB kept free",
                     have / 1073741824.0, need / 1073741824.0, keep / 1073741824.0);
        else {
            const int nf = m->n_refill;
            void **dst = malloc(sizeof(void *) * (size_t)(nf ? nf : 1));
            size_t *nb = malloc(sizeof(size_t) * (size_t)(nf ? nf : 1));
            if (!dst || !nb) snprintf(why, sizeof(why), "no memory for its weights' list"), rc = -2;
            else {
                for (int i = 0; i < nf; i++) dst[i] = m->refill_t[i]->data, nb[i] = ggml_nbytes(m->refill_t[i]);
                rc = warm_up(dst, m->refill_src, nb, nf, why, sizeof(why));
            }
            free(dst), free(nb);
        }
        if (rc == 0) {
            w->down = 0;
            w->s->g_ok = w->s->mtp_g_ok = 0;
            k = snprintf(line, sizeof(line), "up %lld\n", mono_ms() - t0);
        } else if (rc == -1) {
            k = snprintf(line, sizeof(line), "upshort %zu %s\n", have < need + keep ? need + keep - have : need, why);
        } else {
            k = snprintf(line, sizeof(line), "upfail %s\n", why);
            if (write_all(w->fd, line, (size_t)k) != 0) return -1;
            _exit(1);
        }
    }
    return write_all(w->fd, line, (size_t)(k < (int)sizeof(line) ? k : (int)sizeof(line) - 1)) == 0 ? 0 : -1;
}

static int w_commands(wctx_t *w, ag_sched *q, char *buf, size_t *len) {
    char line[LINE_CAP];
    while (take_line(buf, len, line, sizeof(line))) {
        long rid;
        int n_predict, n_ids, n_starts, sampled, n_media = 0, n_prefill = 0, lazy = 0, n_trig = 0;
        size_t g_bytes = 0, p_bytes = 0;
        if (sscanf(line, "ask %ld %d %d %d %d %d %zu %d %d %zu %d", &rid, &n_predict, &n_ids, &n_starts, &sampled, &n_media, &g_bytes, &n_prefill,
                   &lazy, &p_bytes, &n_trig) >= 5) {
            const size_t bytes = sizeof(int32_t) * (size_t)(n_ids + n_starts) + (sampled ? sizeof(ag_sampling) : 0);
            char *p = malloc(bytes + 1);
            if (!p || read_exact(w->fd, buf, len, p, bytes) != 0) { free(p); return -1; }
            const int32_t *ids = (const int32_t *)p;
            int *starts = malloc(sizeof(int) * (size_t)(n_starts > 0 ? n_starts : 1));
            for (int i = 0; i < n_starts; i++) starts[i] = ((const int32_t *)p)[n_ids + i];
            ag_sampling sp;
            if (sampled) memcpy(&sp, p + sizeof(int32_t) * (size_t)(n_ids + n_starts), sizeof(sp));
            ag_media *media = NULL;
            if (read_media(w, buf, len, n_media, &media) != 0) return -1;
            char *gbnf = g_bytes ? malloc(g_bytes + 1) : NULL;
            int32_t *prefill = n_prefill > 0 ? malloc(sizeof(int32_t) * (size_t)n_prefill) : NULL;
            if ((g_bytes && (!gbnf || read_exact(w->fd, buf, len, gbnf, g_bytes) != 0)) ||
                (n_prefill > 0 && (!prefill || read_exact(w->fd, buf, len, (char *)prefill, sizeof(int32_t) * (size_t)n_prefill) != 0))) {
                free(gbnf), free(prefill);
                return -1;
            }
            char *pats = p_bytes ? malloc(p_bytes) : NULL;
            int32_t *trig = n_trig > 0 ? malloc(sizeof(int32_t) * (size_t)n_trig) : NULL;
            if ((p_bytes && (!pats || read_exact(w->fd, buf, len, pats, p_bytes) != 0)) ||
                (n_trig > 0 && (!trig || read_exact(w->fd, buf, len, (char *)trig, sizeof(int32_t) * (size_t)n_trig) != 0))) {
                free(gbnf), free(prefill), free(pats), free(trig);
                return -1;
            }
            const ag_ask_grammar ag = {gbnf, g_bytes, prefill, n_prefill, lazy, pats, p_bytes, trig, n_trig};
            const int req = ag_sched_add_full(q, ids, n_ids, starts, n_starts, n_predict, sampled ? &sp : NULL, media, n_media,
                                              g_bytes ? &ag : NULL, w_on_id, w);
            free(gbnf), free(prefill), free(pats), free(trig);
            if (req < 0)
                for (int i = 0; i < n_media; i++) {
                    if (media[i].pic) { ag_picture_free(media[i].pic); free(media[i].pic); }
                    if (media[i].snd) { ag_sound_piece_free(media[i].snd); free(media[i].snd); }
                }
            free(media);
            free(starts);
            free(p);
            if (req < 0) {
                char l2[96];
                const int k = snprintf(l2, sizeof(l2), "end %ld %d 0\n", rid, AG_SUP_FAILED);
                if (write_all(w->fd, l2, (size_t)k) != 0) return -1;
                continue;
            }
            if (req >= w->cap) {
                int c = w->cap ? w->cap : 64;
                while (c <= req) c *= 2;
                w->rid_of = realloc(w->rid_of, sizeof(long) * (size_t)c);
                memset(w->rid_of + w->cap, 0, sizeof(long) * (size_t)(c - w->cap));
                w->cap = c;
            }
            w->rid_of[req] = rid;
        } else if (sscanf(line, "scorem %ld %d %d %d", &rid, &n_ids, &n_starts, &n_media) == 4 && n_ids > 0 && n_starts > 0 && n_starts <= 1024 &&
                   n_media > 0) {
            const size_t bytes = sizeof(int32_t) * (size_t)(n_ids + n_starts);
            int32_t *p = malloc(bytes);
            ag_media *media = NULL;
            if (!p || read_exact(w->fd, buf, len, (char *)p, bytes) != 0 || read_media(w, buf, len, n_media, &media) != 0) { free(p); return -1; }
            const int req = ag_sched_add_media(q, p, n_ids, NULL, 0, 1, NULL, media, n_media, w_on_id, w);
            if (req < 0) media_free(media, n_media);
            else free(media);
            if (req < 0 || ag_sched_set_score(q, req, p + n_ids, n_starts, w_on_score) != 0) {
                if (req >= 0) ag_sched_cancel(q, req);
                char l2[160];
                const int k = snprintf(l2, sizeof(l2), "scorefail %ld the prompt is past what the model's slots hold\n", rid);
                free(p);
                if (write_all(w->fd, l2, (size_t)k) != 0) return -1;
                continue;
            }
            free(p);
            w_map(w, req, rid);
        } else if (sscanf(line, "score %ld %d %d", &rid, &n_ids, &n_starts) == 3 && n_ids > 0 && n_starts > 0 && n_starts <= 1024) {
            const size_t bytes = sizeof(int32_t) * (size_t)(n_ids + n_starts);
            int32_t *p = malloc(bytes);
            if (!p || read_exact(w->fd, buf, len, (char *)p, bytes) != 0) { free(p); return -1; }
            const int req = ag_sched_add_media(q, p, n_ids, NULL, 0, 1, NULL, NULL, 0, w_on_id, w);
            if (req < 0 || ag_sched_set_score(q, req, p + n_ids, n_starts, w_on_score) != 0) {
                if (req >= 0) ag_sched_cancel(q, req);
                char l2[160];
                const int k = snprintf(l2, sizeof(l2), "scorefail %ld the prompt is past what the model's slots hold\n", rid);
                free(p);
                if (write_all(w->fd, l2, (size_t)k) != 0) return -1;
                continue;
            }
            free(p);
            w_map(w, req, rid);
        } else if (sscanf(line, "talk %ld %d", &rid, &n_ids) == 2) {
            long tm = -1, mf = 0;
            unsigned long seed = 0;
            if (sscanf(line, "talk %ld %d %ld %lu %ld", &rid, &n_ids, &tm, &seed, &mf) != 5 || n_ids <= 0 || n_ids > (1 << 20)) return -1;
            struct talk_req *tr = calloc(1, sizeof(*tr));
            tr->ids = malloc(sizeof(int32_t) * (size_t)n_ids);
            if (!tr->ids || read_exact(w->fd, buf, len, (char *)tr->ids, sizeof(int32_t) * (size_t)n_ids) != 0) return -1;
            tr->rid = rid, tr->n = n_ids;
            tr->ask = (ag_talk_ask){tm < 0 ? -1.0f : (float)tm / 1e6f, (uint32_t)seed, (int)mf};
            struct talk_req **pp = &w->talks;
            while (*pp) pp = &(*pp)->next;
            *pp = tr;
        } else if (sscanf(line, "joint %ld %d", &rid, &n_ids) == 2) {
            int n_media = 0;
            if (sscanf(line, "joint %ld %d %d", &rid, &n_ids, &n_media) != 3 || n_ids < 2 || n_ids > (1 << 20) || n_media < 0 || n_media > 1024) return -1;
            struct joint_req *jr = calloc(1, sizeof(*jr));
            jr->ids = malloc(sizeof(int32_t) * (size_t)n_ids), jr->order = malloc(sizeof(int32_t) * (size_t)n_ids);
            if (!jr->ids || !jr->order || read_exact(w->fd, buf, len, (char *)jr->ids, sizeof(int32_t) * (size_t)n_ids) != 0 ||
                read_exact(w->fd, buf, len, (char *)jr->order, sizeof(int32_t) * (size_t)n_ids) != 0 ||
                (n_media && read_media(w, buf, len, n_media, &jr->media) != 0))
                return -1;
            jr->rid = rid, jr->n = n_ids, jr->n_media = n_media;
            struct joint_req **pp = &w->joints;
            while (*pp) pp = &(*pp)->next;
            *pp = jr;
        } else if (strcmp(line, "down") == 0 || sscanf(line, "up %zu", &p_bytes) == 1) {
            if (warm_command(w, line[0] == 'd', p_bytes) != 0) return -1;
        } else if (strcmp(line, "hold") == 0) {
            w->held = 1;
        } else if (strcmp(line, "go") == 0) {
            w->held = 0;
        } else if (sscanf(line, "cancel %ld", &rid) == 1) {
            for (int r = 0; r < w->cap; r++)
                if (w->rid_of[r] == rid) { ag_sched_cancel(q, r); break; }
        }
    }
    return 0;
}

static int pin_cores(const char *list, char *why, size_t why_len) {
    cpu_set_t set;
    CPU_ZERO(&set);
    const char *p = list;
    while (*p) {
        char *end;
        const long a = strtol(p, &end, 10);
        if (end == p || a < 0 || a >= CPU_SETSIZE) { ag_say(why, why_len, "the cores \"%s\" are not a list of cores (as 0-3,6)", list); return -1; }
        long b = a;
        if (*end == '-') {
            p = end + 1;
            b = strtol(p, &end, 10);
            if (end == p || b < a || b >= CPU_SETSIZE) { ag_say(why, why_len, "the cores \"%s\" are not a list of cores (as 0-3,6)", list); return -1; }
        }
        for (long c = a; c <= b; c++) CPU_SET((int)c, &set);
        p = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') { ag_say(why, why_len, "the cores \"%s\" are not a list of cores (as 0-3,6)", list); return -1; }
    }
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        ag_say(why, why_len, "the worker could not be pinned to the cores %s: %s", list, strerror(errno));
        return -1;
    }
    return 0;
}

static size_t ram_less(size_t bytes) { return bytes > ag_ram_placed ? bytes - ag_ram_placed : 0; }

static void embed_worker_main(int fd, ag_model *m, const ag_worker_config *cfg, size_t used_before, int have_before) {
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_embedder *e = ag_embedder_open(m, cfg->card, why, sizeof(why));
    if (!e) { say_line(fd, "refused short=0", why); _exit(1); }
    ag_vision *vis = NULL;
    ag_audio *aud = NULL;
    ag_vision_facts vf;
    ag_audio_facts af;
    if (ag_embedder_takes_media(e) && cfg->mmproj[0]) {
        if (ag_vision_facts_of(cfg->mmproj, &vf, NULL, 0) == 0 && !(vis = ag_vision_open(cfg->mmproj, m, why, sizeof(why)))) {
            say_line(fd, "refused short=0", why);
            _exit(1);
        }
        if (ag_audio_facts_of(cfg->mmproj, &af, NULL, 0) == 0 && !(aud = ag_audio_open(cfg->mmproj, m, why, sizeof(why)))) {
            say_line(fd, "refused short=0", why);
            _exit(1);
        }
    }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const size_t bytes = ag_embedder_card_bytes(e) + (vis ? ag_vision_card_bytes(vis) : 0) + (aud ? ag_audio_card_bytes(aud) : 0);
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 %d 1 %zu %s %zu\n", ram_less(bytes), ag_embedder_context(e), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    const int dim = ag_embedder_dim(e), W = ag_embedder_width(e);
    float *vec = malloc(sizeof(float) * (size_t)dim);
    wctx_t w = {.fd = fd};
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int n, n_media = 0;
            const int with_media = !strncmp(line, "embedm ", 7);
            if (with_media ? sscanf(line, "embedm %ld %d %d", &rid, &n, &n_media) != 3 || n_media < 0 || n_media > 1024
                           : sscanf(line, "embed %ld %d", &rid, &n) != 2)
                continue;
            if (n < 0 || n > (1 << 20)) continue;
            int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n > 0 ? n : 1));
            ag_media *media = NULL;
            if (read_exact(fd, buf, &len, (char *)ids, sizeof(int32_t) * (size_t)n) != 0 || (n_media && read_media(&w, buf, &len, n_media, &media) != 0)) _exit(0);
            int n_rows = 0, rc = 0;
            for (int i = 0; i < n_media; i++) n_rows += media[i].n_tokens;
            float *rows = malloc(sizeof(float) * (size_t)W * (size_t)(n_rows > 0 ? n_rows : 1));
            int *at = malloc(sizeof(int) * (size_t)(n_rows > 0 ? n_rows : 1));
            for (int i = 0, o = 0; i < n_media && rc == 0; o += media[i].n_tokens, i++) {
                float *out = rows + (size_t)o * W;
                for (int t = 0; t < media[i].n_tokens; t++) at[o + t] = media[i].start + t;
                if (media[i].snd) {
                    if (!aud) { snprintf(why, sizeof(why), "the model has no sound part to hear it"), rc = -1; break; }
                    const int frames = ag_audio_frames(ag_audio_facts_get(aud), media[i].snd->n);
                    float *mel = malloc(sizeof(float) * (size_t)ag_audio_facts_get(aud)->n_mel * (size_t)(frames > 0 ? frames : 1));
                    rc = ag_audio_mel(aud, media[i].snd->samples, media[i].snd->n, mel, why, sizeof(why)) == 0 &&
                                 ag_audio_encode(aud, mel, frames, out, why, sizeof(why)) == 0 ? 0 : -1;
                    free(mel);
                } else {
                    if (!vis) { snprintf(why, sizeof(why), "the model has no picture part to see it"), rc = -1; break; }
                    rc = ag_vision_encode(vis, media[i].pic, out, why, sizeof(why));
                }
            }
            char head[128];
            if (rc != 0 || ag_embedder_run_media(e, ids, n, rows, at, n_rows, vec, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "vecfail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "vec %ld %d\n", rid, dim);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, vec, sizeof(float) * (size_t)dim) != 0) _exit(0);
            }
            if (n_media) media_free(media, n_media);
            free(rows), free(at), free(ids);
        }
    }
}

static void room_or_refuse(int fd, const ag_worker_config *cfg, size_t ram_most) {
    if (!cfg->card_need) return;
    ggml_backend_dev_t dev = ag_card_dev(cfg->card);
    if (!dev) return;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    free_b = free_b > ag_card_others ? free_b - ag_card_others : 0;
    const size_t keep = ((size_t)256 << 20) + total_b / 20, want = cfg->card_need + keep;
    if (free_b >= want) return;
    char head[64], why[512];
    if (cfg->ram_ok && (!ram_most || want - free_b <= ram_most)) {
        const size_t over = want - free_b, spare = (size_t)512 << 20;
        size_t mem_total = 0, mem_free = 0;
        if (ag_memory(&mem_total, &mem_free) == 0 && mem_free >= over + spare) {
            ag_ram_budget = over;
            return;
        }
        snprintf(why, sizeof(why), "it needs %.2f GiB of the card (and %.2f GiB always kept), the card has %.2f GiB free, and the computer's "
                 "memory has %.2f GiB available for the %.2f GiB the card lacks (and %.2f GiB to spare)", (double)cfg->card_need / (1 << 30),
                 (double)keep / (1 << 30), (double)free_b / (1 << 30), (double)mem_free / (1 << 30), (double)over / (1 << 30),
                 (double)spare / (1 << 30));
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    snprintf(head, sizeof(head), "refused short=%zu", want - free_b);
    snprintf(why, sizeof(why), "it needs %.2f GiB of the card (and %.2f GiB always kept) and the card has %.2f GiB free",
             (double)cfg->card_need / (1 << 30), (double)keep / (1 << 30), (double)free_b / (1 << 30));
    say_line(fd, head, why);
    _exit(1);
}

static void hear_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, 0);
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_hearer *h = ag_hearer_open(cfg->model, cfg->card, why, sizeof(why));
    if (!h) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_hearer_card_bytes(h)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int n, tr;
            float temp;
            char lang[16];
            if (sscanf(line, "hear %ld %d %d %f %15s", &rid, &n, &tr, &temp, lang) != 5 || n < 0) continue;
            float *pcm = malloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
            if (!pcm || read_exact(fd, buf, &len, (char *)pcm, sizeof(float) * (size_t)n) != 0) _exit(0);
            ag_hear_ask ask = {0};
            if (strcmp(lang, "-")) snprintf(ask.language, sizeof(ask.language), "%s", lang);
            ask.translate = tr, ask.temperature = temp;
            ag_heard heard;
            char head[128];
            if (ag_hear(h, pcm, n, &ask, &heard, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "hearfail %ld", rid);
                say_line(fd, head, why);
            } else {
                size_t jn = 0;
                char *js = ag_heard_json(&heard, &jn);
                const int hk = snprintf(head, sizeof(head), "heard %ld %zu\n", rid, jn);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, js, jn) != 0) _exit(0);
                free(js);
                ag_heard_free(&heard);
            }
            free(pcm);
        }
    }
}

static void speak_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, 0);
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_speaker *sp = ag_speaker_open(cfg->model, cfg->companions, cfg->card, why, sizeof(why));
    if (!sp) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_speaker_card_bytes(sp)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int n, vn, ln, rn, nn, tn;
            float speed;
            unsigned long long seed;
            char head[128];
            if (sscanf(line, "voice %ld %d %d %d", &rid, &rn, &nn, &tn) == 4) {
                if (rn <= 0 || rn > (1 << 26) || nn <= 0 || nn > 63 || tn <= 0 || tn > (1 << 20)) _exit(0);
                char name[64], *rt = malloc((size_t)tn + 1), *rec = malloc((size_t)rn);
                if (!rt || !rec || read_exact(fd, buf, &len, name, (size_t)nn) != 0 || read_exact(fd, buf, &len, rt, (size_t)tn) != 0 ||
                    read_exact(fd, buf, &len, rec, (size_t)rn) != 0)
                    _exit(0);
                name[nn] = 0, rt[tn] = 0;
                int frames = 0;
                if (ag_speak_make_voice(sp, (const unsigned char *)rec, (size_t)rn, name, rt, &frames, why, sizeof(why)) != 0) {
                    snprintf(head, sizeof(head), "speakfail %ld", rid);
                    say_line(fd, head, why);
                } else {
                    const int hk = snprintf(head, sizeof(head), "voiced %ld %d\n", rid, frames);
                    if (write_all(fd, head, (size_t)hk) != 0) _exit(0);
                }
                free(rt), free(rec);
                continue;
            }
            if (sscanf(line, "speak %ld %d %f %llu %d %d", &rid, &n, &speed, &seed, &vn, &ln) != 6 || n < 0 || n > (1 << 24) || vn < 0 || vn > 63 || ln < 0 ||
                ln > 63)
                continue;
            ag_speak_ask ask = {0};
            char *text = malloc((size_t)n + 1);
            if (!text || read_exact(fd, buf, &len, ask.voice, (size_t)vn) != 0 || read_exact(fd, buf, &len, ask.language, (size_t)ln) != 0 ||
                read_exact(fd, buf, &len, text, (size_t)n) != 0)
                _exit(0);
            text[n] = 0, ask.voice[vn] = 0, ask.language[ln] = 0;
            ask.speed = speed, ask.seed = seed;
            ag_spoken out;
            if (ag_speak_text(sp, text, &ask, &out, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "speakfail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "spoken %ld %d %d\n", rid, out.n, out.rate);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, out.pcm, sizeof(float) * (size_t)out.n) != 0) _exit(0);
                ag_spoken_free(&out);
            }
            free(text);
        }
    }
}

static void paint_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, 0);
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_painter *pt = ag_painter_open(cfg->model, cfg->companions, cfg->card, why, sizeof(why));
    if (!pt) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_painter_card_bytes(pt)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int n, w, h, steps, pk;
            unsigned long long seed;
            float strength = 0;
            if (sscanf(line, "paint %ld %d %d %d %d %llu %d %f", &rid, &n, &w, &h, &steps, &seed, &pk, &strength) != 8 || n < 0 || n > (1 << 24) || pk < 0 || pk > AG_PAINT_PICTURES) continue;
            char *prompt = malloc((size_t)n + 1);
            if (!prompt || read_exact(fd, buf, &len, prompt, (size_t)n) != 0) _exit(0);
            prompt[n] = 0;
            ag_paint_picture pics[AG_PAINT_PICTURES] = {{0}};
            for (int i = 0; i < pk; i++) {
                int32_t wh[2];
                if (read_exact(fd, buf, &len, (char *)wh, sizeof(wh)) != 0 || wh[0] < 1 || wh[1] < 1 || wh[0] > 16384 || wh[1] > 16384) _exit(0);
                const size_t pn = (size_t)wh[0] * (size_t)wh[1] * 3;
                unsigned char *b = malloc(pn);
                if (!b || read_exact(fd, buf, &len, (char *)b, pn) != 0) _exit(0);
                pics[i] = (ag_paint_picture){b, wh[0], wh[1]};
            }
            ag_paint_ask ask = {0};
            ask.width = w, ask.height = h, ask.steps = steps, ask.seed = seed, ask.pics = pics, ask.n_pics = pk, ask.strength = strength;
            ag_painted out;
            char head[128];
            if (ag_paint(pt, prompt, &ask, &out, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "paintfail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "painted %ld %d %d\n", rid, out.width, out.height);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, out.rgb, (size_t)out.width * out.height * 3) != 0) _exit(0);
                ag_painted_free(&out);
            }
            for (int i = 0; i < pk; i++) free((void *)pics[i].rgb);
            free(prompt);
        }
    }
}

static void compose_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, 0);
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_composer *cm = ag_composer_open(cfg->model, cfg->companions, cfg->card, why, sizeof(why));
    if (!cm) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_composer_card_bytes(cm)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid, ms;
            int nc, nl;
            long long seed;
            int mode = 0, af = 0, np = 0, sf = 0;
            long strength = 0, from_ms = 0, to_ms = 0, gf[3] = {0}, gt[3] = {0};
            int ng = 0;
            if (sscanf(line, "compose %ld %d %d %ld %lld %d %ld %d %ld %ld %d %d %d %ld %ld %ld %ld %ld %ld", &rid, &nc, &nl, &ms, &seed, &mode, &strength, &af,
                       &from_ms, &to_ms, &np, &sf, &ng, &gf[0], &gt[0], &gf[1], &gt[1], &gf[2], &gt[2]) != 19 || ng < 0 || ng > 3 || nc < 0 || nl < 0 || np < 0 || nc > (1 << 20) || nl > (1 << 20) || np > 4096 || af < 0 || af > 48000 * 600 || sf < 0 || sf > 48000 * 600)
                continue;
            char *cap = malloc((size_t)nc + 1), *lyr = malloc((size_t)nl + 1), *parts = malloc((size_t)np + 1);
            float *piece = af ? malloc(sizeof(float) * 2 * (size_t)af) : NULL, *style = sf ? malloc(sizeof(float) * 2 * (size_t)sf) : NULL;
            if (!cap || !lyr || !parts || (af && !piece) || (sf && !style) || read_exact(fd, buf, &len, cap, (size_t)nc) != 0 ||
                read_exact(fd, buf, &len, lyr, (size_t)nl) != 0 || read_exact(fd, buf, &len, parts, (size_t)np) != 0 ||
                (af && read_exact(fd, buf, &len, (char *)piece, sizeof(float) * 2 * (size_t)af) != 0) ||
                (sf && read_exact(fd, buf, &len, (char *)style, sizeof(float) * 2 * (size_t)sf) != 0))
                _exit(0);
            cap[nc] = 0, lyr[nl] = 0, parts[np] = 0;
            ag_compose_ask ask = {0};
            ask.lyrics = lyr, ask.seconds = (float)ms / 1000.0f, ask.seed = seed;
            ask.audio = piece, ask.audio_frames = af, ask.audio_mode = mode, ask.strength = (float)strength / 1e6f;
            ask.from = (float)from_ms / 1000.0f, ask.to = (float)to_ms / 1000.0f, ask.parts = np ? parts : NULL;
            ask.style = style, ask.style_frames = sf;
            ask.gaps = ng;
            for (int g = 0; g < 3; g++) ask.gap_from[g] = (float)gf[g] / 1000.0f, ask.gap_to[g] = (float)gt[g] / 1000.0f;
            ag_composed out;
            char head[128];
            if (ag_compose(cm, cap, &ask, &out, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "composefail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "composed %ld %d %d %d\n", rid, out.n, out.rate, out.round);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, out.pcm, sizeof(float) * 2 * (size_t)out.n) != 0) _exit(0);
                ag_composed_free(&out);
            }
            free(cap), free(lyr), free(parts), free(piece), free(style);
        }
    }
}

static void separate_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, 0);
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_separator *sp = ag_separator_open(cfg->model, cfg->companions, cfg->card, why, sizeof(why));
    if (!sp) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_separator_card_bytes(sp)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int frames, six;
            if (sscanf(line, "separate %ld %d %d", &rid, &frames, &six) != 3 || frames <= 0 || frames > AG_SEPARATE_RATE * 1800) continue;
            float *song = malloc(sizeof(float) * 2 * (size_t)frames);
            if (!song || read_exact(fd, buf, &len, (char *)song, sizeof(float) * 2 * (size_t)frames) != 0) _exit(0);
            float *out = NULL;
            int np = 0;
            char head[400];
            if (ag_separate(sp, six, song, frames, &out, &np, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "separatefail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "separated %ld %d %d %s\n", rid, np, frames, ag_separator_parts(sp, six));
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, out, sizeof(float) * 2 * (size_t)frames * (size_t)np) != 0) _exit(0);
            }
            free(out), free(song);
        }
    }
}

typedef struct { int fd; long rid; } film_step_t;

static void film_step(void *ctx, int done, int of) {
    const film_step_t *f = ctx;
    char line[96];
    const int k = snprintf(line, sizeof(line), "filmstep %ld %d %d\n", f->rid, done, of);
    if (write_all(f->fd, line, (size_t)k) != 0) _exit(0);
}

static void film_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, ag_film_ram_most(cfg->model));
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_filmer *fm = ag_filmer_open(cfg->model, cfg->companions, cfg->card, why, sizeof(why));
    if (!fm) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_filmer_card_bytes(fm)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int np, w, h, frames, fps, pk;
            long long seed;
            if (sscanf(line, "film %ld %d %d %d %d %d %lld %d", &rid, &np, &w, &h, &frames, &fps, &seed, &pk) != 8 || np < 0 || np > (1 << 20) || pk < 0 ||
                pk > AG_FILM_PICTURES)
                continue;
            char *prompt = malloc((size_t)np + 1);
            if (!prompt || read_exact(fd, buf, &len, prompt, (size_t)np) != 0) _exit(0);
            prompt[np] = 0;
            ag_film_picture pics[AG_FILM_PICTURES] = {{0}};
            for (int i = 0; i < pk; i++) {
                int32_t whf[3];
                if (read_exact(fd, buf, &len, (char *)whf, sizeof(whf)) != 0 || whf[0] < 1 || whf[1] < 1 || whf[0] > 8192 || whf[1] > 8192) _exit(0);
                const size_t pn = (size_t)whf[0] * (size_t)whf[1] * 3;
                unsigned char *b = malloc(pn);
                if (!b || read_exact(fd, buf, &len, (char *)b, pn) != 0) _exit(0);
                pics[i] = (ag_film_picture){b, whf[0], whf[1], whf[2]};
            }
            film_step_t st = {fd, rid};
            ag_film_ask ask = {.width = w, .height = h, .frames = frames, .fps = fps, .seed = seed, .step = film_step, .ctx = &st,
                               .pics = pics, .n_pics = pk};
            char head[128];
            size_t mn = 0;
            unsigned char *mp4 = ag_film_mp4(fm, prompt, &ask, &mn, NULL, why, sizeof(why));
            if (!mp4) {
                snprintf(head, sizeof(head), "filmfail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "filmed %ld %zu\n", rid, mn);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, mp4, mn) != 0) _exit(0);
            }
            free(mp4);
            for (int i = 0; i < pk; i++) free((void *)pics[i].rgb);
            free(prompt);
        }
    }
}

static void lips_worker_main(int fd, const ag_worker_config *cfg, size_t used_before, int have_before) {
    room_or_refuse(fd, cfg, AG_LIPS_RAM_MOST);
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_lips *lp = ag_lips_open(cfg->model, cfg->companions, cfg->card, why, sizeof(why));
    if (!lp) { say_line(fd, "refused short=0", why); _exit(1); }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 0 1 %zu %s %zu\n", ram_less(ag_lips_card_bytes(lp)), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            size_t fn, vn, mn = 0;
            int steps, face, test;
            unsigned long long seed;
            if (sscanf(line, "lips %ld %zu %zu %d %llu %d %d", &rid, &fn, &vn, &steps, &seed, &face, &test) != 7 || !fn || !vn || fn > ((size_t)1 << 31) || vn > ((size_t)1 << 30)) continue;
            unsigned char *film = malloc(fn), *voice = malloc(vn);
            if (!film || !voice || read_exact(fd, buf, &len, (char *)film, fn) != 0 || read_exact(fd, buf, &len, (char *)voice, vn) != 0) _exit(0);
            film_step_t st = {fd, rid};
            const ag_lips_ask ask = {.film = film, .film_len = fn, .voice = voice, .voice_len = vn, .steps = steps, .seed = seed, .face = face, .test = test, .step = film_step, .ctx = &st};
            unsigned char *mp4 = ag_lips_film(lp, &ask, &mn, why, sizeof(why));
            char head[128];
            if (!mp4) {
                snprintf(head, sizeof(head), "filmfail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "filmed %ld %zu\n", rid, mn);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, mp4, mn) != 0) _exit(0);
            }
            free(mp4), free(film), free(voice);
        }
    }
}

static void decide_worker_main(int fd, ag_model *m, const ag_worker_config *cfg, size_t used_before, int have_before) {
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    ag_decider *d = ag_decider_open(m, cfg->card, why, sizeof(why));
    if (!d) { say_line(fd, "refused short=0", why); _exit(1); }
    ag_vision *vis = NULL;
    ag_audio *aud = NULL;
    ag_vision_facts vf;
    ag_audio_facts af;
    if (cfg->mmproj[0] && ag_vision_facts_of(cfg->mmproj, &vf, NULL, 0) == 0 && !(vis = ag_vision_open(cfg->mmproj, m, why, sizeof(why)))) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    if (cfg->mmproj[0] && ag_audio_facts_of(cfg->mmproj, &af, NULL, 0) == 0 && !(aud = ag_audio_open(cfg->mmproj, m, why, sizeof(why)))) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    char ready[288];
    const size_t bytes = ag_decider_card_bytes(d) + (vis ? ag_vision_card_bytes(vis) : 0) + (aud ? ag_audio_card_bytes(aud) : 0);
    const int k = snprintf(ready, sizeof(ready), "ready %zu 0 0 %d 1 %zu %s %zu\n", ram_less(bytes), ag_decider_context(d), held, bus, ag_ram_placed);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    wctx_t w = {.fd = fd};
    const int E = ag_decider_width(d);
    for (;;) {
        const ssize_t r = read(fd, buf + len, BUF_CAP - len);
        if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
        if (r > 0) len += (size_t)r;
        char line[LINE_CAP];
        while (take_line(buf, &len, line, sizeof(line))) {
            long rid;
            int n_ids, n_mk, column, n_media;
            if (sscanf(line, "decide %ld %d %d %d %d", &rid, &n_ids, &n_mk, &column, &n_media) != 5 || n_ids < 0 || n_ids > (1 << 20) || n_mk <= 0 ||
                n_mk > 1024 || n_media < 0 || n_media > 1024)
                continue;
            int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n_ids + n_mk + 1));
            ag_media *media = NULL;
            if (read_exact(fd, buf, &len, (char *)ids, sizeof(int32_t) * (size_t)(n_ids + n_mk)) != 0 || read_media(&w, buf, &len, n_media, &media) != 0) _exit(0);
            int mk[1024], n_rows = 0, rc = 0;
            for (int i = 0; i < n_mk; i++) mk[i] = ids[n_ids + i];
            for (int i = 0; i < n_media; i++) n_rows += media[i].n_tokens;
            float *rows = malloc(sizeof(float) * (size_t)E * (size_t)(n_rows > 0 ? n_rows : 1)), sc[1024];
            for (int i = 0, at = 0; i < n_media && rc == 0; at += media[i].n_tokens, i++) {
                float *out = rows + (size_t)at * E;
                if (media[i].snd) {
                    if (!aud) { snprintf(why, sizeof(why), "the model has no sound part to hear it"), rc = -1; break; }
                    const int frames = ag_audio_frames(ag_audio_facts_get(aud), media[i].snd->n);
                    float *mel = malloc(sizeof(float) * (size_t)ag_audio_facts_get(aud)->n_mel * (size_t)(frames > 0 ? frames : 1));
                    rc = ag_audio_mel(aud, media[i].snd->samples, media[i].snd->n, mel, why, sizeof(why)) == 0 &&
                                 ag_audio_encode(aud, mel, frames, out, why, sizeof(why)) == 0 ? 0 : -1;
                    free(mel);
                } else {
                    if (!vis) { snprintf(why, sizeof(why), "the model has no picture part to see it"), rc = -1; break; }
                    rc = ag_vision_encode(vis, media[i].pic, out, why, sizeof(why));
                }
            }
            char head[128];
            if (rc != 0 || ag_decider_run(d, rows, n_rows, ids, n_ids, mk, n_mk, column, sc, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "scorefail %ld", rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "vec %ld %d\n", rid, n_mk);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, sc, sizeof(float) * (size_t)n_mk) != 0) _exit(0);
            }
            media_free(media, n_media);
            free(rows), free(ids);
        }
    }
}

static void worker_main(int fd, const ag_worker_config *cfg, int life) {
    char why[1024];
    static char buf[BUF_CAP];
    size_t len = 0;
    size_t used_before = 0;
    const int have_before = ag_card_used(cfg->card, &used_before) == 0;
    if (have_before && ag_card_on_wsl()) ag_card_others = used_before;
    ag_card_others += cfg->card_promised;
    if (ag_hear_family_of(cfg->model)) hear_worker_main(fd, cfg, used_before, have_before);
    if (ag_speak_family_of(cfg->model)) speak_worker_main(fd, cfg, used_before, have_before);
    if (ag_paint_family_of(cfg->model)) paint_worker_main(fd, cfg, used_before, have_before);
    if (ag_compose_family_of(cfg->model)) compose_worker_main(fd, cfg, used_before, have_before);
    if (ag_film_family_of(cfg->model)) film_worker_main(fd, cfg, used_before, have_before);
    if (ag_separate_family_of(cfg->model)) separate_worker_main(fd, cfg, used_before, have_before);
    if (ag_lips_family_of(cfg->model)) lips_worker_main(fd, cfg, used_before, have_before);
    if (cfg->loops > 0) {
        char lp[16];
        snprintf(lp, sizeof(lp), "%d", cfg->loops);
        setenv("AG_LOOPS", lp, 1);
    }
    if (cfg->self_spec) setenv("AG_LOOP_DRAFT", "1", 1);
    setenv("GGML_CUDA_WARM", "1", 1);
    ag_model *m = ag_model_open(cfg->model, why, sizeof(why));
    if (m && m->embedding) embed_worker_main(fd, m, cfg, used_before, have_before);
    if (m && ag_decider_is(m)) decide_worker_main(fd, m, cfg, used_before, have_before);
    ag_place pl = {0};
    pl.card = cfg->card;
    pl.placement = cfg->placement;
    pl.n_ctx = cfg->n_ctx;
    pl.cache_bits = cfg->cache_bits;
    pl.n_threads = cfg->n_threads;
    pl.n_slots = cfg->n_slots > 0 ? cfg->n_slots : 1;
    pl.keep_split = cfg->keep_split;
    pl.n_layers_experts_in_memory = cfg->n_layers_experts_in_memory;
    pl.ram_ok = cfg->ram_ok;
    ag_vision_facts vf;
    ag_audio_facts af;
    const int has_v = cfg->mmproj[0] && ag_vision_facts_of(cfg->mmproj, &vf, why, sizeof(why)) == 0;
    const int has_a = cfg->mmproj[0] && ag_audio_facts_of(cfg->mmproj, &af, NULL, 0) == 0;
    if (has_v || has_a) {
        FILE *pf = fopen(cfg->mmproj, "rb");
        long long fsz = 0;
        if (pf) { fseeko(pf, 0, SEEK_END); fsz = (long long)ftello(pf); fclose(pf); }
        pl.card_reserve = (has_v ? ag_vision_card_reserve(&vf, fsz) : (size_t)fsz) + (has_a ? ag_audio_card_reserve(&af) : 0);
    }
    ag_session *s = NULL;
    if (cfg->cpu_cores[0] && pin_cores(cfg->cpu_cores, why, sizeof(why)) != 0) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    int sms = 0;
    if (cfg->card_sms > 0) setenv("GGML_CUDA_OWN_COPY_STREAM", "1", 1);
    if (cfg->card_sms > 0 && ag_card_share(cfg->card, cfg->card_sms, &sms, why, sizeof(why)) != 0) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    if (sms) fprintf(stderr, "aigearbox: the worker of %s works on %d of the card's SMs\n", cfg->model, sms);
    if (m && cfg->mtp[0]) pl.card_reserve += (size_t)512 << 20;
    const int placed = m && ag_model_place(m, &pl, why, sizeof(why)) == 0;
    if (placed && cfg->mtp[0]) {
        char mwhy[512];
        if (ag_model_add_mtp(m, cfg->mtp, mwhy, sizeof(mwhy)) != 0) fprintf(stderr, "aigearbox: %s's MTP layer left out: %s\n", cfg->model, mwhy);
    }
    if (!placed || !(s = ag_session_new_slots(m, pl.n_slots, why, sizeof(why)))) {
        char head[64];
        snprintf(head, sizeof(head), "refused short=%zu", pl.card_short);
        say_line(fd, head, why);
        _exit(1);
    }
    ag_sched *q = ag_sched_new(m, s);
    ag_vision *vis = NULL;
    ag_audio *aud = NULL;
    if (cfg->mmproj[0] && (has_v || !has_a) && !(vis = ag_vision_open(cfg->mmproj, m, why, sizeof(why)))) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    if (has_a && !(aud = ag_audio_open(cfg->mmproj, m, why, sizeof(why)))) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    ag_sched_set_vision(q, vis);
    ag_sched_set_audio(q, aud);
    ag_talk *talk = NULL;
    if (cfg->mmproj[0] && ag_talk_in(cfg->mmproj, NULL, 0) && !(talk = ag_talk_open(cfg->mmproj, m, why, sizeof(why)))) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    ag_clef *clef = NULL;
    if (ag_clef_is(m) && !(clef = ag_clef_open(m, why, sizeof(why)))) {
        say_line(fd, "refused short=0", why);
        _exit(1);
    }
    char ready[288];
    size_t used_now = 0, held = 0;
    if (have_before && ag_card_used(cfg->card, &used_now) == 0 && used_now > used_before) held = used_now - used_before;
    char bus[32] = "-";
    ag_card_bus(cfg->card, bus, sizeof(bus));
    const size_t wb = m->card_weights ? ggml_backend_buffer_get_size(m->card_weights) : 0;
    int k = snprintf(ready, sizeof(ready), "ready %zu %zu %d %d %d %zu %s %zu %zu\n", pl.card_bytes, pl.memory_bytes, pl.n_layers_experts_in_memory,
                     pl.n_ctx, pl.n_slots, held, bus[0] ? bus : "-", pl.ram_bytes, wb);
    if (write_all(fd, ready, (size_t)k) != 0) _exit(1);
    const char *dies = getenv("AG_TEST_WORKER_DIES_AFTER");
    wctx_t w = {.fd = fd, .q = q, .die_after = life == 1 && dies && *dies ? atol(dies) : -1, .talk = talk, .s = s, .clef = clef, .vis = vis};
    int busy = 0;
    int read_said[16][2], n_read_said = 0;
    for (;;) {
        struct pollfd p = {fd, POLLIN, 0};
        const int ready_n = poll(&p, 1, busy > 0 && !w.held && !w.down ? 0 : -1);
        if (ready_n > 0) {
            const ssize_t r = read(fd, buf + len, BUF_CAP - len);
            if (r <= 0 && !(r < 0 && errno == EINTR)) _exit(0);
            if (r > 0) len += (size_t)r;
            if (w_commands(&w, q, buf, &len) != 0) _exit(0);
        }
        if (w.held || w.down) continue;
        int slot;
        while (w.talks && (slot = ag_sched_borrow_slot(q)) >= 0) {
            struct talk_req *tr = w.talks;
            w.talks = tr->next;
            float *pcm = NULL;
            int n = 0;
            char head[128];
            if (!w.talk) {
                snprintf(head, sizeof(head), "speakfail %ld", tr->rid);
                say_line(fd, head, "the model has no speech part");
            } else if (ag_talk_say(w.talk, s, slot, tr->ids, tr->n, &tr->ask, &pcm, &n, why, sizeof(why)) != 0) {
                snprintf(head, sizeof(head), "speakfail %ld", tr->rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "spoken %ld %d %d\n", tr->rid, n, ag_talk_rate(w.talk));
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, pcm, sizeof(float) * (size_t)n) != 0) _exit(0);
            }
            ag_session_reset_slot(s, slot);
            free(pcm), free(tr->ids), free(tr);
        }
        while (w.joints && (slot = ag_sched_borrow_slot(q)) >= 0) {
            struct joint_req *jr = w.joints;
            w.joints = jr->next;
            char head[128];
            const int E = m->hp.n_embd;
            float *hidden = malloc(sizeof(float) * (size_t)E * (size_t)jr->n), *sc = malloc(sizeof(float) * (size_t)jr->n);
            int rc = !w.clef ? -1 : 0, n_sc = 0;
            if (!w.clef) snprintf(why, sizeof(why), "the model has no joint decision head");
            ag_session_reset_slot(s, slot);
            for (int at = 0, mi = 0; at < jr->n && rc == 0;) {
                const ag_media *md = mi < jr->n_media ? &jr->media[mi] : NULL;
                if (md && at == md->start) {
                    if (!w.vis || !md->pic) { snprintf(why, sizeof(why), "this model reads no pictures: it has no picture part"); rc = -1; break; }
                    const int n_out = ag_vision_facts_get(w.vis)->n_out, T = md->n_tokens, plain = md->pic->plain;
                    float *embd = malloc(sizeof(float) * (size_t)n_out * (size_t)T);
                    rc = ag_vision_encode(w.vis, md->pic, embd, why, sizeof(why));
                    const int p0 = ag_session_slot_past(s, slot) + ag_session_shift(s, slot);
                    int32_t *pos4 = malloc(sizeof(int32_t) * 4 * 64);
                    for (int off = 0; off < T && rc == 0; off += 64) {
                        const int k2 = T - off < 64 ? T - off : 64;
                        for (int i = 0; i < k2; i++) {
                            const int idx = off + i;
                            if (plain) pos4[i] = p0 + idx;
                            else pos4[i] = p0, pos4[k2 + i] = p0 + idx / md->nx, pos4[2 * k2 + i] = p0 + idx % md->nx, pos4[3 * k2 + i] = 0;
                        }
                        rc = ag_session_pass_embd_hidden_rows(s, slot, k2, embd + (size_t)off * n_out, pos4, ag_vision_facts_get(w.vis)->noncausal_swa,
                                                              hidden + (size_t)(at + off) * E, why, sizeof(why));
                    }
                    free(pos4), free(embd);
                    if (rc == 0) ag_session_set_shift(s, slot, ag_session_shift(s, slot) + md->n_pos - T);
                    at += T, mi++;
                    continue;
                }
                const int stop = md ? md->start : jr->n, k2 = stop - at < 64 ? stop - at : 64;
                rc = ag_session_pass_hidden_rows(s, slot, k2, jr->ids + at, hidden + (size_t)at * E, why, sizeof(why));
                at += k2;
            }
            for (int i = 0; i < jr->n_media; i++)
                for (int t = 0; t < jr->media[i].n_tokens; t++) jr->ids[jr->media[i].start + t] = 0;
            if (rc == 0) rc = ag_clef_run(w.clef, hidden, jr->ids, jr->order, jr->n, sc, jr->n, &n_sc, why, sizeof(why));
            if (rc != 0) {
                snprintf(head, sizeof(head), "scorefail %ld", jr->rid);
                say_line(fd, head, why);
            } else {
                const int hk = snprintf(head, sizeof(head), "vec %ld %d\n", jr->rid, n_sc);
                if (write_all(fd, head, (size_t)hk) != 0 || write_all(fd, sc, sizeof(float) * (size_t)n_sc) != 0) _exit(0);
            }
            ag_session_reset_slot(s, slot);
            if (jr->n_media) media_free(jr->media, jr->n_media);
            free(hidden), free(sc), free(jr->ids), free(jr->order), free(jr);
        }
        busy = w.busy = ag_sched_step(q, why, sizeof(why));
        if (busy < 0) {
            say_line(fd, "fatal", why);
            _exit(1);
        }
        int rq[16], dn[16], tt[16];
        const int nr = ag_sched_reading(q, rq, dn, tt, 16);
        for (int i = 0; i < nr; i++) {
            int said = 0;
            for (int j = 0; j < n_read_said; j++)
                if (read_said[j][0] == rq[i] && read_said[j][1] == dn[i]) said = 1;
            if (said || rq[i] >= w.cap) continue;
            char line[96];
            const int k = snprintf(line, sizeof(line), "read %ld %d %d\n", w.rid_of[rq[i]], dn[i], tt[i]);
            if (write_all(fd, line, (size_t)k) != 0) _exit(0);
        }
        for (n_read_said = 0; n_read_said < nr; n_read_said++) read_said[n_read_said][0] = rq[n_read_said], read_said[n_read_said][1] = dn[n_read_said];
    }
}

typedef struct sreq {
    long rid;
    int32_t *ids;
    int *starts;
    int n_ids, n_starts, n_predict, sampled;
    ag_sampling sp;
    int given, seen, tries;
    int cached;
    int read_done, read_total;
    char *media;
    size_t media_len;
    int n_media;
    char *gbnf;
    size_t gbnf_len;
    int32_t *prefill;
    int n_prefill;
    int lazy;
    char *patterns;
    size_t patterns_len;
    int32_t *trig;
    int n_trig;
    void (*on_cached)(int cached, void *ud);
    ag_on_word on_word;
    ag_on_end on_end;
    void *ud;
    struct sreq *next;
} sreq_t;

struct ag_supervisor {
    ag_worker_config cfg;
    ag_place place;
    int n_slots;
    pid_t pid;
    int fd, lives, restarts, stopping, ending;
    const char *state;
    char buf[BUF_CAP];
    size_t len;
    pthread_mutex_t mu;
    pthread_mutex_t job;
    pthread_t reader;
    int reader_on;
    sreq_t *reqs;
    long next_rid;
    int holding;
    ag_model *vocab;
    ag_chat *chat;
    size_t card_short;
    struct ewait *ewaits;
    int hears;
    int speaks;
    int paints;
    int composes;
    int separates;
    int lipsyncs;
    int films;
    pthread_cond_t ecv;
    int warm_wait, warm_rc, down;
    size_t warm_a, warm_b, warm_c;
    long long warm_ms;
    char warm_why[512];
};

typedef struct ewait {
    long rid;
    float *out;
    int max, dim, done, failed;
    char *heard;
    size_t heard_len;
    float *pcm;
    int pcm_n, rate, round;
    unsigned char *rgb;
    int pw, ph;
    unsigned char *film;
    size_t film_n;
    int film_done, film_of;
    char parts[256];
    char why[512];
    struct ewait *next;
} ewait_t;

static void ewaits_fail(ag_supervisor *sv, const char *why) {
    for (ewait_t *w = sv->ewaits; w; w = w->next)
        if (!w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", why); }
    pthread_cond_broadcast(&sv->ecv);
}

static void reap(ag_supervisor *sv, char *words, size_t words_len) {
    int status = 0;
    if (sv->fd >= 0) close(sv->fd);
    sv->fd = -1;
    if (sv->pid > 0 && waitpid(sv->pid, &status, 0) == sv->pid) {
        if (WIFSIGNALED(status)) snprintf(words, words_len, "ended by signal %d (%s)", WTERMSIG(status), strsignal(WTERMSIG(status)));
        else snprintf(words, words_len, "exited with %d", WEXITSTATUS(status));
    } else {
        snprintf(words, words_len, "gone");
    }
    sv->pid = -1;
}

static int spawn(ag_supervisor *sv, char *why, size_t why_len) {
    int sp[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sp) != 0) {
        ag_say(why, why_len, "the worker's socket could not be made: %s", strerror(errno));
        return -1;
    }
    sv->state = "loading";
    sv->lives++;
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) {
        close(sp[0]);
        close(sp[1]);
        ag_say(why, why_len, "the worker could not be started: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        if ((sp[1] > 3 && close_range(3, (unsigned)sp[1] - 1, 0) != 0) || close_range((unsigned)sp[1] + 1, ~0u, 0) != 0) close(sp[0]);
        worker_main(sp[1], &sv->cfg, sv->lives);
        _exit(0);
    }
    close(sp[1]);
    sv->pid = pid;
    sv->fd = sp[0];
    sv->len = 0;
    if (sv->stopping) kill(pid, SIGTERM);
    char line[LINE_CAP], words[128];
    if (read_line(sv->fd, sv->buf, &sv->len, line, sizeof(line)) != 0) {
        reap(sv, words, sizeof(words));
        ag_say(why, why_len, "the worker %s before the model was placed", words);
        return -1;
    }
    if (strncmp(line, "refused ", 8) == 0) {
        const char *w = line + 8;
        if (strncmp(w, "short=", 6) == 0) {
            sv->card_short = strtoull(w + 6, NULL, 10);
            w = strchr(w, ' ') ? strchr(w, ' ') + 1 : "";
        }
        ag_say(why, why_len, "%s", w);
        reap(sv, words, sizeof(words));
        return -1;
    }
    memset(&sv->place, 0, sizeof(sv->place));
    sv->place.card_bus[0] = 0;
    if (sscanf(line, "ready %zu %zu %d %d %d %zu %31s %zu %zu", &sv->place.card_bytes, &sv->place.memory_bytes, &sv->place.n_layers_experts_in_memory,
               &sv->place.n_ctx, &sv->n_slots, &sv->place.card_held, sv->place.card_bus, &sv->place.ram_bytes, &sv->place.card_weights) < 5) {
        reap(sv, words, sizeof(words));
        ag_say(why, why_len, "the worker said \"%s\" for ready", line);
        return -1;
    }
    if (!strcmp(sv->place.card_bus, "-")) sv->place.card_bus[0] = 0;
    sv->place.card = sv->cfg.card;
    sv->place.placement = sv->cfg.placement;
    sv->place.n_threads = sv->cfg.n_threads;
    sv->place.n_slots = sv->n_slots;
    sv->cfg.keep_split = 1;
    sv->cfg.card_promised = 0;
    sv->cfg.n_layers_experts_in_memory = sv->place.n_layers_experts_in_memory;
    return 0;
}

static int send_ask(ag_supervisor *sv, sreq_t *r) {
    if (sv->fd < 0) return -1;
    char head[200];
    const int k = snprintf(head, sizeof(head), "ask %ld %d %d %d %d %d %zu %d %d %zu %d\n", r->rid, r->n_predict, r->n_ids, r->n_starts, r->sampled,
                           r->n_media, r->gbnf_len, r->n_prefill, r->lazy, r->patterns_len, r->n_trig);
    const size_t bytes = sizeof(int32_t) * (size_t)(r->n_ids + r->n_starts) + (r->sampled ? sizeof(ag_sampling) : 0);
    char *p = malloc(bytes);
    if (!p) return -1;
    memcpy(p, r->ids, sizeof(int32_t) * (size_t)r->n_ids);
    for (int i = 0; i < r->n_starts; i++) ((int32_t *)p)[r->n_ids + i] = r->starts[i];
    if (r->sampled) memcpy(p + sizeof(int32_t) * (size_t)(r->n_ids + r->n_starts), &r->sp, sizeof(ag_sampling));
    const int rc = write_all(sv->fd, head, (size_t)k) == 0 && write_all(sv->fd, p, bytes) == 0 &&
                           (!r->media_len || write_all(sv->fd, r->media, r->media_len) == 0) &&
                           (!r->gbnf_len || write_all(sv->fd, r->gbnf, r->gbnf_len) == 0) &&
                           (!r->n_prefill || write_all(sv->fd, (const char *)r->prefill, sizeof(int32_t) * (size_t)r->n_prefill) == 0) &&
                           (!r->patterns_len || write_all(sv->fd, r->patterns, r->patterns_len) == 0) &&
                           (!r->n_trig || write_all(sv->fd, (const char *)r->trig, sizeof(int32_t) * (size_t)r->n_trig) == 0) ? 0 : -1;
    free(p);
    r->seen = 0;
    return rc;
}

static void free_req(sreq_t *r) {
    free(r->gbnf);
    free(r->prefill);
    free(r->patterns);
    free(r->trig);
    free(r->media);
    free(r->ids);
    free(r->starts);
    free(r);
}

static sreq_t *take_req(ag_supervisor *sv, long rid) {
    for (sreq_t **pp = &sv->reqs; *pp; pp = &(*pp)->next)
        if ((*pp)->rid == rid) {
            sreq_t *r = *pp;
            *pp = r->next;
            return r;
        }
    return NULL;
}

static sreq_t *find_req(ag_supervisor *sv, long rid) {
    for (sreq_t *r = sv->reqs; r; r = r->next)
        if (r->rid == rid) return r;
    return NULL;
}

static int start_again(ag_supervisor *sv, char *why, size_t why_len) {
    const char *w = getenv("AG_HEAL_WAIT");
    const int wait_s = w && *w ? atoi(w) : 600;
    for (int waited = 0;; waited += 2) {
        if (sv->stopping) return -1;
        if (spawn(sv, why, why_len) == 0) {
            if (waited) fprintf(stderr, "aigearbox: the worker is placed again after %d s of waiting\n", waited);
            return 0;
        }
        if (waited >= wait_s) return -1;
        if (!waited) fprintf(stderr, "aigearbox: the worker cannot be placed again yet (%s); trying every 2 s for up to %d s\n", why, wait_s);
        sv->state = "loading";
        sleep(2);
    }
}

static void warm_heard(ag_supervisor *sv, const char *line) {
    pthread_mutex_lock(&sv->mu);
    sv->warm_a = sv->warm_b = sv->warm_c = 0, sv->warm_ms = 0, sv->warm_why[0] = 0;
    char *end = NULL;
    if (!strncmp(line, "downfail ", 9) || !strncmp(line, "upfail ", 7)) {
        sv->warm_rc = -1;
        snprintf(sv->warm_why, sizeof(sv->warm_why), "%s", strchr(line, ' ') + 1);
    } else if (!strncmp(line, "upshort ", 8)) {
        sv->warm_rc = 1;
        sv->warm_a = strtoull(line + 8, &end, 10);
        snprintf(sv->warm_why, sizeof(sv->warm_why), "%s", end && *end == ' ' ? end + 1 : "its card has no room for it");
    } else if (!strncmp(line, "down ", 5)) {
        sv->warm_rc = sscanf(line, "down %zu %zu %zu %lld", &sv->warm_a, &sv->warm_b, &sv->warm_c, &sv->warm_ms) == 4 ? 0 : -1;
        if (sv->warm_rc == 0) sv->down = 1;
        else snprintf(sv->warm_why, sizeof(sv->warm_why), "the worker said \"%.200s\" for down", line);
    } else {
        sv->warm_rc = sscanf(line, "up %lld", &sv->warm_ms) == 1 ? 0 : -1;
        if (sv->warm_rc == 0) sv->down = 0;
        else snprintf(sv->warm_why, sizeof(sv->warm_why), "the worker said \"%.200s\" for up", line);
    }
    sv->warm_wait = 0;
    pthread_cond_broadcast(&sv->ecv);
    pthread_mutex_unlock(&sv->mu);
}

static void *reader_main(void *arg) {
    ag_supervisor *sv = arg;
    char line[LINE_CAP], words[128], inner[1024];
    for (;;) {
        if (sv->fd >= 0 && read_line(sv->fd, sv->buf, &sv->len, line, sizeof(line)) == 0) {
            long rid;
            int v, rate = 0, rnd = 0;
            size_t hlen = 0;
            if (sscanf(line, "word %ld %d", &rid, &v) == 2) {
                pthread_mutex_lock(&sv->mu);
                sreq_t *r = find_req(sv, rid);
                ag_on_word fn = NULL;
                void *ud = NULL;
                if (r && ++r->seen > r->given) {
                    r->given++;
                    fn = r->on_word;
                    ud = r->ud;
                }
                pthread_mutex_unlock(&sv->mu);
                if (fn) fn((int32_t)v, ud);
            } else if (sscanf(line, "read %ld %d %d", &rid, &v, &rate) == 3) {
                pthread_mutex_lock(&sv->mu);
                sreq_t *r = find_req(sv, rid);
                if (r) r->read_done = v, r->read_total = rate;
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "end %ld %d", &rid, &v) == 2) {
                int cached = 0;
                long rid2;
                int v2;
                if (sscanf(line, "end %ld %d %d", &rid2, &v2, &cached) != 3) cached = 0;
                pthread_mutex_lock(&sv->mu);
                sreq_t *r = take_req(sv, rid);
                pthread_mutex_unlock(&sv->mu);
                if (r) {
                    r->cached = cached;
                    if (r->on_cached) r->on_cached(cached, r->ud);
                    const char *said = NULL;
                    int at = 0;
                    if (sscanf(line, "end %*d %*d %*d %n", &at) >= 0 && at > 0 && line[at]) said = line + at;
                    r->on_end(v, v == AG_SUP_FAILED ? (said ? said : "the request is past what the slots hold") : "", r->ud);
                    free_req(r);
                }
            } else if (sscanf(line, "vec %ld %d", &rid, &v) == 2 && v > 0 && v <= (1 << 16)) {
                float *vec = malloc(sizeof(float) * (size_t)v);
                if (read_exact(sv->fd, sv->buf, &sv->len, (char *)vec, sizeof(float) * (size_t)v) != 0) { free(vec); continue; }
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) {
                        memcpy(w->out, vec, sizeof(float) * (size_t)(v < w->max ? v : w->max));
                        w->dim = v, w->done = 1;
                    }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(vec);
            } else if (sscanf(line, "heard %ld %zu", &rid, &hlen) == 2 && hlen < ((size_t)1 << 30)) {
                char *js = malloc(hlen + 1);
                if (!js || read_exact(sv->fd, sv->buf, &sv->len, js, hlen) != 0) { free(js); continue; }
                js[hlen] = 0;
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->heard = js, w->heard_len = hlen, w->done = 1, js = NULL; }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(js);
            } else if (sscanf(line, "spoken %ld %d %d", &rid, &v, &rate) == 3 && v >= 0 && v < (1 << 28)) {
                float *pcm = malloc(sizeof(float) * (size_t)(v > 0 ? v : 1));
                if (!pcm || read_exact(sv->fd, sv->buf, &sv->len, (char *)pcm, sizeof(float) * (size_t)v) != 0) { free(pcm); continue; }
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->pcm = pcm, w->pcm_n = v, w->rate = rate, w->done = 1, pcm = NULL; }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(pcm);
            } else if (sscanf(line, "voiced %ld %d", &rid, &v) == 2 && v > 0) {
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) w->pcm_n = v, w->done = 1;
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "painted %ld %d %d", &rid, &v, &rate) == 3 && v > 0 && rate > 0 && v <= 8192 && rate <= 8192) {
                const size_t pn = (size_t)v * (size_t)rate * 3;
                unsigned char *rgb = malloc(pn);
                if (!rgb || read_exact(sv->fd, sv->buf, &sv->len, (char *)rgb, pn) != 0) { free(rgb); continue; }
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->rgb = rgb, w->pw = v, w->ph = rate, w->done = 1, rgb = NULL; }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(rgb);
            } else if (sscanf(line, "composed %ld %d %d %d", &rid, &v, &rate, &rnd) == 4 && v >= 0 && v < (1 << 28) && rate > 0) {
                float *pcm = malloc(sizeof(float) * 2 * (size_t)(v > 0 ? v : 1));
                if (!pcm || read_exact(sv->fd, sv->buf, &sv->len, (char *)pcm, sizeof(float) * 2 * (size_t)v) != 0) { free(pcm); continue; }
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->pcm = pcm, w->pcm_n = v, w->rate = rate, w->round = rnd, w->done = 1, pcm = NULL; }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(pcm);
            } else if (!strncmp(line, "filmstep ", 9) && sscanf(line, "filmstep %ld %d %d", &rid, &v, &rate) == 3) {
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) w->film_done = v, w->film_of = rate;
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (!strncmp(line, "filmed ", 7)) {
                size_t fnb = 0;
                if (sscanf(line, "filmed %ld %zu", &rid, &fnb) != 2 || fnb == 0 || fnb > ((size_t)1 << 32)) continue;
                unsigned char *mp4 = malloc(fnb);
                if (!mp4 || read_exact(sv->fd, sv->buf, &sv->len, (char *)mp4, fnb) != 0) { free(mp4); continue; }
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->film = mp4, w->film_n = fnb, w->done = 1, mp4 = NULL; }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(mp4);
            } else if (sscanf(line, "filmfail %ld", &rid) == 1) {
                const char *sp = strchr(line + 9, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (!strncmp(line, "separated ", 10)) {
                int np = 0, fr = 0, at = 0;
                if (sscanf(line, "separated %ld %d %d %n", &rid, &np, &fr, &at) != 3 || np <= 0 || np > 16 || fr <= 0 || fr > (1 << 28)) continue;
                float *pcm = malloc(sizeof(float) * 2 * (size_t)fr * (size_t)np);
                if (!pcm || read_exact(sv->fd, sv->buf, &sv->len, (char *)pcm, sizeof(float) * 2 * (size_t)fr * (size_t)np) != 0) { free(pcm); continue; }
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) {
                        w->pcm = pcm, w->pcm_n = fr, w->rate = np, w->done = 1, pcm = NULL;
                        snprintf(w->parts, sizeof(w->parts), "%s", at ? line + at : "");
                    }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
                free(pcm);
            } else if (sscanf(line, "separatefail %ld", &rid) == 1) {
                const char *sp = strchr(line + 13, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "composefail %ld", &rid) == 1) {
                const char *sp = strchr(line + 12, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "scorefail %ld", &rid) == 1) {
                const char *sp = strchr(line + 10, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "paintfail %ld", &rid) == 1) {
                const char *sp = strchr(line + 10, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "speakfail %ld", &rid) == 1) {
                const char *sp = strchr(line + 10, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "hearfail %ld", &rid) == 1) {
                const char *sp = strchr(line + 9, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (sscanf(line, "vecfail %ld", &rid) == 1) {
                const char *sp = strchr(line + 8, ' ');
                pthread_mutex_lock(&sv->mu);
                for (ewait_t *w = sv->ewaits; w; w = w->next)
                    if (w->rid == rid && !w->done) { w->done = w->failed = 1; snprintf(w->why, sizeof(w->why), "%s", sp ? sp + 1 : "it failed"); }
                pthread_cond_broadcast(&sv->ecv);
                pthread_mutex_unlock(&sv->mu);
            } else if (!strncmp(line, "down ", 5) || !strncmp(line, "downfail ", 9) || !strncmp(line, "up ", 3) || !strncmp(line, "upshort ", 8) ||
                       !strncmp(line, "upfail ", 7)) {
                warm_heard(sv, line);
            } else if (strncmp(line, "fatal ", 6) == 0) {
                fprintf(stderr, "aigearbox: the worker said: %s\n", line + 6);
            }
            continue;
        }
        if (sv->stopping) break;
        pthread_mutex_lock(&sv->mu);
        reap(sv, words, sizeof(words));
        if (sv->down || sv->warm_wait) {
            sv->state = "stopped";
            sv->down = sv->warm_wait = 0, sv->warm_rc = -1;
            snprintf(sv->warm_why, sizeof(sv->warm_why), "its worker %s", words);
            pthread_cond_broadcast(&sv->ecv);
            pthread_mutex_unlock(&sv->mu);
            break;
        }
        if (sv->ending) {
            sv->state = "stopped";
            ewaits_fail(sv, "stopped: whoever asked for it hung up");
            pthread_mutex_unlock(&sv->mu);
            break;
        }
        ewaits_fail(sv, "the worker ended while it read the input; ask again");
        sv->restarts++;
        sv->state = "loading";
        int live = 0;
        for (sreq_t *r = sv->reqs; r; r = r->next) live++;
        pthread_mutex_unlock(&sv->mu);
        fprintf(stderr, "aigearbox: the worker %s with %d requests not yet ended; starting it again, the model placed the same, the "
                        "requests run again from their start\n", words, live);
        pthread_mutex_lock(&sv->mu);
        for (sreq_t **pp = &sv->reqs; *pp;) {
            sreq_t *r = *pp;
            if (++r->tries >= 3) {
                *pp = r->next;
                pthread_mutex_unlock(&sv->mu);
                r->on_end(AG_SUP_FAILED, "the request ended the worker three times; it is refused", r->ud);
                free_req(r);
                pthread_mutex_lock(&sv->mu);
                pp = &sv->reqs;
                continue;
            }
            pp = &r->next;
        }
        pthread_mutex_unlock(&sv->mu);
        if (start_again(sv, inner, sizeof(inner)) != 0) {
            pthread_mutex_lock(&sv->mu);
            sreq_t *all = sv->reqs;
            sv->reqs = NULL;
            sv->state = sv->stopping ? "stopped" : "failed";
            pthread_mutex_unlock(&sv->mu);
            for (sreq_t *r = all, *n; r; r = n) {
                n = r->next;
                r->on_end(AG_SUP_FAILED, inner, r->ud);
                free_req(r);
            }
            if (sv->stopping) break;
            continue;
        }
        pthread_mutex_lock(&sv->mu);
        if (sv->stopping) { pthread_mutex_unlock(&sv->mu); break; }
        (void)write_all(sv->fd, "hold\n", 5);
        for (sreq_t *r = sv->reqs; r; r = r->next) send_ask(sv, r);
        if (!sv->holding) (void)write_all(sv->fd, "go\n", 3);
        sv->state = "ready";
        pthread_mutex_unlock(&sv->mu);
    }
    return NULL;
}

ag_supervisor *ag_supervisor_start(const ag_worker_config *cfg, char *why, size_t why_len) {
    return ag_supervisor_start2(cfg, NULL, why, why_len);
}

ag_supervisor *ag_supervisor_start2(const ag_worker_config *cfg, size_t *card_short, char *why, size_t why_len) {
    if (card_short) *card_short = 0;
    ag_supervisor *sv = calloc(1, sizeof(*sv));
    if (!sv) { ag_say(why, why_len, "no memory for the supervisor"); return NULL; }
    sv->cfg = *cfg;
    sv->fd = -1;
    sv->pid = -1;
    sv->next_rid = 1;
    pthread_mutex_init(&sv->mu, NULL), pthread_mutex_init(&sv->job, NULL);
    pthread_cond_init(&sv->ecv, NULL);
    sv->hears = ag_hear_family_of(cfg->model) != NULL;
    sv->speaks = ag_speak_family_of(cfg->model) != NULL;
    sv->paints = ag_paint_family_of(cfg->model) != NULL;
    sv->composes = ag_compose_family_of(cfg->model) != NULL;
    sv->separates = ag_separate_family_of(cfg->model) != NULL;
    sv->films = ag_film_family_of(cfg->model) != NULL;
    sv->lipsyncs = ag_lips_family_of(cfg->model) != NULL;
    sv->vocab = sv->hears || sv->speaks || sv->paints || sv->composes || sv->films || sv->separates || sv->lipsyncs ? NULL : ag_model_open(cfg->model, why, why_len);
    const int embedding = sv->vocab && (sv->vocab->embedding || ag_decider_is(sv->vocab));
    sv->chat = sv->vocab && !embedding ? ag_chat_for_model_ollama(sv->vocab, cfg->chat_template, cfg->ollama_template, cfg->ollama_renderer,
                                                                     cfg->ollama_parser, cfg->ollama_thinks, why, why_len) : NULL;
    if ((!sv->hears && !sv->speaks && !sv->paints && !sv->composes && !sv->films && !sv->separates && !sv->lipsyncs && (!sv->vocab || (!sv->chat && !embedding))) ||
        spawn(sv, why, why_len) != 0) {
        if (card_short) *card_short = sv->card_short;
        if (sv->chat) ag_chat_free(sv->chat);
        if (sv->vocab) ag_model_close(sv->vocab);
        free(sv);
        return NULL;
    }
    sv->state = "ready";
    sv->reader_on = pthread_create(&sv->reader, NULL, reader_main, sv) == 0;
    return sv;
}

const ag_model *ag_supervisor_model(const ag_supervisor *sv) { return sv->vocab; }
int ag_supervisor_hears(const ag_supervisor *sv) { return sv->hears; }
int ag_supervisor_speaks(const ag_supervisor *sv) { return sv->speaks; }
int ag_supervisor_paints(const ag_supervisor *sv) { return sv->paints; }
int ag_supervisor_composes(const ag_supervisor *sv) { return sv->composes; }
int ag_supervisor_separates(const ag_supervisor *sv) { return sv->separates; }
int ag_supervisor_films(const ag_supervisor *sv) { return sv->films; }
int ag_supervisor_lipsyncs(const ag_supervisor *sv) { return sv->lipsyncs; }
const ag_chat *ag_supervisor_chat(const ag_supervisor *sv) { return sv->chat; }
int ag_supervisor_slots(const ag_supervisor *sv) { return sv->n_slots; }

long ag_supervisor_submit(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                          const ag_sampling *sp, ag_on_word on_word, ag_on_end on_end, void *ud, char *why, size_t why_len) {
    return ag_supervisor_submit_ex(sv, ids, n_ids, starts, n_starts, n_predict, sp, on_word, on_end, NULL, ud, why, why_len);
}

long ag_supervisor_submit_ex(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                             const ag_sampling *sp, ag_on_word on_word, ag_on_end on_end, void (*on_cached)(int cached, void *ud),
                             void *ud, char *why, size_t why_len) {
    return ag_supervisor_submit_media(sv, ids, n_ids, starts, n_starts, n_predict, sp, NULL, 0, on_word, on_end, on_cached, ud, why, why_len);
}

long ag_supervisor_submit_media(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                                const ag_sampling *sp, const ag_media *media, int n_media, ag_on_word on_word, ag_on_end on_end,
                                void (*on_cached)(int cached, void *ud), void *ud, char *why, size_t why_len) {
    return ag_supervisor_submit_full(sv, ids, n_ids, starts, n_starts, n_predict, sp, media, n_media, NULL, on_word, on_end, on_cached, ud, why,
                                     why_len);
}

static char *media_blob(const ag_media *media, int n_media, size_t *len);
long ag_supervisor_submit_full(ag_supervisor *sv, const int32_t *ids, int n_ids, const int *starts, int n_starts, int n_predict,
                               const ag_sampling *sp, const ag_media *media, int n_media, const ag_ask_grammar *gr, ag_on_word on_word,
                               ag_on_end on_end, void (*on_cached)(int cached, void *ud), void *ud, char *why, size_t why_len) {
    sreq_t *r = calloc(1, sizeof(*r));
    if (r && gr && gr->gbnf && gr->len) {
        r->gbnf = malloc(gr->len);
        if (r->gbnf) memcpy(r->gbnf, gr->gbnf, gr->len), r->gbnf_len = gr->len;
        if (gr->n_prefill > 0 && (r->prefill = malloc(sizeof(int32_t) * (size_t)gr->n_prefill)))
            memcpy(r->prefill, gr->prefill, sizeof(int32_t) * (size_t)gr->n_prefill), r->n_prefill = gr->n_prefill;
        r->lazy = gr->lazy;
        if (gr->patterns_len && (r->patterns = malloc(gr->patterns_len))) memcpy(r->patterns, gr->patterns, gr->patterns_len), r->patterns_len = gr->patterns_len;
        if (gr->n_trigger_tokens > 0 && (r->trig = malloc(sizeof(int32_t) * (size_t)gr->n_trigger_tokens)))
            memcpy(r->trig, gr->trigger_tokens, sizeof(int32_t) * (size_t)gr->n_trigger_tokens), r->n_trig = gr->n_trigger_tokens;
    }
    if (r && n_media > 0) {
        size_t total = 0;
        r->media = media_blob(media, n_media, &total);
        r->media_len = r->media ? total : 0;
        r->n_media = r->media ? n_media : 0;
    }
    if (!r || !(r->ids = malloc(sizeof(int32_t) * (size_t)(n_ids > 0 ? n_ids : 1))) ||
        !(r->starts = malloc(sizeof(int) * (size_t)(n_starts > 0 ? n_starts : 1)))) {
        if (r) free_req(r);
        ag_say(why, why_len, "no memory for the request");
        return -1;
    }
    memcpy(r->ids, ids, sizeof(int32_t) * (size_t)n_ids);
    if (n_starts) memcpy(r->starts, starts, sizeof(int) * (size_t)n_starts);
    r->n_ids = n_ids;
    r->n_starts = n_starts;
    r->n_predict = n_predict;
    if (sp) {
        r->sampled = 1;
        r->sp = *sp;
        if (r->sp.seed == AG_SEED_RANDOM) {
            uint32_t seed = 0;
            if (getrandom(&seed, sizeof(seed), 0) != (ssize_t)sizeof(seed)) seed = (uint32_t)time(NULL);
            r->sp.seed = seed == AG_SEED_RANDOM ? 1 : seed;
        }
    }
    r->on_word = on_word;
    r->on_end = on_end;
    r->on_cached = on_cached;
    r->ud = ud;
    pthread_mutex_lock(&sv->mu);
    r->rid = sv->next_rid++;
    r->next = sv->reqs;
    sv->reqs = r;
    const long rid = r->rid;
    if (sv->fd >= 0 && strcmp(sv->state, "ready") == 0) send_ask(sv, r);
    pthread_mutex_unlock(&sv->mu);
    return rid;
}

void ag_supervisor_hold(ag_supervisor *sv) {
    pthread_mutex_lock(&sv->mu);
    sv->holding = 1;
    if (sv->fd >= 0 && strcmp(sv->state, "ready") == 0) (void)write_all(sv->fd, "hold\n", 5);
    pthread_mutex_unlock(&sv->mu);
}

void ag_supervisor_go(ag_supervisor *sv) {
    pthread_mutex_lock(&sv->mu);
    sv->holding = 0;
    if (sv->fd >= 0 && strcmp(sv->state, "ready") == 0) (void)write_all(sv->fd, "go\n", 3);
    pthread_mutex_unlock(&sv->mu);
}

int ag_supervisor_read_so_far(ag_supervisor *sv, long rid, int *done, int *total) {
    pthread_mutex_lock(&sv->mu);
    const sreq_t *r = find_req(sv, rid);
    if (r) *done = r->read_done, *total = r->read_total;
    pthread_mutex_unlock(&sv->mu);
    return r ? 0 : -1;
}

void ag_supervisor_cancel(ag_supervisor *sv, long rid) {
    sreq_t *gone = NULL;
    pthread_mutex_lock(&sv->mu);
    if (find_req(sv, rid)) {
        if (sv->fd >= 0 && strcmp(sv->state, "ready") == 0) {
            char line[64];
            const int k = snprintf(line, sizeof(line), "cancel %ld\n", rid);
            (void)write_all(sv->fd, line, (size_t)k);
        } else {
            gone = take_req(sv, rid);
        }
    }
    pthread_mutex_unlock(&sv->mu);
    if (gone) {
        gone->on_end(AG_SUP_CANCELLED, "", gone->ud);
        free_req(gone);
    }
}

typedef struct {
    void (*on_token)(int32_t, void *);
    void *ud;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int done, why;
    char words[512];
} wait_t;

static void a_on_word(int32_t id, void *ud) {
    wait_t *w = ud;
    w->on_token(id, w->ud);
}

static void a_on_end(int why, const char *words, void *ud) {
    wait_t *w = ud;
    pthread_mutex_lock(&w->mu);
    w->done = 1;
    w->why = why;
    snprintf(w->words, sizeof(w->words), "%s", words ? words : "");
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

int ag_supervisor_answer(ag_supervisor *sv, const char *request, size_t request_len, int n_predict,
                         void (*on_token)(int32_t id, void *ud), void *ud, char *why, size_t why_len) {
    char *prompt = NULL;
    size_t plen = 0;
    if (ag_chat_render(sv->chat, request, request_len, &prompt, &plen, why, why_len) != 0) return -1;
    const int n_ids = ag_tokenize(sv->vocab, prompt, plen, 1, NULL, 0, why, why_len);
    if (n_ids <= 0) { free(prompt); return -1; }
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)n_ids);
    int *starts = malloc(sizeof(int) * (size_t)n_ids);
    ag_tokenize(sv->vocab, prompt, plen, 1, ids, n_ids, why, why_len);
    free(prompt);
    const int n_starts = ag_chat_user_starts(sv->chat, ids, n_ids, starts, n_ids);
    wait_t w = {.on_token = on_token, .ud = ud};
    pthread_mutex_init(&w.mu, NULL);
    pthread_cond_init(&w.cv, NULL);
    const long rid = ag_supervisor_submit(sv, ids, n_ids, starts, n_starts, n_predict, NULL, a_on_word, a_on_end, &w, why, why_len);
    free(ids);
    free(starts);
    if (rid < 0) return -1;
    pthread_mutex_lock(&w.mu);
    while (!w.done) pthread_cond_wait(&w.cv, &w.mu);
    pthread_mutex_unlock(&w.mu);
    pthread_mutex_destroy(&w.mu);
    pthread_cond_destroy(&w.cv);
    if (w.why == AG_SUP_FAILED) {
        ag_say(why, why_len, "%s", w.words);
        return -1;
    }
    return 0;
}

const char *ag_supervisor_state(const ag_supervisor *sv) { return sv->state; }
const ag_worker_config *ag_supervisor_config(const ag_supervisor *sv) { return &sv->cfg; }

static int warm_ask(ag_supervisor *sv, const char *cmd, int wait_s, char *why, size_t why_len) {
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        ag_say(why, why_len, "its worker is not there (%s)", sv->state);
        return -1;
    }
    sv->warm_wait = 1, sv->warm_rc = -1;
    if (write_all(sv->fd, cmd, strlen(cmd)) != 0) {
        sv->warm_wait = 0;
        ag_say(why, why_len, "its worker is gone");
        return -1;
    }
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += wait_s;
    while (sv->warm_wait)
        if (pthread_cond_timedwait(&sv->ecv, &sv->mu, &until) == ETIMEDOUT) break;
    if (sv->warm_wait) {
        sv->warm_wait = 0;
        ag_say(why, why_len, "its worker did not answer in %d s", wait_s);
        return -1;
    }
    if (sv->warm_rc != 0) ag_say(why, why_len, "%s", sv->warm_why);
    return sv->warm_rc;
}

int ag_supervisor_down(ag_supervisor *sv, size_t *copied, size_t *let_go, size_t *kept, double *secs, char *why, size_t why_len) {
    pthread_mutex_lock(&sv->mu);
    int rc = -1;
    if (sv->reqs || sv->ewaits) ag_say(why, why_len, "it has requests not yet ended");
    else rc = warm_ask(sv, "down\n", 300, why, why_len);
    *copied = rc == 0 ? sv->warm_a : 0, *let_go = rc == 0 ? sv->warm_b : 0, *kept = rc == 0 ? sv->warm_c : 0;
    *secs = rc == 0 ? sv->warm_ms / 1000.0 : 0;
    pthread_mutex_unlock(&sv->mu);
    return rc;
}

int ag_supervisor_up(ag_supervisor *sv, size_t promised, size_t *short_bytes, double *secs, char *why, size_t why_len) {
    char cmd[48];
    snprintf(cmd, sizeof(cmd), "up %zu\n", promised);
    pthread_mutex_lock(&sv->mu);
    const int rc = warm_ask(sv, cmd, 300, why, why_len);
    *short_bytes = rc == 1 ? sv->warm_a : 0;
    *secs = rc == 0 ? sv->warm_ms / 1000.0 : 0;
    pthread_mutex_unlock(&sv->mu);
    return rc;
}
int ag_supervisor_restarts(const ag_supervisor *sv) { return sv->restarts; }
const ag_place *ag_supervisor_place(const ag_supervisor *sv) { return &sv->place; }

void ag_supervisor_end_now(ag_supervisor *sv) {
    if (!sv) return;
    pthread_mutex_lock(&sv->mu);
    sv->ending = 1;
    if (sv->pid > 0) kill(sv->pid, SIGKILL);
    pthread_mutex_unlock(&sv->mu);
}

void ag_supervisor_stop(ag_supervisor *sv) {
    if (!sv) return;
    pthread_mutex_lock(&sv->mu);
    sv->stopping = 1;
    if (sv->pid > 0) kill(sv->pid, SIGTERM);
    if (sv->fd >= 0) shutdown(sv->fd, SHUT_RDWR);
    pthread_mutex_unlock(&sv->mu);
    if (sv->reader_on) pthread_join(sv->reader, NULL);
    char words[128];
    reap(sv, words, sizeof(words));
    for (sreq_t *r = sv->reqs, *n; r; r = n) {
        n = r->next;
        free_req(r);
    }
    if (sv->chat) ag_chat_free(sv->chat);
    if (sv->vocab) ag_model_close(sv->vocab);
    pthread_mutex_destroy(&sv->mu), pthread_mutex_destroy(&sv->job);
    free(sv);
}

int ag_supervisor_embed(ag_supervisor *sv, const int32_t *ids, int n, float *out, int max, int *dim, char *why, size_t why_len) {
    ewait_t w = {0};
    w.out = out, w.max = max;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to make embeddings (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[64];
    const int k = snprintf(head, sizeof(head), "embed %ld %d\n", w.rid, n);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    *dim = w.dim;
    return 0;
}

int ag_supervisor_joint(ag_supervisor *sv, const int32_t *ids, const int32_t *order, int n, const ag_media *media, int n_media, float *out, int max,
                        int *n_out, char *why, size_t why_len) {
    size_t blen = 0;
    char *blob = n_media > 0 ? media_blob(media, n_media, &blen) : NULL;
    if (n_media > 0 && !blob) { ag_say(why, why_len, "no memory for the decision's pictures"); return -1; }
    ewait_t w = {0};
    w.out = out, w.max = max;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        free(blob);
        ag_say(why, why_len, "the model is not ready to answer a decision (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[96];
    const int k = snprintf(head, sizeof(head), "joint %ld %d %d\n", w.rid, n, n_media);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n) != 0 ||
        write_all(sv->fd, order, sizeof(int32_t) * (size_t)n) != 0 || (blen && write_all(sv->fd, blob, blen) != 0))
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    free(blob);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    *n_out = w.dim;
    return 0;
}

int ag_supervisor_embed_media(ag_supervisor *sv, const int32_t *ids, int n, const ag_media *media, int n_media, float *out, int max, int *dim,
                              char *why, size_t why_len) {
    if (n_media <= 0) return ag_supervisor_embed(sv, ids, n, out, max, dim, why, why_len);
    size_t blen = 0;
    char *blob = media_blob(media, n_media, &blen);
    if (!blob) { ag_say(why, why_len, "no memory for the embedding's media"); return -1; }
    ewait_t w = {0};
    w.out = out, w.max = max;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        free(blob);
        ag_say(why, why_len, "the model is not ready to make embeddings (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[96];
    const int k = snprintf(head, sizeof(head), "embedm %ld %d %d\n", w.rid, n, n_media);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n) != 0 || write_all(sv->fd, blob, blen) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    free(blob);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    *dim = w.dim;
    return 0;
}

static char *media_blob(const ag_media *media, int n_media, size_t *len) {
    size_t total = 0;
    for (int i = 0; i < n_media; i++)
        total += 10 * sizeof(int32_t) + sizeof(uint64_t) +
                 (media[i].snd ? sizeof(float) * (size_t)media[i].snd->n
                               : sizeof(float) * 3 * (size_t)media[i].pic->width * media[i].pic->height * (size_t)(media[i].pic->parts > 1 ? media[i].pic->parts : 1));
    char *blob = malloc(total ? total : 1), *o = blob;
    for (int i = 0; o && i < n_media; i++) {
        if (media[i].snd) {
            const ag_sound_piece *snd = media[i].snd;
            const int32_t hdr[10] = {media[i].start, media[i].n_tokens, media[i].n_pos, 0, 0, snd->n, 0, 0, 1, 0};
            memcpy(o, hdr, sizeof(hdr)), o += sizeof(hdr);
            memcpy(o, &snd->hash, sizeof(snd->hash)), o += sizeof(snd->hash);
            memcpy(o, snd->samples, sizeof(float) * (size_t)snd->n), o += sizeof(float) * (size_t)snd->n;
            continue;
        }
        const ag_picture *pic = media[i].pic;
        const int32_t hdr[10] = {media[i].start, media[i].n_tokens, media[i].n_pos, pic->nx, pic->ny, pic->width, pic->height, pic->plain, 0, pic->parts};
        memcpy(o, hdr, sizeof(hdr)), o += sizeof(hdr);
        memcpy(o, &pic->hash, sizeof(pic->hash)), o += sizeof(pic->hash);
        const size_t nb = sizeof(float) * 3 * (size_t)pic->width * pic->height * (size_t)(pic->parts > 1 ? pic->parts : 1);
        memcpy(o, pic->pixels, nb), o += nb;
    }
    *len = total;
    return blob;
}

int ag_supervisor_score_media(ag_supervisor *sv, const int32_t *ids, int n_ids, const ag_media *media, int n_media, const int32_t *cand, int n_cand,
                              float *out, char *why, size_t why_len) {
    if (n_media <= 0) return ag_supervisor_score(sv, ids, n_ids, cand, n_cand, out, why, why_len);
    size_t blen = 0;
    char *blob = media_blob(media, n_media, &blen);
    if (!blob) { ag_say(why, why_len, "no memory for the decision's pictures"); return -1; }
    ewait_t w = {0};
    w.out = out, w.max = n_cand;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        free(blob);
        ag_say(why, why_len, "the model is not ready to answer a decision (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[96];
    const int k = snprintf(head, sizeof(head), "scorem %ld %d %d %d\n", w.rid, n_ids, n_cand, n_media);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n_ids) != 0 ||
        write_all(sv->fd, cand, sizeof(int32_t) * (size_t)n_cand) != 0 || write_all(sv->fd, blob, blen) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    free(blob);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    if (w.dim != n_cand) { ag_say(why, why_len, "the worker answered %d logits for %d candidates", w.dim, n_cand); return -1; }
    return 0;
}

int ag_supervisor_decide(ag_supervisor *sv, const int32_t *ids, int n_ids, const ag_media *media, int n_media, const int32_t *markers, int n_markers,
                         int column, float *out, char *why, size_t why_len) {
    size_t blen = 0;
    char *blob = n_media > 0 ? media_blob(media, n_media, &blen) : NULL;
    if (n_media > 0 && !blob) { ag_say(why, why_len, "no memory for the decision's media"); return -1; }
    ewait_t w = {0};
    w.out = out, w.max = n_markers;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        free(blob);
        ag_say(why, why_len, "the model is not ready to answer a decision (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[128];
    const int k = snprintf(head, sizeof(head), "decide %ld %d %d %d %d\n", w.rid, n_ids, n_markers, column, n_media);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n_ids) != 0 ||
        write_all(sv->fd, markers, sizeof(int32_t) * (size_t)n_markers) != 0 || (blen && write_all(sv->fd, blob, blen) != 0))
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    free(blob);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    if (w.dim != n_markers) { ag_say(why, why_len, "the worker answered %d scores for %d options", w.dim, n_markers); return -1; }
    return 0;
}

int ag_supervisor_score(ag_supervisor *sv, const int32_t *ids, int n_ids, const int32_t *cand, int n_cand, float *out, char *why, size_t why_len) {
    ewait_t w = {0};
    w.out = out, w.max = n_cand;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to answer a decision (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[80];
    const int k = snprintf(head, sizeof(head), "score %ld %d %d\n", w.rid, n_ids, n_cand);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n_ids) != 0 ||
        write_all(sv->fd, cand, sizeof(int32_t) * (size_t)n_cand) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    if (w.dim != n_cand) { ag_say(why, why_len, "the worker answered %d logits for %d candidates", w.dim, n_cand); return -1; }
    return 0;
}

int ag_supervisor_hear(ag_supervisor *sv, const float *pcm, int n, const ag_hear_ask *ask, char **heard, size_t *heard_len, char *why, size_t why_len) {
    ewait_t w = {0};
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to hear (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[128];
    const int k = snprintf(head, sizeof(head), "hear %ld %d %d %.6f %s\n", w.rid, n, ask && ask->translate ? 1 : 0,
                           ask ? (double)ask->temperature : 0.0, ask && ask->language[0] ? ask->language : "-");
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, pcm, sizeof(float) * (size_t)n) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { free(w.heard); ag_say(why, why_len, "%s", w.why); return -1; }
    *heard = w.heard, *heard_len = w.heard_len;
    return 0;
}

int ag_supervisor_talk(ag_supervisor *sv, const int32_t *ids, int n, const ag_talk_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ewait_t w = {0};
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to speak (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[200];
    const int k = snprintf(head, sizeof(head), "talk %ld %d %ld %lu %d\n", w.rid, n, ask && ask->temp >= 0.0f ? (long)lroundf(ask->temp * 1e6f) : -1L,
                           ask ? (unsigned long)ask->seed : 0UL, ask ? ask->max_frames : 0);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ids, sizeof(int32_t) * (size_t)n) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { free(w.pcm); ag_say(why, why_len, "%s", w.why); return -1; }
    out->pcm = w.pcm, out->n = w.pcm_n, out->rate = w.rate;
    return 0;
}

int ag_supervisor_speak(ag_supervisor *sv, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ewait_t w = {0};
    const size_t tn = text ? strlen(text) : 0;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to speak (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[200];
    const char *vo = ask ? ask->voice : "", *lg = ask ? ask->language : "";
    const size_t vn = strnlen(vo, 63), ln = strnlen(lg, 63);
    const int k = snprintf(head, sizeof(head), "speak %ld %zu %.6f %llu %zu %zu\n", w.rid, tn, ask ? (double)ask->speed : 1.0,
                           ask ? (unsigned long long)ask->seed : 0ULL, vn, ln);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, vo, vn) != 0 || write_all(sv->fd, lg, ln) != 0 || write_all(sv->fd, text ? text : "", tn) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { free(w.pcm); ag_say(why, why_len, "%s", w.why); return -1; }
    out->pcm = w.pcm, out->n = w.pcm_n, out->rate = w.rate;
    return 0;
}

int ag_supervisor_make_voice(ag_supervisor *sv, const unsigned char *rec, size_t rn, const char *name, const char *ref_text, int *frames, char *why,
                             size_t why_len) {
    ewait_t w = {0};
    const size_t nn = name ? strlen(name) : 0, tn = ref_text ? strlen(ref_text) : 0;
    if (!rn || rn > ((size_t)1 << 26) || !nn || nn > 63 || !tn || tn > ((size_t)1 << 20)) {
        ag_say(why, why_len, "a voice is made from a recording of at most 64 MB, a name of 1 to 63 characters and the words it says");
        return -1;
    }
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to make a voice (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[200];
    const int k = snprintf(head, sizeof(head), "voice %ld %zu %zu %zu\n", w.rid, rn, nn, tn);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, name, nn) != 0 || write_all(sv->fd, ref_text, tn) != 0 || write_all(sv->fd, rec, rn) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { ag_say(why, why_len, "%s", w.why); return -1; }
    *frames = w.pcm_n;
    return 0;
}

int ag_supervisor_paint(ag_supervisor *sv, const char *prompt, const ag_paint_ask *ask, ag_painted *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ewait_t w = {0};
    const size_t pn = prompt ? strlen(prompt) : 0;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to paint (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[200];
    const int pk = ask && ask->pics ? ask->n_pics : 0;
    const int k = snprintf(head, sizeof(head), "paint %ld %zu %d %d %d %llu %d %.4f\n", w.rid, pn, ask ? ask->width : 0, ask ? ask->height : 0,
                           ask ? ask->steps : 0, ask ? (unsigned long long)ask->seed : 0ULL, pk, ask ? ask->strength : 0.0);
    int lost = write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, prompt ? prompt : "", pn) != 0;
    for (int i = 0; i < pk && !lost; i++) {
        const int32_t wh[2] = {ask->pics[i].w, ask->pics[i].h};
        lost = write_all(sv->fd, wh, sizeof(wh)) != 0 || write_all(sv->fd, ask->pics[i].rgb, (size_t)wh[0] * (size_t)wh[1] * 3) != 0;
    }
    if (lost)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { free(w.rgb); ag_say(why, why_len, "%s", w.why); return -1; }
    out->rgb = w.rgb, out->width = w.pw, out->height = w.ph;
    return 0;
}

static int compose_now(ag_supervisor *sv, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    memset(out, 0, sizeof(*out));
    ewait_t w = {0};
    const char *lyr = ask && ask->lyrics ? ask->lyrics : "";
    const size_t cn = caption ? strlen(caption) : 0, ln = strlen(lyr);
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to compose (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[400];
    const int af = ask && ask->audio ? ask->audio_frames : 0;
    const char *parts = ask && ask->parts ? ask->parts : "";
    const size_t pn = strlen(parts);
    const int sf = ask && ask->style ? ask->style_frames : 0, ng = ask && ask->gaps > 0 && ask->gaps <= 3 ? ask->gaps : 0;
    long gm[6] = {0};
    for (int g = 0; g < ng; g++) gm[2 * g] = lroundf(ask->gap_from[g] * 1000.0f), gm[2 * g + 1] = lroundf(ask->gap_to[g] * 1000.0f);
    const int k = snprintf(head, sizeof(head), "compose %ld %zu %zu %ld %lld %d %ld %d %ld %ld %zu %d %d %ld %ld %ld %ld %ld %ld\n", w.rid, cn, ln,
                           ask ? (long)lroundf(ask->seconds * 1000.0f) : 0L, ask ? (long long)ask->seed : 42LL, ask ? ask->audio_mode : 0,
                           ask ? lroundf(ask->strength * 1e6f) : 0L, af, ask ? lroundf(ask->from * 1000.0f) : 0L, ask ? lroundf(ask->to * 1000.0f) : 0L, pn, sf,
                           ng, gm[0], gm[1], gm[2], gm[3], gm[4], gm[5]);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, caption ? caption : "", cn) != 0 || write_all(sv->fd, lyr, ln) != 0 ||
        write_all(sv->fd, parts, pn) != 0 || (af && write_all(sv->fd, ask->audio, sizeof(float) * 2 * (size_t)af) != 0) ||
        (sf && write_all(sv->fd, ask->style, sizeof(float) * 2 * (size_t)sf) != 0))
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { free(w.pcm); ag_say(why, why_len, "%s", w.why); return -1; }
    out->pcm = w.pcm, out->n = w.pcm_n, out->rate = w.rate, out->round = w.round;
    return 0;
}

int ag_supervisor_compose(ag_supervisor *sv, const char *caption, const ag_compose_ask *ask, ag_composed *out, char *why, size_t why_len) {
    pthread_mutex_lock(&sv->job);
    const int rc = compose_now(sv, caption, ask, out, why, why_len);
    pthread_mutex_unlock(&sv->job);
    return rc;
}

static int separate_now(ag_supervisor *sv, const float *song, int frames, int six, float **out, int *n_parts, char *names, size_t names_len,
                           char *why, size_t why_len) {
    *out = NULL, *n_parts = 0;
    ewait_t w = {0};
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to separate (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[96];
    const int k = snprintf(head, sizeof(head), "separate %ld %d %d\n", w.rid, frames, six ? 1 : 0);
    if (write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, song, sizeof(float) * 2 * (size_t)frames) != 0)
        w.done = w.failed = 1, snprintf(w.why, sizeof(w.why), "the worker could not be asked");
    while (!w.done) pthread_cond_wait(&sv->ecv, &sv->mu);
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == &w) { *pp = w.next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w.failed) { free(w.pcm); ag_say(why, why_len, "%s", w.why); return -1; }
    *out = w.pcm, *n_parts = w.rate;
    if (names && names_len) snprintf(names, names_len, "%s", w.parts);
    return 0;
}

int ag_supervisor_separate(ag_supervisor *sv, const float *song, int frames, int six, float **out, int *n_parts, char *names, size_t names_len, char *why, size_t why_len) {
    pthread_mutex_lock(&sv->job);
    const int rc = separate_now(sv, song, frames, six, out, n_parts, names, names_len, why, why_len);
    pthread_mutex_unlock(&sv->job);
    return rc;
}

static int film_wait(ag_supervisor *sv, ewait_t *w, int lost, void (*step)(void *ctx, int done, int of), void *ctx, unsigned char **mp4, size_t *len, char *why, size_t why_len) {
    if (lost) w->done = w->failed = 1, snprintf(w->why, sizeof(w->why), "the worker could not be asked");
    int said = 0;
    while (!w->done) {
        pthread_cond_wait(&sv->ecv, &sv->mu);
        if (step && w->film_done > said) {
            const int d = w->film_done, of = w->film_of;
            said = d;
            pthread_mutex_unlock(&sv->mu);
            step(ctx, d, of);
            pthread_mutex_lock(&sv->mu);
        }
    }
    for (ewait_t **pp = &sv->ewaits; *pp; pp = &(*pp)->next)
        if (*pp == w) { *pp = w->next; break; }
    pthread_mutex_unlock(&sv->mu);
    if (w->failed) { free(w->film); ag_say(why, why_len, "%s", w->why); return -1; }
    *mp4 = w->film, *len = w->film_n;
    return 0;
}

static int film_now(ag_supervisor *sv, const char *prompt, const ag_film_ask *ask, unsigned char **mp4, size_t *len, char *why,
                       size_t why_len) {
    *mp4 = NULL, *len = 0;
    ewait_t w = {0};
    const size_t pn = prompt ? strlen(prompt) : 0;
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to film (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[240];
    const int pk = ask && ask->pics ? ask->n_pics : 0;
    const int k = snprintf(head, sizeof(head), "film %ld %zu %d %d %d %d %lld %d\n", w.rid, pn, ask ? ask->width : 0, ask ? ask->height : 0,
                           ask ? ask->frames : 0, ask ? ask->fps : 0, ask ? (long long)ask->seed : 42LL, pk);
    int lost = write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, prompt ? prompt : "", pn) != 0;
    for (int i = 0; i < pk && !lost; i++) {
        const int32_t whf[3] = {ask->pics[i].w, ask->pics[i].h, ask->pics[i].frame};
        lost = write_all(sv->fd, whf, sizeof(whf)) != 0 || write_all(sv->fd, ask->pics[i].rgb, (size_t)whf[0] * (size_t)whf[1] * 3) != 0;
    }
    return film_wait(sv, &w, lost, ask ? ask->step : NULL, ask ? ask->ctx : NULL, mp4, len, why, why_len);
}

int ag_supervisor_film(ag_supervisor *sv, const char *prompt, const ag_film_ask *ask, unsigned char **mp4, size_t *len, char *why, size_t why_len) {
    pthread_mutex_lock(&sv->job);
    const int rc = film_now(sv, prompt, ask, mp4, len, why, why_len);
    pthread_mutex_unlock(&sv->job);
    return rc;
}

static int lips_now(ag_supervisor *sv, const ag_lips_ask *ask, unsigned char **mp4, size_t *len, char *why, size_t why_len) {
    *mp4 = NULL, *len = 0;
    ewait_t w = {0};
    pthread_mutex_lock(&sv->mu);
    if (sv->fd < 0 || strcmp(sv->state, "ready") != 0) {
        pthread_mutex_unlock(&sv->mu);
        ag_say(why, why_len, "the model is not ready to sync lips (%s)", sv->state);
        return -1;
    }
    w.rid = sv->next_rid++;
    w.next = sv->ewaits;
    sv->ewaits = &w;
    char head[200];
    const int k = snprintf(head, sizeof(head), "lips %ld %zu %zu %d %llu %d %d\n", w.rid, ask->film_len, ask->voice_len, ask->steps, ask->seed, ask->face, ask->test);
    const int lost = write_all(sv->fd, head, (size_t)k) != 0 || write_all(sv->fd, ask->film, ask->film_len) != 0 || write_all(sv->fd, ask->voice, ask->voice_len) != 0;
    return film_wait(sv, &w, lost, ask->step, ask->ctx, mp4, len, why, why_len);
}

int ag_supervisor_lips(ag_supervisor *sv, const ag_lips_ask *ask, unsigned char **mp4, size_t *len, char *why, size_t why_len) {
    pthread_mutex_lock(&sv->job);
    const int rc = lips_now(sv, ask, mp4, len, why, why_len);
    pthread_mutex_unlock(&sv->job);
    return rc;
}
