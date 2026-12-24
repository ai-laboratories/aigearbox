#define _GNU_SOURCE
#include "aigearbox/lips.h"
#include "aigearbox/separate.h"
#include "aigearbox/server.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>

#include "aigearbox/chat.h"
#include "aigearbox/clef.h"
#include "aigearbox/embed.h"
#include "aigearbox/grammar.h"
#include "aigearbox/http.h"
#include "aigearbox/sample.h"
#include "aigearbox/sched.h"
#include "aigearbox/vision.h"
#include "aigearbox/audio.h"
#include "aigearbox/hear.h"
#include "aigearbox/speak.h"
#include "aigearbox/talk.h"
#include "aigearbox/sound.h"
#include "fetch.h"
#include "jinja.h"
#include "autoparser.h"
#include "chat_reader.h"
#include "direct_calls.h"
#include "card_share.h"
#include "library.h"
#include "offers.h"
#include "licences.h"
#include "limitations.h"
#include "positions.h"
#include "run.h"
#include "tools.h"
#include "aigearbox/agent.h"
#include "model_internal.h"
#include "ollama_parse.h"

#define AIGEARBOX_VERSION "0.1.0"

enum { ST_PLACING = 0, ST_READY = 1, ST_UNLOADED = 2, ST_REFUSED = -1 };

typedef struct srv srv_t;
typedef struct server server_t;
struct srv {
    server_t *SV;
    ag_entry e;
    ag_serve_config cfg;
    char id[256], oname[300];
    ag_supervisor *sv;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int more;
    int testing;
    int state, active, want_unload, ending;
    int waiting;
    long long line_ns;
    char why[1024];
    long long loaded_ns;
    char *tmpl;
    char *otmpl;
    char *osystem;
    int sees;
    int listens;
    const ag_family_defaults *fam, *fam_think;
    int hears;
    const char *hear_family;
    int speaks;
    int talks;
    int paints;
    int composes;
    int separates;
    const char *compose_family;
    int films;
    int lipsyncs;
    ag_vision_facts vf;
    ag_audio_facts af;
    long long used_ns;
    int leaving;
    size_t owed;
    long long gone_ns;
    int looked;
    int no_evict;
    int exact;
    ag_supervisor *warm;
    size_t warm_bytes;
    ag_worker_config warm_cfg;
    srv_t *next;
};

struct server {
    ag_serve_config cfg;
    ag_library *lib;
    pthread_mutex_t mu;
    pthread_mutex_t place_mu;
    int moves;
    srv_t *models;
    int port;
    int mosaic;
    pthread_mutex_t mosaic_mu;
    int home_pending;
    char mosaic_home[256];
    volatile int home_soon;
    double wait_jobs, wait_runs;
    double turn_s;
    int warm;
};

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int s) { (void)s; g_stop = 1; }

static long long now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void rfc3339(char out[40], time_t sec, long nsec) {
    struct tm tm;
    gmtime_r(&sec, &tm);
    char base[24], frac[12] = "";
    strftime(base, sizeof(base), "%Y-%m-%dT%H:%M:%S", &tm);
    if (nsec) {
        snprintf(frac, sizeof(frac), ".%09ld", nsec);
        for (size_t n = strlen(frac); n > 1 && frac[n - 1] == '0'; n--) frac[n - 1] = 0;
    }
    snprintf(out, 40, "%s%sZ", base, frac);
}

static void random_from(char *out, int n, const char *al, int al_n) {
    unsigned char b[64];
    if (getrandom(b, (size_t)n, 0) != (ssize_t)n)
        for (int i = 0; i < n; i++) b[i] = (unsigned char)rand();
    for (int i = 0; i < n; i++) out[i] = al[b[i] % al_n];
    out[n] = 0;
}

static void uuid4(char out[37]) {
    unsigned char b[16];
    if (getrandom(b, sizeof(b), 0) != (ssize_t)sizeof(b))
        for (int i = 0; i < 16; i++) b[i] = (unsigned char)rand();
    b[6] = (unsigned char)((b[6] & 0x0f) | 0x40);
    b[8] = (unsigned char)((b[8] & 0x3f) | 0x80);
    snprintf(out, 37, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5], b[6],
             b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

static void send_json(ag_http_res *res, int status, jarena *a, const jv *v) {
    size_t n = 0;
    char *s = jv_dump(a, v, &n);
    ag_http_send(res, status, "application/json", s, n);
}

static jv *error_json(jarena *a, int status, const char *message, const char *type) {
    jv *e = jv_map(a), *o = jv_map(a);
    jv_set(a, e, "code", jv_int(a, status));
    jv_set(a, e, "message", jv_str(a, message, strlen(message)));
    jv_set(a, e, "type", jv_str(a, type, strlen(type)));
    jv_set(a, o, "error", e);
    return o;
}

static void send_error(ag_http_res *res, int status, const char *message, const char *type) {
    jarena *a = jarena_new();
    send_json(res, status, a, error_json(a, status, message, type));
    jarena_free(a);
}

static int is_str(const jv *v) { return v && v->t == J_STR; }
static int num_of(const jv *v, double *out) {
    if (!v) return 0;
    if (v->t == J_INT) { *out = (double)v->u.i; return 1; }
    if (v->t == J_FLOAT) { *out = v->u.f; return 1; }
    return 0;
}
static int str_is(const jv *v, const char *s) { return is_str(v) && v->u.s.n == strlen(s) && memcmp(v->u.s.s, s, v->u.s.n) == 0; }

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int32_t *ids;
    int n, cap, read, ended, why, cached;
    long long first_ns;
    char words[512];
} feed_t;

static void f_word(int32_t id, void *ud) {
    feed_t *f = ud;
    pthread_mutex_lock(&f->mu);
    if (f->n == f->cap) {
        f->cap = f->cap ? f->cap * 2 : 256;
        f->ids = realloc(f->ids, sizeof(int32_t) * (size_t)f->cap);
    }
    if (f->n == 0) f->first_ns = now_ns();
    f->ids[f->n++] = id;
    pthread_cond_signal(&f->cv);
    pthread_mutex_unlock(&f->mu);
}

static void f_cached(int cached, void *ud) { ((feed_t *)ud)->cached = cached; }

static void f_end(int why, const char *words, void *ud) {
    feed_t *f = ud;
    pthread_mutex_lock(&f->mu);
    f->ended = 1;
    f->why = why;
    if (f->n == 0) f->first_ns = now_ns();
    snprintf(f->words, sizeof(f->words), "%s", words ? words : "");
    pthread_cond_signal(&f->cv);
    pthread_mutex_unlock(&f->mu);
}

static int f_next(feed_t *f, int32_t *id) {
    pthread_mutex_lock(&f->mu);
    while (f->read == f->n && !f->ended) pthread_cond_wait(&f->cv, &f->mu);
    const int got = f->read < f->n;
    if (got) *id = f->ids[f->read++];
    pthread_mutex_unlock(&f->mu);
    return got;
}

typedef struct {
    char *s;
    size_t n, cap;
} buf_t;

static void b_add(buf_t *b, const char *s, size_t n) {
    if (n > ((size_t)1 << 40)) return;
    if (b->n + n + 1 > b->cap) {
        size_t c = b->cap ? b->cap : 256;
        while (c < b->n + n + 1) c *= 2;
        b->s = realloc(b->s, c);
        b->cap = c;
    }
    if (n) memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}

static int sse_data(ag_http_res *res, const char *js, size_t n) {
    buf_t ev = {0};
    b_add(&ev, "data: ", 6), b_add(&ev, js, n), b_add(&ev, "\n\n", 2);
    const int rc = ag_http_stream_write(res, ev.s, ev.n);
    free(ev.s);
    return rc;
}

static int sse_done(ag_http_res *res) { return ag_http_stream_write(res, "data: [DONE]\n\n", 14); }

static void sse_error(ag_http_res *res, int status, const char *message, const char *type) {
    jarena *a = jarena_new();
    size_t n = 0;
    const char *js = jv_dump(a, error_json(a, status, message, type), &n);
    sse_data(res, js, n);
    jarena_free(a);
}

enum { K_NONE = 0, K_REASONING = AG_READ_REASONING, K_CONTENT = AG_READ_CONTENT };

static void *place_main(void *arg);
static void keep_off(server_t *SV, const char *name);
static pthread_mutex_t pos_mu = PTHREAD_MUTEX_INITIALIZER;
static char pos_now[AG_N_POSITIONS][256];
static long long pos_stamp = -1;
static void positions_now(const server_t *SV, char out[AG_N_POSITIONS][256]);
static int same_name(const char *a, const char *b);
static int holds(const server_t *SV, const char *name, int k) {
    char pos[AG_N_POSITIONS][256];
    positions_now(SV, pos);
    return name && pos[k][0] && same_name(pos[k], name);
}

typedef struct { server_t *SV; double wait; } home_ask_t;
static void *home_back(void *arg);
static pthread_mutex_t test_mu;

static int same_name(const char *a, const char *b) {
    const size_t la = strlen(a), lb = strlen(b);
    if (!strcmp(a, b)) return 1;
    if (la == lb + 7 && !strncmp(a, b, lb) && !strcmp(a + lb, ":latest")) return 1;
    if (lb == la + 7 && !strncmp(b, a, la) && !strcmp(b + la, ":latest")) return 1;
    return 0;
}

static void mosaic_home_of(server_t *SV, char out[256]) {
    out[0] = 0;
    if (SV->mosaic_home[0]) { snprintf(out, 256, "%s", SV->mosaic_home); return; }
    char pos[AG_N_POSITIONS][256];
    positions_now(SV, pos);
    if (pos[0][0]) { snprintf(out, 256, "%s", pos[0]); return; }
    long long best = -1;
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) {
        pthread_mutex_lock(&o->mu);
        const int text = !(o->hears || o->speaks || o->paints || o->composes || o->films || o->separates || o->lipsyncs);
        if (text && o->used_ns > best) best = o->used_ns, snprintf(out, 256, "%s", o->id);
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_unlock(&SV->mu);
}

static _Thread_local int of_the_test;
static _Thread_local long *test_rid_out;

static int enter(srv_t *S, char *why, size_t why_len) {
    pthread_mutex_lock(&S->mu);
    S->waiting++;
    for (;;) {
        while ((S->testing && !of_the_test) || ((S->SV->mosaic || S->ending) && S->state == ST_READY && S->want_unload)) pthread_cond_wait(&S->cv, &S->mu);
        if (S->state == ST_UNLOADED) {
            S->state = ST_PLACING;
            pthread_t th;
            pthread_create(&th, NULL, place_main, S);
            pthread_detach(th);
        }
        while (S->state == ST_PLACING) pthread_cond_wait(&S->cv, &S->mu);
        if ((S->testing && !of_the_test) || S->state == ST_UNLOADED || ((S->SV->mosaic || S->ending) && S->state == ST_READY && S->want_unload)) continue;
        break;
    }
    S->waiting--;
    if (S->state != ST_READY) {
        snprintf(why, why_len, "%s", S->why);
        pthread_mutex_unlock(&S->mu);
        return -1;
    }
    S->active++;
    S->used_ns = now_ns();
    pthread_mutex_unlock(&S->mu);
    return 0;
}

#define WARM_MARGIN ((size_t)4 << 30)

static size_t memory_free_now(void) {
    size_t total = 0, avail = 0;
    return ag_memory(&total, &avail) == 0 ? avail : 0;
}

static int warm_kind(const srv_t *O) {
    return O->sv && !O->testing && !O->hears && !O->speaks && !O->paints && !O->composes && !O->films && !O->separates && !O->lipsyncs &&
           ag_supervisor_chat(O->sv) != NULL;
}

static int warm_fits(server_t *SV, const srv_t *O, const srv_t *S) {
    if (!SV->warm || !SV->mosaic || !warm_kind(O)) return 0;
    const ag_place *p = ag_supervisor_place(O->sv);
    const size_t held = p->card_held > p->card_bytes ? p->card_held : p->card_bytes, copy = held > p->card_weights ? held - p->card_weights : held;
    const size_t avail = memory_free_now(), need = (S && S->e.size > 0 ? (size_t)S->e.size : 0) + WARM_MARGIN;
    return avail > copy && avail - copy >= need;
}

static void drop_warm_locked(srv_t *S, const char *because) {
    ag_supervisor *w = S->warm;
    if (!w) return;
    const size_t bytes = S->warm_bytes;
    S->warm = NULL, S->warm_bytes = 0;
    pthread_mutex_unlock(&S->mu);
    ag_supervisor_stop(w);
    fprintf(stderr, "aigearbox: Mosaic: %s's warm copy let go (%.2f GiB of the computer's memory): %s\n", S->id, bytes / (double)(1 << 30), because);
    pthread_mutex_lock(&S->mu);
}

static void drop_all_warm(server_t *SV, const srv_t *except, const char *because) {
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) {
        if (o == except) continue;
        pthread_mutex_lock(&o->mu);
        drop_warm_locked(o, because);
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_unlock(&SV->mu);
}

static void warm_make_room(server_t *SV, const srv_t *S) {
    int any = 0;
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) any |= o != S && o->warm != NULL;
    pthread_mutex_unlock(&SV->mu);
    if (!any) return;
    const size_t need = (S->e.size > 0 ? (size_t)S->e.size : 0) + WARM_MARGIN;
    if (memory_free_now() >= need) return;
    char because[400];
    snprintf(because, sizeof(because), "%s needs the computer's memory it held", S->id);
    drop_all_warm(SV, S, because);
}

static const char *work_apart(const ag_worker_config *a, const ag_worker_config *b) {
    if (strcmp(a->model, b->model)) return "its file";
    if (a->n_ctx != b->n_ctx) return "its window";
    if ((a->n_slots > 0 ? a->n_slots : 1) != (b->n_slots > 0 ? b->n_slots : 1)) return "its slots";
    if ((a->cache_bits ? a->cache_bits : 8) != (b->cache_bits ? b->cache_bits : 8)) return "its cache's bits";
    if (a->loops != b->loops || a->self_spec != b->self_spec) return "its loops";
    if (a->card != b->card || a->card_sms != b->card_sms) return "its card";
    static _Thread_local char said[96];
    if (a->placement != b->placement) { snprintf(said, sizeof(said), "its placement, %d then and %d now", (int)a->placement, (int)b->placement); return said; }
    if (a->ram_ok != b->ram_ok) { snprintf(said, sizeof(said), "its weights in memory allowed, %d then and %d now", a->ram_ok, b->ram_ok); return said; }
    if (strcmp(a->mmproj, b->mmproj) || strcmp(a->mtp, b->mtp)) return "its parts";
    if (strcmp(a->cpu_cores, b->cpu_cores)) return "its cores";
    return NULL;
}

static void do_warm_locked(srv_t *S);

static void do_unload_locked(srv_t *S) {
    ag_supervisor *sv = S->sv;
    S->sv = NULL;
    S->state = ST_UNLOADED;
    S->want_unload = S->ending = 0;
    S->leaving = 1;
    __atomic_add_fetch(&S->SV->moves, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&S->mu);
    ag_supervisor_stop(sv);
    fprintf(stderr, "aigearbox: the model %s unloaded, as asked\n", S->id);
    pthread_mutex_lock(&S->mu);
    S->leaving = 0, S->owed = 0, S->gone_ns = now_ns();
    __atomic_add_fetch(&S->SV->moves, 1, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&S->cv);
}

static void do_warm_locked(srv_t *S) {
    ag_supervisor *sv = S->sv;
    S->sv = NULL;
    S->state = ST_UNLOADED;
    S->want_unload = S->ending = 0;
    S->leaving = 1;
    __atomic_add_fetch(&S->SV->moves, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&S->mu);
    size_t copied = 0, let_go = 0, kept = 0;
    double secs = 0;
    char why[600];
    const int rc = ag_supervisor_down(sv, &copied, &let_go, &kept, &secs, why, sizeof(why));
    if (rc == 0)
        fprintf(stderr, "aigearbox: Mosaic: %s kept warm: %.2f GiB of its card part copied down into the computer's memory in %.1f s, %.2f GiB "
                        "of the card let go%s\n", S->id, copied / (double)(1 << 30), secs, let_go / (double)(1 << 30),
                kept ? ", some of it could not be taken" : "");
    else {
        ag_supervisor_stop(sv);
        fprintf(stderr, "aigearbox: the model %s unloaded, as asked (it could not be kept warm: %s)\n", S->id, why);
    }
    pthread_mutex_lock(&S->mu);
    if (rc == 0) S->warm = sv, S->warm_bytes = copied, S->warm_cfg = S->cfg.worker;
    S->leaving = 0, S->owed = 0, S->gone_ns = now_ns();
    __atomic_add_fetch(&S->SV->moves, 1, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&S->cv);
}

#define MORE_WAIT_S 60.0
static int more_comes(const jv *r) { const jv *m = r ? jv_get(r, "more") : NULL; return m && m->t == J_BOOL && m->u.b; }
static void more_after(srv_t *S, int more) {
    if (!more) return;
    pthread_mutex_lock(&S->mu);
    S->more = 1;
    pthread_mutex_unlock(&S->mu);
}

static void leave(srv_t *S) {
    pthread_mutex_lock(&S->mu);
    S->used_ns = now_ns();
    const int idle = --S->active == 0, more = S->more;
    S->more = 0;
    if (idle && S->want_unload && S->state == ST_READY) do_unload_locked(S);
    pthread_mutex_unlock(&S->mu);
    server_t *SV = S->SV;
    char home[256] = "";
    if (idle && SV->mosaic) mosaic_home_of(SV, home);
    if (idle && SV->mosaic && home[0] && !same_name(home, S->id)) {
        const double wait = more ? MORE_WAIT_S : (S->paints || S->films || S->composes || S->separates || S->lipsyncs) ? SV->wait_jobs : SV->wait_runs;
        pthread_mutex_lock(&SV->mu);
        const int start = !SV->home_pending;
        SV->home_pending = 1;
        SV->home_soon = wait <= 0;
        pthread_mutex_unlock(&SV->mu);
        if (start) {
            home_ask_t *ask = malloc(sizeof(*ask));
            ask->SV = SV, ask->wait = wait;
            pthread_t th;
            if (pthread_create(&th, NULL, home_back, ask) == 0) pthread_detach(th);
            else { free(ask); SV->home_pending = 0; }
        }
    }
}

typedef struct { srv_t *S; int fd; volatile int over, gone; pthread_t th; int on; } hung_t;

static void *hung_main(void *arg) {
    hung_t *h = arg;
    while (!h->over) {
        if (ag_http_hung_up(h->fd)) {
            pthread_mutex_lock(&h->S->mu);
            if (!h->over && h->S->active == 1 && h->S->sv && h->S->state == ST_READY) {
                h->S->want_unload = h->S->ending = h->gone = 1;
                h->S->more = 0;
                ag_supervisor_end_now(h->S->sv);
                fprintf(stderr, "aigearbox: %s stopped in the middle of its work, whoever asked hung up\n", h->S->id);
            }
            pthread_mutex_unlock(&h->S->mu);
            if (h->gone) break;
        }
        struct timespec t = {0, 200000000};
        nanosleep(&t, NULL);
    }
    return NULL;
}

static void hung_watch(hung_t *h, srv_t *S, const ag_http_res *res) {
    *h = (hung_t){.S = S, .fd = ag_http_fd(res)};
    h->on = pthread_create(&h->th, NULL, hung_main, h) == 0;
}

static void hung_over(hung_t *h) {
    h->over = 1;
    if (h->on) pthread_join(h->th, NULL);
    h->on = 0;
}

typedef struct {
    pid_t pid;
    int to, from;
} peak_t;

static int peak_begin(peak_t *p, const char *bus) {
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    int in[2], out[2];
    if (n <= 0 || !bus || !*bus || pipe2(in, O_CLOEXEC) != 0) return -1;
    if (pipe2(out, O_CLOEXEC) != 0) { close(in[0]), close(in[1]); return -1; }
    exe[n] = 0;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out[1], 1);
    posix_spawn_file_actions_addclose(&fa, in[1]);
    posix_spawn_file_actions_addclose(&fa, out[0]);
    char *argv[] = {"aigearbox", "peak", (char *)bus, NULL};
    const int r = posix_spawn(&p->pid, exe, &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(in[0]), close(out[1]);
    if (r != 0) { close(in[1]), close(out[0]); return -1; }
    p->to = in[1], p->from = out[0];
    return 0;
}

static int peak_end(peak_t *p, size_t *first, size_t *most, size_t *total, size_t *last) {
    close(p->to);
    char b[128];
    size_t got = 0;
    ssize_t k;
    while (got < sizeof(b) - 1 && (k = read(p->from, b + got, sizeof(b) - 1 - got)) > 0) got += (size_t)k;
    b[got] = 0;
    close(p->from);
    int st = 0;
    waitpid(p->pid, &st, 0);
    size_t end = 0;
    const int n = sscanf(b, "%zu %zu %zu %zu", first, most, total, &end);
    if (last) *last = end;
    return n == 4 && *total ? 0 : -1;
}

#define JOB_OWED_LEAST ((size_t)64 << 20)
#define JOB_ROOM_MORE ((size_t)1 << 30)
typedef struct { srv_t *S; const hung_t *h; int restarts, moves, sampling, again; peak_t pk; } job_t;

static void job_watch(job_t *j) {
    srv_t *S = j->S;
    char bus[32] = "";
    pthread_mutex_lock(&S->mu);
    j->restarts = ag_supervisor_restarts(S->sv);
    j->moves = __atomic_load_n(&S->SV->moves, __ATOMIC_SEQ_CST);
    if (S->owed > JOB_OWED_LEAST && S->active == 1 && S->looked < 2) S->looked++, snprintf(bus, sizeof(bus), "%s", ag_supervisor_place(S->sv)->card_bus);
    pthread_mutex_unlock(&S->mu);
    j->sampling = bus[0] && peak_begin(&j->pk, bus) == 0;
}

static void job_begin(job_t *j, srv_t *S, const hung_t *h) {
    *j = (job_t){.S = S, .h = h};
    job_watch(j);
}

static int job_again(job_t *j, int rc, char *why, size_t why_len) {
    srv_t *S = j->S;
    size_t first = 0, most = 0, total = 0, last = 0;
    const int seen = j->sampling && peak_end(&j->pk, &first, &most, &total, &last) == 0 && j->moves == __atomic_load_n(&S->SV->moves, __ATOMIC_SEQ_CST);
    const int sampled = j->sampling;
    j->sampling = 0;
    pthread_mutex_lock(&S->mu);
    if (rc == 0) {
        const size_t grew = seen && last > first ? last - first : 0;
        if (seen) S->owed -= grew < S->owed ? grew : S->owed;
        else if (sampled || S->active > 1) S->owed = 0;
    }
    const int died = rc != 0 && S->sv && (ag_supervisor_restarts(S->sv) != j->restarts || strcmp(ag_supervisor_state(S->sv), "ready") != 0 || strstr(why, "the card has no room"));
    if (!died || j->again || (j->h && j->h->gone)) { pthread_mutex_unlock(&S->mu); return 0; }
    j->again = 1;
    fprintf(stderr, "aigearbox: %s could not end its work (%.200s); placed anew with more of the card, and its work done once more\n", S->id, why);
    if (!S->want_unload && S->cfg.worker.card_need) S->cfg.worker.card_need += JOB_ROOM_MORE;
    S->want_unload = S->ending = 1;
    if (--S->active == 0) do_unload_locked(S);
    pthread_mutex_unlock(&S->mu);
    if (enter(S, why, why_len) != 0) {
        pthread_mutex_lock(&S->mu);
        S->active++;
        pthread_mutex_unlock(&S->mu);
        return 0;
    }
    job_watch(j);
    return 1;
}

typedef struct {
    int32_t *ids;
    int *starts;
    int n_ids, n_starts, thinking;
    ag_chat_continued cont;
    ag_media *media;
    int n_media;
} prompt_t;

typedef struct {
    int sound;
    ag_picture pic;
    ag_sound_piece *pieces;
    int n_pieces;
} media_item_t;

static void media_items_free(media_item_t *it, int n) {
    for (int i = 0; i < n; i++) {
        if (!it[i].sound) ag_picture_free(&it[i].pic);
        for (int k = 0; k < it[i].n_pieces; k++) ag_sound_piece_free(&it[i].pieces[k]);
        free(it[i].pieces);
    }
    free(it);
}

static void prompt_free(prompt_t *pp) {
    for (int i = 0; i < pp->n_media; i++) {
        if (pp->media[i].pic) { ag_picture_free(pp->media[i].pic); free(pp->media[i].pic); }
        if (pp->media[i].snd) { ag_sound_piece_free(pp->media[i].snd); free(pp->media[i].snd); }
    }
    free(pp->media);
    pp->media = NULL, pp->n_media = 0;
    free(pp->ids);
    free(pp->starts);
    free(pp->cont.content);
    free(pp->cont.reasoning);
    free(pp->cont.opening);
    free(pp->cont.generation_prompt);
}

#define MEDIA_MARKER "<__media_aigearbox__>"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverride-init"
static const signed char b64_tab[256] = {
    [0 ... 255] = -1,
    ['A'] = 0, ['B'] = 1, ['C'] = 2, ['D'] = 3, ['E'] = 4, ['F'] = 5, ['G'] = 6, ['H'] = 7, ['I'] = 8, ['J'] = 9,
    ['K'] = 10, ['L'] = 11, ['M'] = 12, ['N'] = 13, ['O'] = 14, ['P'] = 15, ['Q'] = 16, ['R'] = 17, ['S'] = 18, ['T'] = 19,
    ['U'] = 20, ['V'] = 21, ['W'] = 22, ['X'] = 23, ['Y'] = 24, ['Z'] = 25, ['a'] = 26, ['b'] = 27, ['c'] = 28, ['d'] = 29,
    ['e'] = 30, ['f'] = 31, ['g'] = 32, ['h'] = 33, ['i'] = 34, ['j'] = 35, ['k'] = 36, ['l'] = 37, ['m'] = 38, ['n'] = 39,
    ['o'] = 40, ['p'] = 41, ['q'] = 42, ['r'] = 43, ['s'] = 44, ['t'] = 45, ['u'] = 46, ['v'] = 47, ['w'] = 48, ['x'] = 49,
    ['y'] = 50, ['z'] = 51, ['0'] = 52, ['1'] = 53, ['2'] = 54, ['3'] = 55, ['4'] = 56, ['5'] = 57, ['6'] = 58, ['7'] = 59,
    ['8'] = 60, ['9'] = 61, ['+'] = 62, ['-'] = 62, ['/'] = 63, ['_'] = 63
};
#pragma GCC diagnostic pop

static unsigned char *b64_decode(const char *s, size_t n, size_t *out_len) {
    unsigned char *out = malloc(n / 4 * 3 + 4);
    size_t o = 0;
    unsigned acc = 0;
    int bits = 0;
    for (size_t i = 0; i < n; i++) {
        const int v = b64_tab[(unsigned char)s[i]];
        if (v < 0) {
            if (s[i] == '=' || s[i] == '\n' || s[i] == '\r' || s[i] == ' ') continue;
            free(out);
            return NULL;
        }
        acc = (acc << 6) | (unsigned)v, bits += 6;
        if (bits >= 8) bits -= 8, out[o++] = (unsigned char)(acc >> bits);
    }
    *out_len = o;
    return out;
}

static unsigned char *picture_bytes(const char *url, size_t ulen, size_t *n, char *why, size_t why_len) {
    if (ulen > 5 && !strncmp(url, "data:", 5)) {
        const char *comma = memchr(url, ',', ulen);
        if (!comma) { snprintf(why, why_len, "Invalid uri-encoded base64 value"); return NULL; }
        const size_t hl = (size_t)(comma - url);
        if (!(hl >= 11 && !strncmp(url, "data:image/", 11)) && !(hl >= 11 && !strncmp(url, "data:video/", 11)) &&
            !(hl >= 11 && !strncmp(url, "data:audio/", 11))) {
            snprintf(why, why_len, "Invalid uri format: %.*s", (int)(hl < 64 ? hl : 64), url);
            return NULL;
        }
        if (hl < 6 || strncmp(comma - 6, "base64", 6)) { snprintf(why, why_len, "uri must be base64 encoded"); return NULL; }
        unsigned char *b = b64_decode(comma + 1, ulen - hl - 1, n);
        if (!b) snprintf(why, why_len, "Invalid base64 value");
        return b;
    }
    if ((ulen > 7 && !strncmp(url, "http://", 7)) || (ulen > 8 && !strncmp(url, "https://", 8))) {
        char *u = strndup(url, ulen), *body = NULL;
        long st = 0;
        size_t len = 0;
        const int rc = ag_fetch_text(u, NULL, &body, &len, &st, why, why_len);
        free(u);
        if (rc != 0) return NULL;
        if (st != 200) { snprintf(why, why_len, "the picture's address answered %ld", st); free(body); return NULL; }
        *n = len;
        return (unsigned char *)body;
    }
    unsigned char *b = b64_decode(url, ulen, n);
    if (!b || !*n) { free(b); snprintf(why, why_len, "Invalid base64 value"); return NULL; }
    return b;
}

static int media_part_read(const srv_t *S, const jv *part, int is_pic, media_item_t *it, char *why, size_t why_len) {
    const jv *u = is_pic ? jv_get(jv_get(part, "image_url"), "url") : jv_get(jv_get(part, "input_audio"), "data");
    if (!is_pic && !is_str(u)) u = jv_get(jv_get(part, "input_audio"), "url");
    if (!is_str(u)) { snprintf(why, why_len, is_pic ? "'image_url' is required" : "Invalid base64 value"); return -1; }
    size_t n = 0;
    unsigned char *bytes = picture_bytes(u->u.s.s, u->u.s.n, &n, why, why_len);
    if (!bytes) return -1;
    memset(it, 0, sizeof(*it));
    const long long tr = now_ns();
    int rc = 0;
    if (!ag_sound_is_audio(bytes, n)) {
        if (!S->sees) snprintf(why, why_len, "Failed to load image or audio file"), rc = -1;
        else if (ag_picture_read(&S->vf, bytes, n, &it->pic, why, why_len) != 0) rc = -1;
        else if (getenv("AG_SAY_TIMES")) fprintf(stderr, "picture of %d x %d read and sized in %.1f ms\n", it->pic.nx, it->pic.ny, (now_ns() - tr) / 1e6);
    } else {
        float *pcm = NULL;
        int ns = 0;
        it->sound = 1;
        if (!S->listens) snprintf(why, why_len, "Failed to load image or audio file"), rc = -1;
        else if (ag_sound_read(bytes, n, S->af.sample_rate, &pcm, &ns, why, why_len) != 0 ||
                 ag_sound_pieces(&S->af, pcm, ns, &it->pieces, &it->n_pieces, why, why_len) != 0)
            rc = -1;
        else if (getenv("AG_SAY_TIMES")) fprintf(stderr, "sound of %d samples read in %d segments in %.1f ms\n", ns, it->n_pieces, (now_ns() - tr) / 1e6);
        free(pcm);
    }
    free(bytes);
    return rc;
}

static char *pictures_out(jarena *a, const srv_t *S, const char *json, size_t len, size_t *out_len, media_item_t **items, int *n_items, int *err,
                          char *why, size_t why_len) {
    *items = NULL, *n_items = 0, *err = 0;
    if (!memmem(json, len, "image_url", 9) && !memmem(json, len, "input_audio", 11)) return NULL;
    char w[128];
    jv *r = jv_from_json(a, json, len, w, sizeof(w));
    jv *ms = r && r->t == J_MAP ? jv_get(r, "messages") : NULL;
    if (!ms || ms->t != J_LIST) return NULL;
    int cap = 0;
    for (size_t i = 0; i < ms->u.l.n && !*err; i++) {
        jv *c = jv_get(ms->u.l.a[i], "content");
        if (!c || c->t != J_LIST) continue;
        int has = 0;
        for (size_t k = 0; k < c->u.l.n; k++) has |= str_is(jv_get(c->u.l.a[k], "type"), "image_url") || str_is(jv_get(c->u.l.a[k], "type"), "input_audio");
        if (!has) continue;
        buf_t text = {0};
        int last_marker = 0;
        for (size_t k = 0; k < c->u.l.n && !*err; k++) {
            const jv *part = c->u.l.a[k], *type = jv_get(part, "type");
            const int is_pic = str_is(type, "image_url"), is_snd = str_is(type, "input_audio");
            if (is_pic || is_snd) {
                if (is_pic && !S->sees) {
                    snprintf(why, why_len, "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
                    *err = 1;
                    break;
                }
                if (is_snd && !S->listens) {
                    snprintf(why, why_len, "audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
                    *err = 1;
                    break;
                }
                media_item_t it;
                if (media_part_read(S, part, is_pic, &it, why, why_len) != 0) { *err = 1; break; }
                if (*n_items == cap) *items = realloc(*items, sizeof(media_item_t) * (size_t)(cap = cap ? cap * 2 : 4));
                (*items)[(*n_items)++] = it;
                b_add(&text, MEDIA_MARKER, strlen(MEDIA_MARKER));
                last_marker = 1;
            } else if (str_is(type, "text")) {
                const jv *t = jv_get(part, "text");
                if (!last_marker && text.n) b_add(&text, "\n", 1);
                if (is_str(t)) b_add(&text, t->u.s.s, t->u.s.n);
                last_marker = 0;
            }
        }
        if (!*err) jv_set(a, ms->u.l.a[i], "content", jv_str(a, text.s ? text.s : "", text.n));
        free(text.s);
    }
    if (*err) {
        media_items_free(*items, *n_items);
        *items = NULL, *n_items = 0;
        return NULL;
    }
    return jv_dump(a, r, out_len);
}

static int32_t picture_id(uint64_t hash) { return -(int32_t)((hash ^ (hash >> 31)) & 0x3fffffff) - 1; }

#define AG_ANSWER_ROOM 10000
#define AG_LET_GO 10000
static int answer_room(int n_ctx) { return n_ctx / 4 < AG_ANSWER_ROOM ? n_ctx / 4 : AG_ANSWER_ROOM; }
static int let_go_step(int n_ctx) { return n_ctx / 6 < AG_LET_GO ? (n_ctx / 6 > 1 ? n_ctx / 6 : 1) : AG_LET_GO; }

static int role_is(const jv *m, const char *role) { return m && m->t == J_MAP && str_is(jv_get(m, "role"), role); }

static int message_tokens(const ag_model *md, jarena *a, const jv *m) {
    char w[256];
    int n = 0;
    const jv *c = jv_get(m, "content"), *calls = jv_get(m, "tool_calls");
    if (c && c->t == J_STR && c->u.s.n) n += ag_tokenize(md, c->u.s.s, c->u.s.n, 0, NULL, 0, w, sizeof(w));
    for (size_t i = 0; c && c->t == J_LIST && i < c->u.l.n; i++) {
        const jv *t = c->u.l.a[i]->t == J_MAP ? jv_get(c->u.l.a[i], "text") : NULL;
        n += t && t->t == J_STR ? (t->u.s.n ? ag_tokenize(md, t->u.s.s, t->u.s.n, 0, NULL, 0, w, sizeof(w)) : 0) : 1000;
    }
    if (calls && calls->t == J_LIST && calls->u.l.n) {
        size_t k = 0;
        const char *js = jv_dump(a, calls, &k);
        if (js && k) n += ag_tokenize(md, js, k, 0, NULL, 0, w, sizeof(w));
    }
    return n > 0 ? n : 0;
}

static char *without_oldest(jarena *a, const ag_model *md, const char *json, size_t len, int least, size_t *out_len, int *gone) {
    char w[256];
    jv *r = jv_from_json(a, json, len, w, sizeof(w)), *ms = r && r->t == J_MAP ? jv_get(r, "messages") : NULL;
    *gone = 0;
    if (!ms || ms->t != J_LIST || ms->u.l.n < 3) return NULL;
    const size_t n = ms->u.l.n;
    size_t asked = n;
    for (size_t i = 0; i < n; i++)
        if (role_is(ms->u.l.a[i], "user")) asked = i;
    jv *kept = jv_list(a);
    long long let = 0;
    int full = 0;
    for (size_t i = 0; i < n;) {
        size_t e = i + 1;
        const jv *m = ms->u.l.a[i], *calls = jv_get(m, "tool_calls");
        if (role_is(m, "assistant") && calls && calls->t == J_LIST && calls->u.l.n)
            while (e < n && role_is(ms->u.l.a[e], "tool")) e++;
        if (let >= least && (i > asked || role_is(m, "user"))) full = 1;
        const int stays = full || role_is(m, "system") || role_is(m, "developer") || i == asked || e == n;
        for (size_t k = i; k < e; k++) {
            if (stays) jv_push(a, kept, ms->u.l.a[k]);
            else let += message_tokens(md, a, ms->u.l.a[k]), (*gone)++;
        }
        i = e;
    }
    if (!*gone) return NULL;
    jv *first = kept->u.l.n ? kept->u.l.a[0] : NULL, *c = first && role_is(first, "system") ? jv_get(first, "content") : NULL;
    if (c && c->t == J_STR) {
        static const char NOTE[] = "\n\n[The oldest part of this conversation no longer fits and is not shown.]";
        buf_t b = {0};
        b_add(&b, c->u.s.s, c->u.s.n), b_add(&b, NOTE, sizeof(NOTE) - 1);
        jv_set(a, first, "content", jv_str(a, b.s, b.n));
        free(b.s);
    }
    jv_set(a, r, "messages", kept);
    return jv_dump(a, r, out_len);
}

static void place_item(srv_t *S, const ag_model *m, const media_item_t *it, int pass, prompt_t *pp, int n_ids, int *o_io, int *md_io, char *why,
                       size_t why_len) {
    const char *vbeg = S->vf.beg ? S->vf.beg : "<|vision_start|>", *vend = S->vf.end ? S->vf.end : "<|vision_end|>";
    int o = *o_io, md = *md_io;
    const char *beg = it->sound ? S->af.beg : vbeg, *end = it->sound ? S->af.end : vend;
    const int b1 = *beg ? ag_tokenize(m, beg, strlen(beg), 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
    o += b1 > 0 ? b1 : 0;
    for (int sb = 0; !it->sound && S->vf.ov_last && sb < it->pic.n_subs; sb++) {
        const ag_picture *sp = &it->pic.subs[sb];
        char word[64];
        snprintf(word, sizeof(word), S->vf.tile_word ? S->vf.tile_word : "", sb / it->pic.grid_x + 1, sb % it->pic.grid_x + 1);
        const int w0 = *word ? ag_tokenize(m, word, strlen(word), 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
        o += w0 > 0 ? w0 : 0;
        const int T = ag_picture_tokens(sp);
        if (pass) {
            for (int i = 0; i < T; i++) pp->ids[o + i] = picture_id(sp->hash);
            ag_picture *own = malloc(sizeof(*own));
            *own = *sp;
            pp->media[md] = (ag_media){o, T, ag_picture_positions(sp), sp->nx, own, NULL};
        }
        o += T, md++;
        if (sb + 1 == it->pic.n_subs && S->vf.thumb_word) {
            const int w1 = ag_tokenize(m, S->vf.thumb_word, strlen(S->vf.thumb_word), 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len);
            o += w1 > 0 ? w1 : 0;
        }
    }
    if (!it->sound) {
        const int T = ag_picture_tokens(&it->pic);
        if (pass) {
            for (int i = 0; i < T; i++) pp->ids[o + i] = picture_id(it->pic.hash);
            ag_picture *own = malloc(sizeof(*own));
            *own = it->pic;
            own->subs = NULL, own->n_subs = 0;
            pp->media[md] = (ag_media){o, T, ag_picture_positions(&it->pic), it->pic.nx, own, NULL};
        }
        o += T, md++;
    } else {
        for (int sg = 0; sg < it->n_pieces; sg++) {
            const int T = ag_audio_tokens(&S->af, it->pieces[sg].n);
            if (pass) {
                for (int i = 0; i < T; i++) pp->ids[o + i] = picture_id(it->pieces[sg].hash);
                ag_sound_piece *own = malloc(sizeof(*own));
                *own = it->pieces[sg];
                pp->media[md] = (ag_media){o, T, T, 0, NULL, own};
            }
            o += T, md++;
        }
    }
    const int b2 = *end ? ag_tokenize(m, end, strlen(end), 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
    o += b2 > 0 ? b2 : 0;
    for (int sb = 0; !it->sound && !S->vf.ov_last && sb < it->pic.n_subs; sb++) {
        const ag_picture *sp = &it->pic.subs[sb];
        const char *words[3] = {S->vf.slice_beg, S->vf.slice_end,
                                (sb + 1) % it->pic.grid_x == 0 && sb + 1 < it->pic.n_subs ? S->vf.row_end : NULL};
        const int w0 = words[0] && *words[0] ? ag_tokenize(m, words[0], strlen(words[0]), 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
        o += w0 > 0 ? w0 : 0;
        const int T = ag_picture_tokens(sp);
        if (pass) {
            for (int i = 0; i < T; i++) pp->ids[o + i] = picture_id(sp->hash);
            ag_picture *own = malloc(sizeof(*own));
            *own = *sp;
            pp->media[md] = (ag_media){o, T, ag_picture_positions(sp), sp->nx, own, NULL};
        }
        o += T, md++;
        for (int wi = 1; wi < 3; wi++) {
            const int wn = words[wi] && *words[wi] ? ag_tokenize(m, words[wi], strlen(words[wi]), 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
            o += wn > 0 ? wn : 0;
        }
    }
    *o_io = o, *md_io = md;
}

typedef struct { const char *json; size_t len; int let; } whole_t;
static int prepare_cut(srv_t *S, const char *render_json, size_t rlen, const char *raw, size_t raw_len, const buf_t *before, const whole_t *whole, prompt_t *pp,
                       char *why, size_t why_len) {
    const ag_model *m = ag_supervisor_model(S->sv);
    const ag_chat *ct = ag_supervisor_chat(S->sv);
    if (m->embedding || !ct) { snprintf(why, why_len, "\"%s\" does not support chat", S->id); return 400; }
    if (!raw) ct = ag_chat_for_request(ct, render_json, rlen);
    char *prompt = NULL;
    size_t plen = 0;
    media_item_t *items = NULL;
    int n_items = 0, perr = 0;
    jarena *pa = jarena_new();
    size_t pl2 = 0;
    const long long tm0 = now_ns();
    char *pj = render_json && !raw ? pictures_out(pa, S, render_json, rlen, &pl2, &items, &n_items, &perr, why, why_len) : NULL;
    const long long tm1 = now_ns();
    if (perr) { jarena_free(pa); return 400; }
    if (pj) render_json = pj, rlen = pl2;
    if (raw) {
        prompt = malloc(raw_len + 1);
        memcpy(prompt, raw, raw_len);
        prompt[raw_len] = 0;
        plen = raw_len;
    } else if (ag_chat_render_ex(ct, render_json, rlen, &prompt, &plen, &pp->cont, why, why_len) != 0) {
        media_items_free(items, n_items);
        jarena_free(pa);
        return 400;
    }
    jarena_free(pa);
    const long long tm2 = now_ns();
    if (getenv("AG_SAY_PROMPT")) fprintf(stderr, "prompt (%zu bytes): [[%.*s]]\n", plen, (int)plen, prompt);
    if (before && before->n) {
        char *both = malloc(before->n + plen + 1);
        memcpy(both, before->s, before->n);
        memcpy(both + before->n, prompt, plen);
        both[before->n + plen] = 0;
        free(prompt);
        prompt = both;
        plen += before->n;
    }
    int n_markers = 0;
    for (const char *p = prompt; (p = memmem(p, plen - (size_t)(p - prompt), MEDIA_MARKER, strlen(MEDIA_MARKER))); p += strlen(MEDIA_MARKER)) n_markers++;
    if (n_markers != n_items) {
        snprintf(why, why_len, "the prompt has %d media markers for %d pictures and sounds", n_markers, n_items);
        media_items_free(items, n_items);
        free(prompt);
        return 400;
    }
    int n_media = 0;
    for (int i = 0; i < n_items; i++) n_media += items[i].sound ? items[i].n_pieces : 1 + items[i].pic.n_subs;
    int n_ids = 0;
    {
        const size_t ml = strlen(MEDIA_MARKER);
        const int32_t bos = ag_token_bos_added(m);
        for (int pass = 0; pass < 2; pass++) {
            int o = bos >= 0, k = 0, md = 0;
            if (pass && bos >= 0) pp->ids[0] = bos;
            const char *p = prompt, *stop = prompt + plen;
            for (;;) {
                const char *mk = memmem(p, (size_t)(stop - p), MEDIA_MARKER, ml);
                const size_t pn = (size_t)((mk ? mk : stop) - p);
                const int a = pn ? ag_tokenize(m, p, pn, 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
                if (a < 0) {
                    if (!pass) media_items_free(items, n_items);
                    else free(items);
                    free(prompt);
                    return 400;
                }
                o += a;
                if (!mk) break;
                place_item(S, m, &items[k], pass, pp, n_ids, &o, &md, why, why_len);
                p = mk + ml, k++;
            }
            if (!pass) {
                n_ids = o;
                const int n_ctx = ag_supervisor_place(S->sv)->n_ctx, most = n_ctx - answer_room(n_ctx), step = let_go_step(n_ctx);
                if (n_ids > most && whole) {
                    const int let = whole->let ? whole->let + step : (n_ids - most + step - 1) / step * step;
                    jarena *ca = jarena_new();
                    size_t cl = 0;
                    int went = 0, before_went = 0;
                    char *cj = without_oldest(ca, m, whole->json, whole->len, let, &cl, &went);
                    if (cj && whole->let) (void)without_oldest(ca, m, whole->json, whole->len, whole->let, &(size_t){0}, &before_went);
                    if (cj && went > before_went) {
                        media_items_free(items, n_items);
                        free(prompt);
                        const whole_t now = {whole->json, whole->len, let};
                        fprintf(stderr, "aigearbox: %s: %d tokens, %d fit beside the answer: the %d oldest messages are let go\n", S->id, n_ids, most, went);
                        memset(&pp->cont, 0, sizeof(pp->cont));
                        const int rc = prepare_cut(S, cj, cl, NULL, 0, before, &now, pp, why, why_len);
                        jarena_free(ca);
                        return rc;
                    }
                    jarena_free(ca);
                }
                if (n_ids <= 0 || n_ids >= n_ctx) {
                    if (n_ids > 0)
                        snprintf(why, why_len, "code=400, message=rpc error: code = Internal desc = request (%d tokens) exceeds the available "
                                 "context size (%d tokens), try increasing it", n_ids, n_ctx);
                    media_items_free(items, n_items);
                    free(prompt);
                    return 400;
                }
                pp->ids = malloc(sizeof(int32_t) * (size_t)n_ids);
                pp->starts = malloc(sizeof(int) * (size_t)n_ids);
                pp->media = n_media ? calloc((size_t)n_media, sizeof(ag_media)) : NULL;
                pp->n_media = n_media;
            }
        }
        for (int i = 0; i < n_items; i++) {
            free(items[i].pieces);
            if (!items[i].sound) free(items[i].pic.subs);
        }
        free(items);
    }
    pp->n_ids = n_ids;
    pp->n_starts = raw ? 0 : ag_chat_user_starts(ct, pp->ids, n_ids, pp->starts, n_ids);
    if (getenv("AG_SAY_TIMES"))
        fprintf(stderr, "prompt made: media %.1f ms, template %.1f, tokens %.1f\n", (tm1 - tm0) / 1e6, (tm2 - tm1) / 1e6, (now_ns() - tm2) / 1e6);
    pp->thinking = 0;
    for (size_t i = plen; !raw && i > 0 && i + 16 > plen; i--)
        if (plen - i + 1 >= 7 && memcmp(prompt + i - 1, "<think>", 7) == 0) { pp->thinking = 1; break; }
    if (pp->cont.mode) pp->thinking = pp->cont.mode == AG_CONTINUE_REASONING;
    free(prompt);
    return 0;
}

static int prepare(srv_t *S, const char *render_json, size_t rlen, const char *raw, size_t raw_len, const buf_t *before, prompt_t *pp, char *why, size_t why_len) {
    const whole_t whole = {render_json, rlen, 0};
    return prepare_cut(S, render_json, rlen, raw, raw_len, before, render_json && !raw ? &whole : NULL, pp, why, why_len);
}

typedef int (*emit_fn)(int kind, const char *s, size_t n, void *ud);

typedef struct {
    int completion, ended_by, cached, stopped, gone;
    int read_failed;
    long long t0, t_first, t_end;
    int32_t *out_ids;
    int n_out;
    char words[512];
} result_t;

typedef struct {
    peg_arena A;
    int32_t keep[64];
    int n_keep;
    const char **stops;
    size_t *stop_len;
    int n_stops;
    ag_reader *rd;
    char *gbnf;
    size_t gbnf_len;
    int32_t *prefill;
    int n_prefill;
    int lazy;
    char *patterns;
    size_t patterns_len;
    int32_t trig[4];
    int n_trig;
    jv *said_triggers;
    int asker;
    char why[1024];
} chatp_t;

static int32_t *tokens_per_byte(const ag_model *m, const char *text, size_t len) {
    int32_t *per = malloc(sizeof(int32_t) * (len + 1));
    for (size_t i = 0; i < len; i++) per[i] = -1;
    int32_t *ids = malloc(sizeof(int32_t) * (len + 8));
    char why[256], piece[512];
    const int n = len ? ag_tokenize(m, text, len, 1, ids, (int)len + 8, why, sizeof(why)) : 0;
    size_t at = 0;
    int ok = n >= 0;
    for (int i = 0; ok && i < n; i++) {
        const int k = ag_token_piece(m, ids[i], 1, piece, sizeof(piece));
        if (k < 0 || k > (int)sizeof(piece)) { ok = 0; break; }
        if (i == 0 && k > 0 && isspace((unsigned char)piece[0]) && !isspace((unsigned char)text[0])) continue;
        if (at + (size_t)k > len || memcmp(text + at, piece, (size_t)k)) { ok = 0; break; }
        if (k) per[at] = ids[i];
        at += (size_t)k;
    }
    if (!ok || at != len) {
        fprintf(stderr, "aigearbox: the generation prompt's token pieces do not match its text, parsing it without token ids\n");
        for (size_t i = 0; i < len; i++) per[i] = -1;
    }
    free(ids);
    return per;
}

static jv *tools_for_parser(jarena *a, const jv *tools) {
    if (!tools || tools->t != J_LIST || !tools->u.l.n) return NULL;
    jv *out = jv_list(a);
    for (size_t i = 0; i < tools->u.l.n; i++) {
        const jv *t = tools->u.l.a[i], *f = jv_get(t, "function");
        if (!str_is(jv_get(t, "type"), "function") || !f || f->t != J_MAP) continue;
        const jv *name = jv_get(f, "name"), *d = jv_get(f, "description"), *pa = jv_get(f, "parameters");
        jv *fn = jv_map(a), *nt = jv_map(a);
        jv_set(a, fn, "name", name ? (jv *)name : jv_str(a, "", 0));
        jv_set(a, fn, "description", is_str(d) ? (jv *)d : jv_str(a, "", 0));
        jv_set(a, fn, "parameters", pa ? (jv *)pa : jv_map(a));
        jv_set(a, nt, "type", jv_str(a, "function", 8));
        jv_set(a, nt, "function", fn);
        jv_push(a, out, nt);
    }
    return out;
}

static int answer_schema(jarena *a, const jv *r, const jv **out, char *why, size_t why_len) {
    *out = NULL;
    const jv *js = jv_get(r, "json_schema"), *gr = jv_get(r, "grammar");
    jv *schema = js && js->t != J_NONE ? (jv *)js : NULL;
    if (schema && is_str(gr) && gr->u.s.n) { snprintf(why, why_len, "Cannot use both json_schema and grammar"); return 500; }
    const jv *rf = jv_get(r, "response_format");
    if (rf && rf->t == J_MAP) {
        const jv *t = jv_get(rf, "type");
        if (str_is(t, "json_object")) {
            if (jv_get(rf, "schema") || !schema || (schema->t == J_MAP && !schema->u.m.n)) {
                const jv *sc = jv_get(rf, "schema");
                schema = sc ? (jv *)sc : jv_map(a);
            }
        } else if (str_is(t, "json_schema")) {
            const jv *w = jv_get(rf, "json_schema");
            const jv *sc = w ? jv_get(w, "schema") : jv_get(rf, "schema");
            schema = sc ? (jv *)sc : jv_map(a);
        } else if (is_str(t) && t->u.s.n && !str_is(t, "text")) {
            snprintf(why, why_len, "response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: %.*s",
                     (int)t->u.s.n, t->u.s.s);
            return 400;
        }
    }
    if (schema && schema->t == J_MAP && !schema->u.m.n) {
        jv *o = jv_map(a);
        jv_set(a, o, "type", jv_str(a, "object", 6));
        schema = o;
    }
    *out = schema;
    return 0;
}

static ag_grammar_vocab *gv;
static const ag_model *gv_m;
static pthread_mutex_t gv_mu = PTHREAD_MUTEX_INITIALIZER;
static ag_grammar_vocab *grammar_vocab_locked(const ag_model *m) {
    if (gv_m != m) {
        const long long t0 = now_ns();
        if (gv) ag_grammar_vocab_free(gv);
        gv = ag_grammar_vocab_new(m), gv_m = m;
        if (getenv("AG_SAY_TIMES")) fprintf(stderr, "the grammars' vocabulary made in %.1f ms\n", (now_ns() - t0) / 1e6);
    }
    return gv;
}
static void *grammar_vocab_warm(void *arg) {
    pthread_mutex_lock(&gv_mu);
    grammar_vocab_locked(arg);
    pthread_mutex_unlock(&gv_mu);
    return NULL;
}

static int grammar_ok(const ag_model *m, const char *gbnf, const int32_t *prefill, int n_prefill, char *why, size_t why_len) {
    pthread_mutex_lock(&gv_mu);
    ag_grammar *g = ag_grammar_new(grammar_vocab_locked(m), gbnf, "root", 0, NULL, 0, NULL, 0, why, why_len);
    int rc = g ? 0 : -1;
    for (int i = 0; g && rc == 0 && i < n_prefill; i++) rc = ag_grammar_accept(g, prefill[i], why, why_len);
    if (g) ag_grammar_free(g);
    pthread_mutex_unlock(&gv_mu);
    return rc;
}

static int chatp_keeps(const chatp_t *cp, int32_t id);
static void chatp_direct(chatp_t *cp, jarena *a, const ag_model *m, const jv *r, int raw, const jv *schema, int keep) {
    const jv *tools = r ? jv_get(r, "tools") : NULL, *tc = r ? jv_get(r, "tool_choice") : NULL;
    if (raw || schema || !cp->rd || !tools || tools->t != J_LIST || !tools->u.l.n || str_is(tc, "none")) return;
    const jv *only = tc && tc->t == J_MAP && str_is(jv_get(tc, "type"), "function") ? jv_get(jv_get(tc, "function"), "name") : NULL;
    const char **names = jarena_alloc(a, sizeof(char *) * tools->u.l.n);
    size_t *nl = jarena_alloc(a, sizeof(size_t) * tools->u.l.n);
    int nn = 0;
    for (size_t i = 0; i < tools->u.l.n; i++) {
        const jv *nm = jv_get(jv_get(tools->u.l.a[i], "function"), "name");
        if (!is_str(nm) || !nm->u.s.n) continue;
        if (is_str(only) && (only->u.s.n != nm->u.s.n || memcmp(only->u.s.s, nm->u.s.s, nm->u.s.n))) continue;
        names[nn] = nm->u.s.s, nl[nn++] = nm->u.s.n;
    }
    if (!nn) return;
    const char **mt;
    size_t *ml;
    int32_t *mid;
    const int nm = ag_direct_markers(m, a, &mt, &ml, &mid);
    for (int i = 0; keep && i < nm && cp->n_keep < 64; i++)
        if (!chatp_keeps(cp, mid[i])) cp->keep[cp->n_keep++] = mid[i];
    ag_reader_direct(cp->rd, ag_direct_new(names, nl, nn, mt, ml, nm));
}
static int chatp_open(srv_t *S, jarena *a, const jv *r, const prompt_t *pp, int stream, int raw, int think_nl, const jv *stops, chatp_t *cp,
                      char *why, size_t why_len) {
    const ag_model *m = ag_supervisor_model(S->sv);
    const ag_chat *ct = ag_supervisor_chat(S->sv);
    memset(cp, 0, sizeof(*cp));
    cp->asker = -1;
    int think = 0;
    {
        const jv *rtools = r ? jv_get(r, "tools") : NULL;
        ct = ag_chat_pick(ct, rtools && rtools->t == J_LIST && rtools->u.l.n > 0);
    }
    const int kind = raw || !ct ? AG_CHAT_PARSER_NONE : ag_chat_parser(ct, &think);
    const ag_autoparser *ap = kind == AG_CHAT_PARSER_AUTO ? ag_chat_autoparser(ct) : NULL;
    const int n_st = stops && stops->t == J_LIST ? (int)stops->u.l.n : 0, n_ap_st = ap ? ap->n_stops : 0;
    cp->stops = jarena_alloc(a, sizeof(char *) * (size_t)(n_st + n_ap_st + 1));
    cp->stop_len = jarena_alloc(a, sizeof(size_t) * (size_t)(n_st + n_ap_st + 1));
    for (int i = 0; i < n_st; i++)
        if (is_str(stops->u.l.a[i])) cp->stops[cp->n_stops] = stops->u.l.a[i]->u.s.s, cp->stop_len[cp->n_stops++] = stops->u.l.a[i]->u.s.n;
    for (int i = 0; i < n_ap_st; i++) cp->stops[cp->n_stops] = ap->stops[i], cp->stop_len[cp->n_stops++] = strlen(ap->stops[i]);
    static const char *const g4_keep[] = {"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>"};
    static const char *const qw_keep[] = {"<tool_call>", "</tool_call>", "<think>", "</think>"};
    static const char *const go_keep[] = {"<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>"};
    static const char *const ik_keep[] = {"<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>",
                                          "<|end_message|>"};
    const char *const *keep = kind == AG_CHAT_PARSER_GEMMA4 ? g4_keep : kind == AG_CHAT_PARSER_GPT_OSS ? go_keep : kind == AG_CHAT_PARSER_INKLING ? ik_keep
                            : ap ? ap->preserved : qw_keep;
    const int n_keep = kind == AG_CHAT_PARSER_GEMMA4 || kind == AG_CHAT_PARSER_GPT_OSS || kind == AG_CHAT_PARSER_INKLING ? 5
                     : kind == AG_CHAT_PARSER_QWEN3_CODER ? (think ? 4 : 2)
                     : ap ? ap->n_preserved : 0;
    for (int i = 0; i < n_keep && cp->n_keep < 64; i++) {
        int32_t ids[4];
        char w[128];
        if (ag_tokenize(m, keep[i], strlen(keep[i]), 1, ids, 4, w, sizeof(w)) == 1) cp->keep[cp->n_keep++] = ids[0];
    }
    if (cp->n_keep && S->e.stopwords[0]) {
        int kept_n = 0;
        for (int i = 0; i < cp->n_stops; i++) {
            int card = 0;
            for (const char *p = S->e.stopwords; *p && !card;) {
                const char *nl = strchr(p, '\n');
                const size_t n = nl ? (size_t)(nl - p) : strlen(p);
                card = n == cp->stop_len[i] && !memcmp(p, cp->stops[i], n);
                p += n + (nl ? 1 : 0);
            }
            int32_t ids[16];
            char w[128];
            const int nt = card ? ag_tokenize(m, cp->stops[i], cp->stop_len[i], 1, ids, 16, w, sizeof(w)) : 0;
            int all_kept = nt > 0 && nt <= 16;
            for (int t = 0; all_kept && t < nt; t++) all_kept = chatp_keeps(cp, ids[t]);
            if (all_kept) continue;
            cp->stops[kept_n] = cp->stops[i], cp->stop_len[kept_n++] = cp->stop_len[i];
        }
        cp->n_stops = kept_n;
    }
    const jv *ugr = r ? jv_get(r, "grammar") : NULL;
    const int has_tools = r && jv_get(r, "tools") && jv_get(r, "tools")->t == J_LIST && jv_get(r, "tools")->u.l.n > 0;
    if (!raw && has_tools && !str_is(jv_get(r, "tool_choice"), "none") && ugr) {
        snprintf(why, why_len, "Cannot use custom grammar constraints with tools.");
        return 400;
    }
    const jv *schema = NULL;
    if (!raw && r) {
        const int ast = answer_schema(a, r, &schema, why, why_len);
        if (ast) return ast;
    }
    if (kind == AG_CHAT_PARSER_OLLAMA) {
        size_t rl = 0;
        char *rtext = r ? jv_to_json(a, r, &rl) : NULL;
        jarena *pa = NULL;
        struct ag_oparser *op = ag_chat_oparser(ct, rtext ? rtext : "{}", rtext ? rl : 2, &pa, why, why_len);
        if (!op) return 400;
        const char *const *pres;
        const int np = ag_oparser_preserved(op, &pres);
        for (int i = 0; i < np && cp->n_keep < 64; i++) {
            int32_t ids[4];
            char w[128];
            if (ag_tokenize(m, pres[i], strlen(pres[i]), 1, ids, 4, w, sizeof(w)) == 1) cp->keep[cp->n_keep++] = ids[0];
        }
        if (schema) {
            char *g = NULL;
            if (json_schema_to_grammar(a, schema, &g, why, why_len) != 0) { ag_oparser_free(op); jarena_free(pa); return 400; }
            const char *const *cl;
            if (ag_oparser_thinking_close(op, &cl) > 0) {
                const size_t gl = strlen(g), tl = strlen(cl[0]);
                char *lz = jarena_alloc(a, gl * 2 + tl * 2 + 128);
                size_t o = (size_t)sprintf(lz, "root ::= \"");
                for (size_t q = 0; q < tl; q++) {
                    if (cl[0][q] == '"' || cl[0][q] == '\\') lz[o++] = '\\';
                    lz[o++] = cl[0][q];
                }
                o += (size_t)sprintf(lz + o, "\" [ \\t\\n]* ollama-answer\n");
                for (size_t q = 0; q < gl;) {
                    if ((q == 0 || g[q - 1] == '\n') && !strncmp(g + q, "root ::=", 8)) { o += (size_t)sprintf(lz + o, "ollama-answer ::="); q += 8; continue; }
                    lz[o++] = g[q++];
                }
                lz[o] = 0;
                cp->gbnf = lz, cp->gbnf_len = o, cp->lazy = 1;
                int32_t ids[4];
                char w[128];
                if (ag_tokenize(m, cl[0], tl, 1, ids, 4, w, sizeof(w)) == 1 && chatp_keeps(cp, ids[0])) cp->trig[cp->n_trig++] = ids[0];
                else {
                    const char *pat = pc_regex_escape(a, cl[0]);
                    cp->patterns = jarena_alloc(a, strlen(pat) + 2);
                    memcpy(cp->patterns, pat, strlen(pat) + 1);
                    cp->patterns_len = strlen(pat) + 1;
                }
            } else cp->gbnf = g, cp->gbnf_len = strlen(g);
            if (grammar_ok(m, cp->gbnf, NULL, 0, why, why_len) != 0) { ag_oparser_free(op); jarena_free(pa); return 400; }
        } else if (!raw && is_str(ugr) && ugr->u.s.n) {
            if (grammar_ok(m, ugr->u.s.s, NULL, 0, why, why_len) != 0) { ag_oparser_free(op); jarena_free(pa); return 400; }
            cp->gbnf = jarena_strndup(a, ugr->u.s.s, ugr->u.s.n), cp->gbnf_len = ugr->u.s.n;
        }
        cp->rd = ag_reader_new_ollama(op, pa, stream, cp->stops, cp->stop_len, cp->n_stops);
        return 0;
    }
    if (kind == AG_CHAT_PARSER_NONE) {
        cp->rd = ag_reader_new(NULL, 0, stream, NULL, 0, NULL, 0, 0, cp->stops, cp->stop_len, cp->n_stops, why, why_len);
        chatp_direct(cp, a, m, r, raw, schema, 1);
        if (schema) {
            char *g = NULL;
            if (json_schema_to_grammar(a, schema, &g, why, why_len) != 0 || grammar_ok(m, g, NULL, 0, why, why_len) != 0) return 400;
            cp->gbnf = g, cp->gbnf_len = strlen(g);
        } else if (!raw && is_str(ugr) && ugr->u.s.n) {
            if (grammar_ok(m, ugr->u.s.s, NULL, 0, why, why_len) != 0) return 400;
            cp->gbnf = jarena_strndup(a, ugr->u.s.s, ugr->u.s.n), cp->gbnf_len = ugr->u.s.n;
        }
        return 0;
    }
    peg_tokens toks;
    peg_tokens_of(m, a, &toks);
    peg_init(&cp->A, a, &toks);
    pc_inputs in = {0};
    in.tools = tools_for_parser(a, jv_get(r, "tools"));
    const jv *tc = jv_get(r, "tool_choice"), *par = jv_get(r, "parallel_tool_calls"), *rf = jv_get(r, "reasoning_format");
    in.tool_choice = str_is(tc, "none") ? PC_TOOL_CHOICE_NONE : str_is(tc, "required") ? PC_TOOL_CHOICE_REQUIRED
                   : tc && tc->t == J_MAP && str_is(jv_get(tc, "type"), "function") ? PC_TOOL_CHOICE_REQUIRED : PC_TOOL_CHOICE_AUTO;
    if (tc && tc->t == J_MAP) {
        const jv *ty = jv_get(tc, "type");
        const char **names = NULL;
        int n_names = 0;
        if (str_is(ty, "function")) {
            const jv *nm = jv_get(jv_get(tc, "function"), "name");
            if (is_str(nm)) names = jarena_alloc(a, sizeof(char *)), names[n_names++] = nm->u.s.s;
        } else if (str_is(ty, "allowed_tools")) {
            const jv *al = jv_get(tc, "allowed_tools"), *mode = jv_get(al, "mode"), *list = jv_get(al, "tools");
            if ((!str_is(mode, "auto") && !str_is(mode, "required")) || !list || list->t != J_LIST) {
                snprintf(why, why_len, "allowed_tools requires mode auto or required and a tools array");
                return 400;
            }
            in.tool_choice = str_is(mode, "required") ? PC_TOOL_CHOICE_REQUIRED : PC_TOOL_CHOICE_AUTO;
            names = jarena_alloc(a, sizeof(char *) * (list->u.l.n + 1));
            for (size_t i = 0; i < list->u.l.n; i++) {
                const jv *t = list->u.l.a[i], *nm = jv_get(jv_get(t, "function"), "name");
                if (!str_is(jv_get(t, "type"), "function")) { snprintf(why, why_len, "allowed_tools entries must have type function"); return 400; }
                if (is_str(nm)) names[n_names++] = nm->u.s.s;
            }
            if (!n_names) {
                if (in.tool_choice == PC_TOOL_CHOICE_REQUIRED) { snprintf(why, why_len, "Required allowed_tools must contain at least one function"); return 400; }
                in.tool_choice = PC_TOOL_CHOICE_NONE;
            }
        }
        in.allowed = names, in.n_allowed = n_names;
    }
    in.parallel_tool_calls = par && par->t == J_BOOL ? par->u.b : 1;
    in.extract_reasoning = !str_is(rf, "none");
    in.json_schema = schema;
    pc_grammar g = {0};
    const char *gen = pp->cont.opening ? pp->cont.opening : "";
    const size_t gen_len = pp->cont.opening ? pp->cont.opening_len : 0;
    const char *parser_gen = pp->cont.generation_prompt ? pp->cont.generation_prompt : gen;
    if (ap) {
        char w[512];
        if (pc_autoparser(&cp->A, ap, &in, parser_gen, &g, w, sizeof(w)) != 0) {
            snprintf(why, why_len, "Unable to generate parser for this template. Automatic parser generation failed: %s", w);
            return 400;
        }
    } else if ((kind == AG_CHAT_PARSER_GEMMA4 ? pc_gemma4(&cp->A, &in, &g, why, why_len)
                : kind == AG_CHAT_PARSER_GPT_OSS ? pc_gpt_oss(&cp->A, &in, &g, why, why_len)
                : kind == AG_CHAT_PARSER_INKLING ? pc_inkling(&cp->A, &in, &g, why, why_len)
                : pc_qwen3_coder(&cp->A, &in, think, &g, why, why_len)) != 0) {
        return 500;
    }
    if (ap && g.include_grammar && g.lazy) {
        char *gt_text = NULL;
        if (pc_grammar_text(&cp->A, 1, &gt_text, why, why_len) != 0) return 500;
        cp->gbnf = gt_text, cp->gbnf_len = strlen(gt_text);
        cp->lazy = 1;
        size_t cap = 0;
        for (int i = 0; i < g.n_triggers; i++) cap += 2 * strlen(g.trigger[i]) + 1;
        cp->patterns = jarena_alloc(a, cap + 1);
        cp->said_triggers = jv_list(a);
        for (int i = 0; i < g.n_triggers; i++) {
            const char *pat = g.trigger[i];
            jv *st = jv_map(a);
            jv_push(a, cp->said_triggers, st);
            jv_set(a, st, "type", jv_int(a, g.trigger_is_pattern[i] ? 2 : 1));
            jv_set(a, st, "value", jv_str(a, g.trigger[i], strlen(g.trigger[i])));
            if (!g.trigger_is_pattern[i]) {
                int32_t ids[4];
                char tw[128];
                if (ag_tokenize(m, g.trigger[i], strlen(g.trigger[i]), 1, ids, 4, tw, sizeof(tw)) == 1) {
                    if (!chatp_keeps(cp, ids[0])) {
                        snprintf(why, why_len, "Grammar trigger word should be marked as preserved token: %s", g.trigger[i]);
                        return 500;
                    }
                    if (cp->n_trig < 4) cp->trig[cp->n_trig++] = ids[0];
                    jv_set(a, st, "type", jv_int(a, 0));
                    jv_set(a, st, "token", jv_int(a, ids[0]));
                    continue;
                }
                pat = pc_regex_escape(a, g.trigger[i]);
            }
            const size_t pl = strlen(pat);
            memcpy(cp->patterns + cp->patterns_len, pat, pl + 1);
            cp->patterns_len += pl + 1;
        }
        if (!cp->n_trig && !cp->patterns_len) { snprintf(why, why_len, "Error: no triggers set for lazy grammar!"); return 500; }
        if (grammar_ok(m, cp->gbnf, NULL, 0, why, why_len) != 0) return 500;
    } else if (g.include_grammar) {
        char *gt_text = NULL;
        if (pc_grammar_text(&cp->A, g.lazy, &gt_text, why, why_len) != 0) return 500;
        cp->gbnf = gt_text, cp->gbnf_len = strlen(gt_text);
        int32_t *ids = malloc(sizeof(int32_t) * (gen_len + 8));
        char piece[512], tw[128];
        const int n = gen_len ? ag_tokenize(m, gen, gen_len, 1, ids, (int)gen_len + 8, tw, sizeof(tw)) : 0;
        cp->prefill = jarena_alloc(a, sizeof(int32_t) * (size_t)(n > 0 ? n : 1));
        for (int i = 0; i < n; i++) {
            const int k = ag_token_piece(m, ids[i], 1, piece, sizeof(piece));
            if (i == 0 && k > 0 && isspace((unsigned char)piece[0]) && !isspace((unsigned char)gen[0])) continue;
            cp->prefill[cp->n_prefill++] = ids[i];
        }
        free(ids);
        if (grammar_ok(m, cp->gbnf, cp->prefill, cp->n_prefill, why, why_len) != 0) return 500;
    } else if (is_str(ugr) && ugr->u.s.n) {
        if (grammar_ok(m, ugr->u.s.s, NULL, 0, why, why_len) != 0) return 400;
        cp->gbnf = jarena_strndup(a, ugr->u.s.s, ugr->u.s.n), cp->gbnf_len = ugr->u.s.n;
    }
    int32_t *gt = tokens_per_byte(m, gen, gen_len);
    cp->rd = ag_reader_new(&cp->A, kind == AG_CHAT_PARSER_GEMMA4 ? PC_FORMAT_PEG_GEMMA4 : PC_FORMAT_PEG_NATIVE, stream, gen, gen_len, gt,
                           pp->cont.mode != AG_CONTINUE_NONE, think_nl && kind == AG_CHAT_PARSER_QWEN3_CODER, cp->stops, cp->stop_len,
                           cp->n_stops, why, why_len);
    free(gt);
    if (kind == AG_CHAT_PARSER_AUTO) chatp_direct(cp, a, m, r, raw, schema, 0);
    if (getenv("AG_SAY_GRAMMAR")) {
        jv *o = jv_map(a), *pt = jv_list(a);
        int32_t ks[64];
        const int nk = cp->n_keep;
        memcpy(ks, cp->keep, sizeof(int32_t) * (size_t)nk);
        for (int i = 1; i < nk; i++)
            for (int j = i; j > 0 && ks[j - 1] > ks[j]; j--) { const int32_t t = ks[j]; ks[j] = ks[j - 1]; ks[j - 1] = t; }
        for (int i = 0; i < nk; i++) jv_push(a, pt, jv_int(a, ks[i]));
        jv_set(a, o, "grammar", jv_str(a, cp->gbnf ? cp->gbnf : "", cp->gbnf_len));
        jv_set(a, o, "grammar_lazy", jv_bool(cp->lazy));
        jv_set(a, o, "grammar_triggers", cp->said_triggers ? cp->said_triggers : jv_list(a));
        jv_set(a, o, "preserved_tokens", pt);
        jv_set(a, o, "generation_prompt", jv_str(a, gen, gen_len));
        size_t n;
        char *t = jv_to_json(a, o, &n);
        fprintf(stderr, "grammar said: %.*s\n", (int)n, t);
    }
    return cp->rd ? 0 : 500;
}

static void chatp_close(chatp_t *cp) {
    ag_reader_free(cp->rd);
    cp->rd = NULL;
}

static int chatp_keeps(const chatp_t *cp, int32_t id) {
    for (int i = 0; i < cp->n_keep; i++)
        if (cp->keep[i] == id) return 1;
    return 0;
}

#define LIVE_TAIL 400
typedef struct live {
    srv_t *S;
    long rid;
    long long t0, t_first;
    int n_prompt, written;
    char tail[LIVE_TAIL];
    size_t tail_at, tail_n;
    struct live *next;
} live_t;
static pthread_mutex_t live_mu = PTHREAD_MUTEX_INITIALIZER;
static live_t *lives;

static void live_add(live_t *l) {
    pthread_mutex_lock(&live_mu);
    l->next = lives, lives = l;
    pthread_mutex_unlock(&live_mu);
}

static void live_drop(live_t *l) {
    pthread_mutex_lock(&live_mu);
    for (live_t **p = &lives; *p; p = &(*p)->next)
        if (*p == l) { *p = l->next; break; }
    pthread_mutex_unlock(&live_mu);
}

static void live_word(live_t *l, const char *s, size_t n) {
    pthread_mutex_lock(&live_mu);
    if (!l->written++) l->t_first = now_ns();
    for (size_t i = 0; i < n; i++) {
        l->tail[(l->tail_at + l->tail_n) % LIVE_TAIL] = s[i];
        if (l->tail_n < LIVE_TAIL) l->tail_n++;
        else l->tail_at = (l->tail_at + 1) % LIVE_TAIL;
    }
    pthread_mutex_unlock(&live_mu);
}

static double tenths(double v) { return (double)(long long)(v * 10 + (v < 0 ? -0.5 : 0.5)) / 10; }

static void requests_door(server_t *SV, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *rl = jv_list(a), *ml = jv_list(a);
    const long long now = now_ns();
    char tail[LIVE_TAIL];
    pthread_mutex_lock(&live_mu);
    for (const live_t *l = lives; l; l = l->next) {
        int done = 0, total = 0;
        if (l->S->sv) ag_supervisor_read_so_far(l->S->sv, l->rid, &done, &total);
        const char *phase = l->written ? "writing" : total ? "reading" : "waiting";
        jv *r = jv_map(a);
        jv_set(a, r, "model", jv_str(a, l->S->id, strlen(l->S->id)));
        jv_set(a, r, "phase", jv_str(a, phase, strlen(phase)));
        jv_set(a, r, "seconds", jv_float(a, tenths((double)(now - l->t0) / 1e9)));
        jv_set(a, r, "prompt_tokens", jv_int(a, l->n_prompt));
        jv_set(a, r, "read", jv_int(a, l->written ? l->n_prompt : done));
        jv_set(a, r, "written", jv_int(a, l->written));
        const double ws = l->written > 1 ? (double)(now - l->t_first) / 1e9 : 0;
        if (ws > 0) jv_set(a, r, "words_per_second", jv_float(a, tenths((l->written - 1) / ws)));
        size_t n = 0, s0 = 0;
        for (size_t i = 0; i < l->tail_n; i++) tail[n++] = l->tail[(l->tail_at + i) % LIVE_TAIL];
        while (s0 < n && ((unsigned char)tail[s0] & 0xC0) == 0x80) s0++;
        for (size_t i = n; i > s0 && n - i < 4; i--) {
            const unsigned char c = (unsigned char)tail[i - 1];
            if ((c & 0xC0) == 0x80) continue;
            if (c >= 0xC0 && n - (i - 1) < (size_t)(c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2)) n = i - 1;
            break;
        }
        jv_set(a, r, "last_words", jv_str(a, tail + s0, n - s0));
        jv_push(a, rl, r);
    }
    pthread_mutex_unlock(&live_mu);
    pthread_mutex_lock(&SV->mu);
    for (srv_t *S = SV->models; S; S = S->next) {
        pthread_mutex_lock(&S->mu);
        if (S->state == ST_READY || S->state == ST_PLACING || S->active > 0 || S->waiting > 0 || S->warm) {
            const char *st = S->state == ST_READY ? "on the card" : S->state == ST_PLACING ? "being placed" : S->warm ? "kept warm"
                           : S->state == ST_UNLOADED ? "off the card" : "refused";
            jv *m = jv_map(a);
            jv_set(a, m, "model", jv_str(a, S->id, strlen(S->id)));
            jv_set(a, m, "state", jv_str(a, st, strlen(st)));
            jv_set(a, m, "answering", jv_int(a, S->active));
            jv_set(a, m, "waiting", jv_int(a, S->waiting));
            if (S->line_ns) jv_set(a, m, "in_line_seconds", jv_float(a, tenths((double)(now - S->line_ns) / 1e9)));
            jv_push(a, ml, m);
        }
        pthread_mutex_unlock(&S->mu);
    }
    pthread_mutex_unlock(&SV->mu);
    jv_set(a, o, "requests", rl);
    jv_set(a, o, "models", ml);
    send_json(res, 200, a, o);
    jarena_free(a);
}

static void run(srv_t *S, const prompt_t *pp, int n_predict, const ag_sampling *sp, chatp_t *cp, emit_fn emit, void *ud, result_t *res) {
    const ag_model *m = ag_supervisor_model(S->sv);
    memset(res, 0, sizeof(*res));
    res->t0 = now_ns();
    feed_t f = {0};
    pthread_mutex_init(&f.mu, NULL);
    pthread_cond_init(&f.cv, NULL);
    char why[512];
    const ag_ask_grammar gr = {cp->gbnf, cp->gbnf_len, cp->prefill, cp->n_prefill, cp->lazy, cp->patterns, cp->patterns_len, cp->trig, cp->n_trig};
    const long rid = ag_supervisor_submit_full(S->sv, pp->ids, pp->n_ids, pp->starts, pp->n_starts, n_predict, sp, pp->media, pp->n_media,
                                               cp->gbnf_len ? &gr : NULL, f_word, f_end, f_cached, &f, why, sizeof(why));
    if (rid < 0) {
        res->ended_by = AG_SUP_FAILED;
        snprintf(res->words, sizeof(res->words), "%s", why);
        res->t_first = res->t_end = now_ns();
        return;
    }
    if (test_rid_out) *test_rid_out = rid;
    live_t lv = {.S = S, .rid = rid, .t0 = res->t0, .n_prompt = pp->n_ids};
    live_add(&lv);
    int gone = 0;
    int32_t id;
    char piece[512];
    while (f_next(&f, &id)) {
        res->completion++;
        res->out_ids = realloc(res->out_ids, sizeof(int32_t) * (size_t)(res->n_out + 1));
        res->out_ids[res->n_out++] = id;
        if (!gone && cp->asker >= 0 && (res->n_out & 15) == 0 && ag_http_hung_up(cp->asker)) {
            gone = 1;
            ag_supervisor_cancel(S->sv, rid);
        }
        if (res->stopped || res->read_failed) continue;
        int k = ag_token_piece(m, id, chatp_keeps(cp, id), piece, sizeof(piece));
        if (k < 0) k = 0;
        if (k > (int)sizeof(piece)) k = (int)sizeof(piece);
        live_word(&lv, piece, (size_t)k);
        const int rc = ag_reader_token(cp->rd, id, piece, (size_t)k, 0, gone ? NULL : emit, ud, cp->why, sizeof(cp->why));
        if (rc == 1) {
            res->stopped = 1;
            ag_supervisor_cancel(S->sv, rid);
        } else if (rc == 2 && !gone) {
            gone = 1;
            ag_supervisor_cancel(S->sv, rid);
        } else if (rc < 0) {
            res->read_failed = 1;
            ag_supervisor_cancel(S->sv, rid);
        }
    }
    if (!res->stopped && !res->read_failed && f.why == AG_SUP_EOG) {
        const int rc = ag_reader_token(cp->rd, -1, "", 0, 1, gone ? NULL : emit, ud, cp->why, sizeof(cp->why));
        if (rc < 0) res->read_failed = 1;
        else if (rc == 2) gone = 1;
    }
    if (!res->read_failed && ag_reader_finish(cp->rd, gone ? NULL : emit, ud, cp->why, sizeof(cp->why)) != 0) res->read_failed = 1;
    res->gone = gone;
    res->ended_by = res->stopped ? AG_SUP_EOG : f.why;
    if (f.why == AG_SUP_EOG && !res->stopped) res->completion++;
    live_drop(&lv);
    res->cached = f.cached;
    res->t_first = f.first_ns;
    res->t_end = now_ns();
    snprintf(res->words, sizeof(res->words), "%s", f.words);
    pthread_mutex_destroy(&f.mu);
    pthread_cond_destroy(&f.cv);
    free(f.ids);
}

static const char *g_str(const struct gguf_context *g, const char *key);
static struct gguf_context *facts_of(const char *path);
static const char *const DECISION_ONLY_TYPES[] = {"openjev", "lev", "kev", "nimble", "laya", "clef", "pplx-decider", "vllm-decision2", "vllm-d3",
                                                  "lfm2-d1", "lfm2-d1-omni", "h2o-lightning", "openbmb-minicpm-ocr-jev", "lfm3-d1", "lfm3-d1-omni", NULL};
static const char *const DECISION_NO_TEXT = "This model is a decision model without text generation, use /v1/systemone";
static int decision_only(const srv_t *S) {
    const struct gguf_context *g = facts_of(S->e.file);
    if (!g) return 0;
    char dk[192];
    snprintf(dk, sizeof(dk), "%s.decision.type", g_str(g, "general.architecture"));
    const char *dt = g_str(g, dk);
    for (const char *const *t = DECISION_ONLY_TYPES; *t; t++)
        if (!strcmp(dt, *t)) return 1;
    return 0;
}
static void family_over(const ag_family_defaults *fd, ag_sampling *sp) {
    if (!fd) return;
    if (fd->has & AG_FD_TEMPERATURE) sp->temp = (float)fd->temperature;
    if (fd->has & AG_FD_TOP_P) sp->top_p = (float)fd->top_p;
    if (fd->has & AG_FD_TOP_K) sp->top_k = fd->top_k;
    if (fd->has & AG_FD_MIN_P) sp->min_p = (float)fd->min_p;
    if (fd->has & AG_FD_REPEAT_PENALTY) sp->penalty_repeat = (float)fd->repeat_penalty;
    if (fd->has & AG_FD_PRESENCE_PENALTY) sp->penalty_present = (float)fd->presence_penalty;
}
static const ag_family_defaults *family_for(const ag_entry *e, const struct gguf_context *g) {
    const ag_family_defaults *fd = ag_library_family_of(e->name);
    if (!fd && e->from[0]) fd = ag_library_family_of(e->from);
    if (!fd) fd = ag_library_family_of(e->file);
    if (!fd && g) fd = ag_library_family_of(g_str(g, "general.name"));
    if (!fd && g) fd = ag_library_family_of(g_str(g, "general.basename"));
    return fd;
}

static void settings_over(const ag_entry *e, ag_sampling *sp) {
    if (e->has & AG_FD_TEMPERATURE) sp->temp = (float)e->temperature;
    if (e->has & AG_FD_TOP_P) sp->top_p = (float)e->top_p;
    if (e->has & AG_FD_TOP_K) sp->top_k = e->top_k;
    if (e->has & AG_FD_MIN_P) sp->min_p = (float)e->min_p;
    if (e->has & AG_FD_REPEAT_PENALTY) sp->penalty_repeat = (float)e->repeat_penalty;
    if (e->has & AG_FD_PRESENCE_PENALTY) sp->penalty_present = (float)e->presence_penalty;
    if (e->has & AG_FD_FREQUENCY_PENALTY) sp->penalty_freq = (float)e->frequency_penalty;
    if (e->has & AG_FD_REPEAT_LAST_N) sp->penalty_last_n = e->repeat_last_n;
}

static void sampling_of(const srv_t *S, const jv *o, ag_sampling *sp, int *n_predict, int ollama, int thinking) {
    ag_sampling_defaults(sp, ag_supervisor_model(S->sv));
    family_over(thinking && S->fam_think ? S->fam_think : S->fam, sp);
    settings_over(&S->e, sp);
    if (!o || o->t != J_MAP) return;
    double v;
    if (num_of(jv_get(o, "temperature"), &v)) sp->temp = (float)v;
    if (num_of(jv_get(o, "top_p"), &v)) sp->top_p = (float)v;
    if (num_of(jv_get(o, "top_k"), &v)) sp->top_k = (int)v;
    if (num_of(jv_get(o, "min_p"), &v)) sp->min_p = (float)v;
    if (num_of(jv_get(o, "presence_penalty"), &v)) sp->penalty_present = (float)v;
    if (num_of(jv_get(o, "frequency_penalty"), &v)) sp->penalty_freq = (float)v;
    if (num_of(jv_get(o, "repeat_penalty"), &v)) sp->penalty_repeat = (float)v;
    if (num_of(jv_get(o, "repeat_last_n"), &v)) sp->penalty_last_n = (int)v;
    if (num_of(jv_get(o, "seed"), &v) && v >= 0) sp->seed = (uint32_t)v;
    if (n_predict) {
        if (ollama ? num_of(jv_get(o, "num_predict"), &v) : (num_of(jv_get(o, "max_tokens"), &v) || num_of(jv_get(o, "max_completion_tokens"), &v)))
            if (v > 0 && v < *n_predict) *n_predict = (int)v;
    }
}

static jv *stops_of(jarena *a, const jv *v) {
    if (!v) return NULL;
    if (is_str(v)) {
        jv *l = jv_list(a);
        jv_push(a, l, (jv *)v);
        return l;
    }
    return v->t == J_LIST ? (jv *)v : NULL;
}

static jv *stops_with_card(jarena *a, const srv_t *S, jv *stops) {
    if (!S->e.stopwords[0]) return stops;
    jv *l = jv_list(a);
    for (size_t i = 0; stops && stops->t == J_LIST && i < stops->u.l.n; i++) jv_push(a, l, stops->u.l.a[i]);
    for (const char *p = S->e.stopwords; *p;) {
        const char *nl = strchr(p, '\n');
        const size_t n = nl ? (size_t)(nl - p) : strlen(p);
        if (n) jv_push(a, l, jv_str(a, p, n));
        p += n + (nl ? 1 : 0);
    }
    return l;
}

static char *with_card_system(jarena *a, const srv_t *S, const char *body, size_t len, size_t *out_len) {
    const char *sp = S->e.system_prompt[0] ? S->e.system_prompt : S->osystem;
    if (!sp || !*sp) return NULL;
    char why[128];
    jv *r = jv_from_json(a, body, len, why, sizeof(why));
    jv *ms = r && r->t == J_MAP ? jv_get(r, "messages") : NULL;
    if (!ms || ms->t != J_LIST) return NULL;
    for (size_t i = 0; i < ms->u.l.n; i++)
        if (str_is(jv_get(ms->u.l.a[i], "role"), "system")) return NULL;
    jv *sys = jv_map(a), *nl = jv_list(a);
    jv_set(a, sys, "role", jv_str(a, "system", 6));
    jv_set(a, sys, "content", jv_str(a, sp, strlen(sp)));
    jv_push(a, nl, sys);
    for (size_t i = 0; i < ms->u.l.n; i++) jv_push(a, nl, ms->u.l.a[i]);
    jv_set(a, r, "messages", nl);
    return jv_dump(a, r, out_len);
}

static void chunk_head(jarena *a, jv *o, long created, const char *id, const char *model) {
    jv_set(a, o, "created", jv_int(a, created));
    jv_set(a, o, "object", jv_str(a, "chat.completion.chunk", 21));
    jv_set(a, o, "id", jv_str(a, id, strlen(id)));
    jv_set(a, o, "model", jv_str(a, model, strlen(model)));
}

static jv *usage_of(jarena *a, int prompt, int answer) {
    jv *u = jv_map(a);
    jv_set(a, u, "prompt_tokens", jv_int(a, prompt));
    jv_set(a, u, "completion_tokens", jv_int(a, answer));
    jv_set(a, u, "total_tokens", jv_int(a, prompt + answer));
    return u;
}

static void send_usage(ag_http_res *res, long created, const char *id, const char *model, int prompt, int answer) {
    jarena *a = jarena_new();
    jv *o = jv_map(a);
    chunk_head(a, o, created, id, model);
    jv_set(a, o, "choices", jv_list(a));
    jv_set(a, o, "usage", usage_of(a, prompt, answer));
    size_t n = 0;
    char *js = jv_dump(a, o, &n);
    buf_t ev = {0};
    b_add(&ev, "data: ", 6), b_add(&ev, js, n), b_add(&ev, "\n\n", 2);
    (void)ag_http_stream_write(res, ev.s, ev.n);
    free(ev.s);
    jarena_free(a);
}

static int send_chunk(ag_http_res *res, long created, const char *id, const char *model, jv *delta, const char *finish) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *choices = jv_list(a), *c = jv_map(a);
    chunk_head(a, o, created, id, model);
    jv_set(a, c, "index", jv_int(a, 0));
    jv_set(a, c, "finish_reason", finish ? jv_str(a, finish, strlen(finish)) : jv_none());
    jv_set(a, c, "delta", jv_copy(a, delta));
    jv_push(a, choices, c);
    jv_set(a, o, "choices", choices);
    size_t n = 0;
    char *js = jv_dump(a, o, &n);
    buf_t ev = {0};
    b_add(&ev, "data: ", 6);
    b_add(&ev, js, n);
    b_add(&ev, "\n\n", 2);
    const int rc = ag_http_stream_write(res, ev.s, ev.n);
    free(ev.s);
    jarena_free(a);
    return rc;
}

typedef struct {
    srv_t *S;
    ag_http_res *res;
    int stream, has_tools;
    long created;
    const char *cid;
} oa_emit_t;

static int oa_emit(int kind, const char *s, size_t n, void *ud) {
    oa_emit_t *e = ud;
    if (!e->stream) return 0;
    jarena *a = jarena_new();
    jv *d = jv_map(a);
    jv_set(a, d, "content", kind == K_CONTENT ? jv_str(a, s, n) : jv_none());
    if (kind == K_REASONING) jv_set(a, d, "reasoning", jv_str(a, s, n));
    const int rc = send_chunk(e->res, e->created, e->cid, e->S->id, d, NULL);
    jarena_free(a);
    return rc;
}

static void openai_chat(srv_t *S, const ag_http_req *req, ag_http_res *res) {
    const long long tA = now_ns();
    char why[1024];
    jarena *a = jarena_new();
    jv *r = jv_from_json(a, req->body, req->body_len, why, sizeof(why));
    if (!r || r->t != J_MAP) {
        send_error(res, 400, "the request is not JSON", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (enter(S, why, sizeof(why)) != 0) {
        send_error(res, 503, why, "server_error");
        jarena_free(a);
        return;
    }
    prompt_t pp = {0};
    const long long tE = now_ns();
    size_t cbl = 0;
    const char *cb = with_card_system(a, S, req->body, req->body_len, &cbl);
    const int st = prepare(S, cb ? cb : req->body, cb ? cbl : req->body_len, NULL, 0, NULL, &pp, why, sizeof(why));
    if (st) {
        send_error(res, st, why, "");
        prompt_free(&pp);
        leave(S);
        jarena_free(a);
        return;
    }
    const long long tP = now_ns();
    int n_predict = ag_supervisor_place(S->sv)->n_ctx - pp.n_ids;
    ag_sampling sp;
    sampling_of(S, r, &sp, &n_predict, 0, pp.thinking);
    jv *stv = jv_get(r, "stream");
    const int stream = stv && stv->t == J_BOOL && stv->u.b;
    const jv *tools = jv_get(r, "tools");
    const int has_tools = tools && tools->t == J_LIST && tools->u.l.n > 0;
    char cid[37];
    uuid4(cid);
    const long created = (long)time(NULL);
    chatp_t cp;
    const int cst = chatp_open(S, a, r, &pp, stream, 0, 1, stops_with_card(a, S, stops_of(a, jv_get(r, "stop"))), &cp, why, sizeof(why));
    if (cst) {
        send_error(res, cst, why, cst == 500 ? "server_error" : "invalid_request_error");
        chatp_close(&cp);
        prompt_free(&pp);
        leave(S);
        jarena_free(a);
        return;
    }
    int gone = 0;
    if (!stream) cp.asker = ag_http_fd(res);
    if (stream) {
        ag_http_stream_begin(res, 200, "text/event-stream", NULL);
        if (!has_tools) {
            jv *d = jv_map(a);
            jv_set(a, d, "role", jv_str(a, "assistant", 9));
            jv_set(a, d, "content", jv_none());
            if (send_chunk(res, created, cid, S->id, d, NULL) != 0) gone = 1;
        }
    }
    oa_emit_t e = {S, res, stream && !gone, has_tools, created, cid};
    result_t rs;
    run(S, &pp, n_predict, &sp, &cp, oa_emit, &e, &rs);
    gone = gone || rs.gone;
    const pc_msg *msg_r = ag_reader_msg(cp.rd);
    const int n_calls = rs.read_failed ? 0 : msg_r->n_calls;
    const char *finish = n_calls ? "tool_calls" : rs.ended_by == AG_SUP_LENGTH ? "length" : "stop";
    if (rs.read_failed && !stream) {
        send_error(res, 500, cp.why, "server_error");
    } else if (rs.read_failed) {
        if (!gone) {
            jv *eo = jv_map(a), *er = jv_map(a);
            jv_set(a, er, "code", jv_int(a, 500));
            jv_set(a, er, "message", jv_str(a, cp.why, strlen(cp.why)));
            jv_set(a, er, "type", jv_str(a, "server_error", 12));
            jv_set(a, eo, "error", er);
            size_t el = 0;
            const char *ej = jv_dump(a, eo, &el);
            buf_t line = {0};
            b_add(&line, "data: ", 6), b_add(&line, ej, el), b_add(&line, "\n\n", 2);
            ag_http_stream_write(res, line.s, line.n);
            free(line.s);
        }
    } else if (rs.ended_by == AG_SUP_FAILED && !stream) {
        send_error(res, 500, rs.words[0] ? rs.words : "the answer could not be written", "server_error");
    } else if (stream) {
        for (int i = 0; i < n_calls && !gone; i++) {
            const pc_call *fn = &msg_r->calls[i];
            char tid[33];
            random_from(tid, 32, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", 62);
            for (int part = 0; part < 2 && !gone; part++) {
                jv *d = jv_map(a), *tcs = jv_list(a), *tc = jv_map(a), *fo = jv_map(a);
                jv_set(a, d, "role", jv_str(a, "assistant", 9));
                jv_set(a, d, "content", jv_none());
                jv_set(a, tc, "index", jv_int(a, i));
                jv_set(a, tc, "id", jv_str(a, tid, 32));
                jv_set(a, tc, "type", jv_str(a, "function", 8));
                if (part == 0) {
                    jv_set(a, fo, "name", jv_str(a, fn->name.s ? fn->name.s : "", fn->name.n));
                    jv_set(a, fo, "arguments", jv_str(a, "", 0));
                } else {
                    jv_set(a, fo, "arguments", jv_str(a, fn->arguments.s ? fn->arguments.s : "", fn->arguments.n));
                }
                jv_set(a, tc, "function", fo);
                jv_push(a, tcs, tc);
                jv_set(a, d, "tool_calls", tcs);
                if (send_chunk(res, created, cid, S->id, d, NULL) != 0) gone = 1;
            }
        }
        if (!gone) {
            jv *d = jv_map(a);
            jv_set(a, d, "content", jv_none());
            send_chunk(res, created, cid, S->id, d, finish);
            const jv *so = jv_get(r, "stream_options"), *iu = so && so->t == J_MAP ? jv_get(so, "include_usage") : NULL;
            if (iu && iu->t == J_BOOL && iu->u.b) send_usage(res, created, cid, S->id, pp.n_ids, rs.completion);
            ag_http_stream_write(res, "data: [DONE]\n\n", 14);
        }
    } else {
        jv *o = jv_map(a), *choices = jv_list(a), *c = jv_map(a), *msg = jv_map(a), *usage = jv_map(a);
        jv_set(a, o, "created", jv_int(a, created));
        jv_set(a, o, "object", jv_str(a, "chat.completion", 15));
        jv_set(a, o, "id", jv_str(a, cid, strlen(cid)));
        jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
        jv_set(a, c, "index", jv_int(a, 0));
        jv_set(a, c, "finish_reason", jv_str(a, finish, strlen(finish)));
        jv_set(a, msg, "role", jv_str(a, "assistant", 9));
        jv_set(a, msg, "content", jv_str(a, msg_r->content.s ? msg_r->content.s : "", msg_r->content.n));
        if (n_calls) {
            jv *tcs = jv_list(a);
            for (int i = 0; i < n_calls; i++) {
                jv *tc = jv_map(a);
                char tid[33];
                random_from(tid, 32, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", 62);
                jv_set(a, tc, "index", jv_int(a, i));
                jv_set(a, tc, "id", jv_str(a, tid, 32));
                jv_set(a, tc, "type", jv_str(a, "function", 8));
                jv *fo = jv_map(a);
                jv_set(a, fo, "name", jv_str(a, msg_r->calls[i].name.s ? msg_r->calls[i].name.s : "", msg_r->calls[i].name.n));
                jv_set(a, fo, "arguments", jv_str(a, msg_r->calls[i].arguments.s ? msg_r->calls[i].arguments.s : "", msg_r->calls[i].arguments.n));
                jv_set(a, tc, "function", fo);
                jv_push(a, tcs, tc);
            }
            jv_set(a, msg, "tool_calls", tcs);
        }
        if (msg_r->reasoning.n) jv_set(a, msg, "reasoning", jv_str(a, msg_r->reasoning.s, msg_r->reasoning.n));
        jv_set(a, c, "message", msg);
        jv_push(a, choices, c);
        jv_set(a, o, "choices", choices);
        jv_set(a, usage, "prompt_tokens", jv_int(a, pp.n_ids));
        jv_set(a, usage, "completion_tokens", jv_int(a, rs.completion));
        jv_set(a, usage, "total_tokens", jv_int(a, pp.n_ids + rs.completion));
        jv_set(a, o, "usage", usage);
        send_json(res, 200, a, o);
    }
    prompt_free(&pp);
    free(rs.out_ids);
    chatp_close(&cp);
    if (getenv("AG_SAY_TIMES"))
        fprintf(stderr, "request of %d tokens, at %.1f ms: read and let in %.1f ms, its prompt made %.1f, submitted at %.1f, its first word "
                "after %.1f, its end after %.1f, its answer sent %.1f later\n", pp.n_ids, tA / 1e6, (tE - tA) / 1e6, (tP - tE) / 1e6, rs.t0 / 1e6,
                (rs.t_first - rs.t0) / 1e6, (rs.t_end - rs.t0) / 1e6, (now_ns() - rs.t_end) / 1e6);
    leave(S);
    jarena_free(a);
}

typedef struct facts {
    char path[4096];
    long long mtime;
    struct gguf_context *g;
    struct facts *next;
} facts_t;
static pthread_mutex_t facts_mu = PTHREAD_MUTEX_INITIALIZER;
static facts_t *facts_list;

static struct gguf_context *facts_of(const char *path) {
    struct stat sb;
    if (!path || !*path || stat(path, &sb) != 0) return NULL;
    pthread_mutex_lock(&facts_mu);
    for (facts_t *f = facts_list; f; f = f->next)
        if (!strcmp(f->path, path) && f->mtime == (long long)sb.st_mtime) {
            pthread_mutex_unlock(&facts_mu);
            return f->g;
        }
    struct gguf_init_params ip = {.no_alloc = true, .ctx = NULL};
    struct gguf_context *g = ag_file_is_gguf(path) ? gguf_init_from_file(path, ip) : NULL;
    if (g) {
        facts_t *f = calloc(1, sizeof(*f));
        snprintf(f->path, sizeof(f->path), "%s", path);
        f->mtime = (long long)sb.st_mtime;
        f->g = g;
        f->next = facts_list;
        facts_list = f;
    }
    pthread_mutex_unlock(&facts_mu);
    return g;
}

static int g_num(const struct gguf_context *g, const char *key, double *out) {
    const int64_t k = g ? gguf_find_key(g, key) : -1;
    if (k < 0) return -1;
    switch (gguf_get_kv_type(g, k)) {
        case GGUF_TYPE_FLOAT32: *out = gguf_get_val_f32(g, k); return 0;
        case GGUF_TYPE_FLOAT64: *out = gguf_get_val_f64(g, k); return 0;
        case GGUF_TYPE_INT32: *out = gguf_get_val_i32(g, k); return 0;
        case GGUF_TYPE_UINT32: *out = gguf_get_val_u32(g, k); return 0;
        case GGUF_TYPE_INT64: *out = (double)gguf_get_val_i64(g, k); return 0;
        case GGUF_TYPE_UINT64: *out = (double)gguf_get_val_u64(g, k); return 0;
        case GGUF_TYPE_INT16: *out = gguf_get_val_i16(g, k); return 0;
        case GGUF_TYPE_UINT16: *out = gguf_get_val_u16(g, k); return 0;
        case GGUF_TYPE_INT8: *out = gguf_get_val_i8(g, k); return 0;
        case GGUF_TYPE_UINT8: *out = gguf_get_val_u8(g, k); return 0;
        default: return -1;
    }
}

static const char *g_str(const struct gguf_context *g, const char *key) {
    const int64_t k = g ? gguf_find_key(g, key) : -1;
    return k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING ? gguf_get_val_str(g, k) : "";
}

static void defaults_for(const struct gguf_context *g, const ag_entry *e, ag_sampling *sp) {
    ag_sampling_defaults(sp, NULL);
    {
        const ag_family_defaults *fd = family_for(e, g);
        const char *t = g_str(g, "tokenizer.chat_template");
        const ag_family_defaults *ft = strstr(t, "think") ? ag_library_family_thinking_of(fd) : NULL;
        family_over(ft ? ft : fd, sp);
    }
    double v;
    if (g_num(g, "general.sampling.top_k", &v) == 0) sp->top_k = (int)v;
    if (g_num(g, "general.sampling.top_p", &v) == 0) sp->top_p = (float)v;
    if (g_num(g, "general.sampling.min_p", &v) == 0) sp->min_p = (float)v;
    if (g_num(g, "general.sampling.temp", &v) == 0) sp->temp = (float)v;
    if (g_num(g, "general.sampling.penalty_last_n", &v) == 0) sp->penalty_last_n = (int)v;
    if (g_num(g, "general.sampling.penalty_repeat", &v) == 0) sp->penalty_repeat = (float)v;
    settings_over(e, sp);
}

static double params_of(const struct gguf_context *g) {
    double params = 0;
    for (int64_t t = 0; g && t < gguf_get_n_tensors(g); t++) {
        const enum ggml_type ty = gguf_get_tensor_type(g, t);
        params += (double)gguf_get_tensor_size(g, t) / (double)ggml_type_size(ty) * (double)ggml_blck_size(ty);
    }
    return params;
}

static void human_count(double n, char out[32]) {
    const char *unit = "";
    double d = n;
    if (n >= 1e12) d = n / 1e12, unit = "T";
    else if (n >= 1e9) d = n / 1e9, unit = "B";
    else if (n >= 1e6) d = n / 1e6, unit = "M";
    else if (n >= 1e3) d = n / 1e3, unit = "K";
    snprintf(out, 32, "%.2f", d);
    size_t k = strlen(out);
    while (k && out[k - 1] == '0') out[--k] = 0;
    if (k && out[k - 1] == '.') out[--k] = 0;
    strcat(out, unit);
}

enum { D_LENGTHS = 1, D_RUNNER = 2 };
static jv *details_of(jarena *a, const struct gguf_context *g, int with) {
    jv *d = jv_map(a), *fam = jv_list(a);
    const char *arch = g_str(g, "general.architecture");
    jv_set(a, d, "parent_model", jv_str(a, "", 0));
    jv_set(a, d, "format", jv_str(a, "gguf", 4));
    jv_set(a, d, "family", jv_str(a, arch, strlen(arch)));
    jv_push(a, fam, jv_str(a, arch, strlen(arch)));
    jv_set(a, d, "families", fam);
    const double params = params_of(g);
    char sz[32] = "";
    if (params > 0) human_count(params, sz);
    jv_set(a, d, "parameter_size", jv_str(a, sz, strlen(sz)));
    static const char *ftypes[] = {"F32", "F16", "Q4_0", "Q4_1", "Q4_1_SOME_F16", "Q4_2", "Q4_3", "Q8_0", "Q5_0", "Q5_1", "Q2_K", "Q3_K_S",
                                   "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "IQ2_XXS", "IQ2_XS", "Q2_K_S",
                                   "IQ3_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ3_M", "IQ2_S", "IQ2_M", "IQ4_XS", "IQ1_M", "BF16"};
    const char *q = "";
    double v;
    if (g_num(g, "general.file_type", &v) == 0 && v >= 0 && v < (double)(sizeof(ftypes) / sizeof(*ftypes))) q = ftypes[(int)v];
    jv_set(a, d, "quantization_level", jv_str(a, q, strlen(q)));
    if (with & D_LENGTHS) {
        char key[160];
        snprintf(key, sizeof(key), "%s.context_length", arch);
        if (g_num(g, key, &v) == 0) jv_set(a, d, "context_length", jv_int(a, (long long)v));
        snprintf(key, sizeof(key), "%s.embedding_length", arch);
        if (g_num(g, key, &v) == 0) jv_set(a, d, "embedding_length", jv_int(a, (long long)v));
    }
    if (with & D_RUNNER) jv_set(a, d, "runner", jv_str(a, "aigearbox", 9));
    return d;
}

static const char *sound_family(const char *file, const char **format) {
    const char *f = ag_hear_family_of(file);
    if (f) { *format = strcmp(f, "whisper") ? "gguf" : "ggml"; return f; }
    f = ag_speak_family_of(file);
    if (f) { *format = strcmp(f, "kokoro") ? "gguf" : "pytorch"; return f; }
    f = ag_paint_family_of(file);
    if (f) { *format = "gguf"; return f; }
    f = ag_compose_family_of(file);
    if (f) { *format = "gguf"; return f; }
    f = ag_film_family_of(file);
    if (f) { *format = "safetensors"; return f; }
    f = ag_separate_family_of(file);
    if (f) { *format = "pytorch"; return f; }
    f = ag_lips_family_of(file);
    if (f) { *format = "pytorch"; return f; }
    return NULL;
}

static const char *sound_door(const srv_t *S) {
    return S->lipsyncs ? "it makes a speaker's lips follow a line, at /v1/video/lip-sync" : S->separates ? "it separates a song into its parts, at /v1/audio/separate" : S->films ? "it films, at /video" : S->composes ? "it composes, at /v1/sound-generation" : S->paints ? "it paints, at /v1/images/generations" : S->speaks ? "it speaks, at /v1/audio/speech" : "it hears, at /v1/audio/transcriptions";
}

static jv *sound_details(jarena *a, const char *fam, const char *format) {
    jv *d = jv_map(a), *fams = jv_list(a);
    jv_set(a, d, "parent_model", jv_str(a, "", 0));
    jv_set(a, d, "format", jv_str(a, format, strlen(format)));
    jv_set(a, d, "family", jv_str(a, fam, strlen(fam)));
    jv_push(a, fams, jv_str(a, fam, strlen(fam)));
    jv_set(a, d, "families", fams);
    jv_set(a, d, "parameter_size", jv_str(a, "", 0));
    jv_set(a, d, "quantization_level", jv_str(a, "", 0));
    return d;
}

static jv *capabilities_of(jarena *a, const struct gguf_context *g) {
    jv *c = jv_list(a);
    const char *t = g_str(g, "tokenizer.chat_template");
    jv_push(a, c, jv_str(a, "completion", 10));
    if (strstr(t, "tools")) jv_push(a, c, jv_str(a, "tools", 5));
    if (strstr(t, "think")) jv_push(a, c, jv_str(a, "thinking", 8));
    return c;
}

static void modified_of(const ag_entry *e, char out[40]) {
    if (e->mtime) rfc3339(out, (time_t)e->mtime, (long)e->mtime_ns);
    else out[0] = 0;
}

static void oname_of(const char *name, char *out, size_t n) { snprintf(out, n, strchr(name, ':') ? "%s" : "%s:latest", name); }

static jv *loaded_of(jarena *a, server_t *SV, const char *name) {
    jv *l = jv_none();
    pthread_mutex_lock(&SV->mu);
    for (srv_t *S = SV->models; S; S = S->next) {
        if (strcmp(S->e.name, name)) continue;
        pthread_mutex_lock(&S->mu);
        if (S->state == ST_READY && S->sv) {
            const ag_place *pl = ag_supervisor_place(S->sv);
            l = jv_map(a);
            jv_set(a, l, "window", jv_int(a, pl->n_ctx));
            jv_set(a, l, "slots", jv_int(a, ag_supervisor_slots(S->sv)));
            jv_set(a, l, "size", jv_int(a, (long long)(pl->card_bytes + pl->memory_bytes + pl->ram_bytes)));
            jv_set(a, l, "card_bytes", jv_int(a, (long long)pl->card_bytes));
            jv_set(a, l, "expires_at", jv_none());
        }
        pthread_mutex_unlock(&S->mu);
    }
    pthread_mutex_unlock(&SV->mu);
    return l;
}

static jv *model_head(jarena *a, server_t *SV, const ag_entry *e) {
    jv *m = jv_map(a);
    char modified[40];
    modified_of(e, modified);
    const char *ff = "";
    const char *sf = sound_family(e->file, &ff);
    jv *d = sf ? sound_details(a, sf, ff) : details_of(a, facts_of(e->file), 0);
    jv_set(a, m, "id", jv_str(a, e->name, strlen(e->name)));
    jv_set(a, m, "object", jv_str(a, "model", 5));
    jv_set(a, m, "created", jv_int(a, e->mtime));
    jv_set(a, m, "owned_by", jv_str(a, "aigearbox", 9));
    jv_set(a, m, "size", jv_int(a, e->size));
    jv_set(a, m, "digest", jv_str(a, e->digest, strlen(e->digest)));
    jv_set(a, m, "modified_at", jv_str(a, modified, strlen(modified)));
    jv_set(a, m, "family", jv_get(d, "family"));
    jv_set(a, m, "parameter_size", jv_get(d, "parameter_size"));
    jv_set(a, m, "quantization", jv_get(d, "quantization_level"));
    jv_set(a, m, "loaded", loaded_of(a, SV, e->name));
    return m;
}

static void models_list(server_t *SV, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *data = jv_list(a);
    for (int i = 0, n = ag_library_count(SV->lib); i < n; i++) {
        ag_entry e;
        if (ag_library_get(SV->lib, i, &e) == 0) jv_push(a, data, model_head(a, SV, &e));
    }
    jv_set(a, o, "object", jv_str(a, "list", 4));
    jv_set(a, o, "data", data);
    send_json(res, 200, a, o);
    jarena_free(a);
}

static int by_key(const void *x, const void *y) { return strcmp(*(const char *const *)x, *(const char *const *)y); }

static jv *model_info_of(jarena *a, const struct gguf_context *g) {
    jv *mi = jv_map(a);
    const int64_t n = g ? gguf_get_n_kv(g) : 0;
    const char **keys = malloc(sizeof(char *) * (size_t)(n + 1));
    int64_t nk = 0;
    for (int64_t k = 0; k < n; k++)
        if (strcmp(gguf_get_key(g, k), "general.name") && strcmp(gguf_get_key(g, k), "tokenizer.chat_template")) keys[nk++] = gguf_get_key(g, k);
    keys[nk++] = "general.parameter_count";
    qsort(keys, (size_t)nk, sizeof(char *), by_key);
    for (int64_t i = 0; i < nk; i++) {
        const char *key = keys[i];
        if (!strcmp(key, "general.parameter_count")) { jv_set(a, mi, key, jv_int(a, (long long)params_of(g))); continue; }
        const int64_t k = gguf_find_key(g, key);
        const enum gguf_type t = gguf_get_kv_type(g, k);
        jv *v = NULL;
        double d;
        if (t == GGUF_TYPE_STRING) {
            if (strcmp(key, "tokenizer.chat_template") == 0) continue;
            const char *s = gguf_get_val_str(g, k);
            v = jv_str(a, s, strlen(s));
        } else if (t == GGUF_TYPE_BOOL) {
            v = jv_bool(gguf_get_val_bool(g, k));
        } else if (t == GGUF_TYPE_ARRAY) {
            const enum gguf_type at = gguf_get_arr_type(g, k);
            const size_t an = gguf_get_arr_n(g, k);
            v = jv_list(a);
            if (an <= 64 && at != GGUF_TYPE_STRING) {
                const void *data = gguf_get_arr_data(g, k);
                for (size_t i = 0; i < an; i++) {
                    switch (at) {
                        case GGUF_TYPE_BOOL: jv_push(a, v, jv_bool(((const int8_t *)data)[i])); break;
                        case GGUF_TYPE_INT32: jv_push(a, v, jv_int(a, ((const int32_t *)data)[i])); break;
                        case GGUF_TYPE_UINT32: jv_push(a, v, jv_int(a, ((const uint32_t *)data)[i])); break;
                        case GGUF_TYPE_INT8: jv_push(a, v, jv_int(a, ((const int8_t *)data)[i])); break;
                        case GGUF_TYPE_UINT8: jv_push(a, v, jv_int(a, ((const uint8_t *)data)[i])); break;
                        default: break;
                    }
                }
            } else if (an <= 64) {
                for (size_t i = 0; i < an; i++) {
                    const char *s = gguf_get_arr_str(g, k, i);
                    jv_push(a, v, jv_str(a, s, strlen(s)));
                }
            }
        } else if (g_num(g, key, &d) == 0) {
            if (t == GGUF_TYPE_FLOAT32) {
                char num[64], why[16];
                for (int prec = 1; prec <= 9; prec++) {
                    snprintf(num, sizeof(num), "%.*g", prec, d);
                    if (strtof(num, NULL) == (float)d) break;
                }
                if (!strpbrk(num, ".e")) strcat(num, ".0");
                v = jv_from_json(a, num, strlen(num), why, sizeof(why));
            } else if (t == GGUF_TYPE_FLOAT64) {
                char num[64], why[16];
                snprintf(num, sizeof(num), "%.17g", d);
                if (!strpbrk(num, ".e")) strcat(num, ".0");
                v = jv_from_json(a, num, strlen(num), why, sizeof(why));
            } else {
                v = jv_int(a, (long long)d);
            }
        }
        if (v) jv_set(a, mi, key, v);
    }
    free(keys);
    return mi;
}

static void model_not_found(ag_http_res *res, const char *name) {
    char m[700];
    if (!name || !*name) {
        send_error(res, 400, "the request names no \"model\"", "invalid_request_error");
        return;
    }
    snprintf(m, sizeof(m), "model \"%.512s\" not found. To see available models, call GET /v1/models", name);
    send_error(res, 404, m, "invalid_request_error");
}

static int name_of(const jv *v, char *out, size_t n) {
    if (!is_str(v)) return 0;
    snprintf(out, n, "%.*s", (int)v->u.s.n, v->u.s.s);
    return 1;
}

static void title_of(server_t *SV, const ag_entry *e, char *out, size_t n) {
    const char *t = ag_offer_title(e->name);
    if (t) { snprintf(out, n, "%s", t); return; }
    out[0] = 0;
    for (int i = 0, k = ag_library_count(SV->lib); e->digest[0] && i < k; i++) {
        ag_entry o;
        if (ag_library_get(SV->lib, i, &o) != 0 || strcmp(o.digest, e->digest) || !strcmp(o.name, e->name)) continue;
        if ((t = ag_offer_title(o.name)) != NULL) { snprintf(out, n, "%s", t); return; }
        if (!out[0]) snprintf(out, n, "%s", o.name);
    }
}

static void model_show(server_t *SV, const char *asked, ag_http_res *res) {
    char nm[512];
    ag_entry e;
    snprintf(nm, sizeof(nm), "%s", asked);
    const int pk = ag_position_index(nm);
    if (pk >= 0) {
        char pos[AG_N_POSITIONS][256];
        positions_now(SV, pos);
        if (pos[pk][0]) snprintf(nm, sizeof(nm), "%s", pos[pk]);
    }
    if (!nm[0] || ag_library_find(SV->lib, nm, &e) != 0) { model_not_found(res, asked); return; }
    const struct gguf_context *g = facts_of(e.file);
    const char *ff = "";
    const char *hf = sound_family(e.file, &ff);
    jarena *a = jarena_new();
    jv *o = model_head(a, SV, &e), *card = ag_library_card_settings(SV->lib, a, e.name);
    if (card) {
        jv_del(card, "name");
        jv_del(card, "from");
    }
    jv_set(a, o, "card", card ? card : jv_map(a));
    if (hf) {
        char mf[1200];
        snprintf(mf, sizeof(mf), "FROM %.1100s\n", e.file);
        jv_set(a, o, "modelfile", jv_str(a, mf, strlen(mf)));
        jv_set(a, o, "parameters", jv_str(a, "", 0));
        jv_set(a, o, "template", jv_str(a, "", 0));
        jv_set(a, o, "details", sound_details(a, hf, ff));
        jv_set(a, o, "model_info", jv_map(a));
        jv_set(a, o, "capabilities", jv_list(a));
        char title[300];
        title_of(SV, &e, title, sizeof(title));
        if (title[0]) jv_set(a, o, "title", jv_str(a, title, strlen(title)));
        char *vs = ag_speak_voices_spoken(e.file, e.companions);
        if (vs) {
            jv *vl = jv_list(a);
            for (char *p = vs, *c; p && *p; p = c ? c + 1 : NULL) {
                c = strchr(p, ',');
                const size_t l = c ? (size_t)(c - p) : strlen(p);
                if (l) jv_push(a, vl, jv_str(a, p, l));
            }
            jv_set(a, o, "voices", vl);
            free(vs);
        }
        const char *mfam = ag_compose_family_of(e.file);
        if (mfam) {
            jv *ol = jv_list(a);
            jv_push(a, ol, jv_str(a, "seconds", 7));
            if (!strcmp(mfam, "acestep")) jv_push(a, ol, jv_str(a, "lyrics", 6)), jv_push(a, ol, jv_str(a, "sings", 5));
            const char *ways = ag_compose_ways(e.file);
            if (ways) jv_push(a, ol, jv_str(a, "audio", 5));
            for (const char *w = ways ? strstr(ways, "rework") : NULL; w && (w = strchr(w, ' '));) {
                const char *e2 = strchr(++w, ' ');
                jv_push(a, ol, jv_str(a, w, e2 ? (size_t)(e2 - w) : strlen(w)));
            }
            jv_set(a, o, "options", ol);
        }
        send_json(res, 200, a, o);
        jarena_free(a);
        return;
    }
    if (!g) { send_error(res, 500, "the model's file could not be read", "server_error"); jarena_free(a); return; }
    ag_sampling sp;
    defaults_for(g, &e, &sp);
    char *tmpl_layer = e.template_card[0] ? ag_library_template_text(SV->lib, &e) : e.template_[0] ? ag_library_blob_text(SV->lib, e.template_) : NULL;
    char *lic_layer = e.license_[0] ? ag_library_blob_text(SV->lib, e.license_) : NULL;
    char *sys_layer = !e.system_prompt[0] && e.system_[0] ? ag_library_blob_text(SV->lib, e.system_) : NULL;
    const char *system = e.system_prompt[0] ? e.system_prompt : sys_layer && *sys_layer ? sys_layer : "";
    const char *tmpl = tmpl_layer && *tmpl_layer ? tmpl_layer : g_str(g, "tokenizer.chat_template");
    const char *lic = lic_layer && *lic_layer ? lic_layer : g_str(g, "general.license");
    char params[4096] = "", mf[16384];
    int pn = 0, mn = snprintf(mf, sizeof(mf), "# Modelfile generated by \"aigearbox show\"\n# To build a new Modelfile based on this, replace FROM "
                                             "with:\n# FROM %s\n\nFROM %s\n", e.name, e.from[0] && strcmp(e.from, e.name) ? e.from : e.file);
    const struct { const char *name; double v; int show; } ps[] = {
        {"top_k", sp.top_k, 1}, {"top_p", sp.top_p, 1}, {"min_p", sp.min_p, sp.min_p != 0.0f},
        {"presence_penalty", sp.penalty_present, sp.penalty_present != 0.0f}, {"repeat_penalty", sp.penalty_repeat, sp.penalty_repeat != 1.0f},
        {"temperature", sp.temp, 1}};
    for (size_t i = 0; i < sizeof(ps) / sizeof(*ps); i++) {
        if (!ps[i].show) continue;
        pn += snprintf(params + pn, sizeof(params) - (size_t)pn, "%s%-31s%g", pn ? "\n" : "", ps[i].name, ps[i].v);
        mn += snprintf(mf + mn, sizeof(mf) - (size_t)mn, "PARAMETER %s %g\n", ps[i].name, ps[i].v);
    }
    char iv[64];
    static const char *pl_names[] = {"card", "memory", "nvme"};
    const struct { const char *name; const char *v; } ks[] = {
        {"num_ctx", e.n_ctx > 0 ? (snprintf(iv, 16, "%d", e.n_ctx), iv) : NULL},
        {"num_thread", e.threads > 0 ? (snprintf(iv + 16, 16, "%d", e.threads), iv + 16) : NULL},
        {"slots", e.slots > 0 ? (snprintf(iv + 32, 16, "%d", e.slots), iv + 32) : NULL},
        {"placement", e.placement > 0 && e.placement <= 3 ? pl_names[e.placement - 1] : NULL},
        {"card", e.card >= 0 ? (snprintf(iv + 48, 16, "%d", e.card), iv + 48) : NULL},
        {"card_sms", NULL}, {"cpu_cores", e.cpu_cores[0] ? e.cpu_cores : NULL}};
    char sms[16];
    for (size_t i = 0; i < sizeof(ks) / sizeof(*ks); i++) {
        const char *v = ks[i].v;
        if (!strcmp(ks[i].name, "card_sms") && e.card_sms > 0) snprintf(sms, sizeof(sms), "%d", e.card_sms), v = sms;
        if (!v) continue;
        pn += snprintf(params + pn, sizeof(params) - (size_t)pn, "%s%-31s%s", pn ? "\n" : "", ks[i].name, v);
        mn += snprintf(mf + mn, sizeof(mf) - (size_t)mn, "PARAMETER %s %s\n", ks[i].name, v);
    }
    for (const char *p = e.stopwords; *p && pn < (int)sizeof(params) - 64;) {
        const char *nl = strchr(p, '\n');
        const int n = nl ? (int)(nl - p) : (int)strlen(p);
        if (n) {
            pn += snprintf(params + pn, sizeof(params) - (size_t)pn, "%s%-31s\"%.*s\"", pn ? "\n" : "", "stop", n, p);
            mn += snprintf(mf + mn, sizeof(mf) - (size_t)mn, "PARAMETER stop \"%.*s\"\n", n, p);
        }
        p += n + (nl ? 1 : 0);
    }
    if (e.template_card[0] && tmpl_layer) mn += snprintf(mf + mn, sizeof(mf) - (size_t)mn, "TEMPLATE \"\"\"%s\"\"\"\n", tmpl_layer);
    if (*system) mn += snprintf(mf + mn, sizeof(mf) - (size_t)mn, "SYSTEM \"\"\"%s\"\"\"\n", system);
    if (mn >= (int)sizeof(mf)) mn = (int)sizeof(mf) - 1;
    if (pn >= (int)sizeof(params)) pn = (int)sizeof(params) - 1;
    jv *think = jv_map(a), *tv = jv_list(a);
    jv_push(a, tv, jv_bool(0));
    jv_push(a, tv, jv_bool(1));
    jv_set(a, think, "values", tv);
    jv_set(a, think, "default", jv_bool(1));
    if (strstr(g_str(g, "tokenizer.chat_template"), "think")) jv_set(a, o, "thinking", think);
    if (*lic) jv_set(a, o, "license", jv_str(a, lic, strlen(lic)));
    jv_set(a, o, "modelfile", jv_str(a, mf, strlen(mf)));
    jv_set(a, o, "parameters", jv_str(a, params, strlen(params)));
    jv_set(a, o, "template", jv_str(a, tmpl, strlen(tmpl)));
    if (*system) jv_set(a, o, "system", jv_str(a, system, strlen(system)));
    jv_set(a, o, "details", details_of(a, g, D_RUNNER));
    jv_set(a, o, "model_info", model_info_of(a, g));
    jv_set(a, o, "capabilities", capabilities_of(a, g));
    char title[300];
    title_of(SV, &e, title, sizeof(title));
    if (title[0]) jv_set(a, o, "title", jv_str(a, title, strlen(title)));
    send_json(res, 200, a, o);
    free(tmpl_layer), free(sys_layer);
    free(lic_layer);
    jarena_free(a);
}

static char *call_fields(jarena *a, jv *r, size_t *len) {
    jv *think = jv_get(r, "think"), *opts = jv_get(r, "options");
    const int has_think = think && think->t == J_BOOL, has_opts = opts && opts->t == J_MAP;
    if (!has_think && !has_opts) return NULL;
    if (has_think) {
        jv *kw = jv_get(r, "chat_template_kwargs");
        if (!kw || kw->t != J_MAP) jv_set(a, r, "chat_template_kwargs", kw = jv_map(a));
        if (!jv_get(kw, "enable_thinking")) jv_set(a, kw, "enable_thinking", jv_bool(think->u.b));
    }
    static const char *const sampling[] = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
                                           "repeat_last_n", "seed", "stop", "num_predict"};
    for (size_t i = 0; has_opts && i < sizeof(sampling) / sizeof(*sampling); i++) {
        jv *v = jv_get(opts, sampling[i]);
        const char *as = strcmp(sampling[i], "num_predict") ? sampling[i] : "max_tokens";
        if (v && !jv_get(r, as)) jv_set(a, r, as, v);
    }
    jv_del(r, "think");
    jv_del(r, "options");
    return jv_dump(a, r, len);
}

static int unload_call(srv_t *S, const jv *r, int chat, ag_http_res *res) {
    const jv *msgs = jv_get(r, "messages"), *prompt = jv_get(r, "prompt"), *ka = jv_get(r, "keep_alive");
    double kv;
    const int unload = ka && ((num_of(ka, &kv) && kv == 0) || str_is(ka, "0") || str_is(ka, "0s") || str_is(ka, "0m"));
    const int empty = chat ? !(msgs && msgs->t == J_LIST && msgs->u.l.n)
                           : !(is_str(prompt) && prompt->u.s.n) && !(prompt && prompt->t == J_LIST && prompt->u.l.n);
    if (!unload || !empty) return 0;
    pthread_mutex_lock(&S->mu);
    if (S->state == ST_READY) {
        S->want_unload = 1;
        if (S->active == 0) do_unload_locked(S);
    }
    drop_warm_locked(S, "it was unloaded");
    pthread_mutex_unlock(&S->mu);
    keep_off(S->SV, S->e.name);
    jarena *a = jarena_new();
    jv *o = jv_map(a), *choices = jv_list(a), *c = jv_map(a);
    char cid[37];
    uuid4(cid);
    const char *object = chat ? "chat.completion" : "text_completion";
    jv_set(a, o, "id", jv_str(a, cid, strlen(cid)));
    jv_set(a, o, "object", jv_str(a, object, strlen(object)));
    jv_set(a, o, "created", jv_int(a, (long)time(NULL)));
    jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
    jv_set(a, c, "index", jv_int(a, 0));
    if (chat) {
        jv *msg = jv_map(a);
        jv_set(a, msg, "role", jv_str(a, "assistant", 9));
        jv_set(a, msg, "content", jv_str(a, "", 0));
        jv_set(a, c, "message", msg);
    } else {
        jv_set(a, c, "text", jv_str(a, "", 0));
        jv_set(a, c, "logprobs", jv_none());
    }
    jv_set(a, c, "finish_reason", jv_str(a, "unload", 6));
    jv_push(a, choices, c);
    jv_set(a, o, "choices", choices);
    jv_set(a, o, "usage", usage_of(a, 0, 0));
    send_json(res, 200, a, o);
    jarena_free(a);
    return 1;
}

static int text_event(ag_http_res *res, long created, const char *cid, const char *model, const char *s, size_t n, const char *finish,
                      const int *usage) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *choices = jv_list(a);
    jv_set(a, o, "id", jv_str(a, cid, strlen(cid)));
    jv_set(a, o, "object", jv_str(a, "text_completion", 15));
    jv_set(a, o, "created", jv_int(a, created));
    jv_set(a, o, "model", jv_str(a, model, strlen(model)));
    if (!usage) {
        jv *c = jv_map(a);
        jv_set(a, c, "text", jv_str(a, s, n));
        jv_set(a, c, "index", jv_int(a, 0));
        jv_set(a, c, "logprobs", jv_none());
        jv_set(a, c, "finish_reason", finish ? jv_str(a, finish, strlen(finish)) : jv_none());
        jv_push(a, choices, c);
    }
    jv_set(a, o, "choices", choices);
    if (usage) jv_set(a, o, "usage", usage_of(a, usage[0], usage[1]));
    size_t len = 0;
    const char *js = jv_dump(a, o, &len);
    const int rc = sse_data(res, js, len);
    jarena_free(a);
    return rc;
}

typedef struct {
    srv_t *S;
    ag_http_res *res;
    int stream;
    long created;
    const char *cid;
} tc_emit_t;

static int tc_emit(int kind, const char *s, size_t n, void *ud) {
    tc_emit_t *e = ud;
    if (!e->stream || kind != K_CONTENT) return 0;
    return text_event(e->res, e->created, e->cid, e->S->id, s, n, NULL, NULL);
}

static void text_completion(srv_t *S, const jv *r, ag_http_res *res) {
    char why[1024];
    const jv *prompt = jv_get(r, "prompt");
    if (prompt && prompt->t == J_LIST && prompt->u.l.n == 1) prompt = prompt->u.l.a[0];
    if (!is_str(prompt) || !prompt->u.s.n) {
        send_error(res, 400, "\"prompt\" is the one text the model writes on from", "invalid_request_error");
        return;
    }
    if (S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs) {
        snprintf(why, sizeof(why), "\"%s\" does not support completions; %s", S->id, sound_door(S));
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (decision_only(S)) {
        send_error(res, 501, DECISION_NO_TEXT, "not_supported_error");
        return;
    }
    if (enter(S, why, sizeof(why)) != 0) {
        send_error(res, 503, why, "server_error");
        return;
    }
    jarena *a = jarena_new();
    prompt_t pp = {0};
    const int st = prepare(S, NULL, 0, prompt->u.s.s, prompt->u.s.n, NULL, &pp, why, sizeof(why));
    if (st) {
        send_error(res, st, why, st == 500 ? "server_error" : "invalid_request_error");
        prompt_free(&pp);
        leave(S);
        jarena_free(a);
        return;
    }
    int n_predict = ag_supervisor_place(S->sv)->n_ctx - pp.n_ids;
    ag_sampling sp;
    sampling_of(S, r, &sp, &n_predict, 0, pp.thinking);
    const jv *stv = jv_get(r, "stream");
    const int stream = stv && stv->t == J_BOOL && stv->u.b;
    char cid[48] = "cmpl-";
    uuid4(cid + 5);
    const long created = (long)time(NULL);
    chatp_t cp;
    const int cst = chatp_open(S, a, r, &pp, stream, 1, 0, stops_with_card(a, S, stops_of(a, jv_get(r, "stop"))), &cp, why, sizeof(why));
    if (cst) {
        send_error(res, cst, why, cst == 500 ? "server_error" : "invalid_request_error");
        chatp_close(&cp);
        prompt_free(&pp);
        leave(S);
        jarena_free(a);
        return;
    }
    if (stream) ag_http_stream_begin(res, 200, "text/event-stream", NULL);
    else cp.asker = ag_http_fd(res);
    tc_emit_t e = {S, res, stream, created, cid};
    result_t rs;
    run(S, &pp, n_predict, &sp, &cp, tc_emit, &e, &rs);
    const pc_msg *mr = ag_reader_msg(cp.rd);
    const char *finish = rs.ended_by == AG_SUP_LENGTH ? "length" : "stop";
    const char *failed = rs.read_failed ? cp.why : rs.ended_by == AG_SUP_FAILED ? (rs.words[0] ? rs.words : "the answer could not be written") : NULL;
    if (!stream && failed) {
        send_error(res, 500, failed, "server_error");
    } else if (stream) {
        if (!rs.gone) {
            if (failed) sse_error(res, 500, failed, "server_error");
            else {
                text_event(res, created, cid, S->id, "", 0, finish, NULL);
                const jv *so = jv_get(r, "stream_options"), *iu = so && so->t == J_MAP ? jv_get(so, "include_usage") : NULL;
                const int usage[2] = {pp.n_ids, rs.completion};
                if (iu && iu->t == J_BOOL && iu->u.b) text_event(res, created, cid, S->id, "", 0, NULL, usage);
            }
            sse_done(res);
        }
    } else {
        jv *o = jv_map(a), *choices = jv_list(a), *c = jv_map(a);
        jv_set(a, o, "id", jv_str(a, cid, strlen(cid)));
        jv_set(a, o, "object", jv_str(a, "text_completion", 15));
        jv_set(a, o, "created", jv_int(a, created));
        jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
        jv_set(a, c, "text", jv_str(a, mr->content.s ? mr->content.s : "", mr->content.n));
        jv_set(a, c, "index", jv_int(a, 0));
        jv_set(a, c, "logprobs", jv_none());
        jv_set(a, c, "finish_reason", jv_str(a, finish, strlen(finish)));
        jv_push(a, choices, c);
        jv_set(a, o, "choices", choices);
        jv_set(a, o, "usage", usage_of(a, pp.n_ids, rs.completion));
        send_json(res, 200, a, o);
    }
    prompt_free(&pp);
    free(rs.out_ids);
    chatp_close(&cp);
    leave(S);
    jarena_free(a);
}

static double offer_gb_of(server_t *SV, const ag_entry *e) {
    const double own = ag_offer_card_gb(e->name);
    if (own > 0 || !e->digest[0]) return own;
    for (int i = 0, n = ag_library_count(SV->lib); i < n; i++) {
        ag_entry o;
        if (ag_library_get(SV->lib, i, &o) == 0 && !strcmp(o.digest, e->digest) && ag_offer_card_gb(o.name) > 0) return ag_offer_card_gb(o.name);
    }
    return 0;
}

static void positions_now(const server_t *SV, char out[AG_N_POSITIONS][256]) {
    pthread_mutex_lock(&pos_mu);
    const long long stamp = ag_positions_stamp(SV->cfg.models);
    if (stamp != pos_stamp) {
        ag_positions_read(SV->cfg.models, pos_now);
        pos_stamp = stamp;
    }
    memcpy(out, pos_now, sizeof(pos_now));
    pthread_mutex_unlock(&pos_mu);
}

static int licence_refused(server_t *SV, const srv_t *S, ag_http_res *res) {
    if (!SV->cfg.models[0] || ag_licence_accepted(SV->cfg.models, S->id)) return 0;
    char why[1200];
    snprintf(why, sizeof(why), "%s's licence is not accepted on this device: read it and tick it on this device's AIGearbox tab, under Models Licences (or run "
             "`aigearbox licence accept %s`) before the model is used", S->id, S->id);
    send_error(res, 403, why, "permission_error");
    return 1;
}

static srv_t *model_for(server_t *SV, const char *name) {
    ag_entry e;
    char held[256];
    const int pk = name ? ag_position_index(name) : -1;
    if (pk >= 0) {
        char pos[AG_N_POSITIONS][256];
        positions_now(SV, pos);
        if (!pos[pk][0]) return NULL;
        snprintf(held, sizeof(held), "%s", pos[pk]);
        name = held;
    }
    if (!name || !*name) {
        if (ag_library_count(SV->lib) != 1 || ag_library_get(SV->lib, 0, &e) != 0) return NULL;
    } else if (ag_library_find(SV->lib, name, &e) != 0) {
        return NULL;
    }
    pthread_mutex_lock(&SV->mu);
    srv_t *S = SV->models;
    while (S && strcmp(S->e.name, e.name)) S = S->next;
    if (!S) {
        S = calloc(1, sizeof(*S));
        S->SV = SV;
        pthread_mutex_init(&S->mu, NULL);
        pthread_cond_init(&S->cv, NULL);
        S->state = ST_UNLOADED;
        S->next = SV->models;
        SV->models = S;
    }
    pthread_mutex_lock(&S->mu);
    if (S->state == ST_UNLOADED || S->state == ST_REFUSED) {
        S->e = e;
        S->cfg = SV->cfg;
        snprintf(S->cfg.worker.model, sizeof(S->cfg.worker.model), "%.1023s", e.file);
        if (e.n_ctx > 0) S->cfg.worker.n_ctx = e.n_ctx;
        S->cfg.worker.cache_bits = e.cache_bits;
        S->cfg.worker.loops = e.loops;
        S->cfg.worker.self_spec = e.self_spec;
        if (e.threads > 0) S->cfg.worker.n_threads = e.threads;
        snprintf(S->cfg.worker.cpu_cores, sizeof(S->cfg.worker.cpu_cores), "%s", e.cpu_cores);
        if (e.card_sms > 0) S->cfg.worker.card_sms = e.card_sms;
        if (e.slots > 0) S->cfg.worker.n_slots = e.slots;
        if (e.placement > 0) S->cfg.worker.placement = (ag_placement)(e.placement - 1);
        if (e.card >= 0) S->cfg.worker.card = e.card;
        const double offered = offer_gb_of(SV, &e);
        const int by_offer = offered > 0 && (ag_film_family_of(e.file) || ag_lips_family_of(e.file));
        S->cfg.worker.card_need = e.card_bytes > 0 && !by_offer ? (size_t)e.card_bytes : (size_t)(offered * 1e9);
        free(S->tmpl);
        free(S->otmpl), free(S->osystem);
        S->otmpl = S->osystem = NULL;
        S->hear_family = ag_hear_family_of(e.file);
        S->hears = S->hear_family != NULL;
        S->speaks = ag_speak_family_of(e.file) != NULL;
        S->paints = ag_paint_family_of(e.file) != NULL;
        S->compose_family = ag_compose_family_of(e.file);
        S->composes = S->compose_family != NULL;
        S->films = ag_film_family_of(e.file) != NULL;
        S->separates = ag_separate_family_of(e.file) != NULL;
        S->lipsyncs = ag_lips_family_of(e.file) != NULL;
        S->fam = family_for(&e, S->hears || S->speaks ? NULL : facts_of(e.file));
        S->fam_think = ag_library_family_thinking_of(S->fam);
        S->tmpl = S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? NULL : ag_library_template_text(SV->lib, &e);
        snprintf(S->cfg.worker.companions, sizeof(S->cfg.worker.companions), "%.1023s", e.companions);
        S->sees = 0, S->listens = 0;
        S->cfg.worker.mmproj[0] = 0;
        snprintf(S->cfg.worker.mtp, sizeof(S->cfg.worker.mtp), "%.1023s", e.mtp);
        char vwhy[512];
        if (e.mmproj[0] && holds(SV, e.name, 3)) {
            const struct gguf_context *dg = facts_of(e.file);
            char dk[160];
            snprintf(dk, sizeof(dk), "%s.decision.type", g_str(dg, "general.architecture"));
            if (!dg || (strcmp(g_str(dg, dk), "lfm2-d1") != 0 && strcmp(g_str(dg, dk), "clef") != 0)) e.mmproj[0] = 0;
        }
        S->listens = e.mmproj[0] && ag_audio_facts_of(e.mmproj, &S->af, NULL, 0) == 0;
        S->talks = e.mmproj[0] && ag_talk_in(e.mmproj, NULL, 0);
        if (e.mmproj[0] && ag_vision_facts_of(e.mmproj, &S->vf, vwhy, sizeof(vwhy)) == 0) {
            S->sees = 1;
            snprintf(S->cfg.worker.mmproj, sizeof(S->cfg.worker.mmproj), "%.1023s", e.mmproj);
        } else if (S->listens) {
            snprintf(S->cfg.worker.mmproj, sizeof(S->cfg.worker.mmproj), "%.1023s", e.mmproj);
        } else if (e.mmproj[0]) {
            fprintf(stderr, "aigearbox: %s's picture part is not read: %s\n", e.name, vwhy);
        }
        S->cfg.worker.chat_template = S->tmpl;
        if (!S->tmpl && e.template_[0]) S->otmpl = ag_library_blob_text(SV->lib, e.template_);
        if (!S->tmpl && !S->otmpl && !e.renderer[0] && !strcmp(e.source, "ollama")) S->otmpl = strdup("{{ .Prompt }}");
        if (e.system_[0]) S->osystem = ag_library_blob_text(SV->lib, e.system_);
        S->cfg.worker.ollama_template = S->otmpl;
        snprintf(S->cfg.worker.ollama_renderer, sizeof(S->cfg.worker.ollama_renderer), "%s", e.renderer);
        if (!strcmp(e.renderer, "gemma4")) {
            char low[256];
            size_t q = 0;
            for (; e.name[q] && q < sizeof(low) - 1; q++) low[q] = (char)tolower((unsigned char)e.name[q]);
            low[q] = 0;
            const char *size = strstr(low, "e2b") || strstr(low, "e4b") ? "gemma4-small"
                             : strstr(low, "12b") || strstr(low, "26b") || strstr(low, "31b") ? "gemma4-large" : NULL;
            if (!size) {
                const size_t tl = strlen(e.model_type);
                double v = tl ? strtod(e.model_type, NULL) : 0, mul = 0;
                const char u = tl ? (char)toupper((unsigned char)e.model_type[tl - 1]) : 0;
                mul = u == 'B' ? 1e9 : u == 'M' ? 1e6 : u == 'K' ? 1e3 : 0;
                size = mul && v * mul >= 12e9 ? "gemma4-large" : "gemma4-small";
            }
            snprintf(S->cfg.worker.ollama_renderer, sizeof(S->cfg.worker.ollama_renderer), "%s", size);
        }
        snprintf(S->cfg.worker.ollama_parser, sizeof(S->cfg.worker.ollama_parser), "%s", e.parser);
        S->cfg.worker.ollama_thinks = strstr(e.capabilities, "thinking") != NULL;
        snprintf(S->id, sizeof(S->id), "%.250s", e.name);
        oname_of(e.name, S->oname, sizeof(S->oname));
        S->state = ST_UNLOADED;
    }
    pthread_mutex_unlock(&S->mu);
    pthread_mutex_unlock(&SV->mu);
    return S;
}

static void unload_named(server_t *SV, const char *name) {
    pthread_mutex_lock(&SV->mu);
    for (srv_t *S = SV->models; S; S = S->next) {
        if (strcmp(S->e.name, name) && strcmp(S->oname, name) && strcmp(S->id, name)) continue;
        pthread_mutex_lock(&S->mu);
        if (S->state == ST_READY) {
            S->want_unload = 1;
            if (S->active == 0) do_unload_locked(S);
        }
        drop_warm_locked(S, "it was unloaded");
        pthread_mutex_unlock(&S->mu);
    }
    pthread_mutex_unlock(&SV->mu);
}

static jv *body_of(jarena *a, const ag_http_req *req) {
    char why[128];
    jv *r = jv_from_json(a, req->body, req->body_len, why, sizeof(why));
    return r && r->t == J_MAP ? r : NULL;
}

typedef struct {
    ag_http_res *res;
    int stream, gone;
} pull_out_t;

static int pull_line(const char *js, size_t n, void *ud) {
    pull_out_t *o = ud;
    if (!o->stream || o->gone) return o->gone;
    if (sse_data(o->res, js, n)) o->gone = 1;
    return o->gone;
}

static void aigearbox_pull(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[600];
    if (!r || !name_of(jv_get(r, "model"), nm, sizeof(nm)) || !nm[0]) {
        send_error(res, 400, "the request names no \"model\"", "invalid_request_error");
        jarena_free(a);
        return;
    }
    const jv *stv = jv_get(r, "stream");
    pull_out_t o = {res, !(stv && stv->t == J_BOOL && !stv->u.b), 0};
    if (o.stream) ag_http_stream_begin(res, 200, "text/event-stream", NULL);
    const int rc = ag_library_pull(SV->lib, nm, pull_line, &o, why, sizeof(why));
    if (rc == 0 && SV->cfg.models[0]) {
        ag_entry le;
        char lw[256];
        if (ag_library_find(SV->lib, nm, &le) == 0) ag_licence_record(SV->cfg.models, &le, lw, sizeof(lw));
    }
    if (!o.stream) {
        const char *ok = "{\"status\":\"success\"}";
        if (rc == 0) ag_http_send(res, 200, "application/json", ok, strlen(ok));
        else send_error(res, 500, why, "server_error");
    } else if (!o.gone) {
        if (rc != 0) sse_error(res, 500, why, "server_error");
        sse_done(res);
    }
    jarena_free(a);
}

static void model_delete(server_t *SV, const char *asked, ag_http_res *res) {
    char why[600];
    ag_entry e;
    if (!*asked || ag_library_find(SV->lib, asked, &e) != 0) {
        model_not_found(res, asked);
        return;
    }
    unload_named(SV, e.name);
    if (ag_library_remove(SV->lib, e.name, why, sizeof(why)) != 0) {
        send_error(res, 500, why, "server_error");
        return;
    }
    if (SV->cfg.models[0]) ag_licence_drop(SV->cfg.models, e.name);
    jarena *a = jarena_new();
    jv *o = jv_map(a);
    jv_set(a, o, "id", jv_str(a, e.name, strlen(e.name)));
    jv_set(a, o, "object", jv_str(a, "model", 5));
    jv_set(a, o, "deleted", jv_bool(1));
    send_json(res, 200, a, o);
    jarena_free(a);
}

static void aigearbox_copy(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char from[512] = "", to[512] = "", why[600];
    if (!r || !name_of(jv_get(r, "from"), from, sizeof(from)) || !name_of(jv_get(r, "to"), to, sizeof(to)) || !from[0] || !to[0]) {
        send_error(res, 400, "the request names \"from\", the model, and \"to\", its new name", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (ag_library_find(SV->lib, from, NULL) != 0) {
        model_not_found(res, from);
        jarena_free(a);
        return;
    }
    if (ag_library_copy(SV->lib, from, to, why, sizeof(why)) != 0) {
        send_error(res, 500, why, "server_error");
    } else {
        jv *o = jv_map(a);
        jv_set(a, o, "status", jv_str(a, "success", 7));
        jv_set(a, o, "from", jv_str(a, from, strlen(from)));
        jv_set(a, o, "to", jv_str(a, to, strlen(to)));
        send_json(res, 200, a, o);
    }
    jarena_free(a);
}

static const struct { const char *name, *key; char kind; } card_params[] = {
    {"temperature", "temperature", 'f'}, {"top_p", "top_p", 'f'}, {"top_k", "top_k", 'i'}, {"min_p", "min_p", 'f'},
    {"repeat_penalty", "repeat_penalty", 'f'}, {"presence_penalty", "presence_penalty", 'f'}, {"frequency_penalty", "frequency_penalty", 'f'},
    {"repeat_last_n", "repeat_last_n", 'i'}, {"num_ctx", "context_size", 'I'}, {"num_thread", "threads", 'I'}, {"slots", "slots", 'I'},
    {"card", "card", 'c'}, {"card_sms", "card_sms", 'c'}, {"placement", "placement", 'p'}, {"cpu_cores", "cpu_cores", 'r'},
    {"stop", "stopwords", 's'}};

static int card_param(jarena *a, jv *c, const char *name, const jv *v, char *why, size_t why_len) {
    int k = -1;
    for (size_t i = 0; i < sizeof(card_params) / sizeof(*card_params) && k < 0; i++)
        if (!strcmp(card_params[i].name, name)) k = (int)i;
    if (k < 0) {
        snprintf(why, why_len, "parameter '%s' is not one a card keeps: temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, "
                 "frequency_penalty, repeat_last_n, num_ctx, num_thread, stop, slots, placement, card, card_sms, cpu_cores", name);
        return -1;
    }
    const char kind = card_params[k].kind, *key = card_params[k].key;
    jv *home = c;
    if (kind == 'f' || kind == 'i') {
        home = jv_get(c, "parameters");
        if (!home || home->t != J_MAP) jv_set(a, c, "parameters", home = jv_map(a));
    }
    if (!v || v->t == J_NONE) { jv_del(home, key); return 0; }
    const int num = v->t == J_INT || v->t == J_FLOAT;
    const double d = v->t == J_INT ? (double)v->u.i : v->t == J_FLOAT ? v->u.f : 0;
    const int whole = num && d == (double)(long long)d;
    if (kind == 'f') {
        if (!num || d < 0) { snprintf(why, why_len, "parameter '%s' takes a number from 0", name); return -1; }
        jv_set(a, home, key, jv_float(a, d));
    } else if (kind == 'i' || kind == 'I' || kind == 'c') {
        const long long lo = kind == 'I' ? 1 : kind == 'c' ? 0 : -1;
        if (!whole || d < (double)lo) { snprintf(why, why_len, "parameter '%s' takes a whole number from %lld", name, lo); return -1; }
        jv_set(a, home, key, jv_int(a, (long long)d));
    } else if (kind == 'p') {
        if (!str_is(v, "card") && !str_is(v, "memory") && !str_is(v, "nvme")) {
            snprintf(why, why_len, "parameter 'placement' takes card, memory or nvme");
            return -1;
        }
        jv_set(a, home, key, (jv *)v);
    } else if (kind == 'r') {
        char cores[256] = "";
        if (whole && d >= 0) snprintf(cores, sizeof(cores), "%lld", (long long)d);
        else if (is_str(v) && v->u.s.n < sizeof(cores)) snprintf(cores, sizeof(cores), "%.*s", (int)v->u.s.n, v->u.s.s);
        if (!cores[0] || strspn(cores, "0123456789,-") != strlen(cores)) {
            snprintf(why, why_len, "parameter 'cpu_cores' takes the cores as taskset lists them, as \"0-3,6\"");
            return -1;
        }
        jv_set(a, home, key, jv_str(a, cores, strlen(cores)));
    } else {
        jv *l = jv_list(a);
        if (is_str(v)) jv_push(a, l, (jv *)v);
        for (size_t i = 0; v->t == J_LIST && i < v->u.l.n; i++) {
            if (!is_str(v->u.l.a[i])) { snprintf(why, why_len, "parameter 'stop' takes words"); return -1; }
            jv_push(a, l, v->u.l.a[i]);
        }
        if (!l->u.l.n) { snprintf(why, why_len, "parameter 'stop' takes words"); return -1; }
        jv_set(a, home, key, l);
    }
    return 0;
}

static int card_name_ok(const char *s) {
    if (!*s || strlen(s) > 200 || *s == '.' || *s == '/' || strstr(s, "..") || strstr(s, "//")) return 0;
    for (; *s; s++)
        if (!(isalnum((unsigned char)*s) || strchr("._-:/", *s))) return 0;
    return 1;
}

static void card_asked_anew(server_t *SV, const char *name) {
    ag_entry e;
    if (ag_library_find(SV->lib, name, &e) != 0) return;
    pthread_mutex_lock(&SV->mu);
    for (srv_t *S = SV->models; S; S = S->next) {
        if (strcmp(S->e.name, e.name)) continue;
        pthread_mutex_lock(&S->mu);
        memcpy(S->e.system_prompt, e.system_prompt, sizeof(e.system_prompt));
        memcpy(S->e.stopwords, e.stopwords, sizeof(e.stopwords));
        S->e.has = e.has;
        S->e.temperature = e.temperature, S->e.top_p = e.top_p, S->e.top_k = e.top_k, S->e.min_p = e.min_p;
        S->e.repeat_penalty = e.repeat_penalty, S->e.presence_penalty = e.presence_penalty;
        S->e.frequency_penalty = e.frequency_penalty, S->e.repeat_last_n = e.repeat_last_n;
        pthread_mutex_unlock(&S->mu);
    }
    pthread_mutex_unlock(&SV->mu);
}

static void aigearbox_create(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", from[512] = "", why[1200];
    if (!r || !name_of(jv_get(r, "model"), nm, sizeof(nm)) || !nm[0]) {
        send_error(res, 400, "the request names no \"model\"", "invalid_request_error");
        jarena_free(a);
        return;
    }
    static const char *const refused[][2] = {
        {"files", "a card is made from a model this server has (from); a file is pulled into the models folder first"},
        {"adapters", "AIGearbox takes no adapters"}, {"quantize", "AIGearbox does not quantize a model; pull the quantization wanted"},
        {"messages", "a card keeps no messages; its instructions are system"},
        {"license", "a card keeps no licence of its own; its model's is its file's"},
        {"modelfile", "a Modelfile is read by the client: send from, system, template and parameters, as /aigearbox/create takes them"}};
    for (size_t i = 0; i < sizeof(refused) / sizeof(*refused); i++) {
        const jv *v = jv_get(r, refused[i][0]);
        if (v && v->t != J_NONE && !(v->t == J_MAP && !v->u.m.n) && !(v->t == J_LIST && !v->u.l.n) && !(is_str(v) && !v->u.s.n)) {
            send_error(res, 400, refused[i][1], "invalid_request_error");
            jarena_free(a);
            return;
        }
    }
    if (!name_of(jv_get(r, "from"), from, sizeof(from)) || !from[0]) {
        send_error(res, 400, "the request names no \"from\", the model its card is made from", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (!card_name_ok(nm)) {
        send_error(res, 400, "a card's name is letters, digits and . _ - : /, at most 200 of them", "invalid_request_error");
        jarena_free(a);
        return;
    }
    ag_entry b;
    if (ag_library_find(SV->lib, from, &b) != 0) { model_not_found(res, from); jarena_free(a); return; }
    const int same = !strcmp(nm, b.name) || !strcmp(nm, from);
    if (same) snprintf(nm, sizeof(nm), "%s", b.name);
    jv *c = same ? ag_library_card_settings(SV->lib, a, b.name) : NULL;
    if (!c) c = jv_map(a);
    const jv *sys = jv_get(r, "system"), *tm = jv_get(r, "template"), *ps = jv_get(r, "parameters");
    if (sys && sys->t == J_NONE) jv_del(c, "system_prompt");
    else if (is_str(sys)) jv_set(a, c, "system_prompt", (jv *)sys);
    if (tm && tm->t == J_NONE) jv_del(c, "template");
    else if (is_str(tm) && tm->u.s.n) {
        char *out = NULL;
        size_t on = 0;
        static const char *probe = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"add_generation_prompt\": true}";
        jv *ctx = jv_from_json(a, probe, strlen(probe), why, sizeof(why));
        char jwhy[600] = "";
        if (!ctx || jinja_render(a, tm->u.s.s, tm->u.s.n, ctx, &out, &on, jwhy, sizeof(jwhy)) != 0) {
            snprintf(why, sizeof(why), "the template is not a Jinja chat template, as a model's file holds one (Ollama's Go templates are "
                                       "not taken): %s", jwhy);
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
        jv_set(a, c, "template", (jv *)tm);
    }
    for (size_t i = 0; ps && ps->t == J_MAP && i < ps->u.m.n; i++)
        if (card_param(a, c, ps->u.m.k[i]->u.s.s, ps->u.m.v[i], why, sizeof(why)) != 0) {
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
    jv *pm = jv_get(c, "parameters");
    if (pm && pm->t == J_MAP && !pm->u.m.n) jv_del(c, "parameters");
    const jv *stv = jv_get(r, "stream");
    const int stream = !(stv && stv->t == J_BOOL && !stv->u.b);
    const int rc = ag_library_card_write(SV->lib, nm, b.name, c, why, sizeof(why));
    if (rc == 0) card_asked_anew(SV, nm);
    if (rc != 0) {
        send_error(res, 400, why, "invalid_request_error");
    } else if (!stream) {
        const char *ok = "{\"status\":\"success\"}";
        ag_http_send(res, 200, "application/json", ok, strlen(ok));
    } else {
        ag_http_stream_begin(res, 200, "text/event-stream", NULL);
        static const char *l1 = "{\"status\":\"writing its card\"}", *l2 = "{\"status\":\"success\"}";
        if (sse_data(res, l1, strlen(l1)) == 0 && sse_data(res, l2, strlen(l2)) == 0) sse_done(res);
    }
    jarena_free(a);
}

static void card_door(server_t *SV, const ag_http_req *req, ag_http_res *res, int drop) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[600];
    ag_entry e;
    if (!r || !name_of(jv_get(r, "model"), nm, sizeof(nm)) || ag_library_find(SV->lib, nm, &e) != 0) {
        model_not_found(res, nm);
        jarena_free(a);
        return;
    }
    if (drop) {
        if (ag_library_card_drop(SV->lib, e.name, why, sizeof(why)) != 0) send_error(res, 400, why, "invalid_request_error");
        else { card_asked_anew(SV, e.name); ag_http_send(res, 200, "application/json; charset=utf-8", "{\"status\":\"success\"}", 20); }
        jarena_free(a);
        return;
    }
    jv *o = jv_map(a), *c = ag_library_card_settings(SV->lib, a, e.name);
    if (!c) c = jv_map(a);
    jv_del(c, "name");
    jv_del(c, "from");
    jv_set(a, o, "model", jv_str(a, e.name, strlen(e.name)));
    jv_set(a, o, "from", jv_str(a, e.from, strlen(e.from)));
    jv_set(a, o, "own_file", jv_bool(e.card_file[0] && !e.from[0]));
    jv_set(a, o, "settings", c);
    size_t n = 0;
    char *s = jv_dump(a, o, &n);
    ag_http_send(res, 200, "application/json; charset=utf-8", s, n);
    jarena_free(a);
}

extern char **environ;

static int run_self(char *const argv[], buf_t *out) {
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) return -1;
    exe[n] = 0;
    int fd[2];
    if (pipe(fd) != 0) return -1;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
    posix_spawn_file_actions_addclose(&fa, fd[0]);
    pid_t pid;
    const int r = posix_spawn(&pid, exe, &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (r != 0) { close(fd[0]); return -1; }
    char b[4096];
    ssize_t k;
    while ((k = read(fd[0], b, sizeof(b))) > 0) b_add(out, b, (size_t)k);
    close(fd[0]);
    int st = 0;
    if (waitpid(pid, &st, 0) != pid) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static void *tops_measure_main(void *p) {
    server_t *SV = p;
    char file[4200];
    snprintf(file, sizeof(file), "%s/aigearbox.tops", SV->cfg.models);
    char *argv[] = {"aigearbox", "cards", "--measure", "--tops", file, NULL};
    buf_t out = {0};
    const int code = run_self(argv, &out);
    if (code == 0 && out.s) fprintf(stderr, "aigearbox: %.*s", (int)out.n, out.s);
    else fprintf(stderr, "aigearbox: the cards' TOPS could not be measured (%d)\n", code);
    free(out.s);
    return NULL;
}

static void mosaic_extra(server_t *SV, const srv_t *except, char out[32]) {
    out[0] = 0;
    if (!SV->mosaic) return;
    size_t sum = 0;
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) {
        if (o == except) continue;
        pthread_mutex_lock(&o->mu);
        if (o->state == ST_READY && o->sv) {
            const ag_place *op = ag_supervisor_place(o->sv);
            sum += op->card_held > op->card_bytes ? op->card_held : op->card_bytes;
        }
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_unlock(&SV->mu);
    snprintf(out, 32, "%zu", sum);
}

static void mosaic_memory_extra(server_t *SV, const srv_t *except, char out[32]) {
    out[0] = 0;
    if (!SV->mosaic) return;
    size_t sum = 0;
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) {
        if (o == except) continue;
        pthread_mutex_lock(&o->mu);
        if (o->state == ST_READY && o->sv) sum += ag_supervisor_place(o->sv)->memory_bytes;
        if (o->warm) sum += o->warm_bytes + ag_supervisor_place(o->warm)->memory_bytes;
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_unlock(&SV->mu);
    snprintf(out, 32, "%zu", sum);
}

static void own_door(server_t *SV, const ag_http_req *req, ag_http_res *res, const char *what) {
    char *argv[20], num[3][32];
    int c = 0;
    argv[c++] = "aigearbox";
    argv[c++] = (char *)what;
    jarena *a = jarena_new();
    if (!strcmp(what, "suggest")) {
        char why[256];
        jv *r = jv_from_json(a, req->body, req->body_len, why, sizeof(why));
        const jv *pos = r && r->t == J_MAP ? jv_get(r, "position") : NULL;
        if (!is_str(pos) || !pos->u.s.n) {
            send_error(res, 400, "the request names no \"position\"", "invalid_request_error");
            jarena_free(a);
            return;
        }
        argv[c++] = (char *)pos->u.s.s;
        if (SV->cfg.models[0]) { argv[c++] = "--models"; argv[c++] = SV->cfg.models; }
    } else if (strcmp(what, "cards") != 0) {
        char why[256];
        jv *r = jv_from_json(a, req->body, req->body_len, why, sizeof(why));
        const jv *model = r && r->t == J_MAP ? jv_get(r, "model") : NULL;
        if (!is_str(model) || !model->u.s.n) {
            send_error(res, 400, "the request names no \"model\"", "invalid_request_error");
            jarena_free(a);
            return;
        }
        argv[c++] = (char *)model->u.s.s;
        if (SV->cfg.models[0]) { argv[c++] = "--models"; argv[c++] = SV->cfg.models; }
        const jv *pl = jv_get(r, "placement"), *from = jv_get(r, "from");
        const int settings = !strcmp(what, "settings");
        if (is_str(pl) && !strcmp(what, "check")) { argv[c++] = "--placement"; argv[c++] = (char *)pl->u.s.s; }
        if (is_str(from)) { argv[c++] = "--from"; argv[c++] = (char *)from->u.s.s; }
        const char *keys[3] = {"context_size", "slots", "card"}, *flags[3] = {"--ctx", "--slots", "--card"};
        for (int i = 0; i < 3 && !settings; i++) {
            double v;
            if (!num_of(jv_get(r, keys[i]), &v) || (i == 2 && strcmp(what, "check") != 0)) continue;
            snprintf(num[i], sizeof(num[i]), "%d", (int)v);
            argv[c++] = (char *)flags[i];
            argv[c++] = num[i];
        }
    }
    char extra[32], mem_extra[32], tops[4200];
    mosaic_extra(SV, NULL, extra);
    mosaic_memory_extra(SV, NULL, mem_extra);
    if (extra[0] && strcmp(what, "cards") != 0) { argv[c++] = "--card-extra"; argv[c++] = extra; }
    if (mem_extra[0] && strcmp(mem_extra, "0") != 0 && strcmp(what, "cards") != 0) { argv[c++] = "--memory-extra"; argv[c++] = mem_extra; }
    if (!strcmp(what, "cards") && SV->cfg.models[0]) {
        snprintf(tops, sizeof(tops), "%s/aigearbox.tops", SV->cfg.models);
        argv[c++] = "--tops";
        argv[c++] = tops;
    }
    argv[c++] = "--json";
    argv[c] = NULL;
    buf_t out = {0};
    const int code = run_self(argv, &out);
    if (code == 0 || code == 1) ag_http_send(res, code == 0 ? 200 : 404, "application/json", out.s ? out.s : "", out.n);
    else send_error(res, code == 2 ? 400 : 500, code == 2 ? "the request's settings are not the engine's" : "the engine's check could not run",
                    code == 2 ? "invalid_request_error" : "server_error");
    free(out.s);
    jarena_free(a);
}

static const char *placement_word(ag_placement p) { return p == AG_PLACE_CARD ? "card" : p == AG_PLACE_CARD_MEMORY ? "memory" : "nvme"; }

typedef struct {
    ag_worker_config w;
    int set_ctx, set_slots, set_card, set_threads, set_sms, set_place, set_cores, set_bits, set_loops, set_spec;
} asked_t;

static int asked_of(const jv *r, asked_t *q, char *why, size_t why_len) {
    memset(q, 0, sizeof(*q));
    double v;
    if (num_of(jv_get(r, "context_size"), &v)) q->w.n_ctx = (int)v, q->set_ctx = 1;
    if (num_of(jv_get(r, "cache_bits"), &v)) {
        if (v != 8 && v != 16) { snprintf(why, why_len, "cache_bits is 8 (the default, half the room) or 16 (exact)"); return 400; }
        q->w.cache_bits = (int)v, q->set_bits = 1;
    }
    if (num_of(jv_get(r, "loops"), &v)) {
        if (v < 1 || v > 16 || v != (int)v) { snprintf(why, why_len, "loops is a whole number from 1 (a looped model's family says its most)"); return 400; }
        q->w.loops = (int)v, q->set_loops = 1;
    }
    const jv *sspec = jv_get(r, "self_speculation");
    if (sspec) {
        if (sspec->t != J_BOOL) { snprintf(why, why_len, "self_speculation is true or false"); return 400; }
        q->w.self_spec = sspec->u.b, q->set_spec = 1;
    }
    if (num_of(jv_get(r, "slots"), &v)) q->w.n_slots = (int)v, q->set_slots = 1;
    if (num_of(jv_get(r, "card"), &v)) q->w.card = (int)v, q->set_card = 1;
    if (num_of(jv_get(r, "threads"), &v)) q->w.n_threads = (int)v, q->set_threads = 1;
    if (num_of(jv_get(r, "card_sms"), &v)) q->w.card_sms = (int)v, q->set_sms = 1;
    const jv *pl = jv_get(r, "placement"), *cores = jv_get(r, "cpu_cores"), *cards = jv_get(r, "cards"), *shard = jv_get(r, "shard");
    if (is_str(pl)) {
        if (!strcmp(pl->u.s.s, "card")) q->w.placement = AG_PLACE_CARD;
        else if (!strcmp(pl->u.s.s, "memory")) q->w.placement = AG_PLACE_CARD_MEMORY;
        else if (!strcmp(pl->u.s.s, "nvme")) q->w.placement = AG_PLACE_CARD_MEMORY_NVME;
        else { snprintf(why, why_len, "placement is card, memory or nvme"); return 400; }
        q->set_place = 1;
    }
    if (is_str(cores)) snprintf(q->w.cpu_cores, sizeof(q->w.cpu_cores), "%s", cores->u.s.s), q->set_cores = 1;
    const int n_cards_asked = cards && cards->t == J_LIST ? (int)cards->u.l.n : 0;
    if (n_cards_asked > 1 || is_str(shard)) {
        const int have = ag_card_count();
        if (have < 2) snprintf(why, why_len, "sharding a model across cards needs two or more cards; this machine has %d", have < 0 ? 0 : have);
        else snprintf(why, why_len, "sharding a model across cards is not built yet; this machine has %d cards", have);
        return have < 2 ? 400 : 501;
    }
    if (n_cards_asked == 1 && num_of(cards->u.l.a[0], &v)) q->w.card = (int)v, q->set_card = 1;
    return 0;
}

static int place_asked(srv_t *S, const asked_t *q, char *why, size_t why_len) {
    pthread_mutex_lock(&S->mu);
    while (S->state == ST_PLACING) pthread_cond_wait(&S->cv, &S->mu);
    if (S->state == ST_READY) {
        const ag_worker_config *c = &S->cfg.worker;
        char diff[512] = "";
        size_t k = 0;
#define DIFF(cond, ...) if (cond) k += (size_t)snprintf(diff + k, sizeof(diff) - k, __VA_ARGS__)
        DIFF(q->set_ctx && q->w.n_ctx != c->n_ctx, "%scontext %d", k ? ", " : "", c->n_ctx);
        DIFF(q->set_bits && q->w.cache_bits != (c->cache_bits == 16 ? 16 : 8), "%sa cache of %d bits", k ? ", " : "", c->cache_bits == 16 ? 16 : 8);
        DIFF(q->set_loops && q->w.loops != (c->loops ? c->loops : 2), "%s%d loops", k ? ", " : "", c->loops ? c->loops : 2);
        DIFF(q->set_spec && q->w.self_spec != c->self_spec, "%sself-speculation %s", k ? ", " : "", c->self_spec ? "on" : "off");
        DIFF(q->set_slots && (q->w.n_slots ? q->w.n_slots : 1) != (c->n_slots ? c->n_slots : 1), "%s%d slots", k ? ", " : "", c->n_slots ? c->n_slots : 1);
        DIFF(q->set_place && q->w.placement != c->placement, "%splaced %s", k ? ", " : "", placement_word(c->placement));
        DIFF(q->set_card && q->w.card != c->card, "%scard %d", k ? ", " : "", c->card);
        DIFF(q->set_threads && q->w.n_threads != c->n_threads, "%s%d threads", k ? ", " : "", c->n_threads);
        DIFF(q->set_sms && q->w.card_sms != c->card_sms, "%s%d SMs", k ? ", " : "", c->card_sms);
        DIFF(q->set_cores && strcmp(q->w.cpu_cores, c->cpu_cores), "%scores %s", k ? ", " : "", c->cpu_cores[0] ? c->cpu_cores : "all");
#undef DIFF
        pthread_mutex_unlock(&S->mu);
        if (!k) return 0;
        snprintf(why, why_len, "%s is loaded with %s; unload it first (aigearbox stop %s), then load it with these", S->id, diff, S->id);
        return 409;
    }
    ag_worker_config *c = &S->cfg.worker;
    if (q->set_ctx) c->n_ctx = q->w.n_ctx;
    if (q->set_bits) c->cache_bits = q->w.cache_bits;
    if (q->set_loops) c->loops = q->w.loops;
    if (q->set_spec) c->self_spec = q->w.self_spec;
    if (q->set_slots) c->n_slots = q->w.n_slots;
    if (q->set_place) c->placement = q->w.placement;
    if (q->set_card) c->card = q->w.card;
    if (q->set_threads) c->n_threads = q->w.n_threads;
    if (q->set_sms) c->card_sms = q->w.card_sms;
    if (q->set_cores) snprintf(c->cpu_cores, sizeof(c->cpu_cores), "%s", q->w.cpu_cores);
    c->keep_split = 0;
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) c->keep_split = 1, c->n_layers_experts_in_memory = atoi(ncm);
    S->exact = 1;
    S->state = ST_PLACING;
    pthread_t th;
    pthread_create(&th, NULL, place_main, S);
    pthread_detach(th);
    while (S->state == ST_PLACING) pthread_cond_wait(&S->cv, &S->mu);
    const int ready = S->state == ST_READY;
    if (!ready) snprintf(why, why_len, "%s", S->why);
    pthread_mutex_unlock(&S->mu);
    return ready ? 0 : 400;
}

static jv *placed_json(jarena *a, srv_t *S) {
    const ag_place *p = ag_supervisor_place(S->sv);
    const ag_worker_config *c = &S->cfg.worker;
    jv *o = jv_map(a);
    jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
    jv_set(a, o, "context_size", jv_int(a, p->n_ctx));
    jv_set(a, o, "cache_bits", jv_int(a, c->cache_bits == 16 ? 16 : 8));
    if (c->loops > 0) jv_set(a, o, "loops", jv_int(a, c->loops));
    if (c->self_spec) jv_set(a, o, "self_speculation", jv_bool(1));
    jv_set(a, o, "slots", jv_int(a, ag_supervisor_slots(S->sv)));
    jv_set(a, o, "placement", jv_str(a, placement_word(c->placement), strlen(placement_word(c->placement))));
    jv_set(a, o, "card", jv_int(a, c->card));
    jv_set(a, o, "layers_experts_in_memory", jv_int(a, p->n_layers_experts_in_memory));
    jv_set(a, o, "card_bytes", jv_int(a, (long long)p->card_bytes));
    jv_set(a, o, "card_held", jv_int(a, (long long)p->card_held));
    jv_set(a, o, "memory_bytes", jv_int(a, (long long)p->memory_bytes));
    jv_set(a, o, "ram_bytes", jv_int(a, (long long)p->ram_bytes));
    jv_set(a, o, "threads", jv_int(a, c->n_threads));
    jv_set(a, o, "card_sms", jv_int(a, c->card_sms));
    jv_set(a, o, "cpu_cores", jv_str(a, c->cpu_cores, strlen(c->cpu_cores)));
    jv_set(a, o, "load_duration_ms", jv_int(a, S->loaded_ns / 1000000));
    return o;
}

static void agent_door(server_t *SV, const jv *r, ag_http_res *res) {
    const jv *msgs = jv_get(r, "messages"), *b64 = jv_get(r, "files_b64");
    if (!msgs || msgs->t != J_LIST || !msgs->u.l.n) { send_error(res, 400, "\"messages\" is the conversation, a list that is not empty", "invalid_request_error"); return; }
    char base[96], out[4200], why[2048];
    snprintf(base, sizeof(base), "http://127.0.0.1:%d", SV->cfg.port);
    if (SV->cfg.outputs[0]) snprintf(out, sizeof(out), "%s", SV->cfg.outputs);
    else snprintf(out, sizeof(out), "%s/outputs", SV->cfg.models[0] ? SV->cfg.models : ".");
    const ag_agent_cfg cfg = {base, out, b64 && b64->t == J_BOOL && b64->u.b};
    jarena *a = jarena_new();
    size_t n;
    char *answer = NULL, *files = NULL;
    if (ag_agent_turn(&cfg, jv_dump(a, msgs, &n), &answer, &files, why, sizeof(why)) != 0) {
        send_error(res, 500, why, "server_error");
        jarena_free(a);
        return;
    }
    jv *o = jv_map(a), *ch = jv_list(a), *c0 = jv_map(a), *m = jv_map(a);
    char w[64], id[64];
    snprintf(id, sizeof(id), "chatcmpl-agent-%lld", now_ns());
    jv_set(a, m, "role", jv_str(a, "assistant", 9));
    jv_set(a, m, "content", jv_str(a, answer, strlen(answer)));
    jv_set(a, c0, "index", jv_int(a, 0));
    jv_set(a, c0, "message", m);
    jv_set(a, c0, "finish_reason", jv_str(a, "stop", 4));
    jv_push(a, ch, c0);
    jv_set(a, o, "id", jv_str(a, id, strlen(id)));
    jv_set(a, o, "object", jv_str(a, "chat.completion", 15));
    jv_set(a, o, "created", jv_int(a, (long long)time(NULL)));
    jv_set(a, o, "model", jv_str(a, "agent", 5));
    jv_set(a, o, "choices", ch);
    jv *fl = jv_from_json(a, files, strlen(files), w, sizeof(w));
    jv_set(a, o, "files", fl ? fl : jv_list(a));
    send_json(res, 200, a, o);
    free(answer);
    free(files);
    jarena_free(a);
}

static void positions_json(server_t *SV, jarena *a, jv *o) {
    char pos[AG_N_POSITIONS][256];
    positions_now(SV, pos);
    jv *m = jv_map(a);
    for (int i = 0; i < AG_N_POSITIONS; i++)
        if (pos[i][0]) jv_set(a, m, AG_POSITIONS[i], jv_str(a, pos[i], strlen(pos[i])));
    jv_set(a, o, "positions", m);
    ag_pos_line l[AG_MAX_LINES];
    const int n = ag_positions_lines(SV->cfg.models, l, AG_MAX_LINES);
    jv *ls = jv_list(a);
    for (int i = 0; i < n; i++) {
        int first = 1;
        for (int j = 0; j < i; j++)
            if (!strcmp(l[j].position, l[i].position)) first = 0;
        const char *kind = ag_model_kind(SV->lib, l[i].model);
        jv *one = jv_map(a);
        jv_set(a, one, "position", jv_str(a, l[i].position, strlen(l[i].position)));
        jv_set(a, one, "model", jv_str(a, l[i].model, strlen(l[i].model)));
        jv_set(a, one, "own", jv_bool(first));
        jv_set(a, one, "custom", jv_bool(ag_position_index(l[i].position) < 0));
        if (kind) jv_set(a, one, "kind", jv_str(a, kind, strlen(kind)));
        ag_entry e;
        if (kind && !strcmp(kind, "writes") && ag_library_find(SV->lib, l[i].model, &e) == 0) {
            const struct gguf_context *g = facts_of(e.file);
            char key[160];
            double v = 0;
            snprintf(key, sizeof(key), "%s.context_length", g ? g_str(g, "general.architecture") : "");
            if (e.n_ctx > 0) jv_set(a, one, "context_size", jv_int(a, e.n_ctx));
            jv_set(a, one, "context_own", jv_bool(e.own_ctx));
            jv_set(a, one, "cache_bits", jv_int(a, e.cache_bits == 16 ? 16 : 8));
            if (g && g_num(g, key, &v) == 0 && v > 0) jv_set(a, one, "context_most", jv_int(a, (long long)v));
            snprintf(key, sizeof(key), "%s.loop_conditioning.max_loops", g ? g_str(g, "general.architecture") : "");
            if (g && g_num(g, key, &v) == 0 && v > 0) {
                jv_set(a, one, "loops", jv_int(a, e.loops > 0 ? e.loops : 2));
                jv_set(a, one, "loops_most", jv_int(a, (long long)v));
            }
        }
        jv_push(a, ls, one);
    }
    jv_set(a, o, "lines", ls);
}

static void positions_door(server_t *SV, const ag_http_req *req, ag_http_res *res, int post) {
    jarena *a = jarena_new();
    char why[1024] = "";
    if (post) {
        jv *r = body_of(a, req);
        const jv *p = r ? jv_get(r, "position") : NULL, *m = r ? jv_get(r, "model") : NULL;
        if (!p || p->t != J_STR) { send_error(res, 400, "the request names no \"position\"", "invalid_request_error"); jarena_free(a); return; }
        if (m && m->t != J_STR && m->t != J_NONE) { send_error(res, 400, "\"model\" is a model's name, or null to clear the position", "invalid_request_error"); jarena_free(a); return; }
        if (!SV->cfg.models[0]) { send_error(res, 400, "this server has no models folder to keep its positions in (--models)", "invalid_request_error"); jarena_free(a); return; }
        char pn[64], mn[512] = "";
        snprintf(pn, sizeof(pn), "%.*s", (int)p->u.s.n, p->u.s.s);
        if (m && m->t == J_STR) snprintf(mn, sizeof(mn), "%.*s", (int)m->u.s.n, m->u.s.s);
        const jv *add = r ? jv_get(r, "add") : NULL, *drop = r ? jv_get(r, "drop") : NULL;
        const int rc = drop && drop->t == J_BOOL && drop->u.b ? ag_position_drop(SV->cfg.models, pn, mn, why, sizeof(why))
                       : add && add->t == J_BOOL && add->u.b ? ag_position_add(SV->cfg.models, SV->lib, pn, mn, SV->mosaic, why, sizeof(why))
                       : ag_position_set(SV->cfg.models, SV->lib, pn, mn, why, sizeof(why));
        if (rc != 0) { send_error(res, 400, why, "invalid_request_error"); jarena_free(a); return; }
        fprintf(stderr, "aigearbox: %s\n", why);
    }
    jv *o = jv_map(a);
    positions_json(SV, a, o);
    if (why[0]) jv_set(a, o, "words", jv_str(a, why, strlen(why)));
    send_json(res, 200, a, o);
    jarena_free(a);
}

static jv *limits_of(server_t *SV, jarena *a, const ag_entry *e) {
    const char *fmt = "", *fam = sound_family(e->file, &fmt), *names[8] = {e->name};
    ag_entry o[7];
    int n = 1;
    for (int i = 0, k = ag_library_count(SV->lib); e->digest[0] && i < k && n < 8; i++)
        if (ag_library_get(SV->lib, i, &o[n - 1]) == 0 && !strcmp(o[n - 1].digest, e->digest) && strcmp(o[n - 1].name, e->name)) names[n] = o[n - 1].name, n++;
    return ag_limitations(a, fam ? fam : g_str(facts_of(e->file), "general.architecture"), names, n);
}

static void limitations_door(server_t *SV, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *list = jv_list(a);
    for (int i = 0, k = ag_library_count(SV->lib); i < k; i++) {
        ag_entry e;
        if (ag_library_get(SV->lib, i, &e) != 0) continue;
        char title[300];
        title_of(SV, &e, title, sizeof(title));
        jv *one = limits_of(SV, a, &e);
        if (!one) one = jv_map(a), jv_set(a, one, "family", jv_str(a, "", 0)), jv_set(a, one, "can", jv_list(a)), jv_set(a, one, "limitations", jv_list(a));
        jv_set(a, one, "model", jv_str(a, e.name, strlen(e.name)));
        jv_set(a, one, "title", jv_str(a, title[0] ? title : e.name, strlen(title[0] ? title : e.name)));
        jv_push(a, list, one);
    }
    jv_set(a, o, "models", list);
    send_json(res, 200, a, o);
    jarena_free(a);
}

static void tools_json(server_t *SV, jarena *a, jv *list) {
    ag_pos_line l[AG_MAX_LINES];
    const int n = ag_positions_lines(SV->cfg.models, l, AG_MAX_LINES);
    for (int i = 0; i < n; i++) {
        int first = 1;
        for (int j = 0; j < i; j++)
            if (!strcmp(l[j].position, l[i].position)) first = 0;
        ag_entry e;
        if (ag_library_find(SV->lib, l[i].model, &e) != 0) continue;
        char title[300];
        title_of(SV, &e, title, sizeof(title));
        const char *kind = ag_model_kind(SV->lib, e.name);
        jv *t = ag_tool_write(a, l[i].position, e.name, title, first, kind, e.file, e.companions, limits_of(SV, a, &e));
        if (t) jv_set(a, t, "accepted", jv_bool(!SV->cfg.models[0] || ag_licence_accepted(SV->cfg.models, e.name)));
        if (t) jv_push(a, list, t);
        jv *cl = kind && !strcmp(kind, "speaks") ? ag_tool_write_clone(a, l[i].position, e.name, title, first, e.file) : NULL;
        if (cl) jv_push(a, list, cl);
    }
}

static void tools_door(server_t *SV, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *o = jv_map(a), *list = jv_list(a);
    tools_json(SV, a, list);
    jv_set(a, o, "tools", list);
    send_json(res, 200, a, o);
    jarena_free(a);
}

static void run_door(server_t *SV, const ag_http_req *req, ag_http_res *res, const char *position) {
    jarena *a = jarena_new();
    char why[1024] = "";
    jv *r = req->body_len ? body_of(a, req) : jv_map(a);
    if (!r || r->t != J_MAP) { send_error(res, 400, "a tool's arguments are a JSON object", "invalid_request_error"); jarena_free(a); return; }
    ag_pos_line l[AG_MAX_LINES];
    const int n = ag_positions_lines(SV->cfg.models, l, AG_MAX_LINES);
    const jv *want = jv_get(r, "model");
    char asked[256] = "", held[1024] = "";
    if (want && want->t == J_STR) snprintf(asked, sizeof(asked), "%.*s", (int)want->u.s.n, want->u.s.s);
    const char *model = NULL;
    for (int i = 0; i < n; i++) {
        if (strcmp(l[i].position, position)) continue;
        snprintf(held + strlen(held), sizeof(held) - strlen(held), "%s%s", held[0] ? ", " : "", l[i].model);
        if (!model && (!asked[0] || !strcmp(asked, l[i].model))) model = l[i].model;
    }
    if (!held[0]) {
        snprintf(why, sizeof(why), "no model holds the %s position on this engine", position);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (!model) {
        snprintf(why, sizeof(why), "the %s position holds %s; %s is not among them", position, held, asked);
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    const char *kind = ag_model_kind(SV->lib, model);
    jv_del(r, "model");
    char base[64];
    snprintf(base, sizeof(base), "http://127.0.0.1:%d", SV->port);
    jv *out = NULL;
    const jv *tv = jv_get(r, "tool");
    const int clone = tv && tv->t == J_STR && tv->u.s.n == 11 && !memcmp(tv->u.s.s, "clone_voice", 11);
    jv_del(r, "tool");
    int st;
    if (clone) {
        ag_entry ce;
        char title[300] = "", pos[AG_N_POSITIONS][256];
        if (ag_library_find(SV->lib, model, &ce) == 0) title_of(SV, &ce, title, sizeof(title));
        if (ag_library_find(SV->lib, model, &ce) != 0 || !ag_speak_makes_voices(ce.file)) {
            snprintf(why, sizeof(why), "%s makes no voices from recordings", model);
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
        positions_now(SV, pos);
        const int k = ag_position_index("stt");
        st = ag_run_clone(base, position, model, title, k >= 0 && pos[k][0] ? pos[k] : NULL, r, a, &out, why, sizeof(why));
    } else {
        size_t an = 0, fn = 0;
        const char *acc = ag_http_header(req, "Accept", &an);
        char *film = NULL;
        const int bytes = acc && an == 9 && !strncasecmp(acc, "video/mp4", 9);
        ag_run_for(ag_http_fd(res));
        st = ag_run_tool(base, position, model, kind ? kind : "", r, a, &out, bytes ? &film : NULL, &fn, why, sizeof(why));
        ag_run_for(-1);
        if (st == 0 && film) { ag_http_send(res, 200, "video/mp4", film, fn); free(film); jarena_free(a); return; }
        free(film);
    }
    if (st != 0 || !out) send_error(res, st ? st : 500, why[0] ? why : "the tool could not be run", st >= 500 || !st ? "server_error" : "invalid_request_error");
    else send_json(res, 200, a, out);
    jarena_free(a);
}

static void mosaic_door(server_t *SV, const ag_http_req *req, ag_http_res *res, int post) {
    jarena *a = jarena_new();
    if (post) {
        jv *r = body_of(a, req);
        const jv *on = r ? jv_get(r, "on") : NULL, *wj = r ? jv_get(r, "wait_after_jobs_s") : NULL, *wr = r ? jv_get(r, "wait_after_runs_s") : NULL,
                 *wt = r ? jv_get(r, "turn_s") : NULL, *ww = r ? jv_get(r, "warm") : NULL;
        if (ww && ww->t != J_BOOL) { send_error(res, 400, "warm is true or false: a thinking model kept warm as it steps off", "invalid_request_error"); jarena_free(a); return; }
        if (ww && !SV->cfg.models[0]) { send_error(res, 400, "this server has no models folder to keep the warm copy's switch in (--models)", "invalid_request_error"); jarena_free(a); return; }
        if (ww) {
            char kp[4200];
            snprintf(kp, sizeof(kp), "%s/aigearbox.mosaic-warm", SV->cfg.models);
            if (ww->u.b) unlink(kp);
            else {
                FILE *f = fopen(kp, "w");
                if (!f) { send_error(res, 500, "the warm copy's switch could not be kept in the models folder", "server_error"); jarena_free(a); return; }
                fputs("off\n", f);
                fclose(f);
            }
            SV->warm = ww->u.b;
            fprintf(stderr, "aigearbox: Mosaic's warm copy turned %s\n", ww->u.b ? "on" : "off");
            if (!ww->u.b) drop_all_warm(SV, NULL, "the warm copy was turned off");
        }
        double vj = SV->wait_jobs, vr = SV->wait_runs, vt = SV->turn_s;
        if (wt && (!num_of(wt, &vt) || vt < 1 || vt > 3600)) {
            send_error(res, 400, "turn_s is seconds, 1 to 3600: how long a model waits for another's turn to end", "invalid_request_error");
            jarena_free(a);
            return;
        }
        if ((wj && !num_of(wj, &vj)) || (wr && !num_of(wr, &vr)) || vj < 0 || vj > 300 || vr < 0 || vr > 300) {
            send_error(res, 400, "wait_after_jobs_s and wait_after_runs_s are seconds, 0 to 300", "invalid_request_error");
            jarena_free(a);
            return;
        }
        if ((wj || wr || wt) && !SV->cfg.models[0]) { send_error(res, 400, "this server has no models folder to keep the waits in (--models)", "invalid_request_error"); jarena_free(a); return; }
        if (wj || wr || wt) {
            char wp[4200];
            snprintf(wp, sizeof(wp), "%s/aigearbox.mosaic-wait", SV->cfg.models);
            FILE *f = fopen(wp, "w");
            if (!f) { send_error(res, 500, "the waits could not be kept in the models folder", "server_error"); jarena_free(a); return; }
            fprintf(f, "jobs=%g\nruns=%g\nturn=%g\n", vj, vr, vt);
            fclose(f);
            SV->wait_jobs = vj, SV->wait_runs = vr, SV->turn_s = vt;
            fprintf(stderr, "aigearbox: Mosaic's home comes back %g s after a picture, a film or music, %g s after speech, hearing or a check\n", vj, vr);
        }
        if (!on && (wj || wr || wt || ww)) goto said;
        if (!on || on->t != J_BOOL) { send_error(res, 400, "the request names no \"on\" (true or false)", "invalid_request_error"); jarena_free(a); return; }
        char mp[4200];
        snprintf(mp, sizeof(mp), "%s/aigearbox.mosaic", SV->cfg.models);
        if (!SV->cfg.models[0]) { send_error(res, 400, "this server has no models folder to keep Mosaic in (--models)", "invalid_request_error"); jarena_free(a); return; }
        const jv *hm = jv_get(r, "home");
        if (hm && hm->t == J_STR) snprintf(SV->mosaic_home, sizeof(SV->mosaic_home), "%.255s", hm->u.s.s);
        if (on->u.b) {
            FILE *f = fopen(mp, "w");
            if (!f) { send_error(res, 500, "Mosaic could not be kept in the models folder", "server_error"); jarena_free(a); return; }
            fputs("on\n", f);
            if (SV->mosaic_home[0]) fprintf(f, "home=%s\n", SV->mosaic_home);
            fclose(f);
        } else {
            unlink(mp);
            SV->mosaic_home[0] = 0;
        }
        SV->mosaic = on->u.b;
        fprintf(stderr, "aigearbox: Mosaic turned %s\n", on->u.b ? "on" : "off");
        if (!on->u.b) drop_all_warm(SV, NULL, "Mosaic was turned off");
    }
said:;
    jv *o = jv_map(a);
    jv_set(a, o, "on", jv_bool(SV->mosaic));
    jv_set(a, o, "wait_after_jobs_s", jv_float(a, SV->wait_jobs));
    jv_set(a, o, "wait_after_runs_s", jv_float(a, SV->wait_runs));
    jv_set(a, o, "turn_s", jv_float(a, SV->turn_s));
    jv_set(a, o, "warm", jv_bool(SV->warm));
    {
        jv *kept = jv_list(a);
        pthread_mutex_lock(&SV->mu);
        for (srv_t *m = SV->models; m; m = m->next) {
            pthread_mutex_lock(&m->mu);
            if (m->warm) {
                jv *one = jv_map(a);
                jv_set(a, one, "model", jv_str(a, m->id, strlen(m->id)));
                jv_set(a, one, "memory_bytes", jv_int(a, (long long)m->warm_bytes));
                jv_push(a, kept, one);
            }
            pthread_mutex_unlock(&m->mu);
        }
        pthread_mutex_unlock(&SV->mu);
        jv_set(a, o, "kept_warm", kept);
    }
    {
        jv *now = jv_list(a);
        pthread_mutex_lock(&SV->mu);
        for (srv_t *m = SV->models; m; m = m->next) {
            pthread_mutex_lock(&m->mu);
            if (m->active > 0 || m->waiting > 0) {
                jv *one = jv_map(a);
                jv_set(a, one, "model", jv_str(a, m->id, strlen(m->id)));
                jv_set(a, one, "on_card", jv_bool(m->state == ST_READY));
                jv_set(a, one, "answering", jv_int(a, m->active));
                jv_set(a, one, "waiting", jv_int(a, m->waiting));
                jv_set(a, one, "in_line_s", jv_float(a, m->line_ns ? (now_ns() - m->line_ns) / 1e9 : 0));
                jv_push(a, now, one);
            }
            pthread_mutex_unlock(&m->mu);
        }
        pthread_mutex_unlock(&SV->mu);
        jv_set(a, o, "calls", now);
    }
    char home[256];
    mosaic_home_of(SV, home);
    jv_set(a, o, "home", jv_str(a, home, strlen(home)));
    jv_set(a, o, "home_named", jv_bool(SV->mosaic_home[0] != 0));
    const char *w = SV->mosaic ? "on: every model may be on this card, swapping places as they are needed, home brought back after"
                               : "off: only the models that fit the card together are kept on it";
    jv_set(a, o, "words", jv_str(a, w, strlen(w)));
    send_json(res, 200, a, o);
    jarena_free(a);
}

static void load_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    char why[1536];
    jv *r = body_of(a, req);
    const jv *model = r ? jv_get(r, "model") : NULL;
    if (!is_str(model) || !model->u.s.n) { send_error(res, 400, "the request names no \"model\"", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, model->u.s.s);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", model->u.s.s);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    asked_t q;
    int st = asked_of(r, &q, why, sizeof(why));
    if (!st) st = place_asked(S, &q, why, sizeof(why));
    if (st) { send_error(res, st, why, "invalid_request_error"); jarena_free(a); return; }
    pthread_mutex_lock(&S->mu);
    if (S->state != ST_READY || !S->sv) {
        pthread_mutex_unlock(&S->mu);
        send_error(res, 409, "the model was unloaded as it was loaded; ask again", "invalid_request_error");
        jarena_free(a);
        return;
    }
    jv *o = placed_json(a, S);
    pthread_mutex_unlock(&S->mu);
    send_json(res, 200, a, o);
    jarena_free(a);
}

static int embed_one(srv_t *S, const char *text, size_t len, int truncate, float *out, int max, int *dim, int *n_tokens, char *why, size_t why_len) {
    const ag_model *m = ag_supervisor_model(S->sv);
    if (!m->embedding) { snprintf(why, why_len, "this model does not support embeddings"); return 400; }
    const int n = ag_tokenize_add(m, text, len, NULL, 0, why, why_len);
    if (n < 0) return 400;
    if (n == 0) { snprintf(why, why_len, "the input is empty"); return 400; }
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)n);
    ag_tokenize_add(m, text, len, ids, n, why, why_len);
    const int ctx = ag_supervisor_place(S->sv)->n_ctx;
    int use = n;
    if (ctx > 0 && n > ctx) {
        if (!truncate) {
            free(ids);
            snprintf(why, why_len, "the input length exceeds the context length");
            return 400;
        }
        use = ctx;
    }
    const int rc = ag_supervisor_embed(S->sv, ids, use, out, max, dim, why, why_len);
    free(ids);
    *n_tokens = use;
    return rc == 0 ? 0 : 500;
}

static int is_content_entry(const jv *v) { return v && v->t == J_MAP && jv_get(v, "content"); }
static const jv *embed_inputs(jarena *a, const jv *r, const char *key) {
    const jv *in = jv_get(r, key);
    if (is_str(in) || is_content_entry(in)) {
        jv *l = jv_list(a);
        jv_push(a, l, (jv *)in);
        return l;
    }
    if (in && in->t == J_LIST && in->u.l.n) {
        for (size_t i = 0; i < in->u.l.n; i++)
            if (!is_str(in->u.l.a[i]) && !is_content_entry(in->u.l.a[i])) return NULL;
        return in;
    }
    return NULL;
}

static int dec_labels(const ag_model *m, int32_t *ids, char (*text)[3], int max) {
    int n = 0;
    char code[3];
    for (int len = 1; len <= 2 && n < max; len++)
        for (int a = 0; a < 26 && n < max; a++)
            for (int b = 0; b < (len == 1 ? 1 : 26) && n < max; b++) {
                code[0] = (char)('A' + a), code[1] = len == 2 ? (char)('A' + b) : 0, code[2] = 0;
                int32_t t[4];
                char w[64];
                if (ag_tokenize(m, code, strlen(code), 0, t, 4, w, sizeof(w)) == 1) {
                    ids[n] = t[0];
                    memcpy(text[n], code, 3);
                    n++;
                }
            }
    return n;
}

static double dec_temperature(const ag_model *m, const char *type, int n) {
    const char *bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
    char key[256];
    double t;
    snprintf(key, sizeof(key), "%s.decision.temperature.%s.%s", ag_model_family(m), type, bucket);
    if (ag_model_meta_number(m, key, &t) == 0 && t > 0) return t;
    snprintf(key, sizeof(key), "%s.decision.temperature.%s", ag_model_family(m), type);
    if (ag_model_meta_number(m, key, &t) == 0 && t > 0) return t;
    return 1.0;
}

static int32_t d1_tok1(const ag_model *m, const char *text) {
    int32_t t[4];
    char w[64];
    return ag_tokenize(m, text, strlen(text), 0, t, 4, w, sizeof(w)) == 1 ? t[0] : -1;
}

static int d1_labels(const ag_model *m, const char *type, const jv *opts, char (*texts)[64], int32_t *cand, int *n_cand, int *grp, char *why,
                     size_t why_len) {
    const int n = (int)opts->u.l.n;
    *n_cand = 0;
    if (strcmp(type, "choice")) {
        for (int i = 0; i < n; i++) {
            const jv *k = jv_get(opts->u.l.a[i], "key");
            char key[64];
            snprintf(key, sizeof(key), "%.*s", (int)k->u.s.n, k->u.s.s);
            static const char *const yes[3] = {"yes", "Yes", "YES"}, *const no[3] = {"no", "No", "NO"};
            const char *forms[3] = {key, NULL, NULL};
            const int nf = !strcmp(type, "score") ? 1 : 3;
            if (strcmp(type, "score")) for (int f = 0; f < 3; f++) forms[f] = !strcmp(key, "true") ? yes[f] : no[f];
            int g = 0;
            for (int f = 0; f < nf; f++) {
                const int32_t t = d1_tok1(m, forms[f]);
                int seen = 0;
                for (int j = 0; j < g; j++) seen |= cand[*n_cand + j] == t;
                if (t >= 0 && !seen) cand[*n_cand + g++] = t;
            }
            if (!g) { snprintf(why, why_len, "decision label is not a single token: %s", key); return -1; }
            snprintf(texts[i], 64, "%s", key);
            grp[i] = g, *n_cand += g;
        }
        return 0;
    }
    int letters = 1;
    for (int i = 0; i < n; i++) {
        const jv *k = jv_get(opts->u.l.a[i], "key");
        letters = letters && k->u.s.n == 1 && isalpha((unsigned char)k->u.s.s[0]);
    }
    int32_t used[256];
    int n_used = 0;
    for (int i = 0; i < n; i++) {
        char code[8];
        const jv *k = jv_get(opts->u.l.a[i], "key");
        if (letters) snprintf(code, sizeof(code), "%.*s", (int)k->u.s.n, k->u.s.s);
        else if (n <= 26) snprintf(code, sizeof(code), "%c", 'A' + i);
        else snprintf(code, sizeof(code), "%02d", i);
        int taken = 0;
        for (int pi = -1; !taken && pi < 26 + 100 + 26 + 200 + 26 * 26; pi++) {
            char c[8];
            if (pi < 0) snprintf(c, sizeof(c), "%s", code);
            else if (pi < 26) snprintf(c, sizeof(c), "%c", 'A' + pi);
            else if (pi < 126) snprintf(c, sizeof(c), "%02d", pi - 26);
            else if (pi < 152) snprintf(c, sizeof(c), "%c", 'a' + (pi - 126));
            else if (pi < 352) snprintf(c, sizeof(c), "#%d", pi - 152);
            else snprintf(c, sizeof(c), "%c%c", 'A' + (pi - 352) / 26, 'A' + (pi - 352) % 26);
            const int32_t t = d1_tok1(m, c);
            int seen = 0;
            for (int j = 0; j < n_used; j++) seen |= used[j] == t;
            if (t < 0 || seen || n_used >= 256) continue;
            used[n_used++] = t;
            int g = 0;
            cand[*n_cand + g++] = t;
            char sp[10];
            snprintf(sp, sizeof(sp), " %s", c);
            const int32_t t2 = d1_tok1(m, sp);
            if (t2 >= 0 && t2 != t) cand[*n_cand + g++] = t2;
            snprintf(texts[i], 64, "%s", c);
            grp[i] = g, *n_cand += g;
            taken = 1;
        }
        if (!taken) { snprintf(why, why_len, "no single-token label left for %d options", n); return -1; }
    }
    return 0;
}

static int decision_tokens(srv_t *S, const ag_model *m, const char *prompt, size_t plen, const media_item_t *items, int n_items, prompt_t *pp,
                           char *why, size_t why_len) {
    if (!n_items) {
        const int nt = ag_tokenize(m, prompt, plen, 1, NULL, 0, why, why_len);
        if (nt <= 0 || !(pp->ids = malloc(sizeof(int32_t) * (size_t)nt))) return nt > 0 ? -1 : nt;
        ag_tokenize(m, prompt, plen, 1, pp->ids, nt, why, why_len);
        return pp->n_ids = nt;
    }
    const size_t ml = strlen(MEDIA_MARKER);
    const int32_t bos = ag_token_bos_added(m);
    int n_ids = 0;
    for (int pass = 0; pass < 2; pass++) {
        int o = bos >= 0, md = 0, k = 0;
        if (pass && bos >= 0) pp->ids[0] = bos;
        const char *p = prompt, *stop = prompt + plen;
        for (;;) {
            const char *mk = memmem(p, (size_t)(stop - p), MEDIA_MARKER, ml);
            const size_t pn = (size_t)((mk ? mk : stop) - p);
            const int t = pn ? ag_tokenize(m, p, pn, 1, pass ? pp->ids + o : NULL, pass ? n_ids - o : 0, why, why_len) : 0;
            if (t < 0) return -1;
            o += t;
            if (!mk) break;
            if (k >= n_items) { snprintf(why, why_len, "the decision's prompt has more picture places than pictures"); return -1; }
            place_item(S, m, &items[k], pass, pp, n_ids, &o, &md, why, why_len);
            p = mk + ml, k++;
        }
        if (!pass) {
            if (k != n_items) { snprintf(why, why_len, "the decision's prompt has %d picture places for %d pictures", k, n_items); return -1; }
            n_ids = o;
            pp->ids = malloc(sizeof(int32_t) * (size_t)n_ids);
            pp->media = calloc((size_t)md, sizeof(ag_media));
            pp->n_media = md;
            if (!pp->ids || !pp->media) return -1;
        }
    }
    return pp->n_ids = n_ids;
}

static void prompt_media_free(prompt_t *pp) {
    for (int i = 0; i < pp->n_media; i++) free(pp->media[i].pic);
    free(pp->media), free(pp->ids);
    pp->media = NULL, pp->ids = NULL, pp->n_media = pp->n_ids = 0;
}

#define D1O_SEP "<<d1omni:sep>>"
#define D1O_STATE "<<d1omni:state>>"
#define D1O_QUESTION "<<d1omni:question>>"
#define D1O_OPTION "<<d1omni:option>>"

static jv *d1o_escape_str(jarena *a, const char *s, size_t n) {
    char *o = malloc(n * 2 + 8);
    size_t k = 0;
    for (size_t i = 0; i < n;) {
        if (i + 1 < n && s[i] == '<' && s[i + 1] == '|') {
            size_t j = i + 2;
            while (j < n && (isalnum((unsigned char)s[j]) || s[j] == '_')) j++;
            if (j > i + 2 && j + 1 < n && s[j] == '|' && s[j + 1] == '>') {
                o[k++] = '<', o[k++] = (char)0xC2, o[k++] = (char)0xA6;
                memcpy(o + k, s + i + 2, j - i - 2), k += j - i - 2;
                o[k++] = (char)0xC2, o[k++] = (char)0xA6, o[k++] = '>';
                i = j + 2;
                continue;
            }
        }
        o[k++] = s[i++];
    }
    jv *v = jv_str(a, o, k);
    free(o);
    return v;
}

static jv *d1o_escape(jarena *a, const jv *v, int depth) {
    if (!v || depth > 64) return jv_none();
    if (v->t == J_STR) return d1o_escape_str(a, v->u.s.s, v->u.s.n);
    if (v->t == J_LIST) {
        jv *l = jv_list(a);
        for (size_t i = 0; i < v->u.l.n; i++) jv_push(a, l, d1o_escape(a, v->u.l.a[i], depth + 1));
        return l;
    }
    if (v->t == J_MAP) {
        jv *m = jv_map(a);
        for (size_t i = 0; i < v->u.m.n; i++) {
            const jv *ek = d1o_escape_str(a, v->u.m.k[i]->u.s.s, v->u.m.k[i]->u.s.n);
            char *kz = strndup(ek->u.s.s, ek->u.s.n);
            jv_set(a, m, kz, d1o_escape(a, v->u.m.v[i], depth + 1));
            free(kz);
        }
        return m;
    }
    return jv_copy(a, v);
}

static jv *d1o_replace(jarena *a, const jv *v, const char *from, const char *to, int depth) {
    if (!v || depth > 64) return jv_none();
    if (v->t == J_STR) {
        const size_t fl = strlen(from), tl = strlen(to);
        char *o = malloc(v->u.s.n * (tl > fl ? tl : 1) + 8);
        size_t k = 0;
        for (size_t i = 0; i < v->u.s.n;) {
            if (i + fl <= v->u.s.n && !memcmp(v->u.s.s + i, from, fl)) { memcpy(o + k, to, tl), k += tl, i += fl; continue; }
            o[k++] = v->u.s.s[i++];
        }
        jv *r = jv_str(a, o, k);
        free(o);
        return r;
    }
    if (v->t == J_LIST) {
        jv *l = jv_list(a);
        for (size_t i = 0; i < v->u.l.n; i++) jv_push(a, l, d1o_replace(a, v->u.l.a[i], from, to, depth + 1));
        return l;
    }
    if (v->t == J_MAP) {
        jv *m = jv_map(a);
        for (size_t i = 0; i < v->u.m.n; i++) {
            char *kz = strndup(v->u.m.k[i]->u.s.s, v->u.m.k[i]->u.s.n);
            jv_set(a, m, kz, d1o_replace(a, v->u.m.v[i], from, to, depth + 1));
            free(kz);
        }
        return m;
    }
    return jv_copy(a, v);
}

static int d1o_piece(const ag_model *m, const char *s, size_t n, int n_max, int32_t **ids, int *n_ids, int *cap, char *why, size_t why_len) {
    const int k = n ? ag_tokenize(m, s, n, 1, NULL, 0, why, why_len) : 0;
    if (k < 0) return -1;
    if (*n_ids + k > *cap) *cap = (*n_ids + k) * 2 + 16, *ids = realloc(*ids, sizeof(int32_t) * (size_t)*cap);
    if (k && ag_tokenize(m, s, n, 1, *ids + *n_ids, k, why, why_len) != k) return -1;
    *n_ids += n_max >= 0 && k > n_max ? n_max : k;
    return 0;
}

static int d1o_tokens(const ag_model *m, const char *prompt, size_t plen, int n_files, int is_audio, int n_media, int n_options, int32_t **ids_out,
                      int *n_out, int32_t *marks, char *why, size_t why_len) {
    const char *sep = D1O_SEP;
    const size_t sl = strlen(sep);
    const char *p = prompt, *end = prompt + plen;
    const char *first_end = memmem(p, plen, sep, sl);
    if (!first_end || (size_t)(first_end - p) != strlen(MEDIA_MARKER) * (size_t)n_files) { snprintf(why, why_len, "unexpected layout of the decision prompt"); return -1; }
    int n_max = 16384;
    if (n_files) {
        const int left = 16384 - (n_media < 16384 ? n_media : 16384);
        n_max = (is_audio ? 15360 : 896) < left ? (is_audio ? 15360 : 896) : left;
        if (n_max < 64) { snprintf(why, why_len, "the media take %d of the 16384 positions, send fewer images", n_media); return -1; }
    }
    const int budget = 24 * n_options + 32 < n_max / 2 ? 24 * n_options + 32 : n_max / 2;
    const int n_budget = budget > 96 ? budget : 96;
    const int opt_max = (n_budget - 3 * n_options) / n_options > 2 ? (n_budget - 3 * n_options) / n_options : 2, q_max = n_budget > 16 ? n_budget : 16;
    int32_t *head = NULL, *body = NULL, *tail = NULL;
    int nh = 0, nb = 0, nt = 0, ch = 0, cb = 0, ct = 0, has_state = 0, rc = 0;
    for (p = first_end + sl; p <= end && rc == 0;) {
        const char *nx = memmem(p, (size_t)(end - p), sep, sl), *pe = nx ? nx : end;
        size_t pl = (size_t)(pe - p);
        int lim = -1, is_state = 0;
        if (pl >= strlen(D1O_STATE) && !memcmp(p, D1O_STATE, strlen(D1O_STATE))) p += strlen(D1O_STATE), pl -= strlen(D1O_STATE), is_state = 1;
        else if (pl >= strlen(D1O_QUESTION) && !memcmp(p, D1O_QUESTION, strlen(D1O_QUESTION))) p += strlen(D1O_QUESTION), pl -= strlen(D1O_QUESTION), lim = q_max;
        else if (pl >= strlen(D1O_OPTION) && !memcmp(p, D1O_OPTION, strlen(D1O_OPTION))) p += strlen(D1O_OPTION), pl -= strlen(D1O_OPTION), lim = opt_max;
        if (is_state) {
            if (has_state) { snprintf(why, why_len, "unexpected layout of the decision prompt"); rc = -1; break; }
            rc = d1o_piece(m, p, pl, -1, &body, &nb, &cb, why, why_len), has_state = 1;
        } else if (has_state) rc = d1o_piece(m, p, pl, lim, &tail, &nt, &ct, why, why_len);
        else rc = d1o_piece(m, p, pl, lim, &head, &nh, &ch, why, why_len);
        if (!nx) break;
        p = nx + sl;
    }
    if (rc == 0 && !has_state) snprintf(why, why_len, "unexpected layout of the decision prompt"), rc = -1;
    int n = 0;
    int32_t *ids = NULL;
    if (rc == 0) {
        const int room = n_max - (nh + nt < n_max ? nh + nt : n_max);
        if (nb > room) nb = room;
        ids = malloc(sizeof(int32_t) * (size_t)(nh + nb + nt + 1));
        memcpy(ids, head, sizeof(int32_t) * (size_t)nh), n = nh;
        memcpy(ids + n, body, sizeof(int32_t) * (size_t)nb), n += nb;
        memcpy(ids + n, tail, sizeof(int32_t) * (size_t)nt), n += nt;
        if (n > n_max) n = n_max;
        double mid = -1;
        ag_model_meta_number(m, "tokenizer.ggml.mask_token_id", &mid);
        int k = 0;
        for (int i = 0; i < n; i++)
            if (ids[i] == (int32_t)mid) { if (k < n_options) marks[k] = n_media + i; k++; }
        if (mid < 0 || k != n_options) snprintf(why, why_len, "the options do not fit in the context"), rc = -1;
    }
    free(head), free(body), free(tail);
    if (rc != 0) { free(ids); return -1; }
    *ids_out = ids, *n_out = n;
    return 0;
}

static int laya_tokens(const ag_model *m, const char *prompt, size_t plen, int n_options, int32_t **ids_out, int *n_out, int32_t *marks, char *why,
                       size_t why_len) {
    double mk = -1, sp = -1, mh = 0;
    char key[160];
    ag_model_meta_number(m, "tokenizer.ggml.mask_token_id", &mk);
    ag_model_meta_number(m, "tokenizer.ggml.seperator_token_id", &sp);
    snprintf(key, sizeof(key), "%s.decision.max_head_tokens", ag_model_family(m));
    if (ag_model_meta_number(m, key, &mh) != 0 || mh < 1) { snprintf(why, why_len, "decision model has no valid max_head_tokens"); return -1; }
    if (mk < 0 || sp < 0) { snprintf(why, why_len, "decision model has no mask or sep token"); return -1; }
    const int32_t mask = (int32_t)mk, sep = (int32_t)sp;
    const size_t max_head = (size_t)mh, max_opt = 48;
    const int n = ag_tokenize(m, prompt, plen, 1, NULL, 0, why, why_len);
    if (n <= 0) return -1;
    int32_t *t = malloc(sizeof(int32_t) * (size_t)n), *out = malloc(sizeof(int32_t) * (size_t)n);
    int *at = malloc(sizeof(int) * (size_t)(n_options + 1));
    int nm = 0, rc = -1;
    ag_tokenize(m, prompt, plen, 1, t, n, why, why_len);
    for (int i = 0; i < n; i++)
        if (t[i] == mask) { if (nm < n_options) at[nm] = i; nm++; }
    snprintf(why, why_len, "unexpected layout of the decision prompt");
    if (nm == n_options && at[0] >= 2 && t[at[0] - 1] == sep && t[n - 1] == sep) {
        const size_t head_end = (size_t)at[0] - 1;
        size_t opts_end = (size_t)at[n_options - 1];
        while (opts_end < (size_t)n && t[opts_end] != sep) opts_end++;
        if (opts_end + 1 < (size_t)n) {
            size_t *len = malloc(sizeof(size_t) * (size_t)n_options), sum = 0;
            for (int i = 0; i < n_options; i++) {
                const size_t e = i + 1 < n_options ? (size_t)at[i + 1] : opts_end;
                len[i] = e - (size_t)at[i];
                if (len[i] > max_opt + 1) len[i] = max_opt + 1;
                sum += len[i];
            }
            if (sum + 16 > max_head) {
                size_t cap = (max_head - (max_head < 16 ? max_head : 16)) / (size_t)n_options;
                if (cap < 4) cap = 4;
                sum = 0;
                for (int i = 0; i < n_options; i++) { if (len[i] > cap) len[i] = cap; sum += len[i]; }
            }
            size_t q_max = max_head - (max_head < sum ? max_head : sum);
            if (q_max < 8) q_max = 8;
            int k = 0;
            out[k++] = t[0];
            const size_t q_end = head_end < 1 + q_max ? head_end : 1 + q_max;
            for (size_t i = 1; i < q_end; i++) out[k++] = t[i];
            out[k++] = sep;
            for (int i = 0; i < n_options; i++) {
                marks[i] = k;
                for (size_t j = 0; j < len[i]; j++) out[k++] = t[at[i] + (int)j];
            }
            for (size_t i = opts_end; i < (size_t)n; i++) out[k++] = t[i];
            free(len);
            *ids_out = out, *n_out = k, out = NULL, rc = 0;
        }
    }
    free(t), free(out), free(at);
    return rc;
}

static int dec_options(jarena *a, const char *type, const jv *crit, int true_first, int sorted, int omni, const char *qname, jv **out, char *why,
                       size_t why_len) {
    jv *opts = jv_list(a);
    *out = opts;
    if (!strcmp(type, "noul")) {
        if (crit && crit->t != J_MAP && crit->t != J_NONE) { snprintf(why, why_len, "questions.%s: \"criteria\" must be an object", qname); return -1; }
        for (int t = 0; t < 2; t++) {
            const char *k = (t ? 1 : 0) ^ true_first ? "true" : "false";
            jv *o = jv_map(a);
            jv_set(a, o, "key", jv_str(a, k, strlen(k)));
            const jv *d = crit && crit->t == J_MAP ? jv_get(crit, k) : NULL;
            if (!d && omni && crit && crit->t == J_MAP) d = jv_get(crit, !strcmp(k, "true") ? "yes" : "no");
            jv_set(a, o, "description", d ? jv_copy(a, d) : jv_none());
            jv_push(a, opts, o);
        }
        return 0;
    }
    if (!strcmp(type, "choice")) {
        if (!crit || crit->t != J_MAP || crit->u.m.n < 1) { snprintf(why, why_len, "questions.%s: \"criteria\" must be a non-empty object", qname); return -1; }
        size_t *ord = malloc(sizeof(size_t) * crit->u.m.n);
        for (size_t i = 0; i < crit->u.m.n; i++) ord[i] = i;
        for (size_t i = 1; sorted && i < crit->u.m.n; i++)
            for (size_t j = i; j > 0; j--) {
                const jv *x = crit->u.m.k[ord[j - 1]], *y = crit->u.m.k[ord[j]];
                const size_t ml = x->u.s.n < y->u.s.n ? x->u.s.n : y->u.s.n;
                const int cmp = memcmp(x->u.s.s, y->u.s.s, ml);
                if (cmp < 0 || (cmp == 0 && x->u.s.n <= y->u.s.n)) break;
                const size_t t = ord[j]; ord[j] = ord[j - 1], ord[j - 1] = t;
            }
        for (size_t i = 0; i < crit->u.m.n; i++) {
            jv *o = jv_map(a);
            jv_set(a, o, "key", jv_copy(a, crit->u.m.k[ord[i]]));
            jv_set(a, o, "description", jv_copy(a, crit->u.m.v[ord[i]]));
            jv_push(a, opts, o);
        }
        free(ord);
        return 0;
    }
    if (!crit || crit->t != J_LIST || crit->u.l.n < 2 || crit->u.l.n > 10) {
        snprintf(why, why_len, "questions.%s: \"criteria\" must be an array of 2 to 10 levels", qname);
        return -1;
    }
    for (size_t i = 0; i < crit->u.l.n; i++) {
        char kb[24];
        snprintf(kb, sizeof(kb), "%zu", i);
        jv *o = jv_map(a);
        jv_set(a, o, "key", jv_str(a, kb, strlen(kb)));
        jv_set(a, o, "description", jv_copy(a, crit->u.l.a[i]));
        jv_push(a, opts, o);
    }
    return 0;
}

static jv *jv_sorted(jarena *a, const jv *v, int depth) {
    if (!v || depth > 64) return jv_none();
    if (v->t == J_LIST) {
        jv *l = jv_list(a);
        for (size_t i = 0; i < v->u.l.n; i++) jv_push(a, l, jv_sorted(a, v->u.l.a[i], depth + 1));
        return l;
    }
    if (v->t != J_MAP) return jv_copy(a, v);
    size_t *ord = malloc(sizeof(size_t) * (v->u.m.n ? v->u.m.n : 1));
    for (size_t i = 0; i < v->u.m.n; i++) ord[i] = i;
    for (size_t i = 1; i < v->u.m.n; i++)
        for (size_t j = i; j > 0; j--) {
            const jv *x = v->u.m.k[ord[j - 1]], *y = v->u.m.k[ord[j]];
            const size_t ml = x->u.s.n < y->u.s.n ? x->u.s.n : y->u.s.n;
            const int cmp = memcmp(x->u.s.s, y->u.s.s, ml);
            if (cmp < 0 || (cmp == 0 && x->u.s.n <= y->u.s.n)) break;
            const size_t t = ord[j]; ord[j] = ord[j - 1], ord[j - 1] = t;
        }
    jv *m = jv_map(a);
    for (size_t i = 0; i < v->u.m.n; i++) {
        char *kz = strndup(v->u.m.k[ord[i]]->u.s.s, v->u.m.k[ord[i]]->u.s.n);
        jv_set(a, m, kz, jv_sorted(a, v->u.m.v[ord[i]], depth + 1));
        free(kz);
    }
    free(ord);
    return m;
}

#define CLEF_SEP "<<clef:sep>>"
#define CLEF_Q "<<clef:question>>"
#define CLEF_O "<<clef:option>>"
static int clef_joint(srv_t *S, jarena *a, const ag_model *m, const char *tmpl, const jv *state, const jv *questions, const media_item_t *items,
                      int n_items, float **scores, int *n_scores, int *n_tokens, char *why, size_t why_len) {
    jv *qs = jv_list(a);
    int total = 0;
    for (size_t qi = 0; qi < questions->u.m.n; qi++) {
        const jv *qn = questions->u.m.k[qi], *q = questions->u.m.v[qi], *qt = jv_get(q, "type"), *crit = jv_get(q, "criteria");
        const char *type = str_is(qt, "noul") ? "noul" : str_is(qt, "choice") ? "choice" : "score";
        jv *opts = NULL;
        if (dec_options(a, type, crit, 1, 1, 0, qn->u.s.s, &opts, why, why_len) != 0) return 400;
        total += (int)opts->u.l.n;
        jv *o = jv_map(a);
        jv_set(a, o, "id", jv_str(a, qn->u.s.s, qn->u.s.n));
        jv_set(a, o, "type", jv_str(a, type, strlen(type)));
        const jv *ins = jv_get(q, "instructions");
        jv_set(a, o, "instructions", ins ? jv_copy(a, ins) : jv_none());
        jv_set(a, o, "options", opts);
        jv_push(a, qs, o);
    }
    jv *inp = jv_map(a);
    jv_set(a, inp, "state", jv_copy(a, state));
    jv_set(a, inp, "questions", qs);
    inp = d1o_replace(a, jv_sorted(a, inp, 0), "<<clef:", "<<clef ", 0);
    jv *ims = jv_list(a);
    if (n_items) inp = d1o_replace(a, inp, MEDIA_MARKER, " ", 0);
    for (int i = 0; i < n_items; i++) jv_push(a, ims, jv_str(a, MEDIA_MARKER, strlen(MEDIA_MARKER)));
    jv_set(a, inp, "images", ims);
    jv_set(a, inp, "sep", jv_str(a, CLEF_SEP, strlen(CLEF_SEP)));
    jv_set(a, inp, "mark_question", jv_str(a, CLEF_Q, strlen(CLEF_Q)));
    jv_set(a, inp, "mark_option", jv_str(a, CLEF_O, strlen(CLEF_O)));
    char *prompt = NULL;
    size_t plen = 0;
    if (jinja_render(a, tmpl, strlen(tmpl), inp, &prompt, &plen, why, why_len) != 0) return 400;
    int cap = 1024, n = 0, i_q = 0, n_opt = 0;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap), *ord = malloc(sizeof(int32_t) * (size_t)cap);
    const size_t sl = strlen(CLEF_SEP);
    const char *p = prompt, *end = prompt + plen;
    prompt_t dp = {0};
    if (n_items) {
        buf_t head = {0};
        int found = 0;
        while (p <= end && !found) {
            const char *nx = memmem(p, (size_t)(end - p), CLEF_SEP, sl), *pe = nx ? nx : end;
            b_add(&head, p, (size_t)(pe - p));
            found = memmem(head.s ? head.s : "", head.n, MEDIA_MARKER, strlen(MEDIA_MARKER)) != NULL;
            p = nx ? nx + sl : end + 1;
        }
        if (!found || memmem(head.s, head.n, "<<clef:", 7)) { free(head.s), free(ids), free(ord); snprintf(why, why_len, "unexpected layout of the decision prompt"); return 400; }
        const int nh = decision_tokens(S, m, head.s, head.n, items, n_items, &dp, why, why_len);
        free(head.s);
        if (nh <= 0) { prompt_media_free(&dp), free(ids), free(ord); return 400; }
        if (nh > cap) cap = nh * 2, ids = realloc(ids, sizeof(int32_t) * (size_t)cap), ord = realloc(ord, sizeof(int32_t) * (size_t)cap);
        memcpy(ids, dp.ids, sizeof(int32_t) * (size_t)nh);
        for (int i = 0; i < nh; i++) ord[i] = AG_CLEF_NONE;
        n = nh;
    }
    for (; p <= end;) {
        const char *nx = memmem(p, (size_t)(end - p), CLEF_SEP, sl), *pe = nx ? nx : end;
        size_t pl = (size_t)(pe - p);
        int order = AG_CLEF_NONE;
        if (pl >= strlen(CLEF_Q) && !memcmp(p, CLEF_Q, strlen(CLEF_Q))) {
            p += strlen(CLEF_Q), pl -= strlen(CLEF_Q);
            if (i_q >= (int)questions->u.m.n) { free(ids), free(ord); snprintf(why, why_len, "unexpected layout of the decision prompt"); return 400; }
            const jv *qt = jv_get(questions->u.m.v[i_q++], "type");
            order = str_is(qt, "noul") ? AG_CLEF_NOUL : str_is(qt, "choice") ? AG_CLEF_CHOICE : AG_CLEF_SCORE;
        } else if (pl >= strlen(CLEF_O) && !memcmp(p, CLEF_O, strlen(CLEF_O))) {
            p += strlen(CLEF_O), pl -= strlen(CLEF_O);
            order = AG_CLEF_OPTION, n_opt++;
        }
        const int k = pl ? ag_tokenize(m, p, pl, 1, NULL, 0, why, why_len) : 0;
        if (k < 0) { free(ids), free(ord); return 400; }
        if (order != AG_CLEF_NONE && k == 0) {
            free(ids), free(ord);
            snprintf(why, why_len, "the instructions and the options of a question must not be empty");
            return 400;
        }
        if (n + k > cap) cap = (n + k) * 2, ids = realloc(ids, sizeof(int32_t) * (size_t)cap), ord = realloc(ord, sizeof(int32_t) * (size_t)cap);
        if (k) ag_tokenize(m, p, pl, 1, ids + n, k, why, why_len);
        for (int i = 0; i < k; i++) ord[n + i] = order;
        n += k;
        if (!nx) break;
        p = nx + sl;
    }
    if (i_q != (int)questions->u.m.n || n_opt != total) {
        prompt_media_free(&dp), free(ids), free(ord);
        snprintf(why, why_len, "unexpected layout of the decision prompt");
        return 400;
    }
    const int n_ctx = ag_supervisor_place(S->sv)->n_ctx;
    if (n_ctx > 0 && n > n_ctx) {
        prompt_media_free(&dp), free(ids), free(ord);
        snprintf(why, why_len, "the decision's prompt is %d tokens, the model holds %d", n, n_ctx);
        return 400;
    }
    *scores = malloc(sizeof(float) * (size_t)(total > 0 ? total : 1));
    const int rc = ag_supervisor_joint(S->sv, ids, ord, n, dp.media, dp.n_media, *scores, total, n_scores, why, why_len);
    prompt_media_free(&dp), free(ids), free(ord);
    *n_tokens = n;
    if (rc != 0) return 500;
    if (*n_scores != total) { snprintf(why, why_len, "the decision head answered %d scores for %d options", *n_scores, total); return 500; }
    return 0;
}

static void systemone_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    char why[1536];
    jv *r = body_of(a, req);
    const jv *model = r ? jv_get(r, "model") : NULL;
    char nm[512] = "";
    if (!name_of(model, nm, sizeof(nm))) { send_error(res, 400, "the request names no \"model\"", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { jarena_free(a); return; }
    const jv *state = jv_get(r, "state"), *questions = jv_get(r, "questions");
    int d1 = 0, omni = 0, laya = 0, clef = 0;
    {
        const struct gguf_context *g = facts_of(S->e.file);
        char dk[160];
        snprintf(dk, sizeof(dk), "%s.decision.type", g_str(g, "general.architecture"));
        d1 = g && !strcmp(g_str(g, dk), "lfm2-d1");
        omni = g && !strcmp(g_str(g, dk), "lfm2-d1-omni");
        laya = g && !strcmp(g_str(g, dk), "laya");
        clef = g && !strcmp(g_str(g, dk), "clef");
    }
    if (!state || (state->t == J_NONE && !d1 && !omni)) {
        send_error(res, 400, "\"state\" must be provided", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (!questions || questions->t != J_MAP || !questions->u.m.n) {
        send_error(res, 400, "\"questions\" must be a non-empty object", "invalid_request_error");
        jarena_free(a);
        return;
    }
    const jv *urls[8];
    int n_urls = 0;
    for (int f = 0; f < 2; f++) {
        const jv *l = jv_get(r, f ? "images" : "files");
        if (!l || l->t == J_NONE) continue;
        if (l->t != J_LIST) { snprintf(why, sizeof(why), "\"%s\" must be an array", f ? "images" : "files"); send_error(res, 400, why, "invalid_request_error"); jarena_free(a); return; }
        for (size_t i = 0; i < l->u.l.n; i++) {
            const jv *u = l->u.l.a[i];
            if (!u || u->t != J_STR || u->u.s.n < 5 || strncmp(u->u.s.s, "data:", 5)) {
                send_error(res, 400, "media must be data URLs (data:image/..., data:audio/... or data:video/...;base64,...)", "invalid_request_error");
                jarena_free(a);
                return;
            }
            if (n_urls >= 8) { send_error(res, 400, "too many images, the maximum is 8", "invalid_request_error"); jarena_free(a); return; }
            urls[n_urls++] = u;
        }
    }
    if (S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs) {
        snprintf(why, sizeof(why), "\"%s\" is no decision model; %s", S->id, sound_door(S));
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    {
        const struct gguf_context *g = facts_of(S->e.file);
        char dk[160];
        snprintf(dk, sizeof(dk), "%s.decision.type", g_str(g, "general.architecture"));
        const char *dt = g_str(g, dk), *st = g_str(g, "tokenizer.chat_template.systemone");
        if (!g || (strcmp(dt, "pplx-decider") != 0 && strcmp(dt, "lfm2-d1") != 0 && strcmp(dt, "lfm2-d1-omni") != 0 && strcmp(dt, "laya") != 0 &&
                   strcmp(dt, "clef") != 0) || !*st) {
            snprintf(why, sizeof(why), "\"%s\" is not a decision model this engine answers (its decision type %s%s)", nm, *dt ? dt : "none",
                     *st ? "" : ", no System One prompt in its file");
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
    }
    if (enter(S, why, sizeof(why)) != 0) { send_error(res, 503, why, "server_error"); jarena_free(a); return; }
    const ag_model *m = ag_supervisor_model(S->sv);
    char key[160];
    snprintf(key, sizeof(key), "%s.decision.type", ag_model_family(m));
    const char *dtype = ag_model_meta_str(m, key), *tmpl = ag_model_meta_str(m, "tokenizer.chat_template.systemone");
    int st = 0;
    if (!dtype || (strcmp(dtype, "pplx-decider") != 0 && strcmp(dtype, "lfm2-d1") != 0 && strcmp(dtype, "lfm2-d1-omni") != 0 && strcmp(dtype, "laya") != 0 &&
                   strcmp(dtype, "clef") != 0) || !tmpl) {
        snprintf(why, sizeof(why), "\"%s\" is not a decision model this engine answers (its decision type %s%s)", nm, dtype ? dtype : "none",
                 tmpl ? "" : ", no System One prompt in its file");
        st = 400;
    }
    int32_t lab[256];
    char labt[256][3];
    const int n_lab = st ? 0 : d1 || omni || laya || clef ? 255 : dec_labels(m, lab, labt, 255);
    media_item_t *items = n_urls ? calloc((size_t)n_urls, sizeof(media_item_t)) : NULL;
    int n_items = 0;
    if (!st && n_urls && !S->sees && !omni) {
        snprintf(why, sizeof(why), "This server does not support image input for decisions: \"%s\" has no picture part here", nm);
        st = 501;
    }
    int is_audio = 0;
    for (int i = 0; i < n_urls && !st; i++) {
        size_t nb = 0;
        unsigned char *bytes = picture_bytes(urls[i]->u.s.s, urls[i]->u.s.n, &nb, why, sizeof(why));
        if (bytes && omni && ag_sound_is_audio(bytes, nb)) {
            float *pcm = NULL;
            int ns = 0;
            items[i].sound = 1, is_audio = 1;
            if (!S->listens) snprintf(why, sizeof(why), "This server does not support audio input for decisions: \"%s\" has no sound part here", nm), st = 501;
            else if (ag_sound_read(bytes, nb, S->af.sample_rate, &pcm, &ns, why, sizeof(why)) != 0 ||
                     ag_sound_pieces(&S->af, pcm, ns, &items[i].pieces, &items[i].n_pieces, why, sizeof(why)) != 0) st = 400;
            else n_items++;
            free(pcm);
        } else if (bytes && omni && !S->sees) {
            snprintf(why, sizeof(why), "This server does not support image input for decisions: \"%s\" has no picture part here", nm), st = 501;
        } else if (!bytes || ag_picture_read(&S->vf, bytes, nb, &items[i].pic, why, sizeof(why)) != 0) st = 400;
        else n_items++;
        free(bytes);
    }
    if (!st && is_audio && n_urls > 1) snprintf(why, sizeof(why), "a request has images or one audio clip, not both"), st = 400;
    for (size_t qi = 0; qi < questions->u.m.n && !st; qi++) {
        const char *qname = questions->u.m.k[qi]->u.s.s;
        const jv *q = questions->u.m.v[qi];
        if (!q || q->t != J_MAP) { snprintf(why, sizeof(why), "questions.%s: must be an object", qname); st = 400; break; }
        const jv *ins = jv_get(q, "instructions"), *qt = jv_get(q, "type"), *crit = jv_get(q, "criteria");
        if (!ins || ins->t == J_NONE) { snprintf(why, sizeof(why), "questions.%s: \"instructions\" must be provided", qname); st = 400; break; }
        size_t n_opt = 0;
        if (str_is(qt, "choice")) {
            if (!crit || crit->t != J_MAP || !crit->u.m.n) { snprintf(why, sizeof(why), "questions.%s: \"criteria\" must be a non-empty object", qname); st = 400; break; }
            n_opt = crit->u.m.n;
        } else if (str_is(qt, "score")) {
            if (!crit || crit->t != J_LIST || crit->u.l.n < 2 || crit->u.l.n > 10) {
                snprintf(why, sizeof(why), "questions.%s: \"criteria\" must be an array of 2 to 10 levels", qname);
                st = 400;
                break;
            }
            n_opt = crit->u.l.n;
        } else if (str_is(qt, "noul")) {
            if (crit && crit->t != J_NONE && crit->t != J_MAP) { snprintf(why, sizeof(why), "questions.%s: \"criteria\" must be an object", qname); st = 400; break; }
            n_opt = 2;
        } else {
            snprintf(why, sizeof(why), "questions.%s: \"type\" must be one of: choice, score, noul", qname);
            st = 400;
            break;
        }
        if (n_opt > (size_t)n_lab) {
            snprintf(why, sizeof(why), "questions.%s: too many options (%zu), this model supports at most %d", qname, n_opt, n_lab);
            st = 400;
            break;
        }
    }
    jv *answers = jv_map(a);
    long long input_tokens = 0;
    float *jsc = NULL;
    int jn = 0, jtok = 0, joff = 0;
    if (!st && clef) st = clef_joint(S, a, m, tmpl, state, questions, items, n_items, &jsc, &jn, &jtok, why, sizeof(why));
    for (size_t qi = 0; qi < questions->u.m.n && !st; qi++) {
        const jv *qn = questions->u.m.k[qi], *q = questions->u.m.v[qi];
        const char *qname = qn->u.s.s;
        const jv *qt = q && q->t == J_MAP ? jv_get(q, "type") : NULL;
        const jv *crit = q && q->t == J_MAP ? jv_get(q, "criteria") : NULL;
        const char *type = str_is(qt, "noul") ? "noul" : str_is(qt, "choice") ? "choice" : str_is(qt, "score") ? "score" : NULL;
        if (!type) { snprintf(why, sizeof(why), "questions.%s: \"type\" must be one of: choice, score, noul", qname); st = 400; break; }
        jv *opts = NULL;
        if (dec_options(a, type, crit, d1 || clef, clef, omni, qname, &opts, why, sizeof(why)) != 0) { st = 400; break; }
        const int n = (int)opts->u.l.n;
        if (n > n_lab) { snprintf(why, sizeof(why), "questions.%s: %d options, this model takes %d at the most", qname, n, n_lab); st = 400; break; }
        int32_t cand[1024];
        int grp[256], n_cand = 0;
        float sc[1024], lg[256];
        int nt = 0;
        if (clef) {
            for (int i = 0; i < n; i++) lg[i] = jsc[joff + i];
            joff += n;
            nt = qi == 0 ? jtok : 0;
        } else if (omni) {
            jv *inp = jv_map(a);
            jv_set(a, inp, "id", jv_str(a, qname, qn->u.s.n));
            jv_set(a, inp, "type", jv_str(a, type, strlen(type)));
            const jv *qins = jv_get(q, "instructions");
            jv_set(a, inp, "instructions", qins ? jv_copy(a, qins) : jv_none());
            jv_set(a, inp, "state", jv_copy(a, state));
            jv_set(a, inp, "options", jv_copy(a, opts));
            inp = d1o_replace(a, d1o_escape(a, inp, 0), "<<d1omni:", "<<d1omni ", 0);
            jv_set(a, inp, "audio", jv_bool(is_audio));
            jv_set(a, inp, "sep", jv_str(a, D1O_SEP, strlen(D1O_SEP)));
            jv_set(a, inp, "mark_state", jv_str(a, D1O_STATE, strlen(D1O_STATE)));
            jv_set(a, inp, "mark_question", jv_str(a, D1O_QUESTION, strlen(D1O_QUESTION)));
            jv_set(a, inp, "mark_option", jv_str(a, D1O_OPTION, strlen(D1O_OPTION)));
            if (n_items) inp = d1o_replace(a, inp, MEDIA_MARKER, " ", 0);
            jv *ims = jv_list(a);
            for (int i = 0; i < n_items; i++) jv_push(a, ims, jv_str(a, MEDIA_MARKER, strlen(MEDIA_MARKER)));
            jv_set(a, inp, "images", ims);
            char *prompt = NULL;
            size_t plen = 0;
            if (jinja_render(a, tmpl, strlen(tmpl), inp, &prompt, &plen, why, sizeof(why)) != 0) { st = 400; break; }
            ag_media md[256];
            int nmd = 0, n_media = 0;
            for (int i = 0; i < n_items && nmd < 240; i++) {
                if (items[i].sound) {
                    for (int k = 0; k < items[i].n_pieces && nmd < 240; k++) {
                        const int T = ag_audio_tokens(&S->af, items[i].pieces[k].n);
                        md[nmd++] = (ag_media){n_media, T, T, 0, NULL, &items[i].pieces[k]}, n_media += T;
                    }
                    continue;
                }
                for (int k = 0; k < items[i].pic.n_subs && nmd < 240; k++) {
                    ag_picture *sp = &items[i].pic.subs[k];
                    const int T = ag_picture_tokens(sp);
                    md[nmd++] = (ag_media){n_media, T, ag_picture_positions(sp), sp->nx, sp, NULL}, n_media += T;
                }
                const int T = ag_picture_tokens(&items[i].pic);
                md[nmd++] = (ag_media){n_media, T, ag_picture_positions(&items[i].pic), items[i].pic.nx, &items[i].pic, NULL}, n_media += T;
            }
            int32_t *ids = NULL, marks[256];
            int n_ids = 0;
            if (d1o_tokens(m, prompt, plen, n_items, is_audio, n_media, n, &ids, &n_ids, marks, why, sizeof(why)) != 0) { st = 400; break; }
            const int column = !strcmp(type, "choice") ? 0 : !strcmp(type, "score") ? 1 : 2;
            const int drc = ag_supervisor_decide(S->sv, ids, n_ids, md, nmd, marks, n, column, sc, why, sizeof(why));
            free(ids);
            if (drc != 0) { st = 500; break; }
            for (int i = 0; i < n; i++) lg[i] = sc[i];
            nt = n_media + n_ids;
        } else if (laya) {
            jv *inp = jv_map(a);
            jv_set(a, inp, "id", jv_str(a, qname, qn->u.s.n));
            jv_set(a, inp, "type", jv_str(a, type, strlen(type)));
            const jv *qins = jv_get(q, "instructions");
            jv_set(a, inp, "instructions", qins ? jv_copy(a, qins) : jv_none());
            jv_set(a, inp, "state", jv_copy(a, state));
            jv_set(a, inp, "options", jv_copy(a, opts));
            char mtext[64] = "";
            double mid = -1;
            if (ag_model_meta_number(m, "tokenizer.ggml.mask_token_id", &mid) == 0 && mid >= 0) {
                const int pl = ag_token_piece(m, (int32_t)mid, 1, mtext, sizeof(mtext) - 1);
                mtext[pl > 0 && pl < (int)sizeof(mtext) ? pl : 0] = 0;
            }
            if (*mtext) inp = d1o_replace(a, inp, mtext, " ", 0);
            jv_set(a, inp, "images", jv_list(a));
            char *prompt = NULL;
            size_t plen = 0;
            if (jinja_render(a, tmpl, strlen(tmpl), inp, &prompt, &plen, why, sizeof(why)) != 0) { st = 400; break; }
            int32_t *ids = NULL, marks[256];
            int n_ids = 0;
            if (laya_tokens(m, prompt, plen, n, &ids, &n_ids, marks, why, sizeof(why)) != 0) { st = 400; break; }
            const int n_ctx = ag_supervisor_place(S->sv)->n_ctx;
            if (n_ctx > 0 && n_ids > n_ctx) {
                snprintf(why, sizeof(why), "questions.%s: its prompt is %d tokens, the model holds %d", qname, n_ids, n_ctx);
                free(ids);
                st = 400;
                break;
            }
            const int column = !strcmp(type, "choice") ? 0 : !strcmp(type, "score") ? 1 : 2;
            const int drc = ag_supervisor_decide(S->sv, ids, n_ids, NULL, 0, marks, n, column, sc, why, sizeof(why));
            free(ids);
            if (drc != 0) { st = 500; break; }
            for (int i = 0; i < n; i++) lg[i] = sc[i];
            nt = n_ids;
        } else {
        if (d1) {
            char lt[256][64];
            if (d1_labels(m, type, opts, lt, cand, &n_cand, grp, why, sizeof(why)) != 0) { st = 400; break; }
            for (int i = 0; i < n; i++) jv_set(a, opts->u.l.a[i], "label", jv_str(a, lt[i], strlen(lt[i])));
        } else {
            for (int i = 0; i < n; i++) jv_set(a, opts->u.l.a[i], "label", jv_str(a, labt[i], strlen(labt[i]))), cand[i] = lab[i], grp[i] = 1;
            n_cand = n;
        }
        jv *ctx = jv_map(a);
        jv_set(a, ctx, "state", jv_copy(a, state));
        const jv *ins = jv_get(q, "instructions");
        jv_set(a, ctx, "instructions", ins ? jv_copy(a, ins) : jv_none());
        jv_set(a, ctx, "id", jv_str(a, qname, qn->u.s.n));
        jv_set(a, ctx, "type", jv_str(a, type, strlen(type)));
        jv_set(a, ctx, "options", opts);
        {
            jv *ims = jv_list(a);
            for (int i = 0; i < n_items; i++) jv_push(a, ims, jv_str(a, MEDIA_MARKER, strlen(MEDIA_MARKER)));
            jv_set(a, ctx, "images", ims);
        }
        char *prompt = NULL;
        size_t plen = 0;
        if (jinja_render(a, tmpl, strlen(tmpl), ctx, &prompt, &plen, why, sizeof(why)) != 0) { st = 400; break; }
        prompt_t dp = {0};
        nt = decision_tokens(S, m, prompt, plen, items, n_items, &dp, why, sizeof(why));
        const int n_ctx = ag_supervisor_place(S->sv)->n_ctx;
        if (nt <= 0) { prompt_media_free(&dp); st = 400; break; }
        if (n_ctx > 0 && nt >= n_ctx) {
            snprintf(why, sizeof(why), "questions.%s: its prompt is %d tokens, the model holds %d", qname, nt, n_ctx);
            prompt_media_free(&dp);
            st = 400;
            break;
        }
        const int src = ag_supervisor_score_media(S->sv, dp.ids, nt, dp.media, dp.n_media, cand, n_cand, sc, why, sizeof(why));
        prompt_media_free(&dp);
        if (src != 0) { st = 500; break; }
        for (int i = 0, c = 0; i < n; c += grp[i], i++) {
            lg[i] = sc[c];
            for (int j = 1; j < grp[i]; j++) lg[i] = sc[c + j] > lg[i] ? sc[c + j] : lg[i];
        }
        }
        input_tokens += nt;
        double temp = dec_temperature(m, type, n);
        if (omni && n_items) {
            char tk[160];
            double ti = 1.0;
            snprintf(tk, sizeof(tk), "%s.decision.temperature.image", ag_model_family(m));
            temp = ag_model_meta_number(m, tk, &ti) == 0 ? ti : 1.0;
        }
        double p[256], mx = lg[0], sum = 0;
        for (int i = 1; i < n; i++) if (lg[i] > mx) mx = lg[i];
        for (int i = 0; i < n; i++) sum += (p[i] = exp((lg[i] - mx) / temp));
        int best = 0;
        for (int i = 0; i < n; i++) { p[i] /= sum; if (p[i] > p[best]) best = i; }
        jv *ans = jv_map(a);
        jv_set(a, ans, "type", jv_str(a, type, strlen(type)));
        if (!strcmp(type, "noul")) {
            jv_set(a, ans, "noul", jv_float(a, p[d1 || clef ? 0 : 1]));
        } else {
            jv *probs = jv_map(a);
            for (int i = 0; i < n; i++) {
                const jv *k = jv_get(opts->u.l.a[i], "key");
                char kb[512];
                snprintf(kb, sizeof(kb), "%.*s", (int)k->u.s.n, k->u.s.s);
                jv_set(a, probs, kb, jv_float(a, p[i]));
            }
            double conf = 1.0;
            if (!strcmp(type, "choice")) {
                const jv *k = jv_get(opts->u.l.a[best], "key");
                jv_set(a, ans, "choice", jv_copy(a, k));
                jv_set(a, ans, "probabilities", probs);
                if (n >= 2) { const double u = 1.0 / n; conf = (p[best] - u) / (1.0 - u); if (conf < 0) conf = 0; }
            } else {
                double score = 0, dist = 0, dist_u = 0;
                jv *legend = jv_map(a);
                for (int i = 0; i < n; i++) {
                    score += i * p[i];
                    const jv *k = jv_get(opts->u.l.a[i], "key");
                    char kb[512];
                    snprintf(kb, sizeof(kb), "%.*s", (int)k->u.s.n, k->u.s.s);
                    jv_set(a, legend, kb, jv_copy(a, jv_get(opts->u.l.a[i], "description")));
                    dist += p[i] * fabs((double)i - best);
                    dist_u += fabs((double)i - (n - 1) / 2.0) / n;
                }
                if (n >= 2) { conf = 1.0 - dist / dist_u; if (conf < 0) conf = 0; }
                jv_set(a, ans, "score", jv_float(a, score));
                jv_set(a, ans, "legend", legend);
                jv_set(a, ans, "probabilities", probs);
            }
            jv_set(a, ans, "confidence", jv_float(a, conf));
        }
        char qb[512];
        snprintf(qb, sizeof(qb), "%.*s", (int)qn->u.s.n, qn->u.s.s);
        jv_set(a, answers, qb, ans);
    }
    leave(S);
    free(jsc);
    media_items_free(items, n_items);
    if (st) { send_error(res, st, why, st == 400 ? "invalid_request_error" : st == 501 ? "not_supported_error" : "server_error"); jarena_free(a); return; }
    jv *o = jv_map(a), *usage = jv_map(a);
    jv_set(a, o, "model", jv_str(a, nm, strlen(nm)));
    jv_set(a, o, "answers", answers);
    jv_set(a, usage, "input_tokens", jv_int(a, input_tokens));
    jv_set(a, usage, "output_tokens", jv_int(a, 0));
    jv_set(a, o, "usage", usage);
    send_json(res, 200, a, o);
    jarena_free(a);
}

static int embed_content(srv_t *S, const jv *entry, int truncate, float *out, int max, int *dim, int *n_tokens, char *why, size_t why_len) {
    const ag_model *m = ag_supervisor_model(S->sv);
    if (!m->embedding) { snprintf(why, why_len, "this model does not support embeddings"); return 400; }
    const jv *c = jv_get(entry, "content");
    if (!c || c->t != J_LIST) { snprintf(why, why_len, "\"content\" must be an array"); return 400; }
    buf_t text = {0};
    media_item_t *items = NULL;
    int n_items = 0, cap = 0, st = 0;
    for (size_t k = 0; k < c->u.l.n && !st; k++) {
        const jv *part = c->u.l.a[k], *type = jv_get(part, "type");
        const int is_pic = str_is(type, "image_url"), is_snd = str_is(type, "input_audio");
        if (is_pic || is_snd) {
            if ((is_pic && !S->sees) || (is_snd && !S->listens)) {
                snprintf(why, why_len, "%s input is not supported - hint: if this is unexpected, you may need to provide the mmproj", is_pic ? "image" : "audio");
                st = 400;
                break;
            }
            media_item_t it;
            if (media_part_read(S, part, is_pic, &it, why, why_len) != 0) { st = 400; break; }
            if (n_items == cap) items = realloc(items, sizeof(media_item_t) * (size_t)(cap = cap ? cap * 2 : 4));
            items[n_items++] = it;
            b_add(&text, MEDIA_MARKER, strlen(MEDIA_MARKER));
        } else if (str_is(type, "input_video") || str_is(type, "video_url")) {
            snprintf(why, why_len, "video input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            st = 400;
        } else if (str_is(type, "text")) {
            const jv *t = jv_get(part, "text");
            if (is_str(t)) b_add(&text, t->u.s.s, t->u.s.n);
        } else if (!str_is(type, "tool_reference")) {
            snprintf(why, why_len, "unsupported content[].type");
            st = 400;
        }
    }
    if (!st && !n_items) st = embed_one(S, text.s ? text.s : "", text.n, truncate, out, max, dim, n_tokens, why, why_len);
    else if (!st) {
        prompt_t dp = {0};
        const int nt = decision_tokens(S, m, text.s, text.n, items, n_items, &dp, why, why_len);
        const int32_t eos = ag_token_eos_added(m);
        int n = nt;
        if (nt > 0 && eos >= 0 && (dp.ids = realloc(dp.ids, sizeof(int32_t) * (size_t)(nt + 1)))) dp.ids[n++] = eos;
        const int ctx = ag_supervisor_place(S->sv)->n_ctx;
        if (nt <= 0 || !dp.ids) st = 400;
        else if (ctx > 0 && n > ctx) snprintf(why, why_len, "the input is %d tokens, past the model's %d", n, ctx), st = 400;
        else if (ag_supervisor_embed_media(S->sv, dp.ids, n, dp.media, dp.n_media, out, max, dim, why, why_len) != 0) st = 500;
        else *n_tokens = n;
        prompt_media_free(&dp);
    }
    media_items_free(items, n_items);
    free(text.s);
    return st;
}

static void embed_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    char why[1024];
    jv *r = body_of(a, req);
    const jv *model = r ? jv_get(r, "model") : NULL;
    char nm[512] = "";
    if (!name_of(model, nm, sizeof(nm))) {
        send_error(res, 400, "the request names no \"model\"", "invalid_request_error");
        jarena_free(a);
        return;
    }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        model_not_found(res, nm);
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { jarena_free(a); return; }
    if (S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs) {
        snprintf(why, sizeof(why), "\"%s\" does not support embeddings; %s", S->id, sound_door(S));
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    {
        const struct gguf_context *g = facts_of(S->e.file);
        const int64_t ak = g ? gguf_find_key(g, "general.architecture") : -1;
        if (ak >= 0 && !ag_embedding_arch(g, gguf_get_val_str(g, ak))) {
            send_error(res, 501, "This server does not support embeddings. Start it with `--embeddings`", "not_supported_error");
            jarena_free(a);
            return;
        }
    }
    const jv *ins = embed_inputs(a, r, "input");
    if (!ins) {
        send_error(res, 400, "\"input\" must be a string, an entry {\"content\": [...]} or a list of them", "invalid_request_error");
        jarena_free(a);
        return;
    }
    const jv *tv = jv_get(r, "truncate");
    const int truncate = !(tv && tv->t == J_BOOL && !tv->u.b);
    if (enter(S, why, sizeof(why)) != 0) {
        send_error(res, 503, why, "server_error");
        jarena_free(a);
        return;
    }
    jv *data = jv_list(a);
    int total = 0, st = 0;
    float *v = malloc(sizeof(float) * 65536);
    for (size_t i = 0; i < ins->u.l.n && !st; i++) {
        int dim = 0, nt = 0;
        st = is_content_entry(ins->u.l.a[i]) ? embed_content(S, ins->u.l.a[i], truncate, v, 65536, &dim, &nt, why, sizeof(why))
                                             : embed_one(S, ins->u.l.a[i]->u.s.s, ins->u.l.a[i]->u.s.n, truncate, v, 65536, &dim, &nt, why, sizeof(why));
        if (st) break;
        total += nt;
        jv *row = jv_list(a), *d = jv_map(a);
        for (int k = 0; k < dim; k++) jv_push(a, row, jv_float(a, v[k]));
        jv_set(a, d, "object", jv_str(a, "embedding", 9));
        jv_set(a, d, "index", jv_int(a, (long long)i));
        jv_set(a, d, "embedding", row);
        jv_push(a, data, d);
    }
    free(v);
    leave(S);
    if (st) {
        send_error(res, st, why, st == 400 ? "invalid_request_error" : "server_error");
        jarena_free(a);
        return;
    }
    jv *o = jv_map(a), *usage = jv_map(a);
    jv_set(a, usage, "prompt_tokens", jv_int(a, total));
    jv_set(a, usage, "total_tokens", jv_int(a, total));
    jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
    jv_set(a, o, "object", jv_str(a, "list", 4));
    jv_set(a, o, "usage", usage);
    jv_set(a, o, "data", data);
    send_json(res, 200, a, o);
    jarena_free(a);
}

typedef struct { const char *v; size_t n; char name[64], filename[256]; } part_t;

static int form_parts(const ag_http_req *req, part_t *parts, int max) {
    size_t tl = 0;
    const char *ct = ag_http_header(req, "Content-Type", &tl);
    if (!ct) return -1;
    char type[512];
    snprintf(type, sizeof(type), "%.*s", (int)(tl < sizeof(type) - 1 ? tl : sizeof(type) - 1), ct);
    const char *b = strstr(type, "boundary=");
    if (strncasecmp(type, "multipart/form-data", 19) || !b) return -1;
    char bound[256];
    b += 9;
    if (*b == '"') { const char *e = strchr(b + 1, '"'); if (!e) return -1; snprintf(bound, sizeof(bound), "--%.*s", (int)(e - b - 1), b + 1); }
    else { size_t k = strcspn(b, "; \t"); snprintf(bound, sizeof(bound), "--%.*s", (int)k, b); }
    const size_t bl = strlen(bound);
    const char *p = req->body, *end = req->body + req->body_len;
    const char *at = memmem(p, (size_t)(end - p), bound, bl);
    int n = 0;
    while (at && n < max) {
        const char *h = at + bl;
        if (end - h >= 2 && h[0] == '-' && h[1] == '-') break;
        if (end - h >= 2 && h[0] == '\r' && h[1] == '\n') h += 2;
        const char *body = memmem(h, (size_t)(end - h), "\r\n\r\n", 4);
        if (!body) return -1;
        part_t *pt = &parts[n];
        memset(pt, 0, sizeof(*pt));
        for (const char *ln = h; ln < body;) {
            const char *le = memmem(ln, (size_t)(body - ln), "\r\n", 2);
            if (!le) le = body;
            if ((size_t)(le - ln) > 20 && !strncasecmp(ln, "Content-Disposition:", 20)) {
                char d[1024];
                snprintf(d, sizeof(d), "%.*s", (int)(le - ln < (long)sizeof(d) - 1 ? le - ln : (long)sizeof(d) - 1), ln);
                for (int f = 0; f < 2; f++) {
                    const char *key = f ? "filename=\"" : " name=\"";
                    const char *k = strstr(d, key);
                    if (!f && !k) k = strstr(d, ";name=\"");
                    if (!k) continue;
                    k = strchr(k, '"') + 1;
                    const char *q = strchr(k, '"');
                    if (!q) continue;
                    if (f) snprintf(pt->filename, sizeof(pt->filename), "%.*s", (int)(q - k), k);
                    else snprintf(pt->name, sizeof(pt->name), "%.*s", (int)(q - k), k);
                }
            }
            ln = le + 2;
        }
        body += 4;
        const char *next = memmem(body, (size_t)(end - body), bound, bl);
        if (!next) return -1;
        const char *v_end = next;
        if (v_end - body >= 2 && v_end[-2] == '\r' && v_end[-1] == '\n') v_end -= 2;
        pt->v = body, pt->n = (size_t)(v_end - body);
        n++;
        at = next;
    }
    return n;
}

static const part_t *part_named(const part_t *parts, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (!strcmp(parts[i].name, name)) return &parts[i];
    return NULL;
}

static void part_text(const part_t *p, char *out, size_t n) {
    snprintf(out, n, "%.*s", p ? (int)(p->n < n - 1 ? p->n : n - 1) : 0, p ? p->v : "");
    for (size_t k = strlen(out); k > 0 && isspace((unsigned char)out[k - 1]); k--) out[k - 1] = 0;
}

static void time_stamp(char *out, size_t n, int64_t cs, int comma) {
    const int64_t ms = cs * 10;
    snprintf(out, n, "%02d:%02d:%02d%c%03d", (int)(ms / 3600000), (int)(ms / 60000 % 60), (int)(ms / 1000 % 60), comma ? ',' : '.', (int)(ms % 1000));
}

static void talk_say(srv_t *S, const char *text, const char *voice, const char *language, uint64_t seed, double speed, const char *fmt, ag_http_res *res) {
    char why[1024];
    if (speed != 1.0) {
        snprintf(why, sizeof(why), "\"%s\" speaks at its own pace: speed is 1.0 for it", S->id);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (voice[0] && strcasecmp(voice, "female") && strcasecmp(voice, "male")) {
        snprintf(why, sizeof(why), "no voice called \"%s\": \"%s\" speaks with \"female\" or \"male\"", voice, S->id);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (enter(S, why, sizeof(why)) != 0) { send_error(res, 503, why, "server_error"); return; }
    const ag_model *m = ag_supervisor_model(S->sv);
    const char *tmpl = ag_model_meta_str(m, "tokenizer.chat_template.tts");
    if (!tmpl) {
        leave(S);
        snprintf(why, sizeof(why), "\"%s\" has no speech template in its file (tokenizer.chat_template.tts)", S->id);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    jarena *a = jarena_new();
    jv *ctx = jv_map(a), *msgs = jv_list(a), *msg = jv_map(a);
    jv_set(a, msg, "role", jv_str(a, "user", 4));
    jv_set(a, msg, "content", jv_str(a, text, strlen(text)));
    jv_push(a, msgs, msg);
    jv_set(a, ctx, "messages", msgs);
    if (*language) jv_set(a, ctx, "language", jv_str(a, language, strlen(language)));
    if (*voice) jv_set(a, ctx, "voice", jv_str(a, voice, strlen(voice)));
    double bid = -1;
    char bos[64] = "";
    if (ag_model_meta_number(m, "tokenizer.ggml.bos_token_id", &bid) == 0 && bid >= 0) {
        const int k = ag_token_piece(m, (int32_t)bid, 1, bos, sizeof(bos) - 1);
        bos[k > 0 && k < (int)sizeof(bos) ? k : 0] = 0;
    }
    jv_set(a, ctx, "bos_token", jv_str(a, bos, strlen(bos)));
    jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
    char *prompt = NULL;
    size_t plen = 0;
    int rc = jinja_render(a, tmpl, strlen(tmpl), ctx, &prompt, &plen, why, sizeof(why));
    const int n = rc == 0 ? ag_tokenize(m, prompt, plen, 1, NULL, 0, why, sizeof(why)) : -1;
    int32_t *ids = n > 0 ? malloc(sizeof(int32_t) * (size_t)n) : NULL;
    if (n <= 0 || !ids || ag_tokenize(m, prompt, plen, 1, ids, n, why, sizeof(why)) != n) {
        leave(S);
        jarena_free(a), free(ids);
        send_error(res, 400, rc ? why : "the words to say made no prompt", "invalid_request_error");
        return;
    }
    if (getenv("AG_SAY_PROMPT")) fprintf(stderr, "prompt (%zu bytes): [[%.*s]]\n", plen, (int)plen, prompt);
    jarena_free(a);
    uint32_t sd = (uint32_t)seed;
    if (!seed && getrandom(&sd, sizeof(sd), 0) != (ssize_t)sizeof(sd)) sd = (uint32_t)now_ns();
    const ag_talk_ask ask = {getenv("AG_TALK_TEMP") ? (float)atof(getenv("AG_TALK_TEMP")) : -1.0f, sd, 0};
    ag_spoken out;
    rc = ag_supervisor_talk(S->sv, ids, n, &ask, &out, why, sizeof(why));
    leave(S);
    free(ids);
    if (rc != 0) { send_error(res, 500, why, "server_error"); return; }
    unsigned char *bytes = NULL;
    size_t bn = 0;
    const char *ctype = "audio/mpeg";
    const int wrc = ag_sound_write(out.pcm, out.n, out.rate, fmt, &bytes, &bn, &ctype, why, sizeof(why));
    ag_spoken_free(&out);
    if (wrc != 0) { send_error(res, 500, why, "server_error"); return; }
    ag_http_send(res, 200, ctype, (const char *)bytes, bn);
    free(bytes);
}

static void speech_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[1024], fmt[32] = "", voice[64] = "", language[64] = "";
    if (!r) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
    const jv *input = jv_get(r, "input"), *vo = jv_get(r, "voice"), *rf = jv_get(r, "response_format"), *sp = jv_get(r, "speed");
    const jv *lg = jv_get(r, "language"), *sd = jv_get(r, "seed");
    if (lg && lg->t != J_NONE && (!is_str(lg) || lg->u.s.n >= sizeof(language))) {
        send_error(res, 400, "language is a language's name or code (\"English\", \"en\")", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (is_str(lg)) memcpy(language, lg->u.s.s, lg->u.s.n), language[lg->u.s.n] = 0;
    long long seed = 0;
    if (sd && sd->t != J_NONE) {
        if (sd->t != J_INT) { send_error(res, 400, "seed is a whole number", "invalid_request_error"); jarena_free(a); return; }
        seed = sd->u.i > 0 ? sd->u.i : 0;
    }
    name_of(jv_get(r, "model"), nm, sizeof(nm));
    if (!is_str(input) || !input->u.s.n) { send_error(res, 400, "input is the words to say, a string that is not empty", "invalid_request_error"); jarena_free(a); return; }
    if (vo && !is_str(vo)) { send_error(res, 400, "voice is a voice's name", "invalid_request_error"); jarena_free(a); return; }
    if (is_str(vo) && vo->u.s.n >= sizeof(voice)) { send_error(res, 400, "voice is not a voice's name", "invalid_request_error"); jarena_free(a); return; }
    if (is_str(vo)) memcpy(voice, vo->u.s.s, vo->u.s.n), voice[vo->u.s.n] = 0;
    if (rf && (!is_str(rf) || rf->u.s.n >= sizeof(fmt))) { send_error(res, 400, "response_format is mp3, opus, aac, flac, wav or pcm", "invalid_request_error"); jarena_free(a); return; }
    if (is_str(rf)) memcpy(fmt, rf->u.s.s, rf->u.s.n), fmt[rf->u.s.n] = 0;
    if (!fmt[0]) snprintf(fmt, sizeof(fmt), "mp3");
    if (strcmp(fmt, "mp3") && strcmp(fmt, "opus") && strcmp(fmt, "aac") && strcmp(fmt, "flac") && strcmp(fmt, "wav") && strcmp(fmt, "pcm")) {
        send_error(res, 400, "response_format is mp3, opus, aac, flac, wav or pcm", "invalid_request_error");
        jarena_free(a);
        return;
    }
    double speed = 1.0;
    if (sp && (!num_of(sp, &speed) || speed < 0.25 || speed > 4.0)) { send_error(res, 400, "speed is a number from 0.25 to 4.0", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { jarena_free(a); return; }
    if (S->talks && !S->speaks) {
        char *text = strndup(input->u.s.s, input->u.s.n);
        jarena_free(a);
        talk_say(S, text, voice, language, (uint64_t)seed, speed, fmt, res);
        free(text);
        return;
    }
    if (!S->speaks) {
        snprintf(why, sizeof(why), "\"%s\" does not speak; a speaking model (Kokoro, Qwen3 TTS, OmniVoice) says words%s%s%s", S->id, S->hears || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? " (" : "",
                 S->hears || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? sound_door(S) : "", S->hears || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? ")" : "");
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    char *text = strndup(input->u.s.s, input->u.s.n);
    jarena_free(a);
    ag_speak_ask ask = {0};
    snprintf(ask.voice, sizeof(ask.voice), "%s", voice);
    snprintf(ask.language, sizeof(ask.language), "%s", language);
    ask.speed = (float)speed, ask.seed = (uint64_t)seed;
    if (ag_speak_voice_ok(S->e.file, S->e.companions, voice, why, sizeof(why)) != 0 || ag_speak_language_ok(S->e.file, language, why, sizeof(why)) != 0) {
        free(text);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (enter(S, why, sizeof(why)) != 0) { free(text); send_error(res, 503, why, "server_error"); return; }
    ag_spoken out;
    const long long t0 = now_ns();
    int rc;
    job_t job;
    job_begin(&job, S, NULL);
    do rc = ag_supervisor_speak(S->sv, text, &ask, &out, why, sizeof(why));
    while (job_again(&job, rc, why, sizeof(why)));
    leave(S);
    free(text);
    if (rc != 0) {
        const int theirs = strstr(why, "no voice called") || strstr(why, "speaks ") || strstr(why, "nothing to say") || strstr(why, "too long for one saying") ||
                           strstr(why, "knows no language");
        send_error(res, theirs ? 400 : 500, why, theirs ? "invalid_request_error" : "server_error");
        return;
    }
    const long long t1 = now_ns();
    unsigned char *bytes = NULL;
    size_t bn = 0;
    const char *ctype = "audio/mpeg";
    const int wrc = ag_sound_write(out.pcm, out.n, out.rate, fmt, &bytes, &bn, &ctype, why, sizeof(why));
    if (getenv("AG_SPEAK_TIMES"))
        fprintf(stderr, "AG_SPEAK_TIMES server: %.2f s of speech, the worker's round %.1f ms, made %s %.1f ms\n", out.rate ? (double)out.n / out.rate : 0.0,
                (t1 - t0) / 1e6, fmt, (now_ns() - t1) / 1e6);
    ag_spoken_free(&out);
    if (wrc != 0) { send_error(res, 500, why, "server_error"); return; }
    ag_http_send(res, 200, ctype, (const char *)bytes, bn);
    free(bytes);
}

static int query_value(const char *q, const char *key, char *out, size_t n) {
    const size_t kl = strlen(key);
    for (const char *p = q; p && *p;) {
        const char *amp = strchr(p, '&'), *end = amp ? amp : p + strlen(p);
        if ((size_t)(end - p) > kl && !strncmp(p, key, kl) && p[kl] == '=') {
            size_t k = 0;
            for (const char *c = p + kl + 1; c < end && k + 1 < n; c++) {
                if (*c == '+') out[k++] = ' ';
                else if (*c == '%' && c + 2 < end && isxdigit((unsigned char)c[1]) && isxdigit((unsigned char)c[2])) {
                    char hx[3] = {c[1], c[2], 0};
                    out[k++] = (char)strtol(hx, NULL, 16), c += 2;
                } else out[k++] = *c;
            }
            out[k] = 0;
            return 1;
        }
        p = amp ? amp + 1 : NULL;
    }
    return 0;
}

static void path_part(const char *s, char *out, size_t n) {
    size_t k = 0;
    for (const char *c = s; *c && k + 1 < n; c++) {
        if (*c == '%' && isxdigit((unsigned char)c[1]) && isxdigit((unsigned char)c[2])) {
            char hx[3] = {c[1], c[2], 0};
            out[k++] = (char)strtol(hx, NULL, 16), c += 2;
        } else out[k++] = *c;
    }
    out[k] = 0;
}

static int listed(const char *list, const char *name) {
    const size_t nl = strlen(name);
    for (const char *p = list; p && *p;) {
        const char *c = strchr(p, ','), *e = c ? c : p + strlen(p);
        if ((size_t)(e - p) == nl && !strncmp(p, name, nl)) return 1;
        p = c ? c + 1 : NULL;
    }
    return 0;
}

static char *b64_encode(const unsigned char *b, size_t n, size_t *out_len);

static int recording_cut(const unsigned char *rec, size_t n, double until_s, int rate, unsigned char **out, size_t *out_len, char *why,
                         size_t why_len) {
    float *pcm = NULL;
    int ns = 0;
    const char *ct = NULL;
    if (ag_sound_read(rec, n, rate, &pcm, &ns, why, why_len) != 0) return -1;
    long long keep = (long long)(until_s * rate + 0.5);
    if (keep > ns) keep = ns;
    const int rc = keep > 0 ? ag_sound_write(pcm, (int)keep, rate, "wav", out, out_len, &ct, why, why_len) : -1;
    if (keep <= 0) snprintf(why, why_len, "the recording holds nothing before %.2f s", until_s);
    free(pcm);
    return rc;
}

static void voices_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    char nm[512] = "", why[1024], name[128] = "";
    const int post = !strcmp(req->method, "POST"), del = !strcmp(req->method, "DELETE");
    jarena *a = jarena_new();
    jv *r = NULL;
    if (post) {
        r = body_of(a, req);
        if (!r) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
        name_of(jv_get(r, "model"), nm, sizeof(nm));
    } else query_value(req->query, "model", nm, sizeof(nm));
    if (!nm[0]) { send_error(res, 400, "model names the speaking model whose voices these are", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (!S->speaks || !ag_speak_makes_voices(S->e.file)) {
        snprintf(why, sizeof(why), "\"%s\" makes no voices from recordings; OmniVoice does", S->id);
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    const int one = !post && !del && (!strncmp(req->path, "/v1/audio/voices/", 17) || !strncmp(req->path, "/audio/voices/", 14));
    if (one) {
        path_part(req->path + strlen(!strncmp(req->path, "/v1/", 4) ? "/v1/audio/voices/" : "/audio/voices/"), name, sizeof(name));
        char *file = NULL;
        size_t fn = 0;
        const int rc = ag_speak_voice_export(S->e.file, S->e.companions, name, &file, &fn, why, sizeof(why));
        if (rc == 1) { send_error(res, 404, "no registered voice with this name", "not_found_error"); jarena_free(a); return; }
        if (rc != 0) { send_error(res, 500, why, "server_error"); jarena_free(a); return; }
        const char *fam = ag_speak_family_of(S->e.file);
        jv *env = jv_map(a);
        jv_set(a, env, "kind", jv_str(a, "aigearbox-voice", 15));
        jv_set(a, env, "family", jv_str(a, fam ? fam : "", fam ? strlen(fam) : 0));
        jv_set(a, env, "model", jv_str(a, S->id, strlen(S->id)));
        jv_set(a, env, "name", jv_str(a, name, strlen(name)));
        char w[256];
        jv *inner = jv_from_json(a, file, fn, w, sizeof(w));
        free(file);
        if (!inner) { send_error(res, 500, "the voice's file could not be read", "server_error"); jarena_free(a); return; }
        jv_set(a, env, "voice", inner);
        size_t en = 0, bn = 0;
        char *ej = jv_dump(a, env, &en);
        char *b = b64_encode((const unsigned char *)ej, en, &bn);
        jv *o = jv_map(a);
        jv_set(a, o, "name", jv_str(a, name, strlen(name)));
        jv_set(a, o, "family", jv_str(a, fam ? fam : "", fam ? strlen(fam) : 0));
        jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
        jv_set(a, o, "voice_b64", jv_str(a, b ? b : "", b ? bn : 0));
        send_json(res, 200, a, o);
        free(b);
        jarena_free(a);
        return;
    }
    if (!post && !del) {
        char *made = ag_speak_voices_made(S->e.file, S->e.companions);
        jv *o = jv_map(a), *l = jv_list(a);
        for (const char *p = made; p && *p;) {
            const char *c = strchr(p, ','), *e = c ? c : p + strlen(p);
            jv *one = jv_map(a);
            jv_set(a, one, "name", jv_str(a, p, (size_t)(e - p)));
            jv_push(a, l, one);
            p = c ? c + 1 : NULL;
        }
        free(made);
        jv_set(a, o, "voices", l);
        send_json(res, 200, a, o);
        jarena_free(a);
        return;
    }
    if (del) {
        path_part(req->path + strlen(!strncmp(req->path, "/v1/", 4) ? "/v1/audio/voices/" : "/audio/voices/"), name, sizeof(name));
        const int rc = ag_speak_unmake_voice(S->e.file, S->e.companions, name, why, sizeof(why));
        if (rc == 1) send_error(res, 404, "no registered voice with this name", "not_found_error");
        else if (rc != 0) send_error(res, 500, why, "server_error");
        else {
            jv *o = jv_map(a);
            jv_set(a, o, "status", jv_str(a, "deleted", 7));
            send_json(res, 200, a, o);
        }
        jarena_free(a);
        return;
    }
    const jv *fitv = jv_get(r, "fit");
    if (fitv && fitv->t == J_BOOL && fitv->u.b) {
        const jv *fw = jv_get(r, "wav_b64");
        if (!is_str(fw) || !fw->u.s.n) { send_error(res, 400, "wav_b64 is the recording, its bytes in base64 (a WAV, or any recording)", "invalid_request_error"); jarena_free(a); return; }
        size_t fn = 0;
        unsigned char *frec = b64_decode(fw->u.s.s, fw->u.s.n, &fn);
        jarena_free(a);
        if (!frec || !fn) { free(frec); send_error(res, 400, "wav_b64 is not base64", "invalid_request_error"); return; }
        if (fn > ((size_t)1 << 26)) { free(frec); send_error(res, 400, "the recording is past 64 MB", "invalid_request_error"); return; }
        double until = 0.0, all = 0.0;
        unsigned char *heard = NULL;
        size_t hn = 0, bn = 0;
        if (ag_speak_fit_voice(S->e.file, frec, fn, &until, &all, why, sizeof(why)) != 0 ||
            recording_cut(frec, fn, until, 16000, &heard, &hn, why, sizeof(why)) != 0) {
            free(frec);
            send_error(res, 400, why, "invalid_request_error");
            return;
        }
        free(frec);
        char *hb = b64_encode(heard, hn, &bn);
        free(heard);
        a = jarena_new();
        jv *o = jv_map(a);
        jv_set(a, o, "until_s", jv_float(a, until));
        jv_set(a, o, "seconds", jv_float(a, all));
        jv_set(a, o, "cut", jv_bool(until < all - 0.005));
        jv_set(a, o, "wav_b64", jv_str(a, hb ? hb : "", hb ? bn : 0));
        send_json(res, 200, a, o);
        free(hb);
        jarena_free(a);
        return;
    }
    const jv *vb = jv_get(r, "voice_b64");
    if (is_str(vb) && vb->u.s.n) {
        const jv *in = jv_get(r, "name");
        if (!is_str(in) || !in->u.s.n || in->u.s.n >= 64) { send_error(res, 400, "name is the voice's name, 1 to 63 characters", "invalid_request_error"); jarena_free(a); return; }
        memcpy(name, in->u.s.s, in->u.s.n), name[in->u.s.n] = 0;
        size_t fn = 0;
        unsigned char *file = b64_decode(vb->u.s.s, vb->u.s.n, &fn);
        char w[256];
        jv *env = file && fn ? jv_from_json(a, (const char *)file, fn, w, sizeof(w)) : NULL;
        const jv *fam = env && env->t == J_MAP ? jv_get(env, "family") : NULL, *inner = env && env->t == J_MAP ? jv_get(env, "voice") : NULL;
        const char *mine = ag_speak_family_of(S->e.file);
        if (is_str(fam) && mine && (fam->u.s.n != strlen(mine) || memcmp(fam->u.s.s, mine, fam->u.s.n))) {
            free(file);
            snprintf(why, sizeof(why), "this voice was made by a %.*s model; %s speaks only voices a %s model made", (int)fam->u.s.n, fam->u.s.s,
                     S->id, mine);
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
        size_t vn2 = 0;
        const char *vbytes = (const char *)file;
        if (inner && inner->t == J_MAP) vbytes = jv_dump(a, inner, &vn2);
        else vn2 = fn;
        const int rc = ag_speak_voice_import(S->e.file, S->e.companions, name, vbytes, vn2, why, sizeof(why));
        free(file);
        if (rc != 0) { send_error(res, 400, why, "invalid_request_error"); jarena_free(a); return; }
        jv *o = jv_map(a);
        jv_set(a, o, "name", jv_str(a, name, strlen(name)));
        jv_set(a, o, "status", jv_str(a, "registered", 10));
        send_json(res, 200, a, o);
        jarena_free(a);
        return;
    }
    const jv *vn = jv_get(r, "name"), *rt = jv_get(r, "ref_text"), *wb = jv_get(r, "wav_b64");
    if (!is_str(vn) || !vn->u.s.n || vn->u.s.n >= 64) { send_error(res, 400, "name is the voice's name, 1 to 63 characters", "invalid_request_error"); jarena_free(a); return; }
    memcpy(name, vn->u.s.s, vn->u.s.n), name[vn->u.s.n] = 0;
    if (!is_str(rt) || !rt->u.s.n) { send_error(res, 400, "ref_text is what the recording says, a string that is not empty", "invalid_request_error"); jarena_free(a); return; }
    if (!is_str(wb) || !wb->u.s.n) { send_error(res, 400, "wav_b64 is the recording, its bytes in base64 (a WAV, or any recording)", "invalid_request_error"); jarena_free(a); return; }
    {
        char *all = ag_speak_voices_of(S->e.file, S->e.companions), *made = ag_speak_voices_made(S->e.file, S->e.companions);
        const int own = listed(all, name) && !listed(made, name);
        free(all), free(made);
        if (own) {
            snprintf(why, sizeof(why), "%s is one of the model's own voices; a voice made needs a name of its own", name);
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
    }
    size_t rn = 0;
    unsigned char *rec = b64_decode(wb->u.s.s, wb->u.s.n, &rn);
    char *words = strndup(rt->u.s.s, rt->u.s.n);
    const jv *uv = jv_get(r, "until_s");
    const double until = uv && uv->t == J_FLOAT ? uv->u.f : uv && uv->t == J_INT ? (double)uv->u.i : 0.0;
    jarena_free(a);
    if (!rec || !rn) { free(rec), free(words); send_error(res, 400, "wav_b64 is not base64", "invalid_request_error"); return; }
    if (rn > ((size_t)1 << 26)) { free(rec), free(words); send_error(res, 400, "the recording is past 64 MB", "invalid_request_error"); return; }
    if (until > 0.0) {
        unsigned char *kept = NULL;
        size_t kn = 0;
        if (recording_cut(rec, rn, until, 24000, &kept, &kn, why, sizeof(why)) != 0) {
            free(rec), free(words);
            send_error(res, 400, why, "invalid_request_error");
            return;
        }
        free(rec), rec = kept, rn = kn;
    }
    if (enter(S, why, sizeof(why)) != 0) { free(rec), free(words); send_error(res, 503, why, "server_error"); return; }
    int frames = 0;
    const int rc = ag_supervisor_make_voice(S->sv, rec, rn, name, words, &frames, why, sizeof(why));
    leave(S);
    free(rec), free(words);
    if (rc != 0) {
        const int theirs = strstr(why, "name") || strstr(why, "recording") || strstr(why, "own voices") || strstr(why, "ref_text");
        send_error(res, theirs ? 400 : 500, why, theirs ? "invalid_request_error" : "server_error");
        return;
    }
    a = jarena_new();
    jv *o = jv_map(a);
    jv_set(a, o, "name", jv_str(a, name, strlen(name)));
    jv_set(a, o, "status", jv_str(a, "registered", 10));
    jv_set(a, o, "frames", jv_int(a, frames));
    send_json(res, 200, a, o);
    jarena_free(a);
}

static char *b64_encode(const unsigned char *b, size_t n, size_t *out_len) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char *o = malloc((n + 2) / 3 * 4 + 1), *q = o;
    if (!o) return NULL;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t)b[i] << 16 | (i + 1 < n ? (uint32_t)b[i + 1] << 8 : 0) | (i + 2 < n ? b[i + 2] : 0);
        *q++ = T[v >> 18 & 63], *q++ = T[v >> 12 & 63], *q++ = i + 1 < n ? T[v >> 6 & 63] : '=', *q++ = i + 2 < n ? T[v & 63] : '=';
    }
    *q = 0;
    *out_len = (size_t)(q - o);
    return o;
}

static void picture_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[1024], rf[32] = "", size[32] = "";
    if (!r) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
    const jv *pr = jv_get(r, "prompt"), *sz = jv_get(r, "size"), *fmt = jv_get(r, "response_format"), *st = jv_get(r, "step");
    const jv *st2 = jv_get(r, "steps"), *nn = jv_get(r, "n"), *sd = jv_get(r, "seed"), *sg = jv_get(r, "strength");
    name_of(jv_get(r, "model"), nm, sizeof(nm));
    if (!is_str(pr) || !pr->u.s.n) { send_error(res, 400, "prompt is the words to paint, a string that is not empty", "invalid_request_error"); jarena_free(a); return; }
    if (sz && (!is_str(sz) || sz->u.s.n >= sizeof(size))) { send_error(res, 400, "size is the picture's width x height, as \"1024x1024\"", "invalid_request_error"); jarena_free(a); return; }
    if (is_str(sz)) memcpy(size, sz->u.s.s, sz->u.s.n), size[sz->u.s.n] = 0;
    int w = 0, h = 0;
    if (size[0] && (sscanf(size, "%dx%d", &w, &h) != 2 || w < 64 || h < 64 || w > 2048 || h > 2048 || w % 16 || h % 16)) {
        send_error(res, 400, "size is width x height, each a multiple of 16 from 64 to 2048, as \"1024x1024\"", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (fmt && (!is_str(fmt) || fmt->u.s.n >= sizeof(rf))) { send_error(res, 400, "response_format is b64_json", "invalid_request_error"); jarena_free(a); return; }
    if (is_str(fmt)) memcpy(rf, fmt->u.s.s, fmt->u.s.n), rf[fmt->u.s.n] = 0;
    if (rf[0] && strcmp(rf, "b64_json")) { send_error(res, 400, "response_format is b64_json: AIGearbox gives the picture itself, never a link", "invalid_request_error"); jarena_free(a); return; }
    double steps = 0, n = 1, seed = 0;
    if ((st && !num_of(st, &steps)) || (st2 && !num_of(st2, &steps)) || steps < 0 || steps > 100 || steps != (int)steps) {
        send_error(res, 400, "step is the sampler's steps, a whole number from 1 to 100", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (nn && (!num_of(nn, &n) || n < 1 || n > 4 || n != (int)n)) { send_error(res, 400, "n is how many pictures, from 1 to 4", "invalid_request_error"); jarena_free(a); return; }
    if (sd && (!num_of(sd, &seed) || seed < 0 || seed > 9007199254740991.0)) { send_error(res, 400, "seed is a whole number, 0 or more", "invalid_request_error"); jarena_free(a); return; }
    double strength = 0;
    if (sg && sg->t != J_NONE && (!num_of(sg, &strength) || strength <= 0 || strength > 1)) { send_error(res, 400, "strength is how far from the picture, more than 0 and at most 1", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { jarena_free(a); return; }
    if (!S->paints) {
        snprintf(why, sizeof(why), "\"%s\" does not paint; a picture model (Z-Image, FLUX.2 klein, DreamShaper) makes pictures%s%s%s", S->id, S->hears || S->speaks || S->composes || S->films || S->separates || S->lipsyncs ? " (" : "",
                 S->hears || S->speaks || S->composes || S->films || S->separates || S->lipsyncs ? sound_door(S) : "", S->hears || S->speaks || S->composes || S->films || S->separates || S->lipsyncs ? ")" : "");
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    ag_paint_picture pics[AG_PAINT_PICTURES];
    int n_pics = 0;
    const jv *many = jv_get(r, "images");
    const int most = ag_paint_takes(ag_paint_family_of(S->e.file)), given = many && many->t == J_LIST ? (int)many->u.l.n : 0;
    why[0] = 0;
    if (many && many->t != J_NONE && many->t != J_LIST) snprintf(why, sizeof(why), "images is a list of pictures");
    else if (given && !most) snprintf(why, sizeof(why), "\"%s\" paints from words alone and takes no picture; FLUX.2 klein makes one from up to %d", S->id, AG_PAINT_PICTURES);
    else if (given > most) snprintf(why, sizeof(why), "a picture is made from %d at the most, %d were given", most, given);
    for (int i = 0; !why[0] && i < given; i++) {
        const jv *im = many->u.l.a[i];
        char say_[1024] = "it is a data:image/...;base64 address, base64 alone or an http(s) address";
        size_t pn = 0;
        int pw = 0, ph = 0;
        unsigned char *pb = is_str(im) && im->u.s.n ? picture_bytes(im->u.s.s, im->u.s.n, &pn, say_, sizeof(say_)) : NULL, *px = pb ? ag_picture_rgb(pb, pn, &pw, &ph, say_, sizeof(say_)) : NULL;
        free(pb);
        if (!px) snprintf(why, sizeof(why), "the picture %d could not be read: %.800s", i + 1, say_);
        else pics[n_pics++] = (ag_paint_picture){px, pw, ph};
    }
    if (why[0]) {
        for (int i = 0; i < n_pics; i++) free((void *)pics[i].rgb);
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    char *prompt = strndup(pr->u.s.s, pr->u.s.n);
    const int more = more_comes(r);
    jarena_free(a);
    if (enter(S, why, sizeof(why)) != 0) {
        for (int i = 0; i < n_pics; i++) free((void *)pics[i].rgb);
        free(prompt);
        send_error(res, 503, why, "server_error");
        return;
    }
    more_after(S, more);
    jarena *o = jarena_new();
    jv *ans = jv_map(o), *data = jv_list(o);
    jv_set(o, ans, "created", jv_int(o, (long long)time(NULL)));
    hung_t hung;
    hung_watch(&hung, S, res);
    int rc = 0;
    for (int i = 0; i < (int)n && rc == 0; i++) {
        ag_paint_ask ask = {0};
        ask.width = w, ask.height = h, ask.steps = (int)steps, ask.seed = seed > 0 ? (uint64_t)seed + (uint64_t)i : 0, ask.pics = pics, ask.n_pics = n_pics, ask.strength = (float)strength;
        ag_painted pic;
        const long long t0 = now_ns();
        job_t job;
        job_begin(&job, S, &hung);
        do rc = ag_supervisor_paint(S->sv, prompt, &ask, &pic, why, sizeof(why));
        while (job_again(&job, rc, why, sizeof(why)));
        if (rc != 0) break;
        size_t pn = 0, bn = 0;
        unsigned char *png = ag_painted_png(&pic, &pn, why, sizeof(why));
        char *b64 = png ? b64_encode(png, pn, &bn) : NULL;
        if (getenv("AG_PAINT_TIMES"))
            fprintf(stderr, "AG_PAINT_TIMES server: a %dx%d picture, the worker's round %.0f ms, its PNG %zu bytes\n", pic.width, pic.height, (now_ns() - t0) / 1e6, pn);
        ag_painted_free(&pic);
        free(png);
        if (!b64) { rc = -1; break; }
        jv *item = jv_map(o);
        jv_set(o, item, "b64_json", jv_str(o, b64, bn));
        jv_push(o, data, item);
        free(b64);
    }
    hung_over(&hung);
    leave(S);
    for (int i = 0; i < n_pics; i++) free((void *)pics[i].rgb);
    free(prompt);
    if (rc != 0) {
        const int theirs = strstr(why, "to be used, ") || strstr(why, "strength is") || strstr(why, "multiple of") || strstr(why, "nothing to paint") || strstr(why, "steps are 1 to");
        send_error(res, theirs ? 400 : 500, why, theirs ? "invalid_request_error" : "server_error");
        jarena_free(o);
        return;
    }
    jv_set(o, ans, "data", data);
    send_json(res, 200, o, ans);
    jarena_free(o);
}

static void music_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[1024];
    if (!r) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
    const jv *cap = jv_get(r, "caption"), *txt = jv_get(r, "text"), *ly = jv_get(r, "lyrics"), *du = jv_get(r, "duration_seconds"), *sd = jv_get(r, "seed");
    const jv *au = jv_get(r, "audio"), *am = jv_get(r, "audio_mode"), *stn = jv_get(r, "strength");
    const jv *mid = jv_get(r, "model_id");
    name_of(mid ? mid : jv_get(r, "model"), nm, sizeof(nm));
    const jv *c = is_str(cap) && cap->u.s.n ? cap : txt;
    if (!is_str(c) || !c->u.s.n) { send_error(res, 400, "text (or caption) describes the tune, a string that is not empty", "invalid_request_error"); jarena_free(a); return; }
    if (ly && ly->t != J_NONE && !is_str(ly)) { send_error(res, 400, "lyrics are the words it sings, a string", "invalid_request_error"); jarena_free(a); return; }
    double seconds = 0, seed = 42;
    if (du && du->t != J_NONE && (!num_of(du, &seconds) || seconds < 0 || seconds > 600)) {
        send_error(res, 400, "duration_seconds is the tune's length, from 1 to 600", "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (sd && sd->t != J_NONE && (!num_of(sd, &seed) || seed < 0 || seed > 9007199254740991.0 || seed != (double)(long long)seed)) {
        send_error(res, 400, "seed is a whole number, 0 or more", "invalid_request_error");
        jarena_free(a);
        return;
    }
    float strength = 0.5f, from = 0, to = 0;
    int piece_frames = 0, mode = 0;
    unsigned char *bytes = NULL;
    size_t bn = 0;
    char parts[512] = "";
    if (au && au->t != J_NONE) {
        double sv = 0.5, fv = 0, tv = 0;
        const jv *fr = jv_get(r, "from"), *tt = jv_get(r, "to"), *pt = jv_get(r, "parts");
        if (!pt || pt->t == J_NONE) pt = jv_get(r, "part");
        if (!is_str(au) || !au->u.s.n) { send_error(res, 400, "audio is a recording, a data:audio/...;base64 address or base64 alone", "invalid_request_error"); jarena_free(a); return; }
#define AM(w) (is_str(am) && am->u.s.n == sizeof(w) - 1 && !memcmp(am->u.s.s, w, sizeof(w) - 1))
        mode = !am || am->t == J_NONE || AM("continue") ? AG_COMPOSE_CONTINUE : AM("rework") ? AG_COMPOSE_REWORK : AM("redo") ? AG_COMPOSE_REDO
               : AM("add") ? AG_COMPOSE_ADD : AM("pull_out") ? AG_COMPOSE_PULL_OUT : 0;
#undef AM
        if (!mode) {
            send_error(res, 400, "audio_mode is continue (the tune begins with the piece and goes on), rework (the piece re-imagined), redo (a stretch "
                       "of it made again), add (parts made over it) or pull_out (one part alone)", "invalid_request_error");
            jarena_free(a);
            return;
        }
        if (stn && stn->t != J_NONE && (!num_of(stn, &sv) || sv < 0 || sv > 1)) { send_error(res, 400, "strength is how far a piece is reworked, from 0 to 1", "invalid_request_error"); jarena_free(a); return; }
        strength = (float)sv;
        if (mode == AG_COMPOSE_REDO && (!fr || !tt || !num_of(fr, &fv) || !num_of(tt, &tv) || fv < 0 || tv <= fv || tv > 600)) {
            send_error(res, 400, "a redo names its stretch: from and to, in seconds, to after from, within 600", "invalid_request_error");
            jarena_free(a);
            return;
        }
        from = (float)fv, to = (float)tv;
        if (mode == AG_COMPOSE_ADD || mode == AG_COMPOSE_PULL_OUT) {
            size_t o = 0;
            const jv *one = pt;
            for (size_t i = 0; pt && (is_str(pt) ? i < 1 : pt->t == J_LIST && i < pt->u.l.n); i++) {
                one = is_str(pt) ? pt : pt->u.l.a[i];
                if (!is_str(one) || !one->u.s.n || one->u.s.n > 40 || o + one->u.s.n + 4 >= sizeof(parts)) { o = 0; break; }
                if (o) memcpy(parts + o, " | ", 3), o += 3;
                memcpy(parts + o, one->u.s.s, one->u.s.n), o += one->u.s.n;
            }
            parts[o] = 0;
            if (!o) { send_error(res, 400, "parts names the parts: vocals, drums, bass, guitar, ... (a string, or a list of them)", "invalid_request_error"); jarena_free(a); return; }
        }
        const char *u = au->u.s.s, *comma = au->u.s.n > 5 && !strncmp(u, "data:", 5) ? memchr(u, ',', au->u.s.n) : NULL;
        if (au->u.s.n > 5 && !strncmp(u, "data:", 5) && (!comma || comma - u < 11 || strncmp(u, "data:audio/", 11) || strncmp(comma - 6, "base64", 6))) {
            send_error(res, 400, "audio is a recording, a data:audio/...;base64 address or base64 alone", "invalid_request_error");
            jarena_free(a);
            return;
        }
        bytes = comma ? b64_decode(comma + 1, au->u.s.n - (size_t)(comma + 1 - u), &bn) : b64_decode(u, au->u.s.n, &bn);
        if (!bytes || !bn) { free(bytes); send_error(res, 400, "audio is not base64", "invalid_request_error"); jarena_free(a); return; }
    }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        free(bytes);
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { free(bytes); jarena_free(a); return; }
    if (!S->composes) {
        free(bytes);
        snprintf(why, sizeof(why), "\"%s\" does not compose; a music model (ACE-Step, Stable Audio) makes tunes%s%s%s", S->id, S->hears || S->speaks || S->paints || S->films || S->lipsyncs ? " (" : "",
                 S->hears || S->speaks || S->paints || S->films || S->lipsyncs ? sound_door(S) : "", S->hears || S->speaks || S->paints || S->films || S->lipsyncs ? ")" : "");
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    const jv *sty = jv_get(r, "style");
    float *style = NULL;
    int style_frames = 0;
    if (sty && sty->t != J_NONE) {
        const char *u = is_str(sty) ? sty->u.s.s : "", *comma = is_str(sty) && sty->u.s.n > 5 && !strncmp(u, "data:", 5) ? memchr(u, ',', sty->u.s.n) : NULL;
        size_t sn = 0;
        unsigned char *sb = !is_str(sty) || !sty->u.s.n || (!strncmp(u, "data:", 5) && (!comma || strncmp(u, "data:audio/", 11))) ? NULL
                            : comma ? b64_decode(comma + 1, sty->u.s.n - (size_t)(comma + 1 - u), &sn) : b64_decode(u, sty->u.s.n, &sn);
        const int rate = ag_compose_piece_rate(S->compose_family);
        const int rd2 = sb && sn ? ag_sound_read_stereo(sb, sn, rate, &style, &style_frames, why, sizeof(why)) : -1;
        free(sb);
        if (rd2 != 0 || style_frames < rate || style_frames > rate * 600) {
            if (rd2 != 0 && (!sb || !sn)) snprintf(why, sizeof(why), "style is a recording, a data:audio/...;base64 address or base64 alone");
            else if (rd2 == 0) snprintf(why, sizeof(why), "the example of the sound is 1 to 600 seconds long");
            free(style), free(bytes);
            send_error(res, 400, why, "invalid_request_error");
            jarena_free(a);
            return;
        }
    }
    float *piece = NULL;
    if (bytes) {
        const int rate = ag_compose_piece_rate(S->compose_family);
        const int rd = ag_sound_read_stereo(bytes, bn, rate, &piece, &piece_frames, why, sizeof(why));
        free(bytes);
        if (rd != 0) { free(style); send_error(res, 400, why, "invalid_request_error"); jarena_free(a); return; }
        if (piece_frames < rate || piece_frames > rate * 600) {
            free(piece), free(style);
            send_error(res, 400, "the piece is 1 to 600 seconds long", "invalid_request_error");
            jarena_free(a);
            return;
        }
        const double ps = (double)piece_frames / rate;
        if (!(du && du->t != J_NONE)) seconds = mode == AG_COMPOSE_CONTINUE ? (ps + 30 > 600 ? 600 : ps + 30) : ps;
    }
    const jv *pcs = jv_get(r, "pieces"), *gp = jv_get(r, "gap_seconds");
    int gaps = 0;
    float gap_from[AG_COMPOSE_PIECES - 1] = {0}, gap_to[AG_COMPOSE_PIECES - 1] = {0};
    if (pcs && pcs->t != J_NONE) {
        const int rate = ag_compose_piece_rate(S->compose_family);
        double gv = 6;
        const char *bad = piece ? "pieces are joined on their own; audio (one piece worked on) is not given with them"
                          : pcs->t != J_LIST || pcs->u.l.n < 2 || pcs->u.l.n > AG_COMPOSE_PIECES ? "pieces are 2 to 4 recordings joined in their order"
                          : gp && gp->t != J_NONE && (!num_of(gp, &gv) || gv < 1 || gv > 30) ? "gap_seconds is how long each stretch made between two pieces is, 1 to 30"
                          : NULL;
        float *each[AG_COMPOSE_PIECES] = {0};
        int fr[AG_COMPOSE_PIECES] = {0};
        const int np = bad ? 0 : (int)pcs->u.l.n, gn = (int)lround(gv * rate);
        long long total = 0;
        for (int i = 0; i < np && !bad; i++) {
            const jv *v = pcs->u.l.a[i];
            const char *u = is_str(v) ? v->u.s.s : "", *comma = is_str(v) && v->u.s.n > 5 && !strncmp(u, "data:", 5) ? memchr(u, ',', v->u.s.n) : NULL;
            size_t bn2 = 0;
            unsigned char *b = !is_str(v) || !v->u.s.n || (!strncmp(u, "data:", 5) && (!comma || strncmp(u, "data:audio/", 11))) ? NULL
                               : comma ? b64_decode(comma + 1, v->u.s.n - (size_t)(comma + 1 - u), &bn2) : b64_decode(u, v->u.s.n, &bn2);
            const int rd = b && bn2 ? ag_sound_read_stereo(b, bn2, rate, &each[i], &fr[i], why, sizeof(why)) : -1;
            free(b);
            if (rd != 0) bad = b && bn2 ? why : "each of pieces is a recording, a data:audio/...;base64 address or base64 alone";
            else if (fr[i] < rate) bad = "each piece is a second long at least";
            total += fr[i] + (i ? gn : 0);
        }
        if (!bad && total > (long long)rate * 600) bad = "joined, the pieces and the stretches between them are 600 seconds at the most";
        if (!bad && !(piece = calloc((size_t)total * 2, sizeof(float)))) bad = "no memory for the pieces";
        for (int i = 0, at = 0; i < np && !bad; i++) {
            if (i) gap_from[gaps] = (float)at / rate, at += gn, gap_to[gaps++] = (float)at / rate;
            memcpy(piece + (size_t)at * 2, each[i], sizeof(float) * 2 * (size_t)fr[i]), at += fr[i];
        }
        for (int i = 0; i < AG_COMPOSE_PIECES; i++) free(each[i]);
        if (bad) {
            send_error(res, 400, bad, "invalid_request_error");
            free(piece), free(style);
            jarena_free(a);
            return;
        }
        piece_frames = (int)total, mode = AG_COMPOSE_JOIN, seconds = (double)total / rate;
    }
    char *caption = strndup(c->u.s.s, c->u.s.n), *lyrics = is_str(ly) ? strndup(ly->u.s.s, ly->u.s.n) : strdup("");
    const int more = more_comes(r);
    jarena_free(a);
    if (enter(S, why, sizeof(why)) != 0) { free(caption), free(lyrics), free(piece), free(style); send_error(res, 503, why, "server_error"); return; }
    ag_compose_ask ask = {0};
    ask.lyrics = lyrics, ask.seconds = (float)seconds, ask.seed = (int64_t)seed;
    ask.audio = piece, ask.audio_frames = piece_frames, ask.audio_mode = mode, ask.strength = strength;
    ask.from = from, ask.to = to, ask.parts = parts[0] ? parts : NULL;
    ask.style = style, ask.style_frames = style_frames;
    ask.gaps = gaps;
    for (int g = 0; g < gaps; g++) ask.gap_from[g] = gap_from[g], ask.gap_to[g] = gap_to[g];
    ag_composed tune;
    const long long t0 = now_ns();
    hung_t hung;
    hung_watch(&hung, S, res);
    more_after(S, more);
    int rc;
    job_t job;
    job_begin(&job, S, &hung);
    do rc = ag_supervisor_compose(S->sv, caption, &ask, &tune, why, sizeof(why));
    while (job_again(&job, rc, why, sizeof(why)));
    hung_over(&hung);
    leave(S);
    free(caption), free(lyrics), free(piece), free(style);
    if (rc != 0) {
        const int theirs = strstr(why, "1 to 600") || strstr(why, "nothing to compose") || strstr(why, "longer than it") || strstr(why, "strength is") || strstr(why, "example of") ||
                           strstr(why, "piece of one's own") || strstr(why, "a part ACE-Step knows") || strstr(why, "name the part") ||
                           strstr(why, "pulled out at a time") || strstr(why, "base model's") || strstr(why, "a stretch to redo") ||
                           strstr(why, "too many parts") || strstr(why, "takes no piece") || strstr(why, "too short to read") ||
                           strstr(why, "joins pieces") || strstr(why, "a join has");
        send_error(res, theirs ? 400 : 500, why, theirs ? "invalid_request_error" : "server_error");
        return;
    }
    size_t wn = 0;
    unsigned char *wav = ag_composed_wav(&tune, &wn);
    if (getenv("AG_COMPOSE_TIMES"))
        fprintf(stderr, "AG_COMPOSE_TIMES server: a tune of %.2f s, the worker's round %.0f ms, its WAV %zu bytes\n", (double)tune.n / tune.rate,
                (now_ns() - t0) / 1e6, wn);
    ag_composed_free(&tune);
    if (!wav) { send_error(res, 500, "the tune could not be written", "server_error"); return; }
    ag_http_send(res, 200, "audio/wav", wav, wn);
    free(wav);
}

static unsigned char *stereo_wav16(const float *l, const float *r, int n, size_t *len) {
    double peak = 0;
    for (int i = 0; i < n; i++) peak = fmax(peak, fmax(fabs((double)l[i]), fabs((double)r[i])));
    const float scale = (float)fmax(1.01 * peak, 1.0);
    const unsigned data = (unsigned)n * 4u;
    unsigned char *w = malloc(44 + (size_t)data), *p = w;
    if (!w) return NULL;
#define P32(v) (p[0] = (v) & 0xff, p[1] = ((v) >> 8) & 0xff, p[2] = ((v) >> 16) & 0xff, p[3] = (v) >> 24, p += 4)
#define P16(v) (p[0] = (v) & 0xff, p[1] = ((v) >> 8) & 0xff, p += 2)
    memcpy(p, "RIFF", 4), p += 4, P32(36 + data), memcpy(p, "WAVE", 4), p += 4, memcpy(p, "fmt ", 4), p += 4, P32(16u), P16(1u), P16(2u);
    P32((unsigned)AG_SEPARATE_RATE), P32((unsigned)AG_SEPARATE_RATE * 4u), P16(4u), P16(16u), memcpy(p, "data", 4), p += 4, P32(data);
    for (int i = 0; i < n; i++) {
        const float a = fminf(1.0f, fmaxf(-1.0f, l[i] / scale)), b = fminf(1.0f, fmaxf(-1.0f, r[i] / scale));
        const unsigned va = (unsigned)(uint16_t)(int16_t)(a * 32767.0f), vb = (unsigned)(uint16_t)(int16_t)(b * 32767.0f);
        P16(va), P16(vb);
    }
#undef P32
#undef P16
    *len = 44 + (size_t)data;
    return w;
}

static void separate_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[1024];
    if (!r || r->t != J_MAP) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
    name_of(jv_get(r, "model"), nm, sizeof(nm));
    const jv *au = jv_get(r, "audio"), *way = jv_get(r, "way"), *ps = jv_get(r, "parts");
    static const char *const KNOWN[] = {"vocals", "drums", "bass", "other", "guitar", "piano"};
    int asked[6] = {0}, n_asked = 0, six = 0;
    const int remove = way && way->t == J_STR && way->u.s.n == 6 && !strncmp(way->u.s.s, "remove", 6);
    if (!remove && !(way && way->t == J_STR && way->u.s.n == 8 && !strncmp(way->u.s.s, "pull_out", 8))) {
        send_error(res, 400, "way is remove (the song with the parts named left out) or pull_out (each part named, alone)", "invalid_request_error");
        jarena_free(a);
        return;
    }
    for (size_t i = 0; ps && ps->t == J_LIST && i < ps->u.l.n; i++) {
        const jv *one = ps->u.l.a[i];
        int k = -1;
        for (int j = 0; one && one->t == J_STR && j < 6; j++)
            if (one->u.s.n == strlen(KNOWN[j]) && !strncmp(one->u.s.s, KNOWN[j], one->u.s.n)) k = j;
        if (k < 0) { send_error(res, 400, "parts names the parts: vocals, drums, bass, other, guitar, piano", "invalid_request_error"); jarena_free(a); return; }
        if (!asked[k]) asked[k] = 1, n_asked++;
        if (k >= 4) six = 1;
    }
    if (!n_asked) { send_error(res, 400, "parts names at least one part: vocals, drums, bass, other, guitar, piano", "invalid_request_error"); jarena_free(a); return; }
    if (!is_str(au) || !au->u.s.n) { send_error(res, 400, "audio is the song, a data:audio/...;base64 address or base64 alone", "invalid_request_error"); jarena_free(a); return; }
    const char *u = au->u.s.s, *comma = au->u.s.n > 5 && !strncmp(u, "data:", 5) ? memchr(u, ',', au->u.s.n) : NULL;
    size_t bn = 0;
    unsigned char *bytes = comma ? b64_decode(comma + 1, au->u.s.n - (size_t)(comma + 1 - u), &bn) : b64_decode(u, au->u.s.n, &bn);
    if (!bytes || !bn) { free(bytes); send_error(res, 400, "audio is not base64", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        free(bytes);
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { free(bytes); jarena_free(a); return; }
    if (!S->separates) {
        free(bytes);
        snprintf(why, sizeof(why), "\"%s\" does not separate songs; a separating model (Demucs v4) does (%s)", S->id, S->hears || S->speaks ||
                 S->paints || S->composes || S->films || S->lipsyncs ? sound_door(S) : "it writes, at /v1/chat/completions");
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    float *inter = NULL;
    int frames = 0;
    const int rd = ag_sound_read_stereo(bytes, bn, AG_SEPARATE_RATE, &inter, &frames, why, sizeof(why));
    free(bytes);
    if (rd != 0) { send_error(res, 400, why, "invalid_request_error"); jarena_free(a); return; }
    if (frames < AG_SEPARATE_RATE / 10 || frames > AG_SEPARATE_RATE * 1800) {
        free(inter);
        send_error(res, 400, "a song is a tenth of a second to 30 minutes long", "invalid_request_error");
        jarena_free(a);
        return;
    }
    float *song = malloc(sizeof(float) * 2 * (size_t)frames);
    for (int i = 0; song && i < frames; i++) song[i] = inter[2 * (size_t)i], song[frames + i] = inter[2 * (size_t)i + 1];
    free(inter);
    if (enter(S, why, sizeof(why)) != 0) {
        free(song);
        char w[1200];
        snprintf(w, sizeof(w), "\"%.200s\" could not be placed: %.900s", S->id, why);
        send_error(res, 503, w, "server_error");
        jarena_free(a);
        return;
    }
    float *parts = NULL;
    int np = 0;
    char names[256] = "";
    hung_t hung;
    hung_watch(&hung, S, res);
    int rc = -1;
    job_t job;
    if (song) {
        job_begin(&job, S, &hung);
        do rc = ag_supervisor_separate(S->sv, song, frames, six, &parts, &np, names, sizeof(names), why, sizeof(why));
        while (job_again(&job, rc, why, sizeof(why)));
    }
    hung_over(&hung);
    leave(S);
    free(song);
    if (rc != 0) { send_error(res, 500, why, "server_error"); jarena_free(a); return; }
    int at[6];
    for (int j = 0; j < 6; j++) {
        at[j] = -1;
        int k = 0;
        for (const char *p = names; *p; k++) {
            const size_t l = strcspn(p, " ");
            if (l == strlen(KNOWN[j]) && !strncmp(p, KNOWN[j], l)) at[j] = k;
            p += l;
            while (*p == ' ') p++;
        }
    }
    jv *o = jv_map(a), *files = jv_list(a);
    char said[600] = "";
    const size_t one = 2 * (size_t)frames;
    for (int pass = 0; pass < (remove ? 1 : 6); pass++) {
        if (!remove && !asked[pass]) continue;
        float *l = calloc((size_t)frames, sizeof(float)), *rr = calloc((size_t)frames, sizeof(float));
        char name[160] = "";
        if (remove) {
            snprintf(name, sizeof(name), "song-without");
            for (int k = 0; k < np; k++) {
                int named = 0;
                for (int j = 0; j < 6; j++) named |= asked[j] && at[j] == k;
                if (named) continue;
                for (int i = 0; i < frames; i++) l[i] += parts[(size_t)k * one + (size_t)i], rr[i] += parts[(size_t)k * one + (size_t)frames + (size_t)i];
            }
            for (int j = 0; j < 6; j++) if (asked[j]) snprintf(name + strlen(name), sizeof(name) - strlen(name), "-%s", KNOWN[j]);
        } else {
            if (at[pass] < 0) { free(l), free(rr); continue; }
            memcpy(l, parts + (size_t)at[pass] * one, sizeof(float) * (size_t)frames);
            memcpy(rr, parts + (size_t)at[pass] * one + (size_t)frames, sizeof(float) * (size_t)frames);
            snprintf(name, sizeof(name), "%s", KNOWN[pass]);
        }
        size_t wl = 0, b64n = 0;
        unsigned char *wav = stereo_wav16(l, rr, frames, &wl);
        free(l), free(rr);
        char *b64 = wav ? b64_encode(wav, wl, &b64n) : NULL;
        free(wav);
        if (!b64) continue;
        jv *f = jv_map(a);
        strcat(name, ".wav");
        jv_set(a, f, "kind", jv_str(a, "audio", 5));
        jv_set(a, f, "mime", jv_str(a, "audio/wav", 9));
        jv_set(a, f, "name", jv_str(a, name, strlen(name)));
        jv_set(a, f, "b64", jv_str(a, b64, b64n));
        jv_push(a, files, f);
        free(b64);
        snprintf(said + strlen(said), sizeof(said) - strlen(said), "%s%s", said[0] ? ", " : "", name);
    }
    free(parts);
    char words[800];
    snprintf(words, sizeof(words), "%s, %.1f seconds, by %s's %s model: %s", remove ? "the song without the parts named" : "each part named, alone",
             (double)frames / AG_SEPARATE_RATE, S->id, six ? "six-part" : "four-part", said);
    jv_set(a, o, "files", files);
    jv_set(a, o, "words", jv_str(a, words, strlen(words)));
    send_json(res, 200, a, o);
    jarena_free(a);
}

static void video_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[1024], rf[32] = "";
    if (!r) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
    const jv *pr = jv_get(r, "prompt"), *fmt = jv_get(r, "response_format"), *sd = jv_get(r, "seed");
    const jv *wd = jv_get(r, "width"), *ht = jv_get(r, "height"), *nf = jv_get(r, "num_frames"), *fp = jv_get(r, "fps");
    name_of(jv_get(r, "model"), nm, sizeof(nm));
    if (!is_str(pr) || !pr->u.s.n) { send_error(res, 400, "prompt is the words to film, a string that is not empty", "invalid_request_error"); jarena_free(a); return; }
    const jv *si = jv_get(r, "start_image"), *ei = jv_get(r, "end_image");
    if (ei && ei->t != J_NONE && !(is_str(ei) && !ei->u.s.n)) {
        send_error(res, 400, "a clip ends where its making takes it: end_image is not taken (start_image, a picture it starts from, is)",
                   "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (fmt && (!is_str(fmt) || fmt->u.s.n >= sizeof(rf))) { send_error(res, 400, "response_format is b64_json or mp4", "invalid_request_error"); jarena_free(a); return; }
    if (is_str(fmt)) memcpy(rf, fmt->u.s.s, fmt->u.s.n), rf[fmt->u.s.n] = 0;
    if (rf[0] && strcmp(rf, "b64_json") && strcmp(rf, "mp4")) { send_error(res, 400, "response_format is b64_json or mp4: AIGearbox gives the clip itself, never a link", "invalid_request_error"); jarena_free(a); return; }
    double w = 0, h = 0, frames = 0, fps = 0, seed = 42;
    struct { const jv *v; double *out; double lo, hi; const char *say; } nums[] = {
        {wd, &w, 64, 1280, "width is the clip's width in pixels, from 64 to 1280"},
        {ht, &h, 64, 1280, "height is the clip's height in pixels, from 64 to 1280"},
        {nf, &frames, 1, 100000, "num_frames is the clip's pictures, a whole number, 1 or more"},
        {fp, &fps, 1, 120, "fps is the clip's pictures a second, from 1 to 120"},
        {sd, &seed, 0, 9007199254740991.0, "seed is a whole number, 0 or more"}};
    for (size_t i = 0; i < sizeof(nums) / sizeof(*nums); i++)
        if (nums[i].v && nums[i].v->t != J_NONE &&
            (!num_of(nums[i].v, nums[i].out) || *nums[i].out < nums[i].lo || *nums[i].out > nums[i].hi || *nums[i].out != (double)(long long)*nums[i].out)) {
            send_error(res, 400, nums[i].say, "invalid_request_error");
            jarena_free(a);
            return;
        }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (licence_refused(SV, S, res)) { jarena_free(a); return; }
    if (!S->films) {
        snprintf(why, sizeof(why), "\"%s\" does not film; a video model (Wan 2.2, LTX-Video) makes clips%s%s%s", S->id, S->hears || S->speaks || S->paints || S->composes || S->lipsyncs ? " (" : "",
                 S->hears || S->speaks || S->paints || S->composes || S->lipsyncs ? sound_door(S) : "", S->hears || S->speaks || S->paints || S->composes || S->lipsyncs ? ")" : "");
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    ag_film_picture pics[AG_FILM_PICTURES];
    int n_pics = 0;
    const jv *many = jv_get(r, "images");
    const int has_start = si && si->t != J_NONE && !(is_str(si) && !si->u.s.n), has_many = many && many->t == J_LIST && many->u.l.n;
    const int asked_frames = ((frames > 0 ? (int)frames - 1 : 120) / 8) * 8, rate = fps > 0 ? (int)fps : 24;
    why[0] = 0;
    if (many && many->t != J_NONE && many->t != J_LIST) snprintf(why, sizeof(why), "images is a list, each {\"image\", \"second\"}");
    else if (has_start && has_many) snprintf(why, sizeof(why), "give start_image (the one it starts from) or images (several), not both");
    else if (has_many && many->u.l.n > AG_FILM_PICTURES) snprintf(why, sizeof(why), "a clip passes through %d pictures at the most, %zu were given", AG_FILM_PICTURES, many->u.l.n);
    for (size_t i = 0; !why[0] && i < (has_many ? many->u.l.n : has_start ? 1 : 0); i++) {
        const jv *one = has_many ? many->u.l.a[i] : NULL, *im = has_many ? (one->t == J_MAP ? jv_get(one, "image") : NULL) : si, *sc = one && one->t == J_MAP ? jv_get(one, "second") : NULL;
        double at = 0;
        char say_[1024] = "";
        size_t pn = 0;
        if (sc && sc->t != J_NONE && (!num_of(sc, &at) || at < 0)) { snprintf(why, sizeof(why), "a picture's second is a number, 0 or more"); break; }
        unsigned char *pb = im && is_str(im) && im->u.s.n ? picture_bytes(im->u.s.s, im->u.s.n, &pn, say_, sizeof(say_)) : NULL, *px = NULL;
        int pw = 0, ph = 0;
        if (!im || !is_str(im) || !im->u.s.n) snprintf(say_, sizeof(say_), "it is a data:image/...;base64 address, base64 alone or an http(s) address");
        if (pb) px = ag_picture_rgb(pb, pn, &pw, &ph, say_, sizeof(say_));
        free(pb);
        if (!px) {
            if (has_many) snprintf(why, sizeof(why), "the picture %zu of the clip could not be read: %.800s", i + 1, say_);
            else snprintf(why, sizeof(why), "the picture to start from could not be read: %.800s", say_);
            break;
        }
        int at_frame = (int)(at * rate + 0.5);
        if (at_frame > asked_frames && at_frame <= asked_frames + rate / 2) at_frame = asked_frames;
        pics[n_pics++] = (ag_film_picture){px, pw, ph, at_frame};
    }
    if (why[0]) {
        for (int i = 0; i < n_pics; i++) free((void *)pics[i].rgb);
        send_error(res, 400, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    char *prompt = strndup(pr->u.s.s, pr->u.s.n);
    const int more = more_comes(r);
    jarena_free(a);
    if (enter(S, why, sizeof(why)) != 0) {
        free(prompt);
        for (int i = 0; i < n_pics; i++) free((void *)pics[i].rgb);
        send_error(res, 503, why, "server_error");
        return;
    }
    ag_film_ask ask = {.width = (int)w, .height = (int)h, .frames = (int)frames, .fps = (int)fps, .seed = (int64_t)seed,
                       .pics = pics, .n_pics = n_pics};
    unsigned char *mp4 = NULL;
    size_t mn = 0;
    const long long t0 = now_ns();
    hung_t hung;
    hung_watch(&hung, S, res);
    more_after(S, more);
    int rc;
    job_t job;
    job_begin(&job, S, &hung);
    do rc = ag_supervisor_film(S->sv, prompt, &ask, &mp4, &mn, why, sizeof(why));
    while (job_again(&job, rc, why, sizeof(why)));
    hung_over(&hung);
    leave(S);
    free(prompt);
    for (int i = 0; i < n_pics; i++) free((void *)pics[i].rgb);
    if (rc != 0) {
        const int theirs = strstr(why, "nothing to film") != NULL || strstr(why, "longer than this engine makes") != NULL ||
                           strstr(why, "picture to start from") != NULL || strstr(why, "of the clip is") != NULL || strstr(why, "pictures of a clip") != NULL || strstr(why, "films from words alone") != NULL;
        send_error(res, theirs ? 400 : 500, why, theirs ? "invalid_request_error" : "server_error");
        return;
    }
    if (getenv("AG_FILM_TIMES")) fprintf(stderr, "AG_FILM_TIMES server: a clip of %zu bytes, the worker's round %.0f ms\n", mn, (now_ns() - t0) / 1e6);
    if (!strcmp(rf, "mp4")) { ag_http_send(res, 200, "video/mp4", mp4, mn); free(mp4); return; }
    size_t bn = 0;
    char *b64 = b64_encode(mp4, mn, &bn);
    free(mp4);
    if (!b64) { send_error(res, 500, "no memory for the clip", "server_error"); return; }
    jarena *o = jarena_new();
    jv *ans = jv_map(o), *data = jv_list(o), *item = jv_map(o);
    jv_set(o, ans, "created", jv_int(o, (long long)time(NULL)));
    jv_set(o, item, "b64_json", jv_str(o, b64, bn));
    jv_push(o, data, item);
    jv_set(o, ans, "data", data);
    send_json(res, 200, o, ans);
    jarena_free(o);
    free(b64);
}

static unsigned char *given_bytes(const jv *v, size_t *n) {
    *n = 0;
    if (!v || v->t != J_STR || !v->u.s.n) return NULL;
    const char *u = v->u.s.s, *comma = v->u.s.n > 5 && !strncmp(u, "data:", 5) ? memchr(u, ',', v->u.s.n) : NULL;
    unsigned char *b = comma ? b64_decode(comma + 1, v->u.s.n - (size_t)(comma + 1 - u), n) : b64_decode(u, v->u.s.n, n);
    if (b && !*n) { free(b); return NULL; }
    return b;
}

static void lips_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    jv *r = body_of(a, req);
    char nm[512] = "", why[1024] = "", rf[32] = "";
    if (!r || r->t != J_MAP) { send_error(res, 400, "the request is not JSON", "invalid_request_error"); jarena_free(a); return; }
    name_of(jv_get(r, "model"), nm, sizeof(nm));
    const jv *fmt = jv_get(r, "response_format"), *st = jv_get(r, "steps"), *sd = jv_get(r, "seed");
    if (is_str(fmt) && fmt->u.s.n < sizeof(rf)) memcpy(rf, fmt->u.s.s, fmt->u.s.n), rf[fmt->u.s.n] = 0;
    const jv *fc = jv_get(r, "face");
    const int face = !fc || fc->t == J_NONE || str_is(fc, "") ? 0 : str_is(fc, "left") ? AG_LIPS_LEFT : str_is(fc, "right") ? AG_LIPS_RIGHT : -1;
    const int more = more_comes(r);
    double steps = 0, seed = 0;
    size_t fl = 0, vl = 0;
    if (rf[0] && strcmp(rf, "b64_json") && strcmp(rf, "mp4")) snprintf(why, sizeof(why), "response_format is b64_json or mp4: AIGearbox gives the film itself, never a link");
    else if (face < 0) snprintf(why, sizeof(why), "face is left or right, whose lips say the line where two people are seen; left out, the one seen best");
    else if (st && st->t != J_NONE && (!num_of(st, &steps) || steps < 1 || steps > 50 || steps != (double)(int)steps)) snprintf(why, sizeof(why), "steps is a whole number from 1 to 50; left out for the model's own");
    else if (sd && sd->t != J_NONE && (!num_of(sd, &seed) || seed < 0 || seed > 9007199254740991.0 || seed != (double)(long long)seed)) snprintf(why, sizeof(why), "seed is a whole number, 0 or more");
    unsigned char *film = why[0] ? NULL : given_bytes(jv_get(r, "film"), &fl), *voice = why[0] ? NULL : given_bytes(jv_get(r, "voice"), &vl);
    if (!why[0] && !film) snprintf(why, sizeof(why), "film is the shot whose speaker's lips are to follow the line, a data:video/...;base64 address or base64 alone");
    else if (!why[0] && !voice) snprintf(why, sizeof(why), "voice is the line said in the shot, a data:audio/...;base64 address or base64 alone");
    jarena_free(a);
    if (why[0]) { free(film), free(voice); send_error(res, 400, why, "invalid_request_error"); return; }
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        free(film), free(voice);
        send_error(res, 404, why, "invalid_request_error");
        return;
    }
    if (licence_refused(SV, S, res)) { free(film), free(voice); return; }
    if (!S->lipsyncs) {
        snprintf(why, sizeof(why), "\"%s\" does not sync lips; a lip sync model (LatentSync, MuseTalk) does (%s)", S->id,
                 S->hears || S->speaks || S->paints || S->composes || S->films || S->separates ? sound_door(S) : "it writes, at /v1/chat/completions");
        free(film), free(voice);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (enter(S, why, sizeof(why)) != 0) {
        char w[1400];
        snprintf(w, sizeof(w), "\"%.200s\" could not be placed: %.900s", S->id, why);
        free(film), free(voice);
        send_error(res, 503, w, "server_error");
        return;
    }
    const ag_lips_ask ask = {.film = film, .film_len = fl, .voice = voice, .voice_len = vl, .steps = (int)steps, .seed = (unsigned long long)seed, .face = face};
    unsigned char *mp4 = NULL;
    size_t mn = 0, bn = 0;
    hung_t hung;
    hung_watch(&hung, S, res);
    more_after(S, more);
    int rc;
    job_t job;
    job_begin(&job, S, &hung);
    do rc = ag_supervisor_lips(S->sv, &ask, &mp4, &mn, why, sizeof(why));
    while (job_again(&job, rc, why, sizeof(why)));
    hung_over(&hung);
    leave(S);
    free(film), free(voice);
    if (rc != 0) {
        const int theirs = strstr(why, "nobody's face") || strstr(why, "two people's faces") || strstr(why, "could not be read") || strstr(why, "holds no pictures") || strstr(why, "too long for lip sync") || strstr(why, "too short");
        send_error(res, theirs ? 400 : 500, why, theirs ? "invalid_request_error" : "server_error");
        return;
    }
    if (!strcmp(rf, "mp4")) { ag_http_send(res, 200, "video/mp4", mp4, mn); free(mp4); return; }
    char *b64 = b64_encode(mp4, mn, &bn);
    free(mp4);
    if (!b64) { send_error(res, 500, "no memory for the film", "server_error"); return; }
    jarena *o = jarena_new();
    jv *ans = jv_map(o), *list = jv_list(o), *item = jv_map(o);
    jv_set(o, ans, "created", jv_int(o, (long long)time(NULL)));
    jv_set(o, item, "b64_json", jv_str(o, b64, bn));
    jv_push(o, list, item);
    jv_set(o, ans, "data", list);
    send_json(res, 200, o, ans);
    jarena_free(o);
    free(b64);
}

static void hear_door(server_t *SV, const ag_http_req *req, ag_http_res *res, int translate) {
    part_t parts[16];
    const int np = form_parts(req, parts, 16);
    if (np < 0) { send_error(res, 400, "the request is not a form (multipart/form-data) with the recording in \"file\"", "invalid_request_error"); return; }
    const part_t *file = part_named(parts, np, "file");
    char nm[512], lang[64], fmt[32], temp[32];
    part_text(part_named(parts, np, "model"), nm, sizeof(nm));
    part_text(part_named(parts, np, "language"), lang, sizeof(lang));
    part_text(part_named(parts, np, "response_format"), fmt, sizeof(fmt));
    part_text(part_named(parts, np, "temperature"), temp, sizeof(temp));
    if (!file || !file->n) { send_error(res, 400, "the form has no recording in \"file\"", "invalid_request_error"); return; }
    if (!fmt[0]) snprintf(fmt, sizeof(fmt), "json");
    if (strcmp(fmt, "json") && strcmp(fmt, "text") && strcmp(fmt, "verbose_json") && strcmp(fmt, "srt") && strcmp(fmt, "vtt")) {
        send_error(res, 400, "response_format is json, text, verbose_json, srt or vtt", "invalid_request_error");
        return;
    }
    char why[1024];
    srv_t *S = model_for(SV, nm);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
        send_error(res, 404, why, "invalid_request_error");
        return;
    }
    if (licence_refused(SV, S, res)) return;
    if (!S->hears) {
        snprintf(why, sizeof(why), "\"%s\" does not hear; a hearing model (Whisper, Parakeet) transcribes a recording%s%s%s", S->id, S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? " (" : "",
                 S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? sound_door(S) : "", S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs ? ")" : "");
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    ag_hear_ask ask = {0};
    ask.translate = translate;
    if (lang[0] && strcmp(lang, "auto") && !ag_hear_language(lang, ask.language)) {
        snprintf(why, sizeof(why), "the language \"%s\" is not one hearing knows (a code as \"en\", or its name)", lang);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    char hears_in[256];
    if (ask.language[0] && !ag_hear_family_language(S->hear_family, ask.language, hears_in, sizeof(hears_in))) {
        snprintf(why, sizeof(why), "\"%s\" does not hear %s; it hears %s", S->id, ag_hear_language_name(ask.language), hears_in);
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (temp[0]) {
        char *e = NULL;
        const double t = strtod(temp, &e);
        if (!e || *e || t < 0 || t > 1) { send_error(res, 400, "temperature is a number from 0 to 1", "invalid_request_error"); return; }
        ask.temperature = (float)t;
    }
    float *pcm = NULL;
    int n = 0;
    const long long th0 = now_ns();
    if (ag_sound_read((const unsigned char *)file->v, file->n, AG_HEAR_RATE, &pcm, &n, why, sizeof(why)) != 0) {
        send_error(res, 400, why, "invalid_request_error");
        return;
    }
    if (enter(S, why, sizeof(why)) != 0) { free(pcm); send_error(res, 503, why, "server_error"); return; }
    char *js = NULL;
    size_t jn = 0;
    const long long th1 = now_ns();
    int rc;
    job_t job;
    job_begin(&job, S, NULL);
    do rc = ag_supervisor_hear(S->sv, pcm, n, &ask, &js, &jn, why, sizeof(why));
    while (job_again(&job, rc, why, sizeof(why)));
    leave(S);
    if (getenv("AG_HEAR_TIMES"))
        fprintf(stderr, "AG_HEAR_TIMES server: the form and the sound read %.1f ms, the worker's round %.1f ms\n", (th1 - th0) / 1e6, (now_ns() - th1) / 1e6);
    free(pcm);
    if (rc != 0) { send_error(res, 500, why, "server_error"); return; }
    ag_heard h;
    if (ag_heard_from_json(js, jn, &h, why, sizeof(why)) != 0) { free(js); send_error(res, 500, why, "server_error"); return; }
    free(js);
    buf_t all = {0};
    for (int i = 0; i < h.n; i++) b_add(&all, h.lines[i].text, strlen(h.lines[i].text));
    const char *t0 = all.s ? all.s : "";
    size_t tn = all.s ? all.n : 0;
    while (tn && isspace((unsigned char)*t0)) t0++, tn--;
    while (tn && isspace((unsigned char)t0[tn - 1])) tn--;
    jarena *a = jarena_new();
    if (!strcmp(fmt, "text")) {
        ag_http_send(res, 200, "text/plain; charset=utf-8", t0, tn);
    } else if (!strcmp(fmt, "srt") || !strcmp(fmt, "vtt")) {
        const int srt = !strcmp(fmt, "srt");
        buf_t o = {0};
        if (!srt) b_add(&o, "WEBVTT\n\n", 8);
        for (int i = 0; i < h.n; i++) {
            char a0[32], a1[32], head[96];
            time_stamp(a0, sizeof(a0), h.lines[i].t0, srt), time_stamp(a1, sizeof(a1), h.lines[i].t1, srt);
            const int k = srt ? snprintf(head, sizeof(head), "%d\n%s --> %s\n", i + 1, a0, a1) : snprintf(head, sizeof(head), "%s --> %s\n", a0, a1);
            b_add(&o, head, (size_t)k);
            const char *lt = h.lines[i].text;
            while (*lt == ' ') lt++;
            b_add(&o, lt, strlen(lt));
            b_add(&o, "\n\n", 2);
        }
        ag_http_send(res, 200, srt ? "application/x-subrip; charset=utf-8" : "text/vtt; charset=utf-8", o.s ? o.s : "", o.s ? o.n : 0);
        free(o.s);
    } else {
        const int verbose = !strcmp(fmt, "verbose_json");
        jv *o = jv_map(a), *segs = jv_list(a);
        for (int i = 0; i < h.n; i++) {
            jv *g = jv_map(a);
            jv_set(a, g, "id", jv_int(a, i));
            jv_set(a, g, "start", jv_float(a, (double)h.lines[i].t0 / 100.0));
            jv_set(a, g, "end", jv_float(a, (double)h.lines[i].t1 / 100.0));
            jv_set(a, g, "text", jv_str(a, h.lines[i].text, strlen(h.lines[i].text)));
            if (verbose) jv_set(a, g, "no_speech_prob", jv_float(a, h.lines[i].no_speech));
            jv_push(a, segs, g);
        }
        if (verbose) jv_set(a, o, "task", jv_str(a, translate ? "translate" : "transcribe", translate ? 9 : 10));
        jv_set(a, o, "text", jv_str(a, t0, tn));
        const char *lname = ag_hear_language_name(h.language);
        jv_set(a, o, "language", jv_str(a, lname, strlen(lname)));
        jv_set(a, o, "duration", jv_float(a, h.duration));
        jv_set(a, o, "segments", segs);
        send_json(res, 200, a, o);
    }
    jarena_free(a);
    free(all.s);
    ag_heard_free(&h);
}

#define TEST_WRITE 32
#define TEST_READ_SECONDS 180.0
#define TEST_WRITE_WPS 10.0

static pthread_mutex_t test_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    srv_t *S;
    int slot, n_ids, failed, written;
    int read_at_limit;
    double read_s, write_wps;
    pthread_barrier_t *all_read;
    char why[512];
} test_one_t;

typedef struct {
    srv_t *S;
    long rid;
    int done, read_at;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} read_watch_t;

static void *read_watch(void *ud) {
    read_watch_t *w = ud;
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += (time_t)TEST_READ_SECONDS;
    pthread_mutex_lock(&w->mu);
    int over = 0;
    while (!w->done && !over) over = pthread_cond_timedwait(&w->cv, &w->mu, &until) != 0 && !w->done;
    pthread_mutex_unlock(&w->mu);
    if (!over || w->rid < 0) return NULL;
    int done = 0, total = 0;
    if (ag_supervisor_read_so_far(w->S->sv, w->rid, &done, &total) == 0 && done > 0 && done < total) {
        w->read_at = done;
        ag_supervisor_cancel(w->S->sv, w->rid);
    }
    return NULL;
}

static int emit_none(int kind, const char *s, size_t n, void *ud) {
    (void)kind, (void)s, (void)n, (void)ud;
    return 0;
}

static size_t test_line(char *out, size_t n, int slot, int ln) {
    return (size_t)snprintf(out, n, "Conversation %d, line %d: the river carries %d stones past mill %d, and the miller counts %d of them.\n",
                            slot, ln, (ln * 7 + slot * 13) % 997, ln % 31, (ln * 3 + slot) % 101);
}

static void *test_one_main(void *ud) {
    test_one_t *t = ud;
    srv_t *S = t->S;
    char why[512];
    of_the_test = 1;
    if (enter(S, why, sizeof(why)) != 0) {
        t->failed = 1;
        snprintf(t->why, sizeof(t->why), "%s", why);
        if (t->all_read) pthread_barrier_wait(t->all_read);
        return NULL;
    }
    const ag_model *m = ag_supervisor_model(S->sv);
    buf_t text = {0};
    char line[256];
    int ln = 0, n = 0;
    for (; ln < 64; ln++) { const size_t l = test_line(line, sizeof(line), t->slot, ln); b_add(&text, line, l); }
    const int per64 = ag_tokenize(m, text.s, text.n, 1, NULL, 0, why, sizeof(why));
    const int lines = per64 > 0 ? (int)((double)t->n_ids / per64 * 64 * 1.05) + 64 : 64;
    for (; ln < lines; ln++) { const size_t l = test_line(line, sizeof(line), t->slot, ln); b_add(&text, line, l); }
    while ((n = ag_tokenize(m, text.s, text.n, 1, NULL, 0, why, sizeof(why))) > 0 && n < t->n_ids)
        for (int k = 0; k < 256; k++, ln++) { const size_t l = test_line(line, sizeof(line), t->slot, ln); b_add(&text, line, l); }
    prompt_t pp = {0};
    if (n > 0) {
        pp.ids = malloc(sizeof(int32_t) * (size_t)n);
        ag_tokenize(m, text.s, text.n, 1, pp.ids, n, why, sizeof(why));
        pp.n_ids = t->n_ids;
    }
    free(text.s);
    if (!pp.ids) {
        leave(S);
        t->failed = 1;
        snprintf(t->why, sizeof(t->why), "its words could not be made: %.400s", why);
        if (t->all_read) pthread_barrier_wait(t->all_read);
        return NULL;
    }
    ag_sampling sp;
    ag_sampling_defaults(&sp, m);
    jarena *a = jarena_new();
    for (int phase = 0; phase < 2; phase++) {
        chatp_t cp;
        char cw[256];
        chatp_open(S, a, NULL, &pp, 0, 1, 0, NULL, &cp, cw, sizeof(cw));
        result_t rs;
        read_watch_t w = {.S = S, .rid = -1};
        pthread_t wt;
        int watching = 0;
        if (!phase) {
            pthread_mutex_init(&w.mu, NULL);
            pthread_cond_init(&w.cv, NULL);
            test_rid_out = &w.rid;
            watching = pthread_create(&wt, NULL, read_watch, &w) == 0;
        }
        run(S, &pp, phase ? TEST_WRITE : 1, &sp, &cp, emit_none, NULL, &rs);
        if (!phase) {
            test_rid_out = NULL;
            pthread_mutex_lock(&w.mu);
            w.done = 1;
            pthread_cond_signal(&w.cv);
            pthread_mutex_unlock(&w.mu);
            if (watching) pthread_join(wt, NULL);
            pthread_mutex_destroy(&w.mu);
            pthread_cond_destroy(&w.cv);
        }
        if (!phase && w.read_at > 0) {
            t->read_at_limit = w.read_at;
            t->read_s = (double)(now_ns() - rs.t0) / 1e9;
            chatp_close(&cp);
            free(rs.out_ids);
            if (t->all_read) pthread_barrier_wait(t->all_read);
            break;
        }
        if (rs.ended_by == AG_SUP_FAILED && !t->failed) {
            t->failed = 1;
            snprintf(t->why, sizeof(t->why), "%s", rs.words[0] ? rs.words : "it failed");
        } else if (!phase) {
            t->read_s = (double)(rs.t_first - rs.t0) / 1e9;
        } else {
            t->written = rs.completion;
            const double ws = (double)(rs.t_end - rs.t_first) / 1e9;
            t->write_wps = rs.completion > 1 && ws > 0 ? (rs.completion - 1) / ws : 0;
        }
        chatp_close(&cp);
        free(rs.out_ids);
        if (!phase && t->all_read) pthread_barrier_wait(t->all_read);
    }
    leave(S);
    prompt_free(&pp);
    jarena_free(a);
    return NULL;
}

typedef struct {
    int ctx, slots, passed, placed;
    int read_at_limit;
    double read_s, write_wps;
    size_t card_peak, card_total;
    char why[600];
} round_t;

static void test_round(srv_t *S, round_t *rd) {
    pthread_mutex_lock(&S->mu);
    const int ready = S->state == ST_READY && S->sv;
    const int slots = ready ? ag_supervisor_slots(S->sv) : 0, ctx = ready ? ag_supervisor_place(S->sv)->n_ctx : 0;
    char bus[32] = "";
    if (ready) snprintf(bus, sizeof(bus), "%s", ag_supervisor_place(S->sv)->card_bus);
    pthread_mutex_unlock(&S->mu);
    rd->ctx = ctx, rd->slots = slots, rd->placed = 1;
    if (!ready) { snprintf(rd->why, sizeof(rd->why), "it was unloaded before its test"); return; }
    struct { size_t peak, total; } sm = {0, 0};
    peak_t pk;
    const int sampling = peak_begin(&pk, bus) == 0;
    test_one_t *ts = calloc((size_t)slots, sizeof(*ts));
    pthread_t *th = calloc((size_t)slots, sizeof(*th));
    pthread_barrier_t all_read;
    pthread_barrier_init(&all_read, NULL, (unsigned)slots);
    for (int i = 0; i < slots; i++) {
        ts[i].S = S, ts[i].slot = i, ts[i].n_ids = ctx - TEST_WRITE - 8, ts[i].all_read = &all_read;
        pthread_create(&th[i], NULL, test_one_main, &ts[i]);
    }
    int failed = 0;
    rd->write_wps = 1e9;
    for (int i = 0; i < slots; i++) {
        pthread_join(th[i], NULL);
        if (ts[i].failed) { if (!failed) snprintf(rd->why, sizeof(rd->why), "a conversation failed: %s", ts[i].why); failed++; continue; }
        if (ts[i].read_s > rd->read_s) rd->read_s = ts[i].read_s;
        if (ts[i].read_at_limit > rd->read_at_limit) rd->read_at_limit = ts[i].read_at_limit;
        if (ts[i].write_wps < rd->write_wps) rd->write_wps = ts[i].write_wps;
    }
    if (rd->write_wps > 1e8) rd->write_wps = 0;
    pthread_barrier_destroy(&all_read);
    size_t first = 0;
    if (sampling && peak_end(&pk, &first, &sm.peak, &sm.total, NULL) != 0) sm.peak = sm.total = 0;
    rd->card_peak = sm.peak, rd->card_total = sm.total;
    free(ts), free(th);
    const size_t limit = sm.total - sm.total / 20;
    if (failed) return;
    if (!sm.total) { snprintf(rd->why, sizeof(rd->why), "the card's memory could not be read (NVML), so its use could not be measured"); return; }
    if (sm.total && sm.peak > limit)
        snprintf(rd->why, sizeof(rd->why), "it held %.1f GB of the graphics card at the most, %.1f GB over what may be used (a twentieth of the card "
                 "kept free)", sm.peak / 1e9, (sm.peak - limit) / 1e9);
    else if (rd->read_at_limit > 0)
        snprintf(rd->why, sizeof(rd->why), "it had read %d of its %d tokens at three minutes, its reading stopped there", rd->read_at_limit,
                 ctx - TEST_WRITE - 8);
    else if (rd->read_s > TEST_READ_SECONDS)
        snprintf(rd->why, sizeof(rd->why), "reading a whole conversation took %.0f s, %.0f s over the three minutes", rd->read_s, rd->read_s - TEST_READ_SECONDS);
    else if (rd->write_wps < TEST_WRITE_WPS)
        snprintf(rd->why, sizeof(rd->why), "it wrote %.1f words a second at a conversation's far end, under the 10 a person can wait for", rd->write_wps);
    else rd->passed = 1;
}

static int test_step_down(const round_t *rd) {
    if (rd->placed && rd->read_at_limit > 0) {
        int next = ((int)(rd->read_at_limit * 0.95) + TEST_WRITE + 8) / 4096 * 4096;
        if (next >= rd->ctx) next = rd->ctx - 4096;
        return next;
    }
    double f = 0.75;
    if (rd->placed && !rd->passed && rd->read_s > TEST_READ_SECONDS) f = TEST_READ_SECONDS / rd->read_s * 0.9;
    if (f > 0.9) f = 0.9;
    int next = (int)(rd->ctx * f) / 4096 * 4096;
    if (next >= rd->ctx) next = rd->ctx - 4096;
    return next;
}

static void test_unload(srv_t *S) {
    pthread_mutex_lock(&S->mu);
    while (S->state == ST_READY && S->active > 0) {
        pthread_mutex_unlock(&S->mu);
        usleep(50000);
        pthread_mutex_lock(&S->mu);
    }
    if (S->state == ST_READY) do_unload_locked(S);
    drop_warm_locked(S, "it is tested");
    pthread_mutex_unlock(&S->mu);
}

static jv *round_json(jarena *a, const round_t *rd) {
    jv *o = jv_map(a);
    jv_set(a, o, "context_size", jv_int(a, rd->ctx));
    jv_set(a, o, "slots", jv_int(a, rd->slots));
    jv_set(a, o, "passed", jv_bool(rd->passed));
    if (rd->placed && rd->read_s > 0) {
        jv_set(a, o, "read_seconds", jv_float(a, (double)(long long)(rd->read_s * 10 + 0.5) / 10));
        jv_set(a, o, "write_words_per_second", jv_float(a, (double)(long long)(rd->write_wps * 10 + 0.5) / 10));
    }
    if (rd->card_total) {
        jv_set(a, o, "card_peak", jv_int(a, (long long)rd->card_peak));
        jv_set(a, o, "card_total", jv_int(a, (long long)rd->card_total));
    }
    if (rd->why[0]) jv_set(a, o, "why", jv_str(a, rd->why, strlen(rd->why)));
    return o;
}

static void test_say(ag_http_res *res, int stream, jarena *a, jv *o) {
    if (!stream) return;
    size_t n = 0;
    const char *s = jv_dump(a, o, &n);
    sse_data(res, s, n);
}

static void test_keep(server_t *SV, srv_t *S, jarena *a, size_t held, int own_ctx) {
    jv *c = ag_library_card_settings(SV->lib, a, S->e.name);
    if (!c) c = jv_map(a);
    const ag_worker_config *w = &S->cfg.worker;
    jv_set(a, c, "context_size", jv_int(a, w->n_ctx));
    if (own_ctx) jv_set(a, c, "context_own", jv_bool(1));
    else jv_del(c, "context_own");
    jv_set(a, c, "slots", jv_int(a, w->n_slots > 0 ? w->n_slots : 1));
    jv_set(a, c, "cache_bits", jv_int(a, w->cache_bits == 16 ? 16 : 8));
    if (w->loops > 0) jv_set(a, c, "loops", jv_int(a, w->loops));
    else jv_del(c, "loops");
    if (w->self_spec) jv_set(a, c, "self_speculation", jv_bool(1));
    else jv_del(c, "self_speculation");
    jv_set(a, c, "placement", jv_str(a, placement_word(w->placement), strlen(placement_word(w->placement))));
    jv_set(a, c, "keep", jv_bool(1));
    if (held) jv_set(a, c, "card_bytes", jv_int(a, (long long)held));
    char why[512];
    if (ag_library_card_write(SV->lib, S->e.name, S->e.name, c, why, sizeof(why)) != 0)
        fprintf(stderr, "aigearbox: the tested settings of %s could not be kept on its card: %s\n", S->id, why);
}

static void keep_off(server_t *SV, const char *name) {
    jarena *a = jarena_new();
    jv *c = ag_library_card_settings(SV->lib, a, name);
    const jv *kp = c ? jv_get(c, "keep") : NULL;
    if (kp && kp->t == J_BOOL && kp->u.b) {
        jv_set(a, c, "keep", jv_bool(0));
        char why[512];
        if (ag_library_card_write(SV->lib, name, name, c, why, sizeof(why)) != 0)
            fprintf(stderr, "aigearbox: %s is let go of but its card still keeps it: %s\n", name, why);
    }
    jarena_free(a);
}

static int lips_test(srv_t *S, char *why, size_t why_len) {
    const int w = 512, h = 384, n = 16, rate = 16000, ns = rate * 64 / 100;
    const size_t one = (size_t)w * (size_t)h * 3;
    unsigned char *rgb = malloc(one * (size_t)n), *film = NULL, *mp4 = NULL;
    unsigned char *wav = malloc(44 + (size_t)ns * 2);
    size_t fl = 0, len = 0;
    char err[400] = "";
    int rc = -1;
    if (!rgb || !wav) { free(rgb), free(wav); snprintf(why, why_len, "no memory for the test's shot"); return -1; }
    memset(rgb, 150, one * (size_t)n);
    const unsigned data = (unsigned)ns * 2u, v[] = {36 + data, 16, 0x00010001u, (unsigned)rate, (unsigned)rate * 2u, 0x00100002u, data};
    memcpy(wav, "RIFF", 4), memcpy(wav + 4, &v[0], 4), memcpy(wav + 8, "WAVEfmt ", 8), memcpy(wav + 16, &v[1], 20), memcpy(wav + 36, "data", 4), memcpy(wav + 40, &v[6], 4);
    for (int i = 0; i < ns; i++) {
        const int16_t x = (int16_t)(6000.0f * sinf(2.0f * 3.14159265f * 180.0f * (float)i / (float)rate));
        memcpy(wav + 44 + 2 * (size_t)i, &x, 2);
    }
    const char *const in[] = {"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x384", "-r", "25", NULL};
    const char *const out[] = {"-c:v", "libx264", "-pix_fmt", "yuv420p", "-f", "mp4", NULL};
    if (ag_ffmpeg_run_ex(rgb, one * (size_t)n, in, out, "mp4", &film, &fl, err, sizeof(err), why, why_len) != 0) snprintf(why, why_len, "the test's shot could not be written: %.300s", err);
    else {
        const ag_lips_ask ask = {.film = film, .film_len = fl, .voice = wav, .voice_len = 44 + (size_t)ns * 2, .seed = 42, .test = 1};
        rc = ag_supervisor_lips(S->sv, &ask, &mp4, &len, why, why_len);
        if (rc == 0 && !len) rc = -1, snprintf(why, why_len, "it made no film");
    }
    free(rgb), free(wav), free(film), free(mp4);
    return rc;
}

static void sound_test(server_t *SV, srv_t *S, ag_http_res *res, jarena *a) {
    char why[1536] = "";
    const char *kind = S->lipsyncs ? "syncs lips" : S->separates ? "separates songs" : S->films ? "films" : S->composes ? "composes" : S->paints ? "paints" : S->speaks ? "speaks" : "hears";
    if (enter(S, why, sizeof(why)) != 0) {
        char w[1700];
        snprintf(w, sizeof(w), "\"%s\" could not be placed: %s", S->id, why);
        send_error(res, 409, w, "invalid_request_error");
        return;
    }
    char bus[32] = "";
    pthread_mutex_lock(&S->mu);
    if (S->sv) snprintf(bus, sizeof(bus), "%s", ag_supervisor_place(S->sv)->card_bus);
    pthread_mutex_unlock(&S->mu);
    peak_t pk;
    const int have0 = peak_begin(&pk, bus) == 0;
    const long long t0 = now_ns();
    int rc = -1;
    if (S->speaks) {
        ag_speak_ask ask = {0};
        ask.speed = 1;
        ask.seed = 42;
        ag_spoken out = {0};
        rc = ag_supervisor_speak(S->sv, ag_speak_test_text(S->e.file), &ask, &out, why, sizeof(why));
        if (rc == 0 && out.n <= 0) rc = -1, snprintf(why, sizeof(why), "it said nothing");
        ag_spoken_free(&out);
    } else if (S->hears) {
        const int ns = ag_hear_family_test_samples(S->hear_family);
        float *silence = calloc((size_t)ns, sizeof(float));
        ag_hear_ask ask = {0};
        snprintf(ask.language, sizeof(ask.language), "en");
        char *heard = NULL;
        size_t hl = 0;
        rc = silence ? ag_supervisor_hear(S->sv, silence, ns, &ask, &heard, &hl, why, sizeof(why)) : (snprintf(why, sizeof(why), "no memory for the test's silence"), -1);
        free(heard), free(silence);
    } else if (S->paints) {
        ag_paint_ask ask = {0};
        ask.steps = 1, ask.seed = 42;
        ag_painted out = {0};
        rc = ag_supervisor_paint(S->sv, "a small blue square on white", &ask, &out, why, sizeof(why));
        if (rc == 0 && !out.rgb) rc = -1, snprintf(why, sizeof(why), "it made no picture");
        ag_painted_free(&out);
    } else if (S->composes) {
        ag_compose_ask ask = {0};
        ask.seconds = 30, ask.seed = 42;
        ag_composed out = {0};
        rc = ag_supervisor_compose(S->sv, "a calm piano", &ask, &out, why, sizeof(why));
        if (rc == 0 && out.n <= 0) rc = -1, snprintf(why, sizeof(why), "it made no sound");
        ag_composed_free(&out);
    } else if (S->separates) {
        const int n = AG_SEPARATE_RATE * 10;
        float *song = malloc(sizeof(float) * 2 * (size_t)n), *parts = NULL;
        int np = 0;
        for (int i = 0; song && i < n; i++) {
            const float t = (float)i / AG_SEPARATE_RATE;
            song[i] = song[n + i] = 0.2f * sinf(2.0f * 3.14159265f * 220.0f * t) + 0.1f * sinf(2.0f * 3.14159265f * 330.0f * t);
        }
        char names[256];
        rc = song ? ag_supervisor_separate(S->sv, song, n, 0, &parts, &np, names, sizeof(names), why, sizeof(why)) : (snprintf(why, sizeof(why), "no memory for the test's song"), -1);
        if (rc == 0 && np <= 0) rc = -1, snprintf(why, sizeof(why), "it gave no parts");
        free(song), free(parts);
    } else if (S->lipsyncs) {
        rc = lips_test(S, why, sizeof(why));
    } else {
        ag_film_ask ask = {0};
        ask.width = 256, ask.height = 256, ask.frames = 9, ask.fps = 24, ask.seed = 42;
        unsigned char *mp4 = NULL;
        size_t len = 0;
        rc = ag_supervisor_film(S->sv, "a small blue square turning slowly on white", &ask, &mp4, &len, why, sizeof(why));
        if (rc == 0 && !len) rc = -1, snprintf(why, sizeof(why), "it made no film");
        free(mp4);
    }
    const double secs = (double)(now_ns() - t0) / 1e9;
    size_t first = 0, most = 0, total = 0;
    const size_t grew = have0 && peak_end(&pk, &first, &most, &total, NULL) == 0 && most > first ? most - first : 0;
    pthread_mutex_lock(&S->mu);
    const ag_place *pl = S->sv ? ag_supervisor_place(S->sv) : NULL;
    const size_t held = (pl ? (pl->card_held > pl->card_bytes ? pl->card_held : pl->card_bytes) : 0) + (pl ? grew : 0), ram = pl ? pl->ram_bytes : 0;
    if (rc == 0) S->owed = 0;
    pthread_mutex_unlock(&S->mu);
    leave(S);
    jv *o = jv_map(a);
    jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
    char words[1700];
    if (rc != 0) {
        pthread_mutex_lock(&S->mu);
        if (S->state == ST_READY) {
            S->want_unload = 1;
            if (S->active == 0) do_unload_locked(S);
        }
        pthread_mutex_unlock(&S->mu);
        snprintf(words, sizeof(words), "not ready: its first job failed: %s", why);
        jv_set(a, o, "passed", jv_bool(0));
    } else {
        test_keep(SV, S, a, held + ram, 0);
        if (ram)
            snprintf(words, sizeof(words), "ready: it %s here, its first job done in %.1f s, holding %.1f GB of your graphics card and %.1f GB "
                     "of the computer's memory, which the card reads there (slower: the card has no room for all of it)", kind, secs,
                     (double)held / 1e9, (double)ram / 1e9);
        else
            snprintf(words, sizeof(words), "ready: it %s here, its first job done in %.1f s, holding %.1f GB of your graphics card", kind, secs,
                     (double)held / 1e9);
        jv_set(a, o, "passed", jv_bool(1));
    }
    jv_set(a, o, "card_bytes", jv_int(a, (long long)held));
    jv_set(a, o, "ram_bytes", jv_int(a, (long long)ram));
    jv_set(a, o, "seconds", jv_float(a, secs));
    jv_set(a, o, "words", jv_str(a, words, strlen(words)));
    send_json(res, rc == 0 ? 200 : 409, a, o);
}

typedef struct {
    round_t first, last;
    int passed, conflict, sized_out;
    char why[1536];
} test_pass_t;

static void test_pass(server_t *SV, srv_t *S, const char *model, asked_t q, int own, int stream, int *begun, ag_http_res *res, jarena *a,
                      jv *rounds, test_pass_t *t) {
    memset(t, 0, sizeof(*t));
    if (!own && !q.set_ctx) {
        const struct gguf_context *g = facts_of(S->e.file);
        char dk[160];
        snprintf(dk, sizeof(dk), "%s.decision.type", g_str(g, "general.architecture"));
        if (g && !strcmp(g_str(g, dk), "pplx-decider")) q.w.n_ctx = S->e.n_ctx > 0 ? S->e.n_ctx : 8192, q.set_ctx = 1;
    }
    if (!own && !q.set_ctx) {
        char extra[32], mem_extra[32];
        mosaic_extra(SV, S, extra);
        mosaic_memory_extra(SV, S, mem_extra);
        char *argv[12] = {"aigearbox", "settings", (char *)model, "--models", SV->cfg.models, "--json", NULL};
        if (!SV->cfg.models[0]) argv[3] = "--json", argv[4] = NULL;
        if (extra[0]) {
            int c = 0;
            while (argv[c]) c++;
            argv[c++] = "--card-extra", argv[c++] = extra, argv[c] = NULL;
            if (mem_extra[0] && strcmp(mem_extra, "0") != 0) argv[c++] = "--memory-extra", argv[c++] = mem_extra, argv[c] = NULL;
        }
        buf_t out = {0};
        const int code = run_self(argv, &out);
        char w2[256];
        jv *sj = code == 0 && out.s ? jv_from_json(a, out.s, out.n, w2, sizeof(w2)) : NULL;
        free(out.s);
        const jv *adv = jv_get(sj, "advanced"), *safe = jv_get(sj, "safe");
        for (size_t i = 0; adv && adv->t == J_LIST && i < adv->u.l.n; i++) {
            double v;
            if (str_is(jv_get(adv->u.l.a[i], "key"), "context_size") && num_of(jv_get(adv->u.l.a[i], "max"), &v)) q.w.n_ctx = (int)v, q.set_ctx = 1;
        }
        char ttl[160];
        title_of(SV, &S->e, ttl, sizeof(ttl));
        const int own_ctx = ag_offer_ctx(ttl);
        if (q.set_ctx && own_ctx > 0 && q.w.n_ctx > own_ctx) q.w.n_ctx = own_ctx;
        double sv2;
        if (q.set_ctx && num_of(jv_get(safe, "context_size"), &sv2) && sv2 > 0 && (int)(1.1 * sv2) / 4096 * 4096 < q.w.n_ctx)
            q.w.n_ctx = (int)(1.1 * sv2) / 4096 * 4096;
        const jv *sp = jv_get(safe, "placement");
        if (!q.set_place && is_str(sp)) q.w.placement = str_is(sp, "card") ? AG_PLACE_CARD : AG_PLACE_CARD_MEMORY, q.set_place = 1;
        if (!q.set_slots) q.w.n_slots = 1, q.set_slots = 1;
        if (!q.set_ctx) {
            snprintf(t->why, sizeof(t->why), "%s", is_str(jv_get(sj, "why")) ? jv_get(sj, "why")->u.s.s : "too big for this computer");
            t->sized_out = 1;
            return;
        }
    }
    round_t first = {0}, last = {0};
    int passed = 0, conflict = 0, fail_ctx = 0;
    if (stream && !*begun) ag_http_stream_begin(res, 200, "text/event-stream", NULL), *begun = 1;
    double fail_read = 0;
    for (int round = 0; round < 12; round++) {
        round_t rd = {0};
        rd.ctx = q.set_ctx ? q.w.n_ctx : S->cfg.worker.n_ctx;
        rd.slots = q.set_slots ? q.w.n_slots : S->cfg.worker.n_slots;
        const int pst = place_asked(S, &q, rd.why, sizeof(rd.why));
        if (pst == 409) { conflict = 1; snprintf(t->why, sizeof(t->why), "%s", rd.why); break; }
        if (pst == 0) test_round(S, &rd);
        jv *line = round_json(a, &rd);
        jv_push(a, rounds, line);
        jv *say = jv_map(a);
        jv_set(a, say, "status", jv_str(a, rd.passed ? "passed" : "not passed", rd.passed ? 6 : 10));
        jv_set(a, say, "round", line);
        test_say(res, stream, a, say);
        if (!round) first = rd;
        last = rd;
        if (rd.passed) { passed = 1; break; }
        fail_ctx = rd.ctx, fail_read = rd.read_s;
        if (rd.read_at_limit > 0) fail_ctx = rd.read_at_limit + TEST_WRITE + 8, fail_read = TEST_READ_SECONDS;
        if (pst == 0) test_unload(S);
        const int next = test_step_down(&rd);
        if (next < 4096) break;
        q.w.n_ctx = next, q.set_ctx = 1;
    }
    if (passed && !own && !conflict && fail_ctx > last.ctx + 4096 && last.read_s > 0 && last.read_s < 0.75 * TEST_READ_SECONDS) {
        const double T = 0.92 * TEST_READ_SECONDS, c1 = last.ctx, t1 = last.read_s, c2 = fail_ctx, t2 = fail_read;
        double target = c1 * T / t1;
        if (t2 > t1 && c2 > c1) {
            const double qa = (t1 * c2 * c2 - t2 * c1 * c1) / (c1 * c2 * (c2 - c1)), qb = (t1 - qa * c1) / (c1 * c1);
            if (qb > 0) target = (-qa + sqrt(qa * qa + 4 * qb * T)) / (2 * qb);
            else if (qa > 0) target = T / qa;
        }
        int up = (int)target / 4096 * 4096;
        if (up >= fail_ctx) up = (fail_ctx - 4096) / 4096 * 4096;
        if (up > last.ctx) {
            const round_t kept = last;
            test_unload(S);
            round_t rd = {0};
            rd.ctx = up, rd.slots = kept.slots;
            q.w.n_ctx = up, q.set_ctx = 1;
            if (place_asked(S, &q, rd.why, sizeof(rd.why)) == 0) test_round(S, &rd);
            jv *line = round_json(a, &rd);
            jv_push(a, rounds, line);
            jv *say = jv_map(a);
            jv_set(a, say, "status", jv_str(a, rd.passed ? "passed" : "not passed", rd.passed ? 6 : 10));
            jv_set(a, say, "round", line);
            test_say(res, stream, a, say);
            if (rd.passed) {
                last = rd;
            } else {
                test_unload(S);
                q.w.n_ctx = kept.ctx;
                char w2[512];
                if (place_asked(S, &q, w2, sizeof(w2)) != 0) passed = 0, snprintf(last.why, sizeof(last.why), "%s", w2);
                else last = kept;
            }
        }
    }
    t->first = first, t->last = last, t->passed = passed, t->conflict = conflict;
}

static int thinks_without_reading(const server_t *SV, const char *name) {
    return (holds(SV, name, 0) || holds(SV, name, 1)) && !holds(SV, name, 2);
}

static int pictures_on_card(server_t *SV, const char *name, int on) {
    jarena *a = jarena_new();
    jv *c = ag_library_card_settings(SV->lib, a, name);
    if (!c) c = jv_map(a);
    if (on) jv_del(c, "pictures");
    else jv_set(a, c, "pictures", jv_bool(0));
    char why[512];
    const int rc = ag_library_card_write(SV->lib, name, name, c, why, sizeof(why));
    if (rc != 0) fprintf(stderr, "aigearbox: %s's pictures could not be set on its card: %s\n", name, why);
    jarena_free(a);
    return rc;
}

static void test_door(server_t *SV, const ag_http_req *req, ag_http_res *res) {
    jarena *a = jarena_new();
    char why[1536];
    jv *r = body_of(a, req);
    const jv *model = r ? jv_get(r, "model") : NULL;
    if (!is_str(model) || !model->u.s.n) { send_error(res, 400, "the request names no \"model\"", "invalid_request_error"); jarena_free(a); return; }
    srv_t *S = model_for(SV, model->u.s.s);
    if (!S) {
        snprintf(why, sizeof(why), "model \"%s\" not found. To see available models, call GET /v1/models", model->u.s.s);
        send_error(res, 404, why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    if (S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs) {
        sound_test(SV, S, res, a);
        jarena_free(a);
        return;
    }
    asked_t q;
    const int st = asked_of(r, &q, why, sizeof(why));
    if (st) { send_error(res, st, why, "invalid_request_error"); jarena_free(a); return; }
    const jv *ov = jv_get(r, "own"), *sv = jv_get(r, "stream");
    const int own = ov && ov->t == J_BOOL && ov->u.b, stream = !(sv && sv->t == J_BOOL && !sv->u.b);
    pthread_mutex_lock(&test_mu);
    const jv *agv = jv_get(r, "again");
    const int again = agv && agv->t == J_BOOL && agv->u.b;
    srv_t *const used = S;
    const ag_worker_config was = S->cfg.worker;
    if (again) {
        pthread_mutex_lock(&S->mu);
        S->testing = 1;
        while (S->state == ST_PLACING) pthread_cond_wait(&S->cv, &S->mu);
        pthread_mutex_unlock(&S->mu);
        test_unload(S);
    }
    int begun = 0, text_only = 0;
    jv *rounds = jv_list(a);
    test_pass_t t;
    test_pass(SV, S, model->u.s.s, q, own, stream, &begun, res, a, rounds, &t);
    if (!t.passed && !t.conflict && !own && S->sees && thinks_without_reading(S->SV, S->id)) {
        const test_pass_t with_pictures = t;
        char name[256];
        snprintf(name, sizeof(name), "%s", S->id);
        test_unload(S);
        if (pictures_on_card(SV, name, 0) == 0) {
            srv_t *S2 = model_for(SV, name);
            if (S2 && !S2->sees) {
                test_pass(SV, S2, name, q, own, stream, &begun, res, a, rounds, &t);
                if (t.passed) S = S2, text_only = 1;
            }
            if (!text_only) {
                if (S2) test_unload(S2);
                pictures_on_card(SV, name, 1);
                srv_t *S3 = model_for(SV, name);
                if (S3) S = S3;
                t = with_pictures;
            }
        }
    }
#define TESTED_AGAIN(ok) do { if (again) { pthread_mutex_lock(&used->mu); if (!(ok) && used->state == ST_UNLOADED) used->cfg.worker = was; used->testing = 0; pthread_cond_broadcast(&used->cv); pthread_mutex_unlock(&used->mu); } } while (0)
    if (t.sized_out && !begun) {
        TESTED_AGAIN(0);
        pthread_mutex_unlock(&test_mu);
        send_error(res, 400, t.why, "invalid_request_error");
        jarena_free(a);
        return;
    }
    const round_t first = t.first, last = t.last;
    const int passed = t.passed, conflict = t.conflict;
    snprintf(why, sizeof(why), "%s", t.why);
    jv *o = jv_map(a);
    jv_set(a, o, "model", jv_str(a, S->id, strlen(S->id)));
    jv_set(a, o, "rounds", rounds);
    char words[900];
    int status = 200;
    if (conflict) {
        status = 409;
        snprintf(words, sizeof(words), "%.800s", why);
    } else if (passed && (!own || last.ctx == first.ctx)) {
        test_keep(SV, S, a, 0, own && q.set_ctx);
        jv_set(a, o, "passed", jv_bool(1));
        jv_set(a, o, "context_size", jv_int(a, last.ctx));
        jv_set(a, o, "slots", jv_int(a, last.slots));
        jv_set(a, o, "pictures", jv_bool(S->sees));
        snprintf(words, sizeof(words), "ready: it keeps up to %d words of a conversation in mind%s, reads one whole in %.0f s and writes %.0f "
                 "words a second at its end, holding %.1f GB of your graphics card at the most%s", last.ctx,
                 last.slots > 1 ? " for each of its conversations" : "", last.read_s, last.write_wps, last.card_peak / 1e9,
                 text_only || S->e.no_pictures ? "; it reads no pictures on this card (its picture part leaves no room), pictures go to the model that reads them" : "");
    } else {
        test_unload(S);
        jv_set(a, o, "passed", jv_bool(0));
        if (passed) {
            jv_set(a, o, "largest_passing_context", jv_int(a, last.ctx));
            snprintf(words, sizeof(words), "your settings do not pass: %s; the largest context that passes is %d", first.why, last.ctx);
        } else if (own) {
            snprintf(words, sizeof(words), "your settings do not pass: %s; no smaller context passes on this computer either", first.why);
        } else {
            snprintf(words, sizeof(words), "too big for this computer: %.800s", t.sized_out ? t.why : last.why[0] ? last.why : "it does not fit");
        }
    }
    jv_set(a, o, "words", jv_str(a, words, strlen(words)));
    const jv *okv = jv_get(o, "passed");
    TESTED_AGAIN(okv && okv->t == J_BOOL && okv->u.b);
#undef TESTED_AGAIN
    pthread_mutex_unlock(&test_mu);
    if (stream) {
        test_say(res, 1, a, o);
        sse_done(res);
    } else if (status != 200) {
        send_error(res, status, words, "invalid_request_error");
    } else {
        send_json(res, 200, a, o);
    }
    jarena_free(a);
}

static void handle(const ag_http_req *req, ag_http_res *res, void *ud) {
    server_t *SV = ud;
    const int get = !strcmp(req->method, "GET"), post = !strcmp(req->method, "POST");
    if (!strcmp(req->path, "/readyz") || !strcmp(req->path, "/healthz")) {
        ag_http_send(res, 200, "", "", 0);
    } else if (!strcmp(req->path, "/aigearbox/cards") && get) {
        own_door(SV, req, res, "cards");
    } else if (!strcmp(req->path, "/aigearbox/check") && post) {
        own_door(SV, req, res, "check");
    } else if (!strcmp(req->path, "/aigearbox/suggest") && post) {
        own_door(SV, req, res, "suggest");
    } else if (!strcmp(req->path, "/aigearbox/settings") && post) {
        own_door(SV, req, res, "settings");
    } else if (!strcmp(req->path, "/aigearbox/test") && post) {
        test_door(SV, req, res);
    } else if (!strcmp(req->path, "/aigearbox/options") && post) {
        own_door(SV, req, res, "options");
    } else if (!strcmp(req->path, "/aigearbox/positions") && get) {
        positions_door(SV, req, res, 0);
    } else if (!strcmp(req->path, "/aigearbox/position") && post) {
        positions_door(SV, req, res, 1);
    } else if (!strcmp(req->path, "/aigearbox/licences") && get) {
        jarena *a = jarena_new();
        jv *o = ag_licences_json(a, SV->cfg.models, SV->lib);
        send_json(res, 200, a, o);
        jarena_free(a);
    } else if (!strcmp(req->path, "/aigearbox/limitations") && get) {
        limitations_door(SV, res);
    } else if (!strcmp(req->path, "/aigearbox/licence") && post) {
        jarena *a = jarena_new();
        jv *r = body_of(a, req);
        const jv *m = r ? jv_get(r, "model") : NULL, *ok = r ? jv_get(r, "accept") : NULL;
        char nm[512] = "", why[700] = "";
        ag_entry e;
        if (!name_of(m, nm, sizeof(nm)) || !ok || ok->t != J_BOOL) send_error(res, 400, "the request names \"model\" and \"accept\" (true or false)", "invalid_request_error");
        else if (ag_library_find(SV->lib, nm, &e) != 0) {
            snprintf(why, sizeof(why), "AIGearbox holds no model called %s", nm);
            send_error(res, 404, why, "invalid_request_error");
        } else if (ag_licence_accept(SV->cfg.models, e.name, ok->u.b, why, sizeof(why)) != 0) send_error(res, 400, why, "invalid_request_error");
        else {
            fprintf(stderr, "aigearbox: %s\n", why);
            jv *o = ag_licences_json(a, SV->cfg.models, SV->lib);
            jv_set(a, o, "words", jv_str(a, why, strlen(why)));
            send_json(res, 200, a, o);
        }
        jarena_free(a);
    } else if (!strcmp(req->path, "/aigearbox/tools") && get) {
        tools_door(SV, res);
    } else if (!strncmp(req->path, "/aigearbox/run/", 15) && post) {
        run_door(SV, req, res, req->path + 15);
    } else if (!strcmp(req->path, "/aigearbox/mosaic")) {
        mosaic_door(SV, req, res, post);
    } else if (!strcmp(req->path, "/aigearbox/load") && post) {
        load_door(SV, req, res);
    } else if (!strcmp(req->path, "/v1/models") && get) {
        models_list(SV, res);
    } else if (!strncmp(req->path, "/v1/models/", 11) && (get || !strcmp(req->method, "DELETE"))) {
        char nm[1024];
        path_part(req->path + 11, nm, sizeof(nm));
        if (get) model_show(SV, nm, res);
        else model_delete(SV, nm, res);
    } else if (!strcmp(req->path, "/v1/chat/completions") && post) {
        jarena *a = jarena_new();
        jv *r = body_of(a, req);
        char nm[512] = "";
        const jv *model = r ? jv_get(r, "model") : NULL;
        name_of(model, nm, sizeof(nm));
        if (!strcmp(nm, "agent") || !strcmp(nm, "agent:latest")) { agent_door(SV, r, res); jarena_free(a); return; }
        srv_t *S = r ? model_for(SV, nm) : NULL;
        if (!r) send_error(res, 400, "the request is not JSON", "invalid_request_error");
        else if (!S) {
            char m[700];
            snprintf(m, sizeof(m), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
            send_error(res, 404, m, "invalid_request_error");
        } else if (unload_call(S, r, 1, res)) {
        } else if (licence_refused(SV, S, res)) {
        } else if (S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs) {
            char m[700];
            snprintf(m, sizeof(m), "\"%s\" does not support chat; %s", S->id, sound_door(S));
            send_error(res, 400, m, "invalid_request_error");
        } else if (decision_only(S)) {
            send_error(res, 501, DECISION_NO_TEXT, "not_supported_error");
        } else {
            size_t bl = 0;
            const char *nb = call_fields(a, r, &bl);
            if (nb) {
                ag_http_req q = *req;
                q.body = nb, q.body_len = bl;
                openai_chat(S, &q, res);
            } else {
                openai_chat(S, req, res);
            }
        }
        jarena_free(a);
    } else if (!strcmp(req->path, "/v1/completions") && post) {
        jarena *a = jarena_new();
        jv *r = body_of(a, req);
        char nm[512] = "";
        name_of(r ? jv_get(r, "model") : NULL, nm, sizeof(nm));
        srv_t *S = r ? model_for(SV, nm) : NULL;
        if (!r) send_error(res, 400, "the request is not JSON", "invalid_request_error");
        else if (!S) {
            char m[700];
            snprintf(m, sizeof(m), "model \"%s\" not found. To see available models, call GET /v1/models", nm);
            send_error(res, 404, m, "invalid_request_error");
        } else if (unload_call(S, r, 0, res)) {
        } else if (licence_refused(SV, S, res)) {
        } else {
            size_t bl = 0;
            (void)call_fields(a, r, &bl);
            text_completion(S, r, res);
        }
        jarena_free(a);
    } else if (!strcmp(req->path, "/aigearbox/pull") && post) {
        aigearbox_pull(SV, req, res);
    } else if (!strcmp(req->path, "/aigearbox/copy") && post) {
        aigearbox_copy(SV, req, res);
    } else if (!strcmp(req->path, "/aigearbox/create") && post) {
        aigearbox_create(SV, req, res);
    } else if (!strcmp(req->path, "/aigearbox/requests") && get) {
        requests_door(SV, res);
    } else if (!strcmp(req->path, "/aigearbox/version") && get) {
        const char *v = "{\"version\":\"" AIGEARBOX_VERSION "\"}";
        ag_http_send(res, 200, "application/json", v, strlen(v));
    } else if (!strcmp(req->path, "/aigearbox/card") && (post || !strcmp(req->method, "DELETE"))) {
        card_door(SV, req, res, !post);
    } else if ((!strcmp(req->path, "/v1/systemone") || !strcmp(req->path, "/systemone")) && post) {
        systemone_door(SV, req, res);
    } else if ((!strcmp(req->path, "/v1/embeddings") || !strcmp(req->path, "/embeddings")) && post) {
        embed_door(SV, req, res);
    } else if ((!strcmp(req->path, "/v1/audio/transcriptions") || !strcmp(req->path, "/audio/transcriptions")) && post) {
        hear_door(SV, req, res, 0);
    } else if ((!strcmp(req->path, "/v1/audio/translations") || !strcmp(req->path, "/audio/translations")) && post) {
        hear_door(SV, req, res, 1);
    } else if ((!strcmp(req->path, "/v1/audio/speech") || !strcmp(req->path, "/audio/speech")) && post) {
        speech_door(SV, req, res);
    } else if (((!strcmp(req->path, "/v1/audio/voices") || !strcmp(req->path, "/audio/voices")) && (post || !strcmp(req->method, "GET"))) ||
               ((!strncmp(req->path, "/v1/audio/voices/", 17) || !strncmp(req->path, "/audio/voices/", 14)) &&
                (!strcmp(req->method, "DELETE") || !strcmp(req->method, "GET")))) {
        voices_door(SV, req, res);
    } else if ((!strcmp(req->path, "/v1/images/generations") || !strcmp(req->path, "/images/generations")) && post) {
        picture_door(SV, req, res);
    } else if ((!strcmp(req->path, "/v1/sound-generation") || !strcmp(req->path, "/sound-generation")) && post) {
        music_door(SV, req, res);
    } else if ((!strcmp(req->path, "/v1/audio/separate") || !strcmp(req->path, "/audio/separate")) && post) {
        separate_door(SV, req, res);
    } else if ((!strcmp(req->path, "/v1/video/lip-sync") || !strcmp(req->path, "/video/lip-sync")) && post) {
        lips_door(SV, req, res);
    } else if ((!strcmp(req->path, "/video") || !strcmp(req->path, "/v1/video")) && post) {
        video_door(SV, req, res);
    } else {
        send_error(res, 404, "no such door", "invalid_request_error");
    }
}

static void who_would_free(server_t *SV, const srv_t *S, size_t short_bytes, char *why, size_t why_len) {
    typedef struct { char name[300]; size_t bytes; } held_t;
    held_t held[64];
    int n = 0;
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o && n < 64; o = o->next) {
        if (o == S) continue;
        pthread_mutex_lock(&o->mu);
        if (o->state == ST_READY && o->sv && o->cfg.worker.card == S->cfg.worker.card) {
            snprintf(held[n].name, sizeof(held[n].name), "%s", o->id);
            const ag_place *op = ag_supervisor_place(o->sv);
            held[n++].bytes = op->card_held > op->card_bytes ? op->card_held : op->card_bytes;
        }
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_unlock(&SV->mu);
    if (!n) return;
    size_t k = strlen(why);
    int one = -1;
    for (int i = 0; i < n; i++)
        if (held[i].bytes >= short_bytes && (one < 0 || held[i].bytes < held[one].bytes)) one = i;
    if (one >= 0) {
        snprintf(why + k, why_len - k, "; unloading %s (it holds %.2f GiB of the card) would free the room", held[one].name,
                 (double)held[one].bytes / (1 << 30));
        return;
    }
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && held[j].bytes > held[j - 1].bytes; j--) { held_t t = held[j]; held[j] = held[j - 1]; held[j - 1] = t; }
    size_t sum = 0;
    int m = 0;
    while (m < n && sum < short_bytes) sum += held[m++].bytes;
    if (sum < short_bytes) {
        snprintf(why + k, why_len - k, "; with every model beside it unloaded the card still has not room for it");
        return;
    }
    k += (size_t)snprintf(why + k, why_len - k, "; unloading ");
    for (int i = 0; i < m && k < why_len; i++)
        k += (size_t)snprintf(why + k, why_len - k, "%s%s", i == 0 ? "" : i == m - 1 ? " and " : ", ", held[i].name);
    if (k < why_len) snprintf(why + k, why_len - k, " (they hold %.2f GiB of the card) would free the room", (double)sum / (1 << 30));
}

static int turn_class(const srv_t *S) { return S->hears || S->speaks ? 0 : S->films || S->lipsyncs ? 4 : S->composes ? 3 : S->paints || S->separates ? 2 : 1; }

static int next_up(server_t *SV, const srv_t *S) {
    const long long now = now_ns(), two = (long long)(2 * SV->turn_s * 1e9);
    const srv_t *best = NULL;
    int best_old = 0;
    pthread_mutex_lock(&SV->mu);
    for (const srv_t *o = SV->models; o; o = o->next) {
        if (!o->line_ns || o->cfg.worker.card != S->cfg.worker.card) continue;
        const int old = now - o->line_ns > two;
        int before = !best;
        if (best && old != best_old) before = old;
        else if (best && !old && turn_class(o) != turn_class(best)) before = turn_class(o) < turn_class(best);
        else if (best) before = o->line_ns < best->line_ns;
        if (before) best = o, best_old = old;
    }
    pthread_mutex_unlock(&SV->mu);
    return best == S;
}

static int mosaic_free(server_t *SV, srv_t *S) {
    srv_t *pick = NULL;
    long long pick_used = 0;
    int pick_rank = 0, going = 0, coming = 0;
    char home_id[256];
    mosaic_home_of(SV, home_id);
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) {
        if (o == S) continue;
        pthread_mutex_lock(&o->mu);
        if (o->cfg.worker.card == S->cfg.worker.card) going |= o->leaving, coming |= o->state == ST_PLACING && !o->line_ns;
        const int ready = o->state == ST_READY && o->sv && o->cfg.worker.card == S->cfg.worker.card;
        const int rank = 2 * (o->active > 0 || o->waiting > 0) + (home_id[0] && same_name(home_id, o->id));
        if (ready && (!pick || rank < pick_rank || (rank == pick_rank && o->used_ns < pick_used))) pick = o, pick_used = o->used_ns, pick_rank = rank;
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_unlock(&SV->mu);
    if (!pick) return going ? 1 : coming ? 2 : 0;
    pthread_mutex_lock(&pick->mu);
    const long long now = now_ns(), rest = turn_class(pick) < 2 ? (long long)(SV->wait_runs * 1e9) : 0;
    const int over = pick->active == 0 && pick->waiting == 0 && now - pick->used_ns >= rest, due = now - S->line_ns > (long long)(SV->turn_s * 1e9);
    if (pick->state != ST_READY || (!over && !due)) { pthread_mutex_unlock(&pick->mu); return 2; }
    pick->want_unload = 1;
    while (pick->state == ST_READY && pick->active > 0) {
        pthread_mutex_unlock(&pick->mu);
        usleep(50000);
        pthread_mutex_lock(&pick->mu);
    }
    if (pick->state == ST_READY) {
        fprintf(stderr, "aigearbox: Mosaic: %s steps off the card for %s, which waited %.1f s%s\n", pick->id, S->id, (now - S->line_ns) / 1e9,
                over ? "" : ": its turn was due");
        if (warm_fits(SV, pick, S)) do_warm_locked(pick);
        else do_unload_locked(pick);
    }
    pthread_mutex_unlock(&pick->mu);
    return 1;
}

static void stand_in_line(server_t *SV, srv_t *S, long long since) {
    pthread_mutex_lock(&SV->mu);
    S->line_ns = since;
    pthread_mutex_unlock(&SV->mu);
}

static int writes_text(const srv_t *S) { return !(S->hears || S->speaks || S->paints || S->composes || S->films || S->separates || S->lipsyncs); }

static ag_supervisor *place_on(server_t *SV, srv_t *S, size_t *short_bytes, char *why, size_t why_len) {
    pthread_mutex_lock(&SV->place_mu);
    size_t owed = 0;
    long long gone = 0;
    for (int going = 1; going;) {
        going = 0, owed = 0;
        pthread_mutex_lock(&SV->mu);
        for (srv_t *o = SV->models; o; o = o->next) {
            pthread_mutex_lock(&o->mu);
            if (o->cfg.worker.card == S->cfg.worker.card) {
                going |= o->leaving, owed += o == S ? 0 : o->owed;
                if (o->gone_ns > gone) gone = o->gone_ns;
            }
            pthread_mutex_unlock(&o->mu);
        }
        pthread_mutex_unlock(&SV->mu);
        if (going) usleep(20000);
    }
    ag_supervisor *sv = NULL;
    pthread_mutex_lock(&S->mu);
    ag_supervisor *warm = S->warm;
    S->warm = NULL;
    const size_t warm_bytes = S->warm_bytes;
    const ag_worker_config warm_cfg = S->warm_cfg;
    S->warm_bytes = 0;
    pthread_mutex_unlock(&S->mu);
    const char *apart = warm ? work_apart(&warm_cfg, &S->cfg.worker) : NULL;
    if (warm && apart) {
        ag_supervisor_stop(warm);
        fprintf(stderr, "aigearbox: Mosaic: %s's warm copy let go: it is asked with other settings now (%s)\n", S->id, apart);
        warm = NULL;
    }
    if (warm) {
        size_t sb = 0;
        double secs = 0;
        char wwhy[600];
        const int rc = ag_supervisor_up(warm, owed, &sb, &secs, wwhy, sizeof(wwhy));
        if (rc == 0) {
            sv = warm;
            fprintf(stderr, "aigearbox: Mosaic: %s back on the card from its warm copy in %.1f s (%.2f GiB copied up)\n", S->id, secs,
                    warm_bytes / (double)(1 << 30));
        } else if (rc == 1) {
            pthread_mutex_lock(&S->mu);
            S->warm = warm, S->warm_bytes = warm_bytes;
            pthread_mutex_unlock(&S->mu);
            *short_bytes = sb;
            snprintf(why, why_len, "%s", wwhy);
            __atomic_add_fetch(&SV->moves, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&SV->place_mu);
            return NULL;
        } else {
            ag_supervisor_stop(warm);
            fprintf(stderr, "aigearbox: Mosaic: %s's warm copy could not come back (%s): placed anew\n", S->id, wwhy);
        }
    }
    if (!sv) warm_make_room(SV, S);
    S->cfg.worker.card_promised = owed;
    if (!sv) sv = ag_supervisor_start2(&S->cfg.worker, short_bytes, why, why_len);
    for (int same = 0; !sv && *short_bytes && same < 2 && now_ns() - gone < 5000000000LL;) {
        const size_t was = *short_bytes;
        usleep(250000);
        sv = ag_supervisor_start2(&S->cfg.worker, short_bytes, why, why_len);
        same = *short_bytes == was ? same + 1 : 0;
    }
    S->cfg.worker.card_promised = 0;
    if (sv) {
        const ag_place *p = ag_supervisor_place(sv);
        const size_t has = (p->card_held > p->card_bytes ? p->card_held : p->card_bytes) + p->ram_bytes, need = writes_text(S) ? 0 : S->cfg.worker.card_need;
        pthread_mutex_lock(&S->mu);
        S->owed = need > has ? need - has : 0, S->looked = 0;
        pthread_mutex_unlock(&S->mu);
        if (owed || need > has) fprintf(stderr, "aigearbox: %s placed, %.2f GiB of the card kept for its own work, %.2f GiB for the others' there\n", S->id, (need > has ? need - has : 0) / (double)(1 << 30), owed / (double)(1 << 30));
    }
    __atomic_add_fetch(&SV->moves, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&SV->place_mu);
    return sv;
}

static ag_supervisor *mosaic_place(server_t *SV, srv_t *S, size_t *short_bytes, char *why, size_t why_len) {
    ag_supervisor *sv = NULL;
    int tried = 0, freed = 0;
    stand_in_line(SV, S, now_ns());
    while (!sv && freed < 16 && SV->mosaic) {
        pthread_mutex_lock(&SV->mosaic_mu);
        int go = next_up(SV, S) ? 1 : 2;
        if (go == 1 && tried) go = mosaic_free(SV, S), freed += go == 1;
        if (go == 1) {
            *short_bytes = 0;
            sv = place_on(SV, S, short_bytes, why, why_len);
            tried = 1;
        }
        pthread_mutex_unlock(&SV->mosaic_mu);
        if (go == 0 || (go == 1 && !sv && !*short_bytes)) break;
        if (go == 2) usleep(50000);
    }
    if (!sv && !tried) {
        sv = place_on(SV, S, short_bytes, why, why_len);
    }
    stand_in_line(SV, S, 0);
    return sv;
}

static void *home_back(void *arg) {
    home_ask_t *ask = arg;
    server_t *SV = ask->SV;
    const double wait = ask->wait > 0 ? ask->wait : 0;
    free(ask);
    char home_id[256];
    srv_t *home = NULL;
    int busy = 0;
again:
    for (double w = 0; w < wait + 0.2 && wait > 0 && !SV->home_soon; w += 0.2) usleep(200 * 1000);
    mosaic_home_of(SV, home_id);
    home = home_id[0] ? model_for(SV, home_id) : NULL;
    busy = 0;
    int recent = 0;
    const long long quiet = SV->home_soon ? now_ns() : now_ns() - (long long)(wait * 1e9);
    pthread_mutex_lock(&SV->mu);
    for (srv_t *o = SV->models; o; o = o->next) {
        pthread_mutex_lock(&o->mu);
        if (o != home && o->state == ST_READY && (o->active > 0 || o->waiting > 0)) busy = 1;
        else if (o != home && o->state == ST_READY && o->used_ns > quiet) recent = 1;
        if (o->state == ST_PLACING) busy = 1;
        pthread_mutex_unlock(&o->mu);
    }
    if (pthread_mutex_trylock(&test_mu) == 0) pthread_mutex_unlock(&test_mu);
    else busy = 1;
    if (recent && !busy) { pthread_mutex_unlock(&SV->mu); goto again; }
    SV->home_pending = SV->home_soon = 0;
    pthread_mutex_unlock(&SV->mu);
    if (!home || busy || !SV->mosaic) return NULL;
    if (SV->cfg.models[0] && !ag_licence_accepted(SV->cfg.models, home->id)) return NULL;
    pthread_mutex_lock(&home->mu);
    const int away = home->state != ST_READY && home->state != ST_PLACING;
    pthread_mutex_unlock(&home->mu);
    if (!away) return NULL;
    char why[1024];
    if (enter(home, why, sizeof(why)) == 0) {
        fprintf(stderr, "aigearbox: Mosaic: %s back on the card\n", home->id);
        leave(home);
    } else {
        fprintf(stderr, "aigearbox: Mosaic: %s could not come back: %s\n", home->id, why);
    }
    return NULL;
}

static int ctx_that_fits(const char *why, int slots) {
    const char *p = strstr(why, "; placed so, ");
    if (!p) return 0;
    int a1 = 0, c1 = 0, a2 = 0, c2 = 0;
    const int n = sscanf(p, "; placed so, %d slots of %d tokens fit, or %d slots of %d tokens", &a1, &c1, &a2, &c2);
    if (n == 4 && a2 == slots) return c2;
    if (n >= 2 && a1 == slots) return c1;
    return 0;
}

static void *place_main(void *arg) {
    srv_t *S = arg;
    char why[1024];
    const long long t0 = now_ns();
    size_t short_bytes = 0;
    ag_supervisor *sv;
    if (S->SV->mosaic && !S->no_evict) sv = mosaic_place(S->SV, S, &short_bytes, why, sizeof(why));
    else {
        sv = place_on(S->SV, S, &short_bytes, why, sizeof(why));
    }
    const int beside_home = S->SV->mosaic && S->no_evict;
    S->no_evict = 0;
    const int writes = writes_text(S);
    if (!sv && short_bytes && !S->exact && writes) {
        const int fit = ctx_that_fits(why, S->cfg.worker.n_slots > 0 ? S->cfg.worker.n_slots : 1), tested = S->cfg.worker.n_ctx;
        if (fit >= 4096 && fit < tested) {
            S->cfg.worker.n_ctx = fit;
            short_bytes = 0;
            sv = place_on(S->SV, S, &short_bytes, why, sizeof(why));
            if (sv) fprintf(stderr, "aigearbox: %s placed at %d words of a conversation: its tested %d no longer fits the card (other programs "
                                    "hold more of it now); its next load tries %d again\n", S->id, fit, tested, tested);
            else S->cfg.worker.n_ctx = tested;
        }
    }
    if (!sv && short_bytes && (!S->exact || !writes) && !beside_home) {
        char why_ram[1024];
        size_t short_ram = 0;
        S->cfg.worker.ram_ok = 1;
        sv = place_on(S->SV, S, &short_ram, why_ram, sizeof(why_ram));
        S->cfg.worker.ram_ok = 0;
        if (sv && !ag_supervisor_place(sv)->ram_bytes) {
        } else if (sv) {
            const ag_place *pr = ag_supervisor_place(sv);
            fprintf(stderr, "aigearbox: %s placed with %.2f GiB of it in the computer's memory, the card reading it there (slower): the card "
                            "has no room for all of it beside the room always kept free; its next load tries the card alone again\n", S->id,
                    (double)pr->ram_bytes / (1 << 30));
        } else {
            fprintf(stderr, "aigearbox: %s found no room in the computer's memory either: %s\n", S->id, why_ram);
        }
    }
    S->exact = 0;
    if (!sv && short_bytes) who_would_free(S->SV, S, short_bytes, why, sizeof(why));
    pthread_mutex_lock(&S->mu);
    S->loaded_ns = now_ns() - t0;
    if (sv) {
        S->sv = sv;
        S->state = ST_READY;
        if (ag_supervisor_chat(sv)) {
            pthread_t t;
            if (pthread_create(&t, NULL, grammar_vocab_warm, (void *)ag_supervisor_model(sv)) == 0) pthread_detach(t);
        }
        const ag_place *pl = ag_supervisor_place(sv);
        fprintf(stderr, "INFO effective runtime tuning modelID=\"%s\" context=%d n_batch=512 n_gpu_layers=99999999 parallel=\"%d\" "
                        "flash_attention=\"true\" f16=false\n", S->id, pl->n_ctx, ag_supervisor_slots(sv));
    } else if (beside_home && short_bytes) {
        S->state = ST_UNLOADED;
        fprintf(stderr, "aigearbox: %s has no room beside the thinking model, it comes onto the card when it is called\n", S->id);
    } else {
        S->state = ST_REFUSED;
        snprintf(S->why, sizeof(S->why), "%s", why);
        fprintf(stderr, "aigearbox: the model %s is refused: %s\n", S->id, why);
    }
    pthread_cond_broadcast(&S->cv);
    pthread_mutex_unlock(&S->mu);
    return NULL;
}

int ag_serve(const ag_serve_config *cfg) {
    server_t *SV = calloc(1, sizeof(*SV));
    SV->cfg = *cfg;
    pthread_mutex_init(&SV->mu, NULL);
    pthread_mutex_init(&SV->place_mu, NULL);
    pthread_mutex_init(&SV->mosaic_mu, NULL);
    {
        char mp[4200];
        snprintf(mp, sizeof(mp), "%s/aigearbox.mosaic", cfg->models);
        FILE *mf = cfg->models[0] ? fopen(mp, "r") : NULL;
        if (mf) {
            char line[400];
            SV->mosaic = 1;
            while (fgets(line, sizeof(line), mf))
                if (!strncmp(line, "home=", 5)) { line[strcspn(line, "\r\n")] = 0; snprintf(SV->mosaic_home, sizeof(SV->mosaic_home), "%.255s", line + 5); }
            fclose(mf);
        }
        SV->wait_jobs = 0, SV->wait_runs = 2, SV->turn_s = 60;
        snprintf(mp, sizeof(mp), "%s/aigearbox.mosaic-wait", cfg->models);
        FILE *wf = cfg->models[0] ? fopen(mp, "r") : NULL;
        if (wf) {
            char line[100];
            while (fgets(line, sizeof(line), wf)) {
                if (!strncmp(line, "jobs=", 5)) SV->wait_jobs = atof(line + 5);
                else if (!strncmp(line, "runs=", 5)) SV->wait_runs = atof(line + 5);
                else if (!strncmp(line, "turn=", 5) && atof(line + 5) >= 1) SV->turn_s = atof(line + 5);
            }
            fclose(wf);
        }
        SV->warm = 1;
        snprintf(mp, sizeof(mp), "%s/aigearbox.mosaic-warm", cfg->models);
        FILE *kf = cfg->models[0] ? fopen(mp, "r") : NULL;
        if (kf) {
            char line[32] = "";
            if (fgets(line, sizeof(line), kf) && !strncmp(line, "off", 3)) SV->warm = 0;
            fclose(kf);
        }
        if (cfg->mosaic) SV->mosaic = 1;
        if (cfg->mosaic_home[0]) snprintf(SV->mosaic_home, sizeof(SV->mosaic_home), "%s", cfg->mosaic_home);
        if (SV->mosaic) fprintf(stderr, "aigearbox: Mosaic is on: every model on this card, swapping as they are needed%s%s\n",
                                SV->mosaic_home[0] ? ", home " : "", SV->mosaic_home);
    }
    char why[512];
    SV->lib = ag_library_open(cfg->models, why, sizeof(why));
    if (!SV->lib) { fprintf(stderr, "aigearbox: %s\n", why); return 1; }
    char first[256] = "";
    if (cfg->worker.model[0]) {
        if (cfg->id[0]) snprintf(first, sizeof(first), "%.250s", cfg->id);
        else {
            const char *base = strrchr(cfg->worker.model, '/');
            snprintf(first, sizeof(first), "%.250s", base ? base + 1 : cfg->worker.model);
            char *dot = strstr(first, ".gguf");
            if (dot) *dot = 0;
        }
        ag_library_add_file(SV->lib, first, cfg->worker.model);
    }
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    if (cfg->models[0]) {
        pthread_t tt;
        if (pthread_create(&tt, NULL, tops_measure_main, SV) == 0) pthread_detach(tt);
    }
    int port = 0;
    ag_http_server *h = ag_http_start(cfg->host[0] ? cfg->host : "0.0.0.0", cfg->port, handle, SV, &port, why, sizeof(why));
    if (!h) { fprintf(stderr, "aigearbox: %s\n", why); return 1; }
    SV->port = port;
    fprintf(stderr, "aigearbox: listening on %s:%d, %d models known%s%s%s\n", cfg->host[0] ? cfg->host : "0.0.0.0", port,
            ag_library_count(SV->lib), cfg->models[0] ? " in " : "", cfg->models, first[0] ? ", one being placed" : "");
    if (first[0]) {
        srv_t *S = model_for(SV, first);
        pthread_mutex_lock(&S->mu);
        S->state = ST_PLACING;
        pthread_t th;
        pthread_create(&th, NULL, place_main, S);
        pthread_detach(th);
        pthread_mutex_unlock(&S->mu);
    }
    for (int pass = SV->mosaic ? 0 : 1; pass < 2; pass++) {
        for (int i = 0, n = ag_library_count(SV->lib); i < n; i++) {
            ag_entry e;
            if (ag_library_get(SV->lib, i, &e) != 0 || !e.keep || (first[0] && !strcmp(e.name, first))) continue;
            if (SV->mosaic && (pass == 0) != (SV->mosaic_home[0] ? same_name(SV->mosaic_home, e.name) : holds(SV, e.name, 0))) continue;
            if (SV->cfg.models[0] && !ag_licence_accepted(SV->cfg.models, e.name)) {
                fprintf(stderr, "aigearbox: %s waits for its licence to be ticked before it comes onto the card\n", e.name);
                continue;
            }
            srv_t *S = model_for(SV, e.name);
            if (!S) continue;
            pthread_mutex_lock(&S->mu);
            if (S->state == ST_UNLOADED) {
                S->state = ST_PLACING;
                S->no_evict = SV->mosaic;
                pthread_t th;
                pthread_create(&th, NULL, place_main, S);
                pthread_detach(th);
                fprintf(stderr, "aigearbox: %s brought back as it was tested\n", e.name);
            }
            if (pass == 0) while (S->state == ST_PLACING) pthread_cond_wait(&S->cv, &S->mu);
            pthread_mutex_unlock(&S->mu);
        }
    }
    while (!g_stop) pause();
    fprintf(stderr, "aigearbox: told to end\n");
    ag_http_stop(h);
    pthread_mutex_lock(&SV->mu);
    for (srv_t *S = SV->models; S; S = S->next) {
        pthread_mutex_lock(&S->mu);
        while (S->state == ST_PLACING) pthread_cond_wait(&S->cv, &S->mu);
        ag_supervisor *sv = S->sv, *warm = S->warm;
        S->sv = S->warm = NULL;
        pthread_mutex_unlock(&S->mu);
        if (sv) ag_supervisor_stop(sv);
        if (warm) ag_supervisor_stop(warm);
    }
    pthread_mutex_unlock(&SV->mu);
    ag_library_close(SV->lib);
    return 0;
}
