#define _GNU_SOURCE
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <time.h>
#include <dirent.h>
#include <unistd.h>

#include "aigearbox/sample.h"
#include "aigearbox/sched.h"
#include "aigearbox/grammar.h"
#include "aigearbox/vision.h"
#include "aigearbox/audio.h"
#include "model_internal.h"
#include "store.h"

#define AG_CAND 256

enum { SLOT_FREE, SLOT_PROMPT, SLOT_WRITING };
#define AG_SPEC_DRAFTS AG_MTP_DRAFT_MOST

#define MAX_CHECKPOINTS 32

typedef struct { int n_tokens; void *state; size_t size; } ckpt_t;

#define CK_HEAD 16
typedef struct { int refs; size_t size; } ck_head_t;
static pthread_mutex_t ck_mu = PTHREAD_MUTEX_INITIALIZER;
static void **ck_pool;
static int ck_n, ck_cap;
static size_t ck_bytes, ck_limit = (size_t)-1;
static pthread_cond_t ck_cv = PTHREAD_COND_INITIALIZER;
static size_t ck_keep_size[2];
static int ck_keep_n[2], ck_toucher_stop;

static size_t ck_limit_of(void) {
    if (ck_limit == (size_t)-1) {
        const char *e = getenv("AG_CK_POOL_MIB");
        ck_limit = (size_t)(e && *e ? atol(e) : 1024) * 1024 * 1024;
    }
    return ck_limit;
}

static void ck_push(ck_head_t *h) {
    if (ck_n == ck_cap) {
        ck_cap = ck_cap ? ck_cap * 2 : 32;
        ck_pool = realloc(ck_pool, sizeof(void *) * (size_t)ck_cap);
    }
    ck_pool[ck_n++] = h;
}

static void *toucher_main(void *arg) {
    (void)arg;
    const struct sched_param idle = {0};
    pthread_setschedparam(pthread_self(), SCHED_IDLE, &idle);
    pthread_mutex_lock(&ck_mu);
    while (!ck_toucher_stop) {
        size_t want = 0;
        for (int w = 1; w >= 0 && !want; w--) {
            if (!ck_keep_size[w] || !ck_keep_n[w]) continue;
            int have = 0;
            for (int i = 0; i < ck_n; i++) have += ((ck_head_t *)ck_pool[i])->size == ck_keep_size[w];
            if (have < ck_keep_n[w] && ck_bytes + ck_keep_size[w] <= ck_limit_of()) want = ck_keep_size[w];
        }
        if (!want) {
            pthread_cond_wait(&ck_cv, &ck_mu);
            continue;
        }
        ck_bytes += want;
        pthread_mutex_unlock(&ck_mu);
        ck_head_t *h = malloc(CK_HEAD + want);
        if (h) memset(h, 0, CK_HEAD + want), h->size = want;
        pthread_mutex_lock(&ck_mu);
        if (!h) {
            ck_bytes -= want;
            ck_keep_n[0] = ck_keep_n[1] = 0;
            continue;
        }
        ck_push(h);
    }
    pthread_mutex_unlock(&ck_mu);
    return NULL;
}

static void *ck_take(size_t n, size_t most) {
    char *p = NULL;
    pthread_mutex_lock(&ck_mu);
    int best = -1;
    for (int i = 0; i < ck_n; i++) {
        const size_t sz = ((ck_head_t *)ck_pool[i])->size;
        if (sz >= n && sz <= most && (best < 0 || sz < ((ck_head_t *)ck_pool[best])->size)) best = i;
    }
    if (best >= 0) {
        p = ck_pool[best];
        ck_pool[best] = ck_pool[--ck_n];
        ck_bytes -= ((ck_head_t *)p)->size;
        pthread_cond_signal(&ck_cv);
    }
    pthread_mutex_unlock(&ck_mu);
    if (!p) return NULL;
    ((ck_head_t *)p)->refs = 1;
    return p + CK_HEAD;
}

static void *ck_fit(void *d, size_t n) {
    ck_head_t *h = (ck_head_t *)((char *)d - CK_HEAD);
    if (h->size <= n + (16u << 20)) return d;
    ck_head_t *s = realloc(h, CK_HEAD + n);
    if (!s) return d;
    s->size = n;
    return (char *)s + CK_HEAD;
}

static void *ck_new(size_t n) {
    char *p = NULL;
    pthread_mutex_lock(&ck_mu);
    for (int i = ck_n - 1; i >= 0; i--)
        if (((ck_head_t *)ck_pool[i])->size == n) {
            p = ck_pool[i];
            ck_pool[i] = ck_pool[--ck_n];
            ck_bytes -= n;
            pthread_cond_signal(&ck_cv);
            break;
        }
    pthread_mutex_unlock(&ck_mu);
    if (!p && !(p = malloc(CK_HEAD + n))) return NULL;
    ((ck_head_t *)p)->refs = 1;
    ((ck_head_t *)p)->size = n;
    return p + CK_HEAD;
}
static void *ck_ref(void *d) {
    __atomic_add_fetch(&((ck_head_t *)((char *)d - CK_HEAD))->refs, 1, __ATOMIC_RELAXED);
    return d;
}
static void ck_unref(void *d) {
    if (!d) return;
    ck_head_t *h = (ck_head_t *)((char *)d - CK_HEAD);
    if (__atomic_sub_fetch(&h->refs, 1, __ATOMIC_ACQ_REL) != 0) return;
    pthread_mutex_lock(&ck_mu);
    int kept = 0;
    if (ck_bytes + h->size <= ck_limit_of()) {
        ck_push(h);
        ck_bytes += h->size;
        kept = 1;
    }
    pthread_mutex_unlock(&ck_mu);
    if (!kept) free(h);
}

typedef struct {
    int req, state, n_ids, n_starts, n_predict, done, checkpoint, written, i_batch;
    int32_t *ids, sampled;
    int *starts;
    ag_on_id on_id;
    void *ud;
    int32_t *kept;
    int n_kept;
    ckpt_t ck[MAX_CHECKPOINTS];
    int n_ck;
    long t_last;
    long started;
    int id_slot;
    int cached;
    int has_sp;
    ag_sampling sp;
    ag_sampler *smp;
    ag_media *media;
    int n_media;
    int32_t *score;
    int n_score;
    ag_on_score on_score;
    char *gbnf;
    int32_t *prefill;
    int n_prefill;
    int lazy;
    char *patterns;
    size_t patterns_len;
    int32_t *trig;
    int n_trig;
    ag_grammar *gr;
    int32_t draft[AG_MTP_DRAFT_MOST];
    int n_draft, all_stood;
    int mtp_off;
    long drafts, drafts_kept;
} slot_t;

typedef struct {
    int32_t *tokens;
    int n;
    ckpt_t ck[MAX_CHECKPOINTS];
    int n_ck;
    int pin;
    void *data;
    size_t data_size;
    uint64_t seq;
    int on_store;
} ram_t;

typedef struct { void *h, *base; size_t size; int used, busy; } pin_t;
#define PIN_MAX 1024

struct ag_sched {
    ag_model *m;
    ag_session *s;
    int n_slots, next_req, n_wait, cap_wait;
    long clock;
    size_t state_size;
    slot_t *slots;
    slot_t *wait;
    float *logits;
    int32_t *cand_ids;
    float *cand_vals;
    ram_t *ram;
    int n_ram, cap_ram;
    int ram_on;
    size_t ram_limit, ram_limit_tokens;
    pin_t *pins;
    int n_pins;
    size_t pin_bytes, pin_cap;
    size_t whole_size;
    pthread_t toucher;
    int toucher_made;
    ag_store *store;
    uint64_t next_seq;
    double ms_per_token;
    double store_bytes_ms;
    ag_vision *vision;
    ag_audio *audio;
    ag_grammar_vocab *gvocab;
    int32_t *all_ids;
    float *gram_logits;
    int mtp;
    int loop;
    int loop_drafts;
    int mtp_ahead;
    float mtp_floor;
};

void ag_sched_set_vision(ag_sched *q, ag_vision *v) { q->vision = v; }
void ag_sched_set_audio(ag_sched *q, ag_audio *a) { q->audio = a; }

static void ram_push(ag_sched *q, ram_t e) {
    if (q->n_ram == q->cap_ram) {
        q->cap_ram = q->cap_ram ? q->cap_ram * 2 : 8;
        q->ram = realloc(q->ram, sizeof(ram_t) * (size_t)q->cap_ram);
    }
    q->ram[q->n_ram++] = e;
}

static void store_drop_others(const char *dir, const char *prefix, const char *keep) {
    DIR *d = opendir(dir);
    if (!d) return;
    const size_t np = strlen(prefix);
    for (struct dirent *e; (e = readdir(d));) {
        char sub[4400];
        snprintf(sub, sizeof(sub), "%s/%s", dir, e->d_name);
        if (strncmp(e->d_name, prefix, np) != 0 || !strcmp(sub, keep)) continue;
        DIR *f = opendir(sub);
        for (struct dirent *x; f && (x = readdir(f));) {
            if (x->d_name[0] == '.' && (!x->d_name[1] || (x->d_name[1] == '.' && !x->d_name[2]))) continue;
            char path[4700];
            snprintf(path, sizeof(path), "%s/%s", sub, x->d_name);
            unlink(path);
        }
        if (f) closedir(f);
        rmdir(sub);
    }
    closedir(d);
}

static void store_open(ag_sched *q) {
    char dir[4096] = "";
    const char *sd = getenv("AG_CACHE_STORE");
    if (sd && *sd) snprintf(dir, sizeof(dir), "%s", sd);
    else if (ag_on_nvme(q->m->path)) {
        snprintf(dir, sizeof(dir), "%s", q->m->path);
        char *slash = strrchr(dir, '/');
        if (slash) snprintf(slash, sizeof(dir) - (size_t)(slash - dir), "/aigearbox-cache");
        else snprintf(dir, sizeof(dir), "aigearbox-cache");
    }
    if (!dir[0] || !q->ram_on) return;
    struct stat sb;
    if (stat(q->m->path, &sb) != 0) return;
    char key[4300], prefix[64];
    const size_t per_token = ag_session_full_size_for(q->s, 1) - ag_session_full_size_for(q->s, 0);
    snprintf(prefix, sizeof(prefix), "%llx-%llx-", (unsigned long long)sb.st_size, (unsigned long long)sb.st_mtime);
    snprintf(key, sizeof(key), "%s/%s%zx-%zx", dir, prefix, q->state_size, per_token);
    store_drop_others(dir, prefix, key);
    const char *sg = getenv("AG_CACHE_STORE_GIB");
    const size_t limit = (size_t)(sg && *sg ? atol(sg) : 64) * 1024 * 1024 * 1024;
    ag_store_entry *found = NULL;
    int n_found = 0;
    q->store = ag_store_open(key, limit, q->state_size, &found, &n_found);
    if (!q->store) return;
    for (int i = 0; i < n_found; i++) {
        ram_t e = {0};
        e.tokens = found[i].tokens;
        e.n = found[i].n;
        e.n_ck = found[i].n_ck;
        for (int c = 0; c < e.n_ck; c++) e.ck[c] = (ckpt_t){found[i].ck_pos[c], NULL, found[i].ck_size[c]};
        e.pin = -1;
        e.data_size = found[i].data_size;
        e.seq = found[i].seq;
        e.on_store = 1;
        ram_push(q, e);
        if (e.seq >= q->next_seq) q->next_seq = e.seq + 1;
    }
    free(found);
    if (getenv("AG_SAY_REUSE")) fprintf(stderr, "the store at %s: %d conversations found in it\n", key, n_found);
}

static int pin_take(ag_sched *q, size_t n, int fresh);
static double now_ms(void);

static void warm(ag_sched *q) {
    size_t most = 0;
    int most_ck = 0;
    for (int i = 0; i < q->n_ram; i++) {
        if (q->ram[i].data_size > most) most = q->ram[i].data_size;
        if (q->ram[i].n_ck > most_ck) most_ck = q->ram[i].n_ck;
    }
    if (most == 0) return;
    const double t0 = now_ms();
    const int pi = pin_take(q, most, 1);
    if (pi >= 0) { memset(q->pins[pi].base, 0, q->pins[pi].size); q->pins[pi].used = 0; }
    void *st[MAX_CHECKPOINTS];
    size_t ck_most = 0;
    for (int i = 0; i < q->n_ram; i++)
        for (int c = 0; c < q->ram[i].n_ck; c++) if (q->ram[i].ck[c].size > ck_most) ck_most = q->ram[i].ck[c].size;
    for (int c = 0; c < most_ck; c++) if ((st[c] = ck_new(ck_most))) memset(st[c], 0, ck_most);
    for (int c = 0; c < most_ck; c++) ck_unref(st[c]);
    if (getenv("AG_SAY_REUSE")) fprintf(stderr, "the store's buffers had ready in %.1f ms\n", now_ms() - t0);
}

ag_sched *ag_sched_new(ag_model *m, ag_session *s) {
    ag_sched *q = calloc(1, sizeof(*q));
    q->m = m;
    q->s = s;
    q->n_slots = ag_session_slots(s);
    q->slots = calloc((size_t)q->n_slots, sizeof(slot_t));
    q->state_size = ag_session_slot_state_size(s);
    for (int k = 0; k < q->n_slots; k++) { q->slots[k].kept = malloc(sizeof(int32_t)); q->slots[k].t_last = -1; }
    q->mtp = ag_model_has_mtp(m) && !getenv("AG_NO_MTP_DRAFT");
    q->loop = !q->mtp && ag_model_has_draft(m);
    q->loop_drafts = getenv("AG_LOOP_DRAFTS") ? atoi(getenv("AG_LOOP_DRAFTS")) : AG_MTP_DRAFT_MOST;
    if (q->loop_drafts < 1 || q->loop_drafts > AG_MTP_DRAFT_MOST) q->loop_drafts = AG_MTP_DRAFT_MOST;
    q->mtp_ahead = getenv("AG_MTP_DRAFTS") ? atoi(getenv("AG_MTP_DRAFTS")) : AG_MTP_DRAFT_MOST;
    if (q->mtp_ahead < 1 || q->mtp_ahead > AG_MTP_DRAFT_MOST) q->mtp_ahead = AG_MTP_DRAFT_MOST;
    q->mtp_floor = m->place.n_layers_experts_in_memory > 0 ? 0.7f : 0.0f;
    if (getenv("AG_MTP_FLOOR")) q->mtp_floor = (float)atof(getenv("AG_MTP_FLOOR"));
    const size_t n_out_most = (size_t)q->n_slots + AG_SPEC_DRAFTS;
    q->logits = malloc(sizeof(float) * (size_t)ag_model_n_vocab(m) * n_out_most);
    q->cand_ids = malloc(sizeof(int32_t) * AG_CAND * n_out_most);
    q->cand_vals = malloc(sizeof(float) * AG_CAND * n_out_most);
    if (!m->embedding) {
        const double t0 = now_ms();
        const int nv = ag_model_n_vocab(m);
        q->gvocab = ag_grammar_vocab_new(m);
        q->all_ids = malloc(sizeof(int32_t) * (size_t)nv);
        for (int i = 0; i < nv; i++) q->all_ids[i] = i;
        q->gram_logits = malloc(sizeof(float) * (size_t)nv);
        if (getenv("AG_SAY_TIMES")) fprintf(stderr, "the grammars' vocabulary made in %.1f ms\n", now_ms() - t0);
    }
    const char *cram = getenv("AG_CACHE_RAM_MIB");
    long mib = cram && *cram ? atol(cram) : 8192;
    if (!(cram && *cram)) {
        long long avail_kb = -1;
        FILE *mi = fopen("/proc/meminfo", "r");
        char ln[128];
        while (mi && fgets(ln, sizeof(ln), mi))
            if (sscanf(ln, "MemAvailable: %lld kB", &avail_kb) == 1) break;
        if (mi) fclose(mi);
        if (avail_kb >= 0) {
            const long long room = avail_kb / 1024 - (long long)(m->place.memory_bytes >> 20) - 2048;
            if (room < mib) mib = room > 256 ? (long)room : 0;
            if (getenv("AG_SAY_REUSE")) fprintf(stderr, "the cache in memory: %ld MiB (%lld MiB free, the model's %zu MiB there)\n", mib, avail_kb / 1024, m->place.memory_bytes >> 20);
        }
    }
    q->ram_on = mib != 0;
    q->ram_limit = mib < 0 ? 0 : (size_t)mib * 1024 * 1024;
    q->ram_limit_tokens = (size_t)ag_session_pool_cells(s);
    const char *cpin = getenv("AG_CACHE_PIN_MIB");
    q->pin_cap = (size_t)(cpin && *cpin ? atol(cpin) : 1024) * 1024 * 1024;
    q->pins = calloc(PIN_MAX, sizeof(pin_t));
    q->store_bytes_ms = 1e6;
    store_open(q);
    warm(q);
    q->whole_size = ag_session_full_size_for(s, s->n_ctx);
    if (!getenv("AG_NO_TOUCHER")) {
        pthread_mutex_lock(&ck_mu);
        ck_keep_size[0] = q->state_size, ck_keep_n[0] = q->state_size ? 3 : 0;
        ck_keep_size[1] = q->whole_size, ck_keep_n[1] = q->ram_on ? 1 : 0;
        ck_toucher_stop = 0;
        pthread_mutex_unlock(&ck_mu);
        q->toucher_made = pthread_create(&q->toucher, NULL, toucher_main, NULL) == 0;
    }
    return q;
}

static void media_free(ag_media *md, int n) {
    for (int i = 0; i < n; i++)
    {
        if (md[i].pic) { ag_picture_free(md[i].pic); free(md[i].pic); }
        if (md[i].snd) { ag_sound_piece_free(md[i].snd); free(md[i].snd); }
    }
    free(md);
}

static void drop(slot_t *r) {
    media_free(r->media, r->n_media);
    r->media = NULL;
    r->n_media = 0;
    free(r->ids);
    free(r->starts);
    r->ids = NULL;
    r->starts = NULL;
    if (r->smp) ag_sampler_free(r->smp);
    r->smp = NULL;
    r->has_sp = 0;
    if (r->gr) ag_grammar_free(r->gr);
    r->gr = NULL;
    free(r->gbnf);
    free(r->prefill);
    free(r->patterns);
    free(r->trig);
    r->gbnf = NULL, r->prefill = NULL, r->n_prefill = 0;
    r->lazy = 0, r->patterns = NULL, r->patterns_len = 0, r->trig = NULL, r->n_trig = 0;
    free(r->score);
    r->score = NULL;
    r->n_score = 0;
}

static void drop_checkpoints(slot_t *sl, int from) {
    for (int c = from; c < sl->n_ck; c++) ck_unref(sl->ck[c].state);
    if (from < sl->n_ck) sl->n_ck = from;
}

static void ram_drop(ag_sched *q, int i);
static void ram_save(ag_sched *q, int k);

void ag_sched_free(ag_sched *q) {
    if (!q) return;
    if (q->store)
        for (int k = 0; k < q->n_slots; k++)
            if (ag_session_slot_past(q->s, k) > 0) ram_save(q, k);
    for (int k = 0; k < q->n_slots; k++) {
        drop(&q->slots[k]);
        drop_checkpoints(&q->slots[k], 0);
        free(q->slots[k].kept);
    }
    for (int k = 0; k < q->n_wait; k++) drop(&q->wait[k]);
    ag_store_close(q->store);
    q->store = NULL;
    while (q->n_ram > 0) ram_drop(q, q->n_ram - 1);
    free(q->ram);
    if (q->toucher_made) {
        pthread_mutex_lock(&ck_mu);
        ck_toucher_stop = 1;
        pthread_cond_broadcast(&ck_cv);
        pthread_mutex_unlock(&ck_mu);
        pthread_join(q->toucher, NULL);
    }
    for (int i = 0; i < q->n_pins; i++) ag_session_pinned_free(q->pins[i].h);
    free(q->pins);
    free(q->slots);
    free(q->wait);
    free(q->logits);
    if (q->gvocab) ag_grammar_vocab_free(q->gvocab);
    free(q->all_ids);
    free(q->gram_logits);
    free(q->cand_ids);
    free(q->cand_vals);
    free(q);
}

int ag_sched_add(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict, ag_on_id on_id, void *ud) {
    return ag_sched_add_sampled(q, ids, n_ids, user_starts, n_starts, n_predict, NULL, on_id, ud);
}

int ag_sched_add_sampled(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict,
                         const ag_sampling *sp, ag_on_id on_id, void *ud) {
    return ag_sched_add_media(q, ids, n_ids, user_starts, n_starts, n_predict, sp, NULL, 0, on_id, ud);
}

int ag_sched_add_media(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict,
                       const ag_sampling *sp, ag_media *media, int n_media, ag_on_id on_id, void *ud) {
    return ag_sched_add_full(q, ids, n_ids, user_starts, n_starts, n_predict, sp, media, n_media, NULL, on_id, ud);
}

int ag_sched_add_full(ag_sched *q, const int32_t *ids, int n_ids, const int *user_starts, int n_starts, int n_predict,
                      const ag_sampling *sp, ag_media *media, int n_media, const ag_ask_grammar *gr, ag_on_id on_id, void *ud) {
    if (getenv("AG_SAY_TIMES")) fprintf(stderr, "the worker given a request of %d tokens at %.1f ms\n", n_ids, now_ms());
    if (n_ids + n_predict > ag_session_pool_cells(q->s)) return -1;
    if (q->n_wait == q->cap_wait) {
        q->cap_wait = q->cap_wait ? q->cap_wait * 2 : 8;
        q->wait = realloc(q->wait, sizeof(slot_t) * (size_t)q->cap_wait);
    }
    slot_t *r = &q->wait[q->n_wait++];
    memset(r, 0, sizeof(*r));
    r->req = q->next_req++;
    r->ids = malloc(sizeof(int32_t) * (size_t)(n_ids > 0 ? n_ids : 1));
    memcpy(r->ids, ids, sizeof(int32_t) * (size_t)n_ids);
    r->n_ids = n_ids;
    r->starts = malloc(sizeof(int) * (size_t)(n_starts > 0 ? n_starts : 1));
    if (n_starts) memcpy(r->starts, user_starts, sizeof(int) * (size_t)n_starts);
    r->n_starts = n_starts;
    r->n_predict = n_predict;
    r->on_id = on_id;
    r->ud = ud;
    if (sp) { r->has_sp = 1; r->sp = *sp; }
    if (gr && gr->gbnf && gr->len) {
        r->gbnf = malloc(gr->len + 1);
        memcpy(r->gbnf, gr->gbnf, gr->len);
        r->gbnf[gr->len] = 0;
        r->n_prefill = gr->n_prefill;
        r->prefill = malloc(sizeof(int32_t) * (size_t)(gr->n_prefill > 0 ? gr->n_prefill : 1));
        if (gr->n_prefill) memcpy(r->prefill, gr->prefill, sizeof(int32_t) * (size_t)gr->n_prefill);
        r->lazy = gr->lazy;
        if (gr->patterns_len) {
            r->patterns = malloc(gr->patterns_len);
            memcpy(r->patterns, gr->patterns, gr->patterns_len);
            r->patterns_len = gr->patterns_len;
        }
        if (gr->n_trigger_tokens > 0) {
            r->trig = malloc(sizeof(int32_t) * (size_t)gr->n_trigger_tokens);
            memcpy(r->trig, gr->trigger_tokens, sizeof(int32_t) * (size_t)gr->n_trigger_tokens);
            r->n_trig = gr->n_trigger_tokens;
        }
    }
    if (n_media > 0) {
        r->media = malloc(sizeof(ag_media) * (size_t)n_media);
        memcpy(r->media, media, sizeof(ag_media) * (size_t)n_media);
        r->n_media = n_media;
    }
    return r->req;
}

static void finish(slot_t *sl, int why);

static void mtp_after(ag_sched *q, const ag_split *sp, const int32_t *ptok, int kept) {
    static int32_t next[AG_UBATCH_MOST + AG_SPEC_DRAFTS + 1];
    char why[512];
    for (int k = 0; k < sp->n_seqs; k++) {
        slot_t *sl = &q->slots[sp->seqs[k]];
        if (sl->state == SLOT_FREE || sl->n_media || sl->mtp_off) continue;
        const int n = kept > 0 ? kept : sp->n_seq_tokens, row0 = k * sp->n_seq_tokens;
        if (n < 1 || n > (int)(sizeof(next) / sizeof(*next))) continue;
        const int past = ag_session_slot_past(q->s, sp->seqs[k]);
        for (int t = 0; t < n; t++) {
            const int at = past - n + t + 1;
            next[t] = at < sl->n_kept ? sl->kept[at] : at < sl->n_ids ? sl->ids[at] : sl->sampled;
        }
        (void)ptok;
        int32_t guess = -1;
        if ((q->loop ? ag_session_pass_draft(q->s, sp->seqs[k], n, next, &guess, why, sizeof(why))
                     : ag_session_pass_mtp_at(q->s, sp->seqs[k], n, row0, next, &guess, why, sizeof(why))) != 0) {
            fprintf(stderr, "aigearbox: the %s stopped: %s\n", q->loop ? "model's draft at one loop" : "MTP layer", why);
            q->mtp = q->loop = 0;
            return;
        }
        if (sl->state != SLOT_WRITING || guess < 0) continue;
        if (getenv("AG_MTP_WRONG")) guess = (guess + 1) % ag_model_n_vocab(q->m);
        sl->draft[0] = guess, sl->n_draft = 1;
        int at_work = 0;
        for (int j = 0; j < q->n_slots; j++) at_work += q->slots[j].state != SLOT_FREE;
        if (q->loop) {
            int more = q->loop_drafts - 1;
            if (sl->written + more + 1 >= sl->n_predict) more = sl->n_predict - sl->written - 2;
            if (at_work == 1 && more > 0) {
                const int got = ag_session_draft_ahead(q->s, sp->seqs[k], guess, more, sl->draft + 1, why, sizeof(why));
                if (got < 0) {
                    fprintf(stderr, "aigearbox: the model's draft at one loop stopped: %s\n", why);
                    q->loop = 0, sl->n_draft = 0;
                    return;
                }
                sl->n_draft = 1 + got;
            }
            continue;
        }
        for (int d = 1; at_work == 1 && sl->all_stood && d < q->mtp_ahead && sl->written + d + 1 < sl->n_predict; d++) {
            int32_t g = -1;
            if (ag_session_pass_mtp_ahead(q->s, sp->seqs[k], d - 1, sl->draft[d - 1], &g, why, sizeof(why)) != 0 || g < 0) break;
            sl->draft[d] = g, sl->n_draft = d + 1;
        }
    }
}

int ag_sched_cancel(ag_sched *q, int req) {
    for (int i = 0; i < q->n_wait; i++)
        if (q->wait[i].req == req) {
            slot_t r = q->wait[i];
            memmove(q->wait + i, q->wait + i + 1, sizeof(slot_t) * (size_t)(q->n_wait - i - 1));
            q->n_wait--;
            r.on_id(r.req, AG_END_CANCELLED, 1, r.ud);
            drop(&r);
            return 0;
        }
    for (int k = 0; k < q->n_slots; k++)
        if (q->slots[k].state != SLOT_FREE && q->slots[k].req == req) {
            finish(&q->slots[k], AG_END_CANCELLED);
            return 0;
        }
    return -1;
}

int ag_sched_set_score(ag_sched *q, int req, const int32_t *cand, int n, ag_on_score on_score) {
    if (n <= 0 || !cand || !on_score) return -1;
    for (int i = 0; i < q->n_wait; i++)
        if (q->wait[i].req == req) {
            slot_t *r = &q->wait[i];
            r->score = malloc(sizeof(int32_t) * (size_t)n);
            memcpy(r->score, cand, sizeof(int32_t) * (size_t)n);
            r->n_score = n;
            r->on_score = on_score;
            r->n_predict = 1;
            return 0;
        }
    return -1;
}

int ag_sched_borrow_slot(ag_sched *q) {
    int best = -1;
    for (int k = 0; k < q->n_slots; k++)
        if (q->slots[k].state == SLOT_FREE && (best < 0 || q->slots[k].t_last < q->slots[best].t_last)) best = k;
    if (best < 0) return -1;
    drop_checkpoints(&q->slots[best], 0);
    q->slots[best].n_kept = 0;
    return best;
}

int ag_sched_cached(const ag_sched *q, int req) {
    for (int k = 0; k < q->n_slots; k++)
        if (q->slots[k].req == req) return q->slots[k].cached;
    return 0;
}

int ag_sched_reading(const ag_sched *q, int *req, int *done, int *total, int max) {
    int n = 0;
    for (int k = 0; k < q->n_slots && n < max; k++)
        if (q->slots[k].state == SLOT_PROMPT) req[n] = q->slots[k].req, done[n] = q->slots[k].done, total[n] = q->slots[k].n_ids, n++;
    return n;
}

int ag_sched_set_slot(ag_sched *q, int req, int slot) {
    for (int i = 0; i < q->n_wait; i++)
        if (q->wait[i].req == req) { q->wait[i].id_slot = slot < 0 ? 0 : slot + 1; return 0; }
    return -1;
}

static void finish(slot_t *sl, int why) {
    if (sl->drafts && getenv("AG_SAY_SPEC"))
        fprintf(stderr, "aigearbox: request %d: %ld of the MTP layer's %ld guesses stood (%.0f%%)\n", sl->req, sl->drafts_kept, sl->drafts,
                100.0 * sl->drafts_kept / sl->drafts);
    sl->n_draft = 0, sl->drafts = sl->drafts_kept = 0, sl->mtp_off = 0;
    sl->on_id(sl->req, why, 1, sl->ud);
    drop(sl);
    sl->state = SLOT_FREE;
}

static int common_start(const int32_t *a, int na, const int32_t *b, int nb) {
    int i = 0;
    while (i < na && i < nb && a[i] == b[i]) i++;
    return i;
}

extern double ag_times[4];

static void check_cand(ag_sched *q, int o, const int32_t *ci, const float *cv) {
    const int nv = ag_model_n_vocab(q->m);
    const float *l = ag_session_check_logits(q->s) + (size_t)o * nv;
    static long n_checked, n_bad;
    n_checked++;
    int bad = 0;
    for (int i = 0; i < AG_CAND && !bad; i++) {
        if (ci[i] < 0 || ci[i] >= nv) { fprintf(stderr, "check: candidate %d has id %d, outside the vocabulary\n", i, ci[i]); bad = 1; break; }
        if (memcmp(&cv[i], &l[ci[i]], sizeof(float))) {
            fprintf(stderr, "check: candidate %d (id %d) logit %.9g on the card, %.9g in the whole\n", i, ci[i], cv[i], l[ci[i]]);
            bad = 1;
        }
    }
    float lo = cv[0];
    for (int i = 1; i < AG_CAND; i++) if (cv[i] < lo) lo = cv[i];
    int above = 0, worst = -1;
    for (int t = 0; t < nv && !bad; t++) {
        if (l[t] <= lo) continue;
        int in = 0;
        for (int i = 0; i < AG_CAND; i++) if (ci[i] == t) { in = 1; break; }
        if (!in) { above++; worst = t; }
    }
    if (above) { fprintf(stderr, "check: %d words above the candidates' least (%.9g) are not among them, as %d (%.9g)\n", above, lo, worst, l[worst]); bad = 1; }
    n_bad += bad;
    if (n_checked % 64 == 0 || bad) fprintf(stderr, "check: %ld outputs checked, %ld with candidates not as the whole's\n", n_checked, n_bad);
}

static int card_choice_off(void) {
    static int off = -1;
    if (off < 0) off = getenv("AG_NO_CARD_CHOICE") || getenv("AG_SAY_GAP") || (getenv("AG_HASH_LOGITS") && !getenv("AG_CHECK_CAND"));
    return off;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static size_t ck_sizes(const ckpt_t *ck, int n) {
    size_t b = 0;
    for (int c = 0; c < n; c++) b += ck[c].size;
    return b;
}
static size_t ram_entry_size(const ag_sched *q, const ram_t *e) { (void)q; return e->data ? e->data_size + ck_sizes(e->ck, e->n_ck) : 0; }

static size_t ram_size(const ag_sched *q) {
    size_t n = 0;
    for (int i = 0; i < q->n_ram; i++) n += ram_entry_size(q, &q->ram[i]);
    return n;
}

static size_t ram_tokens(const ag_sched *q) {
    size_t n = 0;
    for (int i = 0; i < q->n_ram; i++) n += q->ram[i].data ? (size_t)q->ram[i].n : 0;
    return n;
}

static int pin_take(ag_sched *q, size_t n, int fresh) {
    int best = -1;
    for (int i = 0; i < q->n_pins; i++)
        if (!q->pins[i].used && !__atomic_load_n(&q->pins[i].busy, __ATOMIC_ACQUIRE) && q->pins[i].size >= n &&
            q->pins[i].size <= 2 * n + (16u << 20) &&
            (best < 0 || q->pins[i].size < q->pins[best].size)) best = i;
    if (best < 0) {
        if (!fresh) return -1;
        const size_t sz = (n + (16u << 20) - 1) / (16u << 20) * (16u << 20);
        if (q->pin_bytes + sz > q->pin_cap || q->n_pins == PIN_MAX) return -1;
        pin_t pn = {0};
        pn.h = ag_session_pinned_new(q->s, sz, &pn.base);
        if (!pn.h) return -1;
        pn.size = sz;
        q->pins[q->n_pins] = pn;
        q->pin_bytes += sz;
        best = q->n_pins++;
    }
    q->pins[best].used = 1;
    return best;
}

static void ram_release(ag_sched *q, ram_t *e) {
    for (int c = 0; c < e->n_ck; c++) { ck_unref(e->ck[c].state); e->ck[c].state = NULL; }
    if (e->pin >= 0) q->pins[e->pin].used = 0; else ck_unref(e->data);
    e->pin = -1;
    e->data = NULL;
}

static void ram_drop(ag_sched *q, int i) {
    ram_t *e = &q->ram[i];
    if (e->on_store && q->store) ag_store_delete(q->store, e->seq);
    free(e->tokens);
    ram_release(q, e);
    memmove(q->ram + i, q->ram + i + 1, sizeof(ram_t) * (size_t)(q->n_ram - i - 1));
    q->n_ram--;
}

static int ram_evict_oldest(ag_sched *q) {
    for (int i = 0; i < q->n_ram; i++) {
        if (!q->ram[i].data) continue;
        if (q->ram[i].on_store) ram_release(q, &q->ram[i]); else ram_drop(q, i);
        return 1;
    }
    return 0;
}

static void ram_update(ag_sched *q) {
    if (q->ram_limit > 0)
        while (q->n_ram > 0 && ram_size(q) > q->ram_limit)
            if (!ram_evict_oldest(q)) break;
    const size_t nt = ram_tokens(q);
    const double per = (double)ram_size(q) / (double)(nt > 0 ? nt : 1);
    const double per_token = per > 1.0 ? per : 1.0;
    size_t limit_tokens = q->ram_limit_tokens;
    if (q->ram_limit > 0 && (size_t)((double)q->ram_limit / per_token) > limit_tokens) limit_tokens = (size_t)((double)q->ram_limit / per_token);
    if (q->ram_limit_tokens > 0)
        while (q->n_ram > 0 && ram_tokens(q) > limit_tokens)
            if (!ram_evict_oldest(q)) break;
}

typedef struct { ag_sched *q; int pin; void *data; void *ck[MAX_CHECKPOINTS]; int n_ck; int32_t *tokens; } hold_t;

static void store_release(void *ctx) {
    hold_t *h = ctx;
    if (h->pin >= 0) __atomic_sub_fetch(&h->q->pins[h->pin].busy, 1, __ATOMIC_ACQ_REL); else ck_unref(h->data);
    for (int c = 0; c < h->n_ck; c++) ck_unref(h->ck[c]);
    free(h->tokens);
    free(h);
}

static void store_write(ag_sched *q, const ram_t *e) {
    hold_t *h = calloc(1, sizeof(*h));
    if (!h || !(h->tokens = malloc(sizeof(int32_t) * (size_t)e->n))) { free(h); return; }
    h->q = q;
    h->pin = e->pin;
    h->data = e->data;
    if (e->pin >= 0) __atomic_add_fetch(&q->pins[e->pin].busy, 1, __ATOMIC_ACQ_REL); else ck_ref(e->data);
    int pos[MAX_CHECKPOINTS];
    size_t sizes[MAX_CHECKPOINTS];
    for (int c = 0; c < e->n_ck; c++) { h->ck[c] = ck_ref(e->ck[c].state); pos[c] = e->ck[c].n_tokens; sizes[c] = e->ck[c].size; }
    h->n_ck = e->n_ck;
    memcpy(h->tokens, e->tokens, sizeof(int32_t) * (size_t)e->n);
    ag_store_write(q->store, e->seq, h->tokens, e->n, pos, h->ck, sizes, h->n_ck, h->data, e->data_size, store_release, h);
}

static void store_news(ag_sched *q) {
    uint64_t seq;
    int what;
    while (q->store && (what = ag_store_poll(q->store, &seq)))
        for (int i = 0; i < q->n_ram; i++) {
            if (q->ram[i].seq != seq) continue;
            if (what == 1) q->ram[i].on_store = 1;
            else {
                q->ram[i].on_store = 0;
                if (!q->ram[i].data) ram_drop(q, i);
            }
            break;
        }
}

static void ram_save(ag_sched *q, int k) {
    slot_t *sl = &q->slots[k];
    const int n = ag_session_slot_past(q->s, k);
    if (!q->ram_on || n <= 0 || sl->n_kept < n) return;
    for (int i = 0; i < q->n_ram; i++)
        if (common_start(q->ram[i].tokens, q->ram[i].n, sl->kept, n) == n) return;
    const double t0 = now_ms();
    const size_t data_size = ag_session_slot_full_size(q->s, k), size_new = data_size + ck_sizes(sl->ck, sl->n_ck);
    if (q->ram_limit > 0 && size_new > q->ram_limit) {
        if (getenv("AG_SAY_REUSE")) fprintf(stderr, "slot %d: its %d tokens (%.1f MiB) past the cache's limit, not saved\n", k, n, size_new / 1048576.0);
        return;
    }
    for (int i = 0; i < q->n_ram;)
        if (common_start(q->ram[i].tokens, q->ram[i].n, sl->kept, n) == q->ram[i].n) ram_drop(q, i); else i++;
    if (q->ram_limit > 0)
        while (q->n_ram > 0 && ram_size(q) + size_new > q->ram_limit)
            if (!ram_evict_oldest(q)) break;
    ram_t e = {0};
    const double ta = now_ms();
    e.pin = pin_take(q, data_size, 0);
    if (e.pin < 0) e.data = ck_take(data_size, q->whole_size);
    if (e.pin < 0 && !e.data) e.pin = pin_take(q, data_size, 1);
    if (e.pin >= 0) e.data = q->pins[e.pin].base;
    else if (!e.data) e.data = ck_new(data_size);
    const double t_alloc = now_ms() - ta;
    e.tokens = malloc(sizeof(int32_t) * (size_t)n);
    int ok = e.data && e.tokens;
    for (int c = 0; c < sl->n_ck && ok; c++) e.ck[c] = (ckpt_t){sl->ck[c].n_tokens, ck_ref(sl->ck[c].state), sl->ck[c].size};
    if (ok) e.n_ck = sl->n_ck;
    if (!ok) {
        free(e.tokens);
        for (int c = 0; c < e.n_ck; c++) ck_unref(e.ck[c].state);
        if (e.pin >= 0) q->pins[e.pin].used = 0; else ck_unref(e.data);
        const size_t cut = (size_t)(0.4 * (double)ram_size(q));
        q->ram_limit = cut > 1 ? cut : 1;
        ram_update(q);
        return;
    }
    const double t_ck = now_ms() - ta - t_alloc;
    memcpy(e.tokens, sl->kept, sizeof(int32_t) * (size_t)n);
    e.n = n;
    e.data_size = data_size;
    const double tc = now_ms();
    ag_session_save_slot_full(q->s, k, e.data);
    if (e.pin < 0) e.data = ck_fit(e.data, data_size);
    const double t_copy = now_ms() - tc;
    e.seq = q->next_seq++;
    ram_push(q, e);
    if (q->store) store_write(q, &q->ram[q->n_ram - 1]);
    if (getenv("AG_SAY_REUSE"))
        fprintf(stderr, "slot %d: its %d tokens saved to the memory cache, %.1f MiB in %.1f ms%s (its state %.1f MiB: memory had in %.1f ms, "
                "copied from the card in %.1f; %d checkpoints shared in %.1f) (the cache: %d, %.1f MiB)\n", k, n, size_new / 1048576.0,
                now_ms() - t0, e.pin >= 0 ? " pinned" : "", data_size / 1048576.0, t_alloc, t_copy, e.n_ck, t_ck, q->n_ram, ram_size(q) / 1048576.0);
}

static int ram_find_better(const ag_sched *q, int k, const slot_t *r) {
    const slot_t *sl = &q->slots[k];
    if (r->n_ids <= 0) return -1;
    const int empty = sl->n_kept == 0, lcp = empty ? 0 : common_start(sl->kept, sl->n_kept, r->ids, r->n_ids);
    float keep_best = empty ? -1.0f : (float)lcp / (float)sl->n_kept, sim_best = (float)lcp / (float)r->n_ids;
    int best = -1;
    for (int i = 0; i < q->n_ram; i++) {
        const int l = common_start(q->ram[i].tokens, q->ram[i].n, r->ids, r->n_ids);
        const float keep = (float)l / (float)q->ram[i].n, sim = (float)l / (float)r->n_ids;
        if (keep < 0.25f) continue;
        if (keep_best < keep && sim_best < sim) { keep_best = keep; sim_best = sim; best = i; }
    }
    return best;
}

static int ram_load(ag_sched *q, int k, const slot_t *r) {
    const int i = ram_find_better(q, k, r);
    if (i < 0) return 1;
    ram_t *e = &q->ram[i];
    int need_writing = 0;
    for (int j = 0; j < q->n_slots; j++)
        if (q->slots[j].state == SLOT_WRITING) need_writing += ag_session_blocks_needed(q->s, j, 1);
    const int own = (ag_session_slot_past(q->s, k) + ag_session_slot_spare(q->s, k)) / 256;
    if ((e->n + 255) / 256 > ag_session_free_blocks(q->s) + own - need_writing) return 0;
    const double t0 = now_ms();
    if (!e->data) {
        if (e->data_size > ag_session_full_size_for(q->s, e->n)) { ram_drop(q, i); return 1; }
        const size_t bytes = e->data_size + ck_sizes(e->ck, e->n_ck);
        const double cost = (double)bytes / q->store_bytes_ms, gain = q->ms_per_token * common_start(e->tokens, e->n, r->ids, r->n_ids);
        if (!getenv("AG_STORE_ALWAYS") && q->ms_per_token > 0 && cost > gain) {
            if (getenv("AG_SAY_REUSE"))
                fprintf(stderr, "slot %d: %d tokens in the store not read back: %.0f ms to read %.1f MiB, %.0f ms to read its tokens again\n",
                        k, e->n, cost, bytes / 1048576.0, gain);
            return 1;
        }
        e->pin = pin_take(q, e->data_size, 0);
        if (e->pin < 0) e->data = ck_take(e->data_size, q->whole_size);
        if (e->pin < 0 && !e->data) e->pin = pin_take(q, e->data_size, 1);
        if (e->pin >= 0) e->data = q->pins[e->pin].base;
        else if (!e->data) e->data = ck_new(e->data_size);
        void *st[MAX_CHECKPOINTS];
        int ok = e->data != NULL;
        size_t sizes[MAX_CHECKPOINTS];
        for (int c = 0; c < e->n_ck; c++) ok = (st[c] = ck_new(sizes[c] = e->ck[c].size)) != NULL && ok;
        const double t_mem = now_ms() - t0;
        if (ok) ok = ag_store_read(q->store, e->seq, e->data, e->data_size, st, sizes, e->n_ck) == 0;
        for (int c = 0; c < e->n_ck; c++) e->ck[c].state = st[c];
        if (!ok) { ram_drop(q, i); return 1; }
        if (e->pin < 0) e->data = ck_fit(e->data, e->data_size);
        const double t_file = now_ms() - t0 - t_mem;
        if (t_file > 0.5) q->store_bytes_ms = 0.5 * q->store_bytes_ms + 0.5 * (double)bytes / t_file;
        if (getenv("AG_SAY_REUSE"))
            fprintf(stderr, "slot %d: %d tokens read back from the store in %.1f ms (%.1f MiB; its memory had in %.1f, the file read in %.1f; "
                    "the rule said %.0f ms to read the file, %.0f to read its tokens again)\n", k, e->n, now_ms() - t0,
                    bytes / 1048576.0, t_mem, now_ms() - t0 - t_mem, cost, gain);
    }
    if (ag_session_load_slot_full(q->s, k, e->data, e->n) != 0) return 0;
    slot_t *sl = &q->slots[k];
    drop_checkpoints(sl, 0);
    sl->kept = realloc(sl->kept, sizeof(int32_t) * (size_t)e->n);
    memcpy(sl->kept, e->tokens, sizeof(int32_t) * (size_t)e->n);
    sl->n_kept = e->n;
    memcpy(sl->ck, e->ck, sizeof(e->ck));
    sl->n_ck = e->n_ck;
    e->n_ck = 0;
    if (getenv("AG_SAY_REUSE"))
        fprintf(stderr, "slot %d: %d tokens put back from the memory cache in %.1f ms (the request shares %d of them)\n", k, e->n,
                now_ms() - t0, common_start(e->tokens, e->n, r->ids, r->n_ids));
    ram_drop(q, i);
    return 1;
}

static void slot_clear(ag_sched *q, int k) {
    drop_checkpoints(&q->slots[k], 0);
    q->slots[k].n_kept = 0;
    ag_session_reset_slot(q->s, k);
}

static void ram_take(ag_sched *q, int k, const slot_t *r) {
    ram_save(q, k);
    if (!ram_load(q, k, r)) {
        slot_clear(q, k);
        for (int j = 0; j < q->n_slots; j++)
            if (j != k && q->slots[j].state == SLOT_FREE && ag_session_slot_past(q->s, j) > 0) { ram_save(q, j); slot_clear(q, j); }
        if (!ram_load(q, k, r)) slot_clear(q, k);
    }
    ram_update(q);
}

static int choose_slot(const ag_sched *q, const slot_t *r, int *save) {
    int best = -1;
    float best_sim = 0;
    if (r->id_slot > 0) {
        const int k = (r->id_slot - 1) % q->n_slots;
        const slot_t *sl = &q->slots[k];
        if (sl->state != SLOT_FREE) return -1;
        const float sim = sl->n_kept > 0 && r->n_ids > 0 ? (float)common_start(sl->kept, sl->n_kept, r->ids, r->n_ids) / (float)r->n_ids : 0;
        *save = sim > 0.1f && sim * (float)r->n_ids / (float)sl->n_kept < 0.5f;
        return k;
    }
    for (int k = 0; k < q->n_slots; k++) {
        const slot_t *sl = &q->slots[k];
        if (sl->state != SLOT_FREE || sl->n_kept == 0 || r->n_ids == 0) continue;
        const float sim = (float)common_start(sl->kept, sl->n_kept, r->ids, r->n_ids) / (float)r->n_ids;
        if (sim > best_sim && sim > 0.1f) { best_sim = sim; best = k; }
    }
    if (best >= 0) {
        *save = best_sim * (float)r->n_ids / (float)q->slots[best].n_kept < 0.5f;
        return best;
    }
    for (int k = 0; k < q->n_slots; k++) {
        const slot_t *sl = &q->slots[k];
        if (sl->state != SLOT_FREE) continue;
        if (best < 0 || (sl->n_kept == 0) > (q->slots[best].n_kept == 0) ||
            ((sl->n_kept == 0) == (q->slots[best].n_kept == 0) && sl->t_last < q->slots[best].t_last)) best = k;
    }
    *save = 1;
    return best;
}

static int reuse_start(ag_sched *q, int k, const slot_t *r) {
    slot_t *sl = &q->slots[k];
    const int n_prefix = common_start(sl->kept, sl->n_kept, r->ids, r->n_ids);
    if (q->state_size == 0) {
        int n_past = n_prefix;
        if (n_past == r->n_ids && n_past > 0) n_past--;
        drop_checkpoints(sl, 0);
        if (n_past == 0) { ag_session_reset_slot(q->s, k); return 0; }
        ag_session_truncate_slot(q->s, k, n_past);
        if (getenv("AG_SAY_REUSE"))
            fprintf(stderr, "slot %d: kept %d tokens, the new prompt of %d shares %d; read from %d (cut back)\n", k, sl->n_kept, r->n_ids, n_prefix, n_past);
        return n_past;
    }
    const int n_swa = ag_session_window(q->s);
    int n_past = n_prefix, pos_next = n_prefix, from_ckpt = -1;
    if (n_past > 0 && n_past <= sl->n_kept) {
        const int pos_min = n_swa > 0 ? ag_session_slot_pos_min(q->s, k) : sl->n_kept - 1;
        const int pos_eval = pos_next - (n_past < r->n_ids ? 0 : 1);
        const int thold = (n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval) > 0 ? (n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval) : 0;
        if (pos_min >= thold) {
            for (int c = sl->n_ck - 1; c >= 0 && from_ckpt < 0; c--) {
                const int pmax = sl->ck[c].n_tokens - 1, pmin = n_swa > 0 ? ag_session_state_pos_min(q->s, sl->ck[c].state) : pmax;
                if (pmax > pos_next) continue;
                if (pmin < thold || pmin == 0) from_ckpt = c;
            }
            if (from_ckpt < 0) {
                n_past = pos_next = 0;
            } else {
                const int pmax = sl->ck[from_ckpt].n_tokens - 1;
                const int pmin = n_swa > 0 ? ag_session_state_pos_min(q->s, sl->ck[from_ckpt].state) : pmax;
                const int to = pmin + 1 > pmax ? pmin + 1 : pmax;
                if (to < pos_next) pos_next = to;
                n_past = pos_next < sl->ck[from_ckpt].n_tokens ? pos_next : sl->ck[from_ckpt].n_tokens;
            }
        }
    } else {
        n_past = pos_next = 0;
    }
    void *ck_state = from_ckpt >= 0 ? ck_ref(sl->ck[from_ckpt].state) : NULL;
    const int ck_n = from_ckpt >= 0 ? sl->ck[from_ckpt].n_tokens : 0;
    int keep = 0;
    for (int c = 0; c < sl->n_ck; c++) {
        if (sl->ck[c].n_tokens - 1 > pos_next || sl->ck[c].n_tokens > n_prefix) { ck_unref(sl->ck[c].state); continue; }
        sl->ck[keep++] = sl->ck[c];
    }
    sl->n_ck = keep;
    if (n_past == r->n_ids && n_past > 0) n_past--;
    int ok = 0;
    if (n_past > 0 && from_ckpt < 0 && (n_swa > 0 ? n_past <= sl->n_kept : n_past == sl->n_kept)) ok = 1;
    if (n_past > 0 && from_ckpt >= 0 && (n_swa > 0 ? n_past <= ck_n : n_past == ck_n)) {
        ag_session_load_slot(q->s, k, ck_state);
        ok = 1;
    }
    if (ck_state) ck_unref(ck_state);
    if (!ok) {
        n_past = 0;
        drop_checkpoints(sl, 0);
        ag_session_reset_slot(q->s, k);
        return 0;
    }
    ag_session_truncate_slot(q->s, k, n_past);
    if (getenv("AG_SAY_REUSE"))
        fprintf(stderr, "slot %d: kept %d tokens, the new prompt of %d shares %d; read from %d (%s)\n", k, sl->n_kept, r->n_ids, n_prefix,
                n_past, from_ckpt >= 0 ? "a checkpoint put back" : "the live state");
    return n_past;
}

static int share_start(ag_sched *q, int k, slot_t *sl, int n_past) {
    if (getenv("AG_NO_SHARE")) return n_past;
    int best_j = -1, best_c = n_past, best_ck = -1;
    for (int j = 0; j < q->n_slots; j++) {
        if (j == k) continue;
        const slot_t *o = &q->slots[j];
        const int have = ag_session_slot_past(q->s, j);
        if (have <= 0 || o->n_kept <= 0) continue;
        const int lcp = common_start(o->kept, o->n_kept < have ? o->n_kept : have, sl->ids, sl->n_ids);
        for (int c = 0; c < o->n_ck; c++) {
            const int at = o->ck[c].n_tokens;
            if (at <= lcp && at <= have && at < sl->n_ids && at > best_c) { best_c = at; best_j = j; best_ck = c; }
        }
        if (o->state == SLOT_FREE && have == o->n_kept && have <= lcp && have < sl->n_ids && have > best_c) {
            best_c = have; best_j = j; best_ck = -1;
        }
    }
    if (best_j < 0) return n_past;
    if (best_c % 256 != 0 && ag_session_free_blocks(q->s) == 0) return n_past;
    const slot_t *o = &q->slots[best_j];
    const double t0 = now_ms();
    drop_checkpoints(sl, 0);
    ag_session_reset_slot(q->s, k);
    if (ag_session_share_start(q->s, k, best_j, best_c) != 0) return 0;
    if (best_ck >= 0) ag_session_load_slot(q->s, k, o->ck[best_ck].state);
    else {
        void *tmp = malloc(q->state_size);
        ag_session_save_slot(q->s, best_j, tmp);
        ag_session_load_slot(q->s, k, tmp);
        free(tmp);
    }
    sl->kept = realloc(sl->kept, sizeof(int32_t) * (size_t)best_c);
    memcpy(sl->kept, sl->ids, sizeof(int32_t) * (size_t)best_c);
    sl->n_ck = 0;
    for (int c = 0; c < o->n_ck; c++)
        if (o->ck[c].n_tokens <= best_c) sl->ck[sl->n_ck++] = (ckpt_t){o->ck[c].n_tokens, ck_ref(o->ck[c].state), o->ck[c].size};
    if (getenv("AG_SAY_REUSE"))
        fprintf(stderr, "slot %d: the start of %d tokens shared from slot %d (%d whole blocks held by both, %s) in %.1f ms; read from %d\n",
                k, best_c, best_j, best_c / 256, best_ck >= 0 ? "its checkpoint there put back" : "its live state copied",
                now_ms() - t0, best_c);
    return best_c;
}

static void keep_checkpoint(ag_sched *q, int k, int n_tokens) {
    slot_t *sl = &q->slots[k];
    if (sl->n_ck + 1 >= MAX_CHECKPOINTS) {
        int last = -1, w = 0;
        for (int c = 0; c < sl->n_ck; c++) {
            if (last >= 0 && sl->ck[c].n_tokens <= last + 8192) { ck_unref(sl->ck[c].state); continue; }
            last = sl->ck[c].n_tokens;
            sl->ck[w++] = sl->ck[c];
        }
        sl->n_ck = w;
    }
    while (sl->n_ck >= MAX_CHECKPOINTS) {
        ck_unref(sl->ck[0].state);
        memmove(sl->ck, sl->ck + 1, sizeof(ckpt_t) * (size_t)(sl->n_ck - 1));
        sl->n_ck--;
    }
    for (int c = 0; c < sl->n_ck; c++)
        if (sl->ck[c].n_tokens == n_tokens) {
            ck_unref(sl->ck[c].state);
            memmove(sl->ck + c, sl->ck + c + 1, sizeof(ckpt_t) * (size_t)(sl->n_ck - c - 1));
            sl->n_ck--;
            break;
        }
    const double t0 = now_ms();
    const size_t used = ag_session_slot_state_used(q->s, k);
    void *st = ck_take(used, used + (16u << 20) >= q->state_size ? q->state_size : used + (16u << 20));
    if (!st) st = ck_new(used);
    const double t1 = now_ms();
    ag_session_save_slot(q->s, k, st);
    st = ck_fit(st, used);
    if (getenv("AG_SAY_TIMES"))
        fprintf(stderr, "checkpoint at %d tokens, %.1f MiB: memory had in %.1f ms, copied from the card in %.1f\n", n_tokens,
                used / 1048576.0, t1 - t0, now_ms() - t1);
    sl->ck[sl->n_ck].n_tokens = n_tokens;
    sl->ck[sl->n_ck].size = used;
    sl->ck[sl->n_ck++].state = st;
}

static void set_back(ag_sched *q, int k) {
    slot_t *sl = &q->slots[k];
    const int wrote = sl->n_kept > sl->n_ids ? sl->n_kept - sl->n_ids : 0;
    if (getenv("AG_SAY_REUSE"))
        fprintf(stderr, "request %d set back from slot %d (the pool full): %d prompt tokens and %d written go first in the queue\n", sl->req, k,
                sl->n_ids, sl->written);
    slot_t r = *sl;
    sl->media = NULL, sl->n_media = 0;
    r.ids = malloc(sizeof(int32_t) * (size_t)(sl->n_ids + sl->written + 1));
    memcpy(r.ids, sl->ids, sizeof(int32_t) * (size_t)sl->n_ids);
    int n = sl->n_ids;
    for (int i = sl->n_ids; i < sl->n_kept; i++) r.ids[n++] = sl->kept[i];
    if (sl->state == SLOT_WRITING) r.ids[n++] = sl->sampled;
    (void)wrote;
    r.n_ids = n;
    r.n_predict = sl->n_predict - sl->written;
    r.written = 0;
    r.kept = NULL;
    r.n_kept = 0;
    r.n_ck = 0;
    r.state = SLOT_FREE;
    sl->smp = NULL;
    sl->has_sp = 0;
    sl->gr = NULL, sl->gbnf = NULL, sl->prefill = NULL, sl->n_prefill = 0;
    sl->lazy = 0, sl->patterns = NULL, sl->patterns_len = 0, sl->trig = NULL, sl->n_trig = 0;
    free(sl->ids);
    sl->ids = NULL;
    drop_checkpoints(sl, 0);
    sl->n_kept = 0;
    sl->state = SLOT_FREE;
    ag_session_reset_slot(q->s, k);
    if (q->n_wait == q->cap_wait) {
        q->cap_wait = q->cap_wait ? q->cap_wait * 2 : 8;
        q->wait = realloc(q->wait, sizeof(slot_t) * (size_t)q->cap_wait);
    }
    memmove(q->wait + 1, q->wait, sizeof(slot_t) * (size_t)q->n_wait);
    q->wait[0] = r;
    q->n_wait++;
}

static int purge_idle(ag_sched *q) {
    int v = -1;
    for (int k = 0; k < q->n_slots; k++) {
        const slot_t *sl = &q->slots[k];
        if (sl->state == SLOT_FREE && ag_session_slot_past(q->s, k) > 0 && (v < 0 || sl->t_last < q->slots[v].t_last)) v = k;
    }
    if (v < 0) return 0;
    if (getenv("AG_SAY_REUSE"))
        fprintf(stderr, "slot %d idle: its kept %d tokens given up for the pool\n", v, ag_session_slot_past(q->s, v));
    ram_save(q, v);
    ram_update(q);
    slot_clear(q, v);
    return 1;
}

static int last_started(const ag_sched *q) {
    int v = -1;
    for (int k = 0; k < q->n_slots; k++)
        if (q->slots[k].state != SLOT_FREE && (v < 0 || q->slots[k].started > q->slots[v].started)) v = k;
    return v;
}

static void kept_push(slot_t *sl, int32_t id, int cap) {
    if (sl->n_kept < cap) sl->kept[sl->n_kept++] = id;
}

static ag_media *media_at(const slot_t *sl, int i) {
    for (int m = 0; m < sl->n_media; m++)
        if (sl->media[m].start == i) return &sl->media[m];
    return NULL;
}

static int media_next(const slot_t *sl, int i) {
    int best = -1;
    for (int m = 0; m < sl->n_media; m++)
        if (sl->media[m].start >= i && (best < 0 || sl->media[m].start < best)) best = sl->media[m].start;
    return best;
}

static int media_shift(const slot_t *sl, int n) {
    int shift = 0;
    for (int m = 0; m < sl->n_media; m++)
        if (sl->media[m].start + sl->media[m].n_tokens <= n) shift += sl->media[m].n_pos - sl->media[m].n_tokens;
    return shift;
}

static int media_cut(const slot_t *sl, int n) {
    for (int m = 0; m < sl->n_media; m++)
        if (sl->media[m].start < n && n < sl->media[m].start + sl->media[m].n_tokens) return 1;
    return 0;
}

static int sound_read(ag_sched *q, const ag_media *md, float *embd, char *why, size_t why_len) {
    const ag_audio_facts *af = ag_audio_facts_get(q->audio);
    const int frames = ag_audio_frames(af, md->snd->n);
    if (frames <= 0 || ag_audio_tokens(af, md->snd->n) != md->n_tokens) { snprintf(why, why_len, "the sound's piece is not the size its tokens say"); return -1; }
    float *mel = malloc(sizeof(float) * (size_t)af->n_mel * (size_t)frames);
    if (!mel) { snprintf(why, why_len, "no memory for the sound's spectrum"); return -1; }
    const int rc = ag_audio_mel(q->audio, md->snd->samples, md->snd->n, mel, why, why_len) == 0 &&
                   ag_audio_encode(q->audio, mel, frames, embd, why, why_len) == 0 ? 0 : -1;
    free(mel);
    return rc;
}

static int media_read(ag_sched *q, int k, slot_t *sl, ag_media *md, char *why, size_t why_len) {
    if (md->snd && !q->audio) { snprintf(why, why_len, "this model hears no sound: it has no sound part"); return -1; }
    if (!md->snd && (!q->vision || !md->pic)) { snprintf(why, why_len, "this model reads no pictures: it has no picture part"); return -1; }
    const int n_out = md->snd ? ag_audio_facts_get(q->audio)->n_out : ag_vision_facts_get(q->vision)->n_out;
    const int plain = md->snd ? 1 : md->pic->plain, noncausal = md->snd ? 0 : ag_vision_facts_get(q->vision)->noncausal_swa;
    const int T = md->n_tokens;
    float *embd = malloc(sizeof(float) * (size_t)n_out * (size_t)T);
    const double tv = now_ms();
    if (!embd || (md->snd ? sound_read(q, md, embd, why, why_len) : ag_vision_encode(q->vision, md->pic, embd, why, why_len)) != 0) {
        free(embd);
        return -1;
    }
    const double te = now_ms();
    const int p0 = ag_session_slot_past(q->s, k) + ag_session_shift(q->s, k);
    int32_t *pos4 = malloc(sizeof(int32_t) * 4 * 512);
    int rc = 0;
    for (int off = 0; off < T && rc == 0; off += 512) {
        const int n = T - off < 512 ? T - off : 512;
        for (int i = 0; i < n; i++) {
            const int idx = off + i;
            if (plain) pos4[i] = p0 + idx;
            else pos4[i] = p0, pos4[n + i] = p0 + idx / md->nx, pos4[2 * n + i] = p0 + idx % md->nx, pos4[3 * n + i] = 0;
        }
        if (getenv("AG_TRACE")) fprintf(stderr, "%s pass of %d: positions %d %d %d ... %d (plain %d, past %d, shift %d)\n", md->snd ? "sound" : "picture", n,
                                        pos4[0], n > 1 ? pos4[1] : -1, n > 2 ? pos4[2] : -1, plain ? pos4[n - 1] : pos4[n + n - 1], plain,
                                        ag_session_slot_past(q->s, k), ag_session_shift(q->s, k));
        rc = ag_session_pass_embd(q->s, k, n, embd + (size_t)off * n_out, pos4, noncausal, why, why_len);
    }
    free(pos4);
    free(embd);
    if (getenv("AG_SAY_TIMES"))
        fprintf(stderr, "%s of %d tokens: encoded in %.1f ms, its passes in %.1f ms\n", md->snd ? "sound" : "picture", T, te - tv, now_ms() - te);
    if (rc != 0) return -1;
    ag_session_set_shift(q->s, k, ag_session_shift(q->s, k) + md->n_pos - T);
    for (int i = md->start; i < md->start + T; i++) kept_push(sl, sl->ids[i], sl->n_ids + sl->n_predict + 1);
    sl->done += T;
    return 0;
}

int ag_sched_step(ag_sched *q, char *why, size_t why_len) {
    q->clock++;
    store_news(q);
    while (q->n_wait > 0) {
        int save = 0;
        const int k = choose_slot(q, &q->wait[0], &save);
        if (k < 0) break;
        if (q->ram_on && (save || ram_find_better(q, k, &q->wait[0]) >= 0)) ram_take(q, k, &q->wait[0]);
        slot_t *sl = &q->slots[k];
        const int32_t *kept = sl->kept;
        const int n_kept = sl->n_kept, n_ck = sl->n_ck;
        ckpt_t ck[MAX_CHECKPOINTS];
        memcpy(ck, sl->ck, sizeof(ck));
        slot_t r = q->wait[0];
        memmove(q->wait, q->wait + 1, sizeof(slot_t) * (size_t)(q->n_wait - 1));
        q->n_wait--;
        r.kept = (int32_t *)kept;
        r.n_kept = n_kept;
        memcpy(r.ck, ck, sizeof(ck));
        r.n_ck = n_ck;
        *sl = r;
        sl->state = SLOT_PROMPT;
        sl->n_draft = 0, sl->drafts = sl->drafts_kept = 0, sl->mtp_off = 0, sl->all_stood = 0;
        int n_past = share_start(q, k, sl, reuse_start(q, k, sl));
        if (media_cut(sl, n_past)) {
            drop_checkpoints(sl, 0);
            ag_session_reset_slot(q->s, k);
            n_past = 0;
        }
        ag_session_set_shift(q->s, k, media_shift(sl, n_past));
        if (getenv("AG_SAY_REUSE") && sl->n_media)
            fprintf(stderr, "slot %d: %d pictures, read from %d, its words moved on by %d\n", k, sl->n_media, n_past, media_shift(sl, n_past));
        sl->done = n_past;
        sl->cached = n_past;
        sl->n_kept = n_past;
        sl->checkpoint = sl->n_ck > 0 ? sl->ck[sl->n_ck - 1].n_tokens : -1;
        sl->kept = realloc(sl->kept, sizeof(int32_t) * (size_t)(n_past + sl->n_ids + sl->n_predict + 1));
        sl->t_last = q->clock;
        sl->started = q->clock * 4096 + k;
        if (sl->has_sp && !sl->smp) {
            sl->smp = ag_sampler_new(&sl->sp, ag_model_n_vocab(q->m));
            for (int i = 0; i < sl->n_ids; i++)
                if (sl->ids[i] >= 0) ag_sampler_accept(sl->smp, sl->ids[i]);
        }
        if (sl->gbnf && !sl->gr) {
            char gwhy[256];
            if (!q->gvocab) {
                const int nv = ag_model_n_vocab(q->m);
                q->gvocab = ag_grammar_vocab_new(q->m);
                q->all_ids = malloc(sizeof(int32_t) * (size_t)nv);
                for (int i = 0; i < nv; i++) q->all_ids[i] = i;
                q->gram_logits = malloc(sizeof(float) * (size_t)nv);
            }
            const char *pats[16];
            size_t n_pats = 0;
            for (size_t at = 0; at < sl->patterns_len && n_pats < 16; at += strlen(sl->patterns + at) + 1) pats[n_pats++] = sl->patterns + at;
            sl->gr = ag_grammar_new(q->gvocab, sl->gbnf, "root", sl->lazy, pats, n_pats, sl->trig, (size_t)sl->n_trig, gwhy, sizeof(gwhy));
            for (int i = 0; sl->gr && i < sl->n_prefill; i++)
                if (ag_grammar_accept(sl->gr, sl->prefill[i], gwhy, sizeof(gwhy)) != 0) { ag_grammar_free(sl->gr); sl->gr = NULL; }
            if (!sl->gr) {
                fprintf(stderr, "aigearbox: request %d's grammar could not be made: %s\n", sl->req, gwhy);
                finish(sl, AG_END_FAILED);
                continue;
            }
        }
        if (sl->n_ids <= 0 || sl->n_predict <= 0) finish(sl, AG_END_LENGTH);
    }
    for (;;) {
        int need = 0;
        for (int k = 0; k < q->n_slots; k++)
            if (q->slots[k].state == SLOT_WRITING) need += ag_session_blocks_needed(q->s, k, 1);
        if (need <= ag_session_free_blocks(q->s)) break;
        if (purge_idle(q)) continue;
        const int v = last_started(q);
        if (v < 0) break;
        set_back(q, v);
    }
    int budget = ag_session_free_blocks(q->s);
    for (int k = 0; k < q->n_slots; k++)
        if (q->slots[k].state == SLOT_WRITING) budget -= ag_session_blocks_needed(q->s, k, 1);
    const int ub = ag_session_ubatch(q->s), sched_batch = ub > AG_SCHED_BATCH ? ub : AG_SCHED_BATCH;
    const int cap = sched_batch + q->n_slots + AG_SPEC_DRAFTS;
    int at_work = 0, spec_k = -1;
    for (int k = 0; k < q->n_slots; k++)
        if (q->slots[k].state != SLOT_FREE) at_work++, spec_k = q->slots[k].state == SLOT_WRITING ? k : spec_k;
    if (!(q->mtp || q->loop) || at_work != 1 || spec_k < 0 || q->slots[spec_k].n_draft < 1) spec_k = -1;
    int spec_n = 0;
    int *bslot = malloc(sizeof(int) * (size_t)cap), n = 0;
    int32_t *btok = malloc(sizeof(int32_t) * (size_t)cap);
    char *bout = calloc((size_t)cap, 1);
    for (int k = 0; k < q->n_slots; k++) q->slots[k].i_batch = -1;
    for (int k = 0; k < q->n_slots; k++) {
        slot_t *sl = &q->slots[k];
        if (sl->state != SLOT_WRITING) continue;
        bslot[n] = k;
        btok[n] = sl->sampled;
        bout[n] = 1;
        sl->i_batch = n++;
        kept_push(sl, sl->sampled, sl->n_ids + sl->n_predict + 1);
        if (k == spec_k)
            for (int d = 0; d < sl->n_draft && sl->written + d + 1 < sl->n_predict; d++) {
                bslot[n] = k, btok[n] = sl->draft[d], bout[n] = 1, n++;
                spec_n = d + 2;
                sl->drafts++;
            }
        sl->n_draft = 0;
    }
    for (int k = 0; k < q->n_slots && n < sched_batch; k++) {
        slot_t *sl = &q->slots[k];
        if (sl->state != SLOT_PROMPT) continue;
        int media_wait = 0, had_media = 0;
        for (ag_media *md; sl->state == SLOT_PROMPT && (md = media_at(sl, sl->done)) != NULL;) {
            while (ag_session_blocks_needed(q->s, k, md->n_tokens) > ag_session_free_blocks(q->s))
                if (!purge_idle(q)) break;
            if (ag_session_blocks_needed(q->s, k, md->n_tokens) > ag_session_free_blocks(q->s)) { media_wait = 1; break; }
            char mwhy[512];
            if (media_read(q, k, sl, md, mwhy, sizeof(mwhy)) != 0) {
                fprintf(stderr, "aigearbox: request %d's picture could not be read: %s\n", sl->req, mwhy);
                finish(sl, AG_END_FAILED);
                break;
            }
            had_media = 1;
            budget = ag_session_free_blocks(q->s);
            for (int j = 0; j < q->n_slots; j++)
                if (q->slots[j].state == SLOT_WRITING) budget -= ag_session_blocks_needed(q->s, j, 1);
        }
        if (media_wait || sl->state != SLOT_PROMPT) continue;
        if (sl->done >= sl->n_ids) {
            fprintf(stderr, "aigearbox: request %d's prompt ends with a picture; its template puts words after one\n", sl->req);
            finish(sl, AG_END_FAILED);
            continue;
        }
        int room = sched_batch - n;
        const int next_pic = media_next(sl, sl->done);
        if (next_pic >= 0 && next_pic - sl->done < room) room = next_pic - sl->done;
        const int want = room < sl->n_ids - sl->done ? room : sl->n_ids - sl->done;
        while (ag_session_slot_spare(q->s, k) + (budget > 0 ? budget : 0) * 256 < want) {
            const int before_free = ag_session_free_blocks(q->s);
            if (!purge_idle(q)) break;
            budget += ag_session_free_blocks(q->s) - before_free;
        }
        const int by_blocks = ag_session_slot_spare(q->s, k) + (budget > 0 ? budget : 0) * 256;
        if (by_blocks < room) room = by_blocks;
        if (room <= 0) continue;
        const int start = sl->done, before = sl->checkpoint;
        const int no_ck = q->state_size == 0 || sl->score != NULL || getenv("AG_NO_CHECKPOINTS") != NULL;
        const int end = no_ck ? start + (room < sl->n_ids - start ? room : sl->n_ids - start)
                              : ag_prompt_fill(sl->n_ids, sl->starts, sl->n_starts, start, room, &sl->checkpoint);
        budget -= ag_session_blocks_needed(q->s, k, end - start);
        if (!no_ck && sl->checkpoint != before) {
            if (had_media) sl->checkpoint = before;
            else keep_checkpoint(q, k, start);
        }
        for (int i = start; i < end; i++) kept_push(sl, sl->ids[i], sl->n_ids + sl->n_predict + 1);
        for (int i = start; i < end; i++) {
            bslot[n] = k;
            btok[n++] = sl->ids[i];
        }
        sl->done = end;
        if (end == sl->n_ids) {
            bout[n - 1] = 1;
            sl->i_batch = n - 1;
        }
    }
    if (n == 0) {
        int waiting = 0;
        for (int k = 0; k < q->n_slots; k++) waiting += q->slots[k].state == SLOT_PROMPT;
        if (waiting > 1) set_back(q, last_started(q));
        else if (waiting == 1) {
            snprintf(why, why_len, "the pool cannot give the waiting request a single cell (%d blocks free of %d)",
                     ag_session_free_blocks(q->s), ag_session_pool_cells(q->s) / 256);
            free(bslot);
            free(btok);
            free(bout);
            return -1;
        }
    }
    int rc = 0;
    const double t_pass = now_ms();
    if (n > 0) {
        ag_split *sp = malloc(sizeof(ag_split) * (size_t)(n + 1));
        int *order = malloc(sizeof(int) * (size_t)n);
        const int n_sp = ag_split_equal(bslot, n, ub, 0, sp, n + 1, order);
        int32_t *ptok = malloc(sizeof(int32_t) * (size_t)ub);
        int *outs = malloc(sizeof(int) * (size_t)ub);
        for (int p = 0; p < n_sp && rc == 0; p++) {
            const int len = sp[p].n_seqs * sp[p].n_seq_tokens;
            int n_outs = 0;
            for (int t = 0; t < len; t++) {
                ptok[t] = btok[sp[p].idx[t]];
                if (bout[sp[p].idx[t]]) outs[n_outs++] = t;
            }
            int cand = n_outs > 0 && !card_choice_off();
            for (int o = 0; o < n_outs && cand; o++) {
                const slot_t *sl = &q->slots[bslot[sp[p].idx[outs[o]]]];
                if (sl->smp && !ag_sampler_cand_ok(sl->smp, AG_CAND)) cand = 0;
                if (sl->n_score) cand = 0;
            }
            const int check = spec_n > 0 && sp[p].n_seqs == 1 && sp[p].seqs[0] == spec_k && sp[p].n_seq_tokens == spec_n;
            if (check) ag_session_check_next(q->s, spec_n);
            int check_keep = 0;
            rc = cand ? ag_session_pass_cand(q->s, sp[p].seqs, sp[p].n_seqs, sp[p].n_seq_tokens, ptok, outs, n_outs, AG_CAND, q->cand_ids,
                                             q->cand_vals, why, why_len)
                      : ag_session_pass_out(q->s, sp[p].seqs, sp[p].n_seqs, sp[p].n_seq_tokens, ptok, outs, n_outs, q->logits, why, why_len);
            const int nv = ag_model_n_vocab(q->m);
            for (int o = 0; o < n_outs && rc == 0; o++) {
                slot_t *sl = &q->slots[bslot[sp[p].idx[outs[o]]]];
                if (check && o > 0 && (sl->state != SLOT_WRITING || sl->sampled != ptok[o])) break;
                if (check) {
                    check_keep = o + 1;
                    if (o > 0) sl->drafts_kept++, kept_push(sl, ptok[o], sl->n_ids + sl->n_predict + 1);
                }
                const float *l = q->logits + (size_t)o * nv;
                int32_t best = 0;
                const double tw = now_ms();
                if (sl->n_score) {
                    float *v = malloc(sizeof(float) * (size_t)sl->n_score);
                    for (int i = 0; i < sl->n_score; i++) v[i] = sl->score[i] >= 0 && sl->score[i] < nv ? l[sl->score[i]] : -INFINITY;
                    sl->on_score(sl->req, v, sl->n_score, sl->ud);
                    free(v);
                    finish(sl, AG_END_LENGTH);
                    continue;
                }
                if (cand) {
                    const int32_t *ci = q->cand_ids + (size_t)o * AG_CAND;
                    const float *cv = q->cand_vals + (size_t)o * AG_CAND;
                    if (getenv("AG_CHECK_CAND")) check_cand(q, o, ci, cv);
                    if (getenv("AG_SAY_TOP")) {
                        int t[3] = {-1, -1, -1};
                        for (int i = 0; i < AG_CAND; i++)
                            for (int r = 0; r < 3; r++)
                                if (t[r] < 0 || cv[i] > cv[t[r]]) { for (int s = 2; s > r; s--) t[s] = t[s - 1]; t[r] = i; break; }
                        fprintf(stderr, "top:");
                        for (int r = 0; r < 3 && t[r] >= 0; r++) {
                            char piece[64];
                            const int k = ag_token_piece(q->m, ci[t[r]], 1, piece, sizeof(piece) - 1);
                            piece[k > 0 && k < (int)sizeof(piece) ? k : 0] = 0;
                            fprintf(stderr, " [%s] %.4f", piece, cv[t[r]]);
                        }
                        fprintf(stderr, "\n");
                    }
                    if (sl->smp) {
                        best = ag_sampler_sample_cand(sl->smp, ci, cv, AG_CAND);
                    } else {
                        int b = 0;
                        for (int i = 1; i < AG_CAND; i++)
                            if (cv[i] > cv[b] || (cv[i] == cv[b] && ci[i] < ci[b])) b = i;
                        best = ci[b];
                    }
                } else if (sl->smp) {
                    best = ag_sampler_sample(sl->smp, l);
                } else {
                    for (int i = 1; i < nv; i++)
                        if (l[i] > l[best]) best = i;
                }
                if (sl->gr && !ag_grammar_takes(sl->gr, best)) {
                    float *g = q->gram_logits;
                    if (!cand) memcpy(g, l, sizeof(float) * (size_t)nv);
                    else if (ag_session_last_logits(q->s, o, g, why, why_len) != 0) { rc = -1; break; }
                    ag_grammar_apply(sl->gr, q->all_ids, g, (size_t)nv);
                    if (sl->smp) {
                        best = ag_sampler_sample(sl->smp, g);
                    } else {
                        best = 0;
                        for (int i = 1; i < nv; i++)
                            if (g[i] > g[best]) best = i;
                    }
                }
                if (sl->smp) ag_sampler_accept(sl->smp, best);
                if (sl->gr) {
                    char gw[160];
                    if (ag_grammar_accept(sl->gr, best, gw, sizeof(gw)) != 0) fprintf(stderr, "aigearbox: request %d's grammar: %s\n", sl->req, gw);
                }
                if (len == 1) ag_times[3] += now_ms() - tw;
                if (getenv("AG_SAY_GAP")) {
                    int next = best == 0 ? 1 : 0;
                    for (int i = 0; i < nv; i++)
                        if (i != best && l[i] > l[next]) next = i;
                    fprintf(stderr, "gap: request %d word %d: %d over %d by %.4f\n", sl->req, sl->written, best, next, l[best] - l[next]);
                }
                if (ag_token_is_eog(q->m, best)) { finish(sl, AG_END_EOG); continue; }
                sl->on_id(sl->req, best, 0, sl->ud);
                sl->written++;
                if (sl->written >= sl->n_predict) { finish(sl, AG_END_LENGTH); continue; }
                sl->sampled = best;
                sl->state = SLOT_WRITING;
            }
            if (check) {
                slot_t *ss = &q->slots[spec_k];
                ss->all_stood = check_keep == spec_n;
                if (q->mtp_floor > 0.0f && ss->drafts >= 24 && (float)ss->drafts_kept < q->mtp_floor * (float)ss->drafts) {
                    ss->mtp_off = 1, ss->n_draft = 0;
                    if (getenv("AG_SAY_SPEC")) fprintf(stderr, "aigearbox: request %d leaves its MTP layer (%ld of %ld stood)\n", ss->req, ss->drafts_kept, ss->drafts);
                }
            }
            if (rc == 0 && check && check_keep < spec_n && ag_session_check_keep(q->s, spec_k, spec_n, check_keep, why, why_len) != 0) rc = -1;
            if (rc == 0 && (q->mtp || q->loop)) mtp_after(q, &sp[p], ptok, check ? check_keep : 0);
        }
        free(ptok), free(outs);
        free(sp), free(order);
        if (n >= 64) {
            const double per = (now_ms() - t_pass) / n;
            q->ms_per_token = q->ms_per_token > 0 ? 0.7 * q->ms_per_token + 0.3 * per : per;
        }
    }
    free(bslot);
    free(btok);
    free(bout);
    if (rc != 0) return -1;
    int busy = q->n_wait;
    for (int k = 0; k < q->n_slots; k++) busy += q->slots[k].state != SLOT_FREE;
    return busy;
}
