#define _GNU_SOURCE
#include "library.h"
#include "aigearbox/music.h"
#include "aigearbox/video.h"
#include "aigearbox/picture.h"
#include "aigearbox/lips.h"
#include "aigearbox/separate.h"
#include "aigearbox/speak.h"
#include "aigearbox/vision.h"

#pragma GCC diagnostic ignored "-Wformat-truncation"

#include <dirent.h>
#include <stdint.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "fetch.h"
#include "sha256.h"
#include "yaml.h"
#include "aigearbox/model.h"

#define OLLAMA_REGISTRY "registry.ollama.ai"

typedef struct {
    char name[256], path[4096];
} named_file_t;

struct ag_library {
    char dir[4096];
    pthread_mutex_t mu;
    ag_entry *e;
    int n, cap;
    named_file_t *files;
    int n_files;
    long long dir_sec, dir_nsec;
    ag_entry *cards;
    int n_cards, cap_cards;
};

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)(n > 0 ? n : 0) + 1);
    const size_t got = fread(s, 1, (size_t)(n > 0 ? n : 0), f);
    fclose(f);
    s[got] = 0;
    if (len) *len = got;
    return s;
}

static int write_whole(const char *path, const char *s, size_t n) {
    char tmp[4200];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    const int ok = fwrite(s, 1, n, f) == n;
    if (fclose(f) != 0 || !ok) { unlink(tmp); return -1; }
    return rename(tmp, path);
}

static int mkdirs(const char *dir) {
    char d[4096];
    snprintf(d, sizeof(d), "%s", dir);
    for (char *p = d + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(d, 0755) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    return mkdir(d, 0755) != 0 && errno != EEXIST ? -1 : 0;
}

static long long file_size(const char *path) {
    struct stat sb;
    return stat(path, &sb) == 0 ? (long long)sb.st_size : 0;
}

static const jv *get(const jv *m, const char *k) { return m && m->t == J_MAP ? jv_get(m, k) : NULL; }
static int str_of(const jv *v, char *out, size_t n) {
    if (!v || v->t != J_STR) return 0;
    snprintf(out, n, "%.*s", (int)v->u.s.n, v->u.s.s);
    return 1;
}
static int num_of(const jv *v, double *out) {
    if (!v) return 0;
    if (v->t == J_INT) { *out = (double)v->u.i; return 1; }
    if (v->t == J_FLOAT) { *out = v->u.f; return 1; }
    return 0;
}

static void sampling_from(ag_entry *e, const jv *p, int ollama) {
    double v;
    if (!p || p->t != J_MAP) return;
    if (num_of(jv_get(p, "temperature"), &v)) e->temperature = v, e->has |= AG_FD_TEMPERATURE;
    if (num_of(jv_get(p, "top_p"), &v)) e->top_p = v, e->has |= AG_FD_TOP_P;
    if (num_of(jv_get(p, "top_k"), &v)) e->top_k = (int)v, e->has |= AG_FD_TOP_K;
    if (num_of(jv_get(p, "min_p"), &v)) e->min_p = v, e->has |= AG_FD_MIN_P;
    if (num_of(jv_get(p, "repeat_penalty"), &v)) e->repeat_penalty = v, e->has |= AG_FD_REPEAT_PENALTY;
    if (num_of(jv_get(p, "presence_penalty"), &v)) e->presence_penalty = v, e->has |= AG_FD_PRESENCE_PENALTY;
    if (num_of(jv_get(p, "frequency_penalty"), &v)) e->frequency_penalty = v, e->has |= AG_FD_FREQUENCY_PENALTY;
    if (num_of(jv_get(p, "repeat_last_n"), &v)) e->repeat_last_n = (int)v, e->has |= AG_FD_REPEAT_LAST_N;
    if (ollama && num_of(jv_get(p, "num_ctx"), &v)) e->n_ctx = (int)v;
    if (ollama && num_of(jv_get(p, "num_thread"), &v)) e->threads = (int)v;
    const jv *st = ollama ? jv_get(p, "stop") : NULL;
    size_t at = strlen(e->stopwords);
    for (size_t i = 0; st && st->t == J_LIST && i < st->u.l.n; i++) {
        const jv *w = st->u.l.a[i];
        if (!w || w->t != J_STR || !w->u.s.n || at + w->u.s.n + 2 > sizeof(e->stopwords)) continue;
        if (at) e->stopwords[at++] = '\n';
        memcpy(e->stopwords + at, w->u.s.s, w->u.s.n);
        at += w->u.s.n;
        e->stopwords[at] = 0;
    }
}

static void add_entry(ag_library *l, const ag_entry *e) {
    for (int i = 0; i < l->n; i++)
        if (!strcmp(l->e[i].name, e->name)) return;
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 16;
        l->e = realloc(l->e, sizeof(ag_entry) * (size_t)l->cap);
    }
    l->e[l->n++] = *e;
}

static void read_settings(ag_library *l, const char *fname) {
    char path[4400];
    snprintf(path, sizeof(path), "%s/%s", l->dir, fname);
    size_t n = 0;
    char *s = read_file(path, &n);
    if (!s) return;
    jarena *a = jarena_new();
    char why[256];
    jv *c = yaml_parse(a, s, n, why, sizeof(why));
    free(s);
    if (!c || c->t != J_MAP) { jarena_free(a); return; }
    ag_entry e = {0};
    snprintf(e.source, sizeof(e.source), "settings");
    if (!str_of(get(c, "name"), e.name, sizeof(e.name))) snprintf(e.name, sizeof(e.name), "%.*s", (int)(strlen(fname) - 5), fname);
    str_of(get(c, "backend"), e.backend, sizeof(e.backend));
    const jv *params = get(c, "parameters");
    char rel[4096] = "";
    str_of(get(params, "model"), rel, sizeof(rel));
    if (rel[0]) snprintf(e.file, sizeof(e.file), rel[0] == '/' ? "%s" : "%s/%s", rel[0] == '/' ? rel : l->dir, rel);
    char mm[4096] = "";
    if (str_of(get(c, "mmproj"), mm, sizeof(mm)) && mm[0])
        snprintf(e.mmproj, sizeof(e.mmproj), mm[0] == '/' ? "%s" : "%s/%s", mm[0] == '/' ? mm : l->dir, mm);
    double v;
    if (num_of(get(c, "context_size"), &v)) e.n_ctx = (int)v;
    if (num_of(get(c, "cache_bits"), &v) && (v == 8 || v == 16)) e.cache_bits = (int)v;
    if (num_of(get(c, "loops"), &v) && v >= 1 && v <= 16) e.loops = (int)v;
    const jv *ss = get(c, "self_speculation");
    e.self_spec = ss && ((ss->t == J_BOOL && ss->u.b) || (ss->t == J_STR && ss->u.s.n == 4 && !strncmp(ss->u.s.s, "true", 4)));
    const jv *ow = get(c, "context_own");
    e.own_ctx = ow && ((ow->t == J_BOOL && ow->u.b) || (ow->t == J_STR && ow->u.s.n == 4 && !strncmp(ow->u.s.s, "true", 4)));
    if (num_of(get(c, "threads"), &v)) e.threads = (int)v;
    if (num_of(get(c, "card_sms"), &v)) e.card_sms = (int)v;
    if (!str_of(get(c, "cpu_cores"), e.cpu_cores, sizeof(e.cpu_cores)) && num_of(get(c, "cpu_cores"), &v))
        snprintf(e.cpu_cores, sizeof(e.cpu_cores), "%d", (int)v);
    sampling_from(&e, params, 0);
    e.card = -1;
    snprintf(e.card_file, sizeof(e.card_file), "%s", fname);
    if (num_of(get(c, "slots"), &v)) e.slots = (int)v;
    if (num_of(get(c, "card"), &v)) e.card = (int)v;
    {
        const jv *kp = get(c, "keep");
        e.keep = kp && ((kp->t == J_BOOL && kp->u.b) || (kp->t == J_INT && kp->u.i) || (kp->t == J_STR && kp->u.s.n == 4 && !strncmp(kp->u.s.s, "true", 4)));
        const jv *pi = get(c, "pictures");
        e.no_pictures = pi && ((pi->t == J_BOOL && !pi->u.b) || (pi->t == J_STR && pi->u.s.n == 5 && !strncmp(pi->u.s.s, "false", 5)));
        double cb;
        if (num_of(get(c, "card_bytes"), &cb) && cb > 0) e.card_bytes = (long long)cb;
    }
    char pl[32] = "";
    if (str_of(get(c, "placement"), pl, sizeof(pl)))
        e.placement = !strcmp(pl, "card") ? AG_PLACE_CARD + 1 : !strcmp(pl, "memory") ? AG_PLACE_CARD_MEMORY + 1 : !strcmp(pl, "nvme") ? AG_PLACE_CARD_MEMORY_NVME + 1 : 0;
    str_of(get(c, "system_prompt"), e.system_prompt, sizeof(e.system_prompt));
    if (get(c, "template") && get(c, "template")->t == J_STR && get(c, "template")->u.s.n) snprintf(e.template_card, sizeof(e.template_card), "%s", fname);
    const jv *sw = get(c, "stopwords");
    for (size_t i = 0; sw && sw->t == J_LIST && i < sw->u.l.n; i++) {
        char w[256];
        if (!str_of(sw->u.l.a[i], w, sizeof(w))) continue;
        const size_t at = strlen(e.stopwords);
        snprintf(e.stopwords + at, sizeof(e.stopwords) - at, "%s%s", at ? "\n" : "", w);
    }
    if (str_of(get(c, "from"), e.from, sizeof(e.from)) && e.from[0] && !rel[0]) {
        struct stat cs;
        if (stat(path, &cs) == 0) e.mtime = cs.st_mtim.tv_sec, e.mtime_ns = cs.st_mtim.tv_nsec;
        if (l->n_cards == l->cap_cards) {
            l->cap_cards = l->cap_cards ? l->cap_cards * 2 : 8;
            l->cards = realloc(l->cards, sizeof(ag_entry) * (size_t)l->cap_cards);
        }
        l->cards[l->n_cards++] = e;
        jarena_free(a);
        return;
    }
    e.size = (e.file[0] ? file_size(e.file) : 0) + (e.mmproj[0] ? file_size(e.mmproj) : 0);
    struct stat sb;
    if (stat(path, &sb) == 0) e.mtime = sb.st_mtim.tv_sec, e.mtime_ns = sb.st_mtim.tv_nsec;
    {
        unsigned long long h = 1469598103934665603ULL;
        for (const char *p = e.file; *p; p++) h = (h ^ (unsigned char)*p) * 1099511628211ULL;
        h ^= (unsigned long long)e.size * 31ULL + (unsigned long long)e.mtime;
        const unsigned long long h2 = h * 6364136223846793005ULL + 1442695040888963407ULL;
        snprintf(e.digest, sizeof(e.digest), "%016llx%016llx%016llx%016llx", h, h2, h ^ h2, h2 * 31ULL + 7ULL);
    }
    add_entry(l, &e);
    jarena_free(a);
}

static void ollama_name(const char *host, const char *ns, const char *model, const char *tag, char *out, size_t n) {
    if (!strcmp(host, OLLAMA_REGISTRY) && !strcmp(ns, "library")) snprintf(out, n, "%s:%s", model, tag);
    else if (!strcmp(host, OLLAMA_REGISTRY)) snprintf(out, n, "%s/%s:%s", ns, model, tag);
    else snprintf(out, n, "%s/%s/%s:%s", host, ns, model, tag);
}

static void blob_path(const ag_library *l, const char *digest, char *out, size_t n) {
    const char *hex = !strncmp(digest, "sha256:", 7) ? digest + 7 : digest;
    snprintf(out, n, "%s/ollama/blobs/sha256-%s", l->dir, hex);
}

static void companions_make(ag_library *l, const jv *layers, const char *model_blob, char *out, size_t out_len) {
    const char *hex = strrchr(model_blob, '-');
    if (!hex) return;
    char dir[4400];
    snprintf(dir, sizeof(dir), "%s/ollama/companions/%s", l->dir, hex + 1);
    for (size_t i = 0; i < layers->u.l.n; i++) {
        const jv *ly = layers->u.l.a[i];
        char mt[128] = "", dg[128] = "", title[512] = "";
        str_of(get(ly, "mediaType"), mt, sizeof(mt));
        if (strcmp(mt, "application/vnd.aigearbox.companion")) continue;
        str_of(get(ly, "digest"), dg, sizeof(dg));
        str_of(get(get(ly, "annotations"), "org.opencontainers.image.title"), title, sizeof(title));
        if (!title[0] || strstr(title, "..") || title[0] == '/') continue;
        char dest[5000], blob[4400];
        snprintf(dest, sizeof(dest), "%s/%s", dir, title);
        if (access(dest, R_OK) == 0) continue;
        char *slash = strrchr(dest, '/');
        *slash = 0;
        mkdirs(dest);
        *slash = '/';
        blob_path(l, dg, blob, sizeof(blob));
        if (link(blob, dest) != 0 && errno != EEXIST) {
            size_t n = 0;
            char *b = read_file(blob, &n);
            if (b) write_whole(dest, b, n), free(b);
        }
    }
    snprintf(out, out_len, "%s", dir);
}

static void read_ollama_manifest(ag_library *l, const char *path, const char *name) {
    size_t n = 0;
    char *s = read_file(path, &n);
    if (!s) return;
    jarena *a = jarena_new();
    char why[256];
    jv *m = jv_from_json(a, s, n, why, sizeof(why));
    ag_entry e = {0};
    char family[64] = "";
    e.card = -1;
    snprintf(e.source, sizeof(e.source), "ollama");
    snprintf(e.name, sizeof(e.name), "%s", name);
    snprintf(e.backend, sizeof(e.backend), "llama-cpp");
    ag_sha256 h;
    ag_sha256_init(&h);
    ag_sha256_add(&h, s, n);
    char hex[65];
    ag_sha256_hex(&h, hex);
    snprintf(e.digest, sizeof(e.digest), "%s", hex);
    free(s);
    const jv *cfg = get(m, "config");
    double v;
    if (num_of(get(cfg, "size"), &v)) e.size += (long long)v;
    {
        char cd[128] = "", bp[4400];
        str_of(get(cfg, "digest"), cd, sizeof(cd));
        if (cd[0]) {
            blob_path(l, cd, bp, sizeof(bp));
            size_t cn = 0;
            char *cs = read_file(bp, &cn);
            jv *cj = cs ? jv_from_json(a, cs, cn, why, sizeof(why)) : NULL;
            if (cj && cj->t == J_MAP) {
                str_of(get(cj, "renderer"), e.renderer, sizeof(e.renderer));
                str_of(get(cj, "parser"), e.parser, sizeof(e.parser));
                str_of(get(cj, "model_type"), e.model_type, sizeof(e.model_type));
                str_of(get(cj, "model_family"), family, sizeof(family));
                const jv *caps = get(cj, "capabilities");
                for (size_t q = 0; caps && caps->t == J_LIST && q < caps->u.l.n; q++) {
                    char c1[64] = "";
                    str_of(caps->u.l.a[q], c1, sizeof(c1));
                    if (c1[0] && strlen(e.capabilities) + strlen(c1) + 2 < sizeof(e.capabilities))
                        strcat(strcat(e.capabilities, e.capabilities[0] ? " " : ""), c1);
                }
            }
            free(cs);
        }
    }
    const jv *layers = get(m, "layers");
    int has_companions = 0;
    for (size_t i = 0; layers && layers->t == J_LIST && i < layers->u.l.n; i++) {
        const jv *ly = layers->u.l.a[i];
        char mt[128] = "", dg[128] = "";
        str_of(get(ly, "mediaType"), mt, sizeof(mt));
        str_of(get(ly, "digest"), dg, sizeof(dg));
        if (num_of(get(ly, "size"), &v)) e.size += (long long)v;
        if (!strcmp(mt, "application/vnd.ollama.image.model")) blob_path(l, dg, e.file, sizeof(e.file));
        else if (!strcmp(mt, "application/vnd.ollama.image.projector")) blob_path(l, dg, e.mmproj, sizeof(e.mmproj));
        else if (!strcmp(mt, "application/vnd.aigearbox.mtp")) blob_path(l, dg, e.mtp, sizeof(e.mtp));
        else if (!strcmp(mt, "application/vnd.ollama.image.template")) snprintf(e.template_, sizeof(e.template_), "%s", dg);
        else if (!strcmp(mt, "application/vnd.ollama.image.system")) snprintf(e.system_, sizeof(e.system_), "%s", dg);
        else if (!strcmp(mt, "application/vnd.ollama.image.license") && !e.license_[0]) snprintf(e.license_, sizeof(e.license_), "%s", dg);
        else if (!strcmp(mt, "application/vnd.aigearbox.companion")) has_companions = 1;
        else if (!strcmp(mt, "application/vnd.ollama.image.params")) {
            snprintf(e.params_, sizeof(e.params_), "%s", dg);
            char bp[4400];
            blob_path(l, dg, bp, sizeof(bp));
            size_t pn = 0;
            char *ps = read_file(bp, &pn);
            if (ps) {
                jv *pj = jv_from_json(a, ps, pn, why, sizeof(why));
                sampling_from(&e, pj, 1);
                free(ps);
            }
        }
    }
    struct stat sb;
    if (stat(path, &sb) == 0) e.mtime = sb.st_mtim.tv_sec, e.mtime_ns = sb.st_mtim.tv_nsec;
    if (e.file[0] && has_companions) companions_make(l, layers, e.file, e.companions, sizeof(e.companions));
    if (e.file[0] && !e.mmproj[0] && ag_vision_in_model_family(family)) snprintf(e.mmproj, sizeof(e.mmproj), "%s", e.file);
    if (e.file[0]) add_entry(l, &e);
    jarena_free(a);
}

static void scan_ollama(ag_library *l) {
    char root[4400];
    snprintf(root, sizeof(root), "%s/ollama/manifests", l->dir);
    DIR *hd = opendir(root);
    if (!hd) return;
    struct dirent *h;
    while ((h = readdir(hd))) {
        if (h->d_name[0] == '.') continue;
        char p1[4400];
        snprintf(p1, sizeof(p1), "%s/%s", root, h->d_name);
        DIR *nd = opendir(p1);
        if (!nd) continue;
        struct dirent *ns;
        while ((ns = readdir(nd))) {
            if (ns->d_name[0] == '.') continue;
            char p2[4400];
            snprintf(p2, sizeof(p2), "%s/%s", p1, ns->d_name);
            DIR *md = opendir(p2);
            if (!md) continue;
            struct dirent *mo;
            while ((mo = readdir(md))) {
                if (mo->d_name[0] == '.') continue;
                char p3[4400];
                snprintf(p3, sizeof(p3), "%s/%s", p2, mo->d_name);
                DIR *td = opendir(p3);
                if (!td) continue;
                struct dirent *tg;
                while ((tg = readdir(td))) {
                    if (tg->d_name[0] == '.') continue;
                    char p4[4400], name[256];
                    snprintf(p4, sizeof(p4), "%s/%s", p3, tg->d_name);
                    DIR *sd = opendir(p4);
                    if (sd) {
                        struct dirent *st;
                        while ((st = readdir(sd))) {
                            if (st->d_name[0] == '.') continue;
                            char p5[4600], tag[300];
                            snprintf(p5, sizeof(p5), "%s/%s", p4, st->d_name);
                            snprintf(tag, sizeof(tag), "%s/%s", tg->d_name, st->d_name);
                            ollama_name(h->d_name, ns->d_name, mo->d_name, tag, name, sizeof(name));
                            read_ollama_manifest(l, p5, name);
                        }
                        closedir(sd);
                        continue;
                    }
                    ollama_name(h->d_name, ns->d_name, mo->d_name, tg->d_name, name, sizeof(name));
                    read_ollama_manifest(l, p4, name);
                }
                closedir(td);
            }
            closedir(md);
        }
        closedir(nd);
    }
    closedir(hd);
}

static int by_name(const void *a, const void *b) { return strcmp(((const ag_entry *)a)->name, ((const ag_entry *)b)->name); }

static void resolve_cards(ag_library *l) {
    int left = l->n_cards;
    for (int pass = 0; pass < 8 && left; pass++) {
        for (int c = 0; c < l->n_cards; c++) {
            ag_entry *k = &l->cards[c];
            if (!k->from[0]) continue;
            int b = -1;
            for (int i = 0; i < l->n && b < 0; i++)
                if (!strcmp(l->e[i].name, k->from)) b = i;
            if (b < 0) continue;
            ag_entry m = l->e[b];
            snprintf(m.name, sizeof(m.name), "%s", k->name);
            snprintf(m.from, sizeof(m.from), "%s", k->from);
            snprintf(m.card_file, sizeof(m.card_file), "%s", k->card_file);
            if (k->n_ctx) m.n_ctx = k->n_ctx, m.own_ctx = k->own_ctx;
            if (k->cache_bits) m.cache_bits = k->cache_bits;
            if (k->loops) m.loops = k->loops;
            if (k->self_spec) m.self_spec = k->self_spec;
            if (k->threads) m.threads = k->threads;
            if (k->cpu_cores[0]) snprintf(m.cpu_cores, sizeof(m.cpu_cores), "%s", k->cpu_cores);
            if (k->card_sms) m.card_sms = k->card_sms;
            if (k->slots) m.slots = k->slots;
            if (k->placement) m.placement = k->placement;
            if (k->card >= 0) m.card = k->card;
            m.keep = k->keep;
            if (k->no_pictures) m.no_pictures = 1, m.mmproj[0] = 0;
            if (k->card_bytes) m.card_bytes = k->card_bytes;
            if (k->system_prompt[0]) snprintf(m.system_prompt, sizeof(m.system_prompt), "%s", k->system_prompt);
            if (k->stopwords[0]) snprintf(m.stopwords, sizeof(m.stopwords), "%s", k->stopwords);
            if (k->template_card[0]) snprintf(m.template_card, sizeof(m.template_card), "%s", k->template_card);
            if (k->has & AG_FD_TEMPERATURE) m.temperature = k->temperature;
            if (k->has & AG_FD_TOP_P) m.top_p = k->top_p;
            if (k->has & AG_FD_TOP_K) m.top_k = k->top_k;
            if (k->has & AG_FD_MIN_P) m.min_p = k->min_p;
            if (k->has & AG_FD_REPEAT_PENALTY) m.repeat_penalty = k->repeat_penalty;
            if (k->has & AG_FD_PRESENCE_PENALTY) m.presence_penalty = k->presence_penalty;
            if (k->has & AG_FD_FREQUENCY_PENALTY) m.frequency_penalty = k->frequency_penalty;
            if (k->has & AG_FD_REPEAT_LAST_N) m.repeat_last_n = k->repeat_last_n;
            m.has |= k->has;
            m.mtime = k->mtime, m.mtime_ns = k->mtime_ns;
            if (!strcmp(k->name, k->from)) l->e[b] = m;
            else add_entry(l, &m);
            k->from[0] = 0;
            left--;
        }
    }
    l->n_cards = 0;
}

void ag_library_scan(ag_library *l) {
    struct stat ds;
    const int have_ds = l->dir[0] && stat(l->dir, &ds) == 0;
    pthread_mutex_lock(&l->mu);
    if (have_ds) l->dir_sec = ds.st_mtim.tv_sec, l->dir_nsec = ds.st_mtim.tv_nsec;
    l->n = 0;
    l->n_cards = 0;
    for (int i = 0; i < l->n_files; i++) {
        ag_entry e = {0};
        e.card = -1;
        snprintf(e.source, sizeof(e.source), "file");
        snprintf(e.name, sizeof(e.name), "%s", l->files[i].name);
        snprintf(e.file, sizeof(e.file), "%s", l->files[i].path);
        snprintf(e.backend, sizeof(e.backend), "llama-cpp");
        e.size = file_size(e.file);
        struct stat sb;
        if (stat(e.file, &sb) == 0) e.mtime = sb.st_mtim.tv_sec, e.mtime_ns = sb.st_mtim.tv_nsec;
        unsigned long long h = 1469598103934665603ULL;
        for (const char *p = e.file; *p; p++) h = (h ^ (unsigned char)*p) * 1099511628211ULL;
        h ^= (unsigned long long)e.size * 31ULL + (unsigned long long)e.mtime;
        const unsigned long long h2 = h * 6364136223846793005ULL + 1442695040888963407ULL;
        snprintf(e.digest, sizeof(e.digest), "%016llx%016llx%016llx%016llx", h, h2, h ^ h2, h2 * 31ULL + 7ULL);
        add_entry(l, &e);
    }
    const int first_folder = l->n;
    if (l->dir[0]) {
        DIR *d = opendir(l->dir);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d))) {
                const size_t k = strlen(de->d_name);
                if (de->d_name[0] == '.' || k < 6 || strcmp(de->d_name + k - 5, ".yaml")) continue;
                read_settings(l, de->d_name);
            }
            closedir(d);
        }
        scan_ollama(l);
        resolve_cards(l);
    }
    if (l->n > first_folder) qsort(l->e + first_folder, (size_t)(l->n - first_folder), sizeof(ag_entry), by_name);
    pthread_mutex_unlock(&l->mu);
}

ag_library *ag_library_open(const char *dir, char *why, size_t why_len) {
    ag_library *l = calloc(1, sizeof(*l));
    pthread_mutex_init(&l->mu, NULL);
    if (dir && *dir) {
        snprintf(l->dir, sizeof(l->dir), "%s", dir);
        size_t k = strlen(l->dir);
        while (k > 1 && l->dir[k - 1] == '/') l->dir[--k] = 0;
        if (mkdirs(l->dir) != 0) {
            snprintf(why, why_len, "the models folder %s could not be made: %s", l->dir, strerror(errno));
            free(l);
            return NULL;
        }
    }
    ag_library_scan(l);
    return l;
}

void ag_library_close(ag_library *l) {
    if (!l) return;
    free(l->e);
    free(l->files);
    free(l);
}

const char *ag_library_dir(const ag_library *l) { return l->dir; }

void ag_library_add_file(ag_library *l, const char *name, const char *path) {
    pthread_mutex_lock(&l->mu);
    l->files = realloc(l->files, sizeof(named_file_t) * (size_t)(l->n_files + 1));
    snprintf(l->files[l->n_files].name, sizeof(l->files[0].name), "%s", name);
    snprintf(l->files[l->n_files].path, sizeof(l->files[0].path), "%s", path);
    l->n_files++;
    pthread_mutex_unlock(&l->mu);
    ag_library_scan(l);
}

static void scan_if_changed(ag_library *l) {
    struct stat ds;
    if (!l->dir[0] || stat(l->dir, &ds) != 0) return;
    pthread_mutex_lock(&l->mu);
    const int changed = ds.st_mtim.tv_sec != l->dir_sec || ds.st_mtim.tv_nsec != l->dir_nsec;
    pthread_mutex_unlock(&l->mu);
    if (changed) ag_library_scan(l);
}

int ag_library_count(ag_library *l) {
    scan_if_changed(l);
    pthread_mutex_lock(&l->mu);
    const int n = l->n;
    pthread_mutex_unlock(&l->mu);
    return n;
}

int ag_library_get(ag_library *l, int i, ag_entry *out) {
    pthread_mutex_lock(&l->mu);
    const int ok = i >= 0 && i < l->n;
    if (ok) *out = l->e[i];
    pthread_mutex_unlock(&l->mu);
    return ok ? 0 : -1;
}

int ag_library_find(ag_library *l, const char *name, ag_entry *out) {
    if (!name || !*name) return -1;
    scan_if_changed(l);
    char alt[300];
    const size_t k = strlen(name);
    if (k > 7 && !strcmp(name + k - 7, ":latest")) snprintf(alt, sizeof(alt), "%.*s", (int)(k - 7), name);
    else snprintf(alt, sizeof(alt), "%s:latest", name);
    pthread_mutex_lock(&l->mu);
    int found = -1;
    for (int i = 0; i < l->n && found < 0; i++)
        if (!strcmp(l->e[i].name, name)) found = i;
    for (int i = 0; i < l->n && found < 0; i++)
        if (!strcmp(l->e[i].name, alt)) found = i;
    if (found >= 0 && out) *out = l->e[found];
    pthread_mutex_unlock(&l->mu);
    return found >= 0 ? 0 : -1;
}

char *ag_library_blob_text(ag_library *l, const char *digest) {
    if (!digest || !*digest) return calloc(1, 1);
    char p[4400];
    blob_path(l, digest, p, sizeof(p));
    char *s = read_file(p, NULL);
    return s ? s : calloc(1, 1);
}

static const ag_family_defaults *family_of(const char *id);
const ag_family_defaults *ag_library_family_of(const char *id) { return family_of(id); }
const ag_family_defaults *ag_library_family_thinking_of(const ag_family_defaults *fd) {
    for (int i = 0; fd && i < ag_family_defaults_thinking_n; i++)
        if (!strcmp(ag_family_defaults_thinking_table[i].pattern, fd->pattern)) return &ag_family_defaults_thinking_table[i];
    return NULL;
}

static const ag_family_defaults *family_of(const char *id) {
    if (!id || !*id) return NULL;
    char n[1024];
    const char *base = strrchr(id, '/');
    snprintf(n, sizeof(n), "%s", base ? base + 1 : id);
    for (char *p = n; *p; p++) *p = (char)(*p >= 'A' && *p <= 'Z' ? *p + 32 : *p);
    const size_t k = strlen(n);
    if (k > 5 && !strcmp(n + k - 5, ".gguf")) n[k - 5] = 0;
    for (char *p = n; *p; p++)
        if (*p == '_') *p = '-';
    for (int i = 0; i < ag_family_defaults_n; i++)
        if (strstr(n, ag_family_defaults_table[i].pattern)) return &ag_family_defaults_table[i];
    return NULL;
}

static int remove_settings_model(ag_library *l, const ag_entry *e, char *why, size_t why_len) {
    char cpath[4700];
    snprintf(cpath, sizeof(cpath), "%s/%s", l->dir, e->card_file);
    jarena *a = jarena_new();
    char w[256];
    size_t n = 0;
    char *s = e->card_file[0] ? read_file(cpath, &n) : NULL;
    if (!s) { jarena_free(a); snprintf(why, why_len, "model '%s' not found", e->name); return -1; }
    jv *c = yaml_parse(a, s, n, w, sizeof(w));
    free(s);
    char rel[4096];
    const jv *files[2] = {get(get(c, "parameters"), "model"), get(c, "mmproj")};
    for (int i = 0; i < 2; i++)
        if (str_of(files[i], rel, sizeof(rel)) && rel[0] && rel[0] != '/' && !strstr(rel, "..")) {
            char p[8200];
            snprintf(p, sizeof(p), "%s/%s", l->dir, rel);
            unlink(p);
        }
    jarena_free(a);
    unlink(cpath);
    return 0;
}

static int parse_ref(const char *ref, char host[256], char ns[256], char model[256], char tag[128]) {
    char r[1024];
    snprintf(r, sizeof(r), "%s", ref);
    char *slash = strchr(r, '/');
    char *colon = strchr(slash ? slash : r, ':');
    snprintf(tag, 128, "latest");
    if (colon) { snprintf(tag, 128, "%s", colon + 1); *colon = 0; }
    char *parts[3];
    int np = 0;
    for (char *p = strtok(r, "/"); p && np < 3; p = strtok(NULL, "/")) parts[np++] = p;
    if (np == 0) return -1;
    snprintf(host, 256, "%s", np == 3 ? parts[0] : OLLAMA_REGISTRY);
    snprintf(ns, 256, "%s", np == 3 ? parts[1] : np == 2 ? parts[0] : "library");
    snprintf(model, 256, "%s", parts[np - 1]);
    return 0;
}

static const char *ACCEPT[] = {"Accept: application/vnd.docker.distribution.manifest.v2+json", NULL};

static const char *const *registry_headers(const char *host, int manifest, char auth[600], const char *out[3]) {
    int k = 0;
    if (manifest) out[k++] = ACCEPT[0];
    const char *tok = getenv("HF_TOKEN");
    if (!strcmp(host, "hf.co") && tok && *tok) { snprintf(auth, 600, "Authorization: Bearer %s", tok); out[k++] = auth; }
    out[k] = NULL;
    return k ? out : NULL;
}

static char *fetch_manifest(const char *host, const char *ns, const char *model, const char *tag, size_t *len, char *why, size_t why_len) {
    char url[2048];
    snprintf(url, sizeof(url), "https://%s/v2/%s/%s/manifests/%s", host, ns, model, tag);
    char *body = NULL, auth[600];
    long status = 0;
    const char *hs[3];
    if (ag_fetch_text(url, registry_headers(host, 1, auth, hs), &body, len, &status, why, why_len) != 0) return NULL;
    if (status == 404) { free(body); snprintf(why, why_len, "pull model manifest: file does not exist"); return NULL; }
    if (status == 401 && !strcmp(host, "hf.co")) {
        free(body);
        snprintf(why, why_len, "pull model manifest: file does not exist (or it is private or gated: set HF_TOKEN)");
        return NULL;
    }
    if (status != 200) { snprintf(why, why_len, "pull model manifest: %ld: %.200s", status, body ? body : ""); free(body); return NULL; }
    return body;
}

typedef struct {
    ag_pull_line line;
    void *ud;
    char status[64], digest[128];
    long long total, last_done;
    long long last_ns;
    int stopped;
} pull_t;

static long long mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int say(ag_pull_line line, void *ud, const char *json) { return line ? line(json, strlen(json), ud) : 0; }

static int pull_progress(long long done, long long total, void *ud) {
    pull_t *p = ud;
    const long long now = mono_ns();
    if (now - p->last_ns < 100000000LL && done < total) return 0;
    p->last_ns = now;
    char js[512];
    if (done > 0) snprintf(js, sizeof(js), "{\"status\":\"%s\",\"digest\":\"%s\",\"total\":%lld,\"completed\":%lld}", p->status, p->digest, p->total, done);
    else snprintf(js, sizeof(js), "{\"status\":\"%s\",\"digest\":\"%s\",\"total\":%lld}", p->status, p->digest, p->total);
    (void)total;
    if (say(p->line, p->ud, js)) { p->stopped = 1; return 1; }
    return 0;
}

static int ends_with(const char *s, const char *sfx) { const size_t a = strlen(s), b = strlen(sfx); return a >= b && !strcmp(s + a - b, sfx); }

static int is_file_tag(const char *host, const char *tag) {
    if (strcmp(host, "hf.co")) return 0;
    const char *dot = strrchr(tag, '.');
    return dot && (!strcmp(dot, ".bin") || !strcmp(dot, ".gguf") || !strcmp(dot, ".safetensors") || !strcmp(dot, ".onnx") || !strcmp(dot, ".pth") ||
                   !strcmp(dot, ".pt"));
}

static int hf_companion_pull(ag_library *l, const char *spec, ag_pull_line line, void *ud, char **extra, char *why, size_t why_len) {
    char ns[256], repo[256], path[512], dir[512] = "", url[2048], auth[600];
    const char *hs[3];
    if (sscanf(spec, "%255[^/]/%255[^/]/%511s", ns, repo, path) != 3) { snprintf(why, why_len, "a companion is named as ns/repo/path: %s", spec); return -1; }
    const char *slash = strrchr(path, '/');
    if (slash) snprintf(dir, sizeof(dir), "/%.*s", (int)(slash - path), path);
    snprintf(url, sizeof(url), "https://huggingface.co/api/models/%s/%s/tree/main%s", ns, repo, dir);
    char *body = NULL, hex[65] = "";
    size_t blen = 0;
    long status = 0;
    double size = 0;
    if (ag_fetch_text(url, registry_headers("hf.co", 0, auth, hs), &body, &blen, &status, why, why_len) != 0) return -1;
    if (status != 200) { free(body); snprintf(why, why_len, "its companion %s could not be listed (%ld)", spec, status); return -1; }
    jarena *a = jarena_new();
    jv *list = jv_from_json(a, body, blen, why, why_len);
    free(body);
    int listed = 0;
    for (size_t i = 0; list && list->t == J_LIST && i < list->u.l.n; i++) {
        char p2[512] = "";
        str_of(get(list->u.l.a[i], "path"), p2, sizeof(p2));
        if (strcmp(p2, path)) continue;
        listed = 1;
        str_of(get(get(list->u.l.a[i], "lfs"), "oid"), hex, sizeof(hex));
        num_of(get(get(list->u.l.a[i], "lfs"), "size"), &size);
        if (!hex[0]) num_of(get(list->u.l.a[i], "size"), &size);
    }
    jarena_free(a);
    if (!hex[0] && listed && size > 0) {
        char tmp[4500];
        snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, repo, path);
        snprintf(tmp, sizeof(tmp), "%s/ollama/blobs/companion-%d.part", l->dir, (int)getpid());
        if (ag_fetch_file(url, tmp, NULL, registry_headers("hf.co", 0, auth, hs), NULL, NULL, why, why_len) != 0) return -1;
        if (file_size(tmp) != (long long)size || ag_sha256_file(tmp, hex) != 0) {
            unlink(tmp);
            snprintf(why, why_len, "its companion %s did not come whole", spec);
            return -1;
        }
        char dg2[80], dest2[4400];
        snprintf(dg2, sizeof(dg2), "sha256:%s", hex);
        blob_path(l, dg2, dest2, sizeof(dest2));
        if (rename(tmp, dest2) != 0) { unlink(tmp); snprintf(why, why_len, "its companion %s could not be kept", spec); return -1; }
        const char *title = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
        char lay[1200];
        snprintf(lay, sizeof(lay), ",{\"mediaType\":\"application/vnd.aigearbox.companion\",\"digest\":\"%s\",\"size\":%.0f,"
                                   "\"annotations\":{\"org.opencontainers.image.title\":\"%s\"}}", dg2, size, title);
        *extra = realloc(*extra, strlen(*extra) + strlen(lay) + 1);
        strcat(*extra, lay);
        return 0;
    }
    if (strlen(hex) != 64 || strspn(hex, "0123456789abcdef") != 64) { snprintf(why, why_len, "its companion %s is not in its repository", spec); return -1; }
    char dg[80], dest[4400];
    snprintf(dg, sizeof(dg), "sha256:%s", hex);
    blob_path(l, dg, dest, sizeof(dest));
    pull_t p = {.line = line, .ud = ud, .total = (long long)size};
    snprintf(p.status, sizeof(p.status), "pulling %.12s", hex);
    snprintf(p.digest, sizeof(p.digest), "%s", dg);
    snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, repo, path);
    pull_progress(0, p.total, &p);
    if (ag_fetch_file(url, dest, hex, registry_headers("hf.co", 0, auth, hs), pull_progress, &p, why, why_len) != 0) return -1;
    p.last_ns = 0;
    pull_progress(p.total, p.total, &p);
    if (p.stopped) { snprintf(why, why_len, "cancelled"); return -1; }
    const char *title = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
    char lay[1200];
    snprintf(lay, sizeof(lay), ",{\"mediaType\":\"application/vnd.aigearbox.companion\",\"digest\":\"%s\",\"size\":%.0f,"
                               "\"annotations\":{\"org.opencontainers.image.title\":\"%s\"}}", dg, size, title);
    *extra = realloc(*extra, strlen(*extra) + strlen(lay) + 1);
    strcat(*extra, lay);
    return 0;
}

enum { SPLIT_MAX = 16 };
static int proj_rank(const char *b) {
    const size_t lb = strlen(b);
    if (strncmp(b, "mmproj", 6) || lb < 5 || strcmp(b + lb - 5, ".gguf")) return 0;
    return strcasestr(b, "q8_0") ? 4 : strcasestr(b, "bf16") ? 2 : strcasestr(b, "f16") ? 3 : 1;
}

static void gguf_arch(const char *path, char *out, size_t n) {
    unsigned char h[256];
    out[0] = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    const size_t got = fread(h, 1, sizeof(h), f);
    fclose(f);
    uint64_t kl = 0, vl = 0;
    if (got < 64 || memcmp(h, "GGUF", 4)) return;
    for (int i = 7; i >= 0; i--) kl = kl << 8 | h[24 + i];
    if (kl != 20 || memcmp(h + 32, "general.architecture", 20) || h[52] != 8) return;
    for (int i = 7; i >= 0; i--) vl = vl << 8 | h[56 + i];
    if (vl == 0 || 64 + vl > got || vl >= n) return;
    memcpy(out, h + 64, vl), out[vl] = 0;
}

static int mtp_rank(const char *b) {
    const size_t n = strlen(b);
    if (strncmp(b, "mtp-", 4) || n < 6 || strcmp(b + n - 5, ".gguf") || strstr(b, "BF16") || strstr(b, "F16.")) return 0;
    return strstr(b, "Q4_0") ? 3 : strstr(b, "Q8_0") ? 2 : 1;
}

static __thread char hf_mtp[512], hf_mtp_hex[65];
static __thread double hf_mtp_size;

static int hf_split_list(const char *ns, const char *model, const char *tag, char part[][512], char hexes[][65], double *sizes, int *n_out,
                         char *proj, char *proj_hex, double *proj_size, char *why, size_t why_len) {
    char url[2048], auth[600];
    const char *hs[3];
    snprintf(url, sizeof(url), "https://huggingface.co/api/models/%s/%s/tree/main?recursive=true", ns, model);
    char *body = NULL;
    size_t blen = 0;
    long status = 0;
    if (ag_fetch_text(url, registry_headers("hf.co", 0, auth, hs), &body, &blen, &status, why, why_len) != 0) return -1;
    if (status != 200) { snprintf(why, why_len, "pull model manifest: hf.co/%s/%s's files could not be listed (%ld)", ns, model, status); free(body); return -1; }
    jarena *a = jarena_new();
    jv *list = jv_from_json(a, body, blen, why, why_len);
    free(body);
    enum { MAXP = SPLIT_MAX };
    int n = 0, got = 0;
    for (int k = 0; k < MAXP; k++) part[k][0] = 0, hexes[k][0] = 0, sizes[k] = 0;
    char prefix[512] = "";
    int proj_best = 0, mtp_best = 0;
    if (proj) proj[0] = proj_hex[0] = 0, *proj_size = 0;
    hf_mtp[0] = hf_mtp_hex[0] = 0, hf_mtp_size = 0;
    for (size_t i = 0; list && list->t == J_LIST && i < list->u.l.n; i++) {
        const jv *f = list->u.l.a[i];
        char p[512] = "";
        str_of(get(f, "path"), p, sizeof(p));
        const char *b = strrchr(p, '/') ? strrchr(p, '/') + 1 : p;
        const size_t lb = strlen(b);
        int k = 0, of = 0;
        const int pr = proj ? proj_rank(b) : 0, mr = mtp_rank(b);
        if (mr > mtp_best) {
            char hx[65] = "";
            double sz = 0;
            str_of(get(get(f, "lfs"), "oid"), hx, sizeof(hx));
            num_of(get(get(f, "lfs"), "size"), &sz);
            if (strlen(hx) == 64 && strspn(hx, "0123456789abcdef") == 64 && sz > 0)
                mtp_best = mr, snprintf(hf_mtp, sizeof(hf_mtp), "%s", p), snprintf(hf_mtp_hex, sizeof(hf_mtp_hex), "%s", hx), hf_mtp_size = sz;
        }
        if (pr > proj_best) {
            char hx[65] = "";
            double sz = 0;
            str_of(get(get(f, "lfs"), "oid"), hx, sizeof(hx));
            num_of(get(get(f, "lfs"), "size"), &sz);
            if (strlen(hx) == 64 && strspn(hx, "0123456789abcdef") == 64 && sz > 0)
                proj_best = pr, snprintf(proj, 512, "%s", p), snprintf(proj_hex, 65, "%s", hx), *proj_size = sz;
        }
        if (lb <= 20 || strcmp(b + lb - 5, ".gguf") || sscanf(b + lb - 20, "-%5d-of-%5d.gguf", &k, &of) != 2 || k < 1 || of < 2 || of > MAXP || k > of) continue;
        if (!strncmp(b, "mmproj", 6) || !strncmp(b, "mtp-", 4)) continue;
        const size_t lt = strlen(tag), stem = lb - 20;
        const int by_name = stem >= lt && !strncasecmp(b + stem - lt, tag, lt) && (stem == lt || strchr("-._", b[stem - lt - 1]));
        const char *dir_end = b > p ? b - 1 : NULL, *dir = dir_end ? dir_end : p;
        while (dir > p && dir[-1] != '/') dir--;
        const int by_dir = dir_end && (size_t)(dir_end - dir) == lt && !strncasecmp(dir, tag, lt);
        if (!by_name && !by_dir) continue;
        char pre[512];
        snprintf(pre, sizeof(pre), "%.*s", (int)(strlen(p) - 20), p);
        if (!prefix[0]) snprintf(prefix, sizeof(prefix), "%s", pre), n = of;
        if (strcmp(prefix, pre) || of != n || part[k - 1][0]) continue;
        snprintf(part[k - 1], sizeof(part[k - 1]), "%s", p);
        str_of(get(get(f, "lfs"), "oid"), hexes[k - 1], sizeof(hexes[k - 1]));
        num_of(get(get(f, "lfs"), "size"), &sizes[k - 1]);
        got++;
    }
    jarena_free(a);
    if (!n) { snprintf(why, why_len, "pull model manifest: file does not exist (hf.co/%s/%s has no %s in parts)", ns, model, tag); return -1; }
    if (got != n) { snprintf(why, why_len, "pull model manifest: hf.co/%s/%s's %s is in %d parts and %d are listed", ns, model, tag, n, got); return -1; }
    for (int k = 0; k < n; k++)
        if (strlen(hexes[k]) != 64 || strspn(hexes[k], "0123456789abcdef") != 64 || sizes[k] <= 0) { snprintf(why, why_len, "pull model manifest: %s has no sha256 in its listing", part[k]); return -1; }
    *n_out = n;
    return 0;
}

static int hf_split_pull(ag_library *l, const char *ns, const char *model, const char *tag, ag_pull_line line, void *ud, char *why, size_t why_len) {
    char part[SPLIT_MAX][512], hexes[SPLIT_MAX][65], url[2048], auth[600], proj[512], proj_hex[65];
    const char *hs[3];
    double sizes[SPLIT_MAX], proj_size = 0;
    int n = 0;
    if (hf_split_list(ns, model, tag, part, hexes, sizes, &n, proj, proj_hex, &proj_size, why, why_len) != 0) return -1;
    char mtp_file[512], mtp_hex[65];
    const double mtp_size = hf_mtp_size;
    snprintf(mtp_file, sizeof(mtp_file), "%s", hf_mtp);
    snprintf(mtp_hex, sizeof(mtp_hex), "%s", hf_mtp_hex);
    char *extra = strdup(""), dg1[80] = "";
    double size1 = 0;
    for (int k = 0; k < n; k++) {
        const char *hex = hexes[k];
        char dg[80], dest[4400];
        snprintf(dg, sizeof(dg), "sha256:%s", hex);
        blob_path(l, dg, dest, sizeof(dest));
        pull_t pt = {.line = line, .ud = ud, .total = (long long)sizes[k]};
        snprintf(pt.status, sizeof(pt.status), "pulling %.12s", hex);
        snprintf(pt.digest, sizeof(pt.digest), "%s", dg);
        snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, part[k]);
        pull_progress(0, pt.total, &pt);
        if (ag_fetch_file(url, dest, hex, registry_headers("hf.co", 0, auth, hs), pull_progress, &pt, why, why_len) != 0) { free(extra); return -1; }
        pt.last_ns = 0;
        pull_progress(pt.total, pt.total, &pt);
        if (pt.stopped) { free(extra); snprintf(why, why_len, "cancelled"); return -1; }
        if (k == 0) {
            snprintf(dg1, sizeof(dg1), "%s", dg), size1 = sizes[k];
            char arch[64];
            gguf_arch(dest, arch, sizeof(arch));
            if (mtp_file[0] && strcmp(arch, "qwen4exp") != 0) mtp_file[0] = 0;
            continue;
        }
        const char *title = strrchr(part[k], '/') ? strrchr(part[k], '/') + 1 : part[k];
        char lay[1200];
        snprintf(lay, sizeof(lay), ",{\"mediaType\":\"application/vnd.aigearbox.companion\",\"digest\":\"%s\",\"size\":%.0f,"
                                   "\"annotations\":{\"org.opencontainers.image.title\":\"%s\"}}", dg, sizes[k], title);
        extra = realloc(extra, strlen(extra) + strlen(lay) + 1);
        strcat(extra, lay);
    }
    if (proj[0]) {
        char dg[80], dest[4400], lay[300];
        snprintf(dg, sizeof(dg), "sha256:%s", proj_hex);
        blob_path(l, dg, dest, sizeof(dest));
        pull_t pt = {.line = line, .ud = ud, .total = (long long)proj_size};
        snprintf(pt.status, sizeof(pt.status), "pulling %.12s", proj_hex);
        snprintf(pt.digest, sizeof(pt.digest), "%s", dg);
        snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, proj);
        pull_progress(0, pt.total, &pt);
        if (ag_fetch_file(url, dest, proj_hex, registry_headers("hf.co", 0, auth, hs), pull_progress, &pt, why, why_len) != 0) { free(extra); return -1; }
        pt.last_ns = 0;
        pull_progress(pt.total, pt.total, &pt);
        if (pt.stopped) { free(extra); snprintf(why, why_len, "cancelled"); return -1; }
        snprintf(lay, sizeof(lay), ",{\"mediaType\":\"application/vnd.ollama.image.projector\",\"digest\":\"%s\",\"size\":%.0f}", dg, proj_size);
        extra = realloc(extra, strlen(extra) + strlen(lay) + 1);
        strcat(extra, lay);
    }
    if (mtp_file[0]) {
        char dg[80], dest[4400], lay[300];
        snprintf(dg, sizeof(dg), "sha256:%s", mtp_hex);
        blob_path(l, dg, dest, sizeof(dest));
        pull_t pt = {.line = line, .ud = ud, .total = (long long)mtp_size};
        snprintf(pt.status, sizeof(pt.status), "pulling %.12s", mtp_hex);
        snprintf(pt.digest, sizeof(pt.digest), "%s", dg);
        snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, mtp_file);
        pull_progress(0, pt.total, &pt);
        if (ag_fetch_file(url, dest, mtp_hex, registry_headers("hf.co", 0, auth, hs), pull_progress, &pt, why, why_len) != 0) { free(extra); return -1; }
        pt.last_ns = 0;
        pull_progress(pt.total, pt.total, &pt);
        if (pt.stopped) { free(extra); snprintf(why, why_len, "cancelled"); return -1; }
        snprintf(lay, sizeof(lay), ",{\"mediaType\":\"application/vnd.aigearbox.mtp\",\"digest\":\"%s\",\"size\":%.0f}", dg, mtp_size);
        extra = realloc(extra, strlen(extra) + strlen(lay) + 1);
        strcat(extra, lay);
    }
    if (say(line, ud, "{\"status\":\"verifying sha256 digest\"}") || say(line, ud, "{\"status\":\"writing manifest\"}")) { free(extra); snprintf(why, why_len, "cancelled"); return -1; }
    const size_t mcap = 1024 + strlen(extra);
    char *m = malloc(mcap), dir[4400], path[4600];
    const int mn = snprintf(m, mcap,
                            "{\"schemaVersion\":2,\"mediaType\":\"application/vnd.docker.distribution.manifest.v2+json\",\"layers\":[{\"mediaType\":"
                            "\"application/vnd.ollama.image.model\",\"digest\":\"%s\",\"size\":%.0f}%s]}", dg1, size1, extra);
    free(extra);
    snprintf(dir, sizeof(dir), "%s/ollama/manifests/hf.co/%s/%s", l->dir, ns, model);
    snprintf(path, sizeof(path), "%s/%s", dir, tag);
    if (mkdirs(dir) != 0 || write_whole(path, m, (size_t)mn) != 0) { free(m); snprintf(why, why_len, "the manifest could not be written: %s", strerror(errno)); return -1; }
    free(m);
    ag_library_scan(l);
    say(line, ud, "{\"status\":\"success\"}");
    return 0;
}

static int hf_file_pull(ag_library *l, const char *ns, const char *model, const char *file, ag_pull_line line, void *ud, char *why, size_t why_len) {
    if (say(line, ud, "{\"status\":\"pulling manifest\"}")) { snprintf(why, why_len, "cancelled"); return -1; }
    char url[2048], auth[600];
    const char *hs[3];
    const char *fslash = strrchr(file, '/');
    snprintf(url, sizeof(url), "https://huggingface.co/api/models/%s/%s/tree/main%s%.*s", ns, model, fslash ? "/" : "", fslash ? (int)(fslash - file) : 0,
             file);
    char *body = NULL;
    size_t blen = 0;
    long status = 0;
    if (ag_fetch_text(url, registry_headers("hf.co", 0, auth, hs), &body, &blen, &status, why, why_len) != 0) return -1;
    if (status == 401 || status == 404) {
        free(body);
        snprintf(why, why_len, "pull model manifest: file does not exist (or it is private or gated: set HF_TOKEN)");
        return -1;
    }
    if (status != 200) { snprintf(why, why_len, "pull model manifest: %ld: %.200s", status, body ? body : ""); free(body); return -1; }
    jarena *a = jarena_new();
    jv *list = jv_from_json(a, body, blen, why, why_len);
    free(body);
    char hex[65] = "";
    double size = 0;
    for (size_t i = 0; list && list->t == J_LIST && i < list->u.l.n; i++) {
        const jv *f = list->u.l.a[i];
        char path[512] = "";
        str_of(get(f, "path"), path, sizeof(path));
        if (strcmp(path, file)) continue;
        str_of(get(get(f, "lfs"), "oid"), hex, sizeof(hex));
        num_of(get(get(f, "lfs"), "size"), &size);
    }
    jarena_free(a);
    if (strlen(hex) != 64 || strspn(hex, "0123456789abcdef") != 64 || size <= 0) {
        snprintf(why, why_len, "pull model manifest: file does not exist (hf.co/%s/%s has no model file %s)", ns, model, file);
        return -1;
    }
    char dg[80], dest[4400];
    snprintf(dg, sizeof(dg), "sha256:%s", hex);
    pull_t p = {.line = line, .ud = ud, .total = (long long)size};
    snprintf(p.status, sizeof(p.status), "pulling %.12s", hex);
    snprintf(p.digest, sizeof(p.digest), "%s", dg);
    blob_path(l, dg, dest, sizeof(dest));
    snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, file);
    pull_progress(0, p.total, &p);
    if (ag_fetch_file(url, dest, hex, registry_headers("hf.co", 0, auth, hs), pull_progress, &p, why, why_len) != 0) return -1;
    p.last_ns = 0;
    pull_progress(p.total, p.total, &p);
    if (p.stopped) { snprintf(why, why_len, "cancelled"); return -1; }
    if (say(line, ud, "{\"status\":\"verifying sha256 digest\"}") || say(line, ud, "{\"status\":\"writing manifest\"}")) {
        snprintf(why, why_len, "cancelled");
        return -1;
    }
    char *extra = strdup("");
    {
        const char *const *pc = ag_paint_companions(ag_paint_family_of(dest));
        if (!pc) pc = ag_compose_companions(ag_compose_family_of(dest));
        if (!pc) pc = ag_film_companions(ag_film_family_of(dest));
        if (!pc) pc = ag_lips_companions(ag_lips_family_of(dest));
        for (int ci = 0; pc && pc[ci]; ci++)
            if (hf_companion_pull(l, pc[ci], line, ud, &extra, why, why_len) != 0) { free(extra); return -1; }
        char sc[1400];
        if (ag_speak_companion(dest, ns, model, file, sc, sizeof(sc)) == 0 && hf_companion_pull(l, sc, line, ud, &extra, why, why_len) != 0) { free(extra); return -1; }
    }
    if (ends_with(file, ".pth") || ends_with(file, ".pt")) {
        static const char *const WHERE[] = {"", "/voices"};
        for (int w = 0; w < 2; w++) {
            snprintf(url, sizeof(url), "https://huggingface.co/api/models/%s/%s/tree/main%s", ns, model, WHERE[w]);
            char *lb = NULL;
            size_t ll = 0;
            long st = 0;
            if (ag_fetch_text(url, registry_headers("hf.co", 0, auth, hs), &lb, &ll, &st, why, why_len) != 0 || st != 200) { free(lb); continue; }
            jarena *la = jarena_new();
            jv *lst = jv_from_json(la, lb, ll, why, why_len);
            free(lb);
            for (size_t i = 0; lst && lst->t == J_LIST && i < lst->u.l.n; i++) {
                const jv *f = lst->u.l.a[i];
                char cpath[512] = "", ty[16] = "";
                str_of(get(f, "path"), cpath, sizeof(cpath));
                str_of(get(f, "type"), ty, sizeof(ty));
                if (strcmp(ty, "file")) continue;
                if (w == 0 ? strcmp(cpath, "config.json") : !ends_with(cpath, ".pt")) continue;
                char cdest[4400], tmp[4500], chex[65];
                snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, cpath);
                snprintf(tmp, sizeof(tmp), "%s/ollama/blobs/companion-%d.part", l->dir, (int)getpid());
                if (ag_fetch_file(url, tmp, NULL, registry_headers("hf.co", 0, auth, hs), NULL, NULL, why, why_len) != 0) continue;
                if (ag_sha256_file(tmp, chex) != 0) { unlink(tmp); continue; }
                char cdg[80];
                snprintf(cdg, sizeof(cdg), "sha256:%s", chex);
                blob_path(l, cdg, cdest, sizeof(cdest));
                if (rename(tmp, cdest) != 0) { unlink(tmp); continue; }
                const long long csz = file_size(cdest);
                char lay[1200];
                snprintf(lay, sizeof(lay), ",{\"mediaType\":\"application/vnd.aigearbox.companion\",\"digest\":\"%s\",\"size\":%lld,"
                                           "\"annotations\":{\"org.opencontainers.image.title\":\"%s\"}}", cdg, csz, cpath);
                extra = realloc(extra, strlen(extra) + strlen(lay) + 1);
                strcat(extra, lay);
            }
            jarena_free(la);
        }
        if (say(line, ud, "{\"status\":\"pulling its companions\"}")) { free(extra); snprintf(why, why_len, "cancelled"); return -1; }
    }
    const size_t mcap = 1024 + strlen(extra);
    char *m = malloc(mcap), dir[4400], path[4600];
    const int mn = snprintf(m, mcap,
                            "{\"schemaVersion\":2,\"mediaType\":\"application/vnd.docker.distribution.manifest.v2+json\",\"layers\":[{\"mediaType\":"
                            "\"application/vnd.ollama.image.model\",\"digest\":\"%s\",\"size\":%.0f}%s]}", dg, size, extra);
    free(extra);
    snprintf(dir, sizeof(dir), "%s/ollama/manifests/hf.co/%s/%s", l->dir, ns, model);
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    {
        char *last = strrchr(path, '/');
        *last = 0;
        snprintf(dir, sizeof(dir), "%s", path);
        *last = '/';
    }
    if (mkdirs(dir) != 0 || write_whole(path, m, (size_t)mn) != 0) { free(m); snprintf(why, why_len, "the manifest could not be written: %s", strerror(errno)); return -1; }
    free(m);
    ag_library_scan(l);
    say(line, ud, "{\"status\":\"success\"}");
    return 0;
}

static int maker_file(ag_library *l, const char *host, const char *path, const char *mt, char *dg_out, size_t dg_len, long long *size,
                      char *layer, size_t layer_len, ag_pull_line line, void *ud, char *why, size_t why_len) {
    const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path, *dash = strrchr(base, '-'), *dot = strrchr(base, '.');
    if (!dash || !dot || dot - dash - 1 < 8) { snprintf(why, why_len, "%s names no checksum (<name>-<its sha256's start>.th)", base); return -1; }
    char want[65];
    snprintf(want, sizeof(want), "%.*s", (int)(dot - dash - 1), dash + 1);
    char url[2048], tmp[4400], hex[65], dest[4400];
    snprintf(url, sizeof(url), "https://%s/%s", host, path);
    snprintf(tmp, sizeof(tmp), "%s/ollama/blobs/maker-%d.part", l->dir, (int)getpid());
    pull_t p = {.line = line, .ud = ud, .total = 0};
    snprintf(p.status, sizeof(p.status), "pulling %.40s", base);
    if (ag_fetch_file(url, tmp, NULL, NULL, pull_progress, &p, why, why_len) != 0) { unlink(tmp); return -1; }
    if (p.stopped) { unlink(tmp); snprintf(why, why_len, "cancelled"); return -1; }
    if (ag_sha256_file(tmp, hex) != 0 || strncmp(hex, want, strlen(want))) {
        unlink(tmp);
        snprintf(why, why_len, "%s did not come as its makers made it (its sha256 %.16s, its name says %s)", base, hex, want);
        return -1;
    }
    snprintf(dg_out, dg_len, "sha256:%s", hex);
    blob_path(l, dg_out, dest, sizeof(dest));
    if (rename(tmp, dest) != 0) { unlink(tmp); snprintf(why, why_len, "%s could not be kept", base); return -1; }
    *size = file_size(dest);
    snprintf(layer, layer_len, "{\"mediaType\":\"%s\",\"digest\":\"%s\",\"size\":%lld,\"annotations\":{\"org.opencontainers.image.title\":\"%s\"}}",
             mt, dg_out, *size, base);
    return 0;
}

static int maker_pull(ag_library *l, const char *host, const char *ns, const char *model, const char *file, ag_pull_line line, void *ud,
                      char *why, size_t why_len) {
    if (say(line, ud, "{\"status\":\"pulling manifest\"}")) { snprintf(why, why_len, "cancelled"); return -1; }
    char path[1200], dg[80], layer[1400], dest[4400];
    long long size = 0;
    snprintf(path, sizeof(path), "%s/%s/%s", ns, model, file);
    if (maker_file(l, host, path, "application/vnd.ollama.image.model", dg, sizeof(dg), &size, layer, sizeof(layer), line, ud, why, why_len) != 0) return -1;
    blob_path(l, dg, dest, sizeof(dest));
    size_t cap = 2048 + strlen(layer);
    char *layers = malloc(cap);
    snprintf(layers, cap, "%s", layer);
    const char *const *pc = ag_separate_companions(ag_separate_family_of(dest));
    for (int i = 0; pc && pc[i]; i++) {
        const char *slash = strchr(pc[i], '/');
        char chost[256], cdg[80], clayer[1400];
        long long csize = 0;
        snprintf(chost, sizeof(chost), "%.*s", slash ? (int)(slash - pc[i]) : 0, pc[i]);
        if (!slash || maker_file(l, chost, slash + 1, "application/vnd.aigearbox.companion", cdg, sizeof(cdg), &csize, clayer, sizeof(clayer), line, ud,
                                 why, why_len) != 0) { free(layers); return -1; }
        cap += strlen(clayer) + 2;
        layers = realloc(layers, cap);
        strcat(layers, ","), strcat(layers, clayer);
    }
    if (say(line, ud, "{\"status\":\"verifying sha256 digest\"}") || say(line, ud, "{\"status\":\"writing manifest\"}")) {
        free(layers);
        snprintf(why, why_len, "cancelled");
        return -1;
    }
    const size_t mcap = 512 + strlen(layers);
    char *m = malloc(mcap), dir[4400], mp[4600];
    const int mn = snprintf(m, mcap, "{\"schemaVersion\":2,\"mediaType\":\"application/vnd.docker.distribution.manifest.v2+json\",\"layers\":[%s]}", layers);
    free(layers);
    snprintf(dir, sizeof(dir), "%s/ollama/manifests/%s/%s/%s", l->dir, host, ns, model);
    snprintf(mp, sizeof(mp), "%s/%s", dir, file);
    if (mkdirs(dir) != 0 || write_whole(mp, m, (size_t)mn) != 0) { free(m); snprintf(why, why_len, "the manifest could not be written: %s", strerror(errno)); return -1; }
    free(m);
    ag_library_scan(l);
    say(line, ud, "{\"status\":\"success\"}");
    return 0;
}

int ag_library_pull(ag_library *l, const char *name, ag_pull_line line, void *ud, char *why, size_t why_len) {
    if (!l->dir[0]) { snprintf(why, why_len, "this server has no models folder to pull into (--models)"); return -1; }
    char host[256], ns[256], model[256], tag[128];
    if (parse_ref(name, host, ns, model, tag) != 0) { snprintf(why, why_len, "invalid model name"); return -1; }
    if (is_file_tag(host, tag)) return hf_file_pull(l, ns, model, tag, line, ud, why, why_len);
    if (!strcmp(host, "dl.fbaipublicfiles.com") && ends_with(tag, ".th")) return maker_pull(l, host, ns, model, tag, line, ud, why, why_len);
    if (say(line, ud, "{\"status\":\"pulling manifest\"}")) { snprintf(why, why_len, "cancelled"); return -1; }
    size_t mlen = 0;
    char *m = fetch_manifest(host, ns, model, tag, &mlen, why, why_len);
    if (!m && !strcmp(host, "hf.co") && strstr(why, "sharded GGUF")) return hf_split_pull(l, ns, model, tag, line, ud, why, why_len);
    if (!m) return -1;
    jarena *a = jarena_new();
    jv *mj = jv_from_json(a, m, mlen, why, why_len);
    if (!mj || mj->t != J_MAP) { free(m); jarena_free(a); snprintf(why, why_len, "pull model manifest: not a manifest"); return -1; }
    jv *all = jv_list(a);
    const jv *layers = get(mj, "layers");
    for (size_t i = 0; layers && layers->t == J_LIST && i < layers->u.l.n; i++) jv_push(a, all, layers->u.l.a[i]);
    if (get(mj, "config")) jv_push(a, all, (jv *)get(mj, "config"));
    int rc = 0;
    for (size_t i = 0; i < all->u.l.n && rc == 0; i++) {
        char dg[128] = "", url[2048], dest[4400];
        double sz = 0;
        str_of(get(all->u.l.a[i], "digest"), dg, sizeof(dg));
        num_of(get(all->u.l.a[i], "size"), &sz);
        const char *hex = !strncmp(dg, "sha256:", 7) ? dg + 7 : dg;
        if (strlen(hex) != 64 || strspn(hex, "0123456789abcdef") != 64) { snprintf(why, why_len, "pull model manifest: a layer's digest is not one"); rc = -1; break; }
        pull_t p = {.line = line, .ud = ud, .total = (long long)sz};
        snprintf(p.status, sizeof(p.status), "pulling %.12s", hex);
        snprintf(p.digest, sizeof(p.digest), "%s", dg);
        blob_path(l, dg, dest, sizeof(dest));
        snprintf(url, sizeof(url), "https://%s/v2/%s/%s/blobs/%s", host, ns, model, dg);
        pull_progress(0, p.total, &p);
        char auth[600];
        const char *hs[3];
        if (ag_fetch_file(url, dest, hex, registry_headers(host, 0, auth, hs), pull_progress, &p, why, why_len) != 0) { rc = -1; break; }
        p.last_ns = 0;
        pull_progress(p.total, p.total, &p);
        if (p.stopped) { snprintf(why, why_len, "cancelled"); rc = -1; }
    }
    if (rc == 0 && say(line, ud, "{\"status\":\"verifying sha256 digest\"}")) rc = -1;
    if (rc == 0 && say(line, ud, "{\"status\":\"writing manifest\"}")) rc = -1;
    if (rc == 0) {
        char dir[4400], path[4600];
        snprintf(dir, sizeof(dir), "%s/ollama/manifests/%s/%s/%s", l->dir, host, ns, model);
        snprintf(path, sizeof(path), "%s/%s", dir, tag);
        if (mkdirs(dir) != 0 || write_whole(path, m, mlen) != 0) { snprintf(why, why_len, "the manifest could not be written: %s", strerror(errno)); rc = -1; }
    }
    free(m);
    jarena_free(a);
    if (rc == 0) {
        ag_library_scan(l);
        say(line, ud, "{\"status\":\"success\"}");
    }
    return rc;
}

typedef struct { const unsigned char *b; size_t n, at; } gread_t;

static int gread(gread_t *r, void *out, size_t k) {
    if (k > ((size_t)1 << 40) || r->at + k > r->n) { r->at += k; return -1; }
    if (out) memcpy(out, r->b + r->at, k);
    r->at += k;
    return 0;
}

static int gskip(gread_t *r, uint32_t ty, int depth) {
    static const size_t sizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (ty > 12) return -2;
    if (ty == 8) {
        uint64_t l;
        if (gread(r, &l, 8)) return -1;
        if (l > ((uint64_t)1 << 30)) return -2;
        return gread(r, NULL, (size_t)l);
    }
    if (ty != 9) return gread(r, NULL, sizes[ty]);
    uint32_t et;
    uint64_t cnt;
    if (gread(r, &et, 4) || gread(r, &cnt, 8)) return -1;
    if (et > 12 || depth > 2 || cnt > ((uint64_t)1 << 32)) return -2;
    if (et != 8 && et != 9) return gread(r, NULL, sizes[et] * (size_t)cnt);
    for (uint64_t i = 0; i < cnt; i++) {
        const int e = gskip(r, et, depth + 1);
        if (e) return e;
    }
    return 0;
}

static int gguf_header_len(const unsigned char *b, size_t n, size_t *len) {
    gread_t r = {b, n, 0};
    char magic[4];
    uint32_t ver = 0, align = 32;
    uint64_t nt = 0, nkv = 0;
    if (gread(&r, magic, 4) || gread(&r, &ver, 4) || gread(&r, &nt, 8) || gread(&r, &nkv, 8)) goto more;
    if (memcmp(magic, "GGUF", 4) || ver < 2 || ver > 3 || nt > 1000000 || nkv > 1000000) return -1;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl;
        uint32_t ty;
        if (gread(&r, &kl, 8)) goto more;
        if (kl > 65536) return -1;
        const size_t key_at = r.at;
        if (gread(&r, NULL, (size_t)kl) || gread(&r, &ty, 4)) goto more;
        if (ty == 4 && kl == 17 && !memcmp(b + key_at, "general.alignment", 17)) {
            if (gread(&r, &align, 4)) goto more;
            continue;
        }
        const int e = gskip(&r, ty, 0);
        if (e == -2) return -1;
        if (e) goto more;
    }
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl;
        uint32_t nd;
        if (gread(&r, &nl, 8)) goto more;
        if (nl > 65536) return -1;
        if (gread(&r, NULL, (size_t)nl) || gread(&r, &nd, 4)) goto more;
        if (nd > 8) return -1;
        if (gread(&r, NULL, 8 * (size_t)nd + 4 + 8)) goto more;
    }
    if (!align) align = 32;
    *len = (r.at + align - 1) / align * align;
    return 0;
more:
    *len = r.at > n ? r.at : n + 1;
    return 1;
}

#define REMOTE_MANIFEST_S (6L * 3600)
#define REMOTE_UNUSED_S (14L * 86400)
static char g_remote_dir[1024];

void ag_library_remote_keep(const char *models) {
    if (!models || !models[0] || g_remote_dir[0]) return;
    char dir[1024];
    if (snprintf(dir, sizeof(dir), "%s/aigearbox.remote", models) >= (int)sizeof(dir)) return;
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) return;
    snprintf(g_remote_dir, sizeof(g_remote_dir), "%s", dir);
    DIR *d = opendir(dir);
    const time_t now = time(NULL);
    for (struct dirent *e; d && (e = readdir(d)) != NULL;) {
        if (e->d_name[0] == '.') continue;
        char p[1400];
        struct stat st;
        snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
        if (stat(p, &st) == 0 && S_ISREG(st.st_mode) && now - st.st_mtime > REMOTE_UNUSED_S) unlink(p);
    }
    if (d) closedir(d);
}

static int remote_path(const char *key, const char *ext, char *out, size_t n) {
    if (!g_remote_dir[0]) return -1;
    ag_sha256 c;
    char hex[65];
    ag_sha256_init(&c);
    ag_sha256_add(&c, key, strlen(key));
    ag_sha256_hex(&c, hex);
    return snprintf(out, n, "%s/%s.%s", g_remote_dir, hex, ext) < (int)n ? 0 : -1;
}

static unsigned char *remote_read(const char *path, long max_age_s, size_t *len) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > ((off_t)512 << 20)) return NULL;
    if (max_age_s > 0 && time(NULL) - st.st_mtime > max_age_s) return NULL;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    unsigned char *b = malloc((size_t)st.st_size + 1);
    size_t have = 0;
    while (b && have < (size_t)st.st_size) {
        const ssize_t r = read(fd, b + have, (size_t)st.st_size - have);
        if (r <= 0) break;
        have += (size_t)r;
    }
    close(fd);
    if (!b || have != (size_t)st.st_size) { free(b); return NULL; }
    b[have] = 0;
    *len = have;
    if (max_age_s == 0) utimensat(AT_FDCWD, path, NULL, 0);
    return b;
}

static void remote_write(const char *path, const void *data, size_t n) {
    char tmp[1200];
    snprintf(tmp, sizeof(tmp), "%s.%d.part", path, (int)getpid());
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return;
    const int ok = write(fd, data, n) == (ssize_t)n;
    close(fd);
    if (!ok || rename(tmp, path) != 0) unlink(tmp);
}

static int remote_gguf_head(const char *host, const char *ns, const char *model, const char *dg, long long total, const char *path,
                            const char *name, const char *what, long long *header_bytes, char *why, size_t why_len, const char *own_url) {
    char url[2048];
    if (own_url) snprintf(url, sizeof(url), "%s", own_url);
    else snprintf(url, sizeof(url), "https://%s/v2/%s/%s/blobs/%s", host, ns, model, dg);
    unsigned char *buf = NULL;
    size_t have = 0, want = (size_t)4 << 20, hlen = 0;
    int rc = -1, fetched = 0;
    char kept[1200];
    const int keeps = remote_path(dg, "head", kept, sizeof(kept)) == 0;
    if (keeps) {
        size_t n = 0;
        unsigned char *b = remote_read(kept, 0, &n);
        if (b && gguf_header_len(b, n, &hlen) == 0 && hlen <= n) { buf = b; have = n; rc = 0; }
        else free(b);
    }
    for (int round = 0; rc != 0 && round < 12; round++) {
        if ((long long)want > total) want = (size_t)total;
        char *part = NULL;
        size_t got = 0;
        long st = 0;
        char auth[600];
        const char *hs[3];
        if (ag_fetch_range(url, registry_headers(host, 0, auth, hs), (long long)have, want - have, &part, &got, &st, why, why_len) != 0) break;
        if (st != 206 && st != 200) { snprintf(why, why_len, "%s: %ld reading its file's start", name, st); free(part); break; }
        buf = realloc(buf, have + got);
        memcpy(buf + have, part, got);
        have += got;
        free(part);
        const int g = gguf_header_len(buf, have, &hlen);
        if (g < 0) { snprintf(why, why_len, "%s's %s is not a GGUF the engine reads", name, what); break; }
        if (g == 0) { rc = 0; fetched = 1; break; }
        if (!got || (long long)have >= total || have > ((size_t)512 << 20)) {
            snprintf(why, why_len, "%s's %s's header could not be read whole", name, what);
            break;
        }
        want = hlen > have * 2 ? hlen + ((size_t)1 << 20) : have * 2;
    }
    if (rc == 0) {
        const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        const size_t w = have < hlen ? have : hlen;
        if (fd < 0 || write(fd, buf, w) != (ssize_t)w || ftruncate(fd, (off_t)total) != 0) {
            snprintf(why, why_len, "%s could not be written: %s", path, strerror(errno));
            rc = -1;
        }
        if (fd >= 0) close(fd);
        *header_bytes = (long long)have;
        if (rc == 0 && fetched && keeps) remote_write(kept, buf, w);
    }
    free(buf);
    return rc;
}

static int remote_manifest(const char *name, char *host, char *ns, char *model, char *tag, ag_remote_head *h, char *dg, size_t dg_len,
                           char *pdg, size_t pdg_len, char *why, size_t why_len) {
    memset(h, 0, sizeof(*h));
    dg[0] = pdg[0] = 0;
    if (parse_ref(name, host, ns, model, tag) != 0) { snprintf(why, why_len, "invalid model name"); return -1; }
    size_t mlen = 0;
    char key[1100], kept[1200];
    snprintf(key, sizeof(key), "%s/%s/%s:%s", host, ns, model, tag);
    const int keeps = remote_path(key, "manifest", kept, sizeof(kept)) == 0;
    char *m = keeps ? (char *)remote_read(kept, REMOTE_MANIFEST_S, &mlen) : NULL;
    const int fetched = !m;
    if (!m) m = fetch_manifest(host, ns, model, tag, &mlen, why, why_len);
    if (!m && !strcmp(host, "hf.co") && strstr(why, "sharded GGUF")) {
        double sizes[SPLIT_MAX], proj_size = 0;
        char proj_hex[65];
        int n = 0;
        if (hf_split_list(ns, model, tag, h->part_path, h->part_hex, sizes, &n, h->proj_path, proj_hex, &proj_size, why, why_len) != 0) return -1;
        h->n_parts = n;
        for (int k = 0; k < n; k++) h->part_bytes[k] = (long long)sizes[k], h->model_bytes += (long long)sizes[k];
        h->total_bytes = h->model_bytes;
        if (h->proj_path[0]) snprintf(pdg, pdg_len, "sha256:%s", proj_hex), h->projector_bytes = (long long)proj_size, h->total_bytes += (long long)proj_size;
        snprintf(dg, dg_len, "sha256:%s", h->part_hex[0]);
        return 0;
    }
    if (!m) return -1;
    jarena *a = jarena_new();
    const jv *mj = jv_from_json(a, m, mlen, why, why_len);
    double sz = 0;
    const jv *layers = get(mj, "layers");
    for (size_t i = 0; layers && layers->t == J_LIST && i < layers->u.l.n; i++) {
        char mt[128] = "";
        str_of(get(layers->u.l.a[i], "mediaType"), mt, sizeof(mt));
        sz = 0;
        num_of(get(layers->u.l.a[i], "size"), &sz);
        h->total_bytes += (long long)sz;
        if (!strcmp(mt, "application/vnd.ollama.image.model")) {
            str_of(get(layers->u.l.a[i], "digest"), dg, dg_len);
            h->model_bytes = (long long)sz;
        } else if (!strcmp(mt, "application/vnd.ollama.image.projector")) {
            if (!pdg[0]) str_of(get(layers->u.l.a[i], "digest"), pdg, pdg_len);
            h->projector_bytes += (long long)sz;
        }
    }
    sz = 0;
    if (num_of(get(get(mj, "config"), "size"), &sz)) h->total_bytes += (long long)sz;
    jarena_free(a);
    if (!dg[0] || h->model_bytes <= 0) { free(m); snprintf(why, why_len, "%s has no model file to run", name); return -1; }
    if (fetched && keeps) remote_write(kept, m, mlen);
    free(m);
    return 0;
}

int ag_library_remote_head(const char *name, const char *path, ag_remote_head *h, char *why, size_t why_len) {
    char host[256], ns[256], model[256], tag[128], dg[128], pdg[128];
    if (remote_manifest(name, host, ns, model, tag, h, dg, sizeof(dg), pdg, sizeof(pdg), why, why_len) != 0) return -1;
    if (!path) return 0;
    if (h->n_parts > 1) {
        long long hb = 0;
        h->header_bytes = 0;
        for (int k = 0; k < h->n_parts; k++) {
            char url[2048], pp[1200], pdg[80];
            snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, h->part_path[k]);
            snprintf(pdg, sizeof(pdg), "sha256:%s", h->part_hex[k]);
            if (k) snprintf(pp, sizeof(pp), "%s.part%d", path, k + 1);
            else snprintf(pp, sizeof(pp), "%s", path);
            if (remote_gguf_head(host, ns, model, pdg, h->part_bytes[k], pp, name, "model file", &hb, why, why_len, url) != 0) { ag_library_remote_drop(path); return -1; }
            h->header_bytes += hb;
        }
        return 0;
    }
    return remote_gguf_head(host, ns, model, dg, h->model_bytes, path, name, "model file", &h->header_bytes, why, why_len, NULL);
}

void ag_library_remote_drop(const char *path) {
    if (!path) return;
    unlink(path);
    for (int k = 2; k <= SPLIT_MAX; k++) {
        char pp[1200];
        snprintf(pp, sizeof(pp), "%s.part%d", path, k);
        unlink(pp);
    }
}

int ag_library_remote_projector(const char *name, const char *path, long long *bytes, char *why, size_t why_len) {
    char host[256], ns[256], model[256], tag[128], dg[128], pdg[128];
    ag_remote_head h;
    *bytes = 0;
    if (remote_manifest(name, host, ns, model, tag, &h, dg, sizeof(dg), pdg, sizeof(pdg), why, why_len) != 0) return -1;
    if (!pdg[0] || h.projector_bytes <= 0) return 1;
    long long hb = 0;
    char url[2048] = "";
    if (h.proj_path[0]) snprintf(url, sizeof(url), "https://huggingface.co/%s/%s/resolve/main/%s", ns, model, h.proj_path);
    if (remote_gguf_head(host, ns, model, pdg, h.projector_bytes, path, name, "picture part", &hb, why, why_len, url[0] ? url : NULL) != 0) return -1;
    *bytes = h.projector_bytes;
    return 0;
}

static void rm_tree(const char *path) {
    DIR *d = opendir(path);
    if (!d) { unlink(path); return; }
    struct dirent *de;
    while ((de = readdir(d))) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char p[4800];
        snprintf(p, sizeof(p), "%s/%s", path, de->d_name);
        rm_tree(p);
    }
    closedir(d);
    rmdir(path);
}

static void blobs_unused(ag_library *l) {
    char bdir[4400];
    snprintf(bdir, sizeof(bdir), "%s/ollama/blobs", l->dir);
    DIR *d = opendir(bdir);
    if (!d) return;
    char *named = NULL;
    size_t nn = 0;
    pthread_mutex_lock(&l->mu);
    for (int i = 0; i < l->n; i++) {
        if (strcmp(l->e[i].source, "ollama")) continue;
        char mp[4400];
        char host[256], ns[256], model[256], tag[128];
        parse_ref(l->e[i].name, host, ns, model, tag);
        snprintf(mp, sizeof(mp), "%s/ollama/manifests/%s/%s/%s/%s", l->dir, host, ns, model, tag);
        size_t k = 0;
        char *s = read_file(mp, &k);
        if (!s) continue;
        named = realloc(named, nn + k + 2);
        memcpy(named + nn, s, k);
        nn += k;
        named[nn++] = '\n';
        named[nn] = 0;
        free(s);
    }
    pthread_mutex_unlock(&l->mu);
    struct dirent *de;
    while ((de = readdir(d))) {
        if (strncmp(de->d_name, "sha256-", 7)) continue;
        if (named && memmem(named, nn, de->d_name + 7, strlen(de->d_name + 7))) continue;
        char p[4700];
        snprintf(p, sizeof(p), "%s/%s", bdir, de->d_name);
        unlink(p);
    }
    closedir(d);
    char cdir[4400];
    snprintf(cdir, sizeof(cdir), "%s/ollama/companions", l->dir);
    DIR *cd = opendir(cdir);
    while (cd && (de = readdir(cd))) {
        if (de->d_name[0] == '.' || (named && memmem(named, nn, de->d_name, strlen(de->d_name)))) continue;
        char cmd[4800];
        snprintf(cmd, sizeof(cmd), "%s/%s", cdir, de->d_name);
        rm_tree(cmd);
    }
    if (cd) closedir(cd);
    free(named);
}

static void card_name_of(const char *name, char *out, size_t n) {
    size_t k = 0;
    for (const char *p = name; *p && k + 3 < n; p++) {
        if (*p == '/') { out[k++] = '_'; out[k++] = '_'; }
        else out[k++] = *p;
    }
    out[k] = 0;
    snprintf(out + k, n - k, ".yaml");
}

int ag_library_card_write(ag_library *l, const char *name, const char *from, const jv *settings, char *why, size_t why_len) {
    if (!l->dir[0]) { snprintf(why, why_len, "this server has no models folder to keep a card in (--models)"); return -1; }
    if (!name || !*name || !from || !*from) { snprintf(why, why_len, "a card needs the model's name and the model it is made from"); return -1; }
    ag_entry b, x;
    if (ag_library_find(l, from, &b) != 0) { snprintf(why, why_len, "model '%s' not found", from); return -1; }
    const int have = ag_library_find(l, name, &x) == 0, same = !strcmp(name, from);
    char fname[600];
    const char *names_from;
    ag_entry w = b;
    for (int k = 0; k < 16 && w.from[0] && strcmp(w.from, w.name); k++) {
        if (!strcmp(w.from, name)) { snprintf(why, why_len, "model '%s' is made from '%s' already: a card cannot be made from itself", from, name); return -1; }
        char up[256];
        snprintf(up, sizeof(up), "%s", w.from);
        if (ag_library_find(l, up, &w) != 0) break;
    }
    if (have && x.card_file[0] && same) {
        snprintf(fname, sizeof(fname), "%s", x.card_file);
        names_from = x.from[0] ? x.from : NULL;
    } else if (have && x.from[0] && strcmp(x.from, x.name)) {
        snprintf(fname, sizeof(fname), "%s", x.card_file);
        names_from = from;
    } else if (have && !same) {
        snprintf(why, why_len, "model '%s' is a model of its own already: remove it first, or give the new one another name", name);
        return -1;
    } else {
        card_name_of(name, fname, sizeof(fname));
        char p[4700];
        snprintf(p, sizeof(p), "%s/%s", l->dir, fname);
        if (access(p, F_OK) == 0) { snprintf(why, why_len, "the models folder has a file %s already, not this model's card", fname); return -1; }
        names_from = from;
    }
    jarena *a = jarena_new();
    jv *c = jv_map(a);
    jv_set(a, c, "name", jv_str(a, name, strlen(name)));
    if (names_from) jv_set(a, c, "from", jv_str(a, names_from, strlen(names_from)));
    for (size_t i = 0; settings && settings->t == J_MAP && i < settings->u.m.n; i++)
        if (strcmp(settings->u.m.k[i]->u.s.s, "name") && strcmp(settings->u.m.k[i]->u.s.s, "from"))
            jv_set(a, c, settings->u.m.k[i]->u.s.s, settings->u.m.v[i]);
    size_t n = 0;
    char *text = yaml_dump(a, c, 1, &n);
    char path[4700];
    snprintf(path, sizeof(path), "%s/%s", l->dir, fname);
    FILE *f = fopen(path, "w");
    const int ok = f && fwrite(text, 1, n, f) == n;
    if (f) fclose(f);
    jarena_free(a);
    if (!ok) { snprintf(why, why_len, "the card %s could not be written", path); return -1; }
    ag_library_scan(l);
    return 0;
}

jv *ag_library_card_settings(ag_library *l, jarena *a, const char *name) {
    ag_entry e;
    if (ag_library_find(l, name, &e) != 0 || !e.card_file[0]) return NULL;
    char path[4700], why[256];
    snprintf(path, sizeof(path), "%s/%s", l->dir, e.card_file);
    size_t n = 0;
    char *s = read_file(path, &n);
    if (!s) return NULL;
    jv *c = yaml_parse(a, s, n, why, sizeof(why));
    free(s);
    return c && c->t == J_MAP ? c : NULL;
}

char *ag_library_template_text(ag_library *l, const ag_entry *e) {
    if (!e->template_card[0]) return NULL;
    char path[4700], why[256];
    snprintf(path, sizeof(path), "%s/%s", l->dir, e->template_card);
    size_t n = 0;
    char *s = read_file(path, &n);
    if (!s) return NULL;
    jarena *a = jarena_new();
    jv *c = yaml_parse(a, s, n, why, sizeof(why));
    free(s);
    const jv *t = c && c->t == J_MAP ? get(c, "template") : NULL;
    char *out = t && t->t == J_STR ? strndup(t->u.s.s, t->u.s.n) : NULL;
    jarena_free(a);
    return out;
}

static const char *const card_keys[] = {"context_size", "threads", "card_sms", "cpu_cores", "slots", "card", "placement", "system_prompt",
                                        "stopwords", "template", "keep", "pictures", "card_bytes", "context_own"};
static const char *const card_sampling[] = {"temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty",
                                            "frequency_penalty", "repeat_last_n"};

int ag_library_card_drop(ag_library *l, const char *name, char *why, size_t why_len) {
    ag_entry e;
    if (ag_library_find(l, name, &e) != 0) { snprintf(why, why_len, "model '%s' not found", name); return -1; }
    if (!e.card_file[0]) { snprintf(why, why_len, "model '%s' has no card of its own", name); return -1; }
    char path[4700];
    snprintf(path, sizeof(path), "%s/%s", l->dir, e.card_file);
    if (e.from[0]) {
        if (unlink(path) != 0) { snprintf(why, why_len, "the card %s could not be removed", path); return -1; }
        ag_library_scan(l);
        return 0;
    }
    jarena *a = jarena_new();
    jv *c = ag_library_card_settings(l, a, name);
    if (!c) { jarena_free(a); snprintf(why, why_len, "the card %s could not be read", path); return -1; }
    for (size_t i = 0; i < sizeof(card_keys) / sizeof(*card_keys); i++) jv_del(c, card_keys[i]);
    jv *p = jv_get(c, "parameters");
    for (size_t i = 0; p && p->t == J_MAP && i < sizeof(card_sampling) / sizeof(*card_sampling); i++) jv_del(p, card_sampling[i]);
    size_t n = 0;
    char *text = yaml_dump(a, c, 1, &n);
    FILE *f = fopen(path, "w");
    const int ok = f && fwrite(text, 1, n, f) == n;
    if (f) fclose(f);
    jarena_free(a);
    if (!ok) { snprintf(why, why_len, "the card %s could not be written", path); return -1; }
    ag_library_scan(l);
    return 0;
}

int ag_library_remove(ag_library *l, const char *name, char *why, size_t why_len) {
    ag_entry e;
    if (ag_library_find(l, name, &e) != 0) { snprintf(why, why_len, "model '%s' not found", name); return -1; }
    if (e.from[0] && e.card_file[0]) {
        if (ag_library_card_drop(l, name, why, why_len) != 0) return -1;
        return strcmp(e.name, e.from) ? 0 : ag_library_remove(l, name, why, why_len);
    }
    if (!strcmp(e.source, "file")) { snprintf(why, why_len, "model '%s' is a file named to this server, not one of its folder", name); return -1; }
    if (!strcmp(e.source, "ollama")) {
        char host[256], ns[256], model[256], tag[128], mp[4400];
        parse_ref(e.name, host, ns, model, tag);
        snprintf(mp, sizeof(mp), "%s/ollama/manifests/%s/%s/%s/%s", l->dir, host, ns, model, tag);
        if (unlink(mp) != 0) { snprintf(why, why_len, "model '%s' not found", name); return -1; }
        if (strchr(tag, '/')) *strrchr(mp, '/') = 0, rmdir(mp);
        ag_library_scan(l);
        blobs_unused(l);
        return 0;
    }
    const int rc = remove_settings_model(l, &e, why, why_len);
    ag_library_scan(l);
    return rc;
}

int ag_library_copy(ag_library *l, const char *from, const char *to, char *why, size_t why_len) {
    ag_entry e;
    if (ag_library_find(l, from, &e) != 0) { snprintf(why, why_len, "model '%s' not found", from); return -1; }
    if (e.from[0] && e.card_file[0]) {
        char path[4700];
        snprintf(path, sizeof(path), "%s/%s", l->dir, e.card_file);
        size_t n = 0;
        char *s = read_file(path, &n);
        if (!s) { snprintf(why, why_len, "model '%s' not found", from); return -1; }
        jarena *a = jarena_new();
        jv *c = yaml_parse(a, s, n, why, why_len);
        free(s);
        const int rc = c && c->t == J_MAP ? ag_library_card_write(l, to, e.from, c, why, why_len) : -1;
        jarena_free(a);
        return rc;
    }
    if (!strcmp(e.source, "ollama")) {
        char host[256], ns[256], model[256], tag[128], mp[4400], dir[4400], dp[4600];
        parse_ref(e.name, host, ns, model, tag);
        snprintf(mp, sizeof(mp), "%s/ollama/manifests/%s/%s/%s/%s", l->dir, host, ns, model, tag);
        size_t n = 0;
        char *s = read_file(mp, &n);
        if (!s) { snprintf(why, why_len, "model '%s' not found", from); return -1; }
        parse_ref(to, host, ns, model, tag);
        snprintf(dir, sizeof(dir), "%s/ollama/manifests/%s/%s/%s", l->dir, host, ns, model);
        snprintf(dp, sizeof(dp), "%s/%s", dir, tag);
        if (strchr(tag, '/')) snprintf(dir, sizeof(dir), "%.*s", (int)(strrchr(dp, '/') - dp), dp);
        const int rc = mkdirs(dir) == 0 && write_whole(dp, s, n) == 0 ? 0 : -1;
        free(s);
        if (rc) snprintf(why, why_len, "the copy could not be written: %s", strerror(errno));
        ag_library_scan(l);
        return rc;
    }
    char src[4400], dst[4400], name[256];
    snprintf(name, sizeof(name), "%s", to);
    const size_t k = strlen(name);
    if (k > 7 && !strcmp(name + k - 7, ":latest")) name[k - 7] = 0;
    if (strchr(name, '/') || strstr(name, "..")) { snprintf(why, why_len, "the name %s cannot be a file's", to); return -1; }
    snprintf(src, sizeof(src), "%s/%s.yaml", l->dir, e.name);
    snprintf(dst, sizeof(dst), "%s/%s.yaml", l->dir, name);
    size_t n = 0;
    char *s = read_file(src, &n);
    if (!s) { snprintf(why, why_len, "model '%s' is a file named to this server, it cannot be copied", from); return -1; }
    jarena *a = jarena_new();
    jv *c = yaml_parse(a, s, n, why, why_len);
    free(s);
    if (!c || c->t != J_MAP) { jarena_free(a); return -1; }
    jv_set(a, c, "name", jv_str(a, name, strlen(name)));
    size_t ol = 0;
    char *out = yaml_dump(a, c, 1, &ol);
    const int rc = write_whole(dst, out, ol);
    jarena_free(a);
    if (rc) snprintf(why, why_len, "the copy could not be written: %s", strerror(errno));
    ag_library_scan(l);
    return rc ? -1 : 0;
}
