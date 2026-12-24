#include "licences.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

#include "aigearbox/lips.h"
#include "aigearbox/separate.h"
#include "fetch.h"

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static pthread_mutex_t cat_mu = PTHREAD_MUTEX_INITIALIZER;
static jarena *cat_a;
static const jv *cat;

const jv *ag_json_beside(jarena *a, const char *file, const char *env) {
    char path[4200], exe[4096], w[128] = "";
    const char *named = getenv(env);
    if (named && *named) snprintf(path, sizeof(path), "%s", named);
    else {
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        exe[n > 0 ? n : 0] = 0;
        char *sl = strrchr(exe, '/');
        if (sl) *sl = 0;
        snprintf(path, sizeof(path), "%s/%s", n > 0 ? exe : ".", file);
    }
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "aigearbox: there is no %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = n > 0 ? malloc((size_t)n) : NULL;
    const jv *o = b && fread(b, 1, (size_t)n, f) == (size_t)n ? jv_from_json(a, b, (size_t)n, w, sizeof(w)) : NULL;
    if (!o) fprintf(stderr, "aigearbox: %s could not be read: %s\n", path, w);
    free(b);
    fclose(f);
    return o && o->t == J_MAP ? o : NULL;
}

static const jv *catalogue(void) {
    pthread_mutex_lock(&cat_mu);
    if (!cat_a) cat_a = jarena_new(), cat = ag_json_beside(cat_a, "licences.json", "AIGEARBOX_LICENCES");
    pthread_mutex_unlock(&cat_mu);
    return cat;
}

static const char *word_of(const jv *m, const char *k) {
    const jv *v = m ? jv_get(m, k) : NULL;
    return v && v->t == J_STR ? v->u.s.s : NULL;
}

const char *ag_licence_disclaimer(void) {
    const char *d = word_of(catalogue(), "disclaimer");
    return d ? d : "This model runs on your own device; its licence binds you, and FlowFoundry grants you nothing beyond it.";
}

static int carried(const char *id, char *name, size_t nn, char *from, size_t fn, char **text) {
    const jv *texts = catalogue() ? jv_get(catalogue(), "texts") : NULL, *t = texts ? jv_get(texts, id) : NULL;
    const char *tx = word_of(t, "text");
    if (!tx) return -1;
    snprintf(name, nn, "%s", word_of(t, "name") ? word_of(t, "name") : id);
    if (from) snprintf(from, fn, "%s", word_of(t, "from") ? word_of(t, "from") : "");
    *text = strdup(tx);
    return 0;
}

static const char *offered(const ag_entry *e) {
    const jv *ms = catalogue() ? jv_get(catalogue(), "models") : NULL;
    const char *fam = ag_separate_family_of(e->file);
    if (!fam) fam = ag_lips_family_of(e->file);
    for (size_t i = 0; ms && ms->t == J_LIST && i < ms->u.l.n; i++) {
        const char *st = word_of(ms->u.l.a[i], "starts"), *fm = word_of(ms->u.l.a[i], "family");
        if ((st && !strncmp(e->name, st, strlen(st))) || (fm && fam && !strcmp(fm, fam))) return word_of(ms->u.l.a[i], "licence");
    }
    return NULL;
}

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static void path_of(const char *models, char *out, size_t n) { snprintf(out, n, "%s/aigearbox.licences", models ? models : "."); }

static jv *load(jarena *a, const char *models) {
    char p[4200];
    path_of(models, p, sizeof(p));
    FILE *f = fopen(p, "rb");
    jv *o = NULL;
    if (f) {
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *b = n > 0 ? malloc((size_t)n + 1) : NULL;
        if (b && fread(b, 1, (size_t)n, f) == (size_t)n) {
            char w[128];
            o = jv_from_json(a, b, (size_t)n, w, sizeof(w));
        }
        free(b);
        fclose(f);
    }
    if (!o || o->t != J_MAP) o = jv_map(a);
    jv *l = jv_get(o, "models");
    if (!l || l->t != J_LIST) jv_set(a, o, "models", jv_list(a));
    jv_set(a, o, "disclaimer", jv_str(a, ag_licence_disclaimer(), strlen(ag_licence_disclaimer())));
    return o;
}

static int store(jarena *a, const char *models, const jv *o) {
    char p[4200], tmp[4300];
    path_of(models, p, sizeof(p));
    snprintf(tmp, sizeof(tmp), "%s.new", p);
    size_t n = 0;
    char *s = jv_to_json(a, o, &n);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    const size_t w = fwrite(s, 1, n, f);
    if (fclose(f) != 0 || w != n) return -1;
    return rename(tmp, p);
}

static jv *line_of(const jv *o, const char *name, size_t *at) {
    const jv *l = jv_get(o, "models");
    for (size_t i = 0; l && l->t == J_LIST && i < l->u.l.n; i++) {
        const jv *m = jv_get(l->u.l.a[i], "model");
        if (m && m->t == J_STR && m->u.s.n == strlen(name) && !memcmp(m->u.s.s, name, m->u.s.n)) {
            if (at) *at = i;
            return l->u.l.a[i];
        }
    }
    return NULL;
}

static char *dup_range(const char *s, const char *e) {
    const size_t n = (size_t)(e - s);
    char *o = malloc(n + 1);
    memcpy(o, s, n);
    o[n] = 0;
    return o;
}

static char *fetched(const char *url) {
    char *body = NULL, why[256];
    size_t len = 0;
    long st = 0;
    if (ag_fetch_text(url, NULL, &body, &len, &st, why, sizeof(why)) != 0 || st != 200 || !body || !len) { free(body); return NULL; }
    return body;
}

static char *readme_section(const char *md) {
    for (const char *p = md; p && *p; p = strchr(p, '\n') ? strchr(p, '\n') + 1 : NULL) {
        if (*p != '#') continue;
        int lv = 0;
        while (p[lv] == '#') lv++;
        const char *t = p + lv;
        while (*t == ' ') t++;
        if (strncasecmp(t, "licen", 5)) continue;
        const char *body = strchr(p, '\n');
        if (!body) return NULL;
        const char *e = body + 1;
        for (; *e; e = strchr(e, '\n') ? strchr(e, '\n') + 1 : e + strlen(e)) {
            int l2 = 0;
            while (e[l2] == '#') l2++;
            if (l2 && l2 <= lv && e[l2] == ' ') break;
        }
        while (e > body && (e[-1] == '\n' || e[-1] == ' ')) e--;
        return e > body + 1 ? dup_range(body + 1, e) : NULL;
    }
    return NULL;
}

static char *from_hugging_face(const char *repo, const char *file, char *name, size_t nn, char *source, size_t sn) {
    char url[1400], *api = NULL;
    snprintf(url, sizeof(url), "https://huggingface.co/api/models/%s", repo);
    api = fetched(url);
    jarena *a = jarena_new();
    char w[128];
    const jv *v = api ? jv_from_json(a, api, strlen(api), w, sizeof(w)) : NULL;
    const jv *sib = v ? jv_get(v, "siblings") : NULL, *card = v ? jv_get(v, "cardData") : NULL;
    char dir[600] = "", *text = NULL;
    const char *slash = file ? strrchr(file, '/') : NULL;
    if (slash) snprintf(dir, sizeof(dir), "%.*s/", (int)(slash - file), file);
    for (int pass = 0; pass < 2 && !text; pass++) {
        const char *in = pass ? "" : dir;
        if (pass && !dir[0]) break;
        for (size_t i = 0; sib && sib->t == J_LIST && i < sib->u.l.n && !text; i++) {
            const jv *f = jv_get(sib->u.l.a[i], "rfilename");
            if (!f || f->t != J_STR) continue;
            char fn[600];
            snprintf(fn, sizeof(fn), "%.*s", (int)f->u.s.n, f->u.s.s);
            const size_t dl = strlen(in);
            if (strncmp(fn, in, dl) || strchr(fn + dl, '/')) continue;
            const char *base = fn + dl;
            if (strncasecmp(base, "LICENSE", 7) && strncasecmp(base, "LICENCE", 7) && strncasecmp(base, "COPYING", 7)) continue;
            snprintf(url, sizeof(url), "https://huggingface.co/%s/resolve/main/%s", repo, fn);
            if ((text = fetched(url)) != NULL) snprintf(name, nn, "%.200s's %.150s", repo, base), snprintf(source, sn, "%s", url);
        }
    }
    const jv *lic = card ? jv_get(card, "license") : NULL, *ids = catalogue() ? jv_get(catalogue(), "by_id") : NULL;
    if (!text && lic && lic->t == J_STR && ids) {
        char id[64];
        snprintf(id, sizeof(id), "%.*s", (int)lic->u.s.n, lic->u.s.s);
        for (char *c = id; *c; c++) *c = (char)(*c >= 'A' && *c <= 'Z' ? *c + 32 : *c);
        const char *which = word_of(ids, id);
        if (which && carried(which, name, nn, NULL, 0, &text) == 0)
            snprintf(source, sn, "the licence https://huggingface.co/%s names (%s), its text as the engine carries it", repo, id);
    }
    if (!text) {
        snprintf(url, sizeof(url), "https://huggingface.co/%s/resolve/main/README.md", repo);
        char *md = fetched(url);
        if (md && (text = readme_section(md)) != NULL) {
            snprintf(name, nn, "%.300s's licence section", repo);
            snprintf(source, sn, "the licence section of %s", url);
        }
        free(md);
    }
    jarena_free(a);
    free(api);
    return text;
}

int ag_licence_record(const char *models, const ag_entry *e, char *why, size_t why_len) {
    char name[400] = "", source[1600] = "";
    char *text = NULL;
    const char *hf = !strncmp(e->name, "hf.co/", 6) ? e->name + 6 : NULL;
    const char *which = offered(e);
    char from[1200] = "";
    if (which && carried(which, name, sizeof(name), from, sizeof(from), &text) == 0)
        snprintf(source, sizeof(source), "its makers' licence (%s), as the engine's licences file holds it", from);
    if (!text && e->license_[0]) {
        const char *hex = !strncmp(e->license_, "sha256:", 7) ? e->license_ + 7 : e->license_;
        char bp[4400];
        snprintf(bp, sizeof(bp), "%s/ollama/blobs/sha256-%s", models, hex);
        FILE *f = fopen(bp, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            const long n = ftell(f);
            fseek(f, 0, SEEK_SET);
            text = n > 0 ? malloc((size_t)n + 1) : NULL;
            if (text && fread(text, 1, (size_t)n, f) == (size_t)n) text[n] = 0;
            else free(text), text = NULL;
            fclose(f);
        }
        if (text) snprintf(name, sizeof(name), "%s's licence", e->name), snprintf(source, sizeof(source), "its Ollama manifest's licence layer");
    }
    if (!text && hf) {
        char repo[600], file[600] = "";
        const char *colon = strchr(hf, ':');
        snprintf(repo, sizeof(repo), "%.*s", (int)(colon ? colon - hf : (long)strlen(hf)), hf);
        if (colon) snprintf(file, sizeof(file), "%s", colon + 1);
        text = from_hugging_face(repo, file[0] ? file : NULL, name, sizeof(name), source, sizeof(source));
    }
    int rc = 0;
    if (!text) {
        char t[800];
        snprintf(t, sizeof(t), "No licence was found where %s was fetched: neither a licence file, nor a licence its card names, nor a "
                 "licence section in its README. Its makers' terms are unknown; ask them before you use it.", e->name);
        text = strdup(t);
        snprintf(name, sizeof(name), "none found");
        snprintf(source, sizeof(source), "where it was fetched");
        say(why, why_len, "no licence was found for %s", e->name);
        rc = -1;
    }
    pthread_mutex_lock(&mu);
    jarena *a = jarena_new();
    jv *o = load(a, models), *l = jv_get(o, "models");
    size_t at = 0;
    jv *old = line_of(o, e->name, &at), *ln = jv_map(a);
    jv_set(a, ln, "model", jv_str(a, e->name, strlen(e->name)));
    jv_set(a, ln, "licence", jv_str(a, name, strlen(name)));
    jv_set(a, ln, "source", jv_str(a, source, strlen(source)));
    jv_set(a, ln, "text", jv_str(a, text, strlen(text)));
    jv_set(a, ln, "accepted", jv_bool(0));
    jv_set(a, ln, "accepted_at", jv_none());
    if (old) {
        jarena_free(a);
        pthread_mutex_unlock(&mu);
        free(text);
        return 0;
    }
    jv_push(a, l, ln);
    if (store(a, models, o) != 0 && rc == 0) say(why, why_len, "the licences could not be kept in the models folder"), rc = -1;
    jarena_free(a);
    pthread_mutex_unlock(&mu);
    free(text);
    return rc;
}

int ag_licence_accepted(const char *models, const char *name) {
    pthread_mutex_lock(&mu);
    jarena *a = jarena_new();
    const jv *ln = line_of(load(a, models), name, NULL), *ok = ln ? jv_get(ln, "accepted") : NULL;
    const int yes = ok && ok->t == J_BOOL && ok->u.b;
    jarena_free(a);
    pthread_mutex_unlock(&mu);
    return yes;
}

int ag_licence_accept(const char *models, const char *name, int accept, char *why, size_t why_len) {
    pthread_mutex_lock(&mu);
    jarena *a = jarena_new();
    jv *o = load(a, models), *ln = line_of(o, name, NULL);
    int rc = -1;
    if (!ln) say(why, why_len, "AIGearbox holds no licence for %s; it is recorded when the model is pulled", name);
    else {
        char at[40] = "";
        const time_t t = time(NULL);
        struct tm tm;
        gmtime_r(&t, &tm);
        strftime(at, sizeof(at), "%Y-%m-%dT%H:%M:%SZ", &tm);
        jv_set(a, ln, "accepted", jv_bool(accept));
        jv_set(a, ln, "accepted_at", accept ? jv_str(a, at, strlen(at)) : jv_none());
        if (store(a, models, o) != 0) say(why, why_len, "the licences could not be kept in the models folder");
        else rc = 0, say(why, why_len, "%s's licence is %s on this device", name, accept ? "accepted" : "no longer accepted");
    }
    jarena_free(a);
    pthread_mutex_unlock(&mu);
    return rc;
}

void ag_licence_drop(const char *models, const char *name) {
    pthread_mutex_lock(&mu);
    jarena *a = jarena_new();
    jv *o = load(a, models), *l = jv_get(o, "models");
    size_t at = 0;
    if (line_of(o, name, &at)) {
        for (size_t i = at; i + 1 < l->u.l.n; i++) l->u.l.a[i] = l->u.l.a[i + 1];
        l->u.l.n--;
        store(a, models, o);
    }
    jarena_free(a);
    pthread_mutex_unlock(&mu);
}

jv *ag_licences_json(jarena *a, const char *models, ag_library *lib) {
    for (int i = 0, k = ag_library_count(lib); i < k; i++) {
        ag_entry e;
        if (ag_library_get(lib, i, &e) != 0) continue;
        pthread_mutex_lock(&mu);
        jarena *t = jarena_new();
        const int has = line_of(load(t, models), e.name, NULL) != NULL;
        jarena_free(t);
        pthread_mutex_unlock(&mu);
        if (!has) {
            char why[256];
            ag_licence_record(models, &e, why, sizeof(why));
        }
    }
    pthread_mutex_lock(&mu);
    jv *o = load(a, models), *out = jv_map(a), *list = jv_list(a);
    const jv *l = jv_get(o, "models");
    for (size_t i = 0; l && l->t == J_LIST && i < l->u.l.n; i++) {
        const jv *m = jv_get(l->u.l.a[i], "model");
        char nm[400];
        ag_entry e;
        if (!m || m->t != J_STR) continue;
        snprintf(nm, sizeof(nm), "%.*s", (int)m->u.s.n, m->u.s.s);
        if (ag_library_find(lib, nm, &e) == 0) jv_push(a, list, l->u.l.a[i]);
    }
    char p[4200];
    path_of(models, p, sizeof(p));
    jv_set(a, out, "file", jv_str(a, p, strlen(p)));
    jv_set(a, out, "disclaimer", jv_str(a, ag_licence_disclaimer(), strlen(ag_licence_disclaimer())));
    jv_set(a, out, "licences", list);
    pthread_mutex_unlock(&mu);
    return out;
}
