#include "limitations.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "licences.h"

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static jarena *kept;
static const jv *all;

static void add(jarena *a, jv *can, jv *lim, const jv *from, const char *of) {
    const jv *c = jv_get(from, "can"), *l = jv_get(from, "limitations");
    for (size_t i = 0; c && c->t == J_LIST && i < c->u.l.n; i++) jv_push(a, can, jv_copy(a, c->u.l.a[i]));
    for (size_t i = 0; l && l->t == J_LIST && i < l->u.l.n; i++) {
        jv *one = jv_map(a);
        jv_set(a, one, "of", jv_str(a, of, strlen(of)));
        jv_set(a, one, "text", jv_copy(a, l->u.l.a[i]));
        jv_push(a, lim, one);
    }
}

jv *ag_limitations(jarena *a, const char *family, const char *const *names, int n_names) {
    pthread_mutex_lock(&mu);
    if (!kept) kept = jarena_new(), all = ag_json_beside(kept, "limitations.json", "AIGEARBOX_LIMITATIONS");
    pthread_mutex_unlock(&mu);
    if (!all) return NULL;
    const jv *fs = jv_get(all, "families"), *f = fs && fs->t == J_MAP && family && *family ? jv_get(fs, family) : NULL, *ms = jv_get(all, "models"), *m = NULL;
    for (size_t i = 0; !m && ms && ms->t == J_LIST && i < ms->u.l.n; i++) {
        const jv *st = jv_get(ms->u.l.a[i], "starts");
        for (int k = 0; st && st->t == J_STR && k < n_names; k++)
            if (names[k] && !strncmp(names[k], st->u.s.s, st->u.s.n)) m = ms->u.l.a[i];
    }
    if (!f && !m) return NULL;
    const jv *instead = m ? jv_get(m, "instead") : NULL, *name;
    if (instead && instead->t == J_BOOL && instead->u.b) f = NULL;
    jv *o = jv_map(a), *can = jv_list(a), *lim = jv_list(a);
    if (f) add(a, can, lim, f, "family");
    if (m) add(a, can, lim, m, "model");
    name = f ? jv_get(f, "name") : jv_get(m, "name");
    jv_set(a, o, "family", name && name->t == J_STR ? jv_copy(a, name) : jv_str(a, "", 0));
    jv_set(a, o, "can", can);
    jv_set(a, o, "limitations", lim);
    return o;
}

void ag_limitations_line(const jv *of, char *out, size_t n) {
    out[0] = 0;
    const jv *l = of ? jv_get(of, "limitations") : NULL;
    size_t at = 0;
    for (size_t i = 0; l && l->t == J_LIST && i < l->u.l.n; i++) {
        const jv *t = jv_get(l->u.l.a[i], "text");
        if (!t || t->t != J_STR) continue;
        const int k = snprintf(out + at, n - at, "%s%.*s", at ? " " : "", (int)t->u.s.n, t->u.s.s);
        if (k < 0 || (size_t)k >= n - at) { out[at] = 0; return; }
        at += (size_t)k;
    }
}
