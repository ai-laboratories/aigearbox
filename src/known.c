#include "known.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct known {
    struct known *next;
    const char *what;
    char *path;
    long long size, s, ns;
    const void *v;
} known;

static _Atomic(known *) head;

int ag_known(const char *what, const char *path, const void **v) {
    struct stat st;
    if (!path || stat(path, &st) != 0) return 0;
    for (const known *k = atomic_load(&head); k; k = k->next)
        if (k->size == (long long)st.st_size && k->s == (long long)st.st_mtim.tv_sec && k->ns == (long long)st.st_mtim.tv_nsec && !strcmp(k->what, what) && !strcmp(k->path, path)) {
            *v = k->v;
            return 1;
        }
    return 0;
}

const void *ag_keep(const char *what, const char *path, const void *v) {
    struct stat st;
    known *k = path && stat(path, &st) == 0 ? calloc(1, sizeof(*k)) : NULL;
    if (k && !(k->path = strdup(path))) free(k), k = NULL;
    if (!k) return v;
    k->what = what, k->size = (long long)st.st_size, k->s = (long long)st.st_mtim.tv_sec, k->ns = (long long)st.st_mtim.tv_nsec, k->v = v;
    k->next = atomic_load(&head);
    while (!atomic_compare_exchange_weak(&head, &k->next, k)) {}
    return v;
}
