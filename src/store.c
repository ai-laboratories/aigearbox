#define _GNU_SOURCE
#include "store.h"

#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC 0x32434741u

typedef struct {
    uint32_t magic, n, n_ck, pad;
    uint64_t seq, data_size, state_size;
} head_t;

typedef struct job {
    int kind;
    uint64_t seq;
    int n, n_ck;
    const int32_t *tokens;
    int ck_pos[AG_STORE_MAX_CK];
    void *ck_states[AG_STORE_MAX_CK];
    uint64_t ck_sizes[AG_STORE_MAX_CK];
    const void *data;
    size_t data_size;
    void (*release)(void *);
    void *ctx;
    struct job *next;
} job_t;

typedef struct { uint64_t seq; size_t size; } file_t;
typedef struct { int what; uint64_t seq; } done_t;

struct ag_store {
    char dir[4096];
    size_t limit, state_size, bytes;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    job_t *head, *tail;
    int stop;
    file_t *files;
    int n_files, cap_files;
    done_t *done;
    int n_done, cap_done;
};

static void path_of(const ag_store *st, uint64_t seq, char *out, size_t cap, int tmp) {
    snprintf(out, cap, "%s/%se%016llx.agc", st->dir, tmp ? ".tmp-" : "", (unsigned long long)seq);
}

static void tell(ag_store *st, int what, uint64_t seq) {
    pthread_mutex_lock(&st->mu);
    if (st->n_done == st->cap_done) {
        st->cap_done = st->cap_done ? st->cap_done * 2 : 16;
        st->done = realloc(st->done, sizeof(done_t) * (size_t)st->cap_done);
    }
    st->done[st->n_done++] = (done_t){what, seq};
    pthread_mutex_unlock(&st->mu);
}

static void forget_file(ag_store *st, uint64_t seq) {
    for (int i = 0; i < st->n_files; i++)
        if (st->files[i].seq == seq) {
            st->bytes -= st->files[i].size;
            memmove(st->files + i, st->files + i + 1, sizeof(file_t) * (size_t)(st->n_files - i - 1));
            st->n_files--;
            return;
        }
}

static void add_file(ag_store *st, uint64_t seq, size_t size) {
    if (st->n_files == st->cap_files) {
        st->cap_files = st->cap_files ? st->cap_files * 2 : 64;
        st->files = realloc(st->files, sizeof(file_t) * (size_t)st->cap_files);
    }
    st->files[st->n_files++] = (file_t){seq, size};
    st->bytes += size;
}

static int write_all(FILE *f, const void *p, size_t n) { return n == 0 || fwrite(p, 1, n, f) == n ? 0 : -1; }

static size_t file_size(int n, int n_ck, size_t data_size, const uint64_t *ck_sizes) {
    size_t b = sizeof(head_t) + sizeof(int32_t) * (size_t)n + (sizeof(int32_t) + sizeof(uint64_t)) * (size_t)n_ck + data_size;
    for (int c = 0; c < n_ck; c++) b += ck_sizes[c];
    return b;
}

static void do_write(ag_store *st, job_t *j) {
    char tmp[4200], fin[4200];
    path_of(st, j->seq, tmp, sizeof(tmp), 1);
    path_of(st, j->seq, fin, sizeof(fin), 0);
    const size_t size = file_size(j->n, j->n_ck, j->data_size, j->ck_sizes);
    if (st->limit > 0 && size > st->limit) return;
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    head_t h = {MAGIC, (uint32_t)j->n, (uint32_t)j->n_ck, 0, j->seq, j->data_size, st->state_size};
    int32_t pos[AG_STORE_MAX_CK];
    for (int c = 0; c < j->n_ck; c++) pos[c] = j->ck_pos[c];
    int bad = write_all(f, &h, sizeof(h)) || write_all(f, j->tokens, sizeof(int32_t) * (size_t)j->n) ||
              write_all(f, pos, sizeof(int32_t) * (size_t)j->n_ck) || write_all(f, j->ck_sizes, sizeof(uint64_t) * (size_t)j->n_ck) ||
              write_all(f, j->data, j->data_size);
    for (int c = 0; c < j->n_ck && !bad; c++) bad = write_all(f, j->ck_states[c], j->ck_sizes[c]);
    if (fclose(f) != 0) bad = 1;
    if (bad || rename(tmp, fin) != 0) {
        unlink(tmp);
        return;
    }
    add_file(st, j->seq, size);
    tell(st, 1, j->seq);
    while (st->limit > 0 && st->bytes > st->limit && st->n_files > 1) {
        const uint64_t old = st->files[0].seq;
        char p[4200];
        path_of(st, old, p, sizeof(p), 0);
        unlink(p);
        forget_file(st, old);
        tell(st, 2, old);
    }
}

static void *writer(void *arg) {
    ag_store *st = arg;
    for (;;) {
        pthread_mutex_lock(&st->mu);
        while (!st->head && !st->stop) pthread_cond_wait(&st->cv, &st->mu);
        job_t *j = st->head;
        if (!j) {
            pthread_mutex_unlock(&st->mu);
            return NULL;
        }
        st->head = j->next;
        if (!st->head) st->tail = NULL;
        pthread_mutex_unlock(&st->mu);
        if (j->kind == 1) {
            do_write(st, j);
            j->release(j->ctx);
        } else {
            char p[4200];
            path_of(st, j->seq, p, sizeof(p), 0);
            unlink(p);
            forget_file(st, j->seq);
        }
        free(j);
    }
}

static void push(ag_store *st, job_t *j) {
    pthread_mutex_lock(&st->mu);
    if (st->tail) st->tail->next = j; else st->head = j;
    st->tail = j;
    pthread_cond_signal(&st->cv);
    pthread_mutex_unlock(&st->mu);
}

static int by_seq(const void *a, const void *b) {
    const uint64_t x = ((const ag_store_entry *)a)->seq, y = ((const ag_store_entry *)b)->seq;
    return x < y ? -1 : x > y;
}

static int mkdirs(const char *dir) {
    char p[4096];
    snprintf(p, sizeof(p), "%s", dir);
    for (char *c = p + 1; *c; c++)
        if (*c == '/') {
            *c = '\0';
            if (mkdir(p, 0700) != 0 && errno != EEXIST) return -1;
            *c = '/';
        }
    return mkdir(p, 0700) != 0 && errno != EEXIST ? -1 : 0;
}

ag_store *ag_store_open(const char *dir, size_t limit, size_t state_size, ag_store_entry **found, int *n_found) {
    *found = NULL;
    *n_found = 0;
    if (!dir || !*dir || strlen(dir) >= 4000 || mkdirs(dir) != 0) return NULL;
    ag_store *st = calloc(1, sizeof(*st));
    snprintf(st->dir, sizeof(st->dir), "%s", dir);
    st->limit = limit;
    st->state_size = state_size;
    DIR *d = opendir(dir);
    if (!d) { free(st); return NULL; }
    int cap = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        char p[4200];
        snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
        if (strncmp(e->d_name, ".tmp-", 5) == 0) { unlink(p); continue; }
        if (e->d_name[0] != 'e' || !strstr(e->d_name, ".agc")) continue;
        FILE *f = fopen(p, "rb");
        if (!f) continue;
        head_t h;
        struct stat sb;
        int ok = fread(&h, sizeof(h), 1, f) == 1 && h.magic == MAGIC && h.state_size == state_size && h.n_ck <= AG_STORE_MAX_CK &&
                 h.n > 0 && fstat(fileno(f), &sb) == 0;
        ag_store_entry en = {0};
        if (ok) {
            en.seq = h.seq;
            en.n = (int)h.n;
            en.n_ck = (int)h.n_ck;
            en.data_size = h.data_size;
            en.tokens = malloc(4 * (size_t)h.n);
            int32_t pos[AG_STORE_MAX_CK];
            uint64_t sizes[AG_STORE_MAX_CK];
            ok = en.tokens && fread(en.tokens, 4, h.n, f) == h.n && fread(pos, 4, h.n_ck, f) == h.n_ck &&
                 fread(sizes, sizeof(uint64_t), h.n_ck, f) == h.n_ck;
            for (int c = 0; ok && c < en.n_ck; c++) {
                en.ck_pos[c] = pos[c];
                en.ck_size[c] = (size_t)sizes[c];
                ok = sizes[c] <= state_size;
            }
            ok = ok && (size_t)sb.st_size == file_size(en.n, en.n_ck, en.data_size, sizes);
        }
        fclose(f);
        if (!ok) { free(en.tokens); unlink(p); continue; }
        if (*n_found == cap) {
            cap = cap ? cap * 2 : 16;
            *found = realloc(*found, sizeof(ag_store_entry) * (size_t)cap);
        }
        (*found)[(*n_found)++] = en;
    }
    closedir(d);
    if (*n_found > 1) qsort(*found, (size_t)*n_found, sizeof(ag_store_entry), by_seq);
    for (int i = 0; i < *n_found; i++) {
        const ag_store_entry *en = &(*found)[i];
        uint64_t sizes[AG_STORE_MAX_CK];
        for (int c = 0; c < en->n_ck; c++) sizes[c] = en->ck_size[c];
        add_file(st, en->seq, file_size(en->n, en->n_ck, en->data_size, sizes));
    }
    pthread_mutex_init(&st->mu, NULL);
    pthread_cond_init(&st->cv, NULL);
    if (pthread_create(&st->th, NULL, writer, st) != 0) {
        for (int i = 0; i < *n_found; i++) free((*found)[i].tokens);
        free(*found);
        *found = NULL;
        *n_found = 0;
        free(st->files);
        free(st);
        return NULL;
    }
    return st;
}

void ag_store_write(ag_store *st, uint64_t seq, const int32_t *tokens, int n, const int *ck_pos, void *const *ck_states,
                    const size_t *ck_sizes, int n_ck, const void *data, size_t data_size, void (*release)(void *ctx), void *ctx) {
    job_t *j = calloc(1, sizeof(*j));
    if (!j) { release(ctx); return; }
    j->kind = 1;
    j->seq = seq;
    j->tokens = tokens;
    j->n = n;
    j->n_ck = n_ck < AG_STORE_MAX_CK ? n_ck : AG_STORE_MAX_CK;
    for (int c = 0; c < j->n_ck; c++) { j->ck_pos[c] = ck_pos[c]; j->ck_states[c] = ck_states[c]; j->ck_sizes[c] = ck_sizes[c]; }
    j->data = data;
    j->data_size = data_size;
    j->release = release;
    j->ctx = ctx;
    push(st, j);
}

void ag_store_delete(ag_store *st, uint64_t seq) {
    job_t *j = calloc(1, sizeof(*j));
    if (!j) return;
    j->kind = 2;
    j->seq = seq;
    push(st, j);
}

int ag_store_read(ag_store *st, uint64_t seq, void *data, size_t data_size, void *const *ck_states, const size_t *ck_sizes, int n_ck) {
    char p[4200];
    path_of(st, seq, p, sizeof(p), 0);
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    head_t h;
    int ok = fread(&h, sizeof(h), 1, f) == 1 && h.magic == MAGIC && h.data_size == data_size && (int)h.n_ck == n_ck &&
             h.state_size == st->state_size;
    uint64_t sizes[AG_STORE_MAX_CK];
    ok = ok && n_ck <= AG_STORE_MAX_CK && fseek(f, (long)(4 * (size_t)h.n + 4 * (size_t)h.n_ck), SEEK_CUR) == 0 &&
         fread(sizes, sizeof(uint64_t), (size_t)n_ck, f) == (size_t)n_ck;
    for (int c = 0; ok && c < n_ck; c++) ok = sizes[c] == ck_sizes[c];
    ok = ok && fread(data, 1, data_size, f) == data_size;
    for (int c = 0; ok && c < n_ck; c++) ok = fread(ck_states[c], 1, ck_sizes[c], f) == ck_sizes[c];
    fclose(f);
    return ok ? 0 : -1;
}

int ag_store_poll(ag_store *st, uint64_t *seq) {
    pthread_mutex_lock(&st->mu);
    int what = 0;
    if (st->n_done > 0) {
        what = st->done[0].what;
        *seq = st->done[0].seq;
        memmove(st->done, st->done + 1, sizeof(done_t) * (size_t)(st->n_done - 1));
        st->n_done--;
    }
    pthread_mutex_unlock(&st->mu);
    return what;
}

void ag_store_close(ag_store *st) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    st->stop = 1;
    pthread_cond_signal(&st->cv);
    pthread_mutex_unlock(&st->mu);
    pthread_join(st->th, NULL);
    pthread_mutex_destroy(&st->mu);
    pthread_cond_destroy(&st->cv);
    free(st->files);
    free(st->done);
    free(st);
}
