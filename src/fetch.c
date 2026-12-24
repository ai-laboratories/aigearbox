#define _GNU_SOURCE
#include "fetch.h"

#include <curl/curl.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sha256.h"

#define AGENT "aigearbox/1"

static pthread_once_t once = PTHREAD_ONCE_INIT;
static void init_curl(void) { curl_global_init(CURL_GLOBAL_DEFAULT); }

static struct curl_slist *header_list(const char *const *headers) {
    struct curl_slist *l = NULL;
    for (size_t i = 0; headers && headers[i]; i++) l = curl_slist_append(l, headers[i]);
    return l;
}

static void common(CURL *c, const char *url, struct curl_slist *h) {
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, AGENT);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 120L);
    if (h) curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
}

typedef struct {
    char *s;
    size_t n, cap;
} mem_t;

static size_t to_mem(char *p, size_t sz, size_t nm, void *ud) {
    mem_t *m = ud;
    const size_t k = sz * nm;
    if (m->n + k + 1 > m->cap) {
        size_t c = m->cap ? m->cap : 65536;
        while (c < m->n + k + 1) c *= 2;
        m->s = realloc(m->s, c);
        m->cap = c;
    }
    memcpy(m->s + m->n, p, k);
    m->n += k;
    m->s[m->n] = 0;
    return k;
}

int ag_fetch_text(const char *url, const char *const *headers, char **body, size_t *len, long *status, char *why, size_t why_len) {
    pthread_once(&once, init_curl);
    CURL *c = curl_easy_init();
    struct curl_slist *h = header_list(headers);
    mem_t m = {0};
    common(c, url, h);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_mem);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &m);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 300L);
    const CURLcode rc = curl_easy_perform(c);
    *status = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, status);
    curl_easy_cleanup(c);
    curl_slist_free_all(h);
    if (rc != CURLE_OK) {
        snprintf(why, why_len, "%s could not be fetched: %s", url, curl_easy_strerror(rc));
        free(m.s);
        return -1;
    }
    if (!m.s) m.s = calloc(1, 1);
    *body = m.s;
    if (len) *len = m.n;
    return 0;
}

typedef struct {
    mem_t m;
    size_t cap_len;
} part_t;

static size_t to_part(char *p, size_t sz, size_t nm, void *ud) {
    part_t *t = ud;
    size_t k = sz * nm;
    if (t->m.n >= t->cap_len) return 0;
    const size_t keep = k < t->cap_len - t->m.n ? k : t->cap_len - t->m.n;
    to_mem(p, 1, keep, &t->m);
    return keep < k ? 0 : k;
}

int ag_fetch_range(const char *url, const char *const *headers, long long from, size_t len, char **body, size_t *got, long *status,
                   char *why, size_t why_len) {
    pthread_once(&once, init_curl);
    CURL *c = curl_easy_init();
    struct curl_slist *h = header_list(headers);
    part_t t = {{0}, len};
    char range[64];
    snprintf(range, sizeof(range), "%lld-%lld", from, from + (long long)len - 1);
    common(c, url, h);
    curl_easy_setopt(c, CURLOPT_RANGE, range);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_part);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &t);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 300L);
    const CURLcode rc = curl_easy_perform(c);
    *status = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, status);
    curl_easy_cleanup(c);
    curl_slist_free_all(h);
    if (rc != CURLE_OK && !(rc == CURLE_WRITE_ERROR && t.m.n == len)) {
        snprintf(why, why_len, "%s could not be read: %s", url, curl_easy_strerror(rc));
        free(t.m.s);
        return -1;
    }
    if (*status == 200 && from > 0) {
        snprintf(why, why_len, "%s gave the whole file, not the part asked", url);
        free(t.m.s);
        return -1;
    }
    if (!t.m.s) t.m.s = calloc(1, 1);
    *body = t.m.s;
    *got = t.m.n;
    return 0;
}

typedef struct {
    FILE *f;
    ag_sha256 sha;
    long long done, base, total;
    ag_fetch_progress cb;
    void *ud;
    int stopped, write_failed;
    long status;
    CURL *c;
} file_t;

static size_t to_file(char *p, size_t sz, size_t nm, void *ud) {
    file_t *t = ud;
    const size_t k = sz * nm;
    if (!t->status) curl_easy_getinfo(t->c, CURLINFO_RESPONSE_CODE, &t->status);
    if (t->status >= 300) return k;
    if (fwrite(p, 1, k, t->f) != k) { t->write_failed = 1; return 0; }
    ag_sha256_add(&t->sha, p, k);
    t->done += (long long)k;
    return k;
}

static int on_progress(void *ud, curl_off_t dltotal, curl_off_t dlnow, curl_off_t ultotal, curl_off_t ulnow) {
    (void)dlnow, (void)ultotal, (void)ulnow;
    file_t *t = ud;
    if (dltotal > 0 && t->status < 300) t->total = t->base + (long long)dltotal;
    if (t->cb && t->cb(t->done, t->total, t->ud)) { t->stopped = 1; return 1; }
    return 0;
}

static int mkdirs_for(const char *path) {
    char d[4096];
    snprintf(d, sizeof(d), "%s", path);
    for (char *p = d + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(d, 0755) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    return 0;
}

#define FETCH_DROPS 6
static int fetch_dropped(CURLcode rc) {
    return rc == CURLE_HTTP2_STREAM || rc == CURLE_HTTP2 || rc == CURLE_PARTIAL_FILE || rc == CURLE_RECV_ERROR || rc == CURLE_SEND_ERROR ||
           rc == CURLE_OPERATION_TIMEDOUT || rc == CURLE_GOT_NOTHING || rc == CURLE_COULDNT_CONNECT || rc == CURLE_SSL_CONNECT_ERROR;
}

int ag_fetch_file(const char *url, const char *dest, const char *sha256, const char *const *headers, ag_fetch_progress cb, void *ud,
                  char *why, size_t why_len) {
    pthread_once(&once, init_curl);
    const int check = sha256 && *sha256;
    struct stat sb;
    if (stat(dest, &sb) == 0) {
        char got[65];
        if (!check) return 0;
        if (ag_sha256_file(dest, got) == 0 && !strcasecmp(got, sha256)) return 0;
        unlink(dest);
    }
    if (mkdirs_for(dest) != 0) { snprintf(why, why_len, "the folder for %s could not be made: %s", dest, strerror(errno)); return -1; }
    char part[4200];
    snprintf(part, sizeof(part), "%s.partial", dest);
    int refused = 0, dropped = 0;
    for (;;) {
        if (refused >= 2) break;
        file_t t = {.cb = cb, .ud = ud};
        ag_sha256_init(&t.sha);
        FILE *old = fopen(part, "rb");
        if (old) {
            unsigned char *b = malloc(8u << 20);
            size_t k;
            while ((k = fread(b, 1, 8u << 20, old)) > 0) ag_sha256_add(&t.sha, b, k), t.base += (long long)k;
            free(b);
            fclose(old);
        }
        t.done = t.base;
        t.f = fopen(part, t.base ? "ab" : "wb");
        if (!t.f) { snprintf(why, why_len, "%s could not be written: %s", part, strerror(errno)); return -1; }
        CURL *c = curl_easy_init();
        t.c = c;
        struct curl_slist *h = header_list(headers);
        common(c, url, h);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_file);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &t);
        curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, on_progress);
        curl_easy_setopt(c, CURLOPT_XFERINFODATA, &t);
        if (t.base) curl_easy_setopt(c, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)t.base);
        const CURLcode rc = curl_easy_perform(c);
        long status = 0;
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &status);
        curl_easy_cleanup(c);
        curl_slist_free_all(h);
        const int closed_bad = fclose(t.f) != 0;
        if (t.stopped) { unlink(part); snprintf(why, why_len, "cancelled"); return -1; }
        if (t.base && (status == 200 || status == 416 || rc == CURLE_RANGE_ERROR)) {
            if (status == 416 && check) {
                char got[65];
                if (ag_sha256_file(part, got) == 0 && !strcasecmp(got, sha256)) { rename(part, dest); return 0; }
            }
            unlink(part);
            refused++;
            continue;
        }
        if (rc != CURLE_OK && !t.write_failed && !closed_bad && dropped < FETCH_DROPS && fetch_dropped(rc)) {
            dropped++;
            sleep((unsigned)(2 * dropped));
            continue;
        }
        if (rc != CURLE_OK || t.write_failed || closed_bad) {
            snprintf(why, why_len, "%s could not be fetched: %s", url, t.write_failed || closed_bad ? "the disk would not take it" : curl_easy_strerror(rc));
            return -1;
        }
        if (status >= 300) {
            unlink(part);
            snprintf(why, why_len, "%s could not be fetched: HTTP %ld", url, status);
            return -1;
        }
        if (check) {
            char got[65];
            ag_sha256_hex(&t.sha, got);
            if (strcasecmp(got, sha256)) {
                unlink(part);
                snprintf(why, why_len, "%s is not the file asked: its SHA256 is %s, %s was expected", dest, got, sha256);
                return -1;
            }
        }
        if (rename(part, dest) != 0) { snprintf(why, why_len, "%s could not be named: %s", dest, strerror(errno)); return -1; }
        return 0;
    }
    snprintf(why, why_len, "%s could not be fetched: its part was refused twice", url);
    return -1;
}
