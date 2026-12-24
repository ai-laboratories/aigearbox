#define _GNU_SOURCE
#include <ctype.h>
#include <curl/curl.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "client.h"
#include "fetch.h"
#include "jinja.h"

typedef struct { char *s; size_t n, cap; } buf_t;

static void b_add(buf_t *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2;
        b->s = realloc(b->s, b->cap);
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}

typedef int (*line_cb)(jarena *a, const jv *line, void *ud);

typedef struct { buf_t body, pend; line_cb cb; void *ud; int stopped; } sink_t;

static volatile sig_atomic_t g_interrupted = 0;
static void on_int(int s) { (void)s; g_interrupted = 1; }

static long long clock_gettime_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static int one_line(sink_t *k, const char *s, size_t n) {
    while (n && s[n - 1] == '\r') n--;
    if (n >= 5 && !memcmp(s, "data:", 5)) {
        s += 5, n -= 5;
        if (n && *s == ' ') s++, n--;
    }
    if (!n || *s != '{') return 0;
    jarena *a = jarena_new();
    char why[128];
    const jv *v = jv_from_json(a, s, n, why, sizeof(why));
    const int stop = v ? k->cb(a, v, k->ud) : 0;
    jarena_free(a);
    return stop;
}

static size_t on_data(char *p, size_t sz, size_t nm, void *ud) {
    sink_t *k = ud;
    const size_t n = sz * nm;
    if (!k->cb) { b_add(&k->body, p, n); return n; }
    b_add(&k->pend, p, n);
    size_t at = 0;
    for (size_t i = 0; i < k->pend.n; i++) {
        if (k->pend.s[i] != '\n') continue;
        if (i > at && one_line(k, k->pend.s + at, i - at)) { k->stopped = 1; return 0; }
        at = i + 1;
    }
    memmove(k->pend.s, k->pend.s + at, k->pend.n - at);
    k->pend.n -= at;
    if (g_interrupted) { k->stopped = 1; return 0; }
    return n;
}

static const char *host(void) {
    const char *h = getenv("AIGEARBOX_HOST");
    return h && *h ? h : "http://127.0.0.1:3067";
}

static long ask(const char *method, const char *path, const char *body, line_cb cb, void *ud, buf_t *out) {
    CURL *c = curl_easy_init();
    char url[1200];
    snprintf(url, sizeof(url), "%s%s", host(), path);
    sink_t k = {0};
    k.cb = cb;
    k.ud = ud;
    struct curl_slist *h = curl_slist_append(NULL, "Content-Type: application/json");
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_CUSTOMREQUEST, method);
    if (body) curl_easy_setopt(c, CURLOPT_POSTFIELDS, body);
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_data);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &k);
    const CURLcode rc = curl_easy_perform(c);
    long st = -1;
    if (rc == CURLE_OK || (rc == CURLE_WRITE_ERROR && k.stopped)) curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
    if (cb && st > 0 && !k.stopped && k.pend.n) one_line(&k, k.pend.s, k.pend.n);
    curl_slist_free_all(h);
    curl_easy_cleanup(c);
    free(k.pend.s);
    if (st < 0) fprintf(stderr, "Error: no AIGearbox server answers at %s (start one with: aigearbox serve, or set AIGEARBOX_HOST)\n", host());
    if (out) *out = k.body;
    else free(k.body.s);
    return st;
}

static const char *error_of(const jv *v, char *out, size_t n) {
    const jv *e = v && v->t == J_MAP ? jv_get(v, "error") : NULL;
    const jv *m = e && e->t == J_MAP ? jv_get(e, "message") : NULL;
    if (!m || m->t != J_STR) return NULL;
    snprintf(out, n, "%.*s", (int)m->u.s.n, m->u.s.s);
    return out;
}

static void model_path(char *out, size_t n, const char *door, const char *name) {
    size_t k = (size_t)snprintf(out, n, "%s", door);
    for (const unsigned char *p = (const unsigned char *)name; *p && k + 4 < n; p++) {
        if (isalnum(*p) || strchr("-._~", *p)) out[k++] = (char)*p;
        else k += (size_t)snprintf(out + k, n - k, "%%%02X", *p);
    }
    out[k < n ? k : n - 1] = 0;
}

static int ask_json(jarena *a, const char *method, const char *path, const char *body, jv **v) {
    buf_t out = {0};
    const long st = ask(method, path, body, NULL, NULL, &out);
    if (st < 0) return 1;
    char why[2048];
    *v = out.n ? jv_from_json(a, out.s, out.n, why, sizeof(why)) : jv_map(a);
    const char *err = error_of(*v, why, sizeof(why));
    if (st >= 300 || err) {
        fprintf(stderr, "Error: %s\n", err ? err : out.n ? out.s : "the server refused it");
        free(out.s);
        return 1;
    }
    free(out.s);
    return 0;
}

static char *dump(jarena *a, const jv *v) {
    size_t n = 0;
    return jv_dump(a, v, &n);
}

static jv *str_v(jarena *a, const char *s) { return jv_str(a, s, strlen(s)); }

static const char *s_of(const jv *v, const char *key) {
    const jv *x = v && v->t == J_MAP ? jv_get(v, key) : NULL;
    return x && x->t == J_STR ? x->u.s.s : "";
}

static double n_of(const jv *v, const char *key) {
    const jv *x = v && v->t == J_MAP ? jv_get(v, key) : NULL;
    return !x ? 0 : x->t == J_INT ? (double)x->u.i : x->t == J_FLOAT ? x->u.f : 0;
}

static void human_bytes(double b, char *out, size_t n) {
    static const char *units[] = {"TB", "GB", "MB", "KB"};
    static const double sizes[] = {1e12, 1e9, 1e6, 1e3};
    for (int i = 0; i < 4; i++) {
        if (b < sizes[i]) continue;
        const double v = b / sizes[i];
        if (v >= 10 || v == (double)(long long)v) snprintf(out, n, "%lld %s", (long long)v, units[i]);
        else snprintf(out, n, "%.1f %s", v, units[i]);
        return;
    }
    snprintf(out, n, "%lld B", (long long)b);
}

static void ago(const char *rfc3339, char *out, size_t n) {
    struct tm tm = {0};
    if (!strptime(rfc3339, "%Y-%m-%dT%H:%M:%S", &tm)) { snprintf(out, n, "?"); return; }
    const double s = difftime(time(NULL), timegm(&tm));
    static const struct { double secs; const char *one, *many; } u[] = {
        {31536000, "a year", "years"}, {2592000, "a month", "months"}, {604800, "a week", "weeks"}, {86400, "a day", "days"},
        {3600, "an hour", "hours"}, {60, "a minute", "minutes"}};
    for (int i = 0; i < 6; i++) {
        const long long k = (long long)(s / u[i].secs);
        if (k < 1) continue;
        if (k == 1) snprintf(out, n, "About %s ago", u[i].one);
        else snprintf(out, n, "%lld %s ago", k, u[i].many);
        return;
    }
    snprintf(out, n, s < 1 ? "Less than a second ago" : "%lld seconds ago", (long long)s);
}

static void table(const char *rows[][6], int n_rows, int n_cols) {
    size_t w[6] = {0};
    for (int r = 0; r < n_rows; r++)
        for (int c = 0; c < n_cols; c++)
            if (strlen(rows[r][c]) > w[c]) w[c] = strlen(rows[r][c]);
    for (int r = 0; r < n_rows; r++) {
        for (int c = 0; c < n_cols; c++) {
            if (c + 1 < n_cols) printf("%-*s   ", (int)w[c], rows[r][c]);
            else printf("%s", rows[r][c]);
        }
        printf("\n");
    }
}

static int cmd_list(void) {
    jarena *a = jarena_new();
    jv *v;
    if (ask_json(a, "GET", "/v1/models", NULL, &v)) { jarena_free(a); return 1; }
    const jv *ms = jv_get(v, "data");
    const int n = ms && ms->t == J_LIST ? (int)ms->u.l.n : 0;
    const char *(*rows)[6] = calloc((size_t)n + 1, sizeof(*rows));
    char (*cells)[3][64] = calloc((size_t)n + 1, sizeof(*cells));
    rows[0][0] = "NAME", rows[0][1] = "ID", rows[0][2] = "SIZE", rows[0][3] = "MODIFIED";
    for (int i = 0; i < n; i++) {
        const jv *m = ms->u.l.a[i];
        snprintf(cells[i][0], 64, "%.12s", s_of(m, "digest"));
        human_bytes(n_of(m, "size"), cells[i][1], 64);
        ago(s_of(m, "modified_at"), cells[i][2], 64);
        rows[i + 1][0] = s_of(m, "id"), rows[i + 1][1] = cells[i][0], rows[i + 1][2] = cells[i][1], rows[i + 1][3] = cells[i][2];
    }
    table(rows, n + 1, 4);
    free(rows);
    free(cells);
    jarena_free(a);
    return 0;
}

static int cmd_ps(void) {
    jarena *a = jarena_new();
    jv *v;
    if (ask_json(a, "GET", "/v1/models", NULL, &v)) { jarena_free(a); return 1; }
    const jv *ms = jv_get(v, "data");
    const int n = ms && ms->t == J_LIST ? (int)ms->u.l.n : 0;
    const char *(*rows)[6] = calloc((size_t)n + 1, sizeof(*rows));
    char (*cells)[4][64] = calloc((size_t)n + 1, sizeof(*cells));
    rows[0][0] = "NAME", rows[0][1] = "ID", rows[0][2] = "SIZE", rows[0][3] = "PLACED", rows[0][4] = "CONTEXT", rows[0][5] = "UNTIL";
    int k = 0;
    for (int i = 0; i < n; i++) {
        const jv *m = ms->u.l.a[i], *l = jv_get(m, "loaded");
        if (!l || l->t != J_MAP) continue;
        const double size = n_of(l, "size"), card = n_of(l, "card_bytes");
        snprintf(cells[k][0], 64, "%.12s", s_of(m, "digest"));
        human_bytes(size, cells[k][1], 64);
        if (size <= 0 || card >= size) snprintf(cells[k][2], 64, "100%% card");
        else snprintf(cells[k][2], 64, "%.0f%%/%.0f%% memory/card", 100.0 * (size - card) / size, 100.0 * card / size);
        snprintf(cells[k][3], 64, "%lld", (long long)n_of(l, "window"));
        rows[k + 1][0] = s_of(m, "id"), rows[k + 1][1] = cells[k][0], rows[k + 1][2] = cells[k][1], rows[k + 1][3] = cells[k][2];
        rows[k + 1][4] = cells[k][3], rows[k + 1][5] = "until stopped";
        k++;
    }
    table(rows, k + 1, 6);
    free(rows);
    free(cells);
    jarena_free(a);
    return 0;
}

typedef struct { char status[256]; int tty, failed; } pull_state;

static int pull_line_cb(jarena *a, const jv *v, void *ud) {
    (void)a;
    pull_state *p = ud;
    char err[1024];
    if (error_of(v, err, sizeof(err))) {
        if (p->tty) printf("\n");
        fprintf(stderr, "Error: %s\n", err);
        p->failed = 1;
        return 1;
    }
    const char *st = s_of(v, "status");
    const double total = n_of(v, "total"), done = n_of(v, "completed");
    const int same = !strcmp(st, p->status);
    if (total > 0 && p->tty) {
        char d[32], t[32];
        human_bytes(done, d, sizeof(d));
        human_bytes(total, t, sizeof(t));
        printf("\r%s %3.0f%% %s/%s   ", st, 100.0 * done / total, d, t);
        fflush(stdout);
    } else if (!same) {
        if (p->tty && p->status[0]) printf("\n");
        printf("%s%s", st, p->tty ? "" : "\n");
        fflush(stdout);
    }
    snprintf(p->status, sizeof(p->status), "%s", st);
    return 0;
}

static int quant_of(const char *file, char *out, size_t n) {
    const char *base = strrchr(file, '/');
    base = base ? base + 1 : file;
    char stem[512];
    snprintf(stem, sizeof(stem), "%s", base);
    char *dot = strstr(stem, ".gguf");
    if (dot) *dot = 0;
    char *part = strstr(stem, "-of-");
    if (part) {
        while (part > stem && part[-1] != '-') part--;
        if (part > stem) part[-1] = 0;
    }
    for (char *p = stem; *p; p++) {
        if (p != stem && p[-1] != '-' && p[-1] != '.' && p[-1] != '_') continue;
        const int ud = !strncasecmp(p, "UD-", 3);
        const char *q = ud ? p + 3 : p;
        if ((toupper((unsigned char)q[0]) == 'Q' && isdigit((unsigned char)q[1])) ||
            (toupper((unsigned char)q[0]) == 'I' && toupper((unsigned char)q[1]) == 'Q' && isdigit((unsigned char)q[2])) ||
            !strncasecmp(q, "F16", 3) || !strncasecmp(q, "BF16", 4) || !strncasecmp(q, "F32", 3) || !strncasecmp(q, "MXFP4", 5)) {
            const size_t l = strlen(p) < n - 1 ? strlen(p) : n - 1;
            memcpy(out, p, l);
            out[l] = 0;
            return 1;
        }
    }
    return 0;
}

static int hf_files(const char *repo) {
    char url[1024], why[512];
    snprintf(url, sizeof(url), "https://huggingface.co/api/models/%s/tree/main?recursive=true", repo);
    char auth[600];
    const char *tok = getenv("HF_TOKEN");
    const char *hdr[2] = {NULL, NULL};
    if (tok && *tok) snprintf(auth, sizeof(auth), "Authorization: Bearer %s", tok), hdr[0] = auth;
    char *body = NULL;
    size_t len = 0;
    long st = 0;
    if (ag_fetch_text(url, hdr, &body, &len, &st, why, sizeof(why)) != 0) { fprintf(stderr, "Error: Hugging Face did not answer: %s\n", why); return 1; }
    if (st == 401 || st == 404) {
        fprintf(stderr, "Error: Hugging Face has no repo %s%s\n", repo, st == 401 ? " open to this machine (a gated one needs HF_TOKEN)" : "");
        free(body);
        return 1;
    }
    jarena *a = jarena_new();
    const jv *v = jv_from_json(a, body, len, why, sizeof(why));
    free(body);
    struct { char quant[128]; double size; int parts; } q[256];
    int nq = 0;
    for (size_t i = 0; v && v->t == J_LIST && i < v->u.l.n; i++) {
        const char *path = s_of(v->u.l.a[i], "path");
        const size_t pl = strlen(path);
        if (pl < 5 || strcmp(path + pl - 5, ".gguf") || strcasestr(path, "mmproj")) continue;
        char qu[128];
        if (!quant_of(path, qu, sizeof(qu))) continue;
        int k = 0;
        while (k < nq && strcasecmp(q[k].quant, qu)) k++;
        if (k == nq) {
            if (nq == 256) continue;
            snprintf(q[nq].quant, sizeof(q[nq].quant), "%s", qu);
            q[nq].size = 0, q[nq].parts = 0;
            nq++;
        }
        q[k].size += n_of(v->u.l.a[i], "size");
        q[k].parts++;
    }
    if (!nq) { fprintf(stderr, "Error: %s has no GGUF model files\n", repo); jarena_free(a); return 1; }
    printf("from Hugging Face, %s has these (pull one by its quantization):\n", repo);
    for (int i = 0; i < nq; i++) {
        char sz[32];
        human_bytes(q[i].size, sz, sizeof(sz));
        printf("  aigearbox pull hf %s:%-14s %8s%s\n", repo, q[i].quant, sz, q[i].parts > 1 ? "  (in parts)" : "");
    }
    jarena_free(a);
    return 0;
}

static int pull_usage(void) {
    fprintf(stderr, "pull says where from, then what:\n"
                    "  aigearbox pull ollama <name[:tag]>                                  from Ollama's registry (qwen3.5:9b)\n"
                    "  aigearbox pull hf <user>/<repo>[:<quant> | /<file.gguf>]            from Hugging Face (a repo alone lists its files)\n"
                    "  aigearbox pull hf <user>/<repo>/<file.bin>                          one model file whole (Whisper's: ggerganov/whisper.cpp)\n");
    return 2;
}

static int cmd_pull(int argc, char **argv) {
    if (argc < 4) return pull_usage();
    const char *src = argv[2], *what = argv[3];
    char name[1024];
    if (!strcmp(src, "ollama")) {
        if (!strncmp(what, "hf.co/", 6) || !strncmp(what, "huggingface.co/", 15)) {
            fprintf(stderr, "Error: %s is Hugging Face's: aigearbox pull hf <user>/<repo>[:<quant>]\n", what);
            return 2;
        }
        snprintf(name, sizeof(name), "%s", what);
        printf("from Ollama's registry: %s\n", name);
    } else if (!strcmp(src, "hf") || !strcmp(src, "huggingface")) {
        if (!strncmp(what, "hf.co/", 6)) what += 6;
        const char *slash = strchr(what, '/');
        if (!slash || slash == what || !slash[1]) return pull_usage();
        const char *file = strchr(slash + 1, '/'), *colon = strchr(slash + 1, ':');
        char repo[512], qu[128] = "";
        const char *ext = file ? strrchr(file + 1, '.') : NULL;
        if (file && ext && (!strcmp(ext, ".bin") || !strcmp(ext, ".safetensors") || !strcmp(ext, ".onnx"))) {
            snprintf(repo, sizeof(repo), "%.*s", (int)(file - what), what);
            snprintf(qu, sizeof(qu), "%s", file + 1);
        } else if (file) {
            snprintf(repo, sizeof(repo), "%.*s", (int)(file - what), what);
            if (!quant_of(file + 1, qu, sizeof(qu))) {
                fprintf(stderr, "Error: %s names no quantization Hugging Face can serve it by; aigearbox pull hf %s lists them\n", file + 1, repo);
                return 1;
            }
        } else if (colon) {
            snprintf(repo, sizeof(repo), "%.*s", (int)(colon - what), what);
            snprintf(qu, sizeof(qu), "%s", colon + 1);
        } else {
            return hf_files(what);
        }
        snprintf(name, sizeof(name), "hf.co/%s:%s", repo, qu);
        printf("from Hugging Face: %s, its %s\n", repo, qu);
    } else {
        fprintf(stderr, "Error: no source called %s; AIGearbox pulls from Ollama's registry and Hugging Face\n", src);
        return pull_usage();
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, name));
    jv_set(a, r, "stream", jv_bool(1));
    pull_state p = {"", isatty(1), 0};
    const long st = ask("POST", "/aigearbox/pull", dump(a, r), pull_line_cb, &p, NULL);
    if (p.tty && p.status[0] && !p.failed) printf("\n");
    jarena_free(a);
    if (st < 0 || p.failed) return 1;
    if (strcmp(p.status, "success")) { fprintf(stderr, "Error: the pull ended before it was whole\n"); return 1; }
    return 0;
}

static int load_flag(jarena *a, jv *r, const char *k, const char *v, int *any) {
    static const struct { const char *flag, *key; int num; } f[] = {
        {"--ctx", "context_size", 1}, {"--slots", "slots", 1}, {"--placement", "placement", 0}, {"--card", "card", 1},
        {"--card-sms", "card_sms", 1}, {"--cpu-cores", "cpu_cores", 0}, {"--threads", "threads", 1}, {"--shard", "shard", 0}};
    if (!strcmp(k, "--cards")) {
        if (!v) return -1;
        jv *l = jv_list(a);
        char *dup = strdup(v), *save = NULL;
        for (char *t = strtok_r(dup, ",", &save); t; t = strtok_r(NULL, ",", &save)) jv_push(a, l, jv_int(a, atoll(t)));
        free(dup);
        jv_set(a, r, "cards", l);
        *any = 1;
        return 0;
    }
    for (size_t i = 0; i < sizeof(f) / sizeof(*f); i++) {
        if (strcmp(k, f[i].flag)) continue;
        if (!v) return -1;
        jv_set(a, r, f[i].key, f[i].num ? jv_int(a, atoll(v)) : str_v(a, v));
        *any = 1;
        return 0;
    }
    return 1;
}

static void say_loaded(const jv *v) {
    char cb[32], mb[32];
    human_bytes(n_of(v, "card_bytes"), cb, sizeof(cb));
    human_bytes(n_of(v, "memory_bytes"), mb, sizeof(mb));
    const char *pl = s_of(v, "placement");
    printf("%s loaded: context %lld, %lld conversation%s at once, on card %lld placed %s; %s on the card", s_of(v, "model"),
           (long long)n_of(v, "context_size"), (long long)n_of(v, "slots"), n_of(v, "slots") == 1 ? "" : "s", (long long)n_of(v, "card"),
           !strcmp(pl, "card") ? "on the card alone" : !strcmp(pl, "memory") ? "on the card and in memory" : "on the card, in memory and on the NVMe", cb);
    if (n_of(v, "memory_bytes") > 0) printf(", %s in memory (the first %lld layers' experts)", mb, (long long)n_of(v, "layers_experts_in_memory"));
    if (n_of(v, "card_sms") > 0) printf(", its own %lld SMs", (long long)n_of(v, "card_sms"));
    if (*s_of(v, "cpu_cores")) printf(", its own cores %s", s_of(v, "cpu_cores"));
    printf(" (%.1f s)\n", n_of(v, "load_duration_ms") / 1000.0);
}

static int load(jarena *a, jv *r, int say) {
    jv *v;
    if (ask_json(a, "POST", "/aigearbox/load", dump(a, r), &v)) return 1;
    if (say) say_loaded(v);
    return 0;
}

static int cmd_load(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: aigearbox load <model> [--ctx N] [--slots N] [--placement card|memory|nvme] [--card N] "
                                    "[--cards N,M] [--shard layers|tensors] [--card-sms N] [--cpu-cores 0-3] [--threads N]\n"); return 2; }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    int any = 0;
    for (int i = 3; i < argc; i++) {
        const int rc = load_flag(a, r, argv[i], i + 1 < argc ? argv[i + 1] : NULL, &any);
        if (rc) { fprintf(stderr, "Error: %s %s\n", argv[i], rc < 0 ? "needs its value" : "is not a load setting"); jarena_free(a); return 2; }
        i++;
    }
    const int rc = load(a, r, 1);
    jarena_free(a);
    return rc;
}

typedef struct {
    int tty, thinking, said_thought, answered, failed, verbose;
    buf_t content, thought;
    double eval_count, prompt_count;
    long long t0, t_first, t_end;
} chat_state;

static int chat_line_cb(jarena *a, const jv *v, void *ud) {
    (void)a;
    chat_state *c = ud;
    char err[1024];
    if (error_of(v, err, sizeof(err))) { fprintf(stderr, "%sError: %s\n", c->answered || c->thinking ? "\n" : "", err); c->failed = 1; return 1; }
    const jv *u = jv_get(v, "usage");
    if (u && u->t == J_MAP) c->prompt_count = n_of(u, "prompt_tokens"), c->eval_count = n_of(u, "completion_tokens");
    const jv *ch = jv_get(v, "choices"), *c0 = ch && ch->t == J_LIST && ch->u.l.n ? ch->u.l.a[0] : NULL;
    const jv *m = c0 ? jv_get(c0, "delta") : NULL;
    const char *th = *s_of(m, "reasoning") ? s_of(m, "reasoning") : s_of(m, "reasoning_content"), *ct = s_of(m, "content");
    if ((*th || *ct) && !c->t_first) c->t_first = clock_gettime_ms();
    if (*th) {
        if (!c->thinking) printf("%sThinking...\n", c->tty ? "\033[90m" : ""), c->thinking = 1;
        fputs(th, stdout);
        b_add(&c->thought, th, strlen(th));
    }
    if (*ct) {
        if (c->thinking) printf("\n...done thinking.%s\n\n", c->tty ? "\033[0m" : ""), c->thinking = 0;
        fputs(ct, stdout);
        b_add(&c->content, ct, strlen(ct));
        c->answered = 1;
    }
    fflush(stdout);
    const jv *fr = c0 ? jv_get(c0, "finish_reason") : NULL;
    if (fr && fr->t == J_STR) {
        if (c->thinking) printf("\n...done thinking.%s\n", c->tty ? "\033[0m" : ""), c->thinking = 0;
        c->t_end = clock_gettime_ms();
    }
    return 0;
}

static int answer(jarena *a, const char *model, jv *msgs, int think, int verbose) {
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, model));
    jv_set(a, r, "messages", msgs);
    jv_set(a, r, "stream", jv_bool(1));
    jv *so = jv_map(a);
    jv_set(a, so, "include_usage", jv_bool(1));
    jv_set(a, r, "stream_options", so);
    if (think >= 0) jv_set(a, r, "think", jv_bool(think));
    chat_state c = {0};
    c.tty = isatty(1);
    g_interrupted = 0;
    c.t0 = clock_gettime_ms();
    const long st = ask("POST", "/v1/chat/completions", dump(a, r), chat_line_cb, &c, NULL);
    if (c.thinking && c.tty) printf("\033[0m");
    if (c.answered || g_interrupted) printf("\n");
    if (g_interrupted) printf("(stopped)\n");
    if (verbose && !c.failed && c.t_first > c.t0 && c.t_end > c.t_first)
        printf("\ntotal duration:       %.2fs\nprompt eval count:    %.0f token(s)\nprompt eval rate:     %.2f tokens/s\n"
               "eval count:           %.0f token(s)\neval rate:            %.2f tokens/s\n", (c.t_end - c.t0) / 1e3, c.prompt_count,
               c.prompt_count / ((c.t_first - c.t0) / 1e3), c.eval_count, c.eval_count / ((c.t_end - c.t_first) / 1e3));
    if (!c.failed && st > 0 && c.content.n) {
        jv *m = jv_map(a);
        jv_set(a, m, "role", str_v(a, "assistant"));
        jv_set(a, m, "content", jv_str(a, c.content.s, c.content.n));
        jv_push(a, msgs, m);
    }
    free(c.content.s);
    free(c.thought.s);
    return st < 0 || c.failed;
}

static void run_help(void) {
    printf("Available Commands:\n"
           "  /set think        Think before answering\n"
           "  /set nothink      Answer without thinking\n"
           "  /set system <s>   Set the conversation's instructions (its card's otherwise)\n"
           "  /set verbose      Show the speeds after each answer\n"
           "  /set quiet        Do not show them\n"
           "  /clear            Start the conversation anew\n"
           "  /bye              Exit\n"
           "  /?, /help         These\n\n"
           "Use \"\"\" to begin and end a message of many lines.\n");
}

static int cmd_run(int argc, char **argv) {
    if (argc < 3 || argv[2][0] == '-') { fprintf(stderr, "usage: aigearbox run <model> [prompt] [load settings] [--think on|off] [--verbose]\n"); return 2; }
    const char *model = argv[2];
    jarena *a = jarena_new();
    jv *lr = jv_map(a);
    jv_set(a, lr, "model", str_v(a, model));
    int any = 0, think = -1, verbose = 0;
    buf_t prompt = {0};
    for (int i = 3; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(k, "--verbose")) { verbose = 1; continue; }
        if (!strcmp(k, "--think")) {
            if (!v) { fprintf(stderr, "Error: --think needs on or off\n"); jarena_free(a); return 2; }
            think = strcmp(v, "off") != 0, i++;
            continue;
        }
        if (k[0] == '-' && k[1] == '-') {
            const int rc = load_flag(a, lr, k, v, &any);
            if (rc) { fprintf(stderr, "Error: %s %s\n", k, rc < 0 ? "needs its value" : "is not a setting of run"); jarena_free(a); return 2; }
            i++;
            continue;
        }
        if (prompt.n) b_add(&prompt, " ", 1);
        b_add(&prompt, k, strlen(k));
    }
    if (!prompt.n && !isatty(0)) {
        char chunk[4096];
        size_t n;
        while ((n = fread(chunk, 1, sizeof(chunk), stdin)) > 0) b_add(&prompt, chunk, n);
    }
    if (load(a, lr, any)) { free(prompt.s); jarena_free(a); return 1; }
    struct sigaction sa = {0};
    sa.sa_handler = on_int;
    sigaction(SIGINT, &sa, NULL);
    jv *msgs = jv_list(a);
    int rc = 0;
    if (prompt.n) {
        jv *m = jv_map(a);
        jv_set(a, m, "role", str_v(a, "user"));
        jv_set(a, m, "content", jv_str(a, prompt.s, prompt.n));
        jv_push(a, msgs, m);
        rc = answer(a, model, msgs, think, verbose);
        free(prompt.s);
        jarena_free(a);
        return rc;
    }
    buf_t many = {0};
    int in_many = 0;
    for (;;) {
        printf(in_many ? "... " : ">>> ");
        fflush(stdout);
        char line[16384];
        g_interrupted = 0;
        if (!fgets(line, sizeof(line), stdin)) {
            if (errno == EINTR || g_interrupted) {
                clearerr(stdin);
                errno = 0;
                printf("\nUse Ctrl + d or /bye to exit.\n");
                many.n = 0, in_many = 0;
                continue;
            }
            printf("\n");
            break;
        }
        size_t ll = strlen(line);
        while (ll && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = 0;
        if (in_many) {
            char *end = strstr(line, "\"\"\"");
            if (!end) { b_add(&many, line, ll); b_add(&many, "\n", 1); continue; }
            b_add(&many, line, (size_t)(end - line));
            in_many = 0;
        } else if (!strncmp(line, "\"\"\"", 3)) {
            many.n = 0;
            char *end = strstr(line + 3, "\"\"\"");
            b_add(&many, line + 3, end ? (size_t)(end - line - 3) : ll - 3);
            if (!end) { b_add(&many, "\n", 1); in_many = 1; continue; }
        } else {
            if (!ll) continue;
            if (!strcmp(line, "/bye") || !strcmp(line, "/exit")) break;
            if (!strcmp(line, "/?") || !strcmp(line, "/help")) { run_help(); continue; }
            if (!strcmp(line, "/clear")) { msgs = jv_list(a); printf("Cleared session context\n"); continue; }
            if (!strcmp(line, "/set think")) { think = 1; printf("Set 'think' mode.\n"); continue; }
            if (!strcmp(line, "/set nothink")) { think = 0; printf("Set 'nothink' mode.\n"); continue; }
            if (!strcmp(line, "/set verbose")) { verbose = 1; printf("Set 'verbose' mode.\n"); continue; }
            if (!strcmp(line, "/set quiet")) { verbose = 0; printf("Set 'quiet' mode.\n"); continue; }
            if (!strncmp(line, "/set system ", 12)) {
                jv *nm = jv_list(a), *s = jv_map(a);
                jv_set(a, s, "role", str_v(a, "system"));
                jv_set(a, s, "content", str_v(a, line + 12));
                jv_push(a, nm, s);
                for (size_t i = 0; i < msgs->u.l.n; i++)
                    if (strcmp(s_of(msgs->u.l.a[i], "role"), "system")) jv_push(a, nm, msgs->u.l.a[i]);
                msgs = nm;
                printf("Set system message.\n");
                continue;
            }
            if (line[0] == '/') { printf("Unknown command '%s'. Type /? for help\n", line); continue; }
            many.n = 0;
            b_add(&many, line, ll);
        }
        jv *m = jv_map(a);
        jv_set(a, m, "role", str_v(a, "user"));
        jv_set(a, m, "content", jv_str(a, many.s, many.n));
        jv_push(a, msgs, m);
        if (answer(a, model, msgs, think, verbose)) {
            if (msgs->u.l.n && !strcmp(s_of(msgs->u.l.a[msgs->u.l.n - 1], "role"), "user")) msgs->u.l.n--;
        }
        printf("\n");
    }
    free(many.s);
    jarena_free(a);
    return rc;
}

typedef struct { int failed, passed; } test_state;

static int test_line_cb(jarena *a, const jv *v, void *ud) {
    (void)a;
    test_state *ts = ud;
    char err[1024];
    if (error_of(v, err, sizeof(err))) { fprintf(stderr, "Error: %s\n", err); ts->failed = 1; return 1; }
    const jv *rd = jv_get(v, "round");
    if (rd) {
        const jv *ok = jv_get(rd, "passed");
        printf("context %lld, %lld conversation%s", (long long)n_of(rd, "context_size"), (long long)n_of(rd, "slots"), n_of(rd, "slots") == 1 ? "" : "s");
        if (jv_get(rd, "read_seconds"))
            printf(": read whole in %.1f s, writing %.1f words a second at its end", n_of(rd, "read_seconds"), n_of(rd, "write_words_per_second"));
        if (n_of(rd, "card_total") > 0) printf(", %.1f of %.1f GB of the card at the most", n_of(rd, "card_peak") / 1e9, n_of(rd, "card_total") / 1e9);
        if (ok && ok->t == J_BOOL && ok->u.b) printf(": passes\n");
        else printf(": does not pass%s%s\n", *s_of(rd, "why") ? ", " : "", s_of(rd, "why"));
        fflush(stdout);
        return 0;
    }
    if (*s_of(v, "words")) {
        const jv *ok = jv_get(v, "passed");
        ts->passed = ok && ok->t == J_BOOL && ok->u.b;
        printf("%s\n", s_of(v, "words"));
    }
    return 0;
}

static int cmd_test(int argc, char **argv) {
    if (argc < 3 || argv[2][0] == '-') {
        fprintf(stderr, "usage: aigearbox test <model> [--ctx N] [--slots N] [--placement card|memory|nvme] [--card N] [--card-sms N] "
                        "[--cpu-cores 0-3] [--threads N] [--own]\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    int any = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--own")) { jv_set(a, r, "own", jv_bool(1)); continue; }
        const int rc = load_flag(a, r, argv[i], i + 1 < argc ? argv[i + 1] : NULL, &any);
        if (rc) { fprintf(stderr, "Error: %s %s\n", argv[i], rc < 0 ? "needs its value" : "is not a setting of test"); jarena_free(a); return 2; }
        i++;
    }
    jv_set(a, r, "stream", jv_bool(1));
    test_state ts = {0};
    const long st = ask("POST", "/aigearbox/test", dump(a, r), test_line_cb, &ts, NULL);
    jarena_free(a);
    return st < 0 || ts.failed ? 1 : ts.passed ? 0 : 3;
}

static void show_text(const char *title, const char *s, int max_lines) {
    if (!*s) return;
    printf("  %s\n", title);
    int k = 0;
    for (const char *p = s; *p && k < max_lines; k++) {
        const char *nl = strchr(p, '\n');
        const int n = nl ? (int)(nl - p) : (int)strlen(p);
        printf("    %.*s\n", n, p);
        p += n + (nl ? 1 : 0);
    }
    printf("\n");
}

static int cmd_show(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: aigearbox show <model> [--modelfile | --parameters | --template | --system | --license]\n"); return 2; }
    jarena *a = jarena_new();
    jv *v;
    char path[1200];
    model_path(path, sizeof(path), "/v1/models/", argv[2]);
    if (ask_json(a, "GET", path, NULL, &v)) { jarena_free(a); return 1; }
    const char *only = argc > 3 ? argv[3] : "";
    static const struct { const char *flag, *key; } one[] = {
        {"--modelfile", "modelfile"}, {"--parameters", "parameters"}, {"--template", "template"}, {"--system", "system"}, {"--license", "license"}};
    for (size_t i = 0; i < sizeof(one) / sizeof(*one); i++)
        if (!strcmp(only, one[i].flag)) {
            const char *s = s_of(v, one[i].key);
            printf("%s%s", s, *s && s[strlen(s) - 1] != '\n' ? "\n" : "");
            jarena_free(a);
            return 0;
        }
    if (*only) { fprintf(stderr, "Error: %s is not one of show's: --modelfile, --parameters, --template, --system, --license\n", only); jarena_free(a); return 2; }
    const jv *d = jv_get(v, "details"), *mi = jv_get(v, "model_info");
    const char *arch = s_of(d, "family");
    char key[160];
    printf("  Model\n");
    printf("    %-20s%s\n", "architecture", arch);
    printf("    %-20s%s\n", "parameters", s_of(d, "parameter_size"));
    snprintf(key, sizeof(key), "%s.context_length", arch);
    if (n_of(mi, key) > 0) printf("    %-20s%lld\n", "context length", (long long)n_of(mi, key));
    snprintf(key, sizeof(key), "%s.embedding_length", arch);
    if (n_of(mi, key) > 0) printf("    %-20s%lld\n", "embedding length", (long long)n_of(mi, key));
    printf("    %-20s%s\n\n", "quantization", s_of(d, "quantization_level"));
    const jv *caps = jv_get(v, "capabilities");
    if (caps && caps->t == J_LIST && caps->u.l.n) {
        printf("  Capabilities\n");
        for (size_t i = 0; i < caps->u.l.n; i++)
            if (caps->u.l.a[i]->t == J_STR) printf("    %s\n", caps->u.l.a[i]->u.s.s);
        printf("\n");
    }
    show_text("Parameters", s_of(v, "parameters"), 1000);
    show_text("System", s_of(v, "system"), 1000);
    show_text("License", s_of(v, "license"), 2);
    jarena_free(a);
    return 0;
}

static int cmd_stop(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: aigearbox stop <model>\n"); return 2; }
    jarena *a = jarena_new();
    jv *r = jv_map(a), *v;
    jv_set(a, r, "model", str_v(a, argv[2]));
    jv_set(a, r, "keep_alive", jv_int(a, 0));
    const int rc = ask_json(a, "POST", "/v1/completions", dump(a, r), &v);
    jarena_free(a);
    return rc;
}

static int cmd_mosaic(int argc, char **argv) {
    const char *say = argc > 2 ? argv[2] : NULL, *home = NULL;
    if (say && !strcmp(say, "wait")) {
        char *e1 = NULL, *e2 = NULL;
        const double j = argc == 5 ? strtod(argv[3], &e1) : -1, r = argc == 5 ? strtod(argv[4], &e2) : -1;
        if (argc != 5 || !e1 || *e1 || !e2 || *e2 || j < 0 || r < 0 || j > 300 || r > 300) {
            fprintf(stderr, "usage: aigearbox mosaic wait <seconds after a picture, film or music> <seconds after speech, hearing or a check> "
                            "(0 to 300 each)\n");
            return 2;
        }
        jarena *a = jarena_new();
        jv *q = jv_map(a), *v;
        jv_set(a, q, "wait_after_jobs_s", jv_float(a, j));
        jv_set(a, q, "wait_after_runs_s", jv_float(a, r));
        const int rc = ask_json(a, "POST", "/aigearbox/mosaic", dump(a, q), &v);
        if (!rc) printf("home comes back %g s after a picture, a film or music, %g s after speech, hearing or a check\n", j, r);
        jarena_free(a);
        return rc;
    }
    if (say && !strcmp(say, "warm")) {
        if (argc != 4 || (strcmp(argv[3], "on") != 0 && strcmp(argv[3], "off") != 0)) { fprintf(stderr, "usage: aigearbox mosaic warm on|off\n"); return 2; }
        jarena *a = jarena_new();
        jv *q = jv_map(a), *v;
        jv_set(a, q, "warm", jv_bool(!strcmp(argv[3], "on")));
        const int rc = ask_json(a, "POST", "/aigearbox/mosaic", dump(a, q), &v);
        if (!rc) printf(!strcmp(argv[3], "on") ? "a thinking model stepping off is kept warm while the computer's memory holds it beside the working model\n"
                                               : "a thinking model stepping off is unloaded, its warm copies let go\n");
        jarena_free(a);
        return rc;
    }
    if (say && !strcmp(say, "turn")) {
        char *e = NULL;
        const double t = argc == 4 ? strtod(argv[3], &e) : 0;
        if (argc != 4 || !e || *e || t < 1 || t > 3600) { fprintf(stderr, "usage: aigearbox mosaic turn <seconds a model waits for another's turn to end> (1 to 3600)\n"); return 2; }
        jarena *a = jarena_new();
        jv *q = jv_map(a), *v;
        jv_set(a, q, "turn_s", jv_float(a, t));
        const int rc = ask_json(a, "POST", "/aigearbox/mosaic", dump(a, q), &v);
        if (!rc) printf("a model waits %g s at the most for another's turn to end, then for the answer it is writing\n", t);
        jarena_free(a);
        return rc;
    }
    if (say && strcmp(say, "on") != 0 && strcmp(say, "off") != 0) { fprintf(stderr, "usage: aigearbox mosaic | mosaic on [--home <model>] | mosaic off | mosaic wait <jobs s> <runs s> | mosaic turn <s> | mosaic warm on|off\n"); return 2; }
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--home") && i + 1 < argc) home = argv[++i];
        else { fprintf(stderr, "usage: aigearbox mosaic | mosaic on [--home <model>] | mosaic off\n"); return 2; }
    }
    if (home && (!say || strcmp(say, "on") != 0)) { fprintf(stderr, "aigearbox: --home goes with mosaic on\n"); return 2; }
    jarena *a = jarena_new();
    jv *v;
    int rc;
    if (say) {
        jv *r = jv_map(a);
        jv_set(a, r, "on", jv_bool(!strcmp(say, "on")));
        if (home) jv_set(a, r, "home", str_v(a, home));
        rc = ask_json(a, "POST", "/aigearbox/mosaic", dump(a, r), &v);
    } else {
        rc = ask_json(a, "GET", "/aigearbox/mosaic", NULL, &v);
    }
    if (!rc) {
        const jv *on = jv_get(v, "on"), *hm = jv_get(v, "home"), *named = jv_get(v, "home_named");
        const int is_on = on && on->t == J_BOOL && on->u.b;
        printf("Mosaic is %s", is_on ? "on" : "off");
        if (is_on && hm && hm->t == J_STR && hm->u.s.n)
            printf(", home %.*s%s", (int)hm->u.s.n, hm->u.s.s, named && named->t == J_BOOL && named->u.b ? "" : " (the engine's own choice)");
        printf("\n");
        const jv *wj = jv_get(v, "wait_after_jobs_s"), *wr = jv_get(v, "wait_after_runs_s");
        if (wj && wr)
            printf("home comes back %g s after a picture, a film or music, %g s after speech, hearing or a check\n",
                   wj->t == J_INT ? (double)wj->u.i : wj->u.f, wr->t == J_INT ? (double)wr->u.i : wr->u.f);
        const jv *ww = jv_get(v, "warm"), *kept = jv_get(v, "kept_warm");
        if (ww && ww->t == J_BOOL)
            printf("warm copy %s: a thinking model stepping off is %s\n", ww->u.b ? "on" : "off",
                   ww->u.b ? "kept warm, its card part in the computer's memory while it holds it beside the working model" : "unloaded");
        for (size_t i = 0; kept && kept->t == J_LIST && i < kept->u.l.n; i++) {
            const jv *m = jv_get(kept->u.l.a[i], "model"), *b = jv_get(kept->u.l.a[i], "memory_bytes");
            if (m && m->t == J_STR)
                printf("  %.*s kept warm, %.2f GiB of the computer's memory\n", (int)m->u.s.n, m->u.s.s, b && b->t == J_INT ? b->u.i / 1073741824.0 : 0.0);
        }
    }
    jarena_free(a);
    return rc;
}

static int cmd_positions(int argc, char **argv) {
    const int set = !strcmp(argv[1], "position");
    const int add = set && argc == 5 && !strcmp(argv[4], "--add"), drop = set && ((argc == 5 && !strcmp(argv[4], "--drop")) || (argc == 4 && !strcmp(argv[3], "--drop")));
    if ((set && argc != 4 && !add && !drop) || (!set && argc != 2)) {
        fprintf(stderr, "usage: aigearbox positions | position <position> <model> [--add] | position <position> --clear | position <position> "
                        "[<model>] --drop\n  a position is one of main, internal, vision, classifier, stt, tts, image, video, music, lipsync, or your own "
                        "(small letters, digits and _)\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *v;
    int rc;
    if (set) {
        jv *r = jv_map(a);
        jv_set(a, r, "position", str_v(a, argv[2]));
        const char *model = drop ? (argc == 5 ? argv[3] : NULL) : argv[3];
        jv_set(a, r, "model", model && strcmp(model, "--clear") ? str_v(a, model) : jv_none());
        if (add) jv_set(a, r, "add", jv_bool(1));
        if (drop) jv_set(a, r, "drop", jv_bool(1));
        rc = ask_json(a, "POST", "/aigearbox/position", dump(a, r), &v);
    } else {
        rc = ask_json(a, "GET", "/aigearbox/positions", NULL, &v);
    }
    if (!rc) {
        const jv *w = jv_get(v, "words"), *ls = jv_get(v, "lines");
        if (w && w->t == J_STR) printf("%.*s\n", (int)w->u.s.n, w->u.s.s);
        for (size_t i = 0; !set && ls && ls->t == J_LIST && i < ls->u.l.n; i++) {
            const jv *l = ls->u.l.a[i], *p = jv_get(l, "position"), *m = jv_get(l, "model"), *own = jv_get(l, "own"), *cu = jv_get(l, "custom");
            if (!p || p->t != J_STR || !m || m->t != J_STR) continue;
            printf("%-14.*s %.*s%s%s\n", (int)p->u.s.n, p->u.s.s, (int)m->u.s.n, m->u.s.s, own && own->t == J_BOOL && !own->u.b ? "  (a further model)" : "",
                   cu && cu->t == J_BOOL && cu->u.b && own && own->t == J_BOOL && own->u.b ? "  (your own position)" : "");
        }
        if (!set && (!ls || ls->t != J_LIST || !ls->u.l.n)) printf("no position holds a model yet\n");
    }
    jarena_free(a);
    return rc;
}

static int cmd_tools(int argc, char **argv) {
    (void)argv;
    if (argc != 2) { fprintf(stderr, "usage: aigearbox tools\n"); return 2; }
    jarena *a = jarena_new();
    jv *v;
    const int rc = ask_json(a, "GET", "/aigearbox/tools", NULL, &v);
    const jv *ts = rc ? NULL : jv_get(v, "tools");
    for (size_t i = 0; ts && ts->t == J_LIST && i < ts->u.l.n; i++) {
        const jv *t = ts->u.l.a[i], *f = jv_get(t, "tool"), *nm = f ? jv_get(f, "name") : NULL, *p = jv_get(t, "position"), *ti = jv_get(t, "title");
        const jv *ab = jv_get(t, "about"), *pr = f ? jv_get(jv_get(f, "parameters"), "properties") : NULL;
        if (!nm || !p || !ti || !ab) continue;
        printf("%.*s (%.*s, %.*s): %.*s\n  takes:", (int)nm->u.s.n, nm->u.s.s, (int)p->u.s.n, p->u.s.s, (int)ti->u.s.n, ti->u.s.s, (int)ab->u.s.n, ab->u.s.s);
        for (size_t k = 0; pr && pr->t == J_MAP && k < pr->u.m.n; k++) printf(" %.*s", (int)pr->u.m.k[k]->u.s.n, pr->u.m.k[k]->u.s.s);
        printf("\n");
    }
    if (!rc && (!ts || ts->t != J_LIST || !ts->u.l.n)) printf("no tool: no position holds a model a tool is written for\n");
    jarena_free(a);
    return rc;
}

static int cmd_requests(int argc, char **argv) {
    (void)argv;
    if (argc != 2) { fprintf(stderr, "usage: aigearbox requests\n"); return 2; }
    jarena *a = jarena_new();
    jv *v;
    const int rc = ask_json(a, "GET", "/aigearbox/requests", NULL, &v);
    const jv *rs = rc ? NULL : jv_get(v, "requests"), *ms = rc ? NULL : jv_get(v, "models");
    for (size_t i = 0; ms && ms->t == J_LIST && i < ms->u.l.n; i++) {
        const jv *m = ms->u.l.a[i], *nm = jv_get(m, "model"), *st = jv_get(m, "state");
        if (!nm || !st) continue;
        printf("%.*s: %.*s, answering %.0f, waiting %.0f", (int)nm->u.s.n, nm->u.s.s, (int)st->u.s.n, st->u.s.s, n_of(m, "answering"), n_of(m, "waiting"));
        if (jv_get(m, "in_line_seconds")) printf(", in line for the card %.1f s", n_of(m, "in_line_seconds"));
        printf("\n");
    }
    for (size_t i = 0; rs && rs->t == J_LIST && i < rs->u.l.n; i++) {
        const jv *r = rs->u.l.a[i], *nm = jv_get(r, "model"), *ph = jv_get(r, "phase"), *lw = jv_get(r, "last_words");
        if (!nm || !ph) continue;
        printf("\n%.*s, %.1f s: %.*s, read %.0f of %.0f, written %.0f", (int)nm->u.s.n, nm->u.s.s, n_of(r, "seconds"), (int)ph->u.s.n, ph->u.s.s,
               n_of(r, "read"), n_of(r, "prompt_tokens"), n_of(r, "written"));
        if (jv_get(r, "words_per_second")) printf(" at %.1f a second", n_of(r, "words_per_second"));
        if (lw && lw->t == J_STR && lw->u.s.n) printf("\n  ...%.*s", (int)lw->u.s.n, lw->u.s.s);
        printf("\n");
    }
    if (!rc && (!rs || rs->t != J_LIST || !rs->u.l.n)) printf("no request now\n");
    jarena_free(a);
    return rc;
}

static int cmd_licences(int argc, char **argv) {
    const int set = !strcmp(argv[1], "licence");
    if ((set && (argc != 4 || (strcmp(argv[2], "accept") && strcmp(argv[2], "refuse")))) || (!set && argc != 2)) {
        fprintf(stderr, "usage: aigearbox licences | licence accept <model> | licence refuse <model>\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *v;
    int rc;
    if (set) {
        jv *r = jv_map(a);
        jv_set(a, r, "model", str_v(a, argv[3]));
        jv_set(a, r, "accept", jv_bool(!strcmp(argv[2], "accept")));
        rc = ask_json(a, "POST", "/aigearbox/licence", dump(a, r), &v);
    } else rc = ask_json(a, "GET", "/aigearbox/licences", NULL, &v);
    if (!rc) {
        const jv *w = jv_get(v, "words"), *ls = jv_get(v, "licences"), *f = jv_get(v, "file"), *d = jv_get(v, "disclaimer");
        if (w && w->t == J_STR) printf("%.*s\n", (int)w->u.s.n, w->u.s.s);
        else {
            for (size_t i = 0; ls && ls->t == J_LIST && i < ls->u.l.n; i++) {
                const jv *l = ls->u.l.a[i], *m = jv_get(l, "model"), *nm = jv_get(l, "licence"), *ok = jv_get(l, "accepted"), *src = jv_get(l, "source"),
                         *tx = jv_get(l, "text");
                if (!m || m->t != J_STR || !nm || nm->t != J_STR) continue;
                printf("── %.*s\n   %.*s, %s\n   from %.*s\n\n%.*s\n\n", (int)m->u.s.n, m->u.s.s, (int)nm->u.s.n, nm->u.s.s,
                       ok && ok->t == J_BOOL && ok->u.b ? "ACCEPTED on this device" : "not accepted: the model is refused until it is",
                       src && src->t == J_STR ? (int)src->u.s.n : 0, src && src->t == J_STR ? src->u.s.s : "",
                       tx && tx->t == J_STR ? (int)tx->u.s.n : 0, tx && tx->t == J_STR ? tx->u.s.s : "");
            }
            if (d && d->t == J_STR) printf("%.*s\n", (int)d->u.s.n, d->u.s.s);
            if (f && f->t == J_STR) printf("\nKept in %.*s\n", (int)f->u.s.n, f->u.s.s);
        }
    }
    jarena_free(a);
    return rc;
}

static char *b64_of_file(const char *path, size_t *n_out);

static unsigned char *bytes_of_b64(const char *s, size_t len, size_t *n) {
    static signed char V[256];
    static int ready = 0;
    if (!ready) {
        memset(V, -1, sizeof(V));
        const char *B = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) V[(unsigned char)B[i]] = (signed char)i;
        ready = 1;
    }
    unsigned char *o = malloc(len / 4 * 3 + 3);
    if (!o) return NULL;
    unsigned acc = 0;
    int bits = 0;
    size_t k = 0;
    for (size_t i = 0; i < len; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (c == '=' || c == '\n' || c == '\r') continue;
        if (V[c] < 0) { free(o); return NULL; }
        acc = acc << 6 | (unsigned)V[c], bits += 6;
        if (bits >= 8) bits -= 8, o[k++] = (unsigned char)(acc >> bits);
    }
    *n = k;
    return o;
}

static int cmd_film(int argc, char **argv) {
    if (argc < 4 || !strncmp(argv[2], "--", 2) || !strncmp(argv[3], "--", 2)) {
        fprintf(stderr, "usage: aigearbox film <model> <words> [--picture FILE[@SECOND]]... [--seconds N] [--width W] [--height H] [--seed S] [-o FILE]\n"
                        "       a clip as an MP4 (film.mp4 when -o is not given); --picture starts it from a picture of yours (any PNG or JPEG, "
                        "stretched to the clip's size), 5 seconds at 24 a second when --seconds is not given\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    jv_set(a, r, "prompt", str_v(a, argv[3]));
    jv_set(a, r, "response_format", str_v(a, "b64_json"));
    jv_set(a, r, "fps", jv_int(a, 24));
    const char *out = "film.mp4", *pictures[10];
    int n_pictures = 0;
    double secs = 5;
    int rc = 0;
    for (int i = 4; i < argc && !rc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "Error: %s needs a value\n", argv[i]); rc = 2; }
        else if (!strcmp(argv[i], "--seconds")) secs = atof(v), i++;
        else if (!strcmp(argv[i], "--width")) jv_set(a, r, "width", jv_int(a, atoll(v))), i++;
        else if (!strcmp(argv[i], "--height")) jv_set(a, r, "height", jv_int(a, atoll(v))), i++;
        else if (!strcmp(argv[i], "--seed")) jv_set(a, r, "seed", jv_int(a, atoll(v))), i++;
        else if (!strcmp(argv[i], "--picture") && n_pictures < 10) pictures[n_pictures++] = v, i++;
        else if (!strcmp(argv[i], "-o")) out = v, i++;
        else { fprintf(stderr, "Error: %s is not an option of film\n", argv[i]); rc = 2; }
    }
    if (!rc && (secs < 0.5 || secs > 300)) { fprintf(stderr, "Error: --seconds is from 0.5 to 300\n"); rc = 2; }
    if (!rc) jv_set(a, r, "num_frames", jv_int(a, (long long)(secs * 24.0 / 8.0 + 0.5) * 8 + 1));
    jv *images = jv_list(a);
    for (int i = 0; i < n_pictures && !rc; i++) {
        char file[4096];
        snprintf(file, sizeof(file), "%s", pictures[i]);
        char *at = strrchr(file, '@'), *end = NULL;
        double s = n_pictures > 1 ? secs * i / (n_pictures - 1) : 0;
        const double said = at ? strtod(at + 1, &end) : 0;
        if (at && end && end != at + 1 && !*end) s = said, *at = 0;
        size_t n = 0;
        char *b64 = b64_of_file(file, &n);
        if (!b64) { fprintf(stderr, "Error: %s could not be read\n", file); rc = 1; break; }
        jv *one = jv_map(a);
        jv_set(a, one, "image", jv_str(a, b64, n)), free(b64);
        jv_set(a, one, "second", jv_float(a, s));
        jv_push(a, images, one);
    }
    if (!rc && n_pictures) jv_set(a, r, "images", images);
    if (rc) { jarena_free(a); return rc; }
    char *body = dump(a, r);
    buf_t got = {0};
    const double t0 = (double)clock_gettime_ms();
    const long st = ask("POST", "/video", body, NULL, NULL, &got);
    jarena *e = jarena_new();
    char err[200], why[1024];
    const jv *v = got.s ? jv_from_json(e, got.s, got.n, err, sizeof(err)) : NULL;
    const jv *data = v ? jv_get(v, "data") : NULL, *first = data && data->t == J_LIST && data->u.l.n ? data->u.l.a[0] : NULL;
    const jv *b = first ? jv_get(first, "b64_json") : NULL;
    if (st == 200 && b && b->t == J_STR) {
        size_t n = 0;
        unsigned char *mp4 = bytes_of_b64(b->u.s.s, b->u.s.n, &n);
        FILE *f = mp4 ? fopen(out, "wb") : NULL;
        if (!f || fwrite(mp4, 1, n, f) != n) { fprintf(stderr, "Error: %s could not be written\n", out); rc = 1; }
        if (f) fclose(f);
        if (!rc) printf("a clip of %.1f s (%zu bytes) written to %s in %.1f s\n", secs, n, out, ((double)clock_gettime_ms() - t0) / 1000.0);
        free(mp4);
    } else if (st > 0) {
        fprintf(stderr, "Error: %s\n", error_of(v, why, sizeof(why)) ? why : "the server made no clip");
        rc = 1;
    } else rc = 1;
    jarena_free(e);
    free(got.s);
    jarena_free(a);
    return rc;
}

static char *b64_of_file(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    static const char B[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    unsigned char buf[3];
    size_t cap = 1 << 16, n = 0, k;
    char *o = malloc(cap);
    while (o && (k = fread(buf, 1, 3, f)) > 0) {
        if (n + 5 > cap) { cap *= 2; char *g = realloc(o, cap); if (!g) { free(o); o = NULL; break; } o = g; }
        const unsigned v = (unsigned)buf[0] << 16 | (k > 1 ? (unsigned)buf[1] << 8 : 0) | (k > 2 ? buf[2] : 0);
        o[n++] = B[v >> 18 & 63], o[n++] = B[v >> 12 & 63], o[n++] = k > 1 ? B[v >> 6 & 63] : '=', o[n++] = k > 2 ? B[v & 63] : '=';
    }
    fclose(f);
    if (o) o[n] = 0, *n_out = n;
    return o;
}

static int cmd_agent(int argc, char **argv) {
    const int b64 = argc > 2 && !strcmp(argv[2], "--b64");
    jarena *a = jarena_new();
    jv *hist = jv_list(a);
    printf("AIGearbox's agent: say what you want (a picture, a film, music, words said aloud); /hear <file> says a recording; /bye ends.\n");
    char line[16000];
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0]) continue;
        if (!strcmp(line, "/bye")) break;
        jv *msg = jv_map(a);
        jv_set(a, msg, "role", str_v(a, "user"));
        if (!strncmp(line, "/hear ", 6)) {
            size_t n = 0;
            char *data = b64_of_file(line + 6, &n);
            if (!data) { fprintf(stderr, "Error: %s cannot be read\n", line + 6); continue; }
            const char *dot = strrchr(line + 6, '.');
            jv *content = jv_list(a), *part = jv_map(a), *ia = jv_map(a);
            jv_set(a, ia, "data", jv_str(a, data, n));
            jv_set(a, ia, "format", str_v(a, dot ? dot + 1 : "wav"));
            jv_set(a, part, "type", str_v(a, "input_audio"));
            jv_set(a, part, "input_audio", ia);
            jv_push(a, content, part);
            jv_set(a, msg, "content", content);
            free(data);
        } else {
            jv_set(a, msg, "content", str_v(a, line));
        }
        jv_push(a, hist, msg);
        jv *r = jv_map(a), *v;
        jv_set(a, r, "model", str_v(a, "agent"));
        jv_set(a, r, "messages", hist);
        jv_set(a, r, "files_b64", jv_bool(b64));
        if (ask_json(a, "POST", "/v1/chat/completions", dump(a, r), &v) != 0) { hist->u.l.n--; continue; }
        const jv *ch = jv_get(v, "choices"), *c0 = ch && ch->t == J_LIST && ch->u.l.n ? ch->u.l.a[0] : NULL;
        const jv *m = c0 ? jv_get(c0, "message") : NULL, *content = m ? jv_get(m, "content") : NULL, *files = jv_get(v, "files");
        if (content && content->t == J_STR) printf("%.*s\n", (int)content->u.s.n, content->u.s.s);
        for (size_t i = 0; files && files->t == J_LIST && i < files->u.l.n; i++) {
            const jv *pth = jv_get(files->u.l.a[i], "path");
            if (pth && pth->t == J_STR) printf("  saved: %.*s\n", (int)pth->u.s.n, pth->u.s.s);
        }
        jv *am = jv_map(a);
        jv_set(a, am, "role", str_v(a, "assistant"));
        jv_set(a, am, "content", content && content->t == J_STR ? (jv *)content : str_v(a, ""));
        jv_push(a, hist, am);
    }
    jarena_free(a);
    return 0;
}

static int cmd_rm(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: aigearbox rm <model>...\n"); return 2; }
    int rc = 0;
    for (int i = 2; i < argc; i++) {
        jarena *a = jarena_new();
        jv *v;
        char path[1200];
        model_path(path, sizeof(path), "/v1/models/", argv[i]);
        if (ask_json(a, "DELETE", path, NULL, &v)) rc = 1;
        else printf("deleted '%s'\n", argv[i]);
        jarena_free(a);
    }
    return rc;
}

static int cmd_cp(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: aigearbox cp <model> <new>\n"); return 2; }
    jarena *a = jarena_new();
    jv *r = jv_map(a), *v;
    jv_set(a, r, "from", str_v(a, argv[2]));
    jv_set(a, r, "to", str_v(a, argv[3]));
    const int rc = ask_json(a, "POST", "/aigearbox/copy", dump(a, r), &v);
    if (!rc) printf("copied '%s' to '%s'\n", argv[2], argv[3]);
    jarena_free(a);
    return rc;
}

static const char *card_key(const char *k) {
    if (!strcmp(k, "ctx") || !strcmp(k, "context") || !strcmp(k, "context_size")) return "num_ctx";
    if (!strcmp(k, "threads")) return "num_thread";
    if (!strcmp(k, "system_prompt") || !strcmp(k, "instructions")) return "system";
    if (!strcmp(k, "stopwords")) return "stop";
    return k;
}

static jv *typed(jarena *a, const char *s) {
    char *end = NULL;
    errno = 0;
    const double d = strtod(s, &end);
    if (*s && end && !*end && !errno) {
        if (d == (double)(long long)d && !strpbrk(s, ".eE")) return jv_int(a, (long long)d);
        return jv_float(a, d);
    }
    return str_v(a, s);
}

static int card_setting(jarena *a, jv *r, const char *kv, int unset) {
    char k[128];
    const char *eq = strchr(kv, '=');
    if (!unset && !eq) { fprintf(stderr, "Error: %s is not key=value\n", kv); return 1; }
    snprintf(k, sizeof(k), "%.*s", (int)(eq ? (size_t)(eq - kv) : strlen(kv)), kv);
    const char *key = card_key(k), *val = eq ? eq + 1 : NULL;
    if (!strcmp(key, "system") || !strcmp(key, "template")) {
        if (unset) { jv_set(a, r, key, jv_none()); return 0; }
        if (val[0] == '@') {
            FILE *f = fopen(val + 1, "r");
            if (!f) { fprintf(stderr, "Error: %s could not be read\n", val + 1); return 1; }
            buf_t b = {0};
            char chunk[4096];
            size_t n;
            while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) b_add(&b, chunk, n);
            fclose(f);
            jv_set(a, r, key, jv_str(a, b.s ? b.s : "", b.n));
            free(b.s);
        } else {
            jv_set(a, r, key, str_v(a, val));
        }
        return 0;
    }
    jv *ps = jv_get(r, "parameters");
    if (!ps) jv_set(a, r, "parameters", ps = jv_map(a));
    if (unset) { jv_set(a, ps, key, jv_none()); return 0; }
    if (!strcmp(key, "stop")) {
        jv *l = jv_get(ps, "stop");
        if (!l || l->t != J_LIST) jv_set(a, ps, "stop", l = jv_list(a));
        jv_push(a, l, str_v(a, val));
        return 0;
    }
    jv_set(a, ps, key, !strcmp(key, "cpu_cores") || !strcmp(key, "placement") ? str_v(a, val) : typed(a, val));
    return 0;
}

static int create(jarena *a, jv *r) {
    jv_set(a, r, "stream", jv_bool(0));
    jv *v;
    return ask_json(a, "POST", "/aigearbox/create", dump(a, r), &v);
}

static void card_print(const jv *s, const char *indent) {
    static const struct { const char *key, *name; } names[] = {
        {"context_size", "num_ctx"}, {"threads", "num_thread"}, {"stopwords", "stop"}, {"system_prompt", "system"}};
    for (size_t i = 0; s && s->t == J_MAP && i < s->u.m.n; i++) {
        const char *k = s->u.m.k[i]->u.s.s, *name = k;
        const jv *v = s->u.m.v[i];
        for (size_t j = 0; j < sizeof(names) / sizeof(*names); j++)
            if (!strcmp(k, names[j].key)) name = names[j].name;
        if (v->t == J_MAP) {
            card_print(v, indent);
            continue;
        }
        printf("%s%-20s", indent, name);
        if (v->t == J_STR) {
            const char *nl = memchr(v->u.s.s, '\n', v->u.s.n);
            if (nl) printf("\"%.*s\" ... (%zu characters)\n", (int)(nl - v->u.s.s), v->u.s.s, v->u.s.n);
            else printf("%s\n", v->u.s.s);
        } else if (v->t == J_LIST) {
            for (size_t j = 0; j < v->u.l.n; j++)
                printf("%s\"%s\"", j ? ", " : "", v->u.l.a[j]->t == J_STR ? v->u.l.a[j]->u.s.s : "?");
            printf("\n");
        } else if (v->t == J_INT) {
            printf("%lld\n", v->u.i);
        } else if (v->t == J_FLOAT) {
            printf("%g\n", v->u.f);
        } else if (v->t == J_BOOL) {
            printf("%s\n", v->u.b ? "true" : "false");
        } else {
            printf("\n");
        }
    }
}

static int card_usage(void) {
    fprintf(stderr, "usage: aigearbox card <model>                         its card: what differs from its defaults\n"
                    "       aigearbox card <model> set key=value ...       temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty,\n"
                    "                                                      frequency_penalty, repeat_last_n, num_ctx, num_thread, stop, slots,\n"
                    "                                                      placement, card, card_sms, cpu_cores, system, template (=@file)\n"
                    "       aigearbox card <model> unset key ...\n"
                    "       aigearbox card <model> reset                   its card taken off, its defaults again\n");
    return 2;
}

static int cmd_card(int argc, char **argv) {
    if (argc < 3) return card_usage();
    const char *model = argv[2];
    jarena *a = jarena_new();
    jv *r = jv_map(a), *v;
    int rc = 0;
    if (argc == 3) {
        jv_set(a, r, "model", str_v(a, model));
        if (ask_json(a, "POST", "/aigearbox/card", dump(a, r), &v)) { jarena_free(a); return 1; }
        const jv *s = jv_get(v, "settings");
        const jv *own = jv_get(v, "own_file");
        const int own_file = own && own->t == J_BOOL && own->u.b;
        if (own_file) printf("%s, its own settings file:\n", s_of(v, "model"));
        else if (*s_of(v, "from") && strcmp(s_of(v, "from"), s_of(v, "model"))) printf("%s, made from %s, its card:\n", s_of(v, "model"), s_of(v, "from"));
        else if (*s_of(v, "from")) printf("%s, its card:\n", s_of(v, "model"));
        if (!s || s->t != J_MAP || !s->u.m.n) printf("%s has no card of its own: its file's defaults\n", s_of(v, "model"));
        else card_print(s, "  ");
    } else if (!strcmp(argv[3], "set") || !strcmp(argv[3], "unset")) {
        const int unset = !strcmp(argv[3], "unset");
        if (argc < 5) { jarena_free(a); return card_usage(); }
        jv_set(a, r, "model", str_v(a, model));
        jv_set(a, r, "from", str_v(a, model));
        for (int i = 4; i < argc && !rc; i++) rc = card_setting(a, r, argv[i], unset);
        if (!rc) rc = create(a, r);
        if (!rc) printf("%s's card %s\n", model, unset ? "has them off" : "set");
    } else if (!strcmp(argv[3], "reset")) {
        jv_set(a, r, "model", str_v(a, model));
        rc = ask_json(a, "DELETE", "/aigearbox/card", dump(a, r), &v);
        if (!rc) printf("%s's card taken off: its defaults again\n", model);
    } else {
        rc = card_usage();
    }
    jarena_free(a);
    return rc;
}

static char *mf_value(char *v, FILE *f, buf_t *b) {
    b->n = 0;
    while (*v == ' ' || *v == '\t') v++;
    if (!strncmp(v, "\"\"\"", 3)) {
        v += 3;
        for (;;) {
            char *end = strstr(v, "\"\"\"");
            if (end) { b_add(b, v, (size_t)(end - v)); break; }
            b_add(b, v, strlen(v));
            static char more[16384];
            if (!fgets(more, sizeof(more), f)) break;
            v = more;
        }
    } else {
        size_t n = strlen(v);
        while (n && (v[n - 1] == '\n' || v[n - 1] == '\r' || v[n - 1] == ' ')) n--;
        if (n >= 2 && v[0] == '"' && v[n - 1] == '"') v++, n -= 2;
        b_add(b, v, n);
    }
    if (!b->s) b_add(b, "", 0);
    return b->s;
}

static int modelfile(jarena *a, jv *r, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Error: %s could not be read\n", path); return 1; }
    char line[16384];
    buf_t b = {0};
    int rc = 0;
    while (!rc && fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (!*p || *p == '#' || *p == '\n' || *p == '\r') continue;
        char word[32];
        int wl = 0;
        while (p[wl] && p[wl] != ' ' && p[wl] != '\t' && p[wl] != '\n' && wl < 31) word[wl] = (char)toupper((unsigned char)p[wl]), wl++;
        word[wl] = 0;
        char *rest = p + wl;
        if (!strcmp(word, "FROM")) jv_set(a, r, "from", str_v(a, mf_value(rest, f, &b)));
        else if (!strcmp(word, "SYSTEM")) jv_set(a, r, "system", str_v(a, mf_value(rest, f, &b)));
        else if (!strcmp(word, "TEMPLATE")) jv_set(a, r, "template", str_v(a, mf_value(rest, f, &b)));
        else if (!strcmp(word, "LICENSE")) jv_set(a, r, "license", str_v(a, mf_value(rest, f, &b)));
        else if (!strcmp(word, "ADAPTER")) {
            jv *ad = jv_map(a);
            jv_set(a, ad, "adapter", str_v(a, mf_value(rest, f, &b)));
            jv_set(a, r, "adapters", ad);
        } else if (!strcmp(word, "MESSAGE")) {
            jv *l = jv_list(a), *m = jv_map(a);
            jv_set(a, m, "content", str_v(a, mf_value(rest, f, &b)));
            jv_push(a, l, m);
            jv_set(a, r, "messages", l);
        } else if (!strcmp(word, "PARAMETER")) {
            while (*rest == ' ' || *rest == '\t') rest++;
            char k[128];
            int kl = 0;
            while (rest[kl] && rest[kl] != ' ' && rest[kl] != '\t' && kl < 127) k[kl] = rest[kl], kl++;
            k[kl] = 0;
            char kv[17000];
            snprintf(kv, sizeof(kv), "%s=%s", k, mf_value(rest + kl, f, &b));
            rc = card_setting(a, r, kv, 0);
        } else {
            fprintf(stderr, "Error: %s: %s is not a Modelfile's (FROM, PARAMETER, SYSTEM, TEMPLATE, ADAPTER, LICENSE, MESSAGE)\n", path, word);
            rc = 1;
        }
    }
    fclose(f);
    free(b.s);
    if (!rc && !jv_get(r, "from")) { fprintf(stderr, "Error: %s has no FROM\n", path); rc = 1; }
    return rc;
}

static int cmd_create(int argc, char **argv) {
    if (argc < 5 || (strcmp(argv[3], "--from") && strcmp(argv[3], "-f"))) {
        fprintf(stderr, "usage: aigearbox create <new> --from <model> [key=value ...]   a new model of the same weights with its own card\n"
                        "       aigearbox create <new> -f <Modelfile>\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    int rc = 0;
    if (!strcmp(argv[3], "-f")) {
        rc = modelfile(a, r, argv[4]);
        if (argc > 5) { fprintf(stderr, "Error: a Modelfile holds the settings; nothing after it\n"); rc = 2; }
    } else {
        jv_set(a, r, "from", str_v(a, argv[4]));
        for (int i = 5; i < argc && !rc; i++) rc = card_setting(a, r, argv[i], 0);
    }
    if (!rc) rc = create(a, r);
    if (!rc) printf("created '%s' from '%s'\n", argv[2], s_of(r, "from"));
    jarena_free(a);
    return rc;
}

static int cmd_compose(int argc, char **argv) {
    if (argc < 4 || !strncmp(argv[2], "--", 2) || !strncmp(argv[3], "--", 2)) {
        fprintf(stderr, "usage: aigearbox compose <model> <words> [--seconds N] [--seed S] [--lyrics TEXT] [--audio FILE [--rework [--strength S] "
                        "| --redo FROM TO | --add PARTS | --pull-out PART]] [-o FILE]\n"
                        "       a tune as a WAV (tune.wav when -o is not given); --audio continues a piece of your own (the tune's length "
                        "--seconds, the piece and 30 s when not given),\n"
                        "       --rework re-imagines it by the words, --strength from 0 (the piece as it is) to 1 (all new), 0.5 when not given;\n"
                        "       --redo makes the stretch FROM to TO seconds again; --add makes parts over it (\"vocals\", \"drums | bass\": ACE-Step's "
                        "base model), --lyrics the words a voice sings;\n"
                        "       --pull-out gives one part alone (\"vocals\"); the parts: vocals, backing_vocals, drums, bass, guitar, keyboard, "
                        "percussion, strings, synth, fx, brass, woodwinds\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model_id", str_v(a, argv[2]));
    jv_set(a, r, "text", str_v(a, argv[3]));
    const char *out = "tune.wav", *audio = NULL, *way = NULL;
    int rework = 0, rc = 0;
    for (int i = 4; i < argc && !rc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(argv[i], "--rework")) rework = 1, way = "rework";
        else if (!strcmp(argv[i], "--redo") && i + 2 < argc) {
            way = "redo";
            jv_set(a, r, "from", jv_float(a, atof(argv[i + 1]))), jv_set(a, r, "to", jv_float(a, atof(argv[i + 2]))), i += 2;
        } else if (!strcmp(argv[i], "--redo")) { fprintf(stderr, "Error: --redo needs FROM and TO, in seconds\n"); rc = 2; }
        else if (!strcmp(argv[i], "--add") && v) way = "add", jv_set(a, r, "parts", str_v(a, v)), i++;
        else if (!strcmp(argv[i], "--pull-out") && v) way = "pull_out", jv_set(a, r, "parts", str_v(a, v)), i++;
        else if (!v) { fprintf(stderr, "Error: %s needs a value\n", argv[i]); rc = 2; }
        else if (!strcmp(argv[i], "--seconds")) jv_set(a, r, "duration_seconds", jv_float(a, atof(v))), i++;
        else if (!strcmp(argv[i], "--seed")) jv_set(a, r, "seed", jv_int(a, atoll(v))), i++;
        else if (!strcmp(argv[i], "--lyrics")) jv_set(a, r, "lyrics", str_v(a, v)), i++;
        else if (!strcmp(argv[i], "--strength")) jv_set(a, r, "strength", jv_float(a, atof(v))), i++;
        else if (!strcmp(argv[i], "--audio")) audio = v, i++;
        else if (!strcmp(argv[i], "-o")) out = v, i++;
        else { fprintf(stderr, "Error: %s is not an option of compose\n", argv[i]); rc = 2; }
    }
    if (!rc && way && !audio) { fprintf(stderr, "Error: --%s takes a piece of your own: give it with --audio FILE\n", rework ? "rework" : way); rc = 2; }
    if (!rc && audio) {
        size_t n = 0;
        char *b64 = b64_of_file(audio, &n);
        if (!b64) { fprintf(stderr, "Error: %s could not be read\n", audio); rc = 1; }
        else {
            jv_set(a, r, "audio", jv_str(a, b64, n));
            jv_set(a, r, "audio_mode", str_v(a, way ? way : "continue"));
            free(b64);
        }
    }
    if (rc) { jarena_free(a); return rc; }
    char *body = dump(a, r);
    buf_t got = {0};
    const double t0 = (double)clock_gettime_ms();
    const long st = ask("POST", "/v1/sound-generation", body, NULL, NULL, &got);
    if (st == 200 && got.n > 44 && !memcmp(got.s, "RIFF", 4)) {
        FILE *f = fopen(out, "wb");
        if (!f || fwrite(got.s, 1, got.n, f) != got.n) { fprintf(stderr, "Error: %s could not be written\n", out); rc = 1; }
        if (f) fclose(f);
        if (!rc) {
            unsigned ch = (unsigned char)got.s[22] | (unsigned char)got.s[23] << 8, rate = 0, data = 0;
            memcpy(&rate, got.s + 24, 4), memcpy(&data, got.s + 40, 4);
            printf("a tune of %.2f s written to %s in %.1f s\n", ch && rate ? (double)data / (2.0 * ch * rate) : 0.0, out,
                   ((double)clock_gettime_ms() - t0) / 1000.0);
        }
    } else if (st > 0) {
        jarena *e = jarena_new();
        char why[1024], err[200];
        const jv *v = got.s ? jv_from_json(e, got.s, got.n, err, sizeof(err)) : NULL;
        fprintf(stderr, "Error: %s\n", error_of(v, why, sizeof(why)) ? why : "the server made no tune");
        jarena_free(e);
        rc = 1;
    } else rc = 1;
    free(got.s);
    jarena_free(a);
    return rc;
}

static size_t to_buf(char *p, size_t sz, size_t nm, void *ud) {
    b_add(ud, p, sz * nm);
    return sz * nm;
}

static int no_server(void) {
    fprintf(stderr, "Error: no AIGearbox server answers at %s (start one with: aigearbox serve, or set AIGEARBOX_HOST)\n", host());
    return 1;
}

static int refused(const buf_t *got, const char *what) {
    jarena *e = jarena_new();
    char why[1200], err[160];
    const jv *v = got->n && got->s[0] == '{' ? jv_from_json(e, got->s, got->n, err, sizeof(err)) : NULL;
    fprintf(stderr, "Error: %s\n", error_of(v, why, sizeof(why)) ? why : got->n && got->s[0] == '{' ? got->s : what);
    jarena_free(e);
    return 1;
}

static int write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) {
        if (f) fclose(f);
        fprintf(stderr, "Error: %s could not be written\n", path);
        return 1;
    }
    fclose(f);
    return 0;
}

static int files_of(const jv *v, const char *dir) {
    const jv *fs = v ? jv_get(v, "files") : NULL;
    int rc = 0;
    if (dir && strcmp(dir, ".") != 0) mkdir(dir, 0755);
    for (size_t i = 0; fs && fs->t == J_LIST && i < fs->u.l.n && !rc; i++) {
        const jv *f = fs->u.l.a[i], *b = jv_get(f, "b64");
        const char *name = s_of(f, "name");
        if (!b || b->t != J_STR || !*name || strchr(name, '/')) continue;
        size_t n = 0;
        unsigned char *bytes = bytes_of_b64(b->u.s.s, b->u.s.n, &n);
        char path[4200];
        snprintf(path, sizeof(path), "%s/%s", dir ? dir : ".", name);
        rc = bytes ? write_file(path, bytes, n) : 1;
        if (!rc) printf("%s written (%zu bytes)\n", path, n);
        free(bytes);
    }
    const char *w = s_of(v, "words");
    if (*w) printf("%s\n", w);
    return rc;
}

static int post_for_bytes(const char *path, const char *body, const char *out, const char *what) {
    buf_t got = {0};
    const long st = ask("POST", path, body, NULL, NULL, &got);
    int rc = st < 0 ? 1 : st != 200 ? refused(&got, what) : write_file(out, got.s, got.n);
    if (!rc) printf("%s written (%zu bytes)\n", out, got.n);
    free(got.s);
    return rc;
}

static int cmd_hear(int argc, char **argv) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        fprintf(stderr, "usage: aigearbox hear <model> <recording> [--translate] [--language L] [--format json|text|srt|vtt|verbose_json]\n"
                        "       a recording written as words (any recording the computer reads); --translate writes it in English\n");
        return 2;
    }
    const char *lang = NULL, *fmt = "json";
    int translate = 0;
    for (int i = 4; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(argv[i], "--translate")) translate = 1;
        else if (!strcmp(argv[i], "--language") && v) lang = v, i++;
        else if (!strcmp(argv[i], "--format") && v) fmt = v, i++;
        else { fprintf(stderr, "Error: %s is not an option of hear\n", argv[i]); return 2; }
    }
    if (access(argv[3], R_OK) != 0) { fprintf(stderr, "Error: %s could not be read\n", argv[3]); return 1; }
    CURL *c = curl_easy_init();
    curl_mime *m = curl_mime_init(c);
    curl_mimepart *p = curl_mime_addpart(m);
    curl_mime_name(p, "file");
    curl_mime_filedata(p, argv[3]);
    p = curl_mime_addpart(m), curl_mime_name(p, "model"), curl_mime_data(p, argv[2], CURL_ZERO_TERMINATED);
    p = curl_mime_addpart(m), curl_mime_name(p, "response_format"), curl_mime_data(p, fmt, CURL_ZERO_TERMINATED);
    if (lang) p = curl_mime_addpart(m), curl_mime_name(p, "language"), curl_mime_data(p, lang, CURL_ZERO_TERMINATED);
    char url[1200];
    snprintf(url, sizeof(url), "%s%s", host(), translate ? "/v1/audio/translations" : "/v1/audio/transcriptions");
    buf_t got = {0};
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_MIMEPOST, m);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_buf);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &got);
    long st = -1;
    if (curl_easy_perform(c) == CURLE_OK) curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
    curl_mime_free(m);
    curl_easy_cleanup(c);
    int rc = 0;
    if (st < 0) rc = no_server();
    else if (st != 200) rc = refused(&got, "the server heard nothing");
    else if (!strcmp(fmt, "json")) {
        jarena *a = jarena_new();
        char err[160];
        const jv *v = got.n ? jv_from_json(a, got.s, got.n, err, sizeof(err)) : NULL;
        printf("%s\n", s_of(v, "text"));
        jarena_free(a);
    } else if (got.n) {
        fwrite(got.s, 1, got.n, stdout);
        if (got.s[got.n - 1] != '\n') printf("\n");
    }
    free(got.s);
    return rc;
}

static int cmd_speak(int argc, char **argv) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        fprintf(stderr, "usage: aigearbox speak <model> <words> [--voice V] [--speed S] [--language L] [--seed S] [--format wav|mp3|opus|aac|flac|pcm] "
                        "[-o FILE]\n       the words said aloud, written as a sound file (speech.wav when -o is not given)\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    jv_set(a, r, "input", str_v(a, argv[3]));
    const char *fmt = "wav", *out = NULL;
    for (int i = 4; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "Error: %s needs a value\n", argv[i]); jarena_free(a); return 2; }
        if (!strcmp(argv[i], "--voice")) jv_set(a, r, "voice", str_v(a, v));
        else if (!strcmp(argv[i], "--speed")) jv_set(a, r, "speed", jv_float(a, atof(v)));
        else if (!strcmp(argv[i], "--language")) jv_set(a, r, "language", str_v(a, v));
        else if (!strcmp(argv[i], "--seed")) jv_set(a, r, "seed", jv_int(a, atoll(v)));
        else if (!strcmp(argv[i], "--format")) fmt = v;
        else if (!strcmp(argv[i], "-o")) out = v;
        else { fprintf(stderr, "Error: %s is not an option of speak\n", argv[i]); jarena_free(a); return 2; }
        i++;
    }
    jv_set(a, r, "response_format", str_v(a, fmt));
    char name[64];
    snprintf(name, sizeof(name), "speech.%s", fmt);
    const int rc = post_for_bytes("/v1/audio/speech", dump(a, r), out ? out : name, "the server said nothing");
    jarena_free(a);
    return rc;
}

static int cmd_voices(int argc, char **argv) {
    const int make = argc == 7 && !strcmp(argv[3], "make"), rm = argc == 5 && !strcmp(argv[3], "rm");
    if (argc < 3 || argv[2][0] == '-' || (argc > 3 && !make && !rm)) {
        fprintf(stderr, "usage: aigearbox voices <model> | voices <model> make <name> <recording> \"<what the recording says>\" | voices <model> rm <name>\n"
                        "       the voices a speaking model has made from recordings; speak says one with --voice <name>\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *v = NULL;
    char path[2600];
    int rc;
    if (make) {
        size_t n = 0;
        char *b64 = b64_of_file(argv[5], &n);
        if (!b64) { fprintf(stderr, "Error: %s could not be read\n", argv[5]); jarena_free(a); return 1; }
        jv *r = jv_map(a);
        jv_set(a, r, "model", str_v(a, argv[2]));
        jv_set(a, r, "name", str_v(a, argv[4]));
        jv_set(a, r, "ref_text", str_v(a, argv[6]));
        jv_set(a, r, "wav_b64", jv_str(a, b64, n));
        rc = ask_json(a, "POST", "/v1/audio/voices", dump(a, r), &v);
        free(b64);
        if (!rc) printf("the voice %s is made\n", argv[4]);
    } else if (rm) {
        char q[1200];
        model_path(q, sizeof(q), "?model=", argv[2]);
        model_path(path, sizeof(path), "/v1/audio/voices/", argv[4]);
        strncat(path, q, sizeof(path) - strlen(path) - 1);
        rc = ask_json(a, "DELETE", path, NULL, &v);
        if (!rc) printf("the voice %s is removed\n", argv[4]);
    } else {
        model_path(path, sizeof(path), "/v1/audio/voices?model=", argv[2]);
        rc = ask_json(a, "GET", path, NULL, &v);
        const jv *l = rc ? NULL : jv_get(v, "voices");
        for (size_t i = 0; l && l->t == J_LIST && i < l->u.l.n; i++) {
            const jv *one = l->u.l.a[i];
            printf("%s\n", one->t == J_STR ? one->u.s.s : s_of(one, "name"));
        }
        if (!rc && (!l || l->t != J_LIST || !l->u.l.n)) printf("no voice of its own yet\n");
    }
    jarena_free(a);
    return rc;
}

static int cmd_paint(int argc, char **argv) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        fprintf(stderr, "usage: aigearbox paint <model> <words> [--size WxH] [--seed S] [--steps N] [--picture FILE]... [-o FILE]\n"
                        "       a picture from the words, as a PNG (picture.png when -o is not given); --picture makes it from a picture of yours\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a), *images = jv_list(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    jv_set(a, r, "prompt", str_v(a, argv[3]));
    jv_set(a, r, "response_format", str_v(a, "b64_json"));
    jv_set(a, r, "n", jv_int(a, 1));
    const char *out = "picture.png";
    int rc = 0;
    for (int i = 4; i < argc && !rc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "Error: %s needs a value\n", argv[i]); rc = 2; break; }
        if (!strcmp(argv[i], "--size")) jv_set(a, r, "size", str_v(a, v));
        else if (!strcmp(argv[i], "--seed")) jv_set(a, r, "seed", jv_int(a, atoll(v)));
        else if (!strcmp(argv[i], "--steps")) jv_set(a, r, "step", jv_int(a, atoll(v)));
        else if (!strcmp(argv[i], "-o")) out = v;
        else if (!strcmp(argv[i], "--picture")) {
            size_t n = 0;
            char *b64 = b64_of_file(v, &n);
            if (!b64) { fprintf(stderr, "Error: %s could not be read\n", v); rc = 1; break; }
            jv_push(a, images, jv_str(a, b64, n));
            free(b64);
        } else { fprintf(stderr, "Error: %s is not an option of paint\n", argv[i]); rc = 2; break; }
        i++;
    }
    if (!rc && images->u.l.n) jv_set(a, r, "images", images);
    if (!rc) {
        buf_t got = {0};
        const long st = ask("POST", "/v1/images/generations", dump(a, r), NULL, NULL, &got);
        jarena *e = jarena_new();
        char err[160];
        const jv *v = st == 200 && got.n ? jv_from_json(e, got.s, got.n, err, sizeof(err)) : NULL;
        const jv *data = v ? jv_get(v, "data") : NULL, *first = data && data->t == J_LIST && data->u.l.n ? data->u.l.a[0] : NULL;
        const jv *b = first ? jv_get(first, "b64_json") : NULL;
        if (st < 0) rc = 1;
        else if (!b || b->t != J_STR) rc = refused(&got, "the server made no picture");
        else {
            size_t n = 0;
            unsigned char *png = bytes_of_b64(b->u.s.s, b->u.s.n, &n);
            rc = png ? write_file(out, png, n) : 1;
            if (!rc) printf("%s written (%zu bytes)\n", out, n);
            free(png);
        }
        jarena_free(e);
        free(got.s);
    }
    jarena_free(a);
    return rc;
}

static int cmd_separate(int argc, char **argv) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') {
        fprintf(stderr, "usage: aigearbox separate <model> <song> [--parts vocals,drums,bass,other,guitar,piano] [--remove] [-o DIR]\n"
                        "       each part named alone as a WAV (vocals when --parts is not given); --remove gives the song without them\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a), *parts = jv_list(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    const char *dir = ".", *list = "vocals";
    int remove = 0, rc = 0;
    for (int i = 4; i < argc && !rc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(argv[i], "--remove")) remove = 1;
        else if (!strcmp(argv[i], "--parts") && v) list = v, i++;
        else if (!strcmp(argv[i], "-o") && v) dir = v, i++;
        else { fprintf(stderr, "Error: %s is not an option of separate\n", argv[i]); rc = 2; }
    }
    char one[64];
    for (const char *p = list; !rc && *p;) {
        const char *comma = strchr(p, ',');
        const size_t n = comma ? (size_t)(comma - p) : strlen(p);
        snprintf(one, sizeof(one), "%.*s", (int)(n < sizeof(one) - 1 ? n : sizeof(one) - 1), p);
        if (*one) jv_push(a, parts, str_v(a, one));
        p += n + (comma ? 1 : 0);
    }
    size_t n = 0;
    char *b64 = rc ? NULL : b64_of_file(argv[3], &n);
    if (!rc && !b64) { fprintf(stderr, "Error: %s could not be read\n", argv[3]); rc = 1; }
    if (!rc) {
        jv_set(a, r, "audio", jv_str(a, b64, n));
        jv_set(a, r, "way", str_v(a, remove ? "remove" : "pull_out"));
        jv_set(a, r, "parts", parts);
        jv *v = NULL;
        rc = ask_json(a, "POST", "/v1/audio/separate", dump(a, r), &v);
        if (!rc) rc = files_of(v, dir);
    }
    free(b64);
    jarena_free(a);
    return rc;
}

static int cmd_lipsync(int argc, char **argv) {
    if (argc < 5 || argv[2][0] == '-' || argv[3][0] == '-' || argv[4][0] == '-') {
        fprintf(stderr, "usage: aigearbox lipsync <model> <film> <voice> [--face left|right] [--steps N] [--seed S] [-o FILE]\n"
                        "       the shot again with the speaker's lips saying the voice's line, as an MP4 (lipsync.mp4 when -o is not given)\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a);
    jv_set(a, r, "model", str_v(a, argv[2]));
    jv_set(a, r, "response_format", str_v(a, "mp4"));
    const char *out = "lipsync.mp4";
    int rc = 0;
    for (int i = 5; i < argc && !rc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "Error: %s needs a value\n", argv[i]); rc = 2; break; }
        if (!strcmp(argv[i], "--face")) jv_set(a, r, "face", str_v(a, v));
        else if (!strcmp(argv[i], "--steps")) jv_set(a, r, "steps", jv_int(a, atoll(v)));
        else if (!strcmp(argv[i], "--seed")) jv_set(a, r, "seed", jv_int(a, atoll(v)));
        else if (!strcmp(argv[i], "-o")) out = v;
        else { fprintf(stderr, "Error: %s is not an option of lipsync\n", argv[i]); rc = 2; break; }
        i++;
    }
    size_t nf = 0, nv = 0;
    char *film = rc ? NULL : b64_of_file(argv[3], &nf), *voice = rc ? NULL : b64_of_file(argv[4], &nv);
    if (!rc && (!film || !voice)) { fprintf(stderr, "Error: %s could not be read\n", !film ? argv[3] : argv[4]); rc = 1; }
    if (!rc) {
        jv_set(a, r, "film", jv_str(a, film, nf));
        jv_set(a, r, "voice", jv_str(a, voice, nv));
        rc = post_for_bytes("/v1/video/lip-sync", dump(a, r), out, "the server made no film");
    }
    free(film), free(voice);
    jarena_free(a);
    return rc;
}

static int cmd_embed(int argc, char **argv) {
    const int json = argc == 5 && !strcmp(argv[4], "--json");
    if ((argc != 4 && !json) || argv[2][0] == '-' || argv[3][0] == '-') {
        fprintf(stderr, "usage: aigearbox embed <model> <text> [--json]\n       the text's vector: its size and first numbers, or the whole vector with --json\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a), *v = NULL;
    jv_set(a, r, "model", str_v(a, argv[2]));
    jv_set(a, r, "input", str_v(a, argv[3]));
    int rc = ask_json(a, "POST", "/v1/embeddings", dump(a, r), &v);
    const jv *data = rc ? NULL : jv_get(v, "data"), *first = data && data->t == J_LIST && data->u.l.n ? data->u.l.a[0] : NULL;
    const jv *e = first ? jv_get(first, "embedding") : NULL;
    if (!rc && (!e || e->t != J_LIST)) { fprintf(stderr, "Error: the server gave no vector\n"); rc = 1; }
    if (!rc && json) printf("%s\n", dump(a, e));
    else if (!rc) {
        printf("%zu numbers:", e->u.l.n);
        for (size_t i = 0; i < e->u.l.n && i < 8; i++) {
            const jv *x = e->u.l.a[i];
            printf(" %.5f", x->t == J_FLOAT ? x->u.f : x->t == J_INT ? (double)x->u.i : 0.0);
        }
        printf("%s\n", e->u.l.n > 8 ? " ..." : "");
    }
    jarena_free(a);
    return rc;
}

static int cmd_decide(int argc, char **argv) {
    const int file = argc == 5 && !strcmp(argv[3], "--file");
    if ((argc != 5) || argv[2][0] == '-' || (!file && (argv[3][0] == '-' || argv[4][0] == '-'))) {
        fprintf(stderr, "usage: aigearbox decide <model> \"<what is known>\" \"<a yes or no question>\" | decide <model> --file <request.json>\n"
                        "       the Decision Model's answer; --file sends a whole request: {\"state\", \"questions\": {\"<name>\": {\"type\": "
                        "\"noul\"|\"choice\"|\"score\", \"instructions\", \"criteria\"}}}\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = NULL, *v = NULL;
    if (file) {
        FILE *f = fopen(argv[4], "rb");
        buf_t b = {0};
        char chunk[8192], why[256];
        size_t k;
        while (f && (k = fread(chunk, 1, sizeof(chunk), f)) > 0) b_add(&b, chunk, k);
        if (f) fclose(f);
        r = b.n ? jv_from_json(a, b.s, b.n, why, sizeof(why)) : NULL;
        free(b.s);
        if (!r || r->t != J_MAP) { fprintf(stderr, "Error: %s is not a JSON request\n", argv[4]); jarena_free(a); return 1; }
    } else {
        jv *qs = jv_map(a), *q = jv_map(a);
        r = jv_map(a);
        jv_set(a, r, "state", str_v(a, argv[3]));
        jv_set(a, q, "type", str_v(a, "noul"));
        jv_set(a, q, "instructions", str_v(a, argv[4]));
        jv_set(a, qs, "answer", q);
        jv_set(a, r, "questions", qs);
    }
    jv_set(a, r, "model", str_v(a, argv[2]));
    const int rc = ask_json(a, "POST", "/v1/systemone", dump(a, r), &v);
    const jv *ans = rc ? NULL : jv_get(jv_get(jv_get(v, "answers"), "answer"), "noul");
    if (!rc && ans && (ans->t == J_FLOAT || ans->t == J_INT) && argc == 5 && strcmp(argv[3], "--file") != 0)
        printf("yes, %.0f%% likely\n", 100.0 * (ans->t == J_FLOAT ? ans->u.f : (double)ans->u.i));
    else if (!rc) printf("%s\n", dump(a, v));
    jarena_free(a);
    return rc;
}

static int cmd_tool(int argc, char **argv) {
    if (argc < 3 || argv[2][0] == '-') {
        fprintf(stderr, "usage: aigearbox tool <position> [key=value ...] [--model M] [-o DIR]\n"
                        "       a position's tool run with its arguments (aigearbox tools lists each tool and what it takes); the files it "
                        "makes written into DIR (here when -o is not given)\n");
        return 2;
    }
    jarena *a = jarena_new();
    jv *r = jv_map(a), *v = NULL;
    const char *dir = ".";
    int rc = 0;
    for (int i = 3; i < argc && !rc; i++) {
        const char *eq = strchr(argv[i], '=');
        if (!strcmp(argv[i], "--model") && i + 1 < argc) jv_set(a, r, "model", str_v(a, argv[++i]));
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) dir = argv[++i];
        else if (eq && eq > argv[i] && eq - argv[i] < 128) {
            char key[128];
            snprintf(key, sizeof(key), "%.*s", (int)(eq - argv[i]), argv[i]);
            jv_set(a, r, key, typed(a, eq + 1));
        }
        else { fprintf(stderr, "Error: %s is neither key=value nor an option of tool\n", argv[i]); rc = 2; }
    }
    char path[300];
    snprintf(path, sizeof(path), "/aigearbox/run/%s", argv[2]);
    if (!rc) rc = ask_json(a, "POST", path, dump(a, r), &v);
    if (!rc) rc = files_of(v, dir);
    jarena_free(a);
    return rc;
}

static int cmd_limitations(int argc, char **argv) {
    if (argc > 3) { fprintf(stderr, "usage: aigearbox limitations [model]\n"); return 2; }
    jarena *a = jarena_new();
    jv *v = NULL;
    const int rc = ask_json(a, "GET", "/aigearbox/limitations", NULL, &v);
    const jv *ms = rc ? NULL : jv_get(v, "models");
    int shown = 0;
    for (size_t i = 0; ms && ms->t == J_LIST && i < ms->u.l.n; i++) {
        const jv *m = ms->u.l.a[i];
        if (argc == 3 && strcmp(s_of(m, "model"), argv[2]) != 0 && strcmp(s_of(m, "title"), argv[2]) != 0) continue;
        printf("%s%s (%s)\n", shown++ ? "\n" : "", s_of(m, "title"), s_of(m, "model"));
        const char *keys[2] = {"can", "limitations"}, *heads[2] = {"  it can:", "  it is not good at:"};
        for (int k = 0; k < 2; k++) {
            const jv *l = jv_get(m, keys[k]);
            if (!l || l->t != J_LIST || !l->u.l.n) continue;
            printf("%s\n", heads[k]);
            for (size_t j = 0; j < l->u.l.n; j++)
                if (l->u.l.a[j]->t == J_STR) printf("    - %s\n", l->u.l.a[j]->u.s.s);
        }
    }
    if (!rc && !shown) printf(argc == 3 ? "no model of that name on this computer\n" : "no model on this computer yet\n");
    jarena_free(a);
    return rc;
}

static int cmd_version(int argc, char **argv) {
    (void)argv;
    if (argc != 2) { fprintf(stderr, "usage: aigearbox version\n"); return 2; }
    jarena *a = jarena_new();
    jv *v = NULL;
    const int rc = ask_json(a, "GET", "/aigearbox/version", NULL, &v);
    if (!rc) printf("AIGearbox %s, the server at %s\n", s_of(v, "version"), host());
    jarena_free(a);
    return rc;
}

int ag_cli_server_up(void) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *c = curl_easy_init();
    char url[1200];
    snprintf(url, sizeof(url), "%s/aigearbox/version", host());
    buf_t got = {0};
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 3L);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_buf);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &got);
    long st = -1;
    if (curl_easy_perform(c) == CURLE_OK) curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
    curl_easy_cleanup(c);
    curl_global_cleanup();
    free(got.s);
    return st == 200;
}

const char *ag_cli_host(void) { return host(); }

int ag_cli_client(int argc, char **argv) {
    static const struct { const char *name; int (*fn)(int, char **); } cmds[] = {
        {"run", cmd_run}, {"load", cmd_load}, {"pull", cmd_pull}, {"show", cmd_show}, {"stop", cmd_stop}, {"rm", cmd_rm},
        {"cp", cmd_cp}, {"card", cmd_card}, {"create", cmd_create}, {"test", cmd_test}, {"mosaic", cmd_mosaic}, {"positions", cmd_positions}, {"position", cmd_positions}, {"tools", cmd_tools}, {"requests", cmd_requests}, {"licences", cmd_licences}, {"licence", cmd_licences}, {"agent", cmd_agent},
        {"compose", cmd_compose}, {"film", cmd_film}, {"unload", cmd_stop}, {"hear", cmd_hear}, {"speak", cmd_speak}, {"voices", cmd_voices},
        {"paint", cmd_paint}, {"separate", cmd_separate}, {"lipsync", cmd_lipsync}, {"embed", cmd_embed}, {"decide", cmd_decide}, {"tool", cmd_tool},
        {"limitations", cmd_limitations}, {"version", cmd_version}};
    if (argc < 2) return -1;
    if (!strcmp(argv[1], "list") || !strcmp(argv[1], "ls")) return cmd_list();
    if (!strcmp(argv[1], "ps")) return cmd_ps();
    for (size_t i = 0; i < sizeof(cmds) / sizeof(*cmds); i++)
        if (!strcmp(argv[1], cmds[i].name)) {
            curl_global_init(CURL_GLOBAL_DEFAULT);
            const int rc = cmds[i].fn(argc, argv);
            curl_global_cleanup();
            return rc;
        }
    return -1;
}
