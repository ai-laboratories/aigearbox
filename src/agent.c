#include "aigearbox/agent.h"

#include <curl/curl.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>

#include "jinja.h"

#define ROUNDS 6

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

typedef struct { char *s; size_t n; } buf_t;
static size_t to_buf(void *p, size_t sz, size_t nm, void *ud) {
    buf_t *b = ud;
    const size_t k = sz * nm;
    char *s = realloc(b->s, b->n + k + 1);
    if (!s) return 0;
    memcpy(s + b->n, p, k);
    b->s = s, b->n += k, b->s[b->n] = 0;
    return k;
}

static long ask(const ag_agent_cfg *cfg, const char *method, const char *path, const char *json, curl_mime *form, buf_t *out, char *ctype,
                size_t ctn) {
    CURL *c = curl_easy_init();
    if (!c) return -1;
    char url[1400];
    snprintf(url, sizeof(url), "%s%s", cfg->base, path);
    struct curl_slist *h = json ? curl_slist_append(NULL, "Content-Type: application/json") : NULL;
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_CUSTOMREQUEST, method);
    if (json) curl_easy_setopt(c, CURLOPT_POSTFIELDS, json);
    if (form) curl_easy_setopt(c, CURLOPT_MIMEPOST, form);
    if (h) curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_buf);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, out);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 3600L);
    long st = -1;
    if (curl_easy_perform(c) == CURLE_OK) {
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
        char *ct = NULL;
        curl_easy_getinfo(c, CURLINFO_CONTENT_TYPE, &ct);
        if (ctype && ctn) snprintf(ctype, ctn, "%s", ct ? ct : "");
    }
    if (h) curl_slist_free_all(h);
    curl_easy_cleanup(c);
    return st;
}

static void error_words(jarena *a, const buf_t *b, long st, char *why, size_t n) {
    char w[64];
    const jv *v = b->n ? jv_from_json(a, b->s, b->n, w, sizeof(w)) : NULL;
    const jv *e = v && v->t == J_MAP ? jv_get(v, "error") : NULL;
    if (e && e->t == J_MAP) e = jv_get(e, "message");
    if (e && e->t == J_STR) say(why, n, "%.*s", (int)e->u.s.n, e->u.s.s);
    else say(why, n, "the engine answered %ld", st);
}

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static unsigned char *b64_decode(const char *s, size_t n, size_t *out_n) {
    unsigned char *o = malloc(n / 4 * 3 + 3);
    if (!o) return NULL;
    unsigned v = 0;
    int bits = 0;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        const char *p = strchr(B64, s[i]);
        if (!p || !s[i]) continue;
        v = (v << 6) | (unsigned)(p - B64), bits += 6;
        if (bits >= 8) bits -= 8, o[k++] = (unsigned char)(v >> bits);
    }
    *out_n = k;
    return o;
}
static char *b64_encode(const unsigned char *p, size_t n) {
    char *o = malloc((n + 2) / 3 * 4 + 1);
    if (!o) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i += 3) {
        const unsigned v = (unsigned)p[i] << 16 | (i + 1 < n ? (unsigned)p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        o[k++] = B64[v >> 18 & 63], o[k++] = B64[v >> 12 & 63];
        o[k++] = i + 1 < n ? B64[v >> 6 & 63] : '=', o[k++] = i + 2 < n ? B64[v & 63] : '=';
    }
    o[k] = 0;
    return o;
}

static int save(const ag_agent_cfg *cfg, const char *kind, const char *ext, const unsigned char *p, size_t n, char *path, size_t pn,
                char *why, size_t wn) {
    mkdir(cfg->outputs, 0755);
    char stamp[32];
    const time_t t = time(NULL);
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm);
    static int seq;
    snprintf(path, pn, "%s/%s-%s-%d.%s", cfg->outputs, kind, stamp, ++seq, ext);
    FILE *f = fopen(path, "wb");
    if (!f) { say(why, wn, "%s could not be saved in %s: %s", kind, cfg->outputs, strerror(errno)); return -1; }
    const size_t w = fwrite(p, 1, n, f);
    fclose(f);
    if (w != n) { say(why, wn, "%s could not be written whole", kind); return -1; }
    return 0;
}

typedef struct {
    jarena *a;
    jv *files;
    const ag_agent_cfg *cfg;
} made_t;

static void note_file(made_t *m, const char *path, const char *kind, const unsigned char *p, size_t n) {
    jv *f = jv_map(m->a);
    jv_set(m->a, f, "path", jv_str(m->a, path, strlen(path)));
    jv_set(m->a, f, "kind", jv_str(m->a, kind, strlen(kind)));
    if (m->cfg->with_b64) {
        char *b = b64_encode(p, n);
        if (b) jv_set(m->a, f, "b64_json", jv_str(m->a, b, strlen(b))), free(b);
    }
    jv_push(m->a, m->files, f);
}

static const char *str_of(const jv *v, const char *key, char *out, size_t n, const char *dflt) {
    const jv *s = v ? jv_get(v, key) : NULL;
    if (s && s->t == J_STR) snprintf(out, n, "%.*s", (int)s->u.s.n, s->u.s.s);
    else snprintf(out, n, "%s", dflt);
    return out;
}

static void picture_seen(made_t *m, const unsigned char *png, size_t pn, int main_sees, int vision_set, jv *shown, char *out, size_t on) {
    char *b64 = b64_encode(png, pn);
    if (!b64) return;
    char *url = malloc(strlen(b64) + 32);
    sprintf(url, "data:image/png;base64,%s", b64);
    if (main_sees) {
        jv *part = jv_map(m->a), *iu = jv_map(m->a);
        jv_set(m->a, iu, "url", jv_str(m->a, url, strlen(url)));
        jv_set(m->a, part, "type", jv_str(m->a, "image_url", 9));
        jv_set(m->a, part, "image_url", iu);
        jv_push(m->a, shown, part);
    } else if (vision_set) {
        jv *msg = jv_map(m->a), *content = jv_list(m->a), *t = jv_map(m->a), *img = jv_map(m->a), *iu = jv_map(m->a), *q = jv_map(m->a),
           *msgs = jv_list(m->a);
        jv_set(m->a, t, "type", jv_str(m->a, "text", 4));
        jv_set(m->a, t, "text", jv_str(m->a, "Describe this picture in two short sentences.", 45));
        jv_set(m->a, iu, "url", jv_str(m->a, url, strlen(url)));
        jv_set(m->a, img, "type", jv_str(m->a, "image_url", 9));
        jv_set(m->a, img, "image_url", iu);
        jv_push(m->a, content, t), jv_push(m->a, content, img);
        jv_set(m->a, msg, "role", jv_str(m->a, "user", 4));
        jv_set(m->a, msg, "content", content);
        jv_push(m->a, msgs, msg);
        jv_set(m->a, q, "model", jv_str(m->a, "vision", 6));
        jv_set(m->a, q, "messages", msgs);
        jv_set(m->a, q, "stream", jv_bool(0));
        size_t jn;
        buf_t d = {0};
        if (ask(m->cfg, "POST", "/v1/chat/completions", jv_dump(m->a, q, &jn), NULL, &d, NULL, 0) == 200) {
            char w[64], said[2000];
            const jv *v = jv_from_json(m->a, d.s, d.n, w, sizeof(w)), *ch = v ? jv_get(v, "choices") : NULL;
            const jv *c0 = ch && ch->t == J_LIST && ch->u.l.n ? ch->u.l.a[0] : NULL, *mm = c0 ? jv_get(c0, "message") : NULL;
            str_of(mm, "content", said, sizeof(said), "");
            const size_t n = strlen(out);
            if (said[0]) snprintf(out + n, on - n, " It shows: %s", said);
        }
        free(d.s);
    }
    free(url);
    free(b64);
}

static jv *file_arg(jarena *a, const char *path, char *why, size_t wn) {
    FILE *f = fopen(path, "rb");
    if (!f) { say(why, wn, "%s cannot be read: %s", path, strerror(errno)); return NULL; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = n > 0 && n < 512L * 1024 * 1024 ? malloc((size_t)n) : NULL;
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); say(why, wn, "%s cannot be read whole", path); return NULL; }
    fclose(f);
    const char *dot = strrchr(path, '.'), *ext = dot ? dot + 1 : "";
    const char *mime = !strcasecmp(ext, "png") ? "image/png" : !strcasecmp(ext, "jpg") || !strcasecmp(ext, "jpeg") ? "image/jpeg"
                       : !strcasecmp(ext, "mp3") ? "audio/mpeg" : !strcasecmp(ext, "flac") ? "audio/flac" : !strcasecmp(ext, "ogg") ? "audio/ogg"
                       : "audio/wav";
    char *b64 = b64_encode(b, (size_t)n);
    free(b);
    char *url = malloc(strlen(b64) + 64);
    sprintf(url, "data:%s;base64,%s", mime, b64);
    jv *v = jv_str(a, url, strlen(url));
    free(url), free(b64);
    return v;
}

typedef struct {
    char position[32], name[64];
    jv *tool;
    int models;
} offered_t;

static char *run_tool(made_t *m, const offered_t *o, const jv *args_in, int main_sees, int vision_set, jv *shown) {
    char why[1024], path[2048];
    char *out = malloc(6000);
    out[0] = 0;
    jv *args = args_in && args_in->t == J_MAP ? jv_copy(m->a, args_in) : jv_map(m->a);
    const jv *fn = jv_get(o->tool, "function"), *params = fn ? jv_get(fn, "parameters") : NULL, *props = params ? jv_get(params, "properties") : NULL;
    for (size_t i = 0; props && props->t == J_MAP && i < props->u.m.n; i++) {
        const jv *pk = props->u.m.k[i], *pv = props->u.m.v[i];
        if (!pk || pk->t != J_STR || !pv || pv->t != J_MAP || !jv_get(pv, "x-file")) continue;
        char key[64];
        snprintf(key, sizeof(key), "%.*s", (int)pk->u.s.n, pk->u.s.s);
        const jv *given = jv_get(args, key);
        if (!given || given->t != J_STR || (given->u.s.n > 5 && !strncmp(given->u.s.s, "data:", 5))) continue;
        char fp[2048];
        snprintf(fp, sizeof(fp), "%.*s", (int)given->u.s.n, given->u.s.s);
        jv *data = file_arg(m->a, fp, why, sizeof(why));
        if (!data) { snprintf(out, 6000, "%s", why); return out; }
        jv_set(m->a, args, key, data);
    }
    char door[96];
    snprintf(door, sizeof(door), "/aigearbox/run/%s", o->position);
    size_t jn;
    buf_t b = {0};
    const long st = ask(m->cfg, "POST", door, jv_dump(m->a, args, &jn), NULL, &b, NULL, 0);
    if (st != 200) {
        error_words(m->a, &b, st, why, sizeof(why));
        snprintf(out, 6000, "It could not be done: %s", why);
        free(b.s);
        return out;
    }
    char w[64];
    const jv *v = jv_from_json(m->a, b.s, b.n, w, sizeof(w));
    const jv *files = v ? jv_get(v, "files") : NULL, *words = v ? jv_get(v, "words") : NULL;
    for (size_t i = 0; files && files->t == J_LIST && i < files->u.l.n; i++) {
        const jv *f = files->u.l.a[i];
        char kind[32], name[96];
        str_of(f, "kind", kind, sizeof(kind), "file");
        str_of(f, "name", name, sizeof(name), "file.bin");
        const jv *b64 = jv_get(f, "b64");
        if (!b64 || b64->t != J_STR) continue;
        size_t bn = 0;
        unsigned char *bytes = b64_decode(b64->u.s.s, b64->u.s.n, &bn);
        const char *dot = strrchr(name, '.');
        if (!bytes || save(m->cfg, kind, dot ? dot + 1 : "bin", bytes, bn, path, sizeof(path), why, sizeof(why)) != 0) {
            snprintf(out + strlen(out), 6000 - strlen(out), "%s ", why);
            free(bytes);
            continue;
        }
        note_file(m, path, kind, bytes, bn);
        snprintf(out + strlen(out), 6000 - strlen(out), "The %s is made and saved as %s. ", kind, path);
        if (!strcmp(kind, "picture")) picture_seen(m, bytes, bn, main_sees, vision_set, shown, out, 6000);
        free(bytes);
    }
    if (words && words->t == J_STR) snprintf(out + strlen(out), 6000 - strlen(out), "%.*s", (int)(words->u.s.n < 5000 ? words->u.s.n : 5000), words->u.s.s);
    if (!out[0]) snprintf(out, 6000, "It is done.");
    free(b.s);
    return out;
}

static int offer_tools(made_t *m, jv *tools, offered_t *off, int max) {
    buf_t b = {0};
    char w[256];
    const long st = ask(m->cfg, "GET", "/aigearbox/tools", NULL, NULL, &b, NULL, 0);
    const jv *v = st == 200 ? jv_from_json(m->a, b.s, b.n, w, sizeof(w)) : NULL, *list = v ? jv_get(v, "tools") : NULL;
    free(b.s);
    int n = 0;
    for (size_t i = 0; list && list->t == J_LIST && i < list->u.l.n; i++) {
        const jv *e = list->u.l.a[i], *tool = jv_get(e, "tool");
        char pos[32], model[256], title[300], about[1200];
        str_of(e, "position", pos, sizeof(pos), "");
        str_of(e, "model", model, sizeof(model), "");
        str_of(e, "title", title, sizeof(title), model);
        str_of(e, "about", about, sizeof(about), "");
        if (!tool || !pos[0] || !strcmp(pos, "main") || !strcmp(pos, "internal") || !strcmp(pos, "vision")) continue;
        int k = 0;
        while (k < n && strcmp(off[k].position, pos)) k++;
        if (k == n) {
            if (n >= max) continue;
            snprintf(off[n].position, sizeof(off[n].position), "%s", pos);
            str_of(tool, "name", off[n].name, sizeof(off[n].name), pos);
            jv *t = jv_map(m->a), *f = jv_map(m->a);
            jv_set(m->a, f, "name", jv_str(m->a, off[n].name, strlen(off[n].name)));
            jv_set(m->a, f, "description", jv_copy(m->a, jv_get(tool, "description")));
            jv_set(m->a, f, "parameters", jv_copy(m->a, jv_get(tool, "parameters")));
            jv_set(m->a, t, "type", jv_str(m->a, "function", 8));
            jv_set(m->a, t, "function", f);
            off[n].tool = t, off[n].models = 1;
            jv *choice = jv_map(m->a), *en = jv_list(m->a);
            jv_set(m->a, choice, "type", jv_str(m->a, "string", 6));
            jv_push(m->a, en, jv_str(m->a, model, strlen(model)));
            jv_set(m->a, choice, "enum", en);
            char d[1700];
            snprintf(d, sizeof(d), "which model makes it: %s (%s): %s", model, title, about);
            jv_set(m->a, choice, "description", jv_str(m->a, d, strlen(d)));
            jv_set(m->a, (jv *)jv_get(jv_get(f, "parameters"), "properties"), "model", choice);
            n++;
        } else {
            jv *f = (jv *)jv_get(off[k].tool, "function"), *props = (jv *)jv_get(jv_get(f, "parameters"), "properties");
            jv *choice = (jv *)jv_get(props, "model");
            jv_push(m->a, (jv *)jv_get(choice, "enum"), jv_str(m->a, model, strlen(model)));
            const jv *dd = jv_get(choice, "description");
            char d[4000];
            snprintf(d, sizeof(d), "%.*s; %s (%s): %s", (int)dd->u.s.n, dd->u.s.s, model, title, about);
            jv_set(m->a, choice, "description", jv_str(m->a, d, strlen(d)));
            const jv *more = jv_get(jv_get(tool, "parameters"), "properties");
            for (size_t j = 0; more && more->t == J_MAP && j < more->u.m.n; j++) {
                char key[64];
                snprintf(key, sizeof(key), "%.*s", (int)more->u.m.k[j]->u.s.n, more->u.m.k[j]->u.s.s);
                if (!jv_get(props, key)) jv_set(m->a, props, key, jv_copy(m->a, more->u.m.v[j]));
            }
            off[k].models++;
        }
    }
    for (int k = 0; k < n; k++) {
        jv *props = (jv *)jv_get(jv_get(jv_get(off[k].tool, "function"), "parameters"), "properties");
        if (off[k].models < 2) jv_del(props, "model");
        jv_push(m->a, tools, off[k].tool);
    }
    return n;
}

int ag_agent_hear(const ag_agent_cfg *cfg, const char *path, char **text, char *why, size_t why_len) {
    *text = NULL;
    CURL *c = curl_easy_init();
    if (!c) { say(why, why_len, "no HTTP client"); return -1; }
    curl_mime *form = curl_mime_init(c);
    curl_mimepart *p = curl_mime_addpart(form);
    curl_mime_name(p, "model");
    curl_mime_data(p, "stt", CURL_ZERO_TERMINATED);
    p = curl_mime_addpart(form);
    curl_mime_name(p, "file");
    curl_mime_filedata(p, path);
    buf_t b = {0};
    const long st = ask(cfg, "POST", "/v1/audio/transcriptions", NULL, form, &b, NULL, 0);
    curl_mime_free(form);
    curl_easy_cleanup(c);
    jarena *a = jarena_new();
    int rc = -1;
    if (st != 200) error_words(a, &b, st, why, why_len);
    else {
        char w[64], t[16000];
        const jv *v = jv_from_json(a, b.s, b.n, w, sizeof(w));
        str_of(v, "text", t, sizeof(t), "");
        *text = strdup(t), rc = 0;
    }
    jarena_free(a);
    free(b.s);
    return rc;
}

static int hear_parts(const ag_agent_cfg *cfg, jarena *a, jv *msgs, char *why, size_t wn) {
    for (size_t i = 0; msgs && msgs->t == J_LIST && i < msgs->u.l.n; i++) {
        jv *c = jv_get(msgs->u.l.a[i], "content");
        for (size_t k = 0; c && c->t == J_LIST && k < c->u.l.n; k++) {
            jv *part = c->u.l.a[k];
            char type[32];
            if (strcmp(str_of(part, "type", type, sizeof(type), ""), "input_audio")) continue;
            const jv *ia = jv_get(part, "input_audio"), *d = ia ? jv_get(ia, "data") : NULL;
            if (!d || d->t != J_STR) continue;
            size_t n = 0;
            unsigned char *bytes = b64_decode(d->u.s.s, d->u.s.n, &n);
            char fmt[16], path[2048];
            str_of(ia, "format", fmt, sizeof(fmt), "wav");
            const ag_agent_cfg *cf = cfg;
            if (!bytes || save(cf, "heard", fmt, bytes, n, path, sizeof(path), why, wn) != 0) { free(bytes); return -1; }
            free(bytes);
            char *text = NULL;
            const int rc = ag_agent_hear(cfg, path, &text, why, wn);
            remove(path);
            if (rc != 0) return -1;
            jv *t = jv_map(a);
            jv_set(a, t, "type", jv_str(a, "text", 4));
            jv_set(a, t, "text", jv_str(a, text, strlen(text)));
            c->u.l.a[k] = t;
            free(text);
        }
    }
    return 0;
}

int ag_agent_turn(const ag_agent_cfg *cfg, const char *messages_json, char **answer, char **files, char *why, size_t why_len) {
    *answer = NULL, *files = NULL;
    if (why && why_len) why[0] = 0;
    static int inited;
    if (!inited) curl_global_init(CURL_GLOBAL_DEFAULT), inited = 1;
    jarena *a = jarena_new();
    char w[256];
    jv *in = jv_from_json(a, messages_json, strlen(messages_json), w, sizeof(w));
    if (!in || in->t != J_LIST) { say(why, why_len, "the messages are not a JSON list: %s", w); jarena_free(a); return -1; }
    buf_t pb = {0};
    const long pst = ask(cfg, "GET", "/aigearbox/positions", NULL, NULL, &pb, NULL, 0);
    const jv *pv = pst == 200 ? jv_from_json(a, pb.s, pb.n, w, sizeof(w)) : NULL, *pos = pv ? jv_get(pv, "positions") : NULL;
    free(pb.s);
    char mainm[256], vis[256];
    str_of(pos, "main", mainm, sizeof(mainm), "");
    str_of(pos, "vision", vis, sizeof(vis), "");
    if (!mainm[0]) { say(why, why_len, "no model holds the main position: set one first (aigearbox position main <model>)"); jarena_free(a); return -1; }
    const int main_sees = vis[0] && !strcmp(vis, mainm);
    if (hear_parts(cfg, a, in, why, why_len) != 0) { jarena_free(a); return -1; }
    jv *tools = jv_list(a);
    made_t made = {a, jv_list(a), cfg};
    offered_t off[32];
    const int n_off = offer_tools(&made, tools, off, 32);
    jv *msgs = jv_list(a), *sys = jv_map(a);
    static const char SYS[] = "You are the assistant of this AIGearbox engine, running on the person's own computer. Answer briefly, "
                              "in the person's language. When they ask for something one of your tools makes or does (a picture, a film, "
                              "music, speech, a song's parts), use that tool; a file of theirs is given to a tool by its path on this "
                              "computer; every file a tool makes is saved, and you name each file in your answer.";
    jv_set(a, sys, "role", jv_str(a, "system", 6));
    jv_set(a, sys, "content", jv_str(a, SYS, sizeof(SYS) - 1));
    jv_push(a, msgs, sys);
    for (size_t i = 0; i < in->u.l.n; i++) jv_push(a, msgs, in->u.l.a[i]);
    int rc = -1;
    for (int round = 0; round < ROUNDS; round++) {
        jv *r = jv_map(a);
        jv_set(a, r, "model", jv_str(a, "main", 4));
        jv_set(a, r, "messages", msgs);
        if (tools->u.l.n) jv_set(a, r, "tools", tools);
        jv_set(a, r, "stream", jv_bool(0));
        size_t jn;
        buf_t b = {0};
        const long st = ask(cfg, "POST", "/v1/chat/completions", jv_dump(a, r, &jn), NULL, &b, NULL, 0);
        if (st != 200) { error_words(a, &b, st, why, why_len); free(b.s); break; }
        const jv *v = jv_from_json(a, b.s, b.n, w, sizeof(w)), *ch = v ? jv_get(v, "choices") : NULL;
        free(b.s);
        const jv *c0 = ch && ch->t == J_LIST && ch->u.l.n ? ch->u.l.a[0] : NULL;
        jv *msg = c0 ? jv_get(c0, "message") : NULL;
        const jv *calls = msg ? jv_get(msg, "tool_calls") : NULL;
        if (!msg) { say(why, why_len, "the main position's model gave no answer"); break; }
        if (!calls || calls->t != J_LIST || !calls->u.l.n) {
            char *text = malloc(64000);
            str_of(msg, "content", text, 64000, "");
            *answer = text;
            size_t fn;
            *files = strdup(jv_dump(a, made.files, &fn));
            rc = 0;
            break;
        }
        jv_push(a, msgs, msg);
        jv *shown = jv_list(a);
        for (size_t k = 0; k < calls->u.l.n; k++) {
            const jv *call = calls->u.l.a[k], *fn = jv_get(call, "function");
            char name[64], id[128], argt[16000];
            str_of(fn, "name", name, sizeof(name), "");
            str_of(call, "id", id, sizeof(id), "");
            const jv *aj = fn ? jv_get(fn, "arguments") : NULL;
            const jv *args = aj && aj->t == J_MAP ? aj : NULL;
            if (aj && aj->t == J_STR) snprintf(argt, sizeof(argt), "%.*s", (int)aj->u.s.n, aj->u.s.s), args = jv_from_json(a, argt, strlen(argt), w, sizeof(w));
            const offered_t *o = NULL;
            for (int j = 0; j < n_off && !o; j++)
                if (!strcmp(off[j].name, name)) o = &off[j];
            char *res = o ? run_tool(&made, o, args, main_sees, vis[0] != 0, shown) : strdup("There is no such tool here.");
            jv *tm = jv_map(a);
            jv_set(a, tm, "role", jv_str(a, "tool", 4));
            jv_set(a, tm, "tool_call_id", jv_str(a, id, strlen(id)));
            jv_set(a, tm, "content", jv_str(a, res, strlen(res)));
            jv_push(a, msgs, tm);
            free(res);
        }
        if (shown->u.l.n) {
            jv *um = jv_map(a), *t = jv_map(a), *content = jv_list(a);
            jv_set(a, t, "type", jv_str(a, "text", 4));
            jv_set(a, t, "text", jv_str(a, "Here is what you made.", 22));
            jv_push(a, content, t);
            for (size_t k = 0; k < shown->u.l.n; k++) jv_push(a, content, shown->u.l.a[k]);
            jv_set(a, um, "role", jv_str(a, "user", 4));
            jv_set(a, um, "content", content);
            jv_push(a, msgs, um);
        }
    }
    if (rc != 0 && !why[0]) say(why, why_len, "the conversation took more than %d rounds of tools", ROUNDS);
    jarena_free(a);
    return rc;
}
