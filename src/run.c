#include "run.h"

#include "aigearbox/http.h"

#include <curl/curl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

#define S(a, s) jv_str(a, s, strlen(s))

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

static _Thread_local int asker = -1;
void ag_run_for(int fd) { asker = fd; }
typedef struct { int whose; volatile int ours, over; pthread_t th; } passed_on_t;
static int our_socket(void *ud, curl_socket_t s, curlsocktype t) {
    (void)t;
    ((passed_on_t *)ud)->ours = (int)s;
    return CURL_SOCKOPT_OK;
}
static void *pass_on(void *arg) {
    passed_on_t *p = arg;
    while (!p->over) {
        if (p->ours >= 0 && ag_http_hung_up(p->whose)) { shutdown(p->ours, SHUT_RDWR); break; }
        struct timespec t = {0, 200000000};
        nanosleep(&t, NULL);
    }
    return NULL;
}

static long ask(const char *base, const char *path, const char *json, size_t jn, curl_mime *form, buf_t *out, char *ctype, size_t ctn,
                CURL *c) {
    char url[1400];
    snprintf(url, sizeof(url), "%s%s", base, path);
    struct curl_slist *h = json ? curl_slist_append(NULL, "Content-Type: application/json") : NULL;
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_POST, 1L);
    if (json) curl_easy_setopt(c, CURLOPT_POSTFIELDS, json), curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, (long)jn);
    if (form) curl_easy_setopt(c, CURLOPT_MIMEPOST, form);
    if (h) curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_buf);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, out);
    passed_on_t po = {.whose = asker, .ours = -1};
    int on = 0;
    if (po.whose >= 0) {
        curl_easy_setopt(c, CURLOPT_FRESH_CONNECT, 1L), curl_easy_setopt(c, CURLOPT_FORBID_REUSE, 1L);
        curl_easy_setopt(c, CURLOPT_SOCKOPTFUNCTION, our_socket), curl_easy_setopt(c, CURLOPT_SOCKOPTDATA, &po);
        on = pthread_create(&po.th, NULL, pass_on, &po) == 0;
    }
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 10800L);
    long st = -1;
    const CURLcode said = curl_easy_perform(c);
    po.over = 1;
    if (on) pthread_join(po.th, NULL);
    if (said == CURLE_OK) {
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
        char *ct = NULL;
        curl_easy_getinfo(c, CURLINFO_CONTENT_TYPE, &ct);
        snprintf(ctype, ctn, "%s", ct ? ct : "");
    }
    curl_slist_free_all(h);
    return st;
}

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static char *b64_encode(const unsigned char *d, size_t n, size_t *on) {
    char *o = malloc(4 * ((n + 2) / 3) + 1), *p = o;
    for (size_t i = 0; i < n; i += 3) {
        const unsigned v = (unsigned)d[i] << 16 | (i + 1 < n ? (unsigned)d[i + 1] << 8 : 0) | (i + 2 < n ? d[i + 2] : 0);
        *p++ = B64[v >> 18 & 63], *p++ = B64[v >> 12 & 63], *p++ = i + 1 < n ? B64[v >> 6 & 63] : '=', *p++ = i + 2 < n ? B64[v & 63] : '=';
    }
    *p = 0, *on = (size_t)(p - o);
    return o;
}
static unsigned char *b64_decode(const char *s, size_t n, size_t *on) {
    unsigned char *o = malloc(n / 4 * 3 + 3);
    size_t k = 0;
    unsigned v = 0;
    int bits = 0;
    for (size_t i = 0; i < n; i++) {
        const char *q = strchr(B64, s[i]);
        if (!q || !s[i]) continue;
        v = v << 6 | (unsigned)(q - B64), bits += 6;
        if (bits >= 8) bits -= 8, o[k++] = (unsigned char)(v >> bits & 255);
    }
    *on = k;
    return o;
}

static const jv *arg(const jv *args, const char *k) { return args && args->t == J_MAP ? jv_get(args, k) : NULL; }
static int str_arg(const jv *args, const char *k, const char **s, size_t *n) {
    const jv *v = arg(args, k);
    if (!v || v->t != J_STR || !v->u.s.n) return 0;
    *s = v->u.s.s, *n = v->u.s.n;
    return 1;
}
static int num_arg(const jv *args, const char *k, double *d) {
    const jv *v = arg(args, k);
    if (!v) return 0;
    if (v->t == J_INT) { *d = (double)v->u.i; return 1; }
    if (v->t == J_FLOAT) { *d = v->u.f; return 1; }
    return 0;
}
static void copy_arg(jarena *a, jv *to, const char *as, const jv *args, const char *k) {
    const jv *v = arg(args, k);
    if (v && v->t != J_NONE) jv_set(a, to, as, jv_copy(a, v));
}

static void file_of(jarena *a, jv *files, const char *kind, const char *mime, const char *name, const char *b64, size_t bn) {
    jv *f = jv_map(a);
    jv_set(a, f, "kind", S(a, kind));
    jv_set(a, f, "mime", S(a, mime));
    jv_set(a, f, "name", S(a, name));
    jv_set(a, f, "b64", jv_str(a, b64, bn));
    jv_push(a, files, f);
}

static void refusal(jarena *a, const buf_t *b, long st, char *why, size_t why_len) {
    char w[256];
    jv *r = b->s ? jv_from_json(a, b->s, b->n, w, sizeof(w)) : NULL;
    const jv *e = r && r->t == J_MAP ? jv_get(r, "error") : NULL;
    const jv *m = e && e->t == J_MAP ? jv_get(e, "message") : e;
    if (m && m->t == J_STR) say(why, why_len, "%.*s", (int)m->u.s.n, m->u.s.s);
    else say(why, why_len, "the engine answered %ld%s%.300s", st, b->s ? ": " : "", b->s ? b->s : "");
}

int ag_run_tool(const char *base, const char *position, const char *model, const char *kind, const jv *args, jarena *a, jv **out,
                char **film, size_t *film_len, char *why, size_t why_len) {
    if (args && args->t != J_MAP) { say(why, why_len, "a tool's arguments are a JSON object"); return 400; }
    const char *s = NULL;
    size_t n = 0;
    jv *body = jv_map(a);
    const char *path = NULL, *made = NULL, *made_mime = NULL, *ext = NULL;
    curl_mime *form = NULL;
    CURL *c = curl_easy_init();
    if (!c) { say(why, why_len, "the engine could not ask itself"); return 500; }
    int rc = 0;
    unsigned char *rec = NULL;

    if (!strcmp(kind, "composes") || !strcmp(kind, "paints") || !strcmp(kind, "films") || !strcmp(kind, "lipsyncs")) copy_arg(a, body, "more", args, "more");
    if (!strcmp(kind, "composes")) {
        copy_arg(a, body, "style", args, "style_from");
        if (!str_arg(args, "prompt", &s, &n)) { say(why, why_len, "prompt is what the music is, and it is needed"); rc = 400; goto done; }
        path = "/v1/sound-generation", made = "audio", made_mime = "audio/wav", ext = "wav";
        jv_set(a, body, "model_id", S(a, model));
        const char *ly = NULL;
        size_t lyn = 0;
        const int sung = str_arg(args, "lyrics", &ly, &lyn);
        double secs = 0;
        const int has_secs = num_arg(args, "seconds", &secs);
        if (has_secs) secs = secs < 1 ? 1 : secs > 600 ? 600 : round(secs);
        if (arg(args, "pieces")) {
            if (arg(args, "from_file")) { say(why, why_len, "give from_file (one piece worked on) or pieces (several joined), not both"); rc = 400; goto done; }
            jv_set(a, body, "text", jv_str(a, s, n));
            copy_arg(a, body, "pieces", args, "pieces");
            copy_arg(a, body, "gap_seconds", args, "gap_seconds");
            if (sung) jv_set(a, body, "lyrics", jv_str(a, ly, lyn));
        } else if (str_arg(args, "from_file", &s, &n)) {
            const char *p = NULL;
            size_t pn = 0;
            str_arg(args, "prompt", &p, &pn);
            jv_set(a, body, "text", jv_str(a, p, pn));
            jv_set(a, body, "audio", jv_str(a, s, n));
            const char *mode = "continue";
            size_t mn = 8;
            str_arg(args, "audio_mode", &mode, &mn);
            jv_set(a, body, "audio_mode", jv_str(a, mode, mn));
            if (has_secs) jv_set(a, body, "duration_seconds", jv_float(a, secs));
            double st = 0, fr = 0, to = 0;
            if (num_arg(args, "strength", &st)) jv_set(a, body, "strength", jv_float(a, st < 0 ? 0 : st > 1 ? 1 : st));
            if (mn == 4 && !strncmp(mode, "redo", 4)) {
                if (!num_arg(args, "redo_from", &fr) || !num_arg(args, "redo_to", &to)) { say(why, why_len, "a redo needs redo_from and redo_to, in seconds"); rc = 400; goto done; }
                jv_set(a, body, "from", jv_float(a, fr)), jv_set(a, body, "to", jv_float(a, to));
            }
            copy_arg(a, body, "parts", args, "parts");
            if (sung) jv_set(a, body, "lyrics", jv_str(a, ly, lyn));
        } else if (arg(args, "audio_mode") || arg(args, "parts") || arg(args, "redo_from") || arg(args, "strength")) {
            say(why, why_len, "audio_mode, parts, redo_from and strength work on the person's own piece and need from_file; a new tune is made "
                "from prompt (and lyrics, seconds) alone");
            rc = 400;
            goto done;
        } else if (sung) {
            jv_set(a, body, "caption", jv_str(a, s, n));
            jv_set(a, body, "lyrics", jv_str(a, ly, lyn));
            jv_set(a, body, "think", jv_bool(1));
            jv_set(a, body, "language", S(a, "en")), jv_set(a, body, "vocal_language", S(a, "en"));
            jv_set(a, body, "duration_seconds", jv_float(a, has_secs ? secs : 30));
        } else {
            jv_set(a, body, "text", jv_str(a, s, n));
            jv_set(a, body, "duration_seconds", jv_float(a, has_secs ? secs : 30));
        }
        copy_arg(a, body, "seed", args, "seed");
    } else if (!strcmp(kind, "paints")) {
        if (!str_arg(args, "prompt", &s, &n)) { say(why, why_len, "prompt is what the picture shows, and it is needed"); rc = 400; goto done; }
        path = "/v1/images/generations", made = "picture", made_mime = "image/png", ext = "png";
        jv_set(a, body, "model", S(a, model));
        jv_set(a, body, "prompt", jv_str(a, s, n));
        jv_set(a, body, "response_format", S(a, "b64_json"));
        copy_arg(a, body, "size", args, "size");
        copy_arg(a, body, "images", args, "pictures");
        copy_arg(a, body, "strength", args, "strength");
        copy_arg(a, body, "steps", args, "steps");
        copy_arg(a, body, "seed", args, "seed");
    } else if (!strcmp(kind, "films")) {
        if (!str_arg(args, "prompt", &s, &n)) { say(why, why_len, "prompt is what happens in the clip, and it is needed"); rc = 400; goto done; }
        path = "/video", made = "film", made_mime = "video/mp4", ext = "mp4";
        double secs = 5;
        num_arg(args, "seconds", &secs);
        if (secs < 1 || secs > 300) { say(why, why_len, "seconds is how long the clip is, from 1 to 300 (5 minutes)"); rc = 400; goto done; }
        jv_set(a, body, "model", S(a, model));
        jv_set(a, body, "prompt", jv_str(a, s, n));
        jv_set(a, body, "response_format", S(a, "mp4"));
        jv_set(a, body, "fps", jv_int(a, 24));
        jv_set(a, body, "num_frames", jv_int(a, (long long)(round(secs * 24.0 / 8.0) * 8 + 1)));
        copy_arg(a, body, "width", args, "width");
        copy_arg(a, body, "height", args, "height");
        copy_arg(a, body, "seed", args, "seed");
        copy_arg(a, body, "start_image", args, "picture");
        const jv *ps = arg(args, "pictures"), *at = arg(args, "at");
        if (ps && ps->t == J_LIST && ps->u.l.n) {
            const size_t pn = ps->u.l.n, an = at && at->t == J_LIST ? at->u.l.n : 0;
            if (arg(args, "picture") && arg(args, "picture")->t == J_STR) { say(why, why_len, "give picture (the one it starts from) or pictures (several), not both"); rc = 400; goto done; }
            if (an && an != pn) { say(why, why_len, "at gives a second for each of pictures: %zu pictures, %zu seconds", pn, an); rc = 400; goto done; }
            jv *list = jv_list(a);
            for (size_t i = 0; i < pn; i++) {
                double s_at = pn > 1 ? secs * (double)i / (double)(pn - 1) : 0;
                if (an && at->u.l.a[i]->t == J_INT) s_at = (double)at->u.l.a[i]->u.i;
                else if (an && at->u.l.a[i]->t == J_FLOAT) s_at = at->u.l.a[i]->u.f;
                else if (an) { say(why, why_len, "at is a list of seconds"); rc = 400; goto done; }
                jv *one = jv_map(a);
                jv_set(a, one, "image", jv_copy(a, ps->u.l.a[i]));
                jv_set(a, one, "second", jv_float(a, s_at));
                jv_push(a, list, one);
            }
            jv_set(a, body, "images", list);
        }
    } else if (!strcmp(kind, "speaks")) {
        if (!str_arg(args, "text", &s, &n)) { say(why, why_len, "text is the words to say, and it is needed"); rc = 400; goto done; }
        path = "/v1/audio/speech", made = "audio", made_mime = "audio/wav", ext = "wav";
        jv_set(a, body, "model", S(a, model));
        jv_set(a, body, "input", jv_str(a, s, n));
        copy_arg(a, body, "voice", args, "voice");
        copy_arg(a, body, "language", args, "language");
        jv_set(a, body, "response_format", S(a, "wav"));
    } else if (!strcmp(kind, "hears")) {
        if (!str_arg(args, "recording", &s, &n)) { say(why, why_len, "recording is the person's recording to hear, and it is needed"); rc = 400; goto done; }
        const char *comma = memchr(s, ',', n);
        size_t rn = 0;
        rec = comma ? b64_decode(comma + 1, n - (size_t)(comma + 1 - s), &rn) : b64_decode(s, n, &rn);
        if (!rn) { say(why, why_len, "recording is empty"); rc = 400; goto done; }
        path = "/v1/audio/transcriptions";
        form = curl_mime_init(c);
        curl_mimepart *p = curl_mime_addpart(form);
        curl_mime_name(p, "model"), curl_mime_data(p, model, CURL_ZERO_TERMINATED);
        const char *lang = NULL;
        size_t ln = 0;
        if (str_arg(args, "language", &lang, &ln)) {
            char l[24];
            snprintf(l, sizeof(l), "%.*s", (int)(ln < 20 ? ln : 20), lang);
            p = curl_mime_addpart(form), curl_mime_name(p, "language"), curl_mime_data(p, l, CURL_ZERO_TERMINATED);
        }
        p = curl_mime_addpart(form);
        curl_mime_name(p, "file"), curl_mime_filename(p, "recording"), curl_mime_data(p, (const char *)rec, rn);
    } else if (!strcmp(kind, "separates")) {
        if (!str_arg(args, "song", &s, &n)) { say(why, why_len, "song is the person's own song, and it is needed"); rc = 400; goto done; }
        path = "/v1/audio/separate";
        jv_set(a, body, "model", S(a, model));
        jv_set(a, body, "audio", jv_str(a, s, n));
        copy_arg(a, body, "way", args, "way");
        copy_arg(a, body, "parts", args, "parts");
    } else if (!strcmp(kind, "lipsyncs")) {
        if (!arg(args, "film") || !arg(args, "voice")) { say(why, why_len, "film is the shot and voice the line its speaker says, and both are needed"); rc = 400; goto done; }
        path = "/v1/video/lip-sync", made = "film", made_mime = "video/mp4", ext = "mp4";
        jv_set(a, body, "model", S(a, model));
        jv_set(a, body, "response_format", S(a, "mp4"));
        copy_arg(a, body, "film", args, "film");
        copy_arg(a, body, "voice", args, "voice");
        copy_arg(a, body, "face", args, "face");
        copy_arg(a, body, "steps", args, "steps");
        copy_arg(a, body, "seed", args, "seed");

    } else if (!strcmp(kind, "writes")) {
        if (!str_arg(args, "prompt", &s, &n)) { say(why, why_len, "prompt is what to ask, and it is needed"); rc = 400; goto done; }
        path = "/v1/chat/completions";
        jv *msgs = jv_list(a), *m = jv_map(a);
        jv_set(a, m, "role", S(a, "user"));
        jv_set(a, m, "content", jv_str(a, s, n));
        jv_push(a, msgs, m);
        jv_set(a, body, "model", S(a, model));
        jv_set(a, body, "messages", msgs);
    } else { say(why, why_len, "%s's model is no kind a tool is written for", position); rc = 400; goto done; }

    {
        size_t jn = 0;
        char *json = form ? NULL : jv_dump(a, body, &jn);
        buf_t b = {0};
        char ct[128] = "";
        const long st = ask(base, path, json, jn, form, &b, ct, sizeof(ct), c);
        if (st != 200) {
            refusal(a, &b, st, why, why_len);
            rc = st >= 400 && st < 600 ? (int)st : 502;
            free(b.s);
            goto done;
        }
        if (film && (!strcmp(kind, "films") || !strcmp(kind, "lipsyncs"))) { *film = b.s, *film_len = b.n; goto done; }
        jv *o = jv_map(a), *files = jv_list(a);
        jv_set(a, o, "position", S(a, position));
        jv_set(a, o, "model", S(a, model));
        char w[256], name[96];
        if (made && strstr(ct, "json") == NULL) {
            size_t bn = 0;
            char *b64 = b64_encode((const unsigned char *)b.s, b.n, &bn);
            snprintf(name, sizeof(name), "%s.%s", position, strstr(ct, "mpeg") ? "mp3" : ext);
            file_of(a, files, made, ct[0] ? ct : made_mime, name, b64, bn);
            free(b64);
        } else {
            jv *r = jv_from_json(a, b.s ? b.s : "", b.n, w, sizeof(w));
            const jv *data = r && r->t == J_MAP ? jv_get(r, "data") : NULL;
            const jv *parts = r && r->t == J_MAP ? jv_get(r, "files") : NULL;
            const jv *text = r && r->t == J_MAP ? jv_get(r, "text") : NULL;
            const jv *ch = r && r->t == J_MAP ? jv_get(r, "choices") : NULL;
            if (data && data->t == J_LIST && made) {
                for (size_t i = 0; i < data->u.l.n; i++) {
                    const jv *b64 = data->u.l.a[i]->t == J_MAP ? jv_get(data->u.l.a[i], "b64_json") : NULL;
                    if (!b64 || b64->t != J_STR) continue;
                    snprintf(name, sizeof(name), "%s%s%zu.%s", position, data->u.l.n > 1 ? "-" : "", data->u.l.n > 1 ? i + 1 : 0, ext);
                    if (data->u.l.n == 1) snprintf(name, sizeof(name), "%s.%s", position, ext);
                    file_of(a, files, made, made_mime, name, b64->u.s.s, b64->u.s.n);
                }
            } else if (parts && parts->t == J_LIST) {
                for (size_t i = 0; i < parts->u.l.n; i++) jv_push(a, files, jv_copy(a, parts->u.l.a[i]));
            }
            if (text && text->t == J_STR) jv_set(a, o, "words", jv_copy(a, text));
            if (ch && ch->t == J_LIST && ch->u.l.n && ch->u.l.a[0]->t == J_MAP) {
                const jv *msg = jv_get(ch->u.l.a[0], "message");
                const jv *ct2 = msg && msg->t == J_MAP ? jv_get(msg, "content") : NULL;
                if (ct2 && ct2->t == J_STR) jv_set(a, o, "words", jv_copy(a, ct2));
            }
            const jv *said = r && r->t == J_MAP ? jv_get(r, "words") : NULL;
            if (said && said->t == J_STR) jv_set(a, o, "words", jv_copy(a, said));
        }
        jv_set(a, o, "files", files);
        *out = o;
        free(b.s);
    }
done:
    if (form) curl_mime_free(form);
    curl_easy_cleanup(c);
    free(rec);
    return rc;
}

static long get_json(const char *base, const char *path, jarena *a, jv **got, buf_t *b) {
    CURL *c = curl_easy_init();
    if (!c) return -1;
    char url[1400], w[256];
    snprintf(url, sizeof(url), "%s%s", base, path);
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_buf);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, b);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 120L);
    long st = -1;
    if (curl_easy_perform(c) == CURLE_OK) curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
    curl_easy_cleanup(c);
    *got = b->s ? jv_from_json(a, b->s, b->n, w, sizeof(w)) : NULL;
    return st;
}

static long ask_json(const char *base, const char *path, jarena *a, const jv *body, jv **got, buf_t *b) {
    CURL *c = curl_easy_init();
    if (!c) return -1;
    size_t jn = 0;
    char *json = jv_dump(a, body, &jn), ct[128] = "", w[256];
    const long st = ask(base, path, json, jn, NULL, b, ct, sizeof(ct), c);
    curl_easy_cleanup(c);
    *got = b->s ? jv_from_json(a, b->s, b->n, w, sizeof(w)) : NULL;
    return st;
}

int ag_run_clone(const char *base, const char *position, const char *model, const char *title, const char *hearer, const jv *args, jarena *a,
                 jv **out, char *why, size_t why_len) {
    if (args && args->t != J_MAP) { say(why, why_len, "a tool's arguments are a JSON object"); return 400; }
    const char *s = NULL, *nm = NULL, *wd = NULL;
    size_t n = 0, nn = 0, wn = 0;
    if (!str_arg(args, "recording", &s, &n)) { say(why, why_len, "recording is the person's recording of the voice, and it is needed"); return 400; }
    if (!str_arg(args, "name", &nm, &nn)) { say(why, why_len, "name is the voice's name (letters, digits, - and _), and it is needed"); return 400; }
    const int given = str_arg(args, "words", &wd, &wn);
    const char *comma = memchr(s, ',', n);
    const char *b64 = comma ? comma + 1 : s;
    const size_t b64n = comma ? n - (size_t)(comma + 1 - s) : n;
    const char *who = title && *title ? title : model;
    double until = 0, all = 0;
    char *heard = NULL;
    int rc = 0;
    if (!given) {
        jv *fb = jv_map(a), *fit = NULL;
        jv_set(a, fb, "model", S(a, model)), jv_set(a, fb, "fit", jv_bool(1)), jv_set(a, fb, "wav_b64", jv_str(a, b64, b64n));
        buf_t b = {0};
        long st = ask_json(base, "/v1/audio/voices", a, fb, &fit, &b);
        if (st != 200 || !fit || fit->t != J_MAP) { refusal(a, &b, st, why, why_len); free(b.s); return st >= 400 && st < 600 ? (int)st : 502; }
        free(b.s);
        const jv *u = jv_get(fit, "until_s"), *sec = jv_get(fit, "seconds"), *cut = jv_get(fit, "wav_b64"), *was_cut = jv_get(fit, "cut");
        until = u && u->t == J_FLOAT ? u->u.f : u && u->t == J_INT ? (double)u->u.i : 0;
        all = sec && sec->t == J_FLOAT ? sec->u.f : sec && sec->t == J_INT ? (double)sec->u.i : 0;
        if (!(was_cut && was_cut->t == J_BOOL && was_cut->u.b)) until = 0;
        if (!hearer || !*hearer) {
            say(why, why_len, "this device has no hearing model to hear what is said in the recording; give it in words");
            return 400;
        }
        if (!cut || cut->t != J_STR || !cut->u.s.n) { say(why, why_len, "the recording could not be fitted for a voice"); return 500; }
        size_t rn = 0;
        unsigned char *rec = b64_decode(cut->u.s.s, cut->u.s.n, &rn);
        CURL *c = curl_easy_init();
        curl_mime *form = c ? curl_mime_init(c) : NULL;
        if (!c || !form || !rn) { free(rec); if (form) curl_mime_free(form); if (c) curl_easy_cleanup(c); say(why, why_len, "the recording could not be heard"); return 500; }
        curl_mimepart *p = curl_mime_addpart(form);
        curl_mime_name(p, "model"), curl_mime_data(p, hearer, CURL_ZERO_TERMINATED);
        p = curl_mime_addpart(form);
        curl_mime_name(p, "file"), curl_mime_filename(p, "recording.wav"), curl_mime_data(p, (const char *)rec, rn);
        buf_t hb = {0};
        char ct[128] = "", w[256];
        st = ask(base, "/v1/audio/transcriptions", NULL, 0, form, &hb, ct, sizeof(ct), c);
        curl_mime_free(form), curl_easy_cleanup(c), free(rec);
        jv *h = hb.s ? jv_from_json(a, hb.s, hb.n, w, sizeof(w)) : NULL;
        const jv *t = h && h->t == J_MAP ? jv_get(h, "text") : NULL;
        if (st != 200 || !t || t->t != J_STR || !t->u.s.n) {
            refusal(a, &hb, st, why, why_len);
            free(hb.s);
            snprintf(why + strlen(why), why_len - strlen(why), "; the words said in it could not be heard, give them in words");
            return st >= 400 && st < 600 ? (int)st : 502;
        }
        heard = strndup(t->u.s.s, t->u.s.n);
        free(hb.s);
        wd = heard, wn = strlen(heard);
        while (wn && (*wd == ' ')) wd++, wn--;
    }
    {
        jv *mb = jv_map(a), *made = NULL;
        jv_set(a, mb, "model", S(a, model)), jv_set(a, mb, "name", jv_str(a, nm, nn)), jv_set(a, mb, "ref_text", jv_str(a, wd, wn));
        jv_set(a, mb, "wav_b64", jv_str(a, b64, b64n));
        if (until > 0) jv_set(a, mb, "until_s", jv_float(a, until));
        buf_t b = {0};
        const long st = ask_json(base, "/v1/audio/voices", a, mb, &made, &b);
        if (st != 200) { refusal(a, &b, st, why, why_len); free(b.s); rc = st >= 400 && st < 600 ? (int)st : 502; goto done; }
        free(b.s);
        char words[2600];
        snprintf(words, sizeof(words), "The voice %.*s is made on %s%s%s and kept on this device. What it says: \"%.*s\". To speak in it: speak with "
                 "voice %.*s and model %s.", (int)nn, nm, who, until > 0 ? ", from the recording's first " : "",
                 until > 0 ? "" : "", (int)(wn > 600 ? 600 : wn), wd, (int)nn, nm, who);
        if (until > 0) {
            snprintf(words, sizeof(words), "The voice %.*s is made on %s from the recording's first %.1f s of %.1f s (cut where its speaker pauses, "
                     "a voice is best made of up to 10 s) and kept on this device. What it says: \"%.*s\". To speak in it: speak with voice "
                     "%.*s and model %s.", (int)nn, nm, who, until, all, (int)(wn > 600 ? 600 : wn), wd, (int)nn, nm, who);
        }
        char at[600], esc[256];
        CURL *ec = curl_easy_init();
        char *qn = ec ? curl_easy_escape(ec, nm, (int)nn) : NULL, *qm = ec ? curl_easy_escape(ec, model, 0) : NULL;
        snprintf(esc, sizeof(esc), "%s", qn ? qn : "");
        snprintf(at, sizeof(at), "/v1/audio/voices/%s?model=%s", esc, qm ? qm : "");
        if (qn) curl_free(qn);
        if (qm) curl_free(qm);
        if (ec) curl_easy_cleanup(ec);
        jv *ex = NULL;
        buf_t eb = {0};
        const long est = get_json(base, at, a, &ex, &eb);
        const jv *vb = ex && ex->t == J_MAP ? jv_get(ex, "voice_b64") : NULL;
        if (est != 200 || !vb || vb->t != J_STR || !vb->u.s.n) {
            refusal(a, &eb, est, why, why_len);
            free(eb.s);
            rc = est >= 400 && est < 600 ? (int)est : 502;
            goto done;
        }
        free(eb.s);
        jv *o = jv_map(a), *files = jv_list(a);
        char fname[96];
        snprintf(fname, sizeof(fname), "%.*s.voice", (int)(nn > 60 ? 60 : nn), nm);
        file_of(a, files, "voice", "application/json", fname, vb->u.s.s, vb->u.s.n);
        jv_set(a, o, "position", S(a, position));
        jv_set(a, o, "model", S(a, model));
        jv_set(a, o, "voice", jv_str(a, nm, nn));
        jv_set(a, o, "files", files);
        jv_set(a, o, "words", S(a, words));
        *out = o;
    }
done:
    free(heard);
    return rc;
}
