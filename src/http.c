#define _GNU_SOURCE
#include "aigearbox/http.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define HEAD_CAP (64 * 1024)
#define BODY_CAP ((size_t)512 * 1024 * 1024)
#define IDLE_S 120

struct ag_http_server {
    int fd;
    ag_http_handler handler;
    void *ud;
    pthread_t th;
    volatile int stop;
};

struct ag_http_res {
    int fd;
    int sent;
    int streaming;
    int gone;
    int keep;
};

typedef struct {
    ag_http_server *srv;
    int fd;
    char peer[64];
} conn_t;

static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static int send_all(ag_http_res *res, const void *p, size_t n) {
    const char *c = p;
    while (n > 0 && !res->gone) {
        const ssize_t k = send(res->fd, c, n, MSG_NOSIGNAL);
        if (k < 0) {
            if (errno == EINTR) continue;
            res->gone = 1;
            return -1;
        }
        c += k;
        n -= (size_t)k;
    }
    return res->gone ? -1 : 0;
}

int ag_http_fd(const ag_http_res *res) { return res ? res->fd : -1; }

int ag_http_hung_up(int fd) {
    struct pollfd p = {.fd = fd, .events = POLLRDHUP};
    return fd >= 0 && poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL));
}

static const char *reason(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

const char *ag_http_header(const ag_http_req *r, const char *name, size_t *len) {
    const size_t nl = strlen(name);
    const char *p = r->headers, *end = r->headers + r->headers_len;
    while (p < end) {
        const char *eol = memchr(p, '\n', (size_t)(end - p));
        if (!eol) eol = end;
        const char *colon = memchr(p, ':', (size_t)(eol - p));
        if (colon && (size_t)(colon - p) == nl && strncasecmp(p, name, nl) == 0) {
            const char *v = colon + 1;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            const char *ve = eol;
            while (ve > v && (ve[-1] == '\r' || ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            if (len) *len = (size_t)(ve - v);
            return v;
        }
        p = eol + 1;
    }
    return NULL;
}

static int header_is(const ag_http_req *r, const char *name, const char *value) {
    size_t n;
    const char *v = ag_http_header(r, name, &n);
    if (!v) return 0;
    const size_t vl = strlen(value);
    for (size_t i = 0; i + vl <= n; i++)
        if (strncasecmp(v + i, value, vl) == 0) return 1;
    return 0;
}

int ag_http_send(ag_http_res *res, int status, const char *content_type, const void *body, size_t len) {
    if (res->sent) return -1;
    res->sent = 1;
    char head[512];
    const int k = snprintf(head, sizeof(head), "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: %s\r\n\r\n",
                           status, reason(status), content_type ? content_type : "application/octet-stream", len,
                           res->keep ? "keep-alive" : "close");
    if (send_all(res, head, (size_t)k) != 0) return -1;
    return len ? send_all(res, body, len) : 0;
}

int ag_http_stream_begin(ag_http_res *res, int status, const char *content_type, const char *extra_headers) {
    if (res->sent) return -1;
    res->sent = res->streaming = 1;
    char head[1024];
    const int k = snprintf(head, sizeof(head), "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n"
                           "Connection: %s\r\n%s\r\n", status, reason(status), content_type ? content_type : "text/event-stream",
                           res->keep ? "keep-alive" : "close", extra_headers ? extra_headers : "");
    return send_all(res, head, (size_t)k);
}

int ag_http_stream_write(ag_http_res *res, const void *data, size_t len) {
    if (!res->streaming || len == 0) return res->gone ? -1 : 0;
    char size[32];
    const int k = snprintf(size, sizeof(size), "%zx\r\n", len);
    if (send_all(res, size, (size_t)k) != 0 || send_all(res, data, len) != 0) return -1;
    return send_all(res, "\r\n", 2);
}

int ag_http_stream_end(ag_http_res *res) {
    if (!res->streaming) return -1;
    res->streaming = 0;
    return send_all(res, "0\r\n\r\n", 5);
}

typedef struct {
    char *b;
    size_t len, cap;
} rbuf_t;

static int rb_fill(int fd, rbuf_t *rb, size_t want) {
    if (rb->len + want > rb->cap) {
        size_t c = rb->cap ? rb->cap : 8192;
        while (c < rb->len + want) c *= 2;
        char *nb = realloc(rb->b, c);
        if (!nb) return -1;
        rb->b = nb;
        rb->cap = c;
    }
    for (;;) {
        const ssize_t k = recv(fd, rb->b + rb->len, rb->cap - rb->len, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        rb->len += (size_t)k;
        return 0;
    }
}

static void rb_take(rbuf_t *rb, size_t n) {
    memmove(rb->b, rb->b + n, rb->len - n);
    rb->len -= n;
}

static const char *find2crlf(const char *b, size_t n) {
    for (size_t i = 0; i + 3 < n; i++)
        if (b[i] == '\r' && b[i + 1] == '\n' && b[i + 2] == '\r' && b[i + 3] == '\n') return b + i;
    return NULL;
}

static int read_chunked(int fd, rbuf_t *rb, char **out, size_t *out_len) {
    size_t cap = 4096, len = 0;
    char *body = malloc(cap + 1);
    if (!body) return -1;
    for (;;) {
        char *eol;
        while (!(eol = memchr(rb->b, '\n', rb->len)))
            if (rb->len > 256 || rb_fill(fd, rb, 4096) != 0) { free(body); return -1; }
        const size_t n = strtoul(rb->b, NULL, 16);
        rb_take(rb, (size_t)(eol - rb->b) + 1);
        if (n == 0) {
            for (;;) {
                while (!(eol = memchr(rb->b, '\n', rb->len)))
                    if (rb_fill(fd, rb, 4096) != 0) { free(body); return -1; }
                const size_t ll = (size_t)(eol - rb->b) + 1;
                const int blank = ll <= 2;
                rb_take(rb, ll);
                if (blank) break;
            }
            body[len] = 0;
            *out = body;
            *out_len = len;
            return 0;
        }
        if (len + n > BODY_CAP) { free(body); return -1; }
        while (rb->len < n + 2)
            if (rb_fill(fd, rb, n + 2 - rb->len) != 0) { free(body); return -1; }
        if (len + n > cap) {
            while (cap < len + n) cap *= 2;
            char *nb = realloc(body, cap + 1);
            if (!nb) { free(body); return -1; }
            body = nb;
        }
        memcpy(body + len, rb->b, n);
        len += n;
        rb_take(rb, n + 2);
    }
}

static void *serve_conn(void *arg) {
    conn_t *c = arg;
    rbuf_t rb = {0};
    struct timeval tv = {IDLE_S, 0};
    setsockopt(c->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const int one = 1;
    setsockopt(c->fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    for (;;) {
        const char *end;
        while (!(end = find2crlf(rb.b ? rb.b : "", rb.len))) {
            if (rb.len > HEAD_CAP || rb_fill(c->fd, &rb, 8192) != 0) goto done;
        }
        const size_t head_len = (size_t)(end - rb.b) + 4;
        char *head = malloc(head_len + 1);
        if (!head) goto done;
        memcpy(head, rb.b, head_len);
        head[head_len] = 0;
        rb_take(&rb, head_len);
        ag_http_req req;
        memset(&req, 0, sizeof(req));
        snprintf(req.peer, sizeof(req.peer), "%s", c->peer);
        char target[4096] = "", version[16] = "";
        if (sscanf(head, "%15s %4095s %15s", req.method, target, version) != 3) { free(head); goto done; }
        char *q = strchr(target, '?');
        if (q) { *q = 0; snprintf(req.query, sizeof(req.query), "%s", q + 1); }
        snprintf(req.path, sizeof(req.path), "%s", target);
        const char *hl = strstr(head, "\r\n");
        req.headers = hl ? hl + 2 : head + head_len;
        req.headers_len = (size_t)(head + head_len - req.headers);
        ag_http_res res = {.fd = c->fd};
        res.keep = strcmp(version, "HTTP/1.0") != 0 && !header_is(&req, "Connection", "close");
        if (strcmp(version, "HTTP/1.0") == 0 && header_is(&req, "Connection", "keep-alive")) res.keep = 1;
        char *body = NULL;
        size_t body_len = 0;
        size_t vl;
        const char *cl = ag_http_header(&req, "Content-Length", &vl);
        if (header_is(&req, "Expect", "100-continue")) send_all(&res, "HTTP/1.1 100 Continue\r\n\r\n", 25);
        if (header_is(&req, "Transfer-Encoding", "chunked")) {
            if (read_chunked(c->fd, &rb, &body, &body_len) != 0) { free(head); goto done; }
        } else if (cl) {
            body_len = strtoull(cl, NULL, 10);
            if (body_len > BODY_CAP) {
                res.keep = 0;
                const char *m = "{\"error\":{\"code\":413,\"message\":\"the request's body is past what the engine takes\",\"type\":\"invalid_request_error\"}}";
                ag_http_send(&res, 413, "application/json", m, strlen(m));
                free(head);
                goto done;
            }
            while (rb.len < body_len)
                if (rb_fill(c->fd, &rb, body_len - rb.len) != 0) { free(head); goto done; }
            body = malloc(body_len + 1);
            if (!body) { free(head); goto done; }
            memcpy(body, rb.b, body_len);
            body[body_len] = 0;
            rb_take(&rb, body_len);
        }
        static const char empty[1] = {0};
        req.body = body ? body : empty;
        req.body_len = body_len;
        c->srv->handler(&req, &res, c->srv->ud);
        if (!res.sent) {
            const char *m = "{\"error\":{\"code\":500,\"message\":\"the engine gave no answer\",\"type\":\"server_error\"}}";
            ag_http_send(&res, 500, "application/json", m, strlen(m));
        } else if (res.streaming) {
            ag_http_stream_end(&res);
        }
        free(body);
        free(head);
        if (!res.keep || res.gone) break;
    }
done:
    free(rb.b);
    close(c->fd);
    free(c);
    return NULL;
}

static void *accept_loop(void *arg) {
    ag_http_server *s = arg;
    while (!s->stop) {
        struct sockaddr_storage sa;
        socklen_t sl = sizeof(sa);
        const int fd = accept(s->fd, (struct sockaddr *)&sa, &sl);
        if (fd < 0) {
            if (s->stop) break;
            if (errno == EINTR || errno == ECONNABORTED || errno == EMFILE || errno == ENFILE) continue;
            break;
        }
        conn_t *c = calloc(1, sizeof(*c));
        if (!c) { close(fd); continue; }
        c->srv = s;
        c->fd = fd;
        if (sa.ss_family == AF_INET) inet_ntop(AF_INET, &((struct sockaddr_in *)&sa)->sin_addr, c->peer, sizeof(c->peer));
        pthread_t th;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &at, serve_conn, c) != 0) { close(fd); free(c); }
        pthread_attr_destroy(&at);
    }
    return NULL;
}

ag_http_server *ag_http_start(const char *host, int port, ag_http_handler handler, void *ud, int *port_out, char *why, size_t why_len) {
    struct addrinfo hints = {0}, *ai = NULL;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    char ps[16];
    snprintf(ps, sizeof(ps), "%d", port);
    if (getaddrinfo(host && *host ? host : NULL, ps, &hints, &ai) != 0 || !ai) {
        say(why, why_len, "the address %s:%d could not be read", host ? host : "", port);
        return NULL;
    }
    const int fd = socket(ai->ai_family, ai->ai_socktype, 0);
    const int one = 1;
    if (fd >= 0) setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (fd < 0 || bind(fd, ai->ai_addr, ai->ai_addrlen) != 0 || listen(fd, 256) != 0) {
        say(why, why_len, "the engine cannot listen on %s:%d (%s)", host ? host : "", port, strerror(errno));
        if (fd >= 0) close(fd);
        freeaddrinfo(ai);
        return NULL;
    }
    freeaddrinfo(ai);
    if (port_out) {
        struct sockaddr_in sa;
        socklen_t sl = sizeof(sa);
        getsockname(fd, (struct sockaddr *)&sa, &sl);
        *port_out = ntohs(sa.sin_port);
    }
    ag_http_server *s = calloc(1, sizeof(*s));
    s->fd = fd;
    s->handler = handler;
    s->ud = ud;
    if (pthread_create(&s->th, NULL, accept_loop, s) != 0) {
        say(why, why_len, "the engine's listening thread could not start");
        close(fd);
        free(s);
        return NULL;
    }
    return s;
}

void ag_http_stop(ag_http_server *s) {
    if (!s) return;
    s->stop = 1;
    shutdown(s->fd, SHUT_RDWR);
    close(s->fd);
    pthread_join(s->th, NULL);
    free(s);
}
