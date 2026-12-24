#define _GNU_SOURCE
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "aigearbox/http.h"

static int failed = 0, passed = 0;
#define CHECK(cond, what) do { if (cond) passed++; else { failed++; fprintf(stderr, "FAIL %s\n", what); } } while (0)

static void handler(const ag_http_req *req, ag_http_res *res, void *ud) {
    (void)ud;
    if (!strcmp(req->path, "/echo")) {
        ag_http_send(res, 200, "text/plain", req->body, req->body_len);
    } else if (!strcmp(req->path, "/q")) {
        ag_http_send(res, 200, "text/plain", req->query, strlen(req->query));
    } else if (!strcmp(req->path, "/hdr")) {
        size_t n = 0;
        const char *v = ag_http_header(req, "x-TeSt", &n);
        ag_http_send(res, 200, "text/plain", v ? v : "none", v ? n : 4);
    } else if (!strcmp(req->path, "/stream")) {
        ag_http_stream_begin(res, 200, "text/event-stream", NULL);
        for (int i = 0; i < 3; i++) {
            char line[64];
            const int k = snprintf(line, sizeof(line), "data: {\"n\":%d}\n\n", i);
            ag_http_stream_write(res, line, (size_t)k);
        }
        ag_http_stream_write(res, "data: [DONE]\n\n", 14);
        ag_http_stream_end(res);
    } else {
        ag_http_send(res, 404, "application/json", "{\"error\":\"no such door\"}", 24);
    }
}

static int dial(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in sa = {0};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) return -1;
    return fd;
}

typedef struct { char b[65536]; size_t len; } rx_t;

static int rx_more(int fd, rx_t *rx) {
    const ssize_t k = recv(fd, rx->b + rx->len, sizeof(rx->b) - 1 - rx->len, 0);
    if (k <= 0) return -1;
    rx->len += (size_t)k;
    rx->b[rx->len] = 0;
    return 0;
}

static int read_answer(int fd, rx_t *rx, int *status, char *body, size_t cap, int *closed) {
    char *end;
    while (!(end = strstr(rx->b, "\r\n\r\n")))
        if (rx_more(fd, rx) != 0) return -1;
    *status = atoi(rx->b + 9);
    const size_t head = (size_t)(end - rx->b) + 4;
    char headers[8192];
    snprintf(headers, sizeof(headers), "%.*s", (int)head, rx->b);
    *closed = strstr(headers, "Connection: close") != NULL;
    memmove(rx->b, rx->b + head, rx->len - head + 1);
    rx->len -= head;
    size_t blen = 0;
    const char *cl = strstr(headers, "Content-Length: ");
    if (cl) {
        const size_t n = strtoul(cl + 16, NULL, 10);
        while (rx->len < n) if (rx_more(fd, rx) != 0) return -1;
        memcpy(body, rx->b, n < cap ? n : cap - 1);
        blen = n;
        memmove(rx->b, rx->b + n, rx->len - n + 1);
        rx->len -= n;
    } else if (strstr(headers, "Transfer-Encoding: chunked")) {
        for (;;) {
            char *eol;
            while (!(eol = strstr(rx->b, "\r\n"))) if (rx_more(fd, rx) != 0) return -1;
            const size_t n = strtoul(rx->b, NULL, 16);
            const size_t sl = (size_t)(eol - rx->b) + 2;
            while (rx->len < sl + n + 2) if (rx_more(fd, rx) != 0) return -1;
            if (n && blen + n < cap) memcpy(body + blen, rx->b + sl, n);
            blen += n;
            memmove(rx->b, rx->b + sl + n + 2, rx->len - sl - n - 2 + 1);
            rx->len -= sl + n + 2;
            if (n == 0) break;
        }
    }
    body[blen < cap ? blen : cap - 1] = 0;
    return 0;
}

static void say_all(int fd, const char *s) { send(fd, s, strlen(s), MSG_NOSIGNAL); }

int main(void) {
    char why[256];
    int port = 0;
    ag_http_server *s = ag_http_start("127.0.0.1", 0, handler, NULL, &port, why, sizeof(why));
    CHECK(s != NULL && port > 0, "the server listens on a port of its choosing");
    if (!s) { fprintf(stderr, "%s\n", why); return 1; }
    char body[65536];
    int status, closed;

    int fd = dial(port);
    rx_t rx = {.len = 0};
    rx.b[0] = 0;
    say_all(fd, "POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello"
                "GET /q?model=qwen&x=1 HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && status == 200 && !strcmp(body, "hello") && !closed,
          "a body echoed, the connection kept");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && status == 200 && !strcmp(body, "model=qwen&x=1"),
          "a second request on the same connection, its query read");

    say_all(fd, "POST /echo HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && !strcmp(body, "hello world"), "a chunked body read whole");
    say_all(fd, "GET /hdr HTTP/1.1\r\nHost: x\r\nX-Test: forty two\r\n\r\n");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && !strcmp(body, "forty two"), "a header found by its name in any case");

    say_all(fd, "GET /stream HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && status == 200 &&
              !strcmp(body, "data: {\"n\":0}\n\ndata: {\"n\":1}\n\ndata: {\"n\":2}\n\ndata: [DONE]\n\n"),
          "an answer streamed in chunks, whole");

    say_all(fd, "GET /nothing HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && status == 404 && closed, "404, and closed when asked");
    CHECK(recv(fd, body, 1, 0) == 0, "the connection closed after it");
    close(fd);

    fd = dial(port);
    rx.len = 0;
    rx.b[0] = 0;
    say_all(fd, "POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\nExpect: 100-continue\r\n\r\n");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && status == 100, "100 Continue before the body");
    say_all(fd, "abc");
    CHECK(read_answer(fd, &rx, &status, body, sizeof(body), &closed) == 0 && status == 200 && !strcmp(body, "abc"), "then the body echoed");
    close(fd);

    ag_http_stop(s);
    fprintf(stderr, "%d of %d\n", passed, passed + failed);
    printf(failed ? "FAILED\n" : "ALL PASS\n");
    return failed ? 1 : 0;
}
