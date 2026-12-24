#ifndef AIGEARBOX_HTTP_H
#define AIGEARBOX_HTTP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char method[16];
    char path[2048];
    char query[2048];
    const char *headers;
    size_t headers_len;
    const char *body;
    size_t body_len;
    char peer[64];
} ag_http_req;

typedef struct ag_http_res ag_http_res;
typedef struct ag_http_server ag_http_server;

const char *ag_http_header(const ag_http_req *r, const char *name, size_t *len);

int ag_http_fd(const ag_http_res *res);
int ag_http_hung_up(int fd);
int ag_http_send(ag_http_res *res, int status, const char *content_type, const void *body, size_t len);
int ag_http_stream_begin(ag_http_res *res, int status, const char *content_type, const char *extra_headers);
int ag_http_stream_write(ag_http_res *res, const void *data, size_t len);
int ag_http_stream_end(ag_http_res *res);

typedef void (*ag_http_handler)(const ag_http_req *req, ag_http_res *res, void *ud);

ag_http_server *ag_http_start(const char *host, int port, ag_http_handler handler, void *ud, int *port_out, char *why, size_t why_len);
void ag_http_stop(ag_http_server *s);

#ifdef __cplusplus
}
#endif

#endif
