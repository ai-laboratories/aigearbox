#ifndef AIGEARBOX_JSON_H
#define AIGEARBOX_JSON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_json {
    const char *p;
    const char *end;
    int bad;
} ag_json;

int ag_json_peek(ag_json *j, char c);
int ag_json_take(ag_json *j, char c);
int ag_json_string(ag_json *j, char *out, size_t out_len);
int ag_json_int(ag_json *j, int64_t *out);
int ag_json_skip(ag_json *j);

#ifdef __cplusplus
}
#endif

#endif
