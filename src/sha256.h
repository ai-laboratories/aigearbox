#ifndef AIGEARBOX_SHA256_H
#define AIGEARBOX_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t h[8];
    uint64_t len;
    unsigned char buf[64];
    size_t n;
} ag_sha256;

void ag_sha256_init(ag_sha256 *c);
void ag_sha256_add(ag_sha256 *c, const void *data, size_t n);
void ag_sha256_hex(ag_sha256 *c, char out[65]);

int ag_sha256_file(const char *path, char out[65]);

#endif
