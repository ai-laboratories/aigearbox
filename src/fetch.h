#ifndef AIGEARBOX_FETCH_H
#define AIGEARBOX_FETCH_H

#include <stddef.h>

typedef int (*ag_fetch_progress)(long long done, long long total, void *ud);

int ag_fetch_file(const char *url, const char *dest, const char *sha256, const char *const *headers, ag_fetch_progress cb, void *ud,
                  char *why, size_t why_len);

int ag_fetch_text(const char *url, const char *const *headers, char **body, size_t *len, long *status, char *why, size_t why_len);

int ag_fetch_range(const char *url, const char *const *headers, long long from, size_t len, char **body, size_t *got, long *status,
                   char *why, size_t why_len);

#endif
