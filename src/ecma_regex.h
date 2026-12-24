#ifndef AIGEARBOX_ECMA_REGEX_H
#define AIGEARBOX_ECMA_REGEX_H

#include <stddef.h>

typedef struct ag_regex ag_regex;

ag_regex *ag_regex_new(const char *pattern, char *why, size_t why_len);
void ag_regex_free(ag_regex *re);
int ag_regex_search(const ag_regex *re, const char *text, size_t len, long *groups, int n_groups);
int ag_regex_match(const ag_regex *re, const char *text, size_t len, long *groups, int n_groups);
size_t ag_regex_trigger_find(const ag_regex *re, const char *pattern, const char *text, size_t len);

#endif
