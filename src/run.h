#ifndef AIGEARBOX_RUN_H
#define AIGEARBOX_RUN_H

#include <stddef.h>

#include "jinja.h"

void ag_run_for(int fd);
int ag_run_tool(const char *base, const char *position, const char *model, const char *kind, const jv *args, jarena *a, jv **out,
                char **film, size_t *film_len,
                char *why, size_t why_len);
int ag_run_clone(const char *base, const char *position, const char *model, const char *title, const char *hearer, const jv *args, jarena *a,
                 jv **out, char *why, size_t why_len);

#endif
