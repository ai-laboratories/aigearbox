#ifndef AIGEARBOX_YAML_H
#define AIGEARBOX_YAML_H

#include <stddef.h>

#include "jinja.h"

jv *yaml_parse(jarena *a, const char *s, size_t n, char *why, size_t why_len);

char *yaml_dump(jarena *a, const jv *v, int sorted, size_t *len);

#endif
