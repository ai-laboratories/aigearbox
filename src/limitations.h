#ifndef AIGEARBOX_LIMITATIONS_H
#define AIGEARBOX_LIMITATIONS_H

#include "jinja.h"

jv *ag_limitations(jarena *a, const char *family, const char *const *names, int n_names);
void ag_limitations_line(const jv *of, char *out, size_t n);

#endif
