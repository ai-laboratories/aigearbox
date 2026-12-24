#ifndef AIGEARBOX_LICENCES_H
#define AIGEARBOX_LICENCES_H

#include <stddef.h>

#include "jinja.h"
#include "library.h"

const jv *ag_json_beside(jarena *a, const char *file, const char *env);

const char *ag_licence_disclaimer(void);

int ag_licence_record(const char *models, const ag_entry *e, char *why, size_t why_len);
int ag_licence_accepted(const char *models, const char *name);
int ag_licence_accept(const char *models, const char *name, int accept, char *why, size_t why_len);
void ag_licence_drop(const char *models, const char *name);
jv *ag_licences_json(jarena *a, const char *models, ag_library *lib);

#endif
