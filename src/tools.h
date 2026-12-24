#ifndef AIGEARBOX_TOOLS_H
#define AIGEARBOX_TOOLS_H

#include "jinja.h"

jv *ag_tool_write(jarena *a, const char *position, const char *model, const char *title, int own, const char *kind, const char *path,
                  const char *companions, jv *limits);
jv *ag_tool_write_clone(jarena *a, const char *position, const char *model, const char *title, int own, const char *path);

#endif
