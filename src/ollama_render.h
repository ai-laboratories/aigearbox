#ifndef AG_OLLAMA_RENDER_H
#define AG_OLLAMA_RENDER_H

#include "ollama_api.h"

int ag_orender_known(const char *name);
const char *ag_orender_bos(const char *name);
int ag_orender_thinking(const char *name, oa_thinking *t);
int ag_orender(const char *name, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *out,
               char *why, size_t why_len);

int ag_opython_json(ostr go_json, int indent, int compact, osb *out);

#endif
