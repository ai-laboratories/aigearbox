#ifndef AG_OLLAMA_PARSE_H
#define AG_OLLAMA_PARSE_H

#include "ollama_api.h"

typedef struct ag_oparser ag_oparser;
typedef struct { ostr content, thinking; oa_call *calls; int n_calls; } ag_oparsed;

int ag_oparser_known(const char *name);
ag_oparser *ag_oparser_new(const char *name);
void ag_oparser_init(ag_oparser *p, jarena *a, const oa_tool *tools, int n_tools, const oa_msg *last, const oa_think *think);
void ag_oparser_read_thought(ag_oparser *p, const oa_msg *last);
int ag_oparser_add(ag_oparser *p, const char *s, size_t n, int done, ag_oparsed *out, char *why, size_t why_len);
int ag_oparser_thinking_close(const ag_oparser *p, const char *const **out);
int ag_oparser_preserved(const ag_oparser *p, const char *const **out);
int ag_oparser_tool_support(const ag_oparser *p);
int ag_oparser_thinking_support(const ag_oparser *p);
void ag_oparser_free(ag_oparser *p);

#endif
