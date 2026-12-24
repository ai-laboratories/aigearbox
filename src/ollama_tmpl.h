#ifndef AG_OLLAMA_TMPL_H
#define AG_OLLAMA_TMPL_H

#include <stddef.h>

typedef struct ag_otmpl ag_otmpl;

ag_otmpl *ag_otmpl_parse(const char *text, size_t n, char *why, size_t why_len);
int ag_otmpl_reads_messages(const ag_otmpl *t);
int ag_otmpl_render(const ag_otmpl *t, const char *request, size_t request_len, char **out, size_t *out_len, char *why, size_t why_len);
int ag_otmpl_render_native(const ag_otmpl *t, const char *request, size_t request_len, char **out, size_t *out_len, char *why, size_t why_len);
int ag_otmpl_think_tags(const ag_otmpl *t, char *open, size_t open_len, char *close, size_t close_len);
void ag_otmpl_free(ag_otmpl *t);

#endif
