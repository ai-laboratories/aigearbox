#ifndef AIGEARBOX_CHAT_H
#define AIGEARBOX_CHAT_H

#include <stddef.h>

#include "aigearbox/model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_chat ag_chat;

ag_chat *ag_chat_for_model(const ag_model *m, char *why, size_t why_len);
ag_chat *ag_chat_for_model_with(const ag_model *m, const char *tmpl, char *why, size_t why_len);
ag_chat *ag_chat_for_model_or_ollama(const ag_model *m, const char *tmpl, const char *ollama_tmpl, char *why, size_t why_len);
ag_chat *ag_chat_for_model_ollama(const ag_model *m, const char *tmpl, const char *ollama_tmpl, const char *renderer, const char *parser,
                                  int thinks, char *why, size_t why_len);
const ag_chat *ag_chat_pick(const ag_chat *c, int has_tools);
const ag_chat *ag_chat_for_request(const ag_chat *c, const char *request, size_t request_len);
void ag_chat_free(ag_chat *c);

int ag_chat_render(const ag_chat *c, const char *request, size_t request_len, char **prompt, size_t *prompt_len, char *why,
                   size_t why_len);

enum { AG_CONTINUE_NONE, AG_CONTINUE_CONTENT, AG_CONTINUE_REASONING };
typedef struct {
    int mode;
    char *content, *reasoning;
    size_t content_len, reasoning_len;
    char *opening;
    size_t opening_len;
    char *generation_prompt;
    size_t generation_prompt_len;
} ag_chat_continued;
int ag_chat_render_ex(const ag_chat *c, const char *request, size_t request_len, char **prompt, size_t *prompt_len, ag_chat_continued *cont,
                      char *why, size_t why_len);

const char *ag_chat_user_marker(const ag_chat *c);
int ag_chat_gemma4(const ag_chat *c);
enum { AG_CHAT_PARSER_NONE, AG_CHAT_PARSER_QWEN3_CODER, AG_CHAT_PARSER_GEMMA4, AG_CHAT_PARSER_AUTO, AG_CHAT_PARSER_GPT_OSS, AG_CHAT_PARSER_OLLAMA, AG_CHAT_PARSER_INKLING };
int ag_chat_parser(const ag_chat *c, int *think);
struct ag_autoparser;
const struct ag_autoparser *ag_chat_autoparser(const ag_chat *c);
struct ag_oparser;
struct jarena;
struct ag_oparser *ag_chat_oparser(const ag_chat *c, const char *request, size_t request_len, struct jarena **arena, char *why, size_t why_len);
int ag_chat_user_starts(const ag_chat *c, const int32_t *ids, int n, int *starts, int max);

#ifdef __cplusplus
}
#endif

#endif
