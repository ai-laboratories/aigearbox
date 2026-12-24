#ifndef AIGEARBOX_AUTOPARSER_H
#define AIGEARBOX_AUTOPARSER_H

#include <stddef.h>

#include "chat_caps.h"
#include "jinja.h"

enum { AP_REASONING_NONE, AP_REASONING_TAG_BASED, AP_REASONING_TOOLS_ONLY };
enum { AP_CONTENT_PLAIN, AP_CONTENT_ALWAYS_WRAPPED, AP_CONTENT_WRAPPED_WITH_REASONING };
enum { AP_CALL_ID_NONE, AP_CALL_ID_PRE_FUNC_NAME, AP_CALL_ID_BETWEEN_FUNC_AND_ARGS, AP_CALL_ID_POST_ARGS };
enum { AP_TOOLS_NONE, AP_TOOLS_JSON_NATIVE, AP_TOOLS_TAG_WITH_JSON, AP_TOOLS_TAG_WITH_TAGGED };

typedef char *(*ap_render_fn)(void *ud, jarena *a, jv *messages, jv *tools, int add_generation_prompt, int enable_thinking, jv *extra);

typedef struct ag_autoparser {
    jarena *a;
    ag_tmpl_caps caps;
    const char *user_start, *assistant_start;
    struct { int mode; const char *start, *end; } reasoning;
    struct { int mode; const char *start, *end; int requires_nonnull_content; } content;
    struct {
        int mode;
        const char *section_start, *section_end, *per_call_start, *per_call_end;
        int fun_name_is_key, tools_array_wrapped, openai_wrapper_trigger;
        const char *function_field, *name_field, *args_field, *id_field, *gen_id_field;
        const char *parameter_order[8];
        int n_parameter_order;
    } format;
    struct { const char *name_prefix, *name_suffix, *args_separator, *close; } function;
    struct {
        const char *start, *end, *name_prefix, *name_suffix, *value_prefix, *value_suffix, *separator;
        int tolerate_intertag_whitespace;
    } arguments;
    struct { int pos; const char *prefix, *suffix; } call_id;
    const char *preserved[64];
    int n_preserved;
    const char *stops[8];
    int n_stops;
    int complete;
} ag_autoparser;

int ag_autoparser_analyze(ag_autoparser *ap, const char *tmpl_src, const ag_tmpl_caps *caps, ap_render_fn render, void *ud, char *why, size_t why_len);
void ag_autoparser_free(ag_autoparser *ap);
#include <stdio.h>
void ag_autoparser_print(const ag_autoparser *ap, FILE *f);

#endif
