#ifndef AIGEARBOX_CHAT_CAPS_H
#define AIGEARBOX_CHAT_CAPS_H

#include <stddef.h>

typedef struct ag_tmpl_caps {
    int tools, tool_calls, system_role, parallel_tool_calls, preserve_reasoning, reasoning_effort, string_content, typed_content,
        object_arguments;
    char effort_levels[8][16];
    int n_effort_levels;
    char effort_rejected[8][16];
    int n_effort_rejected;
} ag_tmpl_caps;

void ag_tmpl_caps_get(const char *tmpl, size_t tmpl_len, ag_tmpl_caps *c);

#endif
