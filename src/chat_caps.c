#define _GNU_SOURCE
#include "chat_caps.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jinja.h"

static const char *const TOOLS =
    "[{\"name\": \"tool\", \"type\": \"function\", \"function\": {\"name\": \"tool1\", \"description\": \"Tool description\", "
    "\"parameters\": {\"type\": \"object\", \"properties\": {\"arg\": {\"type\": \"string\", \"description\": \"Arg description\"}}, "
    "\"required\": [\"arg\"]}}}]";

static jv *at_i(jv *l, size_t i) { return l && l->t == J_LIST && i < l->u.l.n ? l->u.l.a[i] : NULL; }
static jv *at_k(jv *m, const char *k) { return m && m->t == J_MAP ? jv_get(m, k) : NULL; }
static int used(const jv *v) { return v && v->used; }
static int has_op(const jv *v, int op) { return v && (v->ops & op); }

typedef struct {
    int success;
    jv *messages, *tools, *effort;
    char *out;
    size_t out_n;
} probe_t;

static void try_execute(jarena *a, const char *tmpl, size_t tlen, const char *messages, const char *tools, const char *extra, probe_t *p) {
    char why[256];
    memset(p, 0, sizeof(*p));
    jv *msgs = jv_from_json(a, messages, strlen(messages), why, sizeof(why));
    for (int attempt = 0; attempt < 2; attempt++) {
        jv *ctx = jv_map(a);
        jv *m = jv_copy(a, msgs);
        jv_set(a, ctx, "messages", m);
        jv *t = tools ? jv_from_json(a, tools, strlen(tools), why, sizeof(why)) : jv_list(a);
        jv_set(a, ctx, "tools", t);
        jv_set(a, ctx, "bos_token", jv_str(a, "", 0));
        jv_set(a, ctx, "eos_token", jv_str(a, "", 0));
        jv_set(a, ctx, "add_generation_prompt", jv_bool(1));
        jv *eff = NULL;
        if (extra) {
            jv *x = jv_from_json(a, extra, strlen(extra), why, sizeof(why));
            for (size_t i = 0; x && x->t == J_MAP && i < x->u.m.n; i++) jv_set(a, ctx, x->u.m.k[i]->u.s.s, x->u.m.v[i]);
            eff = jv_get(ctx, "reasoning_effort");
            if (eff) jv_set(a, ctx, "reasoning_strength", eff);
        }
        char *out = NULL;
        size_t n = 0;
        const int ok = jinja_render_stats(a, tmpl, tlen, ctx, &out, &n, why, sizeof(why)) == 0;
        if (!ok && attempt == 0) {
            int added = 0;
            for (size_t i = 0; msgs && msgs->t == J_LIST && i < msgs->u.l.n; i++) {
                jv *mm = msgs->u.l.a[i];
                const jv *role = at_k(mm, "role");
                if (mm->t == J_MAP && role && role->t == J_STR && role->u.s.n == 9 && !memcmp(role->u.s.s, "assistant", 9) && !jv_get(mm, "reasoning_content")) {
                    jv_set(a, mm, "reasoning_content", jv_str(a, "", 0));
                    added = 1;
                }
            }
            if (added) continue;
        }
        p->success = ok, p->messages = m, p->tools = t, p->effort = eff, p->out = ok ? out : NULL, p->out_n = ok ? n : 0;
        return;
    }
}

static const char *const CALL_MSGS_FMT =
    "[{\"role\": \"user\", \"content\": \"User message\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [%s]}, "
    "{\"role\": \"tool\", \"content\": \"Tool response\", \"tool_call_id\": \"call00001\"}, {\"role\": \"assistant\", \"content\": "
    "\"The tool response was 'tool response'\"}, {\"role\": \"user\", \"content\": \"User message\"}]";

static char *call_msgs(const char *args, int two) {
    char calls[512];
    snprintf(calls, sizeof(calls),
             "{\"id\": \"call00001\", \"type\": \"function\", \"function\": {\"name\": \"tool1\", \"arguments\": %s}}%s%s%s", args,
             two ? ", {\"id\": \"call00002\", \"type\": \"function\", \"function\": {\"name\": \"tool1\", \"arguments\": " : "", two ? args : "",
             two ? "}}" : "");
    char *m = NULL;
    if (asprintf(&m, CALL_MSGS_FMT, calls) < 0) return NULL;
    return m;
}

void ag_tmpl_caps_get(const char *tmpl, size_t tlen, ag_tmpl_caps *c) {
    memset(c, 0, sizeof(*c));
    c->tools = c->tool_calls = c->system_role = c->parallel_tool_calls = c->string_content = 1;
    jarena *a = jarena_new();
    probe_t p;
    static const char *const marker = "STRING_MARKER";
    int checks_for_string = 0;
    try_execute(a, tmpl, tlen, "[{\"role\": \"user\", \"content\": \"STRING_MARKER\"}]", NULL, NULL, &p);
    {
        jv *content = at_k(at_i(p.messages, 0), "content");
        if (has_op(content, JV_OP_IS_STRING)) checks_for_string = 1;
        const int as_array = has_op(content, JV_OP_SELECTATTR) || has_op(content, JV_OP_ARRAY);
        if (as_array) c->typed_content = 1;
        if (!p.success) c->string_content = 0;
        else if (as_array && !memmem(p.out, p.out_n, marker, strlen(marker))) c->string_content = 0;
    }
    if (checks_for_string) {
        try_execute(a, tmpl, tlen, "[{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"STRING_MARKER\"}]}]", NULL, NULL, &p);
        jv *content = at_k(at_i(p.messages, 0), "content");
        if ((has_op(content, JV_OP_SELECTATTR) || has_op(content, JV_OP_ARRAY)) && p.success) c->typed_content = 1;
    }
    try_execute(a, tmpl, tlen, "[{\"role\": \"system\", \"content\": \"System message\"}, {\"role\": \"user\", \"content\": \"User message\"}]",
                NULL, NULL, &p);
    if (!used(at_k(at_i(p.messages, 0), "content"))) c->system_role = 0;
    char *m = call_msgs("{\"arg\": \"value\"}", 0);
    try_execute(a, tmpl, tlen, m, TOOLS, NULL, &p);
    free(m);
    if (p.success) {
        jv *name = at_k(at_k(at_i(p.tools, 0), "function"), "name");
        if (!used(name)) c->tools = 0;
        jv *calls = at_k(at_i(p.messages, 1), "tool_calls");
        if (!used(calls)) c->tool_calls = 0;
        else if (used(at_k(at_k(at_k(at_i(calls, 0), "function"), "arguments"), "arg"))) c->object_arguments = 1;
    }
    if (!c->object_arguments) {
        m = call_msgs("\"{\\\"arg\\\": \\\"value\\\"}\"", 0);
        try_execute(a, tmpl, tlen, m, TOOLS, NULL, &p);
        free(m);
        if (!p.success) {
            c->tool_calls = c->tools = 0;
        } else {
            jv *name = at_k(at_k(at_i(p.tools, 0), "function"), "name");
            if (!used(name)) c->tools = 0;
            if (!used(at_k(at_i(p.messages, 1), "tool_calls"))) c->tool_calls = 0;
        }
    }
    m = call_msgs(c->object_arguments ? "{\"arg\": \"value\"}" : "\"{\\\"arg\\\": \\\"value\\\"}\"", 1);
    try_execute(a, tmpl, tlen, m, TOOLS, NULL, &p);
    free(m);
    if (!p.success) c->parallel_tool_calls = 0;
    else if (!used(at_k(at_i(at_k(at_i(p.messages, 1), "tool_calls"), 1), "function"))) c->parallel_tool_calls = 0;
    static const char *const placeholder = "<REASONING_CONTENT_PLACEHOLDER>";
    try_execute(a, tmpl, tlen,
                "[{\"role\": \"user\", \"content\": \"User message\"}, {\"role\": \"assistant\", \"content\": \"Assistant message\", "
                "\"reasoning_content\": \"<REASONING_CONTENT_PLACEHOLDER>\"}, {\"role\": \"user\", \"content\": \"User message\"}, "
                "{\"role\": \"assistant\", \"content\": \"Assistant message\", \"reasoning_content\": \"Reasoning content\"}, "
                "{\"role\": \"user\", \"content\": \"User message\"}]",
                NULL,
                "{\"enable_thinking\": true, \"preserve_thinking\": true, \"clear_thinking\": false, \"truncate_history_thinking\": false, "
                "\"drop_thinking\": false}",
                &p);
    if (p.out && memmem(p.out, p.out_n, placeholder, strlen(placeholder))) c->preserve_reasoning = 1;
    try_execute(a, tmpl, tlen, "[{\"role\": \"user\", \"content\": \"User message\"}]", NULL,
                "{\"enable_thinking\": true, \"reasoning_effort\": \"low\"}", &p);
    c->reasoning_effort = used(p.effort);
    if (c->reasoning_effort) {
        static const char *const cand[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
        char extra[160];
        snprintf(extra, sizeof(extra), "{\"enable_thinking\": true, \"reasoning_effort\": \"REASONING_EFFORT_UNKNOWN\"}");
        try_execute(a, tmpl, tlen, "[{\"role\": \"user\", \"content\": \"User message\"}]", NULL, extra, &p);
        char *unknown = p.out ? strndup(p.out, p.out_n) : NULL;
        char *renders[8] = {0};
        int n_r = 0, n_rej = 0;
        char rejected[8][16];
        for (size_t i = 0; i < sizeof(cand) / sizeof(*cand); i++) {
            snprintf(extra, sizeof(extra), "{\"enable_thinking\": true, \"reasoning_effort\": \"%s\"}", cand[i]);
            try_execute(a, tmpl, tlen, "[{\"role\": \"user\", \"content\": \"User message\"}]", NULL, extra, &p);
            if (!p.out) {
                if (strcmp(cand[i], "none")) snprintf(rejected[n_rej++], 16, "%s", cand[i]);
                continue;
            }
            if (unknown && strlen(unknown) == p.out_n && !memcmp(unknown, p.out, p.out_n)) continue;
            int k = -1;
            for (int j = 0; j < n_r && k < 0; j++)
                if (strlen(renders[j]) == p.out_n && !memcmp(renders[j], p.out, p.out_n)) k = j;
            if (k >= 0) snprintf(c->effort_levels[k], sizeof(c->effort_levels[k]), "%s", cand[i]);
            else if (n_r < 8) {
                renders[n_r] = strndup(p.out, p.out_n);
                snprintf(c->effort_levels[n_r], sizeof(c->effort_levels[n_r]), "%s", cand[i]);
                n_r++;
            }
        }
        c->n_effort_levels = n_r;
        if (n_r > 0) {
            for (int j = 0; j < n_rej; j++) snprintf(c->effort_rejected[j], sizeof(c->effort_rejected[j]), "%s", rejected[j]);
            c->n_effort_rejected = n_rej;
        }
        for (int j = 0; j < n_r; j++) free(renders[j]);
        free(unknown);
    }
    jarena_free(a);
}
