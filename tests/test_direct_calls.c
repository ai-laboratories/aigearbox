#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "direct_calls.h"

static const char *const NAMES[] = {"get_weather", "get_time"};
static const size_t NAME_LEN[] = {11, 8};
static const char *const MARKERS[] = {"[TOOL_CALLS]", "<tool_call>", "<|python_start|>", "<|python_tag|>", "<|START_ACTION|>"};
static const size_t MARKER_LEN[] = {12, 11, 16, 14, 16};

typedef struct { const char *name, *words, *content, *calls; } case_t;
static const case_t CASES[] = {
    {"Llama 4, the JSON its own template asks for", "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", "",
     "get_weather {\"city\":\"Paris\"}"},
    {"Llama 4, in its python tags", "<|python_start|><|python_end|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", "",
     "get_weather {\"city\":\"Paris\"}"},
    {"a list of two calls", "[{\"name\": \"get_weather\",\"parameters\": {\"city\": \"Paris\"}},{\"name\": \"get_time\",\"parameters\": {\"zone\": \"CET\"}}]",
     "", "get_weather {\"city\":\"Paris\"}|get_time {\"zone\":\"CET\"}"},
    {"Mistral's name and [ARGS]", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}", "", "get_weather {\"city\":\"Paris\"}"},
    {"Mistral Small 3.2's [CALL_ID]", "[TOOL_CALLS]get_weather[CALL_ID]0[ARGS]{\"city\": \"Paris\", \"days\": 3}", "",
     "get_weather {\"city\":\"Paris\",\"days\":3}"},
    {"Mistral's older list", "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]", "", "get_weather {\"city\":\"Paris\"}"},
    {"Hermes' tags", "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", "",
     "get_weather {\"city\":\"Paris\"}"},
    {"Llama 3.1's python tag", "<|python_tag|>{\"name\": \"get_time\", \"parameters\": {\"zone\": \"CET\"}}", "", "get_time {\"zone\":\"CET\"}"},
    {"Command R's action", "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}]<|END_ACTION|>",
     "", "get_weather {\"city\":\"Paris\"}"},
    {"OpenAI's own shape", "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}}", "",
     "get_weather {\"city\":\"Paris\"}"},
    {"arguments as JSON text", "{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Paris\\\"}\"}", "", "get_weather {\"city\":\"Paris\"}"},
    {"a call with no arguments", "{\"name\": \"get_time\"}", "", "get_time {}"},
    {"spaces before the call", "\n\n  {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", "", "get_weather {\"city\":\"Paris\"}"},
    {"words, then a call", "Let me check. [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}", "Let me check. ", "get_weather {\"city\":\"Paris\"}"},
    {"a bare call, then words", "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}} Done.", " Done.", "get_weather {\"city\":\"Paris\"}"},
    {"words alone", "The weather in Paris is sunny, 21 degrees.", "The weather in Paris is sunny, 21 degrees.", ""},
    {"JSON that is no call", "{\"answer\": 42, \"unit\": \"none\"}", "{\"answer\": 42, \"unit\": \"none\"}", ""},
    {"a tool not given", "{\"name\": \"send_email\", \"arguments\": {\"to\": \"x\"}}", "{\"name\": \"send_email\", \"arguments\": {\"to\": \"x\"}}", ""},
    {"a call shown inside words", "Here: {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
     "Here: {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", ""},
    {"a marker and nothing after it", "Sure [TOOL_CALLS] nothing here", "Sure [TOOL_CALLS] nothing here", ""},
    {"only spaces", "  \n", "  \n", ""},
};

typedef struct { char s[4096]; size_t n; } said_t;
static int on_emit(int kind, const char *s, size_t n, void *ud) {
    said_t *o = ud;
    if (kind == AG_READ_CONTENT && o->n + n < sizeof(o->s)) memcpy(o->s + o->n, s, n), o->n += n;
    return 0;
}

static void run(const char *w, size_t step, char *content, char *calls, said_t *said) {
    ag_direct *d = ag_direct_new(NAMES, NAME_LEN, 2, MARKERS, MARKER_LEN, 5);
    const size_t n = strlen(w);
    memset(said, 0, sizeof(*said));
    if (!step) ag_direct_add(d, w, n, 1, on_emit, said);
    else {
        for (size_t i = 0; i < n; i += step) ag_direct_add(d, w + i, i + step <= n ? step : n - i, 0, on_emit, said);
        ag_direct_add(d, "", 0, 1, on_emit, said);
    }
    const pc_str *c = ag_direct_content(d);
    snprintf(content, 4096, "%.*s", (int)c->n, c->s ? c->s : "");
    const pc_call *cs;
    const int nc = ag_direct_calls(d, &cs);
    size_t o = 0;
    calls[0] = 0;
    for (int i = 0; i < nc; i++)
        o += (size_t)snprintf(calls + o, 4096 - o, "%s%.*s %.*s", i ? "|" : "", (int)cs[i].name.n, cs[i].name.s, (int)cs[i].arguments.n, cs[i].arguments.s);
    ag_direct_free(d);
}

int main(void) {
    int bad = 0;
    for (size_t k = 0; k < sizeof(CASES) / sizeof(*CASES); k++) {
        const case_t *t = &CASES[k];
        int ok = 1;
        char content[4096], calls[4096];
        said_t said;
        for (size_t step = 0; step <= 3; step++) {
            run(t->words, step, content, calls, &said);
            const int right = !strcmp(content, t->content) && !strcmp(calls, t->calls) && said.n == strlen(content) &&
                              !memcmp(said.s, content, said.n);
            if (!right) {
                printf("  %s (pieces of %zu): content [%s] calls [%s] stream said [%.*s]\n", t->name, step, content, calls, (int)said.n, said.s);
                ok = 0;
            }
        }
        printf("%s %s\n", ok ? "ok  " : "BAD ", t->name);
        bad += !ok;
    }
    printf("== direct %d\n", bad);
    return bad != 0;
}
