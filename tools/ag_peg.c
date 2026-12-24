#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"
#include "jinja.h"
#include "peg.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)sz + 1);
    *n = fread(b, 1, (size_t)sz, f);
    b[*n] = 0;
    fclose(f);
    return b;
}

static int flag(const jv *c, const char *k, int dflt) {
    const jv *v = jv_get(c, k);
    return v && v->t == J_BOOL ? v->u.b : dflt;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ag_peg <model.gguf> qwen|qwen-coder|gemma <cases.json>\n"); return 2; }
    char why[2048];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    size_t n = 0;
    char *text = slurp(argv[3], &n);
    if (!text) { fprintf(stderr, "%s could not be read\n", argv[3]); return 1; }
    jarena *ca = jarena_new();
    const jv *cases = jv_from_json(ca, text, n, why, sizeof(why));
    if (!cases || cases->t != J_MAP) { fprintf(stderr, "%s is not a JSON object: %s\n", argv[3], why); return 1; }
    for (size_t i = 0; i < cases->u.m.n; i++) {
        const jv *c = cases->u.m.v[i];
        jarena *a = jarena_new();
        peg_tokens toks;
        peg_tokens_of(m, a, &toks);
        peg_arena A;
        peg_init(&A, a, &toks);
        pc_inputs in = {0};
        in.tools = jv_get(c, "tools");
        const jv *tc = jv_get(c, "tool_choice");
        in.tool_choice = !tc || tc->t != J_STR || !strcmp(tc->u.s.s, "auto") ? PC_TOOL_CHOICE_AUTO
                       : !strcmp(tc->u.s.s, "required") ? PC_TOOL_CHOICE_REQUIRED : PC_TOOL_CHOICE_NONE;
        in.parallel_tool_calls = flag(c, "parallel_tool_calls", 1);
        const jv *js = jv_get(c, "json_schema");
        in.json_schema = js && js->t != J_NONE ? js : NULL;
        in.extract_reasoning = flag(c, "extract_reasoning", 1);
        pc_grammar g = {0};
        int rc;
        if (!strcmp(argv[2], "gemma")) rc = pc_gemma4(&A, &in, &g, why, sizeof(why));
        else rc = pc_qwen3_coder(&A, &in, strcmp(argv[2], "qwen-coder") != 0, &g, why, sizeof(why));
        printf("== %s\n", cases->u.m.k[i]->u.s.s);
        char *out = NULL;
        if (rc != 0) printf("ERROR: %s\n", why);
        else if (!g.include_grammar) printf("(no grammar)\n");
        else if (pc_grammar_text(&A, g.lazy, &out, why, sizeof(why)) != 0) printf("ERROR: %s\n", why);
        else fputs(out, stdout);
        fflush(stdout);
        jarena_free(a);
    }
    jarena_free(ca);
    free(text);
    ag_model_close(m);
    return 0;
}
