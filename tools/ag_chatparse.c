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

static size_t validate_utf8(const char *t, size_t len) {
    if (!len) return 0;
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        const unsigned char c = (unsigned char)t[len - i];
        if ((c & 0xE0) == 0xC0) { if (i < 2) return len - i; }
        else if ((c & 0xF0) == 0xE0) { if (i < 3) return len - i; }
        else if ((c & 0xF8) == 0xF0) { if (i < 4) return len - i; }
    }
    return len;
}

static int next_id;
static void gen_id(pc_str *id) {
    char b[32];
    const int n = snprintf(b, sizeof(b), "call%d", next_id++);
    id->n = 0;
    if (id->cap < (size_t)n + 1) id->s = realloc(id->s, (size_t)n + 1), id->cap = (size_t)n + 1;
    memcpy(id->s, b, (size_t)n + 1);
    id->n = (size_t)n;
}

static jv *str_of(jarena *a, const pc_str *s) { return jv_str(a, s->s ? s->s : "", s->n); }

static void print_msg(jarena *a, const char *what, const pc_msg *m, const pc_diff *d, int nd) {
    jv *o = jv_map(a), *calls = jv_list(a), *ds = jv_list(a);
    jv_set(a, o, "content", str_of(a, &m->content));
    jv_set(a, o, "reasoning", str_of(a, &m->reasoning));
    for (int i = 0; i < m->n_calls; i++) {
        jv *t = jv_map(a);
        jv_set(a, t, "name", str_of(a, &m->calls[i].name));
        jv_set(a, t, "arguments", str_of(a, &m->calls[i].arguments));
        jv_set(a, t, "id", str_of(a, &m->calls[i].id));
        jv_push(a, calls, t);
    }
    jv_set(a, o, "calls", calls);
    for (int i = 0; i < nd; i++) {
        jv *t = jv_map(a);
        jv_set(a, t, "r", str_of(a, &d[i].reasoning_delta));
        jv_set(a, t, "c", str_of(a, &d[i].content_delta));
        jv_set(a, t, "i", jv_int(a, d[i].tool_call_index));
        jv_set(a, t, "name", str_of(a, &d[i].call.name));
        jv_set(a, t, "args", str_of(a, &d[i].call.arguments));
        jv_set(a, t, "id", str_of(a, &d[i].call.id));
        jv_push(a, ds, t);
    }
    printf("%s %s %s\n", what, jv_dump(a, o, NULL), jv_dump(a, ds, NULL));
}

static int32_t *tokenize_input(const ag_model *m, const char *text, size_t len) {
    int32_t *per = malloc(sizeof(int32_t) * (len + 1));
    for (size_t i = 0; i < len; i++) per[i] = -1;
    int32_t *ids = malloc(sizeof(int32_t) * (len + 8));
    char why[256], piece[512];
    const int n = ag_tokenize(m, text, len, 1, ids, (int)len + 8, why, sizeof(why));
    size_t at = 0;
    int ok = n >= 0;
    for (int i = 0; ok && i < n; i++) {
        const int k = ag_token_piece(m, ids[i], 1, piece, sizeof(piece));
        if (k < 0) { ok = 0; break; }
        if (i == 0 && k > 0 && (piece[0] == ' ' || (piece[0] >= '\t' && piece[0] <= '\r')) && len && !(text[0] == ' ' || (text[0] >= '\t' && text[0] <= '\r'))) continue;
        if (at + (size_t)k > len || memcmp(text + at, piece, (size_t)k)) { ok = 0; break; }
        if (k) per[at] = ids[i];
        at += (size_t)k;
    }
    if (!ok || at != len) {
        fprintf(stderr, "tokenize_input: token pieces do not match the text, parsing without token ids\n");
        for (size_t i = 0; i < len; i++) per[i] = -1;
    }
    free(ids);
    return per;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ag_chatparse <model.gguf> qwen|gemma <cases.json>\n"); return 2; }
    char why[2048];
    ag_model *m = ag_model_open(argv[1], why, sizeof(why));
    if (!m) { fprintf(stderr, "%s\n", why); return 1; }
    const int gemma = !strcmp(argv[2], "gemma");
    size_t n = 0;
    char *text = slurp(argv[3], &n);
    jarena *ca = jarena_new();
    const jv *cases = text ? jv_from_json(ca, text, n, why, sizeof(why)) : NULL;
    if (!cases || cases->t != J_LIST) { fprintf(stderr, "%s is not a JSON list: %s\n", argv[3], why); return 1; }
    for (size_t ci = 0; ci < cases->u.l.n; ci++) {
        const jv *c = cases->u.l.a[ci];
        jarena *a = jarena_new();
        printf("== %s\n", jv_get(c, "name")->u.s.s);
        jv *tools = NULL;
        const jv *rt = jv_get(c, "tools");
        if (rt && rt->t == J_LIST && rt->u.l.n) {
            tools = jv_list(a);
            for (size_t i = 0; i < rt->u.l.n; i++) {
                const jv *f = jv_get(rt->u.l.a[i], "function"), *d = jv_get(f, "description"), *p = jv_get(f, "parameters");
                jv *fn = jv_map(a), *t = jv_map(a);
                jv_set(a, fn, "name", jv_get(f, "name"));
                jv_set(a, fn, "description", d ? (jv *)d : jv_str(a, "", 0));
                jv_set(a, fn, "parameters", p ? (jv *)p : jv_map(a));
                jv_set(a, t, "type", jv_str(a, "function", 8));
                jv_set(a, t, "function", fn);
                jv_push(a, tools, t);
            }
        }
        pc_inputs in = {0};
        in.tools = tools;
        const jv *tc = jv_get(c, "tool_choice");
        in.tool_choice = !tc || !strcmp(tc->u.s.s, "auto") ? PC_TOOL_CHOICE_AUTO : !strcmp(tc->u.s.s, "required") ? PC_TOOL_CHOICE_REQUIRED : PC_TOOL_CHOICE_NONE;
        const jv *par = jv_get(c, "parallel_tool_calls");
        in.parallel_tool_calls = par ? par->u.b : 1;
        in.json_schema = jv_get(c, "json_schema");
        const jv *rf = jv_get(c, "reasoning_format");
        in.extract_reasoning = !(rf && !strcmp(rf->u.s.s, "none"));
        peg_tokens toks;
        peg_tokens_of(m, a, &toks);
        peg_arena A;
        peg_init(&A, a, &toks);
        pc_grammar g;
        const int rc = gemma ? pc_gemma4(&A, &in, &g, why, sizeof(why)) : pc_qwen3_coder(&A, &in, 1, &g, why, sizeof(why));
        if (rc != 0) {
            printf("ERROR %s\n", jv_dump(a, jv_str(a, why, strlen(why)), NULL));
            jarena_free(a);
            continue;
        }
        const jv *gp = jv_get(c, "generation_prompt");
        {
            jv *o = jv_map(a);
            jv_set(a, o, "generation_prompt", (jv *)gp);
            jv_set(a, o, "format", jv_str(a, gemma ? "peg-gemma4" : "peg-native", gemma ? 10 : 10));
            printf("prompt %s\n", jv_dump(a, o, NULL));
        }
        int32_t *gpt = tokenize_input(m, gp->u.s.s, gp->u.s.n);
        pc_session s;
        pc_session_init(&s, &A, gemma ? PC_FORMAT_PEG_GEMMA4 : PC_FORMAT_PEG_NATIVE, gp->u.s.s, gp->u.s.n, gpt);
        free(gpt);
        const jv *out = jv_get(c, "output");
        const jv *given = jv_get(c, "tokens");
        int32_t *ids = malloc(sizeof(int32_t) * (out->u.s.n + 8 + (given ? given->u.l.n : 0)));
        int nt;
        if (given && given->t == J_LIST) {
            nt = (int)given->u.l.n;
            for (int i = 0; i < nt; i++) ids[i] = (int32_t)given->u.l.a[i]->u.i;
        } else {
            nt = ag_tokenize(m, out->u.s.s, out->u.s.n, 1, ids, (int)out->u.s.n + 8, why, sizeof(why));
        }
        pc_msg chat_msg = {0};
        pc_str *ids_cache = NULL;
        int n_ids = 0, failed = 0;
        next_id = 0;
        char *gen = NULL;
        int32_t *gen_tok = NULL;
        size_t gen_n = 0, n_sent = 0;
        char piece[512];
        for (int ti = 0; ti <= nt && !failed; ti++) {
            const int partial = ti < nt;
            if (partial) {
                const int k = ag_token_piece(m, ids[ti], 1, piece, sizeof(piece));
                gen = realloc(gen, gen_n + (size_t)(k > 0 ? k : 0) + 1);
                gen_tok = realloc(gen_tok, sizeof(int32_t) * (gen_n + (size_t)(k > 0 ? k : 0) + 1));
                for (int j = 0; j < k; j++) gen[gen_n + (size_t)j] = piece[j], gen_tok[gen_n + (size_t)j] = j == 0 ? ids[ti] : -1;
                gen_n += (size_t)(k > 0 ? k : 0);
                if (validate_utf8(gen, gen_n) < gen_n) continue;
                pc_session_add(&s, gen + n_sent, gen_n - n_sent, gen_tok + n_sent);
                n_sent = gen_n;
            }
            if (pc_session_parse(&s, partial, why, sizeof(why)) != 0) {
                printf("ERROR %s\n", jv_dump(a, jv_str(a, why, strlen(why)), NULL));
                failed = 1;
                break;
            }
            pc_diff *d = NULL;
            int nd = 0;
            if (!pc_msg_empty(&s.result)) {
                pc_msg nm = {0};
                pc_msg_copy(&nm, &s.result);
                pc_set_call_ids(&nm, &ids_cache, &n_ids, gen_id);
                if (pc_compute_diffs(&chat_msg, &nm, &d, &nd, why, sizeof(why)) != 0) {
                    printf("ERROR %s\n", jv_dump(a, jv_str(a, why, strlen(why)), NULL));
                    failed = 1;
                    pc_msg_free(&nm);
                    break;
                }
                pc_msg_free(&chat_msg);
                chat_msg = nm;
            }
            print_msg(a, partial ? "step" : "end", &chat_msg, d, nd);
            pc_diffs_free(d, nd);
        }
        for (int i = 0; i < n_ids; i++) free(ids_cache[i].s);
        free(ids_cache);
        free(gen);
        free(gen_tok);
        free(ids);
        pc_msg_free(&chat_msg);
        pc_session_free(&s);
        fflush(stdout);
        jarena_free(a);
    }
    jarena_free(ca);
    free(text);
    ag_model_close(m);
    return 0;
}
