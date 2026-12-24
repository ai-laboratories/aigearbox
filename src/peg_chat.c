#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "peg.h"

#define T_REASONING_BLOCK "reasoning-block"
#define T_REASONING "reasoning"
#define T_CONTENT "content"
#define T_TOOL "tool"
#define T_TOOL_OPEN "tool-open"
#define T_TOOL_CLOSE "tool-close"
#define T_TOOL_ID "tool-id"
#define T_TOOL_NAME "tool-name"
#define T_TOOL_ARGS "tool-args"
#define T_TOOL_ARG "tool-arg"
#define T_TOOL_ARG_OPEN "tool-arg-open"
#define T_TOOL_ARG_CLOSE "tool-arg-close"
#define T_TOOL_ARG_NAME "tool-arg-name"
#define T_TOOL_ARG_VALUE "tool-arg-value"
#define T_TOOL_ARG_STRING_VALUE "tool-arg-string-value"
#define G4_STRING "gemma4-string"
#define G4_STRING_CONTENT "gemma4-string-content"
#define G4_NUMBER "gemma4-number"
#define G4_BOOL "gemma4-bool"
#define G4_NULL "gemma4-null"
#define G4_ARRAY "gemma4-array"
#define G4_DICT "gemma4-dict"
#define G4_DICT_KV "gemma4-dict-kv"
#define G4_DICT_KEY "gemma4-dict-key"
#define G4_DICT_KEY_NAME "gemma4-dict-key-name"

#define COMMON_CHAT_MAX_PERMUTE 6

static size_t seq2(peg_arena *A, size_t a, size_t b) { const size_t v[2] = {a, b}; return peg_seq(A, v, 2); }
static size_t choice2(peg_arena *A, size_t a, size_t b) { const size_t v[2] = {a, b}; return peg_choice(A, v, 2); }
static size_t shl(peg_arena *A, size_t a, size_t b) {
    const size_t sp = peg_space(A);
    const size_t v[3] = {a, sp, b};
    return peg_seq(A, v, 3);
}
static size_t plus_str(peg_arena *A, size_t p, const char *s) { const size_t l = peg_literal(A, s); return seq2(A, p, l); }
static size_t str_plus(peg_arena *A, const char *s, size_t p) { const size_t l = peg_literal(A, s); return seq2(A, l, p); }

static size_t atag(peg_arena *A, const char *tag, size_t p) { const size_t t = peg_tag(A, tag, p); return peg_atomic(A, t); }

size_t pc_tag_with_safe_content(peg_arena *A, const char *tag_name, const char *marker, size_t p) {
    if (!marker || !*marker) {
        const size_t any = peg_any(A);
        const size_t c = peg_tag(A, T_CONTENT, any);
        const size_t r = peg_rule(A, tag_name, c, 0);
        return peg_zero_or_more(A, choice2(A, p, r));
    }
    const size_t u = peg_until_str(A, marker);
    const size_t any = peg_any(A);
    const size_t lit = peg_literal(A, marker);
    const size_t neg = peg_negate(A, lit);
    const size_t s1 = seq2(A, neg, any);
    const size_t s2 = seq2(A, s1, u);
    const size_t c = peg_tag(A, T_CONTENT, s2);
    const size_t chunk = peg_rule(A, tag_name, c, 0);
    return peg_zero_or_more(A, choice2(A, p, chunk));
}

typedef struct {
    peg_arena *A;
    const char *prefix;
    const size_t *parsers;
    int n;
    size_t memo[1u << COMMON_CHAT_MAX_PERMUTE];
} permute_t;

static size_t remaining_of(permute_t *P, uint32_t remaining) {
    peg_arena *A = P->A;
    if (remaining == 0) return peg_eps(A);
    if (P->memo[remaining] != PEG_NONE) return P->memo[remaining];
    size_t alternatives = peg_choice(A, NULL, 0);
    for (int i = 0; i < P->n; i++) {
        const uint32_t bit = 1u << i;
        if (remaining & bit) {
            const size_t rest = remaining_of(P, remaining & ~bit);
            const size_t s = seq2(A, P->parsers[i], rest);
            alternatives = choice2(A, alternatives, s);
        }
    }
    const size_t r = peg_rule(A, jfmt(A->a, "%s-%u", P->prefix, remaining), alternatives, 0);
    P->memo[remaining] = r;
    return r;
}

size_t pc_permute(peg_arena *A, const char *rule_prefix, const size_t *parsers, int n) {
    if (n == 0) return peg_eps(A);
    if (n == 1 || n > COMMON_CHAT_MAX_PERMUTE) return peg_seq(A, parsers, n);
    permute_t P = {A, rule_prefix, parsers, n, {0}};
    for (size_t i = 0; i < sizeof(P.memo) / sizeof(*P.memo); i++) P.memo[i] = PEG_NONE;
    return remaining_of(&P, (1u << n) - 1);
}

size_t pc_prefix(peg_arena *A, const char *s, const char *delimiter) {
    if (!*s) return peg_eps(A);
    if (!delimiter || !*delimiter) return peg_literal(A, s);
    const char *at = strstr(s, delimiter);
    return peg_literal_n(A, s, at ? (size_t)(at - s) : strlen(s));
}

static int is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

size_t pc_optspace(peg_arena *A, const char *tag) {
    size_t parser = peg_eps(A);
    const size_t n = strlen(tag);
    size_t end_of_prefix_space = n, start_of_suffix_space = n;
    for (size_t i = 0; i < n; i++)
        if (!is_space(tag[i])) { end_of_prefix_space = i; break; }
    for (size_t i = n; i > 0; i--)
        if (!is_space(tag[i - 1])) { start_of_suffix_space = i; break; }
    for (size_t i = 0; i < end_of_prefix_space; i++) {
        const size_t o = peg_optional(A, peg_literal_n(A, tag + i, 1));
        parser = seq2(A, parser, o);
    }
    const size_t mid = peg_literal_n(A, tag + end_of_prefix_space, start_of_suffix_space > end_of_prefix_space ? start_of_suffix_space - end_of_prefix_space : 0);
    parser = seq2(A, parser, mid);
    for (size_t i = start_of_suffix_space; i < n; i++) {
        const size_t o = peg_optional(A, peg_literal_n(A, tag + i, 1));
        parser = seq2(A, parser, o);
    }
    return parser;
}

static int str_eq(const jv *v, const char *s) { return v && v->t == J_STR && v->u.s.n == strlen(s) && !memcmp(v->u.s.s, s, v->u.s.n); }

static const jv *tool_parameters(jarena *a, const jv *function) {
    const jv *params = jv_get(function, "parameters");
    if (params && params->t != J_NONE && !(params->t == J_MAP && params->u.m.n == 0)) return params;
    jv *o = jv_map(a);
    jv_set(a, o, "type", jv_str(a, "object", 6));
    jv_set(a, o, "properties", jv_map(a));
    return o;
}

static const jv *tool_function(const jv *tool) {
    if (!tool || tool->t != J_MAP) return NULL;
    const jv *type = jv_get(tool, "type"), *function = jv_get(tool, "function");
    if (!type || !str_eq(type, "function") || !function) return NULL;
    return function;
}

static const char *function_name(const jv *function) {
    const jv *n = jv_get(function, "name");
    return n && n->t == J_STR ? n->u.s.s : "";
}

static int n_tools(const jv *tools) { return tools && tools->t == J_LIST ? (int)tools->u.l.n : 0; }

const jv *pc_tool_function(const jv *tool) { return tool_function(tool); }
const char *pc_function_name(const jv *function) { return function_name(function); }
const jv *pc_tool_parameters(jarena *a, const jv *function) { return tool_parameters(a, function); }

int pc_qwen3_coder(peg_arena *A, const pc_inputs *in, int supports_reasoning, pc_grammar *g, char *why, size_t why_len) {
    jarena *a = A->a;
    const int is_qwen3_coder = !supports_reasoning;
    const int has_tools = n_tools(in->tools) > 0;
    const int has_response_format = in->json_schema && in->json_schema->t == J_MAP && in->json_schema->u.m.n > 0;
    const int extract_reasoning = in->extract_reasoning;
    g->include_grammar = has_response_format || (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE);
    g->lazy = !has_response_format && in->tool_choice == PC_TOOL_CHOICE_AUTO;

    const size_t generation_prompt = peg_literal(A, "<|im_start|>assistant\n");
    const size_t te_b = peg_token(A, "</think>");
    const size_t te_a2 = peg_token(A, "</think>");
    const size_t te_a1 = peg_literal(A, "\n");
    const size_t te_a = seq2(A, te_a1, te_a2);
    const size_t think_end = choice2(A, te_a, te_b);
    const size_t tb_t = peg_token(A, "<tool_call>");
    const size_t think_body = peg_until(A, choice2(A, think_end, tb_t));
    const size_t tc_pk = peg_peek(A, peg_token(A, "<tool_call>"));
    const size_t think_close = choice2(A, think_end, tc_pk);
    const size_t re_r = peg_tag(A, T_REASONING, think_body);
    const size_t re_sp = peg_space(A);
    const size_t re_t = peg_token(A, "<think>");
    const size_t re_1 = seq2(A, re_t, re_sp);
    const size_t re_2 = seq2(A, re_1, re_r);
    const size_t reasoning_extracted = peg_optional(A, seq2(A, re_2, think_close));
    const size_t rs_sp = peg_space(A);
    const size_t rs_t = peg_token(A, "<think>");
    const size_t rs_1 = seq2(A, rs_t, rs_sp);
    const size_t rs_2 = seq2(A, rs_1, think_body);
    const size_t reasoning_skipped = peg_optional(A, seq2(A, rs_2, think_close));
    size_t reasoning = peg_eps(A);
    if (supports_reasoning && extract_reasoning) reasoning = reasoning_extracted;

    size_t root;
    if (has_response_format) {
        if (supports_reasoning && !extract_reasoning) reasoning = reasoning_skipped;
        sch_doc doc;
        if (sch_from_json(a, in->json_schema, &doc, why, why_len) != 0) return -1;
        const size_t j = peg_json(A);
        const size_t sc = peg_schema(A, j, "response-format", doc.root, 0);
        const size_t ct = peg_tag(A, T_CONTENT, sc);
        root = seq2(A, generation_prompt, shl(A, reasoning, ct));
    } else if (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE) {
        const size_t arg_close = atag(A, T_TOOL_ARG_CLOSE, peg_literal(A, "\n</parameter>\n"));
        const size_t as_u = peg_until_str(A, "\n</parameter>\n");
        const size_t as_v = peg_tag(A, T_TOOL_ARG_STRING_VALUE, as_u);
        const peg_branch br = {arg_close, PEG_NONE};
        const size_t arg_string = peg_rule(A, "xml-arg-string", peg_through(A, as_v, &br, 1, 0), 0);

        const int min_calls = in->tool_choice == PC_TOOL_CHOICE_REQUIRED ? 1 : 0;
        const size_t more = in->parallel_tool_calls ? peg_zero_or_more(A, peg_ref(A, "tool-call")) : peg_eps(A);
        size_t starts = peg_token(A, "<tool_call>");
        size_t tool_calls = peg_choice(A, NULL, 0);
        size_t tool_choice = peg_choice(A, NULL, 0);

        for (int ti = 0; ti < n_tools(in->tools); ti++) {
            const jv *function = tool_function(in->tools->u.l.a[ti]);
            if (!function) continue;
            const char *name = function_name(function);
            size_t *required_args = NULL, *optional_args = NULL;
            int n_req = 0, n_opt = 0;
            sch_doc doc;
            if (sch_from_json(a, tool_parameters(a, function), &doc, why, why_len) != 0) return -1;
            if (doc.root->kind == SK_OBJECT) {
                required_args = jarena_alloc(a, sizeof(size_t) * (size_t)(doc.root->n_props + 1));
                optional_args = jarena_alloc(a, sizeof(size_t) * (size_t)(doc.root->n_props + 1));
                for (int pi = 0; pi < doc.root->n_props; pi++) {
                    const sch_prop *param = &doc.root->props[pi];
                    const char *rule_name = jfmt(a, "tool-%d-arg-%d", ti, pi);
                    const size_t an = atag(A, T_TOOL_ARG_NAME, peg_literal(A, param->name));
                    const size_t ao1 = str_plus(A, "<parameter=", an);
                    const size_t arg_open = atag(A, T_TOOL_ARG_OPEN, plus_str(A, ao1, ">\n"));
                    sch_types types;
                    if (sch_value_types(param->schema, &types) != 0) {
                        snprintf(why, why_len, "JSON schema is nested more than %d levels deep", COMMON_RECURSIVE_LIMIT);
                        return -1;
                    }
                    size_t arg_value = peg_eps(A);
                    if (!sch_types_has(types, ST_STRING)) {
                        const size_t j = peg_json(A);
                        const size_t sc = peg_schema(A, j, jfmt(a, "%s-schema", rule_name), param->schema, 0);
                        arg_value = seq2(A, peg_tag(A, T_TOOL_ARG_VALUE, sc), arg_close);
                    } else if (sch_types_is_only(types, ST_STRING)) {
                        arg_value = arg_string;
                    } else {
                        size_t json_value = peg_choice(A, NULL, 0);
                        if (sch_types_has(types, ST_OBJECT)) json_value = choice2(A, json_value, peg_json_object(A));
                        if (sch_types_has(types, ST_ARRAY)) json_value = choice2(A, json_value, peg_json_array(A));
                        if (sch_types_has(types, ST_NUMBER) || sch_types_has(types, ST_INTEGER)) json_value = choice2(A, json_value, peg_json_number(A));
                        if (sch_types_has(types, ST_BOOLEAN)) json_value = choice2(A, json_value, peg_json_bool(A));
                        if (sch_types_has(types, ST_NULL)) json_value = choice2(A, json_value, peg_json_null(A));
                        const size_t jv_t = peg_tag(A, T_TOOL_ARG_VALUE, json_value);
                        const size_t at = peg_atomic(A, seq2(A, jv_t, arg_close));
                        arg_value = peg_gbnf(A, choice2(A, at, arg_string), "xml-arg-string");
                    }
                    const size_t arg_rule = peg_rule(A, rule_name, peg_tag(A, T_TOOL_ARG, seq2(A, arg_open, arg_value)), 0);
                    if (param->required) required_args[n_req++] = arg_rule;
                    else optional_args[n_opt++] = arg_rule;
                }
            }
            size_t args = pc_permute(A, jfmt(a, "tool-%d-args", ti), required_args, n_req);
            if (n_opt > 0) {
                const size_t z = peg_zero_or_more(A, peg_choice(A, optional_args, n_opt));
                args = seq2(A, args, z);
            }
            const size_t tn = atag(A, T_TOOL_NAME, peg_literal(A, name));
            const size_t op1 = str_plus(A, "<function=", tn);
            const size_t opener = atag(A, T_TOOL_OPEN, plus_str(A, op1, ">"));
            const size_t tcl = atag(A, T_TOOL_CLOSE, peg_literal(A, "</function>\n"));
            const size_t targs = peg_tag(A, T_TOOL_ARGS, args);
            const size_t nl = peg_literal(A, "\n");
            const size_t body = seq2(A, seq2(A, nl, targs), tcl);
            const size_t tr = peg_rule(A, jfmt(a, "tool-%d", ti), peg_tag(A, T_TOOL, seq2(A, opener, body)), 0);
            tool_choice = choice2(A, tool_choice, tr);
            if (is_qwen3_coder) {
                const size_t sp = peg_space(A);
                const size_t tk = peg_token(A, "</tool_call>");
                const size_t r1 = seq2(A, seq2(A, seq2(A, body, tk), sp), more);
                tool_calls = choice2(A, tool_calls, peg_trigger_rule(A, jfmt(a, "tool-calls-%d", ti), opener, r1));
                starts = choice2(A, starts, opener);
            }
        }
        const size_t tcb_sp = peg_space(A);
        const size_t tcb_t = peg_token(A, "</tool_call>");
        const size_t tool_call_body = seq2(A, seq2(A, tool_choice, tcb_t), tcb_sp);
        const size_t tc_nl = peg_literal(A, "\n");
        const size_t tc_t = peg_token(A, "<tool_call>");
        peg_rule(A, "tool-call", seq2(A, seq2(A, tc_t, tc_nl), tool_call_body), 0);
        const size_t tr_nl = peg_literal(A, "\n");
        const size_t tr_rest = seq2(A, seq2(A, tr_nl, tool_call_body), more);
        const size_t tr_start = peg_token(A, "<tool_call>");
        tool_calls = choice2(A, tool_calls, peg_trigger_rule(A, "tool-calls", tr_start, tr_rest));
        const size_t ce_b = seq2(A, peg_literal(A, "\n"), starts);
        const size_t ce_a = seq2(A, peg_literal(A, "\n\n"), starts);
        const size_t content_end = choice2(A, choice2(A, ce_a, ce_b), starts);
        const size_t ct = peg_tag(A, T_CONTENT, peg_until(A, content_end));
        const size_t r1 = shl(A, reasoning, ct);
        const size_t rp = peg_repeat(A, tool_calls, min_calls, 1);
        root = seq2(A, generation_prompt, shl(A, r1, rp));
    } else {
        const size_t ct = peg_tag(A, T_CONTENT, peg_rest(A));
        root = seq2(A, generation_prompt, shl(A, reasoning, ct));
    }
    peg_set_root(A, root);
    if (A->failed || peg_build(A) != 0) { snprintf(why, why_len, "%s", A->err); return -1; }
    return 0;
}

static size_t g4_dict_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t ws = peg_space(A);
    const size_t member = peg_ref(A, "gemma4-dict-kv");
    const size_t comma = peg_literal(A, ",");
    const size_t ms[3] = {comma, ws, member};
    const size_t z = peg_zero_or_more(A, peg_seq(A, ms, 3));
    const size_t members = seq2(A, member, z);
    const size_t open = peg_literal(A, "{");
    const size_t close1 = peg_literal(A, "}");
    const size_t close2 = peg_literal(A, "}");
    const size_t full_ids[3] = {members, ws, close2};
    const size_t full = peg_seq(A, full_ids, 3);
    const size_t ch = choice2(A, close1, full);
    const size_t all[3] = {open, ws, ch};
    return peg_tag(A, G4_DICT, peg_seq(A, all, 3));
}

static size_t g4_array_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t ws = peg_space(A);
    const size_t value = peg_ref(A, "gemma4-value");
    const size_t comma = peg_literal(A, ",");
    const size_t ms[3] = {comma, ws, value};
    const size_t z = peg_zero_or_more(A, peg_seq(A, ms, 3));
    const size_t elements = seq2(A, value, z);
    const size_t open = peg_literal(A, "[");
    const size_t close1 = peg_literal(A, "]");
    const size_t close2 = peg_literal(A, "]");
    const size_t full_ids[3] = {elements, ws, close2};
    const size_t full = peg_seq(A, full_ids, 3);
    const size_t ch = choice2(A, close1, full);
    const size_t all[3] = {open, ws, ch};
    return peg_tag(A, G4_ARRAY, peg_seq(A, all, 3));
}

static size_t g4_value_body(peg_arena *A, void *ud) {
    (void)ud;
    const size_t s = peg_ref(A, "gemma4-string"), d = peg_ref(A, "gemma4-dict"), a = peg_ref(A, "gemma4-array"), n = peg_ref(A, "gemma4-number"),
                 b = peg_ref(A, "gemma4-bool"), z = peg_ref(A, "gemma4-null");
    const size_t v[6] = {s, d, a, n, b, z};
    return peg_choice(A, v, 6);
}

static size_t g4_quoted_key(peg_arena *A, const char *q, const char *cls) {
    const size_t close = peg_literal(A, q);
    const size_t name = peg_tag(A, G4_DICT_KEY_NAME, peg_chars(A, cls, 1, -1));
    const size_t open = peg_literal(A, q);
    return seq2(A, seq2(A, open, name), close);
}

static void gemma4_value_rules(peg_arena *A) {
    const size_t string_delim = peg_token(A, "<|\"|>");
    const size_t sc = peg_tag(A, G4_STRING_CONTENT, peg_until(A, string_delim));
    peg_rule(A, "gemma4-string", peg_tag(A, G4_STRING, seq2(A, seq2(A, string_delim, sc), string_delim)), 0);
    peg_rule(A, "gemma4-bool", peg_tag(A, G4_BOOL, peg_json_bool(A)), 0);
    peg_rule(A, "gemma4-null", peg_tag(A, G4_NULL, peg_json_null(A)), 0);
    peg_rule(A, "gemma4-number", peg_tag(A, G4_NUMBER, peg_json_number(A)), 0);
    const size_t colon = peg_literal(A, ":");
    const size_t k1n = peg_tag(A, G4_DICT_KEY_NAME, peg_until(A, string_delim));
    const size_t k1 = seq2(A, seq2(A, string_delim, k1n), string_delim);
    const size_t k2 = g4_quoted_key(A, "\"", "[^\"]");
    const size_t k3 = g4_quoted_key(A, "'", "[^']");
    const size_t k4 = peg_tag(A, G4_DICT_KEY_NAME, peg_chars(A, "[^:}]", 1, -1));
    const size_t ks[4] = {k1, k2, k3, k4};
    const size_t kc = peg_choice(A, ks, 4);
    peg_rule(A, "gemma4-dict-key", peg_tag(A, G4_DICT_KEY, seq2(A, kc, colon)), 0);
    const size_t kv_v = peg_ref(A, "gemma4-value");
    const size_t kv_sp = peg_space(A);
    const size_t kv_k = peg_ref(A, "gemma4-dict-key");
    peg_rule(A, "gemma4-dict-kv", peg_tag(A, G4_DICT_KV, seq2(A, seq2(A, kv_k, kv_sp), kv_v)), 0);
    peg_rule_fn(A, "gemma4-dict", g4_dict_body, NULL, 0);
    peg_rule_fn(A, "gemma4-array", g4_array_body, NULL, 0);
    peg_rule_fn(A, "gemma4-value", g4_value_body, NULL, 0);
}

typedef struct {
    peg_arena *A;
    const char *root;
    int depth;
    const sch **ref_target;
    const char **ref_rule;
    int n_refs, cap_refs;
    jmp_buf *fail;
} g4s;

static size_t g4s_visit(g4s *G, const sch *node, const char *name);

static int g4s_shaped(const sch *node) {
    switch (node->kind) {
    case SK_REF: return node->target != NULL;
    case SK_ANY_OF:
        for (int i = 0; i < node->n_kids; i++)
            if (g4s_shaped(node->kids[i])) return 1;
        return 0;
    case SK_ALL_OF: return node->n_kids == 1 && g4s_shaped(node->kids[0]);
    case SK_ARRAY:
    case SK_TUPLE:
    case SK_OBJECT: return 1;
    default: return 0;
    }
}

static int ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int ascii_alnum(unsigned char c) { return ascii_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

static size_t g4s_name(peg_arena *A, const char *key) { return peg_tag(A, G4_DICT_KEY_NAME, peg_literal(A, key)); }

static size_t g4s_key(g4s *G, const char *key) {
    peg_arena *A = G->A;
    int identifier = key[0] && !ascii_digit((unsigned char)key[0]);
    for (const char *c = key; *c; c++)
        if (!ascii_alnum((unsigned char)*c) && *c != '_') identifier = 0;
    if (identifier) {
        const size_t colon = peg_literal(A, ":");
        const size_t n = g4s_name(A, key);
        return peg_tag(A, G4_DICT_KEY, seq2(A, n, colon));
    }
    size_t alts = peg_choice(A, NULL, 0);
    if (key[0] && !strpbrk(key, ":}") && !strchr("'\"<", key[0])) alts = choice2(A, alts, g4s_name(A, key));
    {
        const size_t t2 = peg_token(A, "<|\"|>");
        const size_t n = g4s_name(A, key);
        const size_t t1 = peg_token(A, "<|\"|>");
        alts = choice2(A, alts, seq2(A, seq2(A, t1, n), t2));
    }
    if (!strchr(key, '\'')) {
        const size_t q2 = peg_literal(A, "'");
        const size_t n = g4s_name(A, key);
        const size_t q1 = peg_literal(A, "'");
        alts = choice2(A, alts, seq2(A, seq2(A, q1, n), q2));
    }
    if (!strchr(key, '"')) {
        const size_t q2 = peg_literal(A, "\"");
        const size_t n = g4s_name(A, key);
        const size_t q1 = peg_literal(A, "\"");
        alts = choice2(A, alts, seq2(A, seq2(A, q1, n), q2));
    }
    const size_t colon = peg_literal(A, ":");
    return peg_tag(A, G4_DICT_KEY, seq2(A, alts, colon));
}

typedef struct { g4s *G; const sch *target; const char *name; } g4s_ref_ud;
static size_t g4s_ref_body(peg_arena *A, void *ud) {
    (void)A;
    const g4s_ref_ud *u = ud;
    return g4s_visit(u->G, u->target, jfmt(A->a, "%s-value", u->name));
}

static size_t g4s_visit_ref(g4s *G, const sch *ref) {
    peg_arena *A = G->A;
    if (!ref->target) return peg_ref(A, "gemma4-value");
    for (int i = 0; i < G->n_refs; i++)
        if (G->ref_target[i] == ref->target) return peg_ref(A, G->ref_rule[i]);
    const char *rule = jfmt(A->a, "%s-ref-%d", G->root, G->n_refs);
    if (G->n_refs == G->cap_refs) {
        const int cap = G->cap_refs ? G->cap_refs * 2 : 8;
        const sch **t = jarena_alloc(A->a, sizeof(*t) * (size_t)cap);
        const char **r = jarena_alloc(A->a, sizeof(*r) * (size_t)cap);
        if (G->n_refs) memcpy(t, G->ref_target, sizeof(*t) * (size_t)G->n_refs), memcpy(r, G->ref_rule, sizeof(*r) * (size_t)G->n_refs);
        G->ref_target = t, G->ref_rule = r, G->cap_refs = cap;
    }
    G->ref_target[G->n_refs] = ref->target, G->ref_rule[G->n_refs] = rule, G->n_refs++;
    g4s_ref_ud ud = {G, ref->target, rule};
    return peg_rule_fn(A, rule, g4s_ref_body, &ud, 0);
}

static size_t g4s_visit_any_of(g4s *G, const sch *node, const char *name) {
    peg_arena *A = G->A;
    if (!g4s_shaped(node)) return peg_ref(A, "gemma4-value");
    if (node->n_kids == 1) return g4s_visit(G, node->kids[0], name);
    size_t alts = peg_choice(A, NULL, 0);
    int loose = 0;
    for (int i = 0; i < node->n_kids; i++) {
        if (g4s_shaped(node->kids[i])) alts = choice2(A, alts, g4s_visit(G, node->kids[i], jfmt(A->a, "%s-%d", name, i)));
        else loose = 1;
    }
    if (loose) alts = choice2(A, alts, peg_ref(A, "gemma4-value"));
    return peg_rule(A, name, alts, 0);
}

static size_t g4s_visit_array(g4s *G, const sch *node, const char *name) {
    peg_arena *A = G->A;
    const size_t ws = peg_space(A);
    const size_t item = node->items && g4s_shaped(node->items) ? g4s_visit(G, node->items, jfmt(A->a, "%s-item", name)) : peg_ref(A, "gemma4-value");
    const size_t comma = peg_literal(A, ",");
    const size_t z = peg_zero_or_more(A, seq2(A, seq2(A, comma, ws), item));
    const size_t elements = seq2(A, item, z);
    const size_t close2 = peg_literal(A, "]");
    const size_t full = seq2(A, seq2(A, elements, ws), close2);
    const size_t close1 = peg_literal(A, "]");
    const size_t ch = choice2(A, close1, full);
    const size_t open = peg_literal(A, "[");
    const size_t body = seq2(A, seq2(A, open, ws), ch);
    return peg_rule(A, name, peg_tag(A, G4_ARRAY, body), 0);
}

static size_t g4s_visit_tuple(g4s *G, const sch *node, const char *name) {
    peg_arena *A = G->A;
    const size_t ws = peg_space(A);
    size_t items = peg_seq(A, NULL, 0);
    for (int i = 0; i < node->n_kids; i++) {
        if (i > 0) {
            const size_t comma = peg_literal(A, ",");
            items = seq2(A, seq2(A, items, comma), ws);
        }
        const size_t v = g4s_visit(G, node->kids[i], jfmt(A->a, "%s-%d", name, i));
        items = seq2(A, items, v);
    }
    const size_t close = peg_literal(A, "]");
    const size_t open = peg_literal(A, "[");
    const size_t body = seq2(A, seq2(A, seq2(A, seq2(A, open, ws), items), ws), close);
    return peg_rule(A, name, peg_tag(A, G4_ARRAY, body), 0);
}

static int lower_less(const char *a, const char *b) {
    for (;; a++, b++) {
        unsigned char x = (unsigned char)*a, y = (unsigned char)*b;
        if (x >= 'A' && x <= 'Z') x = (unsigned char)(x + 32);
        if (y >= 'A' && y <= 'Z') y = (unsigned char)(y + 32);
        if (!x || !y || x != y) return x < y;
    }
}

static size_t g4s_visit_object(g4s *G, const sch *node, const char *name) {
    peg_arena *A = G->A;
    const size_t ws = peg_space(A);
    const int n = node->n_props;
    const sch_prop **props = jarena_alloc(A->a, sizeof(*props) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) {
        const sch_prop *p = &node->props[i];
        int j = i;
        while (j > 0 && lower_less(p->name, props[j - 1]->name)) props[j] = props[j - 1], j--;
        props[j] = p;
    }
    if (n == 0) {
        if (node->additional) return peg_ref(A, "gemma4-dict");
        const size_t close = peg_literal(A, "}");
        const size_t open = peg_literal(A, "{");
        return peg_rule(A, name, peg_tag(A, G4_DICT, seq2(A, seq2(A, open, ws), close)), 0);
    }
    size_t rest = PEG_NONE, first = PEG_NONE;
    if (node->additional) {
        const size_t kv = peg_ref(A, "gemma4-dict-kv");
        const size_t comma = peg_literal(A, ",");
        rest = peg_zero_or_more(A, seq2(A, seq2(A, comma, ws), kv));
        first = peg_optional(A, seq2(A, kv, rest));
    }
    for (int i = n; i-- > 0;) {
        const sch_prop *prop = props[i];
        const size_t value = g4s_visit(G, prop->schema, jfmt(A->a, "%s-%d", name, i));
        const size_t key = g4s_key(G, prop->name);
        const size_t kv = peg_tag(A, G4_DICT_KV, seq2(A, seq2(A, key, ws), value));
        const size_t comma = peg_literal(A, ",");
        size_t rest_i = seq2(A, seq2(A, comma, ws), kv);
        if (rest != PEG_NONE) rest_i = seq2(A, rest_i, rest);
        size_t first_i = rest != PEG_NONE ? seq2(A, kv, rest) : kv;
        if (!prop->required) {
            const size_t comma2 = peg_literal(A, ",");
            rest_i = peg_optional(A, seq2(A, seq2(A, comma2, ws), kv));
            if (rest != PEG_NONE) rest_i = seq2(A, rest_i, rest);
            first_i = first != PEG_NONE ? choice2(A, first_i, first) : peg_optional(A, first_i);
        }
        if (i > 0) rest = peg_rule(A, jfmt(A->a, "%s-rest-%d", name, i), rest_i, 0);
        first = first_i;
    }
    const size_t close = peg_literal(A, "}");
    const size_t open = peg_literal(A, "{");
    const size_t body = seq2(A, seq2(A, seq2(A, seq2(A, open, ws), first), ws), close);
    return peg_rule(A, name, peg_tag(A, G4_DICT, body), 0);
}

static size_t g4s_visit(g4s *G, const sch *node, const char *name) {
    if (++G->depth > COMMON_RECURSIVE_LIMIT) longjmp(*G->fail, 1);
    size_t r;
    switch (node->kind) {
    case SK_REF: r = g4s_visit_ref(G, node); break;
    case SK_ANY_OF: r = g4s_visit_any_of(G, node, name); break;
    case SK_ALL_OF: r = node->n_kids == 1 ? g4s_visit(G, node->kids[0], name) : peg_ref(G->A, "gemma4-value"); break;
    case SK_ARRAY: r = g4s_visit_array(G, node, name); break;
    case SK_TUPLE: r = g4s_visit_tuple(G, node, name); break;
    case SK_OBJECT: r = g4s_visit_object(G, node, name); break;
    default: r = peg_ref(G->A, "gemma4-value"); break;
    }
    G->depth--;
    return r;
}

static size_t g4s_args(peg_arena *A, const char *root, const sch *s) {
    jmp_buf fail;
    g4s G = {A, root, 0, NULL, NULL, 0, 0, &fail};
    if (setjmp(fail) != 0) return PEG_NONE;
    return g4s_visit(&G, s, root);
}

int pc_gemma4(peg_arena *A, const pc_inputs *in, pc_grammar *g, char *why, size_t why_len) {
    jarena *a = A->a;
    const int has_tools = n_tools(in->tools) > 0;
    const int has_response_format = in->json_schema && in->json_schema->t == J_MAP;
    const int extract_reasoning = in->extract_reasoning;
    g->include_grammar = has_response_format || (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE);
    g->lazy = !(has_response_format || (has_tools && in->tool_choice == PC_TOOL_CHOICE_REQUIRED));

    const size_t st_l = peg_literal(A, "model\n");
    const size_t st_t = peg_token(A, "<|turn>");
    const size_t start = peg_rule(A, "start", peg_optional(A, seq2(A, st_t, st_l)), 0);
    const size_t channel_start = peg_token(A, "<|channel>");
    const size_t channel_end = peg_token(A, "<channel|>");
    const size_t think_start = seq2(A, channel_start, peg_literal(A, "thought"));
    const size_t tool_call_start = peg_token(A, "<|tool_call>");
    const size_t think_end = choice2(A, channel_end, peg_peek(A, tool_call_start));
    if (extract_reasoning) {
        const size_t r = peg_tag(A, T_REASONING, peg_until(A, choice2(A, channel_end, tool_call_start)));
        const size_t sp = peg_space(A);
        peg_rule(A, "thought", seq2(A, seq2(A, seq2(A, think_start, sp), r), think_end), 0);
    } else {
        const size_t u = peg_until(A, choice2(A, channel_end, tool_call_start));
        const size_t sp = peg_space(A);
        peg_rule(A, "thought", peg_tag(A, T_CONTENT, seq2(A, seq2(A, seq2(A, think_start, sp), u), think_end)), 0);
    }
    const size_t ng = peg_negate(A, peg_literal(A, "thought"));
    const size_t consume_empty_channels = peg_gbnf(A, peg_zero_or_more(A, seq2(A, channel_start, ng)), "");
    const size_t th_n = peg_negate(A, channel_start);
    const size_t th_r = peg_ref(A, "thought");
    const size_t th_p = peg_peek(A, channel_start);
    const size_t thought = choice2(A, seq2(A, seq2(A, th_p, consume_empty_channels), th_r), th_n);

    size_t root;
    if (has_response_format) {
        sch_doc doc;
        const size_t l1 = peg_literal(A, "```json");
        if (sch_from_json(a, in->json_schema, &doc, why, why_len) != 0) return -1;
        const size_t j = peg_json(A);
        const size_t ct = peg_tag(A, T_CONTENT, peg_schema(A, j, "response-format-schema", doc.root, 0));
        const size_t r1 = shl(A, l1, ct);
        const size_t l2 = peg_literal(A, "```");
        const size_t response_format = shl(A, r1, l2);
        const size_t o = peg_optional(A, thought);
        root = seq2(A, seq2(A, start, o), response_format);
    } else if (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE) {
        gemma4_value_rules(A);
        size_t tool_choice = peg_choice(A, NULL, 0);
        for (int ti = 0; ti < n_tools(in->tools); ti++) {
            const jv *function = tool_function(in->tools->u.l.a[ti]);
            if (!function) continue;
            const char *name = function_name(function);
            size_t args = peg_ref(A, "gemma4-dict");
            char swhy[512];
            sch_doc doc;
            if (sch_from_json(a, tool_parameters(a, function), &doc, swhy, sizeof(swhy)) != 0) {
                fprintf(stderr, "pc_gemma4: tool %s uses the generic argument parser: %s\n", name, swhy);
            } else if (doc.root->kind == SK_OBJECT) {
                const size_t held = g4s_args(A, jfmt(a, "tool-%d-args", ti), doc.root);
                if (held != PEG_NONE) args = held;
                else fprintf(stderr, "pc_gemma4: tool %s uses the generic argument parser: JSON schema is nested more than %d levels deep\n",
                             name, COMMON_RECURSIVE_LIMIT);
            }
            const size_t pk = peg_peek(A, peg_literal(A, "{"));
            const size_t tn = atag(A, T_TOOL_NAME, peg_literal(A, name));
            const size_t open = atag(A, T_TOOL_OPEN, seq2(A, tn, pk));
            const size_t targs = peg_tag(A, T_TOOL_ARGS, args);
            const size_t tr = peg_rule(A, jfmt(a, "tool-%d", ti), peg_tag(A, T_TOOL, seq2(A, open, targs)), 0);
            tool_choice = choice2(A, tool_choice, tr);
        }
        const size_t tk = peg_token(A, "<tool_call|>");
        const size_t call = peg_literal(A, "call:");
        const size_t tool_call_rest = seq2(A, seq2(A, call, tool_choice), tk);
        const size_t tool_call = peg_rule(A, "tool-call", seq2(A, tool_call_start, tool_call_rest), 0);
        const size_t more = in->parallel_tool_calls ? peg_zero_or_more(A, tool_call) : peg_eps(A);
        const size_t tool_calls = peg_trigger_rule(A, "tool-calls", tool_call_start, seq2(A, tool_call_rest, more));
        if (in->tool_choice == PC_TOOL_CHOICE_REQUIRED) {
            root = seq2(A, seq2(A, start, thought), tool_calls);
        } else {
            const size_t scan_to_toolcall = peg_rule(A, "scan-to-toolcall", peg_until(A, tool_call_start), 0);
            const size_t u = peg_until(A, choice2(A, choice2(A, channel_start, channel_end), tool_call_start));
            const size_t content = peg_rule(A, "content", peg_tag(A, T_CONTENT, u), 0);
            const size_t message = peg_rule(A, "message", seq2(A, thought, content), 0);
            const size_t o = peg_optional(A, tool_calls);
            const size_t z = peg_zero_or_more(A, message);
            root = seq2(A, seq2(A, seq2(A, start, z), scan_to_toolcall), o);
        }
    } else {
        const size_t u = peg_until(A, choice2(A, channel_start, channel_end));
        const size_t content = peg_rule(A, "content", peg_tag(A, T_CONTENT, u), 0);
        const size_t message = peg_rule(A, "message", seq2(A, thought, content), 0);
        root = seq2(A, start, peg_one_or_more(A, message));
    }
    peg_set_root(A, root);
    if (A->failed || peg_build(A) != 0) { snprintf(why, why_len, "%s", A->err); return -1; }
    return 0;
}

int pc_gpt_oss(peg_arena *A, const pc_inputs *in, pc_grammar *g, char *why, size_t why_len) {
    jarena *a = A->a;
    const int has_tools = n_tools(in->tools) > 0;
    const int has_response_format = in->json_schema && in->json_schema->t == J_MAP && in->json_schema->u.m.n > 0;
    const int extract_reasoning = in->extract_reasoning;
    g->include_grammar = has_response_format || (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE);
    g->lazy = !has_response_format && in->tool_choice == PC_TOOL_CHOICE_AUTO;

    const size_t sa_t = peg_token(A, "<|start|>");
    const size_t start_assistant = seq2(A, sa_t, peg_literal(A, "assistant"));
    const size_t start = peg_rule(A, "start", start_assistant, 0);
    const size_t end = peg_rule(A, "end", peg_token(A, "<|end|>"), 0);
    const size_t content = peg_rule(A, "message-content", peg_until(A, peg_token(A, "<|end|>")), 0);
    const size_t ch_t = peg_token(A, "<|channel|>");
    const size_t ch_c = peg_literal(A, "commentary");
    const size_t channel = seq2(A, ch_t, choice2(A, ch_c, peg_literal(A, "analysis")));
    const size_t constrain_type = peg_chars(A, "[A-Za-z0-9_-]", 1, -1);
    const size_t cn_sp = peg_chars(A, "[ ]", 1, -1);
    const size_t cn_1 = seq2(A, cn_sp, peg_optional(A, peg_token(A, "<|constrain|>")));
    const size_t constraint = peg_optional(A, seq2(A, cn_1, constrain_type));
    const size_t st_t = peg_token(A, "<|channel|>");
    const size_t st_1 = seq2(A, st_t, peg_literal(A, "commentary"));
    const size_t stray_commentary = peg_optional(A, seq2(A, st_1, peg_optional(A, peg_literal(A, " to=assistant"))));
    const size_t san_1 = seq2(A, stray_commentary, peg_token(A, "<|channel|>"));
    const size_t san_2 = seq2(A, san_1, peg_literal(A, "analysis"));
    const size_t start_analysis = seq2(A, san_2, peg_token(A, "<|message|>"));
    if (extract_reasoning) {
        const size_t an_1 = seq2(A, start_analysis, peg_tag(A, T_REASONING, content));
        peg_rule(A, "analysis", seq2(A, an_1, end), 0);
    } else {
        const size_t an_1 = seq2(A, start_analysis, content);
        peg_rule(A, "analysis", peg_tag(A, T_CONTENT, seq2(A, an_1, end)), 0);
    }
    const size_t analysis = peg_ref(A, "analysis");
    const size_t pr_t = peg_token(A, "<|channel|>");
    const size_t pr_1 = seq2(A, pr_t, peg_literal(A, "commentary"));
    const size_t pr_2 = seq2(A, pr_1, peg_token(A, "<|message|>"));
    const size_t pr_3 = seq2(A, pr_2, peg_tag(A, T_CONTENT, content));
    const size_t preamble = peg_rule(A, "preamble", seq2(A, pr_3, end), 0);
    const size_t fm_1 = seq2(A, stray_commentary, peg_token(A, "<|channel|>"));
    const size_t fm_2 = seq2(A, fm_1, peg_literal(A, "final"));
    const size_t fm_3 = seq2(A, fm_2, constraint);
    const size_t fm_4 = seq2(A, fm_3, peg_token(A, "<|message|>"));
    const size_t final_msg = peg_rule(A, "final", seq2(A, fm_4, peg_tag(A, T_CONTENT, content)), 0);
    const size_t un_1 = seq2(A, peg_optional(A, channel), peg_literal(A, " to="));
    const size_t un_2 = seq2(A, seq2(A, un_1, content), end);
    const size_t unsolicited = peg_rule(A, "unsolicited", peg_atomic(A, un_2), 0);
    const size_t any = peg_rule(A, "any", choice2(A, preamble, analysis), 0);

    size_t root;
    if (has_response_format) {
        sch_doc doc;
        if (sch_from_json(a, in->json_schema, &doc, why, why_len) != 0) return -1;
        const size_t rf_t = peg_token(A, "<|channel|>");
        const size_t rf_1 = seq2(A, rf_t, peg_literal(A, "final"));
        const size_t rf_2 = seq2(A, seq2(A, rf_1, constraint), peg_token(A, "<|message|>"));
        const size_t rf_sc = peg_schema(A, peg_json(A), "response-format-schema", doc.root, 0);
        const size_t response_format = peg_rule(A, "response-format", seq2(A, rf_2, peg_tag(A, T_CONTENT, rf_sc)), 0);
        const size_t z = peg_zero_or_more(A, seq2(A, start, analysis));
        root = seq2(A, seq2(A, z, start), response_format);
    } else if (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE) {
        size_t in_role = peg_choice(A, NULL, 0), in_channel = peg_choice(A, NULL, 0);
        for (int ti = 0; ti < n_tools(in->tools); ti++) {
            const jv *function = tool_function(in->tools->u.l.a[ti]);
            if (!function) continue;
            const char *name = function_name(function);
            sch_doc doc;
            if (sch_from_json(a, tool_parameters(a, function), &doc, why, why_len) != 0) return -1;
            const size_t func_name = atag(A, T_TOOL_NAME, peg_literal(A, name));
            const size_t sc = peg_schema(A, peg_json(A), jfmt(a, "tool-%d-schema", ti), doc.root, 0);
            const size_t args = peg_tag(A, T_TOOL_ARGS, sc);
            const size_t ir_1 = seq2(A, seq2(A, func_name, channel), constraint);
            const size_t ir_2 = peg_atomic(A, seq2(A, ir_1, peg_token(A, "<|message|>")));
            in_role = choice2(A, in_role, peg_rule(A, jfmt(a, "tool-%d-in-role", ti), seq2(A, ir_2, args), 0));
            const size_t ic_1 = seq2(A, func_name, constraint);
            const size_t ic_2 = peg_atomic(A, seq2(A, ic_1, peg_token(A, "<|message|>")));
            in_channel = choice2(A, in_channel, peg_rule(A, jfmt(a, "tool-%d-in-channel", ti), seq2(A, ic_2, args), 0));
        }
        const size_t to_functions = atag(A, T_TOOL_OPEN, peg_literal(A, " to=functions."));
        const size_t tr_a = peg_trigger_rule(A, "tool-call-in-role", seq2(A, start_assistant, to_functions), in_role);
        const size_t tr_b = peg_trigger_rule(A, "tool-call-in-channel", seq2(A, seq2(A, start_assistant, channel), to_functions), in_channel);
        const size_t tool_call = choice2(A, tr_a, tr_b);
        const size_t z = peg_zero_or_more(A, seq2(A, start, any));
        root = in->tool_choice == PC_TOOL_CHOICE_REQUIRED ? seq2(A, z, tool_call)
                                                           : seq2(A, z, choice2(A, tool_call, seq2(A, start, final_msg)));
    } else {
        const size_t z = peg_zero_or_more(A, seq2(A, start, any));
        root = seq2(A, seq2(A, z, start), choice2(A, final_msg, unsolicited));
    }
    peg_set_root(A, root);
    if (A->failed || peg_build(A) != 0) { snprintf(why, why_len, "%s", A->err); return -1; }
    return 0;
}

#define INK_HEADER "<|message_model|>"
#define INK_THINK "<|content_thinking|>"
#define INK_TEXT "<|content_text|>"
#define INK_TOOL_JSON "<|content_invoke_tool_json|>"
#define INK_END "<|end_message|>"

static size_t ink_tool_body(peg_arena *A, size_t json_name) {
    const size_t open = atag(A, T_TOOL_OPEN, peg_literal(A, "{"));
    const size_t name_v = seq2(A, seq2(A, peg_literal(A, "\""), atag(A, T_TOOL_NAME, json_name)), peg_literal(A, "\""));
    const size_t name_m = peg_json_member(A, "name", name_v);
    const size_t args_m = peg_json_member(A, "args", peg_tag(A, T_TOOL_ARGS, peg_json(A)));
    const size_t close = seq2(A, atag(A, T_TOOL_CLOSE, peg_literal(A, "}")), peg_token(A, INK_END));
    return shl(A, shl(A, shl(A, shl(A, open, name_m), peg_literal(A, ",")), args_m), close);
}

int pc_inkling(peg_arena *A, const pc_inputs *in, pc_grammar *g, char *why, size_t why_len) {
    jarena *a = A->a;
    const int has_tools = n_tools(in->tools) > 0;
    const int has_response_format = in->json_schema && in->json_schema->t == J_MAP;
    const int use_tools = has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE;
    g->include_grammar = has_response_format || use_tools;
    g->lazy = !has_response_format && in->tool_choice == PC_TOOL_CHOICE_AUTO;

    const size_t header = peg_token(A, INK_HEADER);
    const size_t end = peg_token(A, INK_END);
    const size_t think = peg_token(A, INK_THINK);
    size_t thinking;
    if (in->extract_reasoning) {
        thinking = peg_rule(A, "thinking", seq2(A, seq2(A, think, peg_tag(A, T_REASONING, peg_until(A, end))), end), 0);
    } else {
        const size_t c1 = peg_atomic(A, peg_tag(A, T_CONTENT, think));
        thinking = peg_rule(A, "thinking", seq2(A, c1, peg_tag(A, T_CONTENT, seq2(A, peg_until(A, end), end))), 0);
    }
    const size_t text = peg_rule(A, "text", seq2(A, seq2(A, peg_token(A, INK_TEXT), peg_tag(A, T_CONTENT, peg_until(A, end))), end), 0);
    size_t root;
    if (has_response_format) {
        sch_doc doc;
        if (sch_from_json(a, in->json_schema, &doc, why, why_len) != 0) return -1;
        const size_t rf = peg_rule(A, "response-format", peg_tag(A, T_CONTENT, peg_schema(A, peg_json(A), "response-format-schema", doc.root, 0)), 0);
        const size_t z = peg_zero_or_more(A, seq2(A, header, thinking));
        root = seq2(A, seq2(A, seq2(A, seq2(A, z, header), peg_token(A, INK_TEXT)), rf), end);
    } else {
        const size_t blocks = peg_zero_or_more(A, seq2(A, header, choice2(A, thinking, text)));
        if (!use_tools) root = blocks;
        else {
            const size_t tool_json = peg_token(A, INK_TOOL_JSON);
            if (in->tool_choice == PC_TOOL_CHOICE_REQUIRED) {
                size_t tool_choice = peg_choice(A, NULL, 0);
                for (int ti = 0; ti < n_tools(in->tools); ti++) {
                    const jv *function = tool_function(in->tools->u.l.a[ti]);
                    if (!function) continue;
                    const char *name = function_name(function);
                    size_t ql = 0;
                    const char *qd = jv_dump(a, jv_str(a, name, strlen(name)), &ql);
                    const size_t json_name = qd && ql >= 2 ? peg_literal_n(A, qd + 1, ql - 2) : peg_literal(A, name);
                    const size_t body = seq2(A, seq2(A, peg_optional(A, peg_literal(A, name)), tool_json), ink_tool_body(A, json_name));
                    tool_choice = choice2(A, tool_choice, peg_rule(A, jfmt(a, "tool-%d", ti), peg_tag(A, T_TOOL, body), 0));
                }
                const size_t calls = in->parallel_tool_calls ? seq2(A, tool_choice, peg_zero_or_more(A, seq2(A, header, tool_choice))) : tool_choice;
                root = seq2(A, seq2(A, blocks, header), calls);
            } else {
                const size_t name = peg_until(A, tool_json);
                const size_t body = ink_tool_body(A, peg_string_content(A, '"'));
                const size_t next = peg_rule(A, "tool-call", seq2(A, header, peg_tag(A, T_TOOL, seq2(A, seq2(A, name, tool_json), body))), 0);
                const size_t more = in->parallel_tool_calls ? peg_zero_or_more(A, next) : peg_eps(A);
                const size_t calls = seq2(A, seq2(A, header, name), peg_trigger_rule(A, "tool-calls", tool_json, seq2(A, body, more)));
                root = seq2(A, blocks, peg_optional(A, calls));
            }
        }
    }
    peg_set_root(A, root);
    if (A->failed || peg_build(A) != 0) { snprintf(why, why_len, "%s", A->err); return -1; }
    return 0;
}

int pc_grammar_text(const peg_arena *A, int lazy, char **out, char *why, size_t why_len) {
    jsg *c = jsg_new(A->a, 0);
    if (peg_build_grammar(A, c, lazy, why, why_len) != 0) return -1;
    return jsg_finish(c, out, why, why_len);
}

static void pcs_add(pc_str *s, const char *p, size_t n) {
    if (s->n + n + 1 > s->cap) {
        size_t c = s->cap ? s->cap : 64;
        while (c < s->n + n + 1) c *= 2;
        s->s = realloc(s->s, c);
        s->cap = c;
    }
    if (n) memcpy(s->s + s->n, p, n);
    s->n += n;
    s->s[s->n] = 0;
}
static void pcs_set(pc_str *s, const char *p, size_t n) { s->n = 0; pcs_add(s, p, n); }
void pc_str_add(pc_str *s, const char *p, size_t n) { pcs_add(s, p, n); }
void pc_str_set(pc_str *s, const char *p, size_t n) { pcs_set(s, p, n); }
static void pcs_adds(pc_str *s, const char *p) { pcs_add(s, p, strlen(p)); }
static void pcs_free(pc_str *s) { free(s->s); *s = (pc_str){0}; }
static void pcs_copy(pc_str *d, const pc_str *s) { pcs_set(d, s->s ? s->s : "", s->n); }
static int pcs_eq(const pc_str *a, const pc_str *b) { return a->n == b->n && (!a->n || !memcmp(a->s, b->s, a->n)); }

static void call_free(pc_call *c) { pcs_free(&c->name), pcs_free(&c->arguments), pcs_free(&c->id); }
static void call_copy(pc_call *d, const pc_call *s) { pcs_copy(&d->name, &s->name), pcs_copy(&d->arguments, &s->arguments), pcs_copy(&d->id, &s->id); }

void pc_msg_free(pc_msg *m) {
    pcs_free(&m->content), pcs_free(&m->reasoning);
    for (int i = 0; i < m->n_calls; i++) call_free(&m->calls[i]);
    free(m->calls);
    *m = (pc_msg){0};
}
int pc_msg_empty(const pc_msg *m) { return !m->content.n && !m->reasoning.n && !m->n_calls; }
static pc_call *msg_push(pc_msg *m, const pc_call *c) {
    if (m->n_calls == m->cap_calls) {
        m->cap_calls = m->cap_calls ? m->cap_calls * 2 : 4;
        m->calls = realloc(m->calls, sizeof(pc_call) * (size_t)m->cap_calls);
    }
    pc_call *d = &m->calls[m->n_calls++];
    *d = (pc_call){0};
    call_copy(d, c);
    return d;
}
void pc_msg_copy(pc_msg *d, const pc_msg *s) {
    pc_msg_free(d);
    pcs_copy(&d->content, &s->content), pcs_copy(&d->reasoning, &s->reasoning);
    for (int i = 0; i < s->n_calls; i++) msg_push(d, &s->calls[i]);
}

static int c_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }
static void trim_trailing(const char *s, size_t *n) { while (*n && c_space((unsigned char)s[*n - 1])) (*n)--; }
static const char *trim1(const char *s, size_t *n) {
    if (*n && c_space((unsigned char)s[0])) s++, (*n)--;
    trim_trailing(s, n);
    return s;
}

static int utf8_strict(const char *str, size_t n, char *why, size_t why_len) {
    const unsigned char *s = (const unsigned char *)str;
    for (size_t i = 0; i < n;) {
        const unsigned char c = s[i];
        int k;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c < 0x80) { i++; continue; }
        else if (c >= 0xC2 && c <= 0xDF) k = 1;
        else if (c == 0xE0) k = 2, lo = 0xA0;
        else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) k = 2;
        else if (c == 0xED) k = 2, hi = 0x9F;
        else if (c == 0xF0) k = 3, lo = 0x90;
        else if (c >= 0xF1 && c <= 0xF3) k = 3;
        else if (c == 0xF4) k = 3, hi = 0x8F;
        else { snprintf(why, why_len, "[json.exception.type_error.316] invalid UTF-8 byte at index %zu: 0x%02X", i, c); return -1; }
        for (int j = 1; j <= k; j++) {
            if (i + (size_t)j >= n) {
                snprintf(why, why_len, "[json.exception.type_error.316] incomplete UTF-8 string; last byte: 0x%02X", s[n - 1]);
                return -1;
            }
            const unsigned char d = s[i + (size_t)j];
            if (d < (j == 1 ? lo : 0x80) || d > (j == 1 ? hi : 0xBF)) {
                snprintf(why, why_len, "[json.exception.type_error.316] invalid UTF-8 byte at index %zu: 0x%02X", i + (size_t)j, d);
                return -1;
            }
        }
        i += (size_t)k + 1;
    }
    return 0;
}

static int json_quote(const char *s, size_t n, int quotes, pc_str *out, char *why, size_t why_len) {
    if (utf8_strict(s, n, why, why_len) != 0) return -1;
    jarena *a = jarena_new();
    size_t len = 0;
    const char *d = jv_dump(a, jv_str(a, s, n), &len);
    if (quotes) pcs_add(out, d, len);
    else pcs_add(out, d + 1, len - 2);
    jarena_free(a);
    return 0;
}

static int json_brace_depth(const char *s, size_t n) {
    int depth = 0, in_string = 0, escaped = 0;
    for (size_t i = 0; i < n; i++) {
        const char c = s[i];
        if (escaped) { escaped = 0; continue; }
        if (c == '\\' && in_string) { escaped = 1; continue; }
        if (c == '"') { in_string = !in_string; continue; }
        if (!in_string) {
            if (c == '{') depth++;
            else if (c == '}') depth--;
        }
    }
    return depth;
}

static int word_char(unsigned char c) { return ascii_alnum(c) || c == '_'; }

static void normalize_quotes_to_json(const char *in, size_t n, pc_str *out) {
    int in_single = 0, in_double = 0;
    for (size_t i = 0; i < n; ++i) {
        const char c = in[i];
        if (c == '\\' && i + 1 < n) {
            const char next = in[i + 1];
            if (in_single) {
                if (next == '\'') { pcs_add(out, "'", 1); ++i; continue; }
                if (next == '"') { pcs_add(out, "\\\"", 2); ++i; continue; }
                pcs_add(out, &c, 1), pcs_add(out, &next, 1);
                ++i;
                continue;
            }
            if (in_double) {
                pcs_add(out, &c, 1), pcs_add(out, &next, 1);
                ++i;
                continue;
            }
            pcs_add(out, &c, 1);
            continue;
        }
        if ((in_single || in_double) && (unsigned char)c < 0x20) {
            char e[8];
            switch (c) {
            case '\b': pcs_adds(out, "\\b"); break;
            case '\f': pcs_adds(out, "\\f"); break;
            case '\n': pcs_adds(out, "\\n"); break;
            case '\r': pcs_adds(out, "\\r"); break;
            case '\t': pcs_adds(out, "\\t"); break;
            default: snprintf(e, sizeof(e), "\\u%04x", (unsigned char)c), pcs_adds(out, e);
            }
            continue;
        }
        if (c == '"') {
            if (in_single) pcs_add(out, "\\\"", 2);
            else in_double = !in_double, pcs_add(out, &c, 1);
        } else if (c == '\'') {
            if (in_double) pcs_add(out, &c, 1);
            else if (in_single) in_single = 0, pcs_add(out, "\"", 1);
            else in_single = 1, pcs_add(out, "\"", 1);
        } else if (!in_single && !in_double && (c == 'T' || c == 'F' || c == 'N') && (i == 0 || !word_char((unsigned char)in[i - 1]))) {
            static const char *const py[3] = {"True", "False", "None"}, *const js[3] = {"true", "false", "null"};
            size_t k = 0;
            while (i + k < n && word_char((unsigned char)in[i + k])) ++k;
            int matched = 0;
            for (int l = 0; l < 3; l++) {
                const size_t pl = strlen(py[l]);
                if (k <= pl && !memcmp(py[l], in + i, k)) {
                    pcs_add(out, js[l], k < strlen(js[l]) ? k : strlen(js[l]));
                    i += k - 1;
                    matched = 1;
                    break;
                }
            }
            if (!matched) pcs_add(out, &c, 1);
        } else {
            pcs_add(out, &c, 1);
        }
    }
}

static int tag_is(const peg_ast *n, const char *t) { return n->tag && !strcmp(n->tag, t); }
static const char *node_text(const peg_ctx *c, const peg_ast *n, size_t *len) {
    const size_t s = n->start < c->len ? n->start : c->len, e = n->end < c->len ? n->end : c->len;
    *len = e > s ? e - s : 0;
    return c->input + s;
}

typedef struct {
    pc_msg *result;
    int has_pending;
    pc_call pending;
    int cur;
    int arg_count, closing_quote_pending;
    pc_str args_buffer;
    int failed;
    char why[256];
} mapper_t;

static pc_call *cur_tool(mapper_t *M) { return M->cur == -2 ? &M->pending : M->cur >= 0 ? &M->result->calls[M->cur] : NULL; }
static pc_str *args_target(mapper_t *M) {
    pc_call *c = cur_tool(M);
    return c && c->name.n ? &c->arguments : &M->args_buffer;
}

static void map_node(const peg_ctx *ctx, const peg_ast *node, void *ud) {
    mapper_t *M = ud;
    if (M->failed) return;
    size_t len;
    if (tag_is(node, T_REASONING)) {
        const char *t = peg_sanitized_text(ctx, node, &len);
        pcs_add(&M->result->reasoning, t, len);
    }
    if (tag_is(node, T_CONTENT)) {
        const char *t = peg_sanitized_text(ctx, node, &len);
        pcs_add(&M->result->content, t, len);
    }
    const int is_tool_open = tag_is(node, T_TOOL_OPEN), is_tool_close = tag_is(node, T_TOOL_CLOSE), is_tool_name = tag_is(node, T_TOOL_NAME),
              is_tool_id = tag_is(node, T_TOOL_ID), is_tool_args = tag_is(node, T_TOOL_ARGS), is_arg_open = tag_is(node, T_TOOL_ARG_OPEN),
              is_arg_close = tag_is(node, T_TOOL_ARG_CLOSE), is_arg_name = tag_is(node, T_TOOL_ARG_NAME),
              is_arg_value = tag_is(node, T_TOOL_ARG_VALUE), is_arg_string_value = tag_is(node, T_TOOL_ARG_STRING_VALUE);
    if (is_tool_open) {
        if (M->has_pending) call_free(&M->pending);
        M->pending = (pc_call){0};
        M->has_pending = 1;
        M->cur = -2;
        M->arg_count = 0;
        M->args_buffer.n = 0;
        M->closing_quote_pending = 0;
    }
    if (is_tool_id && cur_tool(M)) {
        size_t n;
        const char *t = peg_sanitized_text(ctx, node, &n);
        trim_trailing(t, &n);
        if (n >= 2 && t[0] == '"' && t[n - 1] == '"') t++, n -= 2;
        pcs_set(&cur_tool(M)->id, t, n);
    }
    if (is_tool_name && cur_tool(M)) {
        size_t n;
        const char *t = node_text(ctx, node, &n);
        trim_trailing(t, &n);
        pc_call *c = cur_tool(M);
        pcs_set(&c->name, t, n);
        if (M->args_buffer.n) {
            pcs_copy(&c->arguments, &M->args_buffer);
            M->args_buffer.n = 0;
        } else if (!c->arguments.n) {
            pcs_set(&c->arguments, "{", 1);
        }
        if (M->has_pending) {
            msg_push(M->result, &M->pending);
            call_free(&M->pending);
            M->has_pending = 0;
            M->cur = M->result->n_calls - 1;
        }
    }
    if (is_tool_args && cur_tool(M)) {
        size_t n;
        const char *t = node_text(ctx, node, &n);
        trim_trailing(t, &n);
        if (n && t[0] == '{') pcs_set(args_target(M), t, n);
    }
    if (is_arg_open) M->closing_quote_pending = 0;
    if (is_arg_name && cur_tool(M)) {
        pc_str entry = {0};
        if (M->arg_count > 0) pcs_add(&entry, ",", 1);
        size_t n;
        const char *t = trim1(node_text(ctx, node, &n), &n);
        if (json_quote(t, n, 1, &entry, M->why, sizeof(M->why)) != 0) { M->failed = 1; pcs_free(&entry); return; }
        pcs_add(&entry, ":", 1);
        ++M->arg_count;
        pc_str *target = args_target(M);
        if (!target->n) pcs_set(target, "{", 1);
        pcs_add(target, entry.s, entry.n);
        pcs_free(&entry);
    }
    if ((is_arg_value || is_arg_string_value) && cur_tool(M)) {
        size_t n;
        const char *v = peg_sanitized_text(ctx, node, &n);
        pc_str add = {0};
        if (!n && is_arg_string_value) {
            pcs_add(&add, "\"", 1);
            M->closing_quote_pending = 1;
        } else if (n && is_arg_string_value) {
            if (!M->closing_quote_pending) {
                pcs_add(&add, "\"", 1);
                M->closing_quote_pending = 1;
            }
            if (json_quote(v, n, 0, &add, M->why, sizeof(M->why)) != 0) { M->failed = 1; pcs_free(&add); return; }
        } else if (n) {
            normalize_quotes_to_json(v, n, &add);
        }
        if (add.n) pcs_add(args_target(M), add.s, add.n);
        pcs_free(&add);
    }
    if (is_arg_close && cur_tool(M)) {
        if (M->closing_quote_pending) {
            pcs_add(args_target(M), "\"", 1);
            M->closing_quote_pending = 0;
        }
    }
    if (is_tool_close && cur_tool(M)) {
        pc_call *c = cur_tool(M);
        if (!c->name.n && M->args_buffer.n) {
            pcs_copy(&c->arguments, &M->args_buffer);
            M->args_buffer.n = 0;
        }
        if (M->closing_quote_pending) {
            pcs_add(&c->arguments, "\"", 1);
            M->closing_quote_pending = 0;
        }
        for (int d = json_brace_depth(c->arguments.s ? c->arguments.s : "", c->arguments.n); d > 0; d--) pcs_add(&c->arguments, "}", 1);
        if (M->has_pending) {
            if (c->name.n) msg_push(M->result, &M->pending);
            call_free(&M->pending);
            M->has_pending = 0;
            M->cur = -1;
        }
    }
}

static int map_base(const peg_ctx *ctx, const peg_result *r, pc_msg *msg, char *why, size_t why_len) {
    mapper_t M = {0};
    M.result = msg;
    M.cur = -1;
    peg_visit(ctx, r, map_node, &M);
    if (M.failed) {
        snprintf(why, why_len, "%s", M.why);
        if (M.has_pending) call_free(&M.pending);
        pcs_free(&M.args_buffer);
        return -1;
    }
    if (M.has_pending && M.pending.name.n) {
        if (M.args_buffer.n) pcs_copy(&M.pending.arguments, &M.args_buffer);
        if (M.closing_quote_pending && M.pending.arguments.n) pcs_add(&M.pending.arguments, "\"", 1);
        msg_push(msg, &M.pending);
    }
    if (M.has_pending) call_free(&M.pending);
    pcs_free(&M.args_buffer);
    int blank = 1;
    for (size_t i = 0; i < msg->reasoning.n; i++) {
        const char c = msg->reasoning.s[i];
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') { blank = 0; break; }
    }
    if (blank) msg->reasoning.n = 0;
    return 0;
}

static size_t find_by_tag(const peg_ctx *c, const peg_ast *parent, const char *tag, int max_depth) {
    for (int i = 0; i < parent->n_kids; i++) {
        const peg_ast *child = &c->ast[parent->kids[i]];
        if (tag_is(child, tag)) return parent->kids[i];
        if (max_depth > 1) {
            const size_t r = find_by_tag(c, child, tag, max_depth - 1);
            if (r != PEG_NONE) return r;
        }
    }
    return PEG_NONE;
}

static void g4_collect(const peg_ctx *c, const peg_ast *node, const char *tag, size_t **out, int *n, int *cap) {
    for (int i = 0; i < node->n_kids; i++) {
        const peg_ast *child = &c->ast[node->kids[i]];
        if (tag_is(child, tag)) {
            if (*n == *cap) *cap = *cap ? *cap * 2 : 8, *out = realloc(*out, sizeof(size_t) * (size_t)*cap);
            (*out)[(*n)++] = node->kids[i];
        } else {
            g4_collect(c, child, tag, out, n, cap);
        }
    }
}

static int g4_to_json(const peg_ctx *c, size_t id, pc_str *out, char *why, size_t why_len) {
    const peg_ast *node = &c->ast[id];
    size_t len;
    const char *text = node_text(c, node, &len);
    if (!len) return 0;
    if (tag_is(node, G4_NUMBER) || tag_is(node, G4_BOOL) || tag_is(node, G4_NULL)) { pcs_add(out, text, len); return 0; }
    if (tag_is(node, G4_STRING_CONTENT)) {
        const char *t = peg_sanitized_text(c, node, &len);
        return json_quote(t, len, 0, out, why, why_len);
    }
    if (tag_is(node, G4_STRING)) {
        pcs_add(out, "\"", 1);
        for (int i = 0; i < node->n_kids; i++)
            if (g4_to_json(c, node->kids[i], out, why, why_len) != 0) return -1;
        if (!node->partial) pcs_add(out, "\"", 1);
        return 0;
    }
    if (tag_is(node, G4_ARRAY)) {
        pcs_add(out, "[", 1);
        for (int i = 0; i < node->n_kids; i++) {
            if (i > 0) pcs_add(out, ",", 1);
            if (g4_to_json(c, node->kids[i], out, why, why_len) != 0) return -1;
        }
        if (!node->partial) pcs_add(out, "]", 1);
        return 0;
    }
    if (tag_is(node, G4_DICT_KEY)) {
        const size_t name_id = find_by_tag(c, node, G4_DICT_KEY_NAME, 3);
        pcs_add(out, "\"", 1);
        if (name_id != PEG_NONE) {
            const char *nt = node_text(c, &c->ast[name_id], &len);
            if (json_quote(nt, len, 0, out, why, why_len) != 0) return -1;
        }
        if (!node->partial) pcs_add(out, "\":", 2);
        return 0;
    }
    if (tag_is(node, G4_DICT)) {
        size_t *members = NULL;
        int n = 0, cap = 0;
        g4_collect(c, node, G4_DICT_KV, &members, &n, &cap);
        pcs_add(out, "{", 1);
        for (int i = 0; i < n; i++) {
            if (i > 0) pcs_add(out, ",", 1);
            if (g4_to_json(c, members[i], out, why, why_len) != 0) { free(members); return -1; }
        }
        free(members);
        if (!node->partial) pcs_add(out, "}", 1);
        return 0;
    }
    for (int i = 0; i < node->n_kids; i++)
        if (g4_to_json(c, node->kids[i], out, why, why_len) != 0) return -1;
    return 0;
}

static int g4_visit(const peg_ctx *c, size_t id, pc_msg *msg, char *why, size_t why_len) {
    const peg_ast *node = &c->ast[id];
    size_t len;
    if (tag_is(node, "reasoning")) {
        const char *t = peg_sanitized_text(c, node, &len);
        pcs_add(&msg->reasoning, t, len);
        return 0;
    }
    if (tag_is(node, "content")) {
        const char *t = peg_sanitized_text(c, node, &len);
        pcs_add(&msg->content, t, len);
        return 0;
    }
    if (tag_is(node, "tool")) {
        const size_t name_id = find_by_tag(c, node, "tool-name", 3), args_id = find_by_tag(c, node, "tool-args", 3);
        if (name_id != PEG_NONE && args_id != PEG_NONE) {
            const peg_ast *nn = &c->ast[name_id], *an = &c->ast[args_id];
            if (!nn->partial) {
                pc_call call = {0};
                const char *t = node_text(c, nn, &len);
                pcs_set(&call.name, t, len);
                if (an->n_kids && g4_to_json(c, an->kids[0], &call.arguments, why, why_len) != 0) { call_free(&call); return -1; }
                msg_push(msg, &call);
                call_free(&call);
            }
        }
        return 0;
    }
    for (int i = 0; i < node->n_kids; i++)
        if (g4_visit(c, node->kids[i], msg, why, why_len) != 0) return -1;
    return 0;
}

static int map_result(int format, const peg_ctx *ctx, const peg_result *r, pc_msg *msg, char *why, size_t why_len) {
    if (format == PC_FORMAT_PEG_GEMMA4) {
        for (int i = 0; i < r->n_nodes; i++)
            if (g4_visit(ctx, r->nodes[i], msg, why, why_len) != 0) return -1;
        return 0;
    }
    return map_base(ctx, r, msg, why, why_len);
}

const char *pc_format_name(int format) { return format == PC_FORMAT_PEG_GEMMA4 ? "peg-gemma4" : "peg-native"; }

int pc_parse(const peg_arena *A, int format, const char *text, size_t len, const int32_t *tokens, int partial, pc_msg *out, char *why,
             size_t why_len) {
    pc_msg_free(out);
    jarena *a = jarena_new();
    peg_ctx ctx;
    peg_ctx_init(&ctx, a, text, len, tokens, tokens ? len : 0, PEG_FLAG_LENIENT | (partial ? 0 : PEG_FLAG_COMPLETE));
    const peg_result r = peg_parse(A, &ctx, 0);
    int rc = 0;
    if (r.type == PEG_FAIL) {
        if (ctx.err[0]) {
            snprintf(why, why_len, "%s", ctx.err);
            rc = -1;
        } else if (partial && r.end > 0) {
            rc = map_result(format, &ctx, &r, out, why, why_len);
        } else {
            snprintf(why, why_len, "The model produced output that does not match the expected %s format", pc_format_name(format));
            if (getenv("AG_SAY_PARSE"))
                fprintf(stderr, "refused (%s, %zu bytes, tokens %s, stopped at %zu): [[%.*s]]\n", pc_format_name(format), len, tokens ? "given" : "none",
                        r.end, (int)len, text);
            rc = -1;
        }
    } else {
        rc = map_result(format, &ctx, &r, out, why, why_len);
    }
    if (rc != 0) pc_msg_free(out);
    jarena_free(a);
    return rc;
}

void pc_session_init(pc_session *s, const peg_arena *A, int format, const char *gen, size_t gen_len, const int32_t *gen_tokens) {
    memset(s, 0, sizeof(*s));
    s->A = A, s->format = format;
    pc_session_add(s, gen, gen_len, gen_tokens);
}

void pc_session_add(pc_session *s, const char *text, size_t n, const int32_t *tokens) {
    if (s->len + n + 1 > s->cap) {
        size_t c = s->cap ? s->cap : 256;
        while (c < s->len + n + 1) c *= 2;
        s->text = realloc(s->text, c);
        s->tokens = realloc(s->tokens, sizeof(int32_t) * c);
        s->cap = c;
    }
    if (n) memcpy(s->text + s->len, text, n);
    for (size_t i = 0; i < n; i++) s->tokens[s->len + i] = tokens ? tokens[i] : -1;
    s->len += n;
    s->text[s->len] = 0;
}

int pc_session_parse(pc_session *s, int partial, char *why, size_t why_len) {
    pc_msg msg = {0};
    if (pc_parse(s->A, s->format, s->text, s->len, s->tokens, partial, &msg, why, why_len) != 0) return -1;
    if (!pc_msg_empty(&msg)) {
        pc_msg_free(&s->result);
        s->result = msg;
    } else {
        pc_msg_free(&msg);
    }
    return 0;
}

void pc_session_free(pc_session *s) {
    free(s->text);
    free(s->tokens);
    pc_msg_free(&s->result);
    memset(s, 0, sizeof(*s));
}

void pc_set_call_ids(pc_msg *m, pc_str **ids, int *n_ids, void (*gen)(pc_str *id)) {
    for (int i = 0; i < m->n_calls; i++) {
        if (*n_ids <= i) {
            *ids = realloc(*ids, sizeof(pc_str) * (size_t)(*n_ids + 1));
            pc_str *id = &(*ids)[(*n_ids)++];
            *id = (pc_str){0};
            if (m->calls[i].id.n) pcs_copy(id, &m->calls[i].id);
            else gen(id);
        }
        pcs_copy(&m->calls[i].id, &(*ids)[i]);
    }
}

static int starts_with(const pc_str *s, const pc_str *p) { return s->n >= p->n && (!p->n || !memcmp(s->s, p->s, p->n)); }

static int string_diff(const pc_str *last, const pc_str *cur, pc_str *out, char *why, size_t why_len) {
    if (!last->n) { pcs_copy(out, cur); return 0; }
    if (!starts_with(cur, last)) {
        if (starts_with(last, cur)) return 0;
        snprintf(why, why_len, "Invalid diff: '%.*s' not found at start of '%.*s'", (int)last->n, last->s, (int)cur->n, cur->s ? cur->s : "");
        return -1;
    }
    pcs_add(out, cur->s + last->n, cur->n - last->n);
    return 0;
}

static pc_diff *diff_push(pc_diff **d, int *n, int *cap) {
    if (*n == *cap) *cap = *cap ? *cap * 2 : 4, *d = realloc(*d, sizeof(pc_diff) * (size_t)*cap);
    pc_diff *x = &(*d)[(*n)++];
    *x = (pc_diff){0};
    x->tool_call_index = -1;
    return x;
}

void pc_diffs_free(pc_diff *d, int n) {
    for (int i = 0; i < n; i++) pcs_free(&d[i].reasoning_delta), pcs_free(&d[i].content_delta), call_free(&d[i].call);
    free(d);
}

int pc_compute_diffs(const pc_msg *prv, const pc_msg *cur, pc_diff **out, int *n_out, char *why, size_t why_len) {
    pc_diff *d = NULL;
    int n = 0, cap = 0;
    *out = NULL, *n_out = 0;
    if (!pcs_eq(&prv->reasoning, &cur->reasoning)) {
        pc_diff *x = diff_push(&d, &n, &cap);
        if (string_diff(&prv->reasoning, &cur->reasoning, &x->reasoning_delta, why, why_len) != 0) goto fail;
    }
    if (!pcs_eq(&prv->content, &cur->content)) {
        pc_diff *x = diff_push(&d, &n, &cap);
        if (string_diff(&prv->content, &cur->content, &x->content_delta, why, why_len) != 0) goto fail;
    }
    if (cur->n_calls < prv->n_calls) {
        pc_str e = {0};
        char num[32];
        pcs_adds(&e, "Invalid diff: now finding less tool calls!\n");
        snprintf(num, sizeof(num), "%d", prv->n_calls);
        pcs_adds(&e, "  Previous ("), pcs_adds(&e, num), pcs_adds(&e, "):\n");
        for (int i = 0; i < prv->n_calls; i++) {
            pcs_adds(&e, "    - name: '"), pcs_add(&e, prv->calls[i].name.s, prv->calls[i].name.n);
            pcs_adds(&e, "', args: '"), pcs_add(&e, prv->calls[i].arguments.s, prv->calls[i].arguments.n), pcs_adds(&e, "'\n");
        }
        snprintf(num, sizeof(num), "%d", cur->n_calls);
        pcs_adds(&e, "  Current ("), pcs_adds(&e, num), pcs_adds(&e, "):\n");
        for (int i = 0; i < cur->n_calls; i++) {
            pcs_adds(&e, "    - name: '"), pcs_add(&e, cur->calls[i].name.s, cur->calls[i].name.n);
            pcs_adds(&e, "', args: '"), pcs_add(&e, cur->calls[i].arguments.s, cur->calls[i].arguments.n), pcs_adds(&e, "'\n");
        }
        pcs_adds(&e, "  Current msg text content:\n"), pcs_add(&e, cur->content.s, cur->content.n), pcs_adds(&e, "\n");
        snprintf(why, why_len, "%s", e.s);
        pcs_free(&e);
        goto fail;
    }
    if (prv->n_calls) {
        const int idx = prv->n_calls - 1;
        const pc_call *pref = &prv->calls[idx], *newf = &cur->calls[idx];
        if (!pcs_eq(&pref->name, &newf->name) && pref->name.n && newf->name.n && !starts_with(&newf->name, &pref->name)) {
            fprintf(stderr, "Tool call mismatch: prev='%s' new='%s'\n", pref->name.s, newf->name.s);
            snprintf(why, why_len, "Invalid diff: tool call mismatch!");
            goto fail;
        }
        pc_str args = {0};
        if (string_diff(&pref->arguments, &newf->arguments, &args, why, why_len) != 0) { pcs_free(&args); goto fail; }
        if (args.n || !pcs_eq(&pref->id, &newf->id) || !pcs_eq(&pref->name, &newf->name)) {
            pc_diff *x = diff_push(&d, &n, &cap);
            x->tool_call_index = idx;
            if (!pcs_eq(&pref->id, &newf->id) || !pcs_eq(&pref->name, &newf->name)) {
                pcs_copy(&x->call.id, &newf->id);
                pcs_copy(&x->call.name, &newf->name);
            }
            x->call.arguments = args;
        } else {
            pcs_free(&args);
        }
    }
    for (int idx = prv->n_calls; idx < cur->n_calls; ++idx) {
        pc_diff *x = diff_push(&d, &n, &cap);
        x->tool_call_index = idx;
        call_copy(&x->call, &cur->calls[idx]);
    }
    *out = d, *n_out = n;
    return 0;
fail:
    pc_diffs_free(d, n);
    return -1;
}
