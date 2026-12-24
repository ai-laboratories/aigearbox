#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "autoparser.h"
#include "peg.h"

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

typedef struct {
    peg_arena *A;
    const pc_inputs *in;
    const ag_autoparser *ap;
    size_t reasoning_parser;
    int extracting_reasoning;
    int failed;
    char why[512];
} gen_t;

static size_t seq2(peg_arena *A, size_t a, size_t b) { const size_t v[2] = {a, b}; return peg_seq(A, v, 2); }
static size_t choice2(peg_arena *A, size_t a, size_t b) { const size_t v[2] = {a, b}; return peg_choice(A, v, 2); }
static size_t chain(peg_arena *A, const size_t *t, int n) {
    size_t r = t[0];
    for (int i = 1; i < n; i++) r = seq2(A, r, t[i]);
    return r;
}
static size_t atag(peg_arena *A, const char *tag, size_t p) { const size_t t = peg_tag(A, tag, p); return peg_atomic(A, t); }
static size_t str_plus(peg_arena *A, const char *s, size_t p) { const size_t l = peg_literal(A, s); return seq2(A, l, p); }
static size_t plus_str(peg_arena *A, size_t p, const char *s) { const size_t l = peg_literal(A, s); return seq2(A, p, l); }

static int is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }
static const char *trim_ws(jarena *a, const char *s) {
    size_t b = 0, e = strlen(s);
    while (b < e && is_space((unsigned char)s[b])) b++;
    if (b == e) return "";
    while (e > b + 1 && is_space((unsigned char)s[e - 1])) e--;
    return jarena_strndup(a, s + b, e - b);
}

const char *pc_regex_escape(jarena *a, const char *s) {
    char *o = jarena_alloc(a, strlen(s) * 2 + 1), *w = o;
    for (; *s; s++) {
        if (strchr(".^$|()*+?[]{}\\", *s)) *w++ = '\\';
        *w++ = *s;
    }
    *w = 0;
    return o;
}

static int allows(const pc_inputs *in, const char *name) {
    if (in->tool_choice == PC_TOOL_CHOICE_NONE) return 0;
    if (!in->n_allowed) return 1;
    for (int i = 0; i < in->n_allowed; i++)
        if (!strcmp(in->allowed[i], name)) return 1;
    return 0;
}
static int n_tools(const pc_inputs *in) { return in->tools && in->tools->t == J_LIST ? (int)in->tools->u.l.n : 0; }
static const jv *tool_at(const pc_inputs *in, int i) {
    const jv *f = pc_tool_function(in->tools->u.l.a[i]);
    return f && allows(in, pc_function_name(f)) ? f : NULL;
}

static size_t schema_of(gen_t *G, const jv *params, const char *name) {
    peg_arena *A = G->A;
    const size_t j = peg_json(A);
    sch_doc doc;
    if (sch_from_json(A->a, params, &doc, G->why, sizeof(G->why)) != 0) {
        G->failed = 1;
        return j;
    }
    return peg_schema(A, j, name, doc.root, 0);
}

static size_t id_string_field(peg_arena *A, const char *key) {
    const size_t q2 = peg_literal(A, "\"");
    const size_t tid = atag(A, T_TOOL_ID, peg_string_content(A, '"'));
    const size_t q1 = peg_literal(A, "\""), s2 = peg_space(A), colon = peg_literal(A, ":"), s1 = peg_space(A);
    const size_t lk = peg_literal(A, jfmt(A->a, "\"%s\"", key));
    const size_t t[7] = {lk, s1, colon, s2, q1, tid, q2};
    return peg_atomic(A, chain(A, t, 7));
}

static size_t id_choice_field(peg_arena *A, const char *key) {
    const size_t q2 = peg_literal(A, "\"");
    const size_t tid = atag(A, T_TOOL_ID, peg_string_content(A, '"'));
    const size_t q1 = peg_literal(A, "\"");
    const size_t e1 = seq2(A, seq2(A, q1, tid), q2);
    const size_t e2 = atag(A, T_TOOL_ID, peg_json_number(A));
    const size_t ch = choice2(A, e1, e2);
    const size_t s2 = peg_space(A), colon = peg_literal(A, ":"), s1 = peg_space(A);
    const size_t lk = peg_literal(A, jfmt(A->a, "\"%s\"", key));
    const size_t t[5] = {lk, s1, colon, s2, ch};
    return peg_atomic(A, chain(A, t, 5));
}

static size_t optional_field(peg_arena *A, size_t field) {
    const size_t cs = peg_space(A), cm = peg_literal(A, ",");
    const size_t oc = peg_optional(A, seq2(A, cm, cs));
    const size_t sp = peg_space(A);
    return peg_optional(A, seq2(A, seq2(A, field, sp), oc));
}

static void key_spec(jarena *a, const char *key, const char **first, const char **second) {
    const char *dot = strchr(key, '.');
    if (!dot) { *first = "", *second = key; return; }
    *first = jarena_strndup(a, key, (size_t)(dot - key)), *second = dot + 1;
}

static size_t json_tools_function_is_key(gen_t *G, const char *args_key, const char *effective_args_key, const char *call_id_key,
                                         const char *gen_call_id_key) {
    peg_arena *A = G->A;
    jarena *a = A->a;
    size_t tool_choices = peg_choice(A, NULL, 0);
    for (int i = 0; i < n_tools(G->in); i++) {
        const jv *function = tool_at(G->in, i);
        if (!function) continue;
        const char *name = pc_function_name(function);
        const jv *params = pc_tool_parameters(a, function);
        size_t inner_fields[3];
        int n_inner = 0;
        if (*call_id_key) {
            const size_t id_parser = id_string_field(A, call_id_key);
            inner_fields[n_inner++] = optional_field(A, id_parser);
        }
        if (*gen_call_id_key) {
            const size_t gen_id_parser = id_choice_field(A, gen_call_id_key);
            inner_fields[n_inner++] = optional_field(A, gen_id_parser);
        }
        size_t args_parser = peg_eps(A);
        if (!*args_key) {
            args_parser = peg_tag(A, T_TOOL_ARGS, schema_of(G, params, jfmt(a, "tool-%d-schema", i)));
        } else {
            const size_t ta = peg_tag(A, T_TOOL_ARGS, schema_of(G, params, jfmt(a, "tool-%d-schema", i)));
            const size_t s2 = peg_space(A), colon = peg_literal(A, ":"), s1 = peg_space(A);
            const size_t lk = peg_literal(A, jfmt(a, "\"%s\"", effective_args_key));
            const size_t t[5] = {lk, s1, colon, s2, ta};
            args_parser = chain(A, t, 5);
        }
        inner_fields[n_inner++] = args_parser;
        size_t inner_object = peg_eps(A);
        if (!*args_key && n_inner == 1) {
            inner_object = inner_fields[0];
        } else {
            const size_t sp = peg_space(A);
            inner_object = seq2(A, peg_literal(A, "{"), sp);
            for (int k = 0; k < n_inner; k++) {
                inner_object = seq2(A, inner_object, inner_fields[k]);
                if (k < n_inner - 1) {
                    const size_t s = peg_space(A);
                    inner_object = seq2(A, inner_object, s);
                }
            }
            const size_t rb = peg_literal(A, "}"), s = peg_space(A);
            inner_object = seq2(A, seq2(A, inner_object, s), rb);
        }
        const size_t tc = atag(A, T_TOOL_CLOSE, peg_literal(A, "}"));
        const size_t s4 = peg_space(A), s3 = peg_space(A), colon = peg_literal(A, ":"), s2 = peg_space(A), q2 = peg_literal(A, "\"");
        const size_t tn = atag(A, T_TOOL_NAME, peg_literal(A, name));
        const size_t q1 = peg_literal(A, "\""), s1 = peg_space(A);
        const size_t to = atag(A, T_TOOL_OPEN, peg_literal(A, "{"));
        const size_t t[11] = {to, s1, q1, tn, q2, s2, colon, s3, inner_object, s4, tc};
        const size_t tool_parser = peg_tag(A, T_TOOL, chain(A, t, 11));
        const size_t r = peg_rule(A, jfmt(a, "tool-%d", i), tool_parser, 0);
        tool_choices = choice2(A, tool_choices, r);
    }
    return tool_choices;
}

static size_t json_tools_nested_keys(gen_t *G, const char *effective_name_key, const char *effective_args_key, const char *call_id_key,
                                     const char *gen_call_id_key) {
    peg_arena *A = G->A;
    jarena *a = A->a;
    size_t tool_choices = peg_choice(A, NULL, 0);
    const char *nf, *ns, *af, *as;
    key_spec(a, effective_name_key, &nf, &ns);
    key_spec(a, effective_args_key, &af, &as);
    const char *nested_prefix = *nf ? nf : af;
    const char *nested_name_field = *nf ? ns : effective_name_key;
    const char *nested_args_field = *af ? as : effective_args_key;
    for (int i = 0; i < n_tools(G->in); i++) {
        const jv *function = tool_at(G->in, i);
        if (!function) continue;
        const char *name = pc_function_name(function);
        const jv *params = pc_tool_parameters(a, function);
        const size_t nq2 = peg_literal(A, "\"");
        const size_t ntn = atag(A, T_TOOL_NAME, peg_literal(A, name));
        const size_t nq1 = peg_literal(A, "\"");
        const size_t nat = peg_atomic(A, seq2(A, seq2(A, nq1, ntn), nq2));
        const size_t ns2 = peg_space(A), ncolon = peg_literal(A, ":"), ns1 = peg_space(A);
        const size_t nlk = peg_literal(A, jfmt(a, "\"%s\"", nested_name_field));
        const size_t tn_[5] = {nlk, ns1, ncolon, ns2, nat};
        const size_t nested_name = chain(A, tn_, 5);
        const size_t ta = peg_tag(A, T_TOOL_ARGS, schema_of(G, params, jfmt(a, "tool-%d-schema", i)));
        const size_t as2 = peg_space(A), acolon = peg_literal(A, ":"), as1 = peg_space(A);
        const size_t alk = peg_literal(A, jfmt(a, "\"%s\"", nested_args_field));
        const size_t ta_[5] = {alk, as1, acolon, as2, ta};
        const size_t nested_args = chain(A, ta_, 5);
        const size_t rb = peg_literal(A, "}"), o4 = peg_space(A), o3 = peg_space(A), ocm = peg_literal(A, ","), o2 = peg_space(A),
                     o1 = peg_space(A), lb = peg_literal(A, "{");
        const size_t to_[9] = {lb, o1, nested_name, o2, ocm, o3, nested_args, o4, rb};
        const size_t nested_object = chain(A, to_, 9);
        const size_t bs = peg_space(A);
        const size_t to = atag(A, T_TOOL_OPEN, peg_literal(A, "{"));
        size_t tool_parser_body = seq2(A, to, bs);
        if (*call_id_key) {
            const char *f, *s;
            key_spec(a, call_id_key, &f, &s);
            if (!*f) {
                const size_t id_parser = id_string_field(A, call_id_key);
                const size_t c2 = peg_space(A), cm = peg_literal(A, ","), c1 = peg_space(A);
                const size_t ct[4] = {id_parser, c1, cm, c2};
                tool_parser_body = seq2(A, tool_parser_body, peg_optional(A, chain(A, ct, 4)));
            }
        }
        if (*gen_call_id_key) {
            const char *f, *s;
            key_spec(a, gen_call_id_key, &f, &s);
            if (!*f) {
                const size_t gen_id_parser = id_choice_field(A, gen_call_id_key);
                const size_t c2 = peg_space(A), cm = peg_literal(A, ","), c1 = peg_space(A);
                const size_t ct[4] = {gen_id_parser, c1, cm, c2};
                tool_parser_body = seq2(A, tool_parser_body, peg_optional(A, chain(A, ct, 4)));
            }
        }
        const size_t f2 = peg_space(A), fcolon = peg_literal(A, ":"), f1 = peg_space(A);
        const size_t flk = peg_literal(A, jfmt(a, "\"%s\"", nested_prefix));
        const size_t tf_[5] = {flk, f1, fcolon, f2, nested_object};
        const size_t nested_field = chain(A, tf_, 5);
        const size_t tc = atag(A, T_TOOL_CLOSE, peg_literal(A, "}"));
        const size_t cs = peg_space(A);
        tool_parser_body = seq2(A, seq2(A, seq2(A, tool_parser_body, nested_field), cs), tc);
        const size_t r = peg_rule(A, jfmt(a, "tool-%d", i), peg_tag(A, T_TOOL, tool_parser_body), 0);
        tool_choices = choice2(A, tool_choices, r);
    }
    return tool_choices;
}

static int order_index(const char *const *order, int n_order, const char *key) {
    for (int i = 0; i < n_order; i++)
        if (!strcmp(order[i], key)) return i;
    return n_order;
}

static size_t json_tools_flat_keys(gen_t *G, const char *effective_name_key, const char *effective_args_key, const char *call_id_key,
                                   const char *gen_call_id_key, const char *const *order, int n_order, int accept_openai_wrapper) {
    peg_arena *A = G->A;
    jarena *a = A->a;
    size_t tool_choices = peg_choice(A, NULL, 0);
    const size_t name_key_parser = peg_literal(A, jfmt(a, "\"%s\"", effective_name_key));
    const size_t args_key_parser = peg_literal(A, jfmt(a, "\"%s\"", effective_args_key));
    for (int i = 0; i < n_tools(G->in); i++) {
        const jv *function = tool_at(G->in, i);
        if (!function) continue;
        const char *name = pc_function_name(function);
        const jv *params = pc_tool_parameters(a, function);
        const size_t q2 = peg_literal(A, "\"");
        const size_t tn = atag(A, T_TOOL_NAME, peg_literal(A, name));
        const size_t q1 = peg_literal(A, "\"");
        const size_t at = peg_atomic(A, seq2(A, seq2(A, q1, tn), q2));
        const size_t ns2 = peg_space(A), ncolon = peg_literal(A, ":"), ns1 = peg_space(A);
        const size_t tn_[5] = {name_key_parser, ns1, ncolon, ns2, at};
        const size_t tool_name_ = chain(A, tn_, 5);
        const size_t ta = peg_tag(A, T_TOOL_ARGS, schema_of(G, params, jfmt(a, "tool-%d-schema", i)));
        const size_t as2 = peg_space(A), acolon = peg_literal(A, ":"), as1 = peg_space(A);
        const size_t ta_[5] = {args_key_parser, as1, acolon, as2, ta};
        const size_t tool_args_ = chain(A, ta_, 5);
        size_t id_parser = peg_eps(A);
        if (*call_id_key) id_parser = id_choice_field(A, call_id_key);
        size_t gen_id_parser = peg_eps(A);
        if (*gen_call_id_key) gen_id_parser = id_choice_field(A, gen_call_id_key);
        size_t pp[4];
        const char *pk[4];
        int np = 0;
        pp[np] = tool_name_, pk[np++] = effective_name_key;
        pp[np] = tool_args_, pk[np++] = effective_args_key;
        if (*call_id_key) pp[np] = peg_optional(A, id_parser), pk[np++] = call_id_key;
        if (*gen_call_id_key) pp[np] = peg_optional(A, gen_id_parser), pk[np++] = gen_call_id_key;
        for (int k = 1; k < np; k++) {
            const size_t v = pp[k];
            const char *vk = pk[k];
            const int vi = order_index(order, n_order, vk);
            int j = k;
            while (j > 0 && vi < order_index(order, n_order, pk[j - 1])) pp[j] = pp[j - 1], pk[j] = pk[j - 1], j--;
            pp[j] = v, pk[j] = vk;
        }
        size_t type_field = peg_eps(A);
        if (accept_openai_wrapper) {
            const size_t s4 = peg_space(A), cm = peg_literal(A, ","), s3 = peg_space(A), fn = peg_literal(A, "\"function\""),
                         s2 = peg_space(A), colon = peg_literal(A, ":"), s1 = peg_space(A), ty = peg_literal(A, "\"type\"");
            const size_t t[8] = {ty, s1, colon, s2, fn, s3, cm, s4};
            type_field = peg_optional(A, chain(A, t, 8));
        }
        const size_t bs = peg_space(A);
        const size_t to = atag(A, T_TOOL_OPEN, peg_literal(A, "{"));
        size_t ordered_body = seq2(A, seq2(A, to, bs), type_field);
        for (int k = 0; k < np; k++) {
            ordered_body = seq2(A, ordered_body, pp[k]);
            if (k < np - 1) {
                const size_t s2 = peg_space(A), cm = peg_literal(A, ","), s1 = peg_space(A);
                ordered_body = seq2(A, seq2(A, seq2(A, ordered_body, s1), cm), s2);
            }
        }
        const size_t tc = atag(A, T_TOOL_CLOSE, peg_literal(A, "}"));
        const size_t cs = peg_space(A);
        ordered_body = seq2(A, seq2(A, ordered_body, cs), tc);
        const size_t r = peg_rule(A, jfmt(a, "tool-%d", i), peg_tag(A, T_TOOL, ordered_body), 0);
        tool_choices = choice2(A, tool_choices, r);
    }
    return tool_choices;
}

static size_t standard_json_tools(gen_t *G, const char *section_start, const char *section_end, int parallel_tool_calls, int force_tool_calls,
                                  const char *name_key, const char *args_key, int array_wrapped, int function_is_key, const char *call_id_key,
                                  const char *gen_call_id_key, const char *const *order, int n_order, int accept_openai_wrapper) {
    peg_arena *A = G->A;
    if (!n_tools(G->in)) return peg_eps(A);
    const char *effective_name_key = *name_key ? name_key : "name";
    const char *effective_args_key = *args_key ? args_key : "arguments";
    size_t tool_choices = peg_eps(A);
    if (function_is_key) {
        tool_choices = json_tools_function_is_key(G, args_key, effective_args_key, call_id_key, gen_call_id_key);
    } else {
        const char *nf, *ns, *af, *as;
        key_spec(A->a, effective_name_key, &nf, &ns);
        key_spec(A->a, effective_args_key, &af, &as);
        if (*nf || *af) tool_choices = json_tools_nested_keys(G, effective_name_key, effective_args_key, call_id_key, gen_call_id_key);
        else tool_choices = json_tools_flat_keys(G, effective_name_key, effective_args_key, call_id_key, gen_call_id_key, order, n_order,
                                                 accept_openai_wrapper);
    }
    size_t tool_calls = tool_choices;
    if (parallel_tool_calls) {
        const size_t s2 = peg_space(A), cm = peg_literal(A, ","), s1 = peg_space(A);
        const size_t t[4] = {s1, cm, s2, tool_choices};
        tool_calls = seq2(A, tool_calls, peg_zero_or_more(A, chain(A, t, 4)));
    }
    if (array_wrapped) {
        const size_t rb = peg_literal(A, "]"), s2 = peg_space(A), s1 = peg_space(A), lb = peg_literal(A, "[");
        const size_t t[5] = {lb, s1, tool_calls, s2, rb};
        tool_calls = chain(A, t, 5);
    }
    const size_t le = peg_literal(A, section_end), s2 = peg_space(A), s1 = peg_space(A), ls = peg_literal(A, section_start);
    const size_t t[5] = {ls, s1, tool_calls, s2, le};
    const size_t section = peg_rule(A, "tool-call", chain(A, t, 5), 1);
    return force_tool_calls ? section : peg_optional(A, section);
}

static size_t reasoning_parser(gen_t *G) {
    peg_arena *A = G->A;
    const ag_autoparser *ap = G->ap;
    if (!G->extracting_reasoning) return peg_eps(A);
    if ((ap->reasoning.mode == AP_REASONING_TAG_BASED || ap->reasoning.mode == AP_REASONING_TOOLS_ONLY) && *ap->reasoning.end) {
        if (*ap->reasoning.start) {
            const size_t oe = pc_optspace(A, ap->reasoning.end);
            const size_t r = peg_tag(A, T_REASONING, peg_until_str(A, trim_ws(A->a, ap->reasoning.end)));
            const size_t os = pc_optspace(A, ap->reasoning.start);
            return peg_optional(A, seq2(A, seq2(A, os, r), oe));
        }
        const size_t oe = pc_optspace(A, ap->reasoning.end);
        const size_t r = peg_tag(A, T_REASONING, peg_until_str(A, trim_ws(A->a, ap->reasoning.end)));
        return peg_optional(A, seq2(A, r, oe));
    }
    return peg_eps(A);
}

static int always_wrapped(const ag_autoparser *ap) {
    return ap->content.mode == AP_CONTENT_ALWAYS_WRAPPED && *ap->content.start && *ap->content.end;
}

static size_t content_parser(gen_t *G) {
    peg_arena *A = G->A;
    const ag_autoparser *ap = G->ap;
    if (always_wrapped(ap)) {
        if (G->extracting_reasoning) {
            const size_t e = peg_end(A);
            const size_t c = peg_tag(A, T_CONTENT, peg_until_str(A, ap->content.end));
            const size_t r1 = plus_str(A, G->reasoning_parser, ap->content.start);
            return seq2(A, plus_str(A, seq2(A, r1, c), ap->content.end), e);
        }
        const size_t e = peg_end(A);
        const size_t c2 = peg_tag(A, T_CONTENT, peg_until_str(A, ap->content.end));
        const size_t c1 = peg_tag(A, T_CONTENT, peg_until_str(A, ap->content.start));
        const size_t r1 = plus_str(A, c1, ap->content.start);
        return seq2(A, plus_str(A, seq2(A, r1, c2), ap->content.end), e);
    }
    const size_t e = peg_end(A);
    const size_t c = peg_tag(A, T_CONTENT, peg_rest(A));
    return seq2(A, seq2(A, G->reasoning_parser, c), e);
}

static size_t content_optional_wrapped(gen_t *G) {
    peg_arena *A = G->A;
    const ag_autoparser *ap = G->ap;
    if (always_wrapped(ap)) {
        const size_t c = peg_tag(A, T_CONTENT, peg_until_str(A, ap->content.end));
        return peg_optional(A, plus_str(A, str_plus(A, ap->content.start, c), ap->content.end));
    }
    return peg_eps(A);
}

static size_t tools_json_native(gen_t *G) {
    peg_arena *A = G->A;
    jarena *a = A->a;
    const ag_autoparser *ap = G->ap;
    const pc_inputs *in = G->in;
    const char *name_field = ap->format.name_field, *args_field = ap->format.args_field;
    if (*ap->format.function_field && strcmp(ap->format.function_field, "function") && !strchr(name_field, '.')) {
        name_field = jfmt(a, "%s.%s", ap->format.function_field, ap->format.name_field);
        args_field = jfmt(a, "%s.%s", ap->format.function_field, ap->format.args_field);
    }
    const int required = in->tool_choice == PC_TOOL_CHOICE_REQUIRED;
    size_t tools_parser = peg_eps(A);
    if (!*ap->format.section_start && *ap->format.per_call_start) {
        const size_t single = standard_json_tools(G, ap->format.per_call_start, ap->format.per_call_end, in->parallel_tool_calls, required,
                                                  name_field, args_field, ap->format.tools_array_wrapped, ap->format.fun_name_is_key,
                                                  ap->format.id_field, ap->format.gen_id_field, ap->format.parameter_order,
                                                  ap->format.n_parameter_order, ap->format.openai_wrapper_trigger);
        const size_t sp = peg_space(A);
        tools_parser = peg_rule(A, "tool-calls", peg_one_or_more(A, seq2(A, single, sp)), 1);
    } else {
        tools_parser = standard_json_tools(G, ap->format.section_start, ap->format.section_end, in->parallel_tool_calls, required, name_field,
                                           args_field, ap->format.tools_array_wrapped, ap->format.fun_name_is_key, ap->format.id_field,
                                           ap->format.gen_id_field, ap->format.parameter_order, ap->format.n_parameter_order,
                                           ap->format.openai_wrapper_trigger);
    }
    if (always_wrapped(ap)) {
        const size_t wrapped_content = content_optional_wrapped(G);
        const size_t e = peg_end(A);
        return seq2(A, seq2(A, seq2(A, G->reasoning_parser, wrapped_content), tools_parser), e);
    }
    const char *tool_start = *ap->format.section_start ? ap->format.section_start : *ap->format.per_call_start ? ap->format.per_call_start : "{";
    const size_t e = peg_end(A);
    const size_t opt = peg_optional(A, peg_tag(A, T_CONTENT, peg_until_str(A, tool_start)));
    return seq2(A, seq2(A, seq2(A, G->reasoning_parser, opt), tools_parser), e);
}

static size_t func_parser_of(gen_t *G, const char *name, size_t call_id_section, int have_call_id, size_t args, size_t atomic_peek) {
    peg_arena *A = G->A;
    const ag_autoparser *ap = G->ap;
    const size_t tn = atag(A, T_TOOL_NAME, peg_literal(A, name));
    size_t open = atag(A, T_TOOL_OPEN, plus_str(A, str_plus(A, ap->function.name_prefix, tn), ap->function.name_suffix));
    int matched_atomic = 0;
    size_t func_parser = peg_eps(A);
    if (*ap->function.args_separator) {
        const size_t l = peg_literal(A, ap->function.args_separator), sp = peg_space(A);
        open = seq2(A, seq2(A, open, sp), l);
    }
    if (*ap->function.name_suffix) {
        const size_t sp = peg_space(A);
        func_parser = seq2(A, seq2(A, seq2(A, open, call_id_section), sp), args);
        matched_atomic = 1;
    } else if (have_call_id) {
        const size_t sp = peg_space(A);
        const size_t at = peg_atomic(A, seq2(A, open, call_id_section));
        func_parser = seq2(A, seq2(A, at, sp), args);
        matched_atomic = 1;
    } else if (atomic_peek != PEG_NONE) {
        const size_t sp = peg_space(A);
        const size_t at = peg_atomic(A, seq2(A, seq2(A, seq2(A, open, call_id_section), sp), atomic_peek));
        func_parser = seq2(A, at, args);
        matched_atomic = 1;
    } else {
        const size_t sp = peg_space(A);
        func_parser = seq2(A, seq2(A, seq2(A, open, call_id_section), sp), args);
    }
    if (*ap->function.close) {
        const size_t tc = atag(A, T_TOOL_CLOSE, peg_literal(A, ap->function.close));
        const size_t sp = peg_space(A);
        func_parser = seq2(A, seq2(A, func_parser, sp), tc);
    } else if (*ap->format.per_call_end) {
        size_t close_peek;
        if (ap->arguments.tolerate_intertag_whitespace) {
            const size_t l = peg_literal(A, ap->format.per_call_end);
            const size_t sp = peg_space(A);
            close_peek = peg_peek(A, seq2(A, sp, l));
        } else {
            close_peek = peg_peek(A, peg_literal(A, ap->format.per_call_end));
        }
        func_parser = seq2(A, func_parser, atag(A, T_TOOL_CLOSE, close_peek));
    } else {
        func_parser = seq2(A, func_parser, atag(A, T_TOOL_CLOSE, peg_space(A)));
    }
    if (!matched_atomic) func_parser = peg_atomic(A, func_parser);
    return func_parser;
}

static size_t tools_tail(gen_t *G, size_t tool_calls) {
    peg_arena *A = G->A;
    const ag_autoparser *ap = G->ap;
    if (G->in->tool_choice != PC_TOOL_CHOICE_REQUIRED) tool_calls = peg_optional(A, tool_calls);
    const char *trigger_marker = *ap->format.section_start ? ap->format.section_start : ap->format.per_call_start;
    const size_t content_before_tools = *trigger_marker ? peg_until_str(A, trigger_marker) : peg_eps(A);
    const size_t e = peg_end(A);
    const size_t opt = peg_optional(A, peg_tag(A, T_CONTENT, content_before_tools));
    return seq2(A, seq2(A, seq2(A, G->reasoning_parser, opt), tool_calls), e);
}

static size_t tools_tag_json(gen_t *G) {
    peg_arena *A = G->A;
    jarena *a = A->a;
    const ag_autoparser *ap = G->ap;
    const pc_inputs *in = G->in;
    size_t tool_choice = peg_choice(A, NULL, 0);
    for (int i = 0; i < n_tools(in); i++) {
        const jv *function = tool_at(in, i);
        if (!function) continue;
        const char *name = pc_function_name(function);
        const jv *schema = pc_tool_parameters(a, function);
        int have_call_id = 0;
        size_t call_id_section = peg_eps(A);
        if (ap->call_id.pos == AP_CALL_ID_BETWEEN_FUNC_AND_ARGS && *ap->call_id.prefix && (*ap->call_id.suffix || *ap->arguments.start)) {
            if (*ap->call_id.suffix) {
                const size_t tid = atag(A, T_TOOL_ID, peg_until_str(A, ap->call_id.suffix));
                const size_t o = peg_optional(A, str_plus(A, ap->call_id.prefix, tid));
                call_id_section = plus_str(A, o, ap->call_id.suffix);
            } else {
                const size_t tid = atag(A, T_TOOL_ID, peg_until_str(A, ap->arguments.start));
                call_id_section = peg_optional(A, str_plus(A, ap->call_id.prefix, tid));
            }
            have_call_id = 1;
        }
        size_t args_parser = peg_tag(A, T_TOOL_ARGS, schema_of(G, schema, jfmt(a, "tool-%d-schema", i)));
        if (*ap->arguments.start) {
            const size_t l = peg_literal(A, ap->arguments.start);
            args_parser = seq2(A, l, args_parser);
        }
        if (*ap->arguments.end) args_parser = seq2(A, args_parser, peg_literal(A, ap->arguments.end));
        const size_t atomic_peek = *ap->arguments.start ? peg_peek(A, peg_literal(A, ap->arguments.start)) : PEG_NONE;
        const size_t func_parser = func_parser_of(G, name, call_id_section, have_call_id, args_parser, atomic_peek);
        tool_choice = choice2(A, tool_choice, peg_rule(A, jfmt(a, "tool-%d", i), func_parser, 0));
    }
    size_t tool_calls = peg_eps(A);
    if (*ap->format.per_call_start) {
        const size_t wrapped_call = plus_str(A, str_plus(A, ap->format.per_call_start, tool_choice), ap->format.per_call_end);
        if (in->parallel_tool_calls) {
            const size_t sp = peg_space(A);
            const size_t z = peg_zero_or_more(A, seq2(A, sp, wrapped_call));
            tool_calls = peg_rule(A, "tool-call", seq2(A, wrapped_call, z), 1);
        } else {
            tool_calls = peg_rule(A, "tool-call", wrapped_call, 1);
        }
        if (*ap->format.section_start) {
            const size_t tail = *ap->format.section_end ? peg_literal(A, ap->format.section_end) : peg_end(A);
            const size_t s2 = peg_space(A), s1 = peg_space(A), ls = peg_literal(A, ap->format.section_start);
            const size_t t[5] = {ls, s1, tool_calls, s2, tail};
            tool_calls = peg_rule(A, "tool-calls", chain(A, t, 5), 1);
        }
    } else {
        const char *separator = ", ";
        if (in->parallel_tool_calls) {
            const size_t z = peg_zero_or_more(A, str_plus(A, separator, tool_choice));
            const size_t s = str_plus(A, ap->format.section_start, tool_choice);
            tool_calls = peg_rule(A, "tool-call", plus_str(A, seq2(A, s, z), ap->format.section_end), 1);
        } else {
            const size_t s = str_plus(A, ap->format.section_start, tool_choice);
            tool_calls = peg_rule(A, "tool-call", plus_str(A, s, ap->format.section_end), 1);
        }
    }
    return tools_tail(G, tool_calls);
}

static size_t tools_tag_tagged(gen_t *G) {
    peg_arena *A = G->A;
    jarena *a = A->a;
    const ag_autoparser *ap = G->ap;
    const pc_inputs *in = G->in;
    const int raw_strings = *ap->arguments.value_suffix != 0;
    const size_t until_suffix = raw_strings ? peg_rule(A, "until-suffix", peg_until_str(A, ap->arguments.value_suffix), 0) : peg_eps(A);
    size_t tool_choice = peg_choice(A, NULL, 0);
    for (int i = 0; i < n_tools(in); i++) {
        const jv *function = tool_at(in, i);
        if (!function) continue;
        const char *name = pc_function_name(function);
        sch_doc doc;
        if (sch_from_json(a, pc_tool_parameters(a, function), &doc, G->why, sizeof(G->why)) != 0) { G->failed = 1; continue; }
        size_t *required = NULL, *optional = NULL;
        int n_req = 0, n_opt = 0;
        if (doc.root->kind == SK_OBJECT) {
            required = jarena_alloc(a, sizeof(size_t) * (size_t)(doc.root->n_props + 1));
            optional = jarena_alloc(a, sizeof(size_t) * (size_t)(doc.root->n_props + 1));
            for (int pi = 0; pi < doc.root->n_props; pi++) {
                const sch_prop *param = &doc.root->props[pi];
                size_t value;
                if (raw_strings && sch_may_be_string(param->schema)) {
                    const size_t close = atag(A, T_TOOL_ARG_CLOSE, peg_literal(A, ap->arguments.value_suffix));
                    const size_t sv = peg_tag(A, T_TOOL_ARG_STRING_VALUE, until_suffix);
                    const peg_branch br = {close, PEG_NONE};
                    value = peg_through(A, sv, &br, 1, 0);
                } else {
                    const size_t close = atag(A, T_TOOL_ARG_CLOSE, peg_literal(A, ap->arguments.value_suffix));
                    const size_t j = peg_json(A);
                    const size_t sc = peg_schema(A, j, jfmt(a, "tool-%d-arg-%d-schema", i, pi), param->schema, 0);
                    value = seq2(A, peg_tag(A, T_TOOL_ARG_VALUE, sc), close);
                }
                const size_t an = atag(A, T_TOOL_ARG_NAME, peg_literal(A, param->name));
                const size_t ao = atag(A, T_TOOL_ARG_OPEN, plus_str(A, str_plus(A, ap->arguments.name_prefix, an), ap->arguments.name_suffix));
                const size_t arg = peg_tag(A, T_TOOL_ARG, seq2(A, plus_str(A, ao, ap->arguments.value_prefix), value));
                const size_t named_arg = peg_rule(A, jfmt(a, "tool-%d-arg-%d", i, pi), arg, 0);
                if (param->required) required[n_req++] = named_arg;
                else optional[n_opt++] = named_arg;
            }
        }
        size_t args_seq = peg_eps(A);
        for (int k = 0; k < n_req; k++) {
            if (k > 0) args_seq = seq2(A, args_seq, peg_space(A));
            args_seq = seq2(A, args_seq, required[k]);
        }
        if (n_opt > 0) {
            size_t any_opt = peg_choice(A, NULL, 0);
            for (int k = 0; k < n_opt; k++) any_opt = choice2(A, any_opt, optional[k]);
            const size_t sp = peg_space(A);
            args_seq = seq2(A, args_seq, peg_repeat(A, seq2(A, sp, any_opt), 0, -1));
        }
        if (*ap->arguments.start) {
            const size_t l = peg_literal(A, ap->arguments.start);
            args_seq = seq2(A, l, args_seq);
        }
        if (*ap->arguments.end) args_seq = seq2(A, args_seq, peg_literal(A, ap->arguments.end));
        size_t call_id_section = peg_eps(A);
        int have_call_id = 0;
        if (ap->call_id.pos == AP_CALL_ID_BETWEEN_FUNC_AND_ARGS && *ap->call_id.prefix && (*ap->call_id.suffix || *ap->arguments.start)) {
            have_call_id = 1;
            if (*ap->call_id.suffix) {
                const size_t tid = atag(A, T_TOOL_ID, peg_until_str(A, ap->call_id.suffix));
                call_id_section = peg_optional(A, plus_str(A, str_plus(A, ap->call_id.prefix, tid), ap->call_id.suffix));
            } else {
                const size_t tid = atag(A, T_TOOL_ID, peg_until_str(A, ap->arguments.start));
                call_id_section = peg_optional(A, str_plus(A, ap->call_id.prefix, tid));
            }
        }
        const size_t atomic_peek = *ap->arguments.name_prefix && n_req ? peg_peek(A, peg_literal(A, ap->arguments.name_prefix)) : PEG_NONE;
        const size_t func_parser = func_parser_of(G, name, call_id_section, have_call_id, args_seq, atomic_peek);
        tool_choice = choice2(A, tool_choice, peg_rule(A, jfmt(a, "tool-%d", i), func_parser, 0));
    }
    size_t tool_calls = peg_eps(A);
    if (*ap->format.per_call_start) {
        const size_t s2 = peg_space(A);
        const size_t s1 = peg_space(A);
        const size_t w1 = str_plus(A, ap->format.per_call_start, s1);
        const size_t wrapped_call = plus_str(A, seq2(A, seq2(A, w1, tool_choice), s2), ap->format.per_call_end);
        if (in->parallel_tool_calls) {
            const size_t s_last = peg_space(A);
            const size_t sp = peg_space(A);
            const size_t z = peg_zero_or_more(A, seq2(A, sp, wrapped_call));
            tool_calls = peg_rule(A, "tool-call", seq2(A, seq2(A, wrapped_call, z), s_last), 1);
        } else {
            const size_t sp = peg_space(A);
            tool_calls = peg_rule(A, "tool-call", seq2(A, wrapped_call, sp), 1);
        }
        if (*ap->format.section_start) {
            size_t tail;
            if (*ap->format.section_end) {
                const size_t sp = peg_space(A);
                tail = seq2(A, peg_literal(A, ap->format.section_end), sp);
            } else {
                tail = peg_end(A);
            }
            const size_t s4 = peg_space(A), s3 = peg_space(A), ls = peg_literal(A, ap->format.section_start);
            const size_t t[5] = {ls, s3, tool_calls, s4, tail};
            tool_calls = peg_rule(A, "tool-calls", chain(A, t, 5), 1);
        }
    } else {
        const char *separator = ", ";
        if (in->parallel_tool_calls) {
            const size_t s2 = peg_space(A);
            const size_t z = peg_zero_or_more(A, str_plus(A, separator, tool_choice));
            const size_t s1 = peg_space(A);
            const size_t w1 = str_plus(A, ap->format.section_start, s1);
            const size_t body = seq2(A, seq2(A, seq2(A, w1, tool_choice), z), s2);
            tool_calls = peg_rule(A, "tool-call", plus_str(A, body, ap->format.section_end), 1);
        } else {
            const size_t s2 = peg_space(A);
            const size_t s1 = peg_space(A);
            const size_t w1 = str_plus(A, ap->format.section_start, s1);
            const size_t body = seq2(A, seq2(A, w1, tool_choice), s2);
            tool_calls = peg_rule(A, "tool-call", plus_str(A, body, ap->format.section_end), 1);
        }
    }
    return tools_tail(G, tool_calls);
}

static size_t tools_parser(gen_t *G) {
    switch (G->ap->format.mode) {
        case AP_TOOLS_JSON_NATIVE: return tools_json_native(G);
        case AP_TOOLS_TAG_WITH_JSON: return tools_tag_json(G);
        case AP_TOOLS_TAG_WITH_TAGGED: return tools_tag_tagged(G);
        default:
            fprintf(stderr, "aigearbox: the template seems to support tool calls, but their format was not found; tool calling will not "
                            "work properly\n");
            return peg_eps(G->A);
    }
}

int pc_autoparser(peg_arena *A, const ag_autoparser *ap, const pc_inputs *in, const char *generation_prompt, pc_grammar *g, char *why,
                  size_t why_len) {
    gen_t G = {0};
    G.A = A, G.in = in, G.ap = ap;
    G.reasoning_parser = peg_eps(A);
    G.extracting_reasoning = in->extract_reasoning && ap->reasoning.mode != AP_REASONING_NONE;
    G.reasoning_parser = reasoning_parser(&G);
    size_t parser = peg_eps(A);
    const int has_tools = n_tools(in) > 0;
    const int has_response_format = in->json_schema && in->json_schema->t == J_MAP && in->json_schema->u.m.n > 0;
    int pure_content = ap->reasoning.mode == AP_REASONING_NONE;
    if (has_response_format) {
        const size_t rf = peg_rule(A, "response-format", peg_tag(A, T_CONTENT, schema_of(&G, in->json_schema, "response-format-schema")), 0);
        const size_t e = peg_end(A);
        const size_t f1 = peg_literal(A, "```"), a2 = peg_space(A), a1 = peg_space(A), fj = peg_literal(A, "```json");
        const size_t t1[5] = {fj, a1, rf, a2, f1};
        const size_t c1 = chain(A, t1, 5);
        const size_t b2 = peg_space(A), b1 = peg_space(A);
        const size_t t2[3] = {b1, rf, b2};
        const size_t c2 = chain(A, t2, 3);
        const size_t ch = choice2(A, c1, c2);
        const size_t sp = peg_space(A);
        parser = seq2(A, seq2(A, seq2(A, G.reasoning_parser, sp), ch), e);
        pure_content = 0;
    } else if (has_tools && in->tool_choice != PC_TOOL_CHOICE_NONE && ap->caps.tool_calls) {
        parser = tools_parser(&G);
        pure_content = 0;
    } else {
        parser = content_parser(&G);
    }
    const char *reasoning_start = trim_ws(A->a, ap->reasoning.start);
    const size_t prefix = pc_prefix(A, generation_prompt, reasoning_start);
    size_t root;
    if (pure_content) {
        root = seq2(A, prefix, parser);
    } else {
        const size_t sp = peg_space(A);
        const size_t v[3] = {prefix, sp, parser};
        root = peg_seq(A, v, 3);
    }
    if (G.failed) { snprintf(why, why_len, "%s", G.why); return -1; }
    peg_set_root(A, root);
    if (A->failed || peg_build(A) != 0) { snprintf(why, why_len, "%s", A->err); return -1; }

    memset(g, 0, sizeof(*g));
    const int tools_on = ap->format.mode != AP_TOOLS_NONE && has_tools;
    const char *trigger_marker = *ap->format.section_start ? ap->format.section_start : ap->format.per_call_start;
    const char *trigger_pattern = "";
    const int top_level_name = (!*ap->format.function_field || !strcmp(ap->format.function_field, "function")) && !strchr(ap->format.name_field, '.');
    if (!*trigger_marker && ap->format.mode == AP_TOOLS_JSON_NATIVE && !ap->format.fun_name_is_key && !ap->format.tools_array_wrapped && top_level_name)
        trigger_pattern = jfmt(A->a, "\\{\\s*\"%s\"\\s*:", pc_regex_escape(A->a, ap->format.name_field));
    g->include_grammar = has_response_format || (tools_on && ((in->tool_choice == PC_TOOL_CHOICE_AUTO && (*trigger_marker || *trigger_pattern)) ||
                                                              in->tool_choice == PC_TOOL_CHOICE_REQUIRED));
    if (g->include_grammar) {
        g->lazy = !has_response_format && in->tool_choice == PC_TOOL_CHOICE_AUTO;
        if (g->lazy) {
            if (*trigger_marker) g->trigger[g->n_triggers] = trigger_marker, g->trigger_is_pattern[g->n_triggers++] = 0;
            else g->trigger[g->n_triggers] = trigger_pattern, g->trigger_is_pattern[g->n_triggers++] = 1;
            if (ap->format.openai_wrapper_trigger) g->trigger[g->n_triggers] = "{\"type\": \"function\",", g->trigger_is_pattern[g->n_triggers++] = 0;
        }
    }
    return 0;
}
