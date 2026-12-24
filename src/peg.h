#ifndef AIGEARBOX_PEG_H
#define AIGEARBOX_PEG_H

#include <stddef.h>
#include <stdint.h>

enum { UTF8_SUCCESS, UTF8_INCOMPLETE, UTF8_INVALID };
typedef struct {
    uint32_t codepoint;
    size_t bytes_consumed;
    int status;
} utf8_parse_result;

size_t common_utf8_sequence_length(unsigned char first_byte);
int common_utf8_is_complete(const char *s, size_t n);
utf8_parse_result common_parse_utf8_codepoint(const char *input, size_t len, size_t offset);
int common_unicode_cpt_to_utf8(uint32_t cpt, char *out);

enum { TRIE_CODEPOINT = 0, TRIE_TOKEN = 1 };
typedef struct { uint8_t kind; uint32_t value; } trie_sym;
typedef struct { trie_sym sym; size_t child; } trie_edge;
typedef struct {
    trie_edge *e;
    size_t n, cap;
    int32_t pattern;
} trie_node;
typedef struct {
    trie_node *nodes;
    size_t n, cap;
    int32_t *tokens;
    size_t n_tokens, cap_tokens;
    int32_t n_patterns;
} ag_trie;

enum { TRIE_NO_MATCH, TRIE_PARTIAL_MATCH, TRIE_COMPLETE_MATCH };
typedef struct { int status; trie_sym symbol; size_t bytes_consumed; } trie_step;

void trie_init(ag_trie *t);
void trie_free(ag_trie *t);
void trie_copy(ag_trie *dst, const ag_trie *src);
int trie_has_token(const ag_trie *t, int32_t id);
trie_step trie_next(const ag_trie *t, const char *sv, size_t len, const int32_t *token_map, size_t map_len, size_t pos);
int trie_check_at(const ag_trie *t, const char *sv, size_t len, const int32_t *token_map, size_t map_len, size_t start_pos);
int32_t trie_insert_word(ag_trie *t, const char *word, size_t len);
int32_t trie_insert(ag_trie *t, const trie_sym *syms, size_t n);
size_t trie_extend(ag_trie *t, size_t node, trie_sym ch);
int32_t trie_mark(ag_trie *t, size_t node, int32_t value);
size_t trie_child(const ag_trie *t, size_t node, trie_sym ch);
int trie_sym_cmp(trie_sym a, trie_sym b);

typedef struct {
    ag_trie t;
    size_t *fail;
    size_t *order;
    int32_t *match;
    trie_sym *alphabet;
    size_t n_alphabet;
} ag_aho_corasick;

void aho_build(ag_aho_corasick *a, const ag_trie *trie);
void aho_free(ag_aho_corasick *a);
size_t aho_next(const ag_aho_corasick *a, size_t state, trie_sym ch);

#include "jinja.h"

#define COMMON_RECURSIVE_LIMIT 128

enum { SK_ANY, SK_REF, SK_ANY_OF, SK_ALL_OF, SK_CONST, SK_ENUM, SK_NULL, SK_BOOLEAN, SK_NUMBER, SK_INTEGER, SK_STRING, SK_ARRAY, SK_TUPLE, SK_OBJECT };
enum { ST_NULL, ST_BOOLEAN, ST_NUMBER, ST_INTEGER, ST_STRING, ST_ARRAY, ST_OBJECT };
enum { SF_NONE, SF_UUID, SF_DATE, SF_TIME, SF_DATE_TIME };
typedef uint32_t sch_types;
#define SCH_TYPES_ALL ((sch_types)0x7f)
static inline int sch_types_has(sch_types t, int type) { return (t >> type) & 1; }
static inline int sch_types_is_only(sch_types t, int type) { return t == (1u << type); }

typedef struct sch sch;
typedef struct { const char *name; sch *schema; int required; } sch_prop;
struct sch {
    int kind;
    const char *ref;
    const sch *target;
    sch **kids;
    int n_kids;
    const jv *value;
    const jv **values;
    int n_values;
    int64_t minimum, maximum;
    const char *pattern;
    int format, min_length, max_length;
    sch *items;
    int min_items, max_items;
    sch_prop *props;
    int n_props;
    sch *additional;
};
typedef struct {
    sch *root;
    const char **ref_names;
    sch **ref_nodes;
    int n_refs;
} sch_doc;

int sch_from_json(jarena *a, const jv *schema, sch_doc *doc, char *why, size_t why_len);
int sch_value_types(const sch *s, sch_types *out);
int sch_may_be_string(const sch *s);
const char *sch_kind_name(int kind);
const char *sch_type_name(int type);

char *jfmt(jarena *a, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

typedef struct jsg jsg;
jsg *jsg_new(jarena *a, int dotall);
const char *jsg_add_rule(jsg *c, const char *name, const char *rule);
const char *jsg_add_schema(jsg *c, const char *name, const sch *schema);
int jsg_finish(jsg *c, char **out, char *why, size_t why_len);
int json_schema_to_grammar(jarena *a, const jv *schema, char **out, char *why, size_t why_len);
char *gbnf_format_literal(jarena *a, const char *literal, size_t n);
char *gbnf_format_rule_name(jarena *a, const char *name);

#include <setjmp.h>

struct ag_model;

#define PEG_NONE ((size_t)-1)
enum { PEG_EPS, PEG_START, PEG_END, PEG_LITERAL, PEG_TOKEN, PEG_TOKEN_NOT, PEG_SEQ, PEG_CHOICE, PEG_REPEAT, PEG_AND, PEG_NOT, PEG_ANY,
       PEG_SPACE, PEG_CHARS, PEG_STRING, PEG_UNTIL, PEG_SCHEMA, PEG_RULE, PEG_REF, PEG_ATOMIC, PEG_TAG, PEG_GBNF };
enum { PEG_FAIL = 0, PEG_SUCCESS = 1, PEG_NEED_MORE = 2 };
enum { PEG_FLAG_LENIENT = 1, PEG_FLAG_DEBUG = 2, PEG_FLAG_COMPLETE = 4 };

typedef struct { size_t delimiter, rest; } peg_branch;
typedef struct { uint32_t start, end; } peg_range;
typedef struct {
    int kind;
    const char *str;
    size_t str_len;
    int32_t token;
    int32_t *tokens;
    int n_tokens;
    size_t *kids;
    int n_kids;
    size_t child;
    int min, max;
    peg_range *ranges;
    int n_ranges, negated;
    char delimiter;
    peg_branch *branches;
    int n_branches, include, optional;
    size_t content;
    ag_trie matcher;
    const sch *node;
    int raw;
    int trigger;
    size_t rstart, rrest;
} peg_parser;

typedef struct {
    const char **text;
    size_t *len;
    int32_t *id;
    int n;
} peg_tokens;
void peg_tokens_of(const struct ag_model *m, jarena *a, peg_tokens *t);
int32_t peg_token_id(const peg_tokens *t, const char *text, size_t len);

typedef struct {
    jarena *a;
    peg_parser *p;
    size_t n, cap;
    const char **rule_name;
    size_t *rule_id;
    size_t n_rules, cap_rules;
    size_t root;
    peg_tokens tokens;
    char err[512];
    int failed;
} peg_arena;

typedef struct { size_t pos, len; } peg_bad;
typedef struct {
    size_t id;
    const char *rule, *tag;
    size_t start, end;
    size_t *kids;
    int n_kids;
    int partial;
    peg_bad *bad;
    int n_bad;
} peg_ast;
typedef struct {
    int type;
    size_t start, end;
    size_t *nodes;
    int n_nodes;
    peg_bad *bad;
    int n_bad;
} peg_result;
typedef struct {
    jarena *a;
    const char *input;
    size_t len;
    const int32_t *tokens;
    size_t n_tokens;
    int flags;
    peg_ast *ast;
    size_t n_ast, cap_ast;
    int depth;
    int *rule_depth;
    jmp_buf *fail;
    char err[256];
} peg_ctx;

void peg_init(peg_arena *A, jarena *a, const peg_tokens *tokens);
void peg_fail(peg_arena *A, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
size_t peg_add(peg_arena *A, peg_parser p);
size_t peg_eps(peg_arena *A);
size_t peg_start(peg_arena *A);
size_t peg_end(peg_arena *A);
size_t peg_literal(peg_arena *A, const char *s);
size_t peg_literal_n(peg_arena *A, const char *s, size_t n);
size_t peg_token(peg_arena *A, const char *piece);
size_t peg_tokens_choice(peg_arena *A, const char *const *pieces, int n, int negate);
size_t peg_seq(peg_arena *A, const size_t *ids, int n);
size_t peg_choice(peg_arena *A, const size_t *ids, int n);
size_t peg_repeat(peg_arena *A, size_t p, int min, int max);
size_t peg_optional(peg_arena *A, size_t p);
size_t peg_zero_or_more(peg_arena *A, size_t p);
size_t peg_one_or_more(peg_arena *A, size_t p);
size_t peg_peek(peg_arena *A, size_t p);
size_t peg_negate(peg_arena *A, size_t p);
size_t peg_any(peg_arena *A);
size_t peg_chars(peg_arena *A, const char *classes, int min, int max);
size_t peg_ref(peg_arena *A, const char *name);
size_t peg_space(peg_arena *A);
size_t peg_until_one_of(peg_arena *A, const char *const *delims, int n);
size_t peg_until_str(peg_arena *A, const char *delim);
size_t peg_until(peg_arena *A, size_t delimiter);
size_t peg_rest(peg_arena *A);
size_t peg_through(peg_arena *A, size_t content, const peg_branch *branches, int n, int optional);
size_t peg_string_content(peg_arena *A, char delimiter);
size_t peg_double_quoted_string(peg_arena *A);
size_t peg_single_quoted_string(peg_arena *A);
size_t peg_quoted_string(peg_arena *A);
size_t peg_json(peg_arena *A);
size_t peg_json_object(peg_arena *A);
size_t peg_json_string(peg_arena *A);
size_t peg_json_array(peg_arena *A);
size_t peg_json_number(peg_arena *A);
size_t peg_json_bool(peg_arena *A);
size_t peg_json_null(peg_arena *A);
size_t peg_json_member(peg_arena *A, const char *key, size_t p);
size_t peg_python_value(peg_arena *A);
size_t peg_python_dict(peg_arena *A);
size_t peg_python_string(peg_arena *A);
size_t peg_python_array(peg_arena *A);
size_t peg_python_number(peg_arena *A);
size_t peg_python_bool(peg_arena *A);
size_t peg_python_null(peg_arena *A);
size_t peg_marker(peg_arena *A);
size_t peg_schema(peg_arena *A, size_t p, const char *name, const sch *node, int raw);
size_t peg_rule(peg_arena *A, const char *name, size_t p, int trigger);
size_t peg_rule_fn(peg_arena *A, const char *name, size_t (*fn)(peg_arena *, void *), void *ud, int trigger);
size_t peg_trigger_rule(peg_arena *A, const char *name, size_t start, size_t rest);
size_t peg_atomic(peg_arena *A, size_t p);
size_t peg_tag(peg_arena *A, const char *tag, size_t p);
size_t peg_gbnf(peg_arena *A, size_t p, const char *grammar);
void peg_set_root(peg_arena *A, size_t p);
int peg_build(peg_arena *A);
size_t peg_get_rule(const peg_arena *A, const char *name);

void peg_ctx_init(peg_ctx *ctx, jarena *a, const char *input, size_t len, const int32_t *tokens, size_t n_tokens, int flags);
peg_result peg_parse(const peg_arena *A, peg_ctx *ctx, size_t start);
peg_result peg_parse_at(const peg_arena *A, size_t id, peg_ctx *ctx, size_t start);
void peg_visit(const peg_ctx *ctx, const peg_result *r, void (*fn)(const peg_ctx *, const peg_ast *, void *), void *ud);
char *peg_sanitized_text(const peg_ctx *ctx, const peg_ast *n, size_t *len);
char *peg_dump(const peg_arena *A, size_t id);

int peg_build_grammar(const peg_arena *A, jsg *c, int lazy, char *why, size_t why_len);

enum { PC_TOOL_CHOICE_AUTO, PC_TOOL_CHOICE_REQUIRED, PC_TOOL_CHOICE_NONE };
typedef struct {
    const jv *tools;
    int tool_choice;
    int parallel_tool_calls;
    const jv *json_schema;
    int extract_reasoning;
    const char *const *allowed;
    int n_allowed;
} pc_inputs;
typedef struct {
    int include_grammar;
    int lazy;
    const char *trigger[4];
    int trigger_is_pattern[4];
    int n_triggers;
} pc_grammar;

size_t pc_tag_with_safe_content(peg_arena *A, const char *tag_name, const char *marker, size_t p);
size_t pc_permute(peg_arena *A, const char *rule_prefix, const size_t *parsers, int n);
size_t pc_prefix(peg_arena *A, const char *s, const char *delimiter);
size_t pc_optspace(peg_arena *A, const char *tag);
int pc_qwen3_coder(peg_arena *A, const pc_inputs *in, int supports_reasoning, pc_grammar *g, char *why, size_t why_len);
int pc_gemma4(peg_arena *A, const pc_inputs *in, pc_grammar *g, char *why, size_t why_len);
int pc_gpt_oss(peg_arena *A, const pc_inputs *in, pc_grammar *g, char *why, size_t why_len);
int pc_inkling(peg_arena *A, const pc_inputs *in, pc_grammar *g, char *why, size_t why_len);
const jv *pc_tool_function(const jv *tool);
const char *pc_function_name(const jv *function);
const jv *pc_tool_parameters(jarena *a, const jv *function);
const char *pc_regex_escape(jarena *a, const char *s);
struct ag_autoparser;
int pc_autoparser(peg_arena *A, const struct ag_autoparser *ap, const pc_inputs *in, const char *generation_prompt, pc_grammar *g, char *why,
                  size_t why_len);
int pc_grammar_text(const peg_arena *A, int lazy, char **out, char *why, size_t why_len);

typedef struct { char *s; size_t n, cap; } pc_str;
void pc_str_add(pc_str *s, const char *p, size_t n);
void pc_str_set(pc_str *s, const char *p, size_t n);
typedef struct { pc_str name, arguments, id; } pc_call;
typedef struct {
    pc_str content, reasoning;
    pc_call *calls;
    int n_calls, cap_calls;
} pc_msg;
void pc_msg_free(pc_msg *m);
void pc_msg_copy(pc_msg *d, const pc_msg *s);
int pc_msg_empty(const pc_msg *m);
enum { PC_FORMAT_PEG_NATIVE, PC_FORMAT_PEG_GEMMA4 };
const char *pc_format_name(int format);
int pc_parse(const peg_arena *A, int format, const char *text, size_t len, const int32_t *tokens, int partial, pc_msg *out, char *why,
             size_t why_len);
typedef struct {
    const peg_arena *A;
    int format;
    char *text;
    int32_t *tokens;
    size_t len, cap;
    pc_msg result;
} pc_session;
void pc_session_init(pc_session *s, const peg_arena *A, int format, const char *gen, size_t gen_len, const int32_t *gen_tokens);
void pc_session_add(pc_session *s, const char *text, size_t n, const int32_t *tokens);
int pc_session_parse(pc_session *s, int partial, char *why, size_t why_len);
void pc_session_free(pc_session *s);
void pc_set_call_ids(pc_msg *m, pc_str **ids, int *n_ids, void (*gen)(pc_str *id));
typedef struct {
    pc_str reasoning_delta, content_delta;
    long tool_call_index;
    pc_call call;
} pc_diff;
int pc_compute_diffs(const pc_msg *prv, const pc_msg *cur, pc_diff **out, int *n_out, char *why, size_t why_len);
void pc_diffs_free(pc_diff *d, int n);

#endif
