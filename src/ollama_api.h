#ifndef AG_OLLAMA_API_H
#define AG_OLLAMA_API_H

#include <stddef.h>
#include <stdint.h>

#include "jinja.h"

typedef struct { const char *s; size_t n; } ostr;
#define OSL(lit) ((ostr){(lit), sizeof(lit) - 1})
ostr os_z(const char *z);
ostr os_dup(jarena *a, ostr x);
int os_eq(ostr a, ostr b);
int os_eqz(ostr a, const char *z);
int os_has_prefix(ostr s, ostr p);
int os_has_suffix(ostr s, ostr p);
long os_index(ostr s, ostr sub);
long os_last_index(ostr s, ostr sub);
int os_contains(ostr s, ostr sub);
ostr os_from(ostr s, size_t i);
ostr os_to(ostr s, size_t i);
ostr os_trim_space(ostr s);
ostr os_trim_left_space(ostr s);
ostr os_trim_right_space(ostr s);
ostr os_trim(ostr s, const char *cutset);
ostr os_trim_left(ostr s, const char *cutset);
ostr os_trim_right(ostr s, const char *cutset);
ostr os_trim_prefix(ostr s, ostr p);
ostr os_trim_suffix(ostr s, ostr p);
ostr os_lower(jarena *a, ostr s);
size_t os_trailing_ws(ostr s);
size_t os_overlap(ostr s, ostr delim);
int os_is_space(uint32_t r);
int os_is_letter(uint32_t r);
int os_is_digit(uint32_t r);
int os_is_print(uint32_t r);
ostr os_upper(jarena *a, ostr s);
size_t os_count(ostr s, ostr sub);
uint32_t os_rune(ostr s, size_t at, size_t *size);

typedef struct { char *s; size_t n, cap; } osb;
void sb_put(osb *b, const char *s, size_t n);
void sb_puts(osb *b, const char *z);
void sb_os(osb *b, ostr s);
void sb_putc(osb *b, char c);
void sb_rune(osb *b, uint32_t r);
void sb_putf(osb *b, const char *fmt, ...);
void sb_reset(osb *b);
ostr sb_str(const osb *b);
ostr sb_take(jarena *a, const osb *b);
void sb_free(osb *b);

enum { OV_NIL, OV_BOOL, OV_F64, OV_INT, OV_NUM, OV_STR, OV_LIST, OV_MAP };
typedef struct ov ov;
struct ov {
    int k;
    int b;
    double f;
    long long i;
    ostr s;
    ov **a;
    ostr *key;
    size_t na, cap;
    int ordered;
};
ov *ov_parse(jarena *a, const char *s, size_t n, char *why, size_t why_len);
ov *ov_any(jarena *a, const ov *v, int use_number);
ov *ov_ordered(jarena *a, const ov *m);
ov *ov_new(jarena *a, int k);
ov *ov_str(jarena *a, ostr s);
ov *ov_int(jarena *a, long long i);
ov *ov_f64(jarena *a, double f);
ov *ov_bool(jarena *a, int b);
void ov_push(jarena *a, ov *l, ov *x);
void ov_set(jarena *a, ov *m, ostr key, ov *x);
ov *ov_get(const ov *m, ostr key);
ov *ov_field(const ov *m, const char *name);
ostr ov_sval(const ov *v);
int ov_finite(const ov *v);

void oj_str(osb *b, ostr s, int html);
void oj_float(osb *b, double f);
void og_float(osb *b, double f);
void oj_any(osb *b, const ov *v, int html);
void og_any(osb *b, const ov *v);

typedef struct oa_prop oa_prop;
typedef struct { ostr *k; oa_prop **v; size_t n; } oa_props;
struct oa_prop {
    oa_prop **any_of;
    size_t n_any_of;
    ostr *type;
    size_t n_type;
    ov *items;
    ostr description;
    ov *enum_;
    oa_props *props;
    ostr *required;
    size_t n_required;
    ov *extra;
};
typedef struct {
    ostr type;
    ov *items;
    ostr name, description;
    ostr ptype;
    ov *defs, *pitems;
    ostr *required;
    size_t n_required;
    oa_props *props;
    ov *extra;
} oa_tool;
typedef struct { ostr id; long long index; ostr name; ov *args; } oa_call;
typedef struct {
    ostr role, content, thinking;
    int n_images;
    oa_call *calls;
    int n_calls;
    ostr tool_name, tool_call_id;
} oa_msg;
enum { OT_NIL, OT_BOOL, OT_STR };
typedef struct { int k; int b; ostr s; } oa_think;
int oa_think_bool(const oa_think *t);
ostr oa_think_string(const oa_think *t);
typedef struct { oa_think v[12]; int n; oa_think def; } oa_thinking;
int oa_thinking_valid(const oa_thinking *t);
int oa_thinking_supports(const oa_thinking *t, const oa_think *v);
oa_think oa_resolve_thinking(const oa_think *requested, const oa_thinking *t);

void oj_tool(osb *b, const oa_tool *t, int html);
void oj_params(osb *b, const oa_tool *t, int html);
void oj_function(osb *b, const oa_tool *t, int html);
void oj_props(osb *b, const oa_props *p, int html);
void oj_prop(osb *b, const oa_prop *p, int html);
void oj_ptype(osb *b, const ostr *t, size_t n, int html);
void oj_args(osb *b, const ov *args, int html);
ostr oa_ptype_string(jarena *a, const ostr *t, size_t n);

typedef struct {
    oa_msg *msgs;
    int n;
    oa_tool *tools;
    int n_tools;
    int tools_nil;
    oa_think think;
} oa_req;
int oa_request(jarena *a, const char *req, size_t len, int openai, const oa_thinking *t, oa_req *out, char *why, size_t why_len);
oa_msg *oa_message(jarena *a, const ov *m, char *why, size_t why_len);
int oa_tools(jarena *a, const ov *list, oa_tool **out, int *n);
oa_prop *oa_find_prop(const oa_props *p, ostr name);

#endif
