#ifndef AIGEARBOX_JINJA_H
#define AIGEARBOX_JINJA_H

#include <stddef.h>
#include <stdint.h>

typedef struct jarena jarena;
typedef struct jv jv;

enum { J_UNDEF, J_NONE, J_BOOL, J_INT, J_FLOAT, J_STR, J_LIST, J_MAP, J_MACRO, J_FUNC, J_KWARG };

typedef struct { uint32_t end; unsigned char input; } jpart;

struct jnode;
struct jv {
    int t;
    union {
        int b;
        long long i;
        double f;
        struct { const char *s; size_t n; const jpart *p; uint32_t np; } s;
        struct { jv **a; size_t n, cap; } l;
        struct { jv **k, **v; size_t n, cap; uint32_t *h; size_t hcap; } m;
        struct { struct jnode *node; void *scope; } mac;
        struct { void *fn; jv *self; const char *name; } fn;
        struct { const char *key; jv *val; } kw;
    } u;
    unsigned char used, ops;
    unsigned char flags;
};
enum { JV_OP_ARRAY = 1, JV_OP_OBJECT = 2, JV_OP_IS_STRING = 4, JV_OP_SELECTATTR = 8 };
enum { JV_F_TUPLE = 1, JV_F_NOBUILTINS = 2, JV_F_INPUT = 4 };

jarena *jarena_new(void);
void jarena_free(jarena *a);
void *jarena_alloc(jarena *a, size_t n);
char *jarena_strndup(jarena *a, const char *s, size_t n);

jv *jv_undef(void);
jv *jv_none(void);
jv *jv_bool(int b);
jv *jv_int(jarena *a, long long i);
jv *jv_float(jarena *a, double f);
jv *jv_str(jarena *a, const char *s, size_t n);
jv *jv_list(jarena *a);
jv *jv_map(jarena *a);
void jv_push(jarena *a, jv *list, jv *v);
void jv_set(jarena *a, jv *map, const char *key, jv *v);
jv *jv_get(const jv *map, const char *key);
void jv_del(jv *map, const char *key);
jv *jv_copy(jarena *a, const jv *v);

jv *jv_from_json(jarena *a, const char *s, size_t n, char *why, size_t why_len);
char *jv_to_json(jarena *a, const jv *v, size_t *len);
char *jv_dump(jarena *a, const jv *v, size_t *len);

int jinja_render(jarena *a, const char *tmpl, size_t tmpl_len, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len);
int jinja_render_stats(jarena *a, const char *tmpl, size_t tmpl_len, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len);
typedef struct jinja_prog jinja_prog;
jinja_prog *jinja_compile(const char *tmpl, size_t tmpl_len, char *why, size_t why_len);
int jinja_render_prog(jarena *a, const jinja_prog *pg, jv *ctx, char **out, size_t *out_len, char *why, size_t why_len);
typedef struct { size_t first_len, last_len; int first_input, last_input; uint32_t n_parts; } jinja_ends;
int jinja_render_prog_ends(jarena *a, const jinja_prog *pg, jv *ctx, char **out, size_t *out_len, jinja_ends *ends, char *why,
                           size_t why_len);
void jinja_prog_free(jinja_prog *pg);

#endif
