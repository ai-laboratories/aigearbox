#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "peg.h"

typedef struct {
    jarena *a;
    const jv *root;
    sch_doc *doc;
    const char **ref_names;
    sch **ref_nodes;
    int n_refs, cap_refs;
    sch **pending;
    int n_pending, cap_pending;
    int depth;
    jmp_buf fail;
    char *why;
    size_t why_len;
} builder;

static void fail(builder *B, const char *path, const char *fmt, ...) __attribute__((noreturn, format(printf, 3, 4)));
static void fail(builder *B, const char *path, const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    if (B->why && B->why_len) snprintf(B->why, B->why_len, "JSON schema error at %s: %s", path, msg);
    longjmp(B->fail, 1);
}

static sch *node(builder *B, int kind) {
    sch *s = jarena_alloc(B->a, sizeof(sch));
    s->kind = kind;
    s->minimum = INT64_MIN, s->maximum = INT64_MAX;
    s->max_length = -1, s->max_items = -1;
    return s;
}

static char *cat(builder *B, const char *a, const char *b) {
    const size_t la = strlen(a), lb = strlen(b);
    char *s = jarena_alloc(B->a, la + lb + 1);
    memcpy(s, a, la);
    memcpy(s + la, b, lb + 1);
    return s;
}
static char *cati(builder *B, const char *a, long long i) {
    char num[32];
    snprintf(num, sizeof(num), "%lld", i);
    return cat(B, a, num);
}

static int is_int(const jv *v) { return v && v->t == J_INT; }
static int is_num(const jv *v) { return v && (v->t == J_INT || v->t == J_FLOAT); }
static int is_str(const jv *v) { return v && v->t == J_STR; }
static int str_eq(const jv *v, const char *s) { return is_str(v) && v->u.s.n == strlen(s) && memcmp(v->u.s.s, s, v->u.s.n) == 0; }
static char *str_of(builder *B, const jv *v) { return jarena_strndup(B->a, v->u.s.s, v->u.s.n); }

static int get_count(builder *B, const jv *schema, const char *key, const char *path, int def) {
    const jv *value = jv_get(schema, key);
    if (!value) return def;
    if (!is_int(value) || (int)value->u.i < 0) fail(B, path, "%s must be a non-negative integer", key);
    return (int)value->u.i;
}

static int64_t get_bound(builder *B, const jv *schema, const char *key, const char *path, int round_up) {
    const jv *value = jv_get(schema, key);
    if (is_int(value)) return (int64_t)value->u.i;
    if (!is_num(value)) fail(B, path, "%s must be a number", key);
    const double d = value->u.f;
    return (int64_t)(round_up ? ceil(d) : floor(d));
}

static int get_format(builder *B, const jv *schema, const char *path) {
    const jv *value = jv_get(schema, "format");
    if (!value) return SF_NONE;
    if (!is_str(value)) fail(B, path, "format must be a string");
    if (str_eq(value, "date")) return SF_DATE;
    if (str_eq(value, "time")) return SF_TIME;
    if (str_eq(value, "date-time")) return SF_DATE_TIME;
    const char *f = value->u.s.s;
    if (str_eq(value, "uuid") || (value->u.s.n == 5 && !strncmp(f, "uuid", 4) && f[4] >= '1' && f[4] <= '5')) return SF_UUID;
    return SF_NONE;
}

static const jv *resolve_ref(builder *B, const char *ref, const char *path) {
    const jv *target = B->root;
    const char *p = ref + 1;
    int first = 1;
    for (;;) {
        const char *e = strchr(p, '/');
        const size_t n = e ? (size_t)(e - p) : strlen(p);
        char *sel = jarena_strndup(B->a, p, n);
        if (!first) {
            const jv *child = target->t == J_MAP ? jv_get(target, sel) : NULL;
            if (child) {
                target = child;
            } else if (target->t == J_LIST) {
                char *end = NULL;
                unsigned long long idx = n && sel[0] >= '0' && sel[0] <= '9' ? strtoull(sel, &end, 10) : target->u.l.n;
                if (!end || end == sel) idx = target->u.l.n;
                if (idx >= target->u.l.n) fail(B, path, "cannot resolve $ref %s, %s is out of range", ref, sel);
                target = target->u.l.a[idx];
            } else {
                fail(B, path, "cannot resolve $ref %s, %s not found", ref, sel);
            }
        }
        first = 0;
        if (!e) break;
        p = e + 1;
    }
    return target;
}

static sch *build_node(builder *B, const jv *schema, const char *path);

static int ref_find(const builder *B, const char *ref, int *at) {
    int lo = 0, hi = B->n_refs;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const int c = strcmp(B->ref_names[mid], ref);
        if (c == 0) { *at = mid; return 1; }
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    *at = lo;
    return 0;
}

static sch *build_ref(builder *B, const jv *value, const char *path) {
    if (!is_str(value)) fail(B, path, "$ref must be a string");
    char *ref = str_of(B, value);
    if (strncmp(ref, "#/", 2) != 0) fail(B, path, "unsupported $ref %s, only references into the same document are supported", ref);
    int at;
    if (!ref_find(B, ref, &at)) {
        if (B->n_refs == B->cap_refs) {
            B->cap_refs = B->cap_refs ? B->cap_refs * 2 : 8;
            B->ref_names = realloc(B->ref_names, sizeof(char *) * (size_t)B->cap_refs);
            B->ref_nodes = realloc(B->ref_nodes, sizeof(sch *) * (size_t)B->cap_refs);
        }
        memmove(B->ref_names + at + 1, B->ref_names + at, sizeof(char *) * (size_t)(B->n_refs - at));
        memmove(B->ref_nodes + at + 1, B->ref_nodes + at, sizeof(sch *) * (size_t)(B->n_refs - at));
        B->ref_names[at] = ref, B->ref_nodes[at] = NULL;
        B->n_refs++;
        sch *target = build_node(B, resolve_ref(B, ref, path), ref);
        ref_find(B, ref, &at);
        B->ref_nodes[at] = target;
    }
    sch *n = node(B, SK_REF);
    n->ref = ref;
    if (B->n_pending == B->cap_pending) {
        B->cap_pending = B->cap_pending ? B->cap_pending * 2 : 8;
        B->pending = realloc(B->pending, sizeof(sch *) * (size_t)B->cap_pending);
    }
    B->pending[B->n_pending++] = n;
    return n;
}

static sch *build_alternatives(builder *B, int kind, const jv *alts, const char *path) {
    if (!alts || alts->t != J_LIST) fail(B, path, "must be an array of schemas");
    if (alts->u.l.n == 0) fail(B, path, "must not be empty");
    sch *n = node(B, kind);
    n->kids = jarena_alloc(B->a, sizeof(sch *) * alts->u.l.n);
    for (size_t i = 0; i < alts->u.l.n; i++) n->kids[n->n_kids++] = build_node(B, alts->u.l.a[i], cati(B, cat(B, path, "/"), (long long)i));
    return n;
}

static sch *build_object(builder *B, const jv *schema, const char *path) {
    sch *n = node(B, SK_OBJECT);
    const jv *required = jv_get(schema, "required");
    const jv *properties = jv_get(schema, "properties");
    if (properties) {
        if (properties->t != J_MAP) fail(B, path, "properties must be an object");
        n->props = jarena_alloc(B->a, sizeof(sch_prop) * (properties->u.m.n ? properties->u.m.n : 1));
        for (size_t i = 0; i < properties->u.m.n; i++) {
            const jv *key = properties->u.m.k[i];
            char *name = str_of(B, key);
            int req = 0;
            if (required && required->t == J_LIST)
                for (size_t r = 0; r < required->u.l.n && !req; r++)
                    if (is_str(required->u.l.a[r]) && required->u.l.a[r]->u.s.n == key->u.s.n &&
                        !memcmp(required->u.l.a[r]->u.s.s, key->u.s.s, key->u.s.n))
                        req = 1;
            sch *ps = build_node(B, properties->u.m.v[i], cat(B, cat(B, path, "/properties/"), name));
            n->props[n->n_props++] = (sch_prop){name, ps, req};
        }
    }
    const jv *additional = jv_get(schema, "additionalProperties");
    if (additional) {
        if (additional->t == J_BOOL) {
            if (additional->u.b) n->additional = node(B, SK_ANY);
        } else if (additional->t == J_MAP) {
            n->additional = build_node(B, additional, cat(B, path, "/additionalProperties"));
        } else {
            fail(B, path, "additionalProperties must be a boolean or a schema");
        }
    } else if (!properties) {
        n->additional = node(B, SK_ANY);
    }
    return n;
}

static sch *build_array(builder *B, const jv *schema, const char *path) {
    sch *n = node(B, SK_ARRAY);
    const jv *items_v = jv_get(schema, "items"), *prefix = jv_get(schema, "prefixItems");
    if (items_v || prefix) {
        const char *key = items_v ? "items" : "prefixItems";
        const jv *items = items_v ? items_v : prefix;
        if (items->t == J_LIST) {
            sch *t = node(B, SK_TUPLE);
            t->kids = jarena_alloc(B->a, sizeof(sch *) * (items->u.l.n ? items->u.l.n : 1));
            for (size_t i = 0; i < items->u.l.n; i++)
                t->kids[t->n_kids++] = build_node(B, items->u.l.a[i], cati(B, cat(B, cat(B, cat(B, path, "/"), key), "/"), (long long)i));
            return t;
        }
        n->items = build_node(B, items, cat(B, cat(B, path, "/"), key));
    } else {
        n->items = node(B, SK_ANY);
    }
    n->min_items = get_count(B, schema, "minItems", path, 0);
    n->max_items = get_count(B, schema, "maxItems", path, -1);
    return n;
}

static sch *build_string(builder *B, const jv *schema, const char *path) {
    sch *n = node(B, SK_STRING);
    const jv *pattern = jv_get(schema, "pattern");
    if (pattern) {
        if (!is_str(pattern)) fail(B, path, "pattern must be a string");
        n->pattern = str_of(B, pattern);
    }
    n->format = get_format(B, schema, path);
    n->min_length = get_count(B, schema, "minLength", path, 0);
    n->max_length = get_count(B, schema, "maxLength", path, -1);
    return n;
}

static sch *build_integer(builder *B, const jv *schema, const char *path) {
    sch *n = node(B, SK_INTEGER);
    if (jv_get(schema, "minimum")) n->minimum = get_bound(B, schema, "minimum", path, 1);
    else if (jv_get(schema, "exclusiveMinimum")) n->minimum = get_bound(B, schema, "exclusiveMinimum", path, 0) + 1;
    if (jv_get(schema, "maximum")) n->maximum = get_bound(B, schema, "maximum", path, 0);
    else if (jv_get(schema, "exclusiveMaximum")) n->maximum = get_bound(B, schema, "exclusiveMaximum", path, 1) - 1;
    return n;
}

static sch *build_node_impl(builder *B, const jv *schema, const char *path) {
    if (schema->t == J_BOOL) {
        if (schema->u.b) return node(B, SK_ANY);
        fail(B, path, "false schema is not supported");
    }
    if (schema->t != J_MAP) fail(B, path, "schema must be an object");
    if (jv_get(schema, "$ref")) return build_ref(B, jv_get(schema, "$ref"), path);
    if (jv_get(schema, "oneOf") || jv_get(schema, "anyOf")) {
        const char *key = jv_get(schema, "oneOf") ? "oneOf" : "anyOf";
        return build_alternatives(B, SK_ANY_OF, jv_get(schema, key), cat(B, cat(B, path, "/"), key));
    }
    const jv *type = jv_get(schema, "type");
    if (type && type->t == J_NONE) type = NULL;
    if (type && type->t == J_LIST) {
        if (type->u.l.n == 0) fail(B, path, "type must not be empty");
        sch *n = node(B, SK_ANY_OF);
        n->kids = jarena_alloc(B->a, sizeof(sch *) * type->u.l.n);
        for (size_t i = 0; i < type->u.l.n; i++) {
            jv *alt = jv_copy(B->a, schema);
            jv_set(B->a, alt, "type", type->u.l.a[i]);
            n->kids[n->n_kids++] = build_node(B, alt, cati(B, cat(B, path, "/type/"), (long long)i));
        }
        return n;
    }
    if (jv_get(schema, "const")) {
        sch *n = node(B, SK_CONST);
        n->value = jv_get(schema, "const");
        return n;
    }
    if (jv_get(schema, "enum")) {
        const jv *values = jv_get(schema, "enum");
        if (values->t != J_LIST || values->u.l.n == 0) fail(B, path, "enum must be a non-empty array");
        sch *n = node(B, SK_ENUM);
        n->values = jarena_alloc(B->a, sizeof(jv *) * values->u.l.n);
        for (size_t i = 0; i < values->u.l.n; i++) n->values[n->n_values++] = values->u.l.a[i];
        return n;
    }
    if (type && type->t != J_STR) fail(B, path, "type must be a string or an array of strings");
    const jv *additional = jv_get(schema, "additionalProperties");
    const int has_properties = jv_get(schema, "properties") || (additional && !(additional->t == J_BOOL && additional->u.b));
    if (!type || type->u.s.n == 0) {
        if (has_properties) return build_object(B, schema, path);
        if (jv_get(schema, "allOf")) return build_alternatives(B, SK_ALL_OF, jv_get(schema, "allOf"), cat(B, path, "/allOf"));
        if (jv_get(schema, "items") || jv_get(schema, "prefixItems")) return build_array(B, schema, path);
        if (jv_get(schema, "pattern") || jv_get(schema, "minLength") || jv_get(schema, "maxLength") || get_format(B, schema, path) != SF_NONE)
            return build_string(B, schema, path);
        return node(B, SK_ANY);
    }
    if (str_eq(type, "object")) {
        if (!has_properties && jv_get(schema, "allOf")) return build_alternatives(B, SK_ALL_OF, jv_get(schema, "allOf"), cat(B, path, "/allOf"));
        return build_object(B, schema, path);
    }
    if (str_eq(type, "string")) {
        if (jv_get(schema, "allOf")) return build_alternatives(B, SK_ALL_OF, jv_get(schema, "allOf"), cat(B, path, "/allOf"));
        return build_string(B, schema, path);
    }
    if (str_eq(type, "array")) return build_array(B, schema, path);
    if (str_eq(type, "integer")) return build_integer(B, schema, path);
    if (str_eq(type, "number")) return node(B, SK_NUMBER);
    if (str_eq(type, "boolean")) return node(B, SK_BOOLEAN);
    if (str_eq(type, "null")) return node(B, SK_NULL);
    fail(B, path, "unrecognized type %.*s", (int)type->u.s.n, type->u.s.s);
}

static sch *build_node(builder *B, const jv *schema, const char *path) {
    if (++B->depth > COMMON_RECURSIVE_LIMIT) {
        snprintf(B->why, B->why_len, "JSON schema is nested more than %d levels deep", COMMON_RECURSIVE_LIMIT);
        longjmp(B->fail, 1);
    }
    sch *n = build_node_impl(B, schema, path);
    B->depth--;
    return n;
}

int sch_from_json(jarena *a, const jv *schema, sch_doc *doc, char *why, size_t why_len) {
    builder B;
    memset(&B, 0, sizeof(B));
    B.a = a, B.root = schema, B.doc = doc, B.why = why, B.why_len = why_len;
    memset(doc, 0, sizeof(*doc));
    if (setjmp(B.fail)) {
        free(B.ref_names), free(B.ref_nodes), free(B.pending);
        return -1;
    }
    doc->root = build_node(&B, schema, "#");
    doc->n_refs = B.n_refs;
    doc->ref_names = jarena_alloc(a, sizeof(char *) * (size_t)(B.n_refs ? B.n_refs : 1));
    doc->ref_nodes = jarena_alloc(a, sizeof(sch *) * (size_t)(B.n_refs ? B.n_refs : 1));
    for (int i = 0; i < B.n_refs; i++) doc->ref_names[i] = B.ref_names[i], doc->ref_nodes[i] = B.ref_nodes[i];
    for (int i = 0; i < B.n_pending; i++) {
        int at;
        if (ref_find(&B, B.pending[i]->ref, &at)) B.pending[i]->target = B.ref_nodes[at];
    }
    free(B.ref_names), free(B.ref_nodes), free(B.pending);
    return 0;
}

static int json_type(const jv *v) {
    switch (v->t) {
        case J_NONE: return ST_NULL;
        case J_BOOL: return ST_BOOLEAN;
        case J_INT: return ST_INTEGER;
        case J_FLOAT: return ST_NUMBER;
        case J_STR: return ST_STRING;
        case J_LIST: return ST_ARRAY;
        default: return ST_OBJECT;
    }
}

typedef struct { const sch **v; int n, cap; } visited_t;
static int visited_add(visited_t *s, const sch *x) {
    for (int i = 0; i < s->n; i++)
        if (s->v[i] == x) return 0;
    if (s->n == s->cap) { s->cap = s->cap ? s->cap * 2 : 8; s->v = realloc(s->v, sizeof(*s->v) * (size_t)s->cap); }
    s->v[s->n++] = x;
    return 1;
}
static void visited_del(visited_t *s, const sch *x) {
    for (int i = 0; i < s->n; i++)
        if (s->v[i] == x) { s->v[i] = s->v[--s->n]; return; }
}

static int value_types_impl(const sch *s, visited_t *visited, int *depth, sch_types *out) {
    if (++*depth > COMMON_RECURSIVE_LIMIT) return -1;
    sch_types t = 0;
    int rc = 0;
    switch (s->kind) {
        case SK_ANY: t = SCH_TYPES_ALL; break;
        case SK_NULL: t = 1u << ST_NULL; break;
        case SK_BOOLEAN: t = 1u << ST_BOOLEAN; break;
        case SK_NUMBER: t = (1u << ST_NUMBER) | (1u << ST_INTEGER); break;
        case SK_INTEGER: t = 1u << ST_INTEGER; break;
        case SK_STRING: t = 1u << ST_STRING; break;
        case SK_ARRAY: case SK_TUPLE: t = 1u << ST_ARRAY; break;
        case SK_OBJECT: t = 1u << ST_OBJECT; break;
        case SK_CONST: t = 1u << json_type(s->value); break;
        case SK_ENUM: for (int i = 0; i < s->n_values; i++) t |= 1u << json_type(s->values[i]); break;
        case SK_REF:
            if (s->target && visited_add(visited, s->target)) {
                rc = value_types_impl(s->target, visited, depth, &t);
                visited_del(visited, s->target);
            }
            break;
        case SK_ANY_OF:
            for (int i = 0; i < s->n_kids && rc == 0; i++) {
                sch_types k = 0;
                rc = value_types_impl(s->kids[i], visited, depth, &k);
                t |= k;
            }
            break;
        case SK_ALL_OF:
            t = SCH_TYPES_ALL;
            for (int i = 0; i < s->n_kids && rc == 0; i++) {
                sch_types k = 0;
                rc = value_types_impl(s->kids[i], visited, depth, &k);
                t &= k;
            }
            break;
    }
    --*depth;
    *out = t;
    return rc;
}

int sch_value_types(const sch *s, sch_types *out) {
    visited_t v = {0};
    int depth = 0;
    const int rc = value_types_impl(s, &v, &depth, out);
    free(v.v);
    return rc;
}

static int may_be_string_impl(const sch *s, visited_t *visited, int *depth) {
    if (++*depth > COMMON_RECURSIVE_LIMIT) return 0;
    int r = 0;
    switch (s->kind) {
        case SK_STRING: r = 1; break;
        case SK_CONST: r = s->value->t == J_STR; break;
        case SK_ENUM:
            for (int i = 0; i < s->n_values && !r; i++) r = s->values[i]->t == J_STR;
            break;
        case SK_REF:
            if (s->target && visited_add(visited, s->target)) {
                r = may_be_string_impl(s->target, visited, depth);
                visited_del(visited, s->target);
            }
            break;
        case SK_ANY_OF:
            for (int i = 0; i < s->n_kids && !r; i++) r = may_be_string_impl(s->kids[i], visited, depth);
            break;
        case SK_ALL_OF: {
            int any_string = 0, all = 1;
            for (int i = 0; i < s->n_kids && all; i++) {
                if (s->kids[i]->kind == SK_ANY) continue;
                if (!may_be_string_impl(s->kids[i], visited, depth)) all = 0;
                else any_string = 1;
            }
            r = all && any_string;
            break;
        }
        default: r = 0;
    }
    --*depth;
    return r;
}

int sch_may_be_string(const sch *s) {
    visited_t v = {0};
    int depth = 0;
    const int r = may_be_string_impl(s, &v, &depth);
    free(v.v);
    return r;
}

const char *sch_kind_name(int kind) {
    static const char *names[] = {"any", "ref", "anyOf", "allOf", "const", "enum", "null", "boolean", "number", "integer", "string", "array", "tuple", "object"};
    return kind >= 0 && kind <= SK_OBJECT ? names[kind] : "?";
}

const char *sch_type_name(int type) {
    static const char *names[] = {"null", "boolean", "number", "integer", "string", "array", "object"};
    return type >= 0 && type <= ST_OBJECT ? names[type] : "?";
}
