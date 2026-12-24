#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/ollama_api.h"
#include "../src/ollama_parse.h"
#include "../src/ollama_render.h"

static void order_all(ov *v) {
    if (!v) return;
    if (v->k == OV_MAP) v->ordered = 1;
    for (size_t i = 0; (v->k == OV_MAP || v->k == OV_LIST) && i < v->na; i++) order_all(v->a[i]);
}
static void put_think(osb *b, const oa_think *t) {
    if (t->k == OT_BOOL) sb_puts(b, t->b ? "true" : "false");
    else if (t->k == OT_STR) oj_str(b, t->s, 1);
    else sb_puts(b, "null");
}
static void put_strs(osb *b, const char *const *l, int n) {
    if (!l) { sb_puts(b, "null"); return; }
    sb_putc(b, '[');
    for (int i = 0; i < n; i++) { if (i) sb_putc(b, ','); oj_str(b, os_z(l[i]), 1); }
    sb_putc(b, ']');
}
static void put_calls(osb *b, const oa_call *c, int n) {
    if (!n) { sb_puts(b, "null"); return; }
    sb_putc(b, '[');
    for (int i = 0; i < n; i++) {
        if (i) sb_putc(b, ',');
        sb_putc(b, '{');
        if (c[i].id.n) { sb_puts(b, "\"id\":"); oj_str(b, c[i].id, 1); sb_putc(b, ','); }
        sb_puts(b, "\"function\":{\"index\":");
        sb_putf(b, "%lld", c[i].index);
        sb_puts(b, ",\"name\":");
        oj_str(b, c[i].name, 1);
        sb_puts(b, ",\"arguments\":");
        oj_args(b, c[i].args, 1);
        sb_puts(b, "}}");
    }
    sb_putc(b, ']');
}

int main(void) {
    static char buf[1 << 22];
    const size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
    char why[800] = "";
    jarena *a = jarena_new();
    ov *r = ov_parse(a, buf, n, why, sizeof(why));
    if (!r || r->k != OV_MAP) { printf("BAD INPUT %s", why); return 1; }
    oa_think think = {OT_NIL, 0, {"", 0}};
    const ov *tv = ov_get(r, OSL("think_value"));
    if (tv && tv->k == OV_BOOL) think.k = OT_BOOL, think.b = tv->b;
    else if (tv && tv->k == OV_STR) think.k = OT_STR, think.s = tv->s;
    const ostr rname = ov_sval(ov_get(r, OSL("renderer"))), pname = ov_sval(ov_get(r, OSL("parser")));
    if (rname.n) {
        char name[128];
        snprintf(name, sizeof(name), "%.*s", (int)rname.n, rname.s);
        oa_req q;
        ov *oa = ov_get(r, OSL("openai"));
        int rc;
        if (oa) {
            order_all(oa);
            osb t = {0};
            oj_any(&t, oa, 0);
            rc = oa_request(a, t.s, t.n, 1, NULL, &q, why, sizeof(why));
            sb_free(&t);
        } else {
            rc = oa_request(a, buf, n, 0, NULL, &q, why, sizeof(why));
            if (!rc) q.think = think;
        }
        osb out = {0};
        if (rc) { printf("FAILED: %s", why); jarena_free(a); return 0; }
        if (!ag_orender_known(name)) printf("UNKNOWN RENDERER");
        else if (ag_orender(name, a, q.msgs, q.n, q.tools, q.tools_nil ? 0 : q.n_tools, &q.think, &out, why, sizeof(why))) printf("FAILED: %s", why);
        else fwrite(out.s, 1, out.n, stdout);
        sb_free(&out);
        osb m = {0};
        sb_puts(&m, "{\"bos\":");
        oj_str(&m, os_z(ag_orender_bos(name)), 1);
        sb_puts(&m, ",\"thinking\":");
        oa_thinking th;
        if (ag_orender_thinking(name, &th)) {
            sb_puts(&m, "{\"values\":[");
            for (int i = 0; i < th.n; i++) { if (i) sb_putc(&m, ','); put_think(&m, &th.v[i]); }
            sb_puts(&m, "],\"default\":");
            put_think(&m, &th.def);
            sb_putc(&m, '}');
        } else sb_puts(&m, "null");
        sb_putc(&m, '}');
        fputc(0, stdout);
        printf("META%s", m.s);
        sb_free(&m);
        jarena_free(a);
        return 0;
    }
    if (pname.n) {
        char name[128];
        snprintf(name, sizeof(name), "%.*s", (int)pname.n, pname.s);
        ag_oparser *p = ag_oparser_new(name);
        if (!p) { printf("UNKNOWN"); return 0; }
        oa_tool *tools = NULL;
        int nt = 0;
        const ov *tl = ov_get(r, OSL("tools"));
        oa_tools(a, tl, &tools, &nt);
        const ov *lv = ov_get(r, OSL("last"));
        oa_msg *last = lv && lv->k == OV_MAP ? oa_message(a, lv, why, sizeof(why)) : NULL;
        ag_oparser_init(p, a, tools, tl && tl->k == OV_LIST ? nt : -1, last, &think);
        osb o = {0};
        sb_puts(&o, "{\"tools\":");
        if (!tl || tl->k != OV_LIST) sb_puts(&o, "null");
        else {
            sb_putc(&o, '[');
            for (int i = 0; i < nt; i++) { if (i) sb_putc(&o, ','); oj_tool(&o, &tools[i], 1); }
            sb_putc(&o, ']');
        }
        const char *const *cl;
        const int ncl = ag_oparser_thinking_close(p, &cl);
        sb_puts(&o, ",\"close\":");
        put_strs(&o, cl, ncl);
        const char *const *pr;
        const int npr = ag_oparser_preserved(p, &pr);
        sb_puts(&o, ",\"preserved\":");
        put_strs(&o, pr, npr);
        sb_puts(&o, ag_oparser_tool_support(p) ? ",\"tool\":true" : ",\"tool\":false");
        sb_puts(&o, ag_oparser_thinking_support(p) ? ",\"thinking\":true" : ",\"thinking\":false");
        sb_puts(&o, ",\"steps\":");
        int unmarshallable = 0;
        const ov *ch = ov_get(r, OSL("chunks"));
        if (!ch || ch->k != OV_LIST || !ch->na) sb_puts(&o, "null");
        else {
            sb_putc(&o, '[');
            for (size_t i = 0; i < ch->na; i++) {
                ag_oparsed res;
                const ostr c = ov_sval(ch->a[i]);
                const int rc = ag_oparser_add(p, c.s, c.n, i == ch->na - 1, &res, why, sizeof(why));
                if (i) sb_putc(&o, ',');
                sb_puts(&o, "{\"content\":");
                oj_str(&o, rc ? (ostr){"", 0} : res.content, 1);
                sb_puts(&o, ",\"thinking\":");
                oj_str(&o, rc ? (ostr){"", 0} : res.thinking, 1);
                sb_puts(&o, ",\"calls\":");
                put_calls(&o, rc ? NULL : res.calls, rc ? 0 : res.n_calls);
                for (int k = 0; !rc && k < res.n_calls; k++) if (!ov_finite(res.calls[k].args)) unmarshallable = 1;
                if (rc) { sb_puts(&o, ",\"err\":"); oj_str(&o, os_z(why), 1); }
                sb_putc(&o, '}');
            }
            sb_putc(&o, ']');
        }
        sb_putc(&o, '}');
        if (!unmarshallable) fwrite(o.s, 1, o.n, stdout);
        sb_free(&o);
        ag_oparser_free(p);
        jarena_free(a);
        return 0;
    }
    printf("BAD INPUT: neither renderer nor parser");
    return 1;
}
