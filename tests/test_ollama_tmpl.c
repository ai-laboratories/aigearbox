#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/jinja.h"
#include "../src/ollama_tmpl.h"
int main(void) {
    static char buf[1 << 22];
    size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
    char why[600] = "";
    jarena *a = jarena_new();
    jv *r = jv_from_json(a, buf, n, why, sizeof(why)), *tm = r ? jv_get(r, "template") : NULL;
    if (!tm || tm->t != J_STR) { printf("BAD INPUT %s", why); return 1; }
    ag_otmpl *t = ag_otmpl_parse(tm->u.s.s, tm->u.s.n, why, sizeof(why));
    if (!t) { printf("REFUSED: %s", why); return 0; }
    char *out = NULL; size_t on = 0;
    if (jv_get(r, "tags")) { char o[64], cl[64]; ag_otmpl_think_tags(t, o, sizeof(o), cl, sizeof(cl)); printf("%s|%s", o, cl); return 0; }
    jv *oa = jv_get(r, "openai");
    int rc;
    if (oa && oa->t == J_MAP) {
        char *o = jv_dump(a, oa, NULL);
        rc = ag_otmpl_render(t, o, strlen(o), &out, &on, why, sizeof(why));
    } else rc = ag_otmpl_render_native(t, buf, n, &out, &on, why, sizeof(why));
    if (rc != 0) { printf("FAILED: %s", why); return 0; }
    fwrite(out, 1, on, stdout);
    free(out); ag_otmpl_free(t); jarena_free(a);
    return 0;
}
