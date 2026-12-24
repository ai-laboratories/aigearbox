#include "ollama_render.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ag_say(char *why, size_t why_len, const char *fmt, ...);

#define IM_START "<|im_start|>"
#define IM_END "<|im_end|>"

static ostr img_tags(jarena *a, ostr content, int count, int *offset) {
    if (!count) return content;
    if (os_contains(content, OSL("[img-"))) { *offset += count; return content; }
    osb pre = {0}, body = {0};
    sb_put(&pre, "", 0);
    sb_os(&body, content);
    for (int i = 0; i < count; i++) {
        char tag[32];
        const int k = snprintf(tag, sizeof(tag), "[img-%d]", *offset + i);
        const ostr cur = sb_str(&body);
        const long at = os_index(cur, OSL("[img]"));
        if (at >= 0) {
            osb nb = {0};
            sb_put(&nb, cur.s, (size_t)at);
            sb_put(&nb, tag, (size_t)k);
            sb_os(&nb, os_from(cur, (size_t)at + 5));
            sb_free(&body);
            body = nb;
        } else sb_put(&pre, tag, (size_t)k);
    }
    const ostr cur = sb_str(&body);
    if (pre.n && cur.n) {
        size_t sz;
        const uint32_t r = os_rune(cur, 0, &sz);
        if (r != 0xFFFD && !os_is_space(r)) sb_putc(&pre, ' ');
    }
    sb_os(&pre, cur);
    const ostr out = sb_take(a, &pre);
    sb_free(&pre);
    sb_free(&body);
    *offset += count;
    return out;
}
static void call_arg(osb *b, const ov *v) {
    if (!v || v->k == OV_NIL) { sb_puts(b, "null"); return; }
    if (v->k == OV_STR) { sb_os(b, v->s); return; }
    if (v->k == OV_MAP || v->k == OV_LIST) { oj_any(b, v, 1); return; }
    og_any(b, v);
}
static void add_spaces(osb *out, ostr j) {
    int in = 0, esc = 0;
    for (size_t i = 0; i < j.n; i++) {
        const char c = j.s[i];
        if (in) {
            sb_putc(out, c);
            if (esc) { esc = 0; continue; }
            if (c == '\\') { esc = 1; continue; }
            if (c == '"') in = 0;
            continue;
        }
        if (c == '"') { in = 1; sb_putc(out, c); }
        else if (c == ':') sb_puts(out, ": ");
        else if (c == ',') sb_puts(out, ", ");
        else sb_putc(out, c);
    }
}
static void tool_spaced(osb *out, const oa_tool *t) {
    osb j = {0};
    oj_tool(&j, t, 1);
    add_spaces(out, sb_str(&j));
    sb_free(&j);
}
static void args_spaced(osb *out, const ov *args) {
    osb j = {0};
    oj_args(&j, args, 1);
    add_spaces(out, sb_str(&j));
    sb_free(&j);
}

static void py_str(osb *b, ostr s) {
    sb_putc(b, '"');
    for (size_t i = 0; i < s.n;) {
        size_t sz;
        const uint32_t r = os_rune(s, i, &sz);
        switch (r) {
            case '"': case '\\': sb_putc(b, '\\'); sb_putc(b, (char)r); break;
            case '\b': sb_puts(b, "\\b"); break;
            case '\f': sb_puts(b, "\\f"); break;
            case '\n': sb_puts(b, "\\n"); break;
            case '\r': sb_puts(b, "\\r"); break;
            case '\t': sb_puts(b, "\\t"); break;
            default:
                if (r < 0x20) sb_putf(b, "\\u%04x", (unsigned)r);
                else sb_rune(b, r);
        }
        i += sz;
    }
    sb_putc(b, '"');
}
static void fmt_float(osb *b, double f, char how) {
    if (f < 0 || signbit(f)) { sb_putc(b, '-'); f = -f; }
    if (f == 0) { sb_puts(b, how == 'e' ? "0e+00" : "0"); return; }
    char dig[32], tmp[64];
    int p = 1;
    for (; p <= 17; p++) { snprintf(tmp, sizeof(tmp), "%.*e", p - 1, f); if (strtod(tmp, NULL) == f) break; }
    int j = 0;
    for (const char *q = tmp; *q && *q != 'e'; q++) if (*q >= '0' && *q <= '9') dig[j++] = *q;
    dig[j] = 0;
    while (j > 1 && dig[j - 1] == '0') dig[--j] = 0;
    const int exp = atoi(strchr(tmp, 'e') + 1), dp = exp + 1;
    if (how == 'e') {
        sb_put(b, dig, 1);
        if (j > 1) { sb_putc(b, '.'); sb_put(b, dig + 1, (size_t)(j - 1)); }
        sb_putf(b, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
        return;
    }
    if (dp <= 0) { sb_puts(b, "0."); for (int i = 0; i < -dp; i++) sb_putc(b, '0'); sb_put(b, dig, (size_t)j); }
    else if (dp >= j) { sb_put(b, dig, (size_t)j); for (int i = j; i < dp; i++) sb_putc(b, '0'); }
    else { sb_put(b, dig, (size_t)dp); sb_putc(b, '.'); sb_put(b, dig + dp, (size_t)(j - dp)); }
}
static int py_value(osb *b, const ov *v, int indent, const char *sep, const char *colon, int depth) {
    if (depth > 64) return -1;
    switch (v->k) {
        case OV_NIL: sb_puts(b, "null"); return 0;
        case OV_BOOL: sb_puts(b, v->b ? "true" : "false"); return 0;
        case OV_STR: py_str(b, v->s); return 0;
        case OV_NUM: {
            const ostr t = v->s;
            if (os_index(t, OSL(".")) < 0 && os_index(t, OSL("e")) < 0 && os_index(t, OSL("E")) < 0) {
                if (os_eqz(t, "-0")) sb_putc(b, '0');
                else sb_os(b, t);
                return 0;
            }
            const double n = v->f, a = fabs(n);
            if (isinf(n)) { sb_puts(b, n < 0 ? "-Infinity" : "Infinity"); return 0; }
            if (a >= 1e16 || (a != 0 && a < 1e-4)) { fmt_float(b, n, 'e'); return 0; }
            osb t2 = {0};
            fmt_float(&t2, n, 'f');
            sb_os(b, sb_str(&t2));
            if (!memchr(t2.s, '.', t2.n)) sb_puts(b, ".0");
            sb_free(&t2);
            return 0;
        }
        case OV_LIST: case OV_MAP: {
            const int map = v->k == OV_MAP;
            sb_putc(b, map ? '{' : '[');
            for (size_t i = 0; i < v->na; i++) {
                if (i) sb_puts(b, sep);
                if (indent > 0) { sb_putc(b, '\n'); for (int s = 0; s < indent * (depth + 1); s++) sb_putc(b, ' '); }
                if (map) { py_str(b, v->key[i]); sb_puts(b, colon); }
                if (py_value(b, v->a[i], indent, sep, colon, depth + 1)) return -1;
            }
            if (indent > 0 && v->na) { sb_putc(b, '\n'); for (int s = 0; s < indent * depth; s++) sb_putc(b, ' '); }
            sb_putc(b, map ? '}' : ']');
            return 0;
        }
        default: return -1;
    }
}
int ag_opython_json(ostr go_json, int indent, int compact, osb *out) {
    jarena *a = jarena_new();
    char w[128];
    const ov *v = ov_parse(a, go_json.s, go_json.n, w, sizeof(w));
    const int rc = v ? py_value(out, v, indent, compact ? "," : indent > 0 ? "," : ", ", compact ? ":" : ": ", 0) : -1;
    jarena_free(a);
    return rc;
}
static int py_tool(osb *out, const oa_tool *t) {
    osb j = {0};
    oj_tool(&j, t, 1);
    const int rc = ag_opython_json(sb_str(&j), 0, 0, out);
    sb_free(&j);
    return rc;
}
static int py_any(osb *out, const ov *v) {
    osb j = {0};
    oj_any(&j, v, 1);
    const int rc = ag_opython_json(sb_str(&j), 0, 0, out);
    sb_free(&j);
    return rc;
}

static const char QWEN35_TOOL_POSTAMBLE[] = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
    "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call "
    "in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal "
    "with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
static const char QWEN38_XHIGH[] = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
static const char QWEN38_LOW[] = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without "
    "unnecessary elaboration.";
typedef struct { int thinking, v38, always_think_block, empty_think; } q35_cfg;
static ostr q35_content(jarena *a, const oa_msg *m, int *offset) { return img_tags(a, m->content, m->n_images, offset); }
static void q35_split(ostr content, ostr thinking, int is_thinking, int extract, ostr *reasoning, ostr *rest) {
    *rest = content;
    *reasoning = (ostr){"", 0};
    if (is_thinking && thinking.n) { *reasoning = os_trim_space(thinking); return; }
    if (!extract) return;
    const long idx = os_index(content, OSL("</think>"));
    if (idx >= 0) {
        const ostr before = os_to(content, (size_t)idx);
        const long open = os_last_index(before, OSL("<think>"));
        *reasoning = open >= 0 ? os_from(before, (size_t)open + 7) : before;
        *rest = os_trim_left(os_from(content, (size_t)idx + 8), "\n");
    }
    *reasoning = os_trim_space(*reasoning);
}
static int qwen35(const q35_cfg *cf, jarena *a, const oa_msg *msgs0, int n0, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb,
                  char *why, size_t why_len) {
    const oa_msg *msgs = msgs0;
    int n = n0;
    if (cf->v38) {
        int count = 0;
        osb ins = {0};
        sb_put(&ins, "", 0);
        int first = 1;
        for (int i = 0; i < n0; i++) {
            if (!os_eqz(msgs0[i].role, "system") && !os_eqz(msgs0[i].role, "developer")) continue;
            if (msgs0[i].n_images) { ag_say(why, why_len, "%.*s message cannot contain images", (int)msgs0[i].role.n, msgs0[i].role.s); sb_free(&ins); return -1; }
            count++;
            const ostr c = os_trim_space(msgs0[i].content);
            if (c.n) { if (!first) sb_puts(&ins, "\n\n"); sb_os(&ins, c); first = 0; }
        }
        if (count && !(count == 1 && os_eqz(msgs0[0].role, "system"))) {
            oa_msg *nm = jarena_alloc(a, sizeof(*nm) * (size_t)(n0 - count + 2));
            int k = 0;
            memset(&nm[k], 0, sizeof(nm[k]));
            nm[k].role = OSL("system");
            nm[k++].content = sb_take(a, &ins);
            for (int i = 0; i < n0; i++) if (!os_eqz(msgs0[i].role, "system") && !os_eqz(msgs0[i].role, "developer")) nm[k++] = msgs0[i];
            msgs = nm, n = k;
        }
        sb_free(&ins);
        if (!n) { ag_say(why, why_len, "no messages provided"); return -1; }
        if (os_eqz(msgs[0].role, "system") && msgs[0].n_images) { ag_say(why, why_len, "system message cannot contain images"); return -1; }
        int found = 0;
        for (int i = 0; i < n && !found; i++) {
            if (!os_eqz(msgs[i].role, "user")) continue;
            int off = 0;
            const ostr c = os_trim_space(q35_content(a, &msgs[i], &off));
            if (!(os_has_prefix(c, OSL("<tool_response>")) && os_has_suffix(c, OSL("</tool_response>")))) found = 1;
        }
        if (!found) { ag_say(why, why_len, "no user query found in messages"); return -1; }
    }
    int is_thinking = cf->thinking;
    if (think->k != OT_NIL) is_thinking = oa_think_bool(think);
    const char *instr = "";
    if (cf->v38) {
        if (think->k == OT_NIL) instr = QWEN38_XHIGH;
        else if (!oa_think_bool(think)) instr = "";
        else {
            const ostr s = oa_think_string(think);
            instr = os_eqz(s, "low") ? QWEN38_LOW : os_eqz(s, "medium") ? "" : QWEN38_XHIGH;
        }
    }
    if (n_tools > 0) {
        sb_puts(sb, IM_START "system\n");
        if (*instr) { sb_puts(sb, instr); sb_puts(sb, "\n\n"); }
        sb_puts(sb, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (int i = 0; i < n_tools; i++) { sb_putc(sb, '\n'); tool_spaced(sb, &tools[i]); }
        sb_puts(sb, QWEN35_TOOL_POSTAMBLE);
        if (n > 0 && os_eqz(msgs[0].role, "system")) {
            int off = 0;
            const ostr sc = os_trim_space(q35_content(a, &msgs[0], &off));
            if (sc.n) { sb_puts(sb, "\n\n"); sb_os(sb, sc); }
        }
        sb_puts(sb, IM_END "\n");
    } else if (n > 0 && os_eqz(msgs[0].role, "system")) {
        int off = 0;
        const ostr sc = os_trim_space(q35_content(a, &msgs[0], &off));
        if (!cf->v38 || sc.n || *instr) {
            sb_puts(sb, IM_START "system\n");
            if (*instr) { sb_puts(sb, instr); if (sc.n) sb_puts(sb, "\n\n"); }
            sb_os(sb, sc);
            sb_puts(sb, IM_END "\n");
        }
    } else if (*instr) {
        sb_puts(sb, IM_START "system\n");
        sb_puts(sb, instr);
        sb_puts(sb, IM_END "\n");
    }
    int multi = 1, last_query = n - 1;
    for (int i = n - 1; i >= 0; i--) {
        if (multi && os_eqz(msgs[i].role, "user")) {
            int off = 0;
            const ostr c = os_trim_space(q35_content(a, &msgs[i], &off));
            if (!(os_has_prefix(c, OSL("<tool_response>")) && os_has_suffix(c, OSL("</tool_response>")))) multi = 0, last_query = i;
        }
    }
    int offset = 0;
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        const ostr content = os_trim_space(q35_content(a, m, &offset));
        const int last = i == n - 1, prefill = last && os_eqz(m->role, "assistant");
        if (os_eqz(m->role, "user") || (os_eqz(m->role, "system") && i != 0)) {
            sb_puts(sb, IM_START);
            sb_os(sb, m->role);
            sb_putc(sb, '\n');
            sb_os(sb, content);
            sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "assistant")) {
            const int block = cf->always_think_block || (is_thinking && i > last_query);
            ostr reasoning, rest;
            q35_split(content, m->thinking, block, !cf->v38, &reasoning, &rest);
            sb_puts(sb, IM_START "assistant\n");
            if (block) { sb_puts(sb, "<think>\n"); sb_os(sb, reasoning); sb_puts(sb, "\n</think>\n\n"); }
            sb_os(sb, rest);
            for (int j = 0; j < m->n_calls; j++) {
                if (j == 0) { if (os_trim_space(rest).n) sb_puts(sb, "\n\n"); }
                else sb_putc(sb, '\n');
                sb_puts(sb, "<tool_call>\n<function=");
                sb_os(sb, m->calls[j].name);
                sb_puts(sb, ">\n");
                const ov *ar = m->calls[j].args;
                for (size_t k = 0; ar && k < ar->na; k++) {
                    sb_puts(sb, "<parameter=");
                    sb_os(sb, ar->key[k]);
                    sb_puts(sb, ">\n");
                    call_arg(sb, ar->a[k]);
                    sb_puts(sb, "\n</parameter>\n");
                }
                sb_puts(sb, "</function>\n</tool_call>");
            }
            if (!prefill) sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "tool")) {
            if (i == 0 || !os_eqz(msgs[i - 1].role, "tool")) sb_puts(sb, IM_START "user");
            sb_puts(sb, "\n<tool_response>\n");
            sb_os(sb, content);
            sb_puts(sb, "\n</tool_response>");
            if (i == n - 1 || !os_eqz(msgs[i + 1].role, "tool")) sb_puts(sb, IM_END "\n");
        } else if (cf->v38 && !os_eqz(m->role, "system")) {
            sb_puts(sb, IM_START);
            sb_os(sb, m->role);
            sb_putc(sb, '\n');
            sb_os(sb, content);
            sb_puts(sb, IM_END "\n");
        }
        if (last && !prefill) {
            sb_puts(sb, IM_START "assistant\n");
            if (is_thinking) sb_puts(sb, "<think>\n");
            else if (cf->empty_think) sb_puts(sb, "<think>\n\n</think>\n\n");
        }
    }
    return 0;
}

static ostr q4_role(ostr r) { return os_eqz(r, "developer") ? OSL("system") : r; }
static ostr q4_strip(ostr s) {
    size_t i = 0;
    while (i < s.n) { size_t sz; const uint32_t r = os_rune(s, i, &sz); if (!(os_is_space(r) || (r >= 0x1c && r <= 0x1f))) break; i += sz; }
    s = os_from(s, i);
    while (s.n) {
        size_t st = s.n - 1;
        while (st > 0 && ((unsigned char)s.s[st] & 0xC0) == 0x80 && s.n - st < 4) st--;
        size_t sz;
        uint32_t r = os_rune(s, st, &sz);
        if (st + sz != s.n) r = 0xFFFD, sz = 1, st = s.n - 1;
        if (!(os_is_space(r) || (r >= 0x1c && r <= 0x1f))) break;
        s.n = st;
    }
    return s;
}
static int qwen4(jarena *a, const oa_msg *msgs0, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb, char *why, size_t why_len) {
    const char *effort = "high";
    if (think->k == OT_BOOL) effort = think->b ? "high" : "off";
    else if (think->k == OT_STR) {
        const ostr v = think->s;
        effort = os_eqz(v, "off") ? "off" : os_eqz(v, "low") ? "low" : os_eqz(v, "high") || os_eqz(v, "medium") ? "high"
               : os_eqz(v, "xhigh") || os_eqz(v, "max") ? "xhigh" : "high";
    }
    sb_puts(sb, IM_START "system\nReasoning effort is set to ");
    sb_puts(sb, effort);
    sb_putc(sb, '.');
    if (n_tools > 0) {
        sb_puts(sb, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < n_tools; i++) {
            if (py_tool(sb, &tools[i])) { ag_say(why, why_len, "render Qwen4 tool \"%.*s\": JSON nesting exceeds 64 levels", (int)tools[i].name.n, tools[i].name.s); return -1; }
            sb_putc(sb, '\n');
        }
        sb_puts(sb, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
                    "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    sb_puts(sb, IM_END "\n");
    oa_msg *msgs = jarena_alloc(a, sizeof(*msgs) * (size_t)(n + 1));
    if (n) memcpy(msgs, msgs0, sizeof(*msgs) * (size_t)n);
    const oa_msg *asst = NULL;
    for (int i = 0; i < n;) {
        if (os_eqz(msgs[i].role, "assistant")) { asst = &msgs0[i]; i++; continue; }
        if (!os_eqz(msgs[i].role, "tool")) { i++; continue; }
        const int st = i;
        while (i < n && os_eqz(msgs[i].role, "tool")) i++;
        int pos[256], ok = i - st <= 256;
        for (int k = st; ok && k < i; k++) {
            if (msgs[k].n_images) { ok = 0; break; }
            int p = -1;
            for (int c = 0; asst && c < asst->n_calls && p < 0; c++)
                if (asst->calls[c].id.n && os_eq(asst->calls[c].id, msgs[k].tool_call_id)) p = c;
            if (p < 0) { ok = 0; break; }
            pos[k - st] = p;
        }
        if (!ok) continue;
        for (int x = st + 1; x < i; x++)
            for (int y = x; y > st && pos[y - st] < pos[y - 1 - st]; y--) {
                const oa_msg t = msgs[y]; msgs[y] = msgs[y - 1]; msgs[y - 1] = t;
                const int tp = pos[y - st]; pos[y - st] = pos[y - 1 - st]; pos[y - 1 - st] = tp;
            }
    }
    const int open_turn = n > 0 && os_eqz(q4_role(msgs[n - 1].role), "assistant");
    int offset = 0;
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        const ostr content = img_tags(a, m->content, m->n_images, &offset), role = q4_role(m->role);
        if (os_eqz(role, "system") || os_eqz(role, "user")) {
            sb_puts(sb, IM_START); sb_os(sb, role); sb_putc(sb, '\n'); sb_os(sb, content); sb_puts(sb, IM_END "\n");
        } else if (os_eqz(role, "assistant")) {
            sb_puts(sb, IM_START "assistant\n<think>");
            sb_os(sb, q4_strip(m->thinking));
            sb_puts(sb, "</think>");
            sb_os(sb, q4_strip(content));
            for (int c = 0; c < m->n_calls; c++) {
                sb_puts(sb, "<tool_call>\n<function=");
                sb_os(sb, m->calls[c].name);
                sb_puts(sb, ">\n");
                const ov *ar = m->calls[c].args;
                for (size_t k = 0; ar && k < ar->na; k++) {
                    sb_puts(sb, "<parameter=");
                    sb_os(sb, ar->key[k]);
                    sb_puts(sb, ">\n");
                    if (ar->a[k]->k == OV_STR) sb_os(sb, ar->a[k]->s);
                    else if (py_any(sb, ar->a[k])) { ag_say(why, why_len, "render Qwen4 tool call: JSON nesting exceeds 64 levels"); return -1; }
                    sb_puts(sb, "\n</parameter>\n");
                }
                sb_puts(sb, "</function>\n</tool_call>");
            }
            if (i < n - 1) sb_puts(sb, IM_END "\n");
        } else if (os_eqz(role, "tool")) {
            sb_puts(sb, IM_START "tool\n"); sb_os(sb, content); sb_puts(sb, "\n" IM_END "\n");
        } else {
            sb_puts(sb, IM_START); sb_os(sb, role); sb_putc(sb, '\n'); sb_os(sb, content); sb_puts(sb, IM_END "\n");
        }
    }
    if (!open_turn) {
        sb_puts(sb, IM_START "assistant\n<think>");
        if (!strcmp(effort, "off")) sb_puts(sb, "</think>");
    }
    return 0;
}

static int mimo(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb, char *why, size_t why_len) {
    if (n_tools > 0) {
        sb_puts(sb, IM_START "system\nYou are provided with the following tools:\n\n<tools>");
        for (int i = 0; i < n_tools; i++) {
            sb_putc(sb, '\n');
            if (py_tool(sb, &tools[i])) { ag_say(why, why_len, "render MiMo tool \"%.*s\": JSON nesting exceeds 64 levels", (int)tools[i].name.n, tools[i].name.s); return -1; }
        }
        sb_puts(sb, "\n</tools>" IM_END);
    }
    int offset = 0;
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        const ostr content = img_tags(a, m->content, m->n_images, &offset);
        const int asst = os_eqz(m->role, "assistant");
        sb_puts(sb, IM_START);
        sb_os(sb, m->role);
        sb_putc(sb, '\n');
        if (asst) { sb_puts(sb, "<think>"); sb_os(sb, m->thinking); sb_puts(sb, "</think>"); }
        sb_os(sb, content);
        for (int c = 0; asst && c < m->n_calls; c++) {
            sb_puts(sb, "<tool_call><function=");
            sb_os(sb, m->calls[c].name);
            sb_putc(sb, '>');
            const ov *ar = m->calls[c].args;
            for (size_t k = 0; ar && k < ar->na; k++) {
                sb_puts(sb, "<parameter=");
                sb_os(sb, ar->key[k]);
                sb_putc(sb, '>');
                if (ar->a[k]->k == OV_STR) sb_os(sb, ar->a[k]->s);
                else if (py_any(sb, ar->a[k])) { ag_say(why, why_len, "render MiMo argument: JSON nesting exceeds 64 levels"); return -1; }
                sb_puts(sb, "</parameter>");
            }
            sb_puts(sb, "</function></tool_call>");
        }
        sb_puts(sb, IM_END);
    }
    sb_puts(sb, IM_START "assistant\n");
    sb_puts(sb, think->k != OT_NIL && !oa_think_bool(think) ? "<think></think>" : "<think>\n");
    return 0;
}

static void additional_keys(osb *sb, ostr go_json, const char *const *handled) {
    jarena *a = jarena_new();
    char w[64];
    const ov *v = ov_parse(a, go_json.s, go_json.n, w, sizeof(w));
    for (size_t i = 0; v && v->k == OV_MAP && i < v->na; i++) {
        int skip = 0;
        for (int h = 0; handled[h]; h++) if (os_eqz(v->key[i], handled[h])) skip = 1;
        if (skip) continue;
        const ov *x = v->a[i];
        sb_puts(sb, "\n<");
        sb_os(sb, v->key[i]);
        sb_putc(sb, '>');
        if (x->k == OV_MAP || x->k == OV_LIST) {
            ov *y = ov_any(a, x, 1);
            oj_any(sb, y, 0);
        } else if (x->k == OV_NIL) sb_puts(sb, "None");
        else if (x->k == OV_BOOL) sb_puts(sb, x->b ? "True" : "False");
        else sb_os(sb, x->s);
        sb_puts(sb, "</");
        sb_os(sb, v->key[i]);
        sb_putc(sb, '>');
    }
    jarena_free(a);
}
static void def_type(osb *sb, const ostr *t, size_t n) {
    if (!n) { sb_puts(sb, "[]"); return; }
    if (n == 1) { sb_os(sb, t[0]); return; }
    oj_ptype(sb, t, n, 1);
}
static int qwen3_coder(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, osb *sb) {
    ostr system = {"", 0};
    const oa_msg **f = jarena_alloc(a, sizeof(*f) * (size_t)(n + 1));
    int nf = 0;
    for (int i = 0; i < n; i++) {
        if (!os_eqz(msgs[i].role, "system")) { f[nf++] = &msgs[i]; continue; }
        if (!system.n) system = msgs[i].content;
    }
    if (system.n || n_tools > 0) {
        sb_puts(sb, IM_START "system\n");
        if (!system.n) system = OSL("You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.");
        sb_os(sb, system);
        if (n_tools > 0) {
            sb_puts(sb, "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for (int i = 0; i < n_tools; i++) {
                const oa_tool *t = &tools[i];
                sb_puts(sb, "\n<function>\n<name>");
                sb_os(sb, t->name);
                sb_puts(sb, "</name>");
                if (t->description.n) { sb_puts(sb, "\n<description>"); sb_os(sb, t->description); sb_puts(sb, "</description>"); }
                sb_puts(sb, "\n<parameters>");
                for (size_t p = 0; t->props && p < t->props->n; p++) {
                    const oa_prop *pr = t->props->v[p];
                    sb_puts(sb, "\n<parameter>\n<name>");
                    sb_os(sb, t->props->k[p]);
                    sb_puts(sb, "</name>");
                    if (pr->n_type) { sb_puts(sb, "\n<type>"); def_type(sb, pr->type, pr->n_type); sb_puts(sb, "</type>"); }
                    if (pr->description.n) { sb_puts(sb, "\n<description>"); sb_os(sb, pr->description); sb_puts(sb, "</description>"); }
                    static const char *const ph[] = {"type", "description", NULL};
                    osb j = {0};
                    oj_prop(&j, pr, 1);
                    additional_keys(sb, sb_str(&j), ph);
                    sb_free(&j);
                    sb_puts(sb, "\n</parameter>");
                }
                static const char *const th[] = {"type", "properties", NULL};
                osb j = {0};
                oj_params(&j, t, 1);
                additional_keys(sb, sb_str(&j), th);
                sb_free(&j);
                sb_puts(sb, "\n</parameters>\n</function>");
            }
            sb_puts(sb, "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
                        "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
                        "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
                        "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
                        "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call "
                        "in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal "
                        "with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        }
        sb_puts(sb, IM_END "\n");
    }
    for (int i = 0; i < nf; i++) {
        const oa_msg *m = f[i];
        const int last = i == nf - 1, prefill = last && os_eqz(m->role, "assistant");
        if (os_eqz(m->role, "assistant")) {
            sb_puts(sb, IM_START "assistant\n");
            if (m->n_calls > 0) {
                if (m->content.n) { sb_os(sb, m->content); sb_putc(sb, '\n'); }
                for (int c = 0; c < m->n_calls; c++) {
                    sb_puts(sb, "\n<tool_call>\n<function=");
                    sb_os(sb, m->calls[c].name);
                    sb_putc(sb, '>');
                    const ov *ar = m->calls[c].args;
                    for (size_t k = 0; ar && k < ar->na; k++) {
                        sb_puts(sb, "\n<parameter=");
                        sb_os(sb, ar->key[k]);
                        sb_puts(sb, ">\n");
                        call_arg(sb, ar->a[k]);
                        sb_puts(sb, "\n</parameter>");
                    }
                    sb_puts(sb, "\n</function>\n</tool_call>");
                }
                sb_puts(sb, IM_END "\n");
            } else {
                sb_os(sb, m->content);
                if (!prefill) sb_puts(sb, IM_END "\n");
            }
        } else if (os_eqz(m->role, "tool")) {
            if (i == 0 || !os_eqz(f[i - 1]->role, "tool")) sb_puts(sb, IM_START "user");
            sb_puts(sb, "\n<tool_response>\n");
            sb_os(sb, m->content);
            sb_puts(sb, "\n</tool_response>");
            if (i == nf - 1 || !os_eqz(f[i + 1]->role, "tool")) sb_puts(sb, IM_END "\n");
        } else {
            sb_puts(sb, IM_START);
            sb_os(sb, m->role);
            sb_putc(sb, '\n');
            sb_os(sb, m->content);
            sb_puts(sb, IM_END "\n");
        }
        if (last && !prefill) sb_puts(sb, IM_START "assistant\n");
    }
    return 0;
}

static int qwen3vl(int thinking_default, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    int is_thinking = thinking_default;
    if (think->k != OT_NIL) is_thinking = oa_think_bool(think);
    if (n_tools > 0) {
        sb_puts(sb, IM_START "system\n");
        if (n > 0 && os_eqz(msgs[0].role, "system")) { sb_os(sb, msgs[0].content); sb_puts(sb, "\n\n"); }
        sb_puts(sb, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures "
                    "within <tools></tools> XML tags:\n<tools>");
        for (int i = 0; i < n_tools; i++) { sb_putc(sb, '\n'); tool_spaced(sb, &tools[i]); }
        sb_puts(sb, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> "
                    "XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>" IM_END "\n");
    } else if (n > 0 && os_eqz(msgs[0].role, "system")) {
        sb_puts(sb, IM_START "system\n");
        sb_os(sb, msgs[0].content);
        sb_puts(sb, IM_END "\n");
    }
    int multi = 1, last_query = n - 1;
    for (int i = n - 1; i >= 0; i--) {
        if (multi && os_eqz(msgs[i].role, "user")) {
            int off = 0;
            const ostr c = img_tags(a, msgs[i].content, msgs[i].n_images, &off);
            if (!(os_has_prefix(c, OSL("<tool_response>")) && os_has_suffix(c, OSL("</tool_response>")))) multi = 0, last_query = i;
        }
    }
    int offset = 0;
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        const ostr content = img_tags(a, m->content, m->n_images, &offset);
        const int last = i == n - 1, prefill = last && os_eqz(m->role, "assistant");
        if (os_eqz(m->role, "user") || (os_eqz(m->role, "system") && i != 0)) {
            sb_puts(sb, IM_START); sb_os(sb, m->role); sb_putc(sb, '\n'); sb_os(sb, content); sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "assistant")) {
            const ostr reasoning = is_thinking ? m->thinking : (ostr){"", 0};
            if (is_thinking && i > last_query) {
                if (i == n - 1 || reasoning.n) {
                    sb_puts(sb, IM_START "assistant\n<think>\n");
                    sb_os(sb, os_trim(reasoning, "\n"));
                    if (content.n) { sb_puts(sb, "\n</think>\n\n"); sb_os(sb, os_trim_left(content, "\n")); }
                } else { sb_puts(sb, IM_START "assistant\n"); sb_os(sb, content); }
            } else { sb_puts(sb, IM_START "assistant\n"); sb_os(sb, content); }
            for (int c = 0; c < m->n_calls; c++) {
                if (c > 0 || content.n) sb_putc(sb, '\n');
                sb_puts(sb, "<tool_call>\n{\"name\": \"");
                sb_os(sb, m->calls[c].name);
                sb_puts(sb, "\", \"arguments\": ");
                args_spaced(sb, m->calls[c].args);
                sb_puts(sb, "}\n</tool_call>");
            }
            if (!prefill) sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "tool")) {
            if (i == 0 || !os_eqz(msgs[i - 1].role, "tool")) sb_puts(sb, IM_START "user");
            sb_puts(sb, "\n<tool_response>\n");
            sb_os(sb, content);
            sb_puts(sb, "\n</tool_response>");
            if (i == n - 1 || !os_eqz(msgs[i + 1].role, "tool")) sb_puts(sb, IM_END "\n");
        }
        if (last && !prefill) {
            sb_puts(sb, IM_START "assistant\n");
            if (is_thinking) sb_puts(sb, "<think>\n");
        }
    }
    return 0;
}

#define G4Q "<|\"|>"
enum { GD_NIL, GD_STR, GD_BOOL, GD_F64, GD_INT, GD_NUM, GD_MAP, GD_JMAP, GD_ANYS, GD_STRS, GD_PROPS, GD_PROP };
typedef struct gd gd;
struct gd {
    int t;
    ostr s;
    int b;
    double f;
    long long i;
    const ov *o;
    const oa_props *props;
    const oa_prop *prop;
    const ostr *strs;
    size_t ns;
    ostr *k;
    gd **v;
    size_t n, cap;
};
static gd *gd_new(jarena *a, int t) { gd *g = jarena_alloc(a, sizeof(*g)); memset(g, 0, sizeof(*g)); g->t = t; return g; }
static gd *gd_str(jarena *a, ostr s) { gd *g = gd_new(a, GD_STR); g->s = s; return g; }
static gd *gd_of(jarena *a, const ov *o) {
    if (!o) return gd_new(a, GD_NIL);
    gd *g;
    switch (o->k) {
        case OV_STR: return gd_str(a, o->s);
        case OV_BOOL: g = gd_new(a, GD_BOOL); g->b = o->b; return g;
        case OV_F64: g = gd_new(a, GD_F64); g->f = o->f; return g;
        case OV_INT: g = gd_new(a, GD_INT); g->i = o->i; return g;
        case OV_NUM: g = gd_new(a, GD_NUM); g->s = o->s; g->f = o->f; return g;
        case OV_LIST: g = gd_new(a, GD_ANYS); g->o = o; return g;
        case OV_MAP: g = gd_new(a, GD_JMAP); g->o = o; return g;
        default: return gd_new(a, GD_NIL);
    }
}
static void gd_set(jarena *a, gd *m, const char *key, gd *v) {
    if (m->n == m->cap) {
        m->cap = m->cap ? m->cap * 2 : 8;
        ostr *nk = jarena_alloc(a, sizeof(*nk) * m->cap);
        gd **nv = jarena_alloc(a, sizeof(*nv) * m->cap);
        if (m->n) { memcpy(nk, m->k, sizeof(*nk) * m->n); memcpy(nv, m->v, sizeof(*nv) * m->n); }
        m->k = nk, m->v = nv;
    }
    m->k[m->n] = os_dup(a, os_z(key));
    m->v[m->n++] = v;
}
static void gd_setk(jarena *a, gd *m, ostr key, gd *v) {
    for (size_t i = 0; i < m->n; i++) if (os_eq(m->k[i], key)) { m->v[i] = v; return; }
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%.*s", (int)key.n, key.s);
    gd_set(a, m, tmp, v);
    m->k[m->n - 1] = key;
}
static gd *gd_get(jarena *a, const gd *m, const char *key) {
    if (m->t == GD_MAP) { for (size_t i = 0; i < m->n; i++) if (os_eqz(m->k[i], key)) return m->v[i]; return NULL; }
    if (m->t == GD_JMAP) { const ov *x = ov_get(m->o, os_z(key)); return x ? gd_of(a, x) : NULL; }
    return NULL;
}
static int key_less(const void *x, const void *y) {
    const ostr *a = x, *b = y;
    const size_t n = a->n < b->n ? a->n : b->n;
    const int r = n ? memcmp(a->s, b->s, n) : 0;
    return r ? r : (a->n < b->n ? -1 : a->n > b->n);
}
static ostr *gd_keys(jarena *a, const gd *m, size_t *n) {
    *n = 0;
    const size_t cnt = m->t == GD_MAP ? m->n : m->t == GD_JMAP ? m->o->na : 0;
    ostr *k = jarena_alloc(a, sizeof(*k) * (cnt + 1));
    for (size_t i = 0; i < cnt; i++) {
        const ostr x = m->t == GD_MAP ? m->k[i] : m->o->key[i];
        int dup = 0;
        for (size_t j = 0; j < *n; j++) if (os_eq(k[j], x)) dup = 1;
        if (!dup) k[(*n)++] = x;
    }
    qsort(k, *n, sizeof(*k), key_less);
    return k;
}
static int gd_isnil(const gd *g) { return !g || g->t == GD_NIL; }
static gd *g4_typed_props(jarena *a, const oa_props *p);
static int simple_any_of(jarena *a, const oa_prop *p, ostr **out, size_t *n) {
    *n = 0;
    if (!p->n_any_of) return 0;
    size_t total = 0;
    for (size_t i = 0; i < p->n_any_of; i++) total += p->any_of[i]->n_type;
    ostr *o = jarena_alloc(a, sizeof(*o) * (total + 1));
    for (size_t i = 0; i < p->n_any_of; i++) {
        const oa_prop *b = p->any_of[i];
        const int bare = !b->n_any_of && b->n_type && (!b->items || b->items->k == OV_NIL) && !b->description.n && !(b->enum_ && b->enum_->na) && !b->props && !b->n_required;
        if (!bare) return 0;
        for (size_t t = 0; t < b->n_type; t++) {
            int seen = 0;
            for (size_t q = 0; q < *n; q++) if (os_eq(o[q], b->type[t])) seen = 1;
            if (!seen) o[(*n)++] = b->type[t];
        }
    }
    *out = o;
    return *n > 0;
}
static gd *types_gd(jarena *a, ostr *t, size_t n, int top) {
    if (top) {
        if (n == 1) return gd_str(a, t[0]);
        osb b = {0};
        sb_putc(&b, '[');
        for (size_t i = 0; i < n; i++) { if (i) sb_puts(&b, ", "); sb_putc(&b, '\''); sb_os(&b, os_upper(a, t[i])); sb_putc(&b, '\''); }
        sb_putc(&b, ']');
        gd *g = gd_str(a, sb_take(a, &b));
        sb_free(&b);
        return g;
    }
    if (n == 1) return gd_str(a, t[0]);
    gd *g = gd_new(a, GD_STRS);
    g->strs = t, g->ns = n;
    return g;
}
static gd *g4_schema(jarena *a, const oa_prop *p, int top) {
    gd *m = gd_new(a, GD_MAP);
    ostr *ut;
    size_t un;
    if (p->n_type) gd_set(a, m, "type", types_gd(a, (ostr *)p->type, p->n_type, top));
    else if (simple_any_of(a, p, &ut, &un)) gd_set(a, m, "type", types_gd(a, ut, un, top));
    if (p->description.n) gd_set(a, m, "description", gd_str(a, p->description));
    if (p->enum_ && p->enum_->na) gd_set(a, m, "enum", gd_of(a, p->enum_));
    if (p->items && p->items->k != OV_NIL) gd_set(a, m, "items", gd_of(a, p->items));
    if (p->props) {
        if (top) gd_set(a, m, "properties", g4_typed_props(a, p->props));
        else { gd *g = gd_new(a, GD_PROPS); g->props = p->props; gd_set(a, m, "properties", g); }
    }
    if (p->n_required) { gd *g = gd_new(a, GD_STRS); g->strs = p->required; g->ns = p->n_required; gd_set(a, m, "required", g); }
    const ov *nl = p->extra ? ov_get(p->extra, OSL("nullable")) : NULL;
    if (nl) gd_set(a, m, "nullable", gd_of(a, nl));
    return m;
}
static gd *g4_typed_props(jarena *a, const oa_props *p) {
    gd *m = gd_new(a, GD_MAP);
    for (size_t i = 0; i < p->n; i++) gd_setk(a, m, p->k[i], g4_schema(a, p->v[i], 1));
    return m;
}
static gd *as_schema_map(jarena *a, const gd *v) {
    if (!v) return NULL;
    if (v->t == GD_MAP || v->t == GD_JMAP) return (gd *)v;
    if (v->t == GD_PROPS) {
        if (!v->props) return NULL;
        gd *m = gd_new(a, GD_MAP);
        for (size_t i = 0; i < v->props->n; i++) gd_setk(a, m, v->props->k[i], g4_schema(a, v->props->v[i], 0));
        return m;
    }
    if (v->t == GD_PROP) return g4_schema(a, v->prop, 0);
    return NULL;
}
static size_t gd_len(jarena *a, const gd *m) { size_t n; gd_keys(a, m, &n); return n; }
static ostr *type_names(jarena *a, const gd *v, size_t *n) {
    *n = 0;
    if (!v) return NULL;
    if (v->t == GD_STR) { ostr *o = jarena_alloc(a, sizeof(*o)); o[0] = os_upper(a, v->s); *n = 1; return o; }
    if (v->t == GD_STRS) { ostr *o = jarena_alloc(a, sizeof(*o) * (v->ns + 1)); for (size_t i = 0; i < v->ns; i++) o[(*n)++] = os_upper(a, v->strs[i]); return o; }
    if (v->t == GD_ANYS) {
        ostr *o = jarena_alloc(a, sizeof(*o) * (v->o->na + 1));
        for (size_t i = 0; i < v->o->na; i++) if (v->o->a[i]->k == OV_STR) o[(*n)++] = os_upper(a, v->o->a[i]->s);
        return o;
    }
    return NULL;
}
static ostr *string_slice(jarena *a, const gd *v, size_t *n) {
    *n = 0;
    if (!v) return NULL;
    if (v->t == GD_STRS) { *n = v->ns; return (ostr *)v->strs; }
    if (v->t == GD_ANYS) {
        ostr *o = jarena_alloc(a, sizeof(*o) * (v->o->na + 1));
        for (size_t i = 0; i < v->o->na; i++) if (v->o->a[i]->k == OV_STR) o[(*n)++] = v->o->a[i]->s;
        return o;
    }
    return NULL;
}
static gd **any_slice(jarena *a, const gd *v, size_t *n) {
    *n = 0;
    if (!v) return NULL;
    if (v->t == GD_ANYS) { gd **o = jarena_alloc(a, sizeof(*o) * (v->o->na + 1)); for (size_t i = 0; i < v->o->na; i++) o[(*n)++] = gd_of(a, v->o->a[i]); return o; }
    if (v->t == GD_STRS) { gd **o = jarena_alloc(a, sizeof(*o) * (v->ns + 1)); for (size_t i = 0; i < v->ns; i++) o[(*n)++] = gd_str(a, v->strs[i]); return o; }
    return NULL;
}
static void gd_v(osb *b, const gd *g) {
    if (!g || g->t == GD_NIL) { sb_puts(b, "<nil>"); return; }
    switch (g->t) {
        case GD_STR: sb_os(b, g->s); return;
        case GD_BOOL: sb_puts(b, g->b ? "true" : "false"); return;
        case GD_F64: og_float(b, g->f); return;
        case GD_INT: sb_putf(b, "%lld", g->i); return;
        case GD_NUM: sb_os(b, g->s); return;
        case GD_JMAP: case GD_ANYS: og_any(b, g->o); return;
        case GD_STRS: sb_putc(b, '['); for (size_t i = 0; i < g->ns; i++) { if (i) sb_putc(b, ' '); sb_os(b, g->strs[i]); } sb_putc(b, ']'); return;
        default: sb_puts(b, "<?>"); return;
    }
}
static int int_like(double v, long long *out) {
    const long long iv = v >= -9223372036854775808.0 && v < 9223372036854775808.0 ? (long long)v : (long long)0x8000000000000000ULL;
    *out = iv;
    return (double)iv == v;
}
static void g4_schema_value(jarena *a, osb *b, const gd *v);
static void g4_schema_map_value(jarena *a, osb *b, const gd *m) {
    size_t n;
    ostr *k = gd_keys(a, m, &n);
    sb_putc(b, '{');
    for (size_t i = 0; i < n; i++) {
        if (i) sb_putc(b, ',');
        sb_puts(b, G4Q); sb_os(b, k[i]); sb_puts(b, G4Q ":");
        char key[512];
        snprintf(key, sizeof(key), "%.*s", (int)k[i].n, k[i].s);
        g4_schema_value(a, b, gd_get(a, m, key));
    }
    sb_putc(b, '}');
}
static void g4_schema_value(jarena *a, osb *b, const gd *v) {
    long long iv;
    if (gd_isnil(v)) { sb_puts(b, "null"); return; }
    switch (v->t) {
        case GD_STR: sb_puts(b, G4Q); sb_os(b, v->s); sb_puts(b, G4Q); return;
        case GD_BOOL: sb_puts(b, v->b ? "true" : "false"); return;
        case GD_F64: if (int_like(v->f, &iv)) sb_putf(b, "%lld", iv); else og_float(b, v->f); return;
        case GD_INT: sb_putf(b, "%lld", v->i); return;
        case GD_MAP: case GD_JMAP: g4_schema_map_value(a, b, v); return;
        case GD_ANYS: case GD_STRS: {
            size_t n;
            gd **it = any_slice(a, v, &n);
            sb_putc(b, '[');
            for (size_t i = 0; i < n; i++) { if (i) sb_putc(b, ','); g4_schema_value(a, b, it[i]); }
            sb_putc(b, ']');
            return;
        }
        default: gd_v(b, v); return;
    }
}
static void g4_arg_value(osb *b, const ov *v) {
    long long iv;
    if (!v || v->k == OV_NIL) { sb_puts(b, "null"); return; }
    switch (v->k) {
        case OV_STR: sb_puts(b, G4Q); sb_os(b, v->s); sb_puts(b, G4Q); return;
        case OV_BOOL: sb_puts(b, v->b ? "true" : "false"); return;
        case OV_F64: if (int_like(v->f, &iv)) sb_putf(b, "%lld", iv); else og_float(b, v->f); return;
        case OV_INT: sb_putf(b, "%lld", v->i); return;
        case OV_MAP: {
            jarena *a = jarena_new();
            gd m = {0};
            m.t = GD_JMAP, m.o = v;
            size_t n;
            ostr *k = gd_keys(a, &m, &n);
            sb_putc(b, '{');
            for (size_t i = 0; i < n; i++) { if (i) sb_putc(b, ','); sb_os(b, k[i]); sb_putc(b, ':'); g4_arg_value(b, ov_get(v, k[i])); }
            sb_putc(b, '}');
            jarena_free(a);
            return;
        }
        case OV_LIST:
            sb_putc(b, '[');
            for (size_t i = 0; i < v->na; i++) { if (i) sb_putc(b, ','); g4_arg_value(b, v->a[i]); }
            sb_putc(b, ']');
            return;
        default: og_any(b, v); return;
    }
}
static int std_key(ostr k) { return os_eqz(k, "description") || os_eqz(k, "type") || os_eqz(k, "properties") || os_eqz(k, "required") || os_eqz(k, "nullable"); }
static void g4_quoted_list(osb *b, const ostr *l, size_t n) {
    for (size_t i = 0; i < n; i++) { if (i) sb_putc(b, ','); sb_puts(b, G4Q); sb_os(b, l[i]); sb_puts(b, G4Q); }
}
static void g4_props(jarena *a, osb *b, const gd *props);
static void g4_items_spec(jarena *a, osb *b, const gd *items) {
    size_t n;
    ostr *k = gd_keys(a, items, &n);
    int first = 1;
    for (size_t i = 0; i < n; i++) {
        char key[512];
        snprintf(key, sizeof(key), "%.*s", (int)k[i].n, k[i].s);
        const gd *v = gd_get(a, items, key);
        if (gd_isnil(v)) continue;
        if (!first) sb_putc(b, ',');
        first = 0;
        if (os_eqz(k[i], "properties")) {
            sb_puts(b, "properties:{");
            const gd *pm = as_schema_map(a, v);
            if (pm) g4_props(a, b, pm);
            sb_putc(b, '}');
        } else if (os_eqz(k[i], "required")) {
            size_t rn;
            const ostr *r = string_slice(a, v, &rn);
            sb_puts(b, "required:[");
            g4_quoted_list(b, r, rn);
            sb_putc(b, ']');
        } else if (os_eqz(k[i], "type")) {
            size_t tn;
            const ostr *t = type_names(a, v, &tn);
            if (tn == 1) { sb_puts(b, "type:" G4Q); sb_os(b, t[0]); sb_puts(b, G4Q); }
            else if (tn > 1) { sb_puts(b, "type:["); g4_quoted_list(b, t, tn); sb_putc(b, ']'); }
        } else {
            sb_os(b, k[i]);
            sb_putc(b, ':');
            g4_schema_value(a, b, v);
        }
    }
}
static void g4_props(jarena *a, osb *b, const gd *props) {
    size_t n;
    ostr *k = gd_keys(a, props, &n);
    int first = 1;
    for (size_t i = 0; i < n; i++) {
        if (std_key(k[i])) continue;
        char key[512];
        snprintf(key, sizeof(key), "%.*s", (int)k[i].n, k[i].s);
        const gd *prop = as_schema_map(a, gd_get(a, props, key));
        if (!prop) continue;
        if (!first) sb_putc(b, ',');
        first = 0;
        sb_os(b, k[i]);
        sb_puts(b, ":{");
        int comma = 0;
#define COMMA() do { if (comma) sb_putc(b, ','); else comma = 1; } while (0)
        const gd *d = gd_get(a, prop, "description");
        if (d && d->t == GD_STR && d->s.n) { sb_puts(b, "description:" G4Q); sb_os(b, d->s); sb_puts(b, G4Q); comma = 1; }
        size_t tn;
        const ostr *tns = type_names(a, gd_get(a, prop, "type"), &tn);
        const ostr tname = tn ? tns[0] : (ostr){"", 0};
        if (os_eqz(tname, "STRING")) {
            size_t en;
            gd **ev = any_slice(a, gd_get(a, prop, "enum"), &en);
            if (en) {
                COMMA();
                sb_puts(b, "enum:[");
                for (size_t e = 0; e < en; e++) { if (e) sb_putc(b, ','); sb_puts(b, G4Q); gd_v(b, ev[e]); sb_puts(b, G4Q); }
                sb_putc(b, ']');
            }
        } else if (os_eqz(tname, "ARRAY")) {
            const gd *it = as_schema_map(a, gd_get(a, prop, "items"));
            if (it && gd_len(a, it) > 0) { COMMA(); sb_puts(b, "items:{"); g4_items_spec(a, b, it); sb_putc(b, '}'); }
        }
        const gd *nl = gd_get(a, prop, "nullable");
        if (nl && nl->t == GD_BOOL && nl->b) { COMMA(); sb_puts(b, "nullable:true"); }
        if (os_eqz(tname, "OBJECT")) {
            const gd *np = as_schema_map(a, gd_get(a, prop, "properties"));
            COMMA();
            sb_puts(b, "properties:{");
            g4_props(a, b, np ? np : prop);
            sb_putc(b, '}');
            size_t rn;
            const ostr *r = string_slice(a, gd_get(a, prop, "required"), &rn);
            if (rn) { COMMA(); sb_puts(b, "required:["); g4_quoted_list(b, r, rn); sb_putc(b, ']'); }
        }
        if (tn) {
            if (comma) sb_putc(b, ',');
            if (tn == 1) { sb_puts(b, "type:" G4Q); sb_os(b, tns[0]); sb_puts(b, G4Q); }
            else { sb_puts(b, "type:["); g4_quoted_list(b, tns, tn); sb_putc(b, ']'); }
        }
#undef COMMA
        sb_putc(b, '}');
    }
}
static void g4_declaration(jarena *a, osb *b, const oa_tool *t) {
    sb_puts(b, "<|tool>declaration:");
    sb_os(b, t->name);
    sb_puts(b, "{description:" G4Q);
    sb_os(b, t->description);
    sb_puts(b, G4Q);
    if (t->props || t->ptype.n) {
        sb_puts(b, ",parameters:{");
        int comma = 0;
        if (t->props && t->props->n > 0) { sb_puts(b, "properties:{"); g4_props(a, b, g4_typed_props(a, t->props)); sb_putc(b, '}'); comma = 1; }
        if (t->n_required) { if (comma) sb_putc(b, ','); sb_puts(b, "required:["); g4_quoted_list(b, t->required, t->n_required); sb_putc(b, ']'); comma = 1; }
        if (t->ptype.n) { if (comma) sb_putc(b, ','); sb_puts(b, "type:" G4Q); sb_os(b, os_upper(a, t->ptype)); sb_puts(b, G4Q); }
        sb_putc(b, '}');
    }
    sb_puts(b, "}<tool|>");
}
static ostr strip_thinking(jarena *a, ostr text) {
    osb r = {0};
    sb_put(&r, "", 0);
    for (;;) {
        const long st = os_index(text, OSL("<|channel>"));
        if (st < 0) { sb_os(&r, text); break; }
        sb_os(&r, os_to(text, (size_t)st));
        const long end = os_index(os_from(text, (size_t)st), OSL("<channel|>"));
        if (end < 0) break;
        text = os_from(text, (size_t)st + (size_t)end + 10);
    }
    const ostr out = os_trim_space(sb_take(a, &r));
    sb_free(&r);
    return out;
}
typedef struct { int img_tags, empty_block, content_first; } g4_cfg;
static int g4_content(jarena *a, osb *b, const g4_cfg *cf, const oa_msg *m, ostr role, int *offset) {
    ostr c = m->content;
    if (os_eqz(role, "model")) {
        if (!c.n && !m->n_images) return 0;
        c = strip_thinking(a, c);
    } else c = os_trim_space(c);
    ostr shown = c;
    if (m->n_images && cf->img_tags) shown = img_tags(a, c, m->n_images, offset);
    sb_os(b, shown);
    return os_trim_space(c).n || m->n_images;
}
static int gemma4(const g4_cfg *cf, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    int offset = 0;
    sb_puts(sb, "<bos>");
    const int has_sys = n > 0 && (os_eqz(msgs[0].role, "system") || os_eqz(msgs[0].role, "developer"));
    const ostr system = has_sys ? msgs[0].content : (ostr){"", 0};
    const oa_msg *loop = has_sys ? msgs + 1 : msgs;
    const int nl = has_sys ? n - 1 : n;
    const int has_think = oa_think_bool(think);
    if (has_sys || n_tools > 0 || has_think) {
        sb_puts(sb, "<|turn>system\n");
        if (has_think) sb_puts(sb, "<|think|>\n");
        if (system.n) sb_os(sb, os_trim_space(system));
        for (int i = 0; i < n_tools; i++) g4_declaration(a, sb, &tools[i]);
        sb_puts(sb, "<turn|>\n");
    }
    int last_user = -1;
    for (int i = 0; i < nl; i++) if (os_eqz(loop[i].role, "user")) last_user = i;
    const char *prev_type = "";
    ostr prev_role = {"", 0};
    for (int i = 0; i < nl; i++) {
        const oa_msg *m = &loop[i];
        if (os_eqz(m->role, "tool")) continue;
        prev_type = "";
        const ostr role = os_eqz(m->role, "assistant") ? OSL("model") : m->role;
        const int cont = os_eqz(role, "model") && os_eqz(prev_role, "assistant");
        if (!cont) { sb_puts(sb, "<|turn>"); sb_os(sb, role); sb_putc(sb, '\n'); }
        if (os_eqz(m->role, "assistant") && m->thinking.n && i > last_user) { sb_puts(sb, "<|channel>thought\n"); sb_os(sb, m->thinking); sb_puts(sb, "\n<channel|>"); }
        const int first = cf->content_first && os_eqz(role, "model") && m->n_calls > 0;
        int had = 0;
        if (first) had = g4_content(a, sb, cf, m, role, &offset);
        if (m->n_calls > 0) {
            for (int c = 0; c < m->n_calls; c++) {
                sb_puts(sb, "<|tool_call>call:");
                sb_os(sb, m->calls[c].name);
                sb_putc(sb, '{');
                const ov *ar = m->calls[c].args;
                if (ar) {
                    gd g = {0};
                    g.t = GD_JMAP, g.o = ar;
                    size_t kn;
                    ostr *k = gd_keys(a, &g, &kn);
                    for (size_t q = 0; q < kn; q++) { if (q) sb_putc(sb, ','); sb_os(sb, k[q]); sb_putc(sb, ':'); g4_arg_value(sb, ov_get(ar, k[q])); }
                }
                sb_puts(sb, "}<tool_call|>");
            }
            prev_type = "tool_call";
        }
        int emitted = 0;
        if (m->n_calls > 0) {
            for (int k = i + 1; k < nl && os_eqz(loop[k].role, "tool"); k++) {
                ostr resp = loop[k].content;
                if (loop[k].n_images && cf->img_tags) resp = img_tags(a, resp, loop[k].n_images, &offset);
                ostr name = loop[k].tool_name.n ? loop[k].tool_name : OSL("unknown");
                if (loop[k].tool_call_id.n)
                    for (int c = 0; c < m->n_calls; c++) if (os_eq(m->calls[c].id, loop[k].tool_call_id)) { name = m->calls[c].name; break; }
                sb_puts(sb, "<|tool_response>response:");
                sb_os(sb, name);
                sb_puts(sb, "{value:" G4Q);
                sb_os(sb, resp);
                sb_puts(sb, G4Q "}<tool_response|>");
                emitted = 1;
                prev_type = "tool_response";
            }
        }
        if (!first) had = g4_content(a, sb, cf, m, role, &offset);
        ostr next = {"", 0};
        for (int k = i + 1; k < nl; k++) if (!os_eqz(loop[k].role, "tool")) { next = loop[k].role; break; }
        const int into_next = os_eqz(role, "model") && os_eqz(next, "assistant") && (m->n_calls == 0 || emitted);
        if (!strcmp(prev_type, "tool_call") && !emitted) sb_puts(sb, "<|tool_response>");
        else if (!into_next && !(emitted && !had && !next.n)) sb_puts(sb, "<turn|>\n");
        prev_role = m->role;
    }
    if (strcmp(prev_type, "tool_response") && strcmp(prev_type, "tool_call")) {
        sb_puts(sb, "<|turn>model\n");
        if (cf->empty_block && !has_think) sb_puts(sb, "<|channel>thought\n<channel|>");
    } else if (!strcmp(prev_type, "tool_response") && has_think) sb_puts(sb, "<|channel>thought\n");
    return 0;
}

static void lfm2_spaced(osb *out, ostr j) {
    int in = 0, esc = 0;
    for (size_t i = 0; i < j.n; i++) {
        const char c = j.s[i];
        sb_putc(out, c);
        if (in) {
            if (esc) { esc = 0; continue; }
            if (c == '\\') { esc = 1; continue; }
            if (c == '"') in = 0;
            continue;
        }
        if (c == '"') { in = 1; continue; }
        if ((c == ':' || c == ',') && i + 1 < j.n) {
            const char nx = j.s[i + 1];
            if (nx != ' ' && nx != '\n' && nx != '\r' && nx != '\t') sb_putc(out, ' ');
        }
    }
}
static void lfm2_json_any(osb *out, const ov *v) { osb j = {0}; oj_any(&j, v, 0); lfm2_spaced(out, sb_str(&j)); sb_free(&j); }
static int lfm2(int thinking, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    sb_puts(sb, "<|startoftext|>");
    osb sys = {0};
    sb_put(&sys, "", 0);
    int start = 0;
    if (n > 0 && os_eqz(msgs[0].role, "system")) { sb_os(&sys, msgs[0].content); start = 1; }
    if (n_tools > 0) {
        if (sys.n) sb_putc(&sys, '\n');
        sb_puts(&sys, "List of tools: <|tool_list_start|>[");
        for (int i = 0; i < n_tools; i++) {
            osb j = {0};
            if (!tools[i].name.n) oj_tool(&j, &tools[i], 0);
            else oj_function(&j, &tools[i], 0);
            lfm2_spaced(&sys, sb_str(&j));
            sb_free(&j);
            if (i < n_tools - 1) sb_puts(&sys, ", ");
        }
        sb_puts(&sys, "]<|tool_list_end|>");
    }
    if (sys.n) { sb_puts(sb, IM_START "system\n"); sb_os(sb, sb_str(&sys)); sb_puts(sb, IM_END "\n"); }
    sb_free(&sys);
    const int keep_past = thinking && oa_think_bool(think);
    int last_asst = -1;
    for (int i = n - 1; i >= start; i--) if (os_eqz(msgs[i].role, "assistant")) { last_asst = i; break; }
    int offset = 0;
    for (int i = 0; i < start; i++) offset += msgs[i].n_images;
    for (int i = start; i < n; i++) {
        const oa_msg *m = &msgs[i];
        const int last = i == n - 1, prefill = last && os_eqz(m->role, "assistant");
        sb_puts(sb, IM_START);
        sb_os(sb, m->role);
        sb_putc(sb, '\n');
        ostr content = m->content;
        if (m->n_images) { int off = offset; content = img_tags(a, content, m->n_images, &off); }
        offset += m->n_images;
        osb c = {0};
        sb_os(&c, content);
        if (os_eqz(m->role, "assistant") && m->n_calls > 0 && !os_contains(sb_str(&c), OSL("<|tool_call_start|>"))) {
            osb t = {0};
            sb_puts(&t, "<|tool_call_start|>[");
            for (int k = 0; k < m->n_calls; k++) {
                if (k) sb_putc(&t, ',');
                sb_os(&t, m->calls[k].name);
                sb_putc(&t, '(');
                const ov *ar = m->calls[k].args;
                if (ar) {
                    const ostr **ks = malloc(sizeof(*ks) * (ar->na + 1));
                    size_t nk = 0;
                    for (size_t q = 0; q < ar->na; q++) ks[nk++] = &ar->key[q];
                    for (size_t x = 1; x < nk; x++)
                        for (size_t y = x; y > 0; y--) {
                            const ostr *p1 = ks[y - 1], *p2 = ks[y];
                            const size_t mn = p1->n < p2->n ? p1->n : p2->n;
                            const int cmp = mn ? memcmp(p1->s, p2->s, mn) : 0;
                            if (cmp > 0 || (!cmp && p1->n > p2->n)) { ks[y - 1] = p2, ks[y] = p1; } else break;
                        }
                    for (size_t q = 0; q < nk; q++) {
                        if (q) sb_putc(&t, ',');
                        sb_os(&t, *ks[q]);
                        sb_putc(&t, '=');
                        lfm2_json_any(&t, ov_get(ar, *ks[q]));
                    }
                    free(ks);
                }
                sb_putc(&t, ')');
            }
            sb_puts(&t, "]<|tool_call_end|>");
            if (os_trim_space(sb_str(&c)).n) sb_putc(&t, '\n');
            sb_os(&t, sb_str(&c));
            sb_free(&c);
            c = t;
        }
        if (thinking && os_eqz(m->role, "assistant") && m->thinking.n && !os_contains(sb_str(&c), OSL("</think>"))) {
            osb t = {0};
            sb_puts(&t, "<think>"); sb_os(&t, m->thinking); sb_puts(&t, "</think>"); sb_os(&t, sb_str(&c));
            sb_free(&c);
            c = t;
        }
        if (os_eqz(m->role, "assistant") && !keep_past && i != last_asst) {
            const long idx = os_last_index(sb_str(&c), OSL("</think>"));
            if (idx >= 0) {
                const ostr rest = os_dup(a, os_trim_space(os_from(sb_str(&c), (size_t)idx + 8)));
                sb_reset(&c);
                sb_os(&c, rest);
            }
        }
        if (os_eqz(m->role, "tool") && !os_contains(sb_str(&c), OSL("<|tool_response_start|>"))) {
            osb t = {0};
            sb_puts(&t, "<|tool_response_start|>"); sb_os(&t, sb_str(&c)); sb_puts(&t, "<|tool_response_end|>");
            sb_free(&c);
            c = t;
        }
        sb_os(sb, sb_str(&c));
        sb_free(&c);
        if (!prefill) sb_puts(sb, IM_END "\n");
    }
    if (!(n > 0 && os_eqz(msgs[n - 1].role, "assistant"))) sb_puts(sb, IM_START "assistant\n");
    return 0;
}

#define LFM3_IMAGE "<|vision_start|><|image|><|vision_end|>"
static int lfm3_place(jarena *a, ostr *parts, int *np, ostr marker, ostr ph) {
    for (int i = 0; i < *np; i += 2) {
        const long at = os_index(parts[i], marker);
        if (at < 0) continue;
        const ostr before = os_to(parts[i], (size_t)at), after = os_from(parts[i], (size_t)at + marker.n);
        memmove(parts + i + 3, parts + i + 1, sizeof(ostr) * (size_t)(*np - i - 1));
        parts[i] = before, parts[i + 1] = ph, parts[i + 2] = after, *np += 2;
        (void)a;
        return 1;
    }
    return 0;
}
static ostr lfm3_content(jarena *a, const oa_msg *m, int first, const char *sep) {
    if (os_contains(m->content, OSL("[img-"))) return m->content;
    ostr *parts = malloc(sizeof(ostr) * (size_t)(1 + 2 * m->n_images)), *lead = malloc(sizeof(ostr) * (size_t)(1 + 3 * m->n_images));
    int np = 1, nl = 0;
    parts[0] = m->content;
    for (int i = 0; i < m->n_images; i++) {
        char tag[32];
        const int k = snprintf(tag, sizeof(tag), "[img-%d]", first + i);
        osb t = {0};
        sb_put(&t, tag, (size_t)k);
        const ostr ph = sb_take(a, &t);
        sb_free(&t);
        if (!lfm3_place(a, parts, &np, OSL("[img]"), ph) && !lfm3_place(a, parts, &np, OSL(LFM3_IMAGE), ph)) lead[nl++] = ph;
    }
    for (int i = 0; i < np; i++)
        if (i % 2 == 1 || parts[i].n) lead[nl++] = parts[i];
    osb o = {0};
    sb_put(&o, "", 0);
    for (int i = 0; i < nl; i++) {
        if (i) sb_puts(&o, sep);
        sb_os(&o, lead[i]);
    }
    const ostr out = sb_take(a, &o);
    sb_free(&o), free(parts), free(lead);
    return out;
}
static void lfm3_value(osb *b, const ov *v) {
    if (!v || v->k == OV_NIL) sb_puts(b, "null");
    else if (v->k == OV_STR) sb_os(b, v->s);
    else if (v->k == OV_BOOL) sb_puts(b, v->b ? "true" : "false");
    else lfm2_json_any(b, v);
}
static int lfm3(int no_thinking, int audio, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    sb_puts(sb, "<|startoftext|>");
    int first = 0;
    osb sys = {0};
    sb_put(&sys, "", 0);
    if (n > 0 && os_eqz(msgs[0].role, "system")) { sb_os(&sys, lfm3_content(a, &msgs[0], 0, "")); first = 1; }
    if (n_tools > 0) {
        if (sys.n) sb_puts(&sys, "\n\n");
        sb_puts(&sys, "<tools>\n");
        for (int i = 0; i < n_tools; i++) {
            osb j = {0};
            oj_function(&j, &tools[i], 0);
            if (i) sb_putc(&sys, '\n');
            lfm2_spaced(&sys, sb_str(&j));
            sb_free(&j);
        }
        sb_puts(&sys, "\n</tools>");
    }
    if (sys.n) { sb_puts(sb, IM_START "system\n"); sb_os(sb, sb_str(&sys)); sb_puts(sb, IM_END "\n"); }
    sb_free(&sys);
    int last_user = -1, offset = 0;
    for (int i = first; i < n; i++) if (os_eqz(msgs[i].role, "user")) last_user = i;
    for (int i = 0; i < first; i++) offset += msgs[i].n_images;
    const int prefill = n > first && os_eqz(msgs[n - 1].role, "assistant") && msgs[n - 1].content.n;
    ostr *pending = malloc(sizeof(ostr) * (size_t)(n + 1));
    int npend = 0;
    for (int i = first; i < n; i++) {
        const oa_msg *m = &msgs[i];
        const int is_tool = os_eqz(m->role, "tool");
        ostr content = lfm3_content(a, m, offset, is_tool ? "\n" : "");
        offset += m->n_images;
        if (!audio && is_tool && m->tool_call_id.n && i + 1 < n && os_eqz(msgs[i + 1].role, "tool") && os_eq(msgs[i + 1].tool_call_id, m->tool_call_id)) {
            if (content.n) pending[npend++] = content;
            continue;
        }
        sb_puts(sb, IM_START);
        sb_os(sb, m->role);
        sb_putc(sb, '\n');
        if (os_eqz(m->role, "assistant")) {
            if (i > last_user) {
                if (m->thinking.n) { sb_puts(sb, "<think>"); sb_os(sb, m->thinking); sb_puts(sb, "</think>"); }
                else if (!audio && (m->n_images > 0 || !os_contains(content, OSL("</think>")))) sb_puts(sb, "<think></think>");
            } else {
                const long end = os_last_index(content, OSL("</think>"));
                if (end >= 0) content = os_trim_space(os_from(content, (size_t)end + 8));
                if (!audio) sb_puts(sb, "<think></think>");
            }
            const int continuing = prefill && i == n - 1;
            static const char tagz[] = "CONTINUE_FINAL_MESSAGE_TAG ";
            const int move = !continuing && os_has_suffix(content, OSL(tagz));
            if (move) content = os_to(content, content.n - (sizeof(tagz) - 1));
            sb_os(sb, content);
            for (int c = 0; c < m->n_calls; c++) {
                if (c) sb_puts(sb, "\n\n");
                sb_puts(sb, "<tool_call>\n<function=");
                sb_os(sb, m->calls[c].name);
                sb_puts(sb, ">\n");
                const ov *ar = m->calls[c].args;
                for (size_t k = 0; ar && k < ar->na; k++) {
                    sb_puts(sb, "<parameter=");
                    sb_os(sb, ar->key[k]);
                    sb_puts(sb, ">\n");
                    lfm3_value(sb, ar->a[k]);
                    sb_puts(sb, "\n</parameter>\n");
                }
                sb_puts(sb, "</function>\n</tool_call>");
            }
            if (move) sb_puts(sb, tagz);
            if (continuing) { free(pending); return 0; }
        } else if (is_tool) {
            if (audio && !content.n) {
            } else if (npend > 0) {
                if (content.n) pending[npend++] = content;
                sb_puts(sb, "<tool_response>\n");
                for (int k = 0; k < npend; k++) { if (k) sb_putc(sb, '\n'); sb_os(sb, pending[k]); }
                sb_puts(sb, "\n</tool_response>");
                npend = 0;
            } else if (m->n_images > 0 || !os_contains(content, OSL("<tool_response>"))) {
                sb_puts(sb, "<tool_response>\n"); sb_os(sb, content); sb_puts(sb, "\n</tool_response>");
            } else sb_os(sb, content);
        } else sb_os(sb, content);
        sb_puts(sb, IM_END "\n");
    }
    free(pending);
    sb_puts(sb, IM_START "assistant\n");
    const int set = think->k != OT_NIL;
    if (audio) {
        if (set) sb_puts(sb, oa_think_bool(think) ? "<think>" : "<think></think>");
        return 0;
    }
    sb_puts(sb, (set && oa_think_bool(think)) || (!set && !no_thinking) ? "<think>" : "<think></think>");
    return 0;
}

static void fg_value(osb *b, const ov *v) {
    long long iv;
    if (!v || v->k == OV_NIL) { sb_puts(b, "<nil>"); return; }
    switch (v->k) {
        case OV_STR: sb_puts(b, "<escape>"); sb_os(b, v->s); sb_puts(b, "<escape>"); return;
        case OV_BOOL: sb_puts(b, v->b ? "true" : "false"); return;
        case OV_F64: if (int_like(v->f, &iv)) sb_putf(b, "%lld", iv); else og_float(b, v->f); return;
        case OV_INT: sb_putf(b, "%lld", v->i); return;
        case OV_MAP: {
            jarena *a = jarena_new();
            gd m = {0};
            m.t = GD_JMAP, m.o = v;
            size_t n;
            ostr *k = gd_keys(a, &m, &n);
            sb_putc(b, '{');
            for (size_t i = 0; i < n; i++) { if (i) sb_putc(b, ','); sb_os(b, k[i]); sb_putc(b, ':'); fg_value(b, ov_get(v, k[i])); }
            sb_putc(b, '}');
            jarena_free(a);
            return;
        }
        case OV_LIST:
            sb_putc(b, '[');
            for (size_t i = 0; i < v->na; i++) { if (i) sb_putc(b, ','); fg_value(b, v->a[i]); }
            sb_putc(b, ']');
            return;
        default: og_any(b, v); return;
    }
}
static int functiongemma(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, osb *sb) {
    static const char DEF[] = "You can do function calling with the following functions:";
    sb_puts(sb, "<bos>");
    const int has_sys = n > 0 && (os_eqz(msgs[0].role, "system") || os_eqz(msgs[0].role, "developer"));
    const ostr system = has_sys ? msgs[0].content : (ostr){"", 0};
    const oa_msg *loop = has_sys ? msgs + 1 : msgs;
    const int nl = has_sys ? n - 1 : n;
    if (system.n || n_tools > 0) {
        sb_puts(sb, "<start_of_turn>developer\n");
        if (system.n) sb_os(sb, os_trim_space(system));
        if (n_tools > 0) {
            if (system.n) sb_putc(sb, '\n');
            if (!os_eqz(os_trim_space(system), DEF)) sb_puts(sb, DEF);
        }
        for (int t = 0; t < n_tools; t++) {
            const oa_tool *tl = &tools[t];
            sb_puts(sb, "<start_function_declaration>declaration:");
            sb_os(sb, tl->name);
            sb_puts(sb, "{description:<escape>");
            sb_os(sb, tl->description);
            sb_puts(sb, "<escape>");
            if (tl->props || tl->ptype.n) {
                sb_puts(sb, ",parameters:{");
                int comma = 0;
                if (tl->props && tl->props->n > 0) {
                    gd m = {0};
                    m.t = GD_MAP;
                    m.k = tl->props->k, m.n = tl->props->n;
                    size_t kn;
                    ostr *k = gd_keys(a, &m, &kn);
                    sb_puts(sb, "properties:{");
                    for (size_t q = 0; q < kn; q++) {
                        const oa_prop *pr = oa_find_prop(tl->props, k[q]);
                        if (q) sb_putc(sb, ',');
                        sb_os(sb, k[q]);
                        sb_puts(sb, ":{description:<escape>");
                        sb_os(sb, pr->description);
                        sb_puts(sb, "<escape>");
                        if (pr->n_type) { sb_puts(sb, ",type:<escape>"); sb_os(sb, os_upper(a, pr->type[0])); sb_puts(sb, "<escape>"); }
                        sb_putc(sb, '}');
                    }
                    sb_putc(sb, '}');
                    comma = 1;
                }
                if (tl->n_required) {
                    if (comma) sb_putc(sb, ',');
                    sb_puts(sb, "required:[");
                    for (size_t q = 0; q < tl->n_required; q++) { if (q) sb_putc(sb, ','); sb_puts(sb, "<escape>"); sb_os(sb, tl->required[q]); sb_puts(sb, "<escape>"); }
                    sb_putc(sb, ']');
                    comma = 1;
                }
                if (tl->ptype.n) { if (comma) sb_putc(sb, ','); sb_puts(sb, "type:<escape>"); sb_os(sb, os_upper(a, tl->ptype)); sb_puts(sb, "<escape>"); }
                sb_putc(sb, '}');
            }
            sb_puts(sb, "}<end_function_declaration>");
        }
        sb_puts(sb, "<end_of_turn>\n");
    }
    const char *prev = "";
    for (int i = 0; i < nl; i++) {
        const oa_msg *m = &loop[i];
        if (os_eqz(m->role, "assistant")) {
            if (strcmp(prev, "tool_response")) sb_puts(sb, "<start_of_turn>model\n");
            prev = "";
            if (m->content.n) sb_os(sb, os_trim_space(m->content));
            if (m->n_calls > 0) {
                for (int c = 0; c < m->n_calls; c++) {
                    sb_puts(sb, "<start_function_call>call:");
                    sb_os(sb, m->calls[c].name);
                    sb_putc(sb, '{');
                    const ov *ar = m->calls[c].args;
                    if (ar) {
                        gd g = {0};
                        g.t = GD_JMAP, g.o = ar;
                        size_t kn;
                        ostr *k = gd_keys(a, &g, &kn);
                        for (size_t q = 0; q < kn; q++) { if (q) sb_putc(sb, ','); sb_os(sb, k[q]); sb_putc(sb, ':'); fg_value(sb, ov_get(ar, k[q])); }
                    }
                    sb_puts(sb, "}<end_function_call>");
                }
                if (i + 1 < nl && os_eqz(loop[i + 1].role, "tool")) { sb_puts(sb, "<start_function_response>"); prev = "tool_call"; }
                else sb_puts(sb, "<end_of_turn>\n");
            } else sb_puts(sb, "<end_of_turn>\n");
        } else if (os_eqz(m->role, "user")) {
            if (strcmp(prev, "tool_response")) sb_puts(sb, "<start_of_turn>user\n");
            prev = "";
            sb_os(sb, os_trim_space(m->content));
            sb_puts(sb, "<end_of_turn>\n");
        } else if (os_eqz(m->role, "tool")) {
            ostr name = {"", 0};
            for (int j = i - 1; j >= 0; j--) {
                if (os_eqz(loop[j].role, "assistant") && loop[j].n_calls > 0) {
                    int idx = 0;
                    for (int k = j + 1; k < i; k++) if (os_eqz(loop[k].role, "tool")) idx++;
                    if (idx < loop[j].n_calls) name = loop[j].calls[idx].name;
                    break;
                }
            }
            if (strcmp(prev, "tool_call")) sb_puts(sb, "<start_function_response>");
            sb_puts(sb, "response:");
            sb_os(sb, name);
            sb_puts(sb, "{<escape>");
            sb_os(sb, m->content);
            sb_puts(sb, "<escape>}<end_function_response>");
            prev = "tool_response";
        } else {
            sb_puts(sb, "<start_of_turn>");
            sb_os(sb, m->role);
            sb_putc(sb, '\n');
            sb_os(sb, os_trim_space(m->content));
            sb_puts(sb, "<end_of_turn>\n");
        }
    }
    if (strcmp(prev, "tool_response")) sb_puts(sb, "<start_of_turn>model\n");
    return 0;
}

#define DS_BOS "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define DS_USER "<\xef\xbd\x9cUser\xef\xbd\x9c>"
#define DS_ASST "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>"
#define DS_EOS "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define DS_CALLS_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DS_CALLS_END "<\xef\xbd\x9ctool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>"
#define DS_CALL_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DS_CALL_END "<\xef\xbd\x9ctool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>"
#define DS_SEP "<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>"
#define DS_OUTS_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81outputs\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DS_OUTS_END "<\xef\xbd\x9ctool\xe2\x96\x81outputs\xe2\x96\x81" "end\xef\xbd\x9c>"
#define DS_OUT_BEGIN "<\xef\xbd\x9ctool\xe2\x96\x81output\xe2\x96\x81" "begin\xef\xbd\x9c>"
#define DS_OUT_END "<\xef\xbd\x9ctool\xe2\x96\x81output\xe2\x96\x81" "end\xef\xbd\x9c>"
static void go_indent(osb *out, ostr j, const char *ind) {
    int depth = 0, need = 0, in = 0, esc = 0;
    for (size_t i = 0; i < j.n; i++) {
        const char c = j.s[i];
        if (in) {
            sb_putc(out, c);
            if (esc) esc = 0;
            else if (c == '\\') esc = 1;
            else if (c == '"') in = 0;
            continue;
        }
        if (need && c != '}' && c != ']') {
            need = 0, depth++;
            sb_putc(out, '\n');
            for (int d = 0; d < depth; d++) sb_puts(out, ind);
        }
        if (c == '"') { in = 1; sb_putc(out, c); continue; }
        if (c == '{' || c == '[') { need = 1; sb_putc(out, c); continue; }
        if (c == ',') { sb_putc(out, c); sb_putc(out, '\n'); for (int d = 0; d < depth; d++) sb_puts(out, ind); continue; }
        if (c == ':') { sb_puts(out, ": "); continue; }
        if (c == '}' || c == ']') {
            if (need) need = 0;
            else { depth--; sb_putc(out, '\n'); for (int d = 0; d < depth; d++) sb_puts(out, ind); }
            sb_putc(out, c);
            continue;
        }
        sb_putc(out, c);
    }
}
static int cogito(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    (void)a;
    static const char DEF[] = "You are Cogito, an AI assistant created by Deep Cogito, which is an AI research lab based in San Francisco.";
    const int on = oa_think_bool(think);
    ostr system = {"", 0};
    const oa_msg *conv = msgs;
    int nc = n;
    if (n > 0 && os_eqz(msgs[0].role, "system")) system = msgs[0].content, conv = msgs + 1, nc = n - 1;
    osb fs = {0};
    sb_put(&fs, "", 0);
    if (on) {
        sb_puts(&fs, "Enable deep thinking subroutine.\n\n");
        sb_puts(&fs, DEF);
        if (system.n) { sb_puts(&fs, "\n\n"); sb_os(&fs, system); sb_puts(&fs, "\n\n"); }
    } else {
        sb_puts(&fs, DEF);
        if (system.n) { sb_puts(&fs, "\n\n"); sb_os(&fs, system); }
    }
    if (n_tools > 0) {
        sb_puts(&fs, "\nYou have the following functions available:\n");
        for (int t = 0; t < n_tools; t++) {
            osb j = {0};
            oj_tool(&j, &tools[t], 1);
            sb_puts(&fs, "```json\n");
            go_indent(&fs, sb_str(&j), "    ");
            sb_puts(&fs, "\n```\n");
            sb_free(&j);
        }
    }
    sb_puts(sb, DS_BOS);
    sb_os(sb, sb_str(&fs));
    sb_free(&fs);
    int open = 0, last_user = 0;
    for (int i = 0; i < nc; i++) {
        const oa_msg *m = &conv[i];
        if (os_eqz(m->role, "user")) {
            last_user = 1;
            sb_puts(sb, DS_USER); sb_os(sb, m->content); sb_puts(sb, DS_ASST);
        } else if (os_eqz(m->role, "assistant")) {
            last_user = 0;
            if (m->n_calls > 0) {
                if (m->content.n) sb_os(sb, m->content);
                sb_puts(sb, DS_CALLS_BEGIN);
                for (int c = 0; c < m->n_calls; c++) {
                    sb_puts(sb, DS_CALL_BEGIN "function" DS_SEP);
                    sb_os(sb, m->calls[c].name);
                    sb_puts(sb, "\n```json\n");
                    oj_args(sb, m->calls[c].args, 1);
                    sb_puts(sb, "\n```" DS_CALL_END);
                    if (c < m->n_calls - 1) sb_putc(sb, '\n');
                }
                sb_puts(sb, DS_CALLS_END DS_EOS);
            } else { sb_os(sb, m->content); sb_puts(sb, DS_EOS); }
        } else if (os_eqz(m->role, "tool")) {
            last_user = 0;
            if (!open) { sb_puts(sb, DS_OUTS_BEGIN); open = 1; }
            sb_puts(sb, DS_OUT_BEGIN); sb_os(sb, m->content); sb_puts(sb, DS_OUT_END);
            if (i + 1 < nc && os_eqz(conv[i + 1].role, "tool")) sb_putc(sb, '\n');
            else { sb_puts(sb, DS_OUTS_END); open = 0; }
        }
    }
    if (open) sb_puts(sb, DS_OUTS_END);
    if (!last_user) sb_puts(sb, DS_ASST);
    if (on) sb_puts(sb, "<think>\n");
    return 0;
}
static int deepseek31(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    (void)a;
    const int on = oa_think_bool(think);
    sb_puts(sb, DS_BOS);
    int first = 1;
    for (int i = 0; i < n; i++)
        if (os_eqz(msgs[i].role, "system")) { if (!first) sb_puts(sb, "\n\n"); sb_os(sb, msgs[i].content); first = 0; }
    if (n_tools > 0) {
        sb_puts(sb, "\n\n## Tools\nYou have access to the following tools:\n");
        for (int t = 0; t < n_tools; t++) {
            sb_puts(sb, "\n### "); sb_os(sb, tools[t].name);
            sb_puts(sb, "\nDescription: "); sb_os(sb, tools[t].description);
            sb_puts(sb, "\n\nParameters: "); oj_params(sb, &tools[t], 1); sb_putc(sb, '\n');
        }
        sb_puts(sb, "\nIMPORTANT: ALWAYS adhere to this exact format for tool use:\n" DS_CALLS_BEGIN DS_CALL_BEGIN "tool_call_name" DS_SEP
                    "tool_call_arguments" DS_CALL_END "{{additional_tool_calls}}" DS_CALLS_END "\n\nWhere:\n\n"
                    "- `tool_call_name` must be an exact match to one of the available tools\n"
                    "- `tool_call_arguments` must be valid JSON that strictly follows the tool's Parameters Schema\n"
                    "- For multiple tool calls, chain them directly without separators or spaces\n");
    }
    int is_tool = 0, last_user = 0, last_user_index = -1;
    for (int i = n - 1; i >= 0; i--) if (os_eqz(msgs[i].role, "user")) { last_user_index = i; break; }
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        if (os_eqz(m->role, "user")) {
            is_tool = 0, last_user = 1;
            sb_puts(sb, DS_USER); sb_os(sb, m->content);
        } else if (os_eqz(m->role, "assistant")) {
            if (m->n_calls > 0) {
                if (last_user) sb_puts(sb, DS_ASST "</think>");
                last_user = 0, is_tool = 0;
                if (m->content.n) sb_os(sb, m->content);
                sb_puts(sb, DS_CALLS_BEGIN);
                for (int c = 0; c < m->n_calls; c++) {
                    sb_puts(sb, DS_CALL_BEGIN); sb_os(sb, m->calls[c].name); sb_puts(sb, DS_SEP);
                    oj_args(sb, m->calls[c].args, 1);
                    sb_puts(sb, DS_CALL_END);
                }
                sb_puts(sb, DS_CALLS_END DS_EOS);
            } else {
                if (last_user) {
                    sb_puts(sb, DS_ASST);
                    sb_puts(sb, m->thinking.n && on && i > last_user_index ? "<think>" : "</think>");
                }
                last_user = 0;
                ostr content = m->content;
                if (is_tool) { sb_os(sb, content); sb_puts(sb, DS_EOS); is_tool = 0; }
                else {
                    const long at = os_index(content, OSL("</think>"));
                    if (at >= 0) content = os_from(content, (size_t)at + 8);
                    sb_os(sb, content);
                    sb_puts(sb, DS_EOS);
                }
            }
        } else if (os_eqz(m->role, "tool")) {
            last_user = 0, is_tool = 1;
            sb_puts(sb, DS_OUT_BEGIN); sb_os(sb, m->content); sb_puts(sb, DS_OUT_END);
        }
    }
    if (last_user && !is_tool) { sb_puts(sb, DS_ASST); sb_puts(sb, on ? "<think>" : "</think>"); }
    return 0;
}

static int olmo3_think(int v32b, const oa_msg *msgs, int n, osb *sb) {
    const oa_msg *sys = NULL;
    sb_puts(sb, IM_START "system\n");
    for (int i = 0; i < n && !sys; i++) if (os_eqz(msgs[i].role, "system")) sys = &msgs[i];
    if (sys) { sb_os(sb, sys->content); sb_puts(sb, " You do not currently have access to any functions. <functions></functions>"); }
    else sb_puts(sb, v32b ? "You are a helpful AI assistant." : "You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024, "
                                                               "and your model weights are available at https://huggingface.co/allenai.");
    sb_puts(sb, IM_END "\n");
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        if (os_eqz(m->role, "user")) { sb_puts(sb, IM_START "user\n"); sb_os(sb, m->content); sb_puts(sb, IM_END "\n"); }
        else if (os_eqz(m->role, "assistant")) { sb_puts(sb, IM_START "assistant\n"); sb_os(sb, m->content); sb_puts(sb, IM_END "\n"); }
    }
    sb_puts(sb, IM_START "assistant\n<think>");
    return 0;
}
static int olmo3(int ext, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, osb *sb) {
    const oa_msg *sys = NULL;
    const oa_msg **f = jarena_alloc(a, sizeof(*f) * (size_t)(n + 1));
    int nf = 0;
    for (int i = 0; i < n; i++) {
        if (os_eqz(msgs[i].role, "system")) { if (!sys) sys = &msgs[i]; continue; }
        f[nf++] = &msgs[i];
    }
    osb fj = {0};
    if (n_tools > 0) {
        osb j = {0};
        sb_putc(&j, '[');
        for (int t = 0; t < n_tools; t++) { if (t) sb_putc(&j, ','); oj_tool(&j, &tools[t], 1); }
        sb_putc(&j, ']');
        add_spaces(&fj, sb_str(&j));
        sb_free(&j);
    }
    sb_puts(sb, IM_START "system\n");
    if (sys) {
        sb_os(sb, sys->content);
        if (n_tools > 0) { sb_puts(sb, "<functions>"); sb_os(sb, sb_str(&fj)); sb_puts(sb, "</functions>"); }
    } else {
        sb_puts(sb, ext ? "You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024, and your model weights are "
                          "available at https://huggingface.co/allenai. " : "You are a helpful function-calling AI assistant. ");
        if (n_tools > 0) {
            sb_puts(sb, "You are provided with function signatures within <functions></functions> XML tags. You may call one or more functions "
                        "to assist with the user query. Output any function calls within <function_calls></function_calls> XML tags. Do not make "
                        "assumptions about what values to plug into functions.<functions>");
            sb_os(sb, sb_str(&fj));
            sb_puts(sb, "</functions>");
        } else sb_puts(sb, "You do not currently have access to any functions. <functions></functions>");
    }
    sb_puts(sb, IM_END "\n");
    sb_free(&fj);
    for (int i = 0; i < nf; i++) {
        const oa_msg *m = f[i];
        const int last = i == nf - 1;
        if (os_eqz(m->role, "user")) { sb_puts(sb, IM_START "user\n"); sb_os(sb, m->content); sb_puts(sb, IM_END "\n"); }
        else if (os_eqz(m->role, "assistant")) {
            sb_puts(sb, IM_START "assistant\n");
            sb_os(sb, m->content);
            if (m->n_calls > 0) {
                sb_puts(sb, "<function_calls>");
                for (int c = 0; c < m->n_calls; c++) {
                    sb_os(sb, m->calls[c].name);
                    sb_putc(sb, '(');
                    const ov *ar = m->calls[c].args;
                    if (ar) {
                        gd g = {0};
                        g.t = GD_JMAP, g.o = ar;
                        size_t kn;
                        ostr *k = gd_keys(a, &g, &kn);
                        for (size_t q = 0; q < kn; q++) { if (q) sb_puts(sb, ", "); sb_os(sb, k[q]); sb_putc(sb, '='); oj_any(sb, ov_get(ar, k[q]), 1); }
                    }
                    sb_putc(sb, ')');
                    if (c < m->n_calls - 1) sb_putc(sb, '\n');
                }
                sb_puts(sb, "</function_calls>");
            }
            if (!last || m->n_calls > 0) sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "tool")) { sb_puts(sb, IM_START "environment\n"); sb_os(sb, m->content); sb_puts(sb, IM_END "\n"); }
    }
    int gen = 1;
    if (nf > 0) { const oa_msg *l = f[nf - 1]; if (os_eqz(l->role, "assistant") && !l->n_calls && l->content.n) gen = 0; }
    if (gen) sb_puts(sb, IM_START "assistant\n");
    return 0;
}

static void go_quote(osb *b, ostr s) {
    static const char hex[] = "0123456789abcdef";
    sb_putc(b, '"');
    for (size_t i = 0; i < s.n;) {
        size_t sz;
        const uint32_t r = os_rune(s, i, &sz);
        if (sz == 1 && r == 0xFFFD) {
            sb_puts(b, "\\x");
            sb_putc(b, hex[(unsigned char)s.s[i] >> 4]);
            sb_putc(b, hex[(unsigned char)s.s[i] & 15]);
            i++;
            continue;
        }
        i += sz;
        if (r == '"' || r == '\\') { sb_putc(b, '\\'); sb_rune(b, r); continue; }
        if (os_is_print(r)) { sb_rune(b, r); continue; }
        switch (r) {
            case 7: sb_puts(b, "\\a"); continue;
            case 8: sb_puts(b, "\\b"); continue;
            case 12: sb_puts(b, "\\f"); continue;
            case 10: sb_puts(b, "\\n"); continue;
            case 13: sb_puts(b, "\\r"); continue;
            case 9: sb_puts(b, "\\t"); continue;
            case 11: sb_puts(b, "\\v"); continue;
        }
        if (r < ' ' || r == 0x7f) sb_putf(b, "\\x%02x", (unsigned)r);
        else if (r < 0x10000) sb_putf(b, "\\u%04x", (unsigned)r);
        else sb_putf(b, "\\U%08x", (unsigned)r);
    }
    sb_putc(b, '"');
}
static ostr *ov_sorted_keys(jarena *a, const ov *m, size_t *n) {
    *n = 0;
    ostr *k = jarena_alloc(a, sizeof(*k) * (m->na + 1));
    for (size_t i = 0; i < m->na; i++) {
        int dup = 0;
        for (size_t j = 0; j < *n; j++) if (os_eq(k[j], m->key[i])) dup = 1;
        if (!dup) k[(*n)++] = m->key[i];
    }
    qsort(k, *n, sizeof(*k), key_less);
    return k;
}
static void n3_strs(osb *b, const ostr *l, size_t n) {
    sb_putc(b, '[');
    for (size_t i = 0; i < n; i++) { if (i) sb_puts(b, ", "); go_quote(b, l[i]); }
    sb_putc(b, ']');
}
static void n3_py(jarena *a, osb *b, const ov *v) {
    if (!v || v->k == OV_NIL) { sb_puts(b, "null"); return; }
    switch (v->k) {
        case OV_STR: go_quote(b, v->s); return;
        case OV_NUM: sb_os(b, v->s); return;
        case OV_BOOL: sb_puts(b, v->b ? "true" : "false"); return;
        case OV_INT: sb_putf(b, "%lld", v->i); return;
        case OV_F64: oj_float(b, v->f); return;
        case OV_LIST:
            sb_putc(b, '[');
            for (size_t i = 0; i < v->na; i++) { if (i) sb_puts(b, ", "); n3_py(a, b, v->a[i]); }
            sb_putc(b, ']');
            return;
        default: {
            size_t n;
            ostr *k = ov_sorted_keys(a, v, &n);
            sb_putc(b, '{');
            for (size_t i = 0; i < n; i++) {
                if (i) sb_puts(b, ", ");
                go_quote(b, k[i]);
                sb_puts(b, ": ");
                n3_py(a, b, ov_get(v, k[i]));
            }
            sb_putc(b, '}');
        }
    }
}
static void n3_py_prop(jarena *a, osb *b, const oa_prop *p);
static void n3_py_props(jarena *a, osb *b, const oa_props *m) {
    if (!m) { sb_puts(b, "null"); return; }
    sb_putc(b, '{');
    for (size_t i = 0; i < m->n; i++) {
        if (i) sb_puts(b, ", ");
        go_quote(b, m->k[i]);
        sb_puts(b, ": ");
        n3_py_prop(a, b, m->v[i]);
    }
    sb_putc(b, '}');
}
static void n3_py_prop(jarena *a, osb *b, const oa_prop *p) {
    int any = 0;
    sb_putc(b, '{');
#define N3_PART(name) do { if (any++) sb_puts(b, ", "); sb_puts(b, "\"" name "\": "); } while (0)
    if (p->n_any_of > 0) {
        N3_PART("anyOf");
        sb_putc(b, '[');
        for (size_t i = 0; i < p->n_any_of; i++) { if (i) sb_puts(b, ", "); n3_py_prop(a, b, p->any_of[i]); }
        sb_putc(b, ']');
    }
    if (p->n_type == 1) { N3_PART("type"); go_quote(b, p->type[0]); }
    else if (p->n_type > 1) { N3_PART("type"); n3_strs(b, p->type, p->n_type); }
    if (p->items && p->items->k != OV_NIL) { N3_PART("items"); n3_py(a, b, p->items); }
    if (p->description.n) { N3_PART("description"); go_quote(b, p->description); }
    if (p->enum_ && p->enum_->k == OV_LIST && p->enum_->na) { N3_PART("enum"); n3_py(a, b, p->enum_); }
    if (p->props) { N3_PART("properties"); n3_py_props(a, b, p->props); }
    if (p->n_required) { N3_PART("required"); n3_strs(b, p->required, p->n_required); }
#undef N3_PART
    if (p->extra && p->extra->k == OV_MAP) {
        size_t n;
        ostr *k = ov_sorted_keys(a, p->extra, &n);
        for (size_t i = 0; i < n; i++) {
            if (any++) sb_puts(b, ", ");
            go_quote(b, k[i]);
            sb_puts(b, ": ");
            n3_py(a, b, ov_get(p->extra, k[i]));
        }
    }
    sb_putc(b, '}');
}
static void n3_tv(jarena *a, osb *b, const ov *v) {
    if (!v || v->k == OV_NIL || !ov_finite(v)) { sb_puts(b, "None"); return; }
    if (v->k == OV_MAP || v->k == OV_LIST) { n3_py(a, b, v); return; }
    if (v->k == OV_BOOL) { sb_puts(b, v->b ? "True" : "False"); return; }
    og_any(b, v);
}
static void n3_extra(jarena *a, osb *b, const ov *extra) {
    if (!extra || extra->k != OV_MAP) return;
    size_t n;
    ostr *k = ov_sorted_keys(a, extra, &n);
    for (size_t i = 0; i < n; i++) {
        sb_puts(b, "\n<");
        sb_os(b, k[i]);
        sb_putc(b, '>');
        n3_tv(a, b, ov_get(extra, k[i]));
        sb_puts(b, "</");
        sb_os(b, k[i]);
        sb_putc(b, '>');
    }
}
static void n3_tools(jarena *a, osb *sb, const oa_tool *tools, int n_tools) {
    sb_puts(sb, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (int i = 0; i < n_tools; i++) {
        const oa_tool *t = &tools[i];
        sb_puts(sb, "\n<function>\n<name>");
        sb_os(sb, t->name);
        sb_puts(sb, "</name>");
        if (t->description.n) { sb_puts(sb, "\n<description>"); sb_os(sb, os_trim_space(t->description)); sb_puts(sb, "</description>"); }
        sb_puts(sb, "\n<parameters>");
        for (size_t p = 0; t->props && p < t->props->n; p++) {
            const oa_prop *pr = t->props->v[p];
            sb_puts(sb, "\n<parameter>\n<name>");
            sb_os(sb, t->props->k[p]);
            sb_puts(sb, "</name>");
            if (pr->n_type == 1) { sb_puts(sb, "\n<type>"); sb_os(sb, pr->type[0]); sb_puts(sb, "</type>"); }
            else if (pr->n_type > 1) {
                sb_puts(sb, "\n<type>[");
                for (size_t k = 0; k < pr->n_type; k++) { if (k) sb_puts(sb, ", "); sb_putc(sb, '\''); sb_os(sb, pr->type[k]); sb_putc(sb, '\''); }
                sb_puts(sb, "]</type>");
            }
            if (pr->description.n) { sb_puts(sb, "\n<description>"); sb_os(sb, os_trim_space(pr->description)); sb_puts(sb, "</description>"); }
            if (pr->enum_ && pr->enum_->k == OV_LIST && pr->enum_->na) { sb_puts(sb, "\n<enum>"); n3_py(a, sb, pr->enum_); sb_puts(sb, "</enum>"); }
            if (pr->n_any_of > 0) {
                sb_puts(sb, "\n<anyOf>[");
                for (size_t k = 0; k < pr->n_any_of; k++) { if (k) sb_puts(sb, ", "); n3_py_prop(a, sb, pr->any_of[k]); }
                sb_puts(sb, "]</anyOf>");
            }
            if (pr->items && pr->items->k != OV_NIL) { sb_puts(sb, "\n<items>"); n3_py(a, sb, pr->items); sb_puts(sb, "</items>"); }
            if (pr->props) { sb_puts(sb, "\n<properties>"); n3_py_props(a, sb, pr->props); sb_puts(sb, "</properties>"); }
            if (pr->n_required) { sb_puts(sb, "\n<required>"); n3_strs(sb, pr->required, pr->n_required); sb_puts(sb, "</required>"); }
            n3_extra(a, sb, pr->extra);
            sb_puts(sb, "\n</parameter>");
        }
        if (t->defs && t->defs->k != OV_NIL) { sb_puts(sb, "\n<$defs>"); n3_tv(a, sb, t->defs); sb_puts(sb, "</$defs>"); }
        if (t->pitems && t->pitems->k != OV_NIL) { sb_puts(sb, "\n<items>"); n3_tv(a, sb, t->pitems); sb_puts(sb, "</items>"); }
        n3_extra(a, sb, t->extra);
        if (t->n_required) { sb_puts(sb, "\n<required>"); n3_strs(sb, t->required, t->n_required); sb_puts(sb, "</required>"); }
        sb_puts(sb, "\n</parameters>\n</function>");
    }
    sb_puts(sb, "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
                "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
                "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
                "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
                "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call "
                "in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal "
                "with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}
static ostr replace1(jarena *a, ostr s, ostr old, ostr with) {
    const long at = os_index(s, old);
    if (at < 0) return s;
    osb o = {0};
    sb_put(&o, s.s, (size_t)at);
    sb_os(&o, with);
    sb_os(&o, os_from(s, (size_t)at + old.n));
    const ostr r = sb_take(a, &o);
    sb_free(&o);
    return r;
}
static ostr strip_toggles(jarena *a, ostr s) {
    osb o = {0};
    sb_put(&o, "", 0);
    for (size_t i = 0; i < s.n;) {
        const ostr at = os_from(s, i);
        if (os_has_prefix(at, OSL("</think>"))) { sb_puts(&o, "</think>"); i += 8; continue; }
        if (os_has_prefix(at, OSL("/think"))) { i += 6; continue; }
        sb_putc(&o, s.s[i++]);
    }
    const ostr mid = sb_take(a, &o);
    sb_reset(&o);
    for (size_t i = 0; i < mid.n;) {
        const ostr at = os_from(mid, i);
        if (os_has_prefix(at, OSL("</think>"))) { sb_puts(&o, "</think>"); i += 8; continue; }
        if (os_has_prefix(at, OSL("/no_think"))) { i += 9; continue; }
        sb_putc(&o, mid.s[i++]);
    }
    const ostr r = sb_take(a, &o);
    sb_free(&o);
    return r;
}
static ostr n3_super_images(jarena *a, ostr content, int count, int offset) {
    char tag[32], both[64];
    if (os_contains(content, OSL("<image>"))) {
        for (int i = 0; i < count; i++) {
            snprintf(tag, sizeof(tag), "[img-%d]", offset + i);
            content = replace1(a, content, OSL("<image>"), os_z(tag));
        }
        return content;
    }
    osb pre = {0};
    sb_put(&pre, "", 0);
    for (int i = 0; i < count; i++) {
        snprintf(tag, sizeof(tag), "[img-%d]", offset + i);
        if (count > 1) snprintf(both, sizeof(both), "<image %d>%s", i + 1, tag);
        else snprintf(both, sizeof(both), "%s", tag);
        if (os_contains(content, os_z(tag))) content = replace1(a, content, os_z(tag), os_dup(a, os_z(both)));
        else if (os_contains(content, OSL("[img]"))) content = replace1(a, content, OSL("[img]"), os_dup(a, os_z(both)));
        else sb_puts(&pre, both);
    }
    sb_os(&pre, content);
    const ostr r = sb_take(a, &pre);
    sb_free(&pre);
    return r;
}
static ostr n3_content(jarena *a, int labels, const oa_msg *m, int offset) {
    if (!m->n_images) return m->content;
    if (labels) return n3_super_images(a, m->content, m->n_images, offset);
    int o = offset;
    return img_tags(a, m->content, m->n_images, &o);
}
static ostr n3_build(jarena *a, int v35, const oa_msg *m) {
    osb o = {0};
    if (m->thinking.n) {
        sb_puts(&o, "<think>\n");
        sb_os(&o, m->thinking);
        sb_puts(&o, v35 ? "</think>" : "\n</think>\n");
        sb_os(&o, m->content);
    } else if (!os_contains(m->content, OSL("<think>")) && !os_contains(m->content, OSL("</think>"))) {
        sb_puts(&o, "<think></think>");
        sb_os(&o, m->content);
    } else sb_os(&o, m->content);
    const ostr r = sb_take(a, &o);
    sb_free(&o);
    return r;
}
static ostr after_last(ostr s, ostr sep) { const long at = os_last_index(s, sep); return at < 0 ? s : os_from(s, (size_t)at + sep.n); }
static int nemotron3(int v35, int labels, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    int on = think->k == OT_NIL || oa_think_bool(think);
    for (int i = 0; !v35 && i < n; i++) {
        if (!os_eqz(msgs[i].role, "user") && !os_eqz(msgs[i].role, "system")) continue;
        const ostr c = msgs[i].content;
        osb w = {0};
        sb_put(&w, "", 0);
        for (size_t k = 0; k < c.n;) {
            if (os_has_prefix(os_from(c, k), OSL("</think>"))) { k += 8; continue; }
            sb_putc(&w, c.s[k++]);
        }
        if (os_contains(sb_str(&w), OSL("/think"))) on = 1;
        else if (os_contains(c, OSL("/no_think"))) on = 0;
        sb_free(&w);
    }
    const int medium = v35 && think->k == OT_STR && os_eqz(think->s, "medium");
    ostr system = {"", 0};
    const oa_msg *loop = msgs;
    int nl = n;
    if (n > 0 && os_eqz(msgs[0].role, "system")) {
        system = v35 ? msgs[0].content : strip_toggles(a, msgs[0].content);
        loop = msgs + 1, nl = n - 1;
    }
    int last_user = -1;
    for (int i = 0; i < nl; i++) if (os_eqz(loop[i].role, "user")) last_user = i;
    sb_puts(sb, IM_START "system\n");
    sb_os(sb, system);
    if (n_tools > 0) {
        if (system.n) sb_puts(sb, "\n\n");
        n3_tools(a, sb, tools, n_tools);
    }
    sb_puts(sb, IM_END "\n");
    int offset = 0;
    for (int i = 0; i < nl; i++) {
        const oa_msg *m = &loop[i];
        if (os_eqz(m->role, "assistant")) {
            const ostr content = n3_build(a, v35, m);
            const int trunc = i < last_user;
            sb_puts(sb, IM_START "assistant\n");
            if (m->n_calls > 0) {
                if (!os_trim_space(content).n) sb_puts(sb, "<think></think>");
                else if (!trunc) { sb_os(sb, os_trim_space(content)); sb_putc(sb, '\n'); }
                else {
                    ostr c = content;
                    if (os_contains(c, OSL("</think>"))) c = after_last(c, OSL("</think>"));
                    else if (os_contains(c, OSL("<think>"))) c = os_to(c, (size_t)os_index(c, OSL("<think>")));
                    osb t = {0};
                    sb_puts(&t, "<think></think>");
                    sb_os(&t, os_trim_space(c));
                    sb_os(sb, os_trim_space(sb_str(&t)));
                    sb_putc(sb, '\n');
                    sb_free(&t);
                }
                for (int c = 0; c < m->n_calls; c++) {
                    sb_puts(sb, "<tool_call>\n<function=");
                    sb_os(sb, m->calls[c].name);
                    sb_puts(sb, ">\n");
                    const ov *ar = m->calls[c].args;
                    for (size_t k = 0; ar && k < ar->na; k++) {
                        sb_puts(sb, "<parameter=");
                        sb_os(sb, ar->key[k]);
                        sb_puts(sb, ">\n");
                        n3_tv(a, sb, ar->a[k]);
                        sb_puts(sb, "\n</parameter>\n");
                    }
                    sb_puts(sb, "</function>\n</tool_call>\n");
                }
            } else if (!trunc) sb_os(sb, os_trim_space(content));
            else {
                ostr c = content;
                osb t = {0};
                if (os_contains(c, OSL("<think>")) && os_contains(c, OSL("</think>"))) {
                    sb_puts(&t, "<think></think>");
                    sb_os(&t, after_last(c, OSL("</think>")));
                    c = sb_str(&t);
                }
                sb_os(sb, os_trim_space(c));
                sb_free(&t);
            }
            sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "user") || os_eqz(m->role, "system")) {
            sb_puts(sb, IM_START);
            sb_os(sb, m->role);
            sb_putc(sb, '\n');
            ostr content = n3_content(a, labels, m, offset);
            if (!v35) content = os_trim_space(strip_toggles(a, content));
            sb_os(sb, content);
            if (v35 && os_eqz(m->role, "user") && i == last_user && medium) sb_puts(sb, "\n\n{reasoning effort: efficient}");
            offset += m->n_images;
            sb_puts(sb, IM_END "\n");
        } else if (os_eqz(m->role, "tool")) {
            const int prev_tool = i > 0 && os_eqz(loop[i - 1].role, "tool"), next_tool = i + 1 < nl && os_eqz(loop[i + 1].role, "tool");
            const ostr content = n3_content(a, labels, m, offset);
            offset += m->n_images;
            if (i > 0 && !prev_tool) sb_puts(sb, IM_START "user\n");
            sb_puts(sb, "<tool_response>\n");
            sb_os(sb, content);
            sb_puts(sb, "\n</tool_response>\n");
            if (!next_tool) sb_puts(sb, IM_END "\n");
        } else {
            sb_puts(sb, IM_START);
            sb_os(sb, m->role);
            sb_putc(sb, '\n');
            sb_os(sb, m->content);
            sb_puts(sb, IM_END "\n");
        }
    }
    sb_puts(sb, on ? IM_START "assistant\n<think>\n" : IM_START "assistant\n<think></think>");
    return 0;
}

static void glm47_spaced(osb *out, ostr j) {
    int in = 0, esc = 0;
    for (size_t i = 0; i < j.n; i++) {
        const char c = j.s[i];
        sb_putc(out, c);
        if (in) {
            if (esc) esc = 0;
            else if (c == '\\') esc = 1;
            else if (c == '"') in = 0;
            continue;
        }
        if (c == '"') in = 1;
        else if (c == ':' || c == ',') sb_putc(out, ' ');
    }
}
static int glm47(const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    sb_puts(sb, "[gMASK]<sop>");
    if (n_tools > 0) {
        sb_puts(sb, "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < n_tools; i++) {
            osb j = {0};
            oj_tool(&j, &tools[i], 1);
            glm47_spaced(sb, sb_str(&j));
            sb_free(&j);
            sb_putc(sb, '\n');
        }
        sb_puts(sb, "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
                    "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
                    "<arg_value>{arg-value-2}</arg_value>...</tool_call>");
    }
    const int on = !(think->k != OT_NIL && !oa_think_bool(think));
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        if (os_eqz(m->role, "user")) { sb_puts(sb, "<|user|>"); sb_os(sb, m->content); }
        else if (os_eqz(m->role, "assistant")) {
            sb_puts(sb, "<|assistant|>");
            if (m->thinking.n) { sb_puts(sb, "<think>"); sb_os(sb, m->thinking); sb_puts(sb, "</think>"); }
            else sb_puts(sb, "</think>");
            sb_os(sb, m->content);
            for (int c = 0; c < m->n_calls; c++) {
                sb_puts(sb, "<tool_call>");
                sb_os(sb, m->calls[c].name);
                const ov *ar = m->calls[c].args;
                for (size_t k = 0; ar && k < ar->na; k++) {
                    sb_puts(sb, "<arg_key>");
                    sb_os(sb, ar->key[k]);
                    sb_puts(sb, "</arg_key><arg_value>");
                    const ov *v = ar->a[k];
                    if (v && v->k == OV_STR) sb_os(sb, v->s);
                    else if (!ov_finite(v)) og_any(sb, v);
                    else oj_any(sb, v, 1);
                    sb_puts(sb, "</arg_value>");
                }
                sb_puts(sb, "</tool_call>");
            }
        } else if (os_eqz(m->role, "tool")) {
            if (i == 0 || !os_eqz(msgs[i - 1].role, "tool")) sb_puts(sb, "<|observation|>");
            sb_puts(sb, "<tool_response>");
            sb_os(sb, m->content);
            sb_puts(sb, "</tool_response>");
        } else if (os_eqz(m->role, "system")) { sb_puts(sb, "<|system|>"); sb_os(sb, m->content); }
    }
    sb_puts(sb, on ? "<|assistant|><think>" : "<|assistant|></think>");
    return 0;
}

static int glmocr(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb) {
    sb_puts(sb, "[gMASK]<sop>");
    if (n_tools > 0) {
        sb_puts(sb, "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < n_tools; i++) {
            osb j = {0};
            oj_tool(&j, &tools[i], 1);
            glm47_spaced(sb, sb_str(&j));
            sb_free(&j);
            sb_putc(sb, '\n');
        }
        sb_puts(sb, "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
                    "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
                    "<arg_value>{arg-value-2}</arg_value>...</tool_call>");
    }
    const int set = think->k != OT_NIL, on = set && oa_think_bool(think);
    int offset = 0;
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        if (os_eqz(m->role, "user")) {
            sb_puts(sb, "<|user|>\n");
            sb_os(sb, img_tags(a, m->content, m->n_images, &offset));
            if (set && !on && !os_has_suffix(m->content, OSL("/nothink"))) sb_puts(sb, "/nothink");
        } else if (os_eqz(m->role, "assistant")) {
            sb_puts(sb, "<|assistant|>\n");
            if (m->thinking.n) { sb_puts(sb, "<think>"); sb_os(sb, os_trim_space(m->thinking)); sb_puts(sb, "</think>"); }
            else sb_puts(sb, "<think></think>");
            if (m->content.n) { sb_putc(sb, '\n'); sb_os(sb, os_trim_space(m->content)); }
            for (int c = 0; c < m->n_calls; c++) {
                sb_puts(sb, "\n<tool_call>");
                sb_os(sb, m->calls[c].name);
                const ov *ar = m->calls[c].args;
                for (size_t k = 0; ar && k < ar->na; k++) {
                    sb_puts(sb, "<arg_key>");
                    sb_os(sb, ar->key[k]);
                    sb_puts(sb, "</arg_key><arg_value>");
                    const ov *v = ar->a[k];
                    if (v && v->k == OV_STR) sb_os(sb, v->s);
                    else if (!ov_finite(v)) og_any(sb, v);
                    else oj_any(sb, v, 1);
                    sb_puts(sb, "</arg_value>");
                }
                sb_puts(sb, "</tool_call>");
            }
            sb_putc(sb, '\n');
        } else if (os_eqz(m->role, "tool")) {
            if (i == 0 || !os_eqz(msgs[i - 1].role, "tool")) sb_puts(sb, "<|observation|>");
            sb_puts(sb, "\n<tool_response>\n");
            sb_os(sb, img_tags(a, m->content, m->n_images, &offset));
            sb_puts(sb, "\n</tool_response>\n");
        } else if (os_eqz(m->role, "system")) {
            sb_puts(sb, "<|system|>\n");
            sb_os(sb, m->content);
            sb_putc(sb, '\n');
        }
    }
    sb_puts(sb, "<|assistant|>\n");
    if (set && !on) sb_puts(sb, "<think></think>\n");
    return 0;
}

static int ink2_effort(const oa_think *t, const char **out, char *why, size_t why_len) {
    if (!t || t->k == OT_NIL) { *out = "0.9"; return 0; }
    if (t->k == OT_BOOL) { *out = t->b ? "0.9" : "0"; return 0; }
    const ostr s = q4_strip(t->s);
    static const char *const names[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    static const char *const values[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.99"};
    for (int i = 0; i < 7; i++)
        if (os_eqz(s, names[i])) { *out = values[i]; return 0; }
    ag_say(why, why_len, "Unknown reasoning_effort: %.*s", (int)t->s.n, t->s.s);
    return -1;
}
static int ink2_tools(jarena *a, const oa_tool *tools, int n_tools, osb *out, char *why, size_t why_len) {
    osb j = {0};
    sb_putc(&j, '[');
    for (int i = 0; i < n_tools; i++) {
        const oa_tool *t = &tools[i];
        osb pj = {0};
        oj_params(&pj, t, 1);
        ov *pv = ov_parse(a, pj.s ? pj.s : "", pj.n, why, why_len);
        sb_free(&pj);
        if (!pv) { sb_free(&j); return -1; }
        ov *params = ov_new(a, OV_MAP);
        for (size_t k = 0; pv->k == OV_MAP && k < pv->na; k++) {
            if (os_eqz(pv->key[k], "type") && !t->ptype.n) continue;
            if (os_eqz(pv->key[k], "properties") && (!pv->a[k] || pv->a[k]->k == OV_NIL)) continue;
            ov_set(a, params, pv->key[k], pv->a[k]);
        }
        params->ordered = 0;
        if (i) sb_putc(&j, ',');
        sb_puts(&j, "{\"description\":");
        oj_str(&j, t->description, 1);
        sb_puts(&j, ",\"name\":");
        oj_str(&j, t->name, 1);
        sb_puts(&j, ",\"parameters\":");
        oj_any(&j, params, 1);
        sb_puts(&j, ",\"type\":");
        oj_str(&j, t->type.n ? t->type : OSL("function"), 1);
        sb_putc(&j, '}');
    }
    sb_putc(&j, ']');
    const int rc = ag_opython_json(sb_str(&j), 0, 1, out);
    sb_free(&j);
    if (rc) ag_say(why, why_len, "Inkling 2's tools could not be written as Python's JSON");
    return rc;
}
static void ink2_text(osb *sb, ostr role, ostr text) {
    sb_os(sb, role);
    sb_puts(sb, "<|content_text|>");
    sb_os(sb, text);
    sb_puts(sb, "<|end_message|>");
}
static int ink2_content(jarena *a, osb *sb, ostr role, const oa_msg *m, int offset, char *why, size_t why_len) {
    if (!m->n_images) { ink2_text(sb, role, m->content); return 0; }
    ostr content = m->content;
    osb prefix = {0};
    sb_put(&prefix, "", 0);
    for (int i = 0; i < m->n_images; i++) {
        char tag[32];
        snprintf(tag, sizeof(tag), "[img-%d]", offset + i);
        if (os_contains(content, os_z(tag))) continue;
        const long at = os_index(content, OSL("[img]"));
        if (at >= 0) {
            osb c2 = {0};
            sb_os(&c2, os_to(content, (size_t)at));
            sb_puts(&c2, tag);
            sb_os(&c2, os_from(content, (size_t)at + 5));
            content = os_dup(a, sb_str(&c2));
            sb_free(&c2);
        } else sb_puts(&prefix, tag);
    }
    osb all = {0};
    sb_os(&all, sb_str(&prefix));
    sb_os(&all, content);
    sb_free(&prefix);
    content = os_dup(a, sb_str(&all));
    sb_free(&all);
    size_t prev = 0;
    for (size_t i = 0; i < content.n;) {
        if (!os_has_prefix(os_from(content, i), OSL("[img-"))) { i++; continue; }
        size_t e = i + 5;
        while (e < content.n && content.s[e] >= '0' && content.s[e] <= '9') e++;
        if (e == i + 5 || e >= content.n || content.s[e] != ']') { i++; continue; }
        e++;
        int id = -1;
        for (int k = 0; k < m->n_images && id < 0; k++) {
            char tag[32];
            const int tl = snprintf(tag, sizeof(tag), "[img-%d]", offset + k);
            if ((size_t)tl == e - i && !memcmp(content.s + i, tag, (size_t)tl)) id = k;
        }
        if (id < 0) { i = e; continue; }
        if (!os_eqz(m->role, "user") && !os_eqz(m->role, "tool")) {
            ag_say(why, why_len, "Image content is only supported for user and tool messages");
            return -1;
        }
        if (i > prev) ink2_text(sb, role, os_from(os_to(content, i), prev));
        sb_os(sb, role);
        sb_puts(sb, "<|content_image|>");
        sb_os(sb, os_from(os_to(content, e), i));
        sb_puts(sb, "<|end_message|>");
        prev = i = e;
    }
    if (prev < content.n) ink2_text(sb, role, os_from(content, prev));
    return 0;
}
static int inkling2(jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *sb, char *why, size_t why_len) {
    if (n_tools > 0) {
        osb decl = {0};
        if (ink2_tools(a, tools, n_tools, &decl, why, why_len)) { sb_free(&decl); return -1; }
        sb_puts(sb, "<|message_system|>tool_declare<|content_xml|>");
        sb_os(sb, sb_str(&decl));
        sb_puts(sb, "<|end_message|>");
        sb_free(&decl);
    }
    int effort_said = 0, image_offset = 0;
    for (int i = 0; i < n; i++) {
        const oa_msg *m = &msgs[i];
        osb role = {0};
        if (os_eqz(m->role, "user")) sb_puts(&role, "<|message_user|>");
        else if (os_eqz(m->role, "assistant")) { sb_puts(&role, "<|message_model|>"); sb_os(&role, m->tool_name); }
        else if (os_eqz(m->role, "system")) sb_puts(&role, "<|message_system|>");
        else if (os_eqz(m->role, "tool")) {
            ostr name = m->tool_name;
            osb joined = {0};
            if (!name.n)
                for (int k = 0; k < n; k++)
                    if (os_eqz(msgs[k].role, "assistant"))
                        for (int c = 0; c < msgs[k].n_calls; c++)
                            if (msgs[k].calls[c].id.n && os_eq(msgs[k].calls[c].id, m->tool_call_id)) sb_os(&joined, msgs[k].calls[c].name);
            sb_puts(&role, "<|message_tool|>");
            sb_os(&role, name.n ? name : sb_str(&joined));
            sb_free(&joined);
        } else {
            ag_say(why, why_len, "Unknown message role: %.*s", (int)m->role.n, m->role.s);
            sb_free(&role);
            return -1;
        }
        const ostr r = os_dup(a, sb_str(&role));
        sb_free(&role);
        if (!effort_said && !os_eqz(m->role, "system")) {
            const char *e;
            if (ink2_effort(think, &e, why, why_len)) return -1;
            sb_puts(sb, "<|message_system|><|content_text|>Thinking effort level: ");
            sb_puts(sb, e);
            sb_puts(sb, "<|end_message|>");
            effort_said = 1;
        }
        const int asst = os_eqz(m->role, "assistant");
        if (asst && m->thinking.n) {
            sb_os(sb, r);
            sb_puts(sb, "<|content_thinking|>");
            sb_os(sb, m->thinking);
            sb_puts(sb, "<|end_message|>");
        }
        if (m->n_images > 0 || m->content.n || !(asst && (m->n_calls > 0 || m->thinking.n))) {
            if (ink2_content(a, sb, r, m, image_offset, why, why_len)) return -1;
            image_offset += m->n_images;
        }
        if (asst) {
            for (int c = 0; c < m->n_calls; c++) {
                const oa_call *call = &m->calls[c];
                if (m->tool_name.n && !os_eq(m->tool_name, call->name)) {
                    ag_say(why, why_len, "assistant name %.*s does not match its tool call %.*s", (int)m->tool_name.n, m->tool_name.s,
                           (int)call->name.n, call->name.s);
                    return -1;
                }
                osb gj = {0};
                if (call->args && call->args->k == OV_MAP) {
                    ov top = *call->args;
                    top.ordered = 0;
                    oj_any(&gj, &top, 1);
                } else sb_puts(&gj, "{}");
                osb args = {0}, name = {0}, nj = {0};
                const int ra = ag_opython_json(sb_str(&gj), 0, 1, &args);
                oj_str(&nj, call->name, 1);
                const int rn = ag_opython_json(sb_str(&nj), 0, 1, &name);
                sb_free(&gj), sb_free(&nj);
                if (ra || rn) {
                    sb_free(&args), sb_free(&name);
                    ag_say(why, why_len, "Inkling 2 tool call %.*s: its arguments could not be written as Python's JSON", (int)call->name.n, call->name.s);
                    return -1;
                }
                sb_puts(sb, "<|message_model|>");
                sb_os(sb, call->name);
                sb_puts(sb, "<|content_invoke_tool_json|>{\"name\":");
                sb_os(sb, sb_str(&name));
                sb_puts(sb, ",\"args\":");
                sb_os(sb, sb_str(&args));
                sb_puts(sb, "}<|end_message|>");
                sb_free(&args), sb_free(&name);
            }
            sb_puts(sb, "<|content_model_end_sampling|>");
        }
    }
    if (!effort_said) {
        const char *e;
        if (ink2_effort(think, &e, why, why_len)) return -1;
        sb_puts(sb, "<|message_system|><|content_text|>Thinking effort level: ");
        sb_puts(sb, e);
        sb_puts(sb, "<|end_message|>");
    }
    return 0;
}

enum { R_NONE, R_QWEN35, R_QWEN38, R_ORNITH, R_QWEN4, R_MIMO, R_QWEN3_CODER, R_QWEN3VL_I, R_QWEN3VL_T, R_GEMMA4, R_GEMMA4_LARGE, R_GEMMA4_NEMOTRON, R_LFM2, R_LFM2_THINKING, R_FUNCTIONGEMMA, R_COGITO, R_DEEPSEEK31, R_OLMO3, R_OLMO31, R_OLMO3_THINK, R_OLMO3_32B_THINK, R_NEMO3, R_NEMO35, R_NEMO35_SUPER, R_GLM47, R_GLMOCR, R_LFM3, R_LFM3_OMNI, R_LFM3_AUDIO, R_INKLING2 };
static int kind_of(const char *name) {
    if (!name) return R_NONE;
    if (!strcmp(name, "qwen3.5") || !strcmp(name, "tev1")) return R_QWEN35;
    if (!strcmp(name, "qwen3.8") || !strcmp(name, "d3")) return R_QWEN38;
    if (!strcmp(name, "ornith")) return R_ORNITH;
    if (!strcmp(name, "qwen4")) return R_QWEN4;
    if (!strcmp(name, "mimo-v2.6")) return R_MIMO;
    if (!strcmp(name, "qwen3-coder")) return R_QWEN3_CODER;
    if (!strcmp(name, "qwen3-vl-instruct")) return R_QWEN3VL_I;
    if (!strcmp(name, "qwen3-vl-thinking")) return R_QWEN3VL_T;
    if (!strcmp(name, "gemma4") || !strcmp(name, "gemma4-small")) return R_GEMMA4;
    if (!strcmp(name, "gemma4-large")) return R_GEMMA4_LARGE;
    if (!strcmp(name, "gemma4-nemotron")) return R_GEMMA4_NEMOTRON;
    if (!strcmp(name, "lfm2")) return R_LFM2;
    if (!strcmp(name, "lfm2-thinking")) return R_LFM2_THINKING;
    if (!strcmp(name, "functiongemma")) return R_FUNCTIONGEMMA;
    if (!strcmp(name, "cogito")) return R_COGITO;
    if (!strcmp(name, "deepseek3.1")) return R_DEEPSEEK31;
    if (!strcmp(name, "olmo3")) return R_OLMO3;
    if (!strcmp(name, "olmo3.1")) return R_OLMO31;
    if (!strcmp(name, "olmo3-think")) return R_OLMO3_THINK;
    if (!strcmp(name, "olmo3-32b-think")) return R_OLMO3_32B_THINK;
    if (!strcmp(name, "nemotron-3-nano")) return R_NEMO3;
    if (!strcmp(name, "nemotron-3.5-nano")) return R_NEMO35;
    if (!strcmp(name, "nemotron-3.5-super")) return R_NEMO35_SUPER;
    if (!strcmp(name, "glm-4.7")) return R_GLM47;
    if (!strcmp(name, "glm-ocr")) return R_GLMOCR;
    if (!strcmp(name, "lfm3")) return R_LFM3;
    if (!strcmp(name, "lfm3-omni")) return R_LFM3_OMNI;
    if (!strcmp(name, "lfm3-audio")) return R_LFM3_AUDIO;
    if (!strcmp(name, "inkling2")) return R_INKLING2;
    return R_NONE;
}
int ag_orender_known(const char *name) { return kind_of(name) != R_NONE; }
const char *ag_orender_bos(const char *name) {
    const int k = kind_of(name);
    return k == R_GEMMA4 || k == R_GEMMA4_LARGE || k == R_GEMMA4_NEMOTRON || k == R_FUNCTIONGEMMA ? "<bos>" : k == R_LFM2 || k == R_LFM2_THINKING || k == R_LFM3 || k == R_LFM3_OMNI || k == R_LFM3_AUDIO ? "<|startoftext|>" : k == R_COGITO || k == R_DEEPSEEK31 ? DS_BOS : "";
}
static void tv_bool(oa_thinking *t, int b) { t->v[t->n].k = OT_BOOL; t->v[t->n].b = b; t->v[t->n].s = (ostr){"", 0}; t->n++; }
static void tv_str(oa_thinking *t, const char *s) { t->v[t->n].k = OT_STR; t->v[t->n].b = 0; t->v[t->n].s = os_z(s); t->n++; }
int ag_orender_thinking(const char *name, oa_thinking *t) {
    memset(t, 0, sizeof(*t));
    switch (kind_of(name)) {
        case R_QWEN35: case R_ORNITH: case R_MIMO: tv_bool(t, 0); tv_bool(t, 1); t->def = t->v[1]; break;
        case R_QWEN38: tv_bool(t, 0); tv_str(t, "low"); tv_str(t, "medium"); tv_str(t, "xhigh"); t->def = t->v[3]; break;
        case R_QWEN4: tv_bool(t, 0); tv_str(t, "low"); tv_str(t, "medium"); tv_str(t, "high"); tv_str(t, "xhigh"); tv_str(t, "max"); t->def = t->v[3]; break;
        case R_QWEN3_CODER: case R_QWEN3VL_I: tv_bool(t, 0); t->def = t->v[0]; break;
        case R_QWEN3VL_T: tv_bool(t, 0); tv_bool(t, 1); t->def = t->v[1]; break;
        case R_GEMMA4: case R_GEMMA4_LARGE: case R_GEMMA4_NEMOTRON: tv_bool(t, 0); tv_bool(t, 1); t->def = t->v[0]; break;
        case R_LFM2: case R_FUNCTIONGEMMA: tv_bool(t, 0); t->def = t->v[0]; break;
        case R_LFM2_THINKING: tv_bool(t, 1); t->def = t->v[0]; break;
        case R_COGITO: case R_DEEPSEEK31: tv_bool(t, 0); tv_bool(t, 1); t->def = t->v[0]; break;
        case R_OLMO3: case R_OLMO31: tv_bool(t, 0); t->def = t->v[0]; break;
        case R_OLMO3_THINK: case R_OLMO3_32B_THINK: tv_bool(t, 1); t->def = t->v[0]; break;
        case R_NEMO3: case R_GLM47: tv_bool(t, 0); tv_bool(t, 1); t->def = t->v[1]; break;
        case R_GLMOCR: tv_bool(t, 0); t->def = t->v[0]; break;
        case R_LFM3: tv_bool(t, 1); tv_bool(t, 0); t->def = t->v[0]; break;
        case R_NEMO35: case R_NEMO35_SUPER: tv_bool(t, 0); tv_bool(t, 1); tv_str(t, "medium"); t->def = t->v[1]; break;
        case R_INKLING2:
            tv_bool(t, 0); tv_bool(t, 1); tv_str(t, "none"); tv_str(t, "minimal"); tv_str(t, "low"); tv_str(t, "medium"); tv_str(t, "high");
            tv_str(t, "xhigh"); tv_str(t, "max");
            t->def = t->v[6];
            break;
        default: return 0;
    }
    return oa_thinking_valid(t);
}
int ag_orender(const char *name, jarena *a, const oa_msg *msgs, int n, const oa_tool *tools, int n_tools, const oa_think *think, osb *out,
               char *why, size_t why_len) {
    static const oa_think none = {OT_NIL, 0, {"", 0}};
    if (!think) think = &none;
    sb_put(out, "", 0);
    switch (kind_of(name)) {
        case R_QWEN35: { const q35_cfg c = {1, 0, 0, 1}; return qwen35(&c, a, msgs, n, tools, n_tools, think, out, why, why_len); }
        case R_QWEN38: { const q35_cfg c = {1, 1, 1, 1}; return qwen35(&c, a, msgs, n, tools, n_tools, think, out, why, why_len); }
        case R_ORNITH: { const q35_cfg c = {1, 0, 1, 1}; return qwen35(&c, a, msgs, n, tools, n_tools, think, out, why, why_len); }
        case R_QWEN4: return qwen4(a, msgs, n, tools, n_tools, think, out, why, why_len);
        case R_MIMO: return mimo(a, msgs, n, tools, n_tools, think, out, why, why_len);
        case R_QWEN3_CODER: return qwen3_coder(a, msgs, n, tools, n_tools, out);
        case R_QWEN3VL_I: return qwen3vl(0, a, msgs, n, tools, n_tools, think, out);
        case R_QWEN3VL_T: return qwen3vl(1, a, msgs, n, tools, n_tools, think, out);
        case R_GEMMA4: { const g4_cfg c = {1, 0, 0}; return gemma4(&c, a, msgs, n, tools, n_tools, think, out); }
        case R_GEMMA4_LARGE: { const g4_cfg c = {1, 1, 0}; return gemma4(&c, a, msgs, n, tools, n_tools, think, out); }
        case R_GEMMA4_NEMOTRON: { const g4_cfg c = {1, 0, 1}; return gemma4(&c, a, msgs, n, tools, n_tools, think, out); }
        case R_LFM2: return lfm2(0, a, msgs, n, tools, n_tools, think, out);
        case R_LFM2_THINKING: return lfm2(1, a, msgs, n, tools, n_tools, think, out);
        case R_FUNCTIONGEMMA: return functiongemma(a, msgs, n, tools, n_tools, out);
        case R_COGITO: return cogito(a, msgs, n, tools, n_tools, think, out);
        case R_DEEPSEEK31: return deepseek31(a, msgs, n, tools, n_tools, think, out);
        case R_OLMO3: return olmo3(0, a, msgs, n, tools, n_tools, out);
        case R_OLMO31: return olmo3(1, a, msgs, n, tools, n_tools, out);
        case R_OLMO3_THINK: return olmo3_think(0, msgs, n, out);
        case R_OLMO3_32B_THINK: return olmo3_think(1, msgs, n, out);
        case R_NEMO3: return nemotron3(0, 0, a, msgs, n, tools, n_tools, think, out);
        case R_NEMO35: return nemotron3(1, 0, a, msgs, n, tools, n_tools, think, out);
        case R_NEMO35_SUPER: return nemotron3(1, 1, a, msgs, n, tools, n_tools, think, out);
        case R_GLM47: return glm47(msgs, n, tools, n_tools, think, out);
        case R_GLMOCR: return glmocr(a, msgs, n, tools, n_tools, think, out);
        case R_LFM3: return lfm3(0, 0, a, msgs, n, tools, n_tools, think, out);
        case R_LFM3_OMNI: return lfm3(1, 0, a, msgs, n, tools, n_tools, think, out);
        case R_LFM3_AUDIO: return lfm3(0, 1, a, msgs, n, tools, n_tools, think, out);
        case R_INKLING2: return inkling2(a, msgs, n, tools, n_tools, think, out, why, why_len);
        default: ag_say(why, why_len, "unknown renderer \"%s\"", name ? name : ""); return -1;
    }
}
