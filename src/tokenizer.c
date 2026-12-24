#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_internal.h"

extern const int ag_ucd_n_ranges;
extern const uint32_t ag_ucd_range_start[];
extern const uint16_t ag_ucd_range_flags[];
extern const int ag_ucd_n_whitespace;
extern const uint32_t ag_ucd_whitespace[];
extern const int ag_ucd_n_lower, ag_ucd_n_nfd;
extern const uint32_t ag_ucd_lower_from[], ag_ucd_lower_to[], ag_ucd_nfd_first[], ag_ucd_nfd_last[], ag_ucd_nfd_to[];

enum { F_NUMBER = 0x02, F_LETTER = 0x04, F_MARK = 0x10, F_PUNCT = 0x20, F_SYMBOL = 0x40, F_CONTROL = 0x80, F_SPACE = 0x100 };
enum { TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER_DEFINED = 4 };
#define OUT_OF_RANGE 0xFFFFFFFFu

static unsigned cpt_flags(uint32_t c) {
    if (c >= 0x110000) return 0x01;
    int lo = 0, hi = ag_ucd_n_ranges - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (ag_ucd_range_start[mid] <= c) lo = mid; else hi = mid - 1;
    }
    unsigned f = ag_ucd_range_flags[lo];
    lo = 0, hi = ag_ucd_n_whitespace - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (ag_ucd_whitespace[mid] == c) { f |= F_SPACE; break; }
        if (ag_ucd_whitespace[mid] < c) lo = mid + 1; else hi = mid - 1;
    }
    return f;
}

static uint32_t cpt_lower(uint32_t c) {
    int lo = 0, hi = ag_ucd_n_lower - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (ag_ucd_lower_from[mid] == c) return ag_ucd_lower_to[mid];
        if (ag_ucd_lower_from[mid] < c) lo = mid + 1; else hi = mid - 1;
    }
    return c;
}

static uint32_t cpt_nfd(uint32_t c) {
    int lo = 0, hi = ag_ucd_n_nfd - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (c < ag_ucd_nfd_first[mid]) hi = mid - 1;
        else if (c > ag_ucd_nfd_last[mid]) lo = mid + 1;
        else return ag_ucd_nfd_to[mid];
    }
    return c;
}

static size_t utf8_decode(const unsigned char *s, size_t n, uint32_t *out) {
    size_t k = 0, i = 0;
    while (i < n) {
        unsigned b = s[i];
        uint32_t c = 0xFFFD;
        size_t len = 1;
        if (!(b & 0x80)) c = b;
        else if (!(b & 0x40)) c = 0xFFFD;
        else if (!(b & 0x20)) {
            if (i + 1 < n && (s[i + 1] & 0xC0) == 0x80 && (((b & 0x1F) << 6) | (s[i + 1] & 0x3F)) >= 0x80) {
                c = ((b & 0x1F) << 6) | (s[i + 1] & 0x3F);
                len = 2;
            }
        } else if (!(b & 0x10)) {
            if (i + 2 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80) {
                uint32_t v = ((b & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
                if (v >= 0x800) { c = v; len = 3; }
            }
        } else if (!(b & 0x08)) {
            if (i + 3 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80 && (s[i + 3] & 0xC0) == 0x80) {
                uint32_t v = ((b & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
                if (v >= 0x10000 && v <= 0x10FFFF) { c = v; len = 4; }
            }
        }
        out[k++] = c;
        i += len;
    }
    return k;
}

static size_t utf8_decode_one(const unsigned char *s, size_t n, uint32_t *c) {
    uint32_t cp[1];
    const size_t m = n < 4 ? n : 4;
    utf8_decode(s, m, cp);
    *c = cp[0];
    const unsigned b = s[0];
    const size_t want = !(b & 0x80) ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
    if (cp[0] == 0xFFFD && !(want == 3 && m >= 3 && s[0] == 0xEF && s[1] == 0xBF && s[2] == 0xBD)) return 1;
    return want <= m ? want : 1;
}

static size_t utf8_encode(uint32_t c, char *o) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    if (c < 0x800) { o[0] = (char)(0xC0 | (c >> 6)); o[1] = (char)(0x80 | (c & 0x3F)); return 2; }
    if (c < 0x10000) {
        o[0] = (char)(0xE0 | (c >> 12)); o[1] = (char)(0x80 | ((c >> 6) & 0x3F)); o[2] = (char)(0x80 | (c & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | (c >> 18)); o[1] = (char)(0x80 | ((c >> 12) & 0x3F)); o[2] = (char)(0x80 | ((c >> 6) & 0x3F));
    o[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}

static size_t utf8_len(unsigned char b) {
    static const unsigned char lens[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return lens[b >> 4];
}

typedef struct { const char *s; uint32_t n; int32_t v; } slot;
typedef struct { slot *slots; uint64_t mask; } strmap;

static uint64_t hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ull; }
    return h;
}

static void map_init(strmap *m, size_t n) {
    uint64_t cap = 1;
    while (cap < n * 2) cap <<= 1;
    m->slots = calloc(cap, sizeof(slot));
    m->mask = cap - 1;
}

static void map_put(strmap *m, const char *s, size_t n, int32_t v, int keep_first) {
    for (uint64_t i = hash(s, n) & m->mask;; i = (i + 1) & m->mask) {
        slot *e = &m->slots[i];
        if (!e->s) { e->s = s; e->n = (uint32_t)n; e->v = v; return; }
        if (e->n == n && memcmp(e->s, s, n) == 0) { if (!keep_first) e->v = v; return; }
    }
}

static int32_t map_get(const strmap *m, const char *s, size_t n) {
    for (uint64_t i = hash(s, n) & m->mask;; i = (i + 1) & m->mask) {
        const slot *e = &m->slots[i];
        if (!e->s) return -1;
        if (e->n == n && memcmp(e->s, s, n) == 0) return e->v;
    }
}

struct ag_vocab {
    int n;
    const char **text;
    uint32_t *len;
    int32_t *type;
    strmap ids, ranks;
    int32_t *special;
    int n_special;
    unsigned char *eog;
    char byte_enc[256][3];
    unsigned char byte_enc_len[256];
    int16_t byte_dec[324];
    int qwen2;
    int llama3;
    int dbrx, gpt4o;
    int gpt2;
    int deepseek_llm;
    int deepseek_v3;
    int kimi_k2;
    int deflt;
    int ignore_merges;
    int gemma4;
    int32_t byte_tok[256];
    int wpm;
    int lowercase, strip_accents, max_len;
    int32_t bos, eos, sep, unk;
    int ugm, add_space_prefix, remove_extra_ws;
    int spm_bpe, byte_fallback, escape_ws;
    int spm_llama;
    const float *scores;
    double unk_score;
    const uint32_t *xcda;
    size_t xcda_n, repl_n;
    const char *repl;
    uint64_t *trie_k;
    int32_t *trie_v, *node_tok;
    size_t trie_cap;
    int n_nodes, cap_nodes;
    int32_t *user_defined;
    int n_user;
    int add_bos, add_eos, add_sep;
    char *own_text;
    float *own_scores;
    unsigned char *own_file;
};

static void ugm_build(ag_vocab *v);
static ag_vocab *vocab_of_sort;
static int by_length(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    uint32_t lx = vocab_of_sort->len[x], ly = vocab_of_sort->len[y];
    if (lx != ly) return lx > ly ? -1 : 1;
    return x < y ? -1 : x > y;
}

static int32_t text_id(const ag_vocab *v, const char *s) {
    const size_t n = strlen(s);
    for (int i = v->n - 1; i >= 0; i--)
        if (v->len[i] == n && !memcmp(v->text[i], s, n)) return i;
    return -1;
}

static void vocab_index(ag_vocab *v) {
    map_init(&v->ids, (size_t)v->n);
    for (int i = 0; i < v->n; i++) {
        map_put(&v->ids, v->text[i], v->len[i], i, 0);
        if (v->type[i] == TT_CONTROL || v->type[i] == TT_USER_DEFINED || v->type[i] == TT_UNKNOWN) v->n_special++;
    }
    v->special = malloc(sizeof(int32_t) * (size_t)(v->n_special ? v->n_special : 1));
    for (int i = 0, k = 0; i < v->n; i++)
        if (v->type[i] == TT_CONTROL || v->type[i] == TT_USER_DEFINED || v->type[i] == TT_UNKNOWN) v->special[k++] = i;
    vocab_of_sort = v;
    qsort(v->special, (size_t)v->n_special, sizeof(int32_t), by_length);
}

static int is_llama3_group(const char *pre) {
    static const char *const names[] = {"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2"};
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) if (!strcmp(pre, names[i])) return 1;
    return 0;
}
static int is_glm4(const char *pre) { return !strcmp(pre, "glm4") || !strcmp(pre, "glm5"); }
static int is_llama3(const char *pre) { return is_llama3_group(pre) || is_glm4(pre); }
static int is_gpt4o(const char *pre) {
    return !strcmp(pre, "gpt-4o") || !strcmp(pre, "llama4") || !strcmp(pre, "kanana2") || !strcmp(pre, "talkie") || !strcmp(pre, "inkling2");
}
static int is_tekken(const char *pre) { return !strcmp(pre, "tekken") || !strcmp(pre, "pixtral"); }
static int is_gpt2(const char *pre) {
    static const char *const names[] = {"gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum",
                                        "modern-bert", "mpt", "olmo", "jais", "trillion", "granite-docling"};
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) if (!strcmp(pre, names[i])) return 1;
    return 0;
}
static int is_digits_apart(const char *pre) {
    static const char *const names[] = {"refact", "starcoder", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2"};
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) if (!strcmp(pre, names[i])) return 1;
    return 0;
}

static int is_qwen2(const char *pre) {
    static const char *const names[] = {"qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge"};
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); i++) if (!strcmp(pre, names[i])) return 1;
    return 0;
}

int ag_vocab_load(ag_model *m, char *why, size_t why_len) {
    struct gguf_context *g = m->gguf;
    int64_t km = gguf_find_key(g, "tokenizer.ggml.model"), kp = gguf_find_key(g, "tokenizer.ggml.pre");
    int64_t kt = gguf_find_key(g, "tokenizer.ggml.tokens"), ky = gguf_find_key(g, "tokenizer.ggml.token_type");
    int64_t kg = gguf_find_key(g, "tokenizer.ggml.merges");
    const char *model = km >= 0 ? gguf_get_val_str(g, km) : "", *pre = kp >= 0 ? gguf_get_val_str(g, kp) : m->vocab_pre ? m->vocab_pre : "";
    const int wpm = !strcmp(model, "bert");
    const int ugm = !strcmp(model, "t5");
    const int gemma4 = !strcmp(model, "gemma4");
    const int spm = !strcmp(model, "llama");
    if (!wpm && !ugm && !gemma4 && !spm && (strcmp(model, "gpt2") != 0 || (strcmp(pre, "qwen35") != 0 && !is_qwen2(pre) && strcmp(pre, "qwen4") != 0 &&
                                              !is_llama3(pre) && strcmp(pre, "dbrx") != 0 && strcmp(pre, "smaug-bpe") != 0 && strcmp(pre, "chatglm-bpe") != 0 && !is_gpt4o(pre) && !is_tekken(pre) && !is_gpt2(pre) && !is_digits_apart(pre) && strcmp(pre, "deepseek-llm") != 0 &&
                                              *pre && strcmp(pre, "default") != 0 && strcmp(pre, "falcon") != 0 && strcmp(pre, "deepseek-v3") != 0 && strcmp(pre, "kimi-k2") != 0))) {
        ag_say(why, why_len, "the model's tokenizer is %s with pre-tokenizer %s; AIGearbox reads gpt2 with qwen35, qwen2, qwen4, llama3, dbrx, gpt-4o, tekken, gpt-2, refact, deepseek-llm, kimi-k2 or none named (llama.cpp's default), llama, gemma4, t5 and bert, so far",
               *model ? model : "(none)", *pre ? pre : "(none)");
        return -1;
    }
    if (kt < 0 || gguf_get_arr_type(g, kt) != GGUF_TYPE_STRING || (!wpm && !ugm && !spm && (kg < 0 || gguf_get_arr_type(g, kg) != GGUF_TYPE_STRING))) {
        ag_say(why, why_len, "the model has no tokenizer.ggml.tokens or tokenizer.ggml.merges as strings");
        return -1;
    }
    ag_vocab *v = calloc(1, sizeof(*v));
    m->vocab = v;
    v->qwen2 = is_qwen2(pre);
    v->llama3 = is_llama3(pre);
    v->dbrx = !strcmp(pre, "dbrx") || !strcmp(pre, "smaug-bpe") || !strcmp(pre, "chatglm-bpe");
    v->gpt4o = is_gpt4o(pre) ? 1 : is_tekken(pre) ? 2 : 0;
    v->gpt2 = is_gpt2(pre) ? 1 : is_digits_apart(pre) ? 2 : 0;
    v->deepseek_llm = !strcmp(pre, "deepseek-llm");
    v->deepseek_v3 = !strcmp(pre, "deepseek-v3");
    v->kimi_k2 = !strcmp(pre, "kimi-k2");
    v->deflt = !strcmp(model, "gpt2") && (!*pre || !strcmp(pre, "default")) ? 1 : !strcmp(model, "gpt2") && !strcmp(pre, "falcon") ? 2 : 0;
    v->ignore_merges = !strcmp(pre, "qwen4") || v->llama3;
    v->gemma4 = gemma4;
    v->wpm = wpm;
    v->ugm = ugm;
    v->n = (int)gguf_get_arr_n(g, kt);
    v->text = calloc((size_t)v->n, sizeof(*v->text));
    v->len = calloc((size_t)v->n, sizeof(*v->len));
    v->type = calloc((size_t)v->n, sizeof(*v->type));
    int have_types = ky >= 0 && gguf_get_arr_type(g, ky) == GGUF_TYPE_INT32 && (int)gguf_get_arr_n(g, ky) == v->n;
    const int32_t *types = have_types ? gguf_get_arr_data(g, ky) : NULL;
    for (int i = 0; i < v->n; i++) {
        v->text[i] = gguf_get_arr_str(g, kt, i);
        v->len[i] = (uint32_t)strlen(v->text[i]);
        v->type[i] = types ? types[i] : 1;
    }
    static const char *eog_names[] = {"<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
                                      "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]",
                                      "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>", "<｜end▁of▁sentence｜>",
                                      "[e~[", "<|ifm|im_end|>"};
    v->eog = calloc((size_t)v->n, 1);
    for (size_t k = 0; k < sizeof(eog_names) / sizeof(eog_names[0]); k++) {
        const int32_t id = text_id(v, eog_names[k]);
        if (id < 0) continue;
        v->eog[id] = 1;
        if (v->type[id] != TT_CONTROL) v->type[id] = TT_CONTROL;
    }
    for (const char *const *sp = m->vocab_specials; sp && *sp; sp++) {
        const int32_t id = text_id(v, *sp);
        if (id >= 0) v->type[id] = TT_CONTROL;
    }
    static const char *shown[] = {"<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"};
    for (size_t k = 0; k < sizeof(shown) / sizeof(*shown); k++) {
        const int32_t id = text_id(v, shown[k]);
        if (id >= 0) v->type[id] = TT_USER_DEFINED;
    }
    static const char *end_keys[] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"};
    for (size_t k = 0; k < sizeof(end_keys) / sizeof(*end_keys); k++) {
        const int64_t ke = gguf_find_key(g, end_keys[k]);
        if (ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_UINT32 && (int)gguf_get_val_u32(g, ke) < v->n) v->eog[gguf_get_val_u32(g, ke)] = 1;
    }
    const int64_t k_eos = gguf_find_key(g, "tokenizer.ggml.eos_token_ids");
    if (k_eos >= 0 && gguf_get_kv_type(g, k_eos) == GGUF_TYPE_ARRAY &&
        (gguf_get_arr_type(g, k_eos) == GGUF_TYPE_INT32 || gguf_get_arr_type(g, k_eos) == GGUF_TYPE_UINT32))
        for (size_t k = 0; k < gguf_get_arr_n(g, k_eos); k++) {
            const int32_t id = ((const int32_t *)gguf_get_arr_data(g, k_eos))[k];
            if (id >= 0 && id < v->n) v->eog[id] = 1;
        }
    static const struct { const char *key; const char *names[6]; } fim[] = {
        {"tokenizer.ggml.fim_pad_token_id", {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]", NULL}},
        {"tokenizer.ggml.fim_rep_token_id", {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>", NULL}},
        {"tokenizer.ggml.fim_sep_token_id", {"<|file_sep|>", "<|plamo:file_separator|>", NULL}},
    };
    for (size_t k = 0; k < sizeof(fim) / sizeof(*fim); k++) {
        int32_t id = -1;
        const int64_t kf = gguf_find_key(g, fim[k].key);
        if (kf >= 0 && gguf_get_kv_type(g, kf) == GGUF_TYPE_UINT32 && (int)gguf_get_val_u32(g, kf) < v->n) id = (int32_t)gguf_get_val_u32(g, kf);
        for (int j = 0; id < 0 && fim[k].names[j]; j++)
            if ((id = text_id(v, fim[k].names[j])) >= 0 && v->type[id] != TT_CONTROL) v->type[id] = TT_CONTROL;
        if (id >= 0) v->eog[id] = 1;
    }
    {
        const int32_t ret = text_id(v, "<|return|>"), call = text_id(v, "<|call|>"), calls = text_id(v, "<|calls|>"),
                      flush = text_id(v, "<|flush|>"), end = text_id(v, "<|end|>");
        const int has_return = ret >= 0 && v->eog[ret], has_call = (call >= 0 && v->eog[call]) || (calls >= 0 && v->eog[calls]),
                  has_flush = flush >= 0 && v->eog[flush], has_end = end >= 0 && v->eog[end];
        if ((has_return && has_call && has_end) || (has_call && has_flush && has_end)) { v->eog[end] = 0; v->type[end] = TT_USER_DEFINED; }
    }
    {
        const int32_t tr = text_id(v, "<|tool_response>"), pe = text_id(v, "<|plamo:eos|>"), s_id = text_id(v, "</s>");
        const int marker = text_id(v, "<rfl:parameter name=\"") >= 0 || (tr >= 0 && v->eog[tr]) || (pe >= 0 && v->eog[pe]);
        if (marker && s_id >= 0 && v->eog[s_id]) { v->eog[s_id] = 0; v->type[s_id] = 1; }
    }
    vocab_index(v);
    v->bos = wpm ? 101 : -1, v->eos = ugm ? 1 : -1, v->sep = wpm ? 102 : -1, v->unk = wpm ? 100 : ugm ? 2 : -1;
    v->add_bos = wpm || is_llama3_group(pre), v->add_eos = 0, v->add_sep = wpm;
    const struct { const char *key; int32_t *id; } ids[] = {{"tokenizer.ggml.bos_token_id", &v->bos}, {"tokenizer.ggml.eos_token_id", &v->eos},
                                                             {"tokenizer.ggml.seperator_token_id", &v->sep}, {"tokenizer.ggml.unknown_token_id", &v->unk}};
    for (size_t i = 0; i < sizeof(ids) / sizeof(*ids); i++) {
        const int64_t k = gguf_find_key(g, ids[i].key);
        if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_UINT32) *ids[i].id = (int32_t)gguf_get_val_u32(g, k);
    }
    const struct { const char *key; int *flag; } adds[] = {{"tokenizer.ggml.add_bos_token", &v->add_bos}, {"tokenizer.ggml.add_eos_token", &v->add_eos},
                                                            {"tokenizer.ggml.add_sep_token", &v->add_sep}};
    for (size_t i = 0; i < sizeof(adds) / sizeof(*adds); i++) {
        const int64_t k = gguf_find_key(g, adds[i].key);
        if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_BOOL) *adds[i].flag = gguf_get_val_bool(g, k);
    }
    if (gemma4) v->add_bos = 1;
    if (is_glm4(pre) || !strcmp(pre, "chatglm-bpe")) v->add_bos = 0;
    v->lowercase = 1;
    const int64_t kl = gguf_find_key(g, "tokenizer.ggml.normalizer.lowercase"), ks = gguf_find_key(g, "tokenizer.ggml.normalizer.strip_accents");
    if (kl >= 0 && gguf_get_kv_type(g, kl) == GGUF_TYPE_BOOL) v->lowercase = gguf_get_val_bool(g, kl);
    v->strip_accents = v->lowercase;
    if (ks >= 0 && gguf_get_kv_type(g, ks) == GGUF_TYPE_BOOL) v->strip_accents = gguf_get_val_bool(g, ks);
    for (int i = 0; i < v->n; i++)
        if ((int)v->len[i] > v->max_len) v->max_len = (int)v->len[i];
    if (wpm) return 0;
    if (spm) {
        const int64_t kc = gguf_find_key(g, "tokenizer.ggml.scores"), ka = gguf_find_key(g, "tokenizer.ggml.add_space_prefix");
        if (kc < 0 || gguf_get_arr_type(g, kc) != GGUF_TYPE_FLOAT32 || (int)gguf_get_arr_n(g, kc) != v->n) {
            ag_say(why, why_len, "the model's SentencePiece tokenizer has no tokenizer.ggml.scores");
            return -1;
        }
        v->scores = gguf_get_arr_data(g, kc);
        v->spm_llama = 1;
        v->add_space_prefix = ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_BOOL ? gguf_get_val_bool(g, ka) : 1;
        for (int b = 0; b < 256; b++) {
            char t[8];
            snprintf(t, sizeof(t), "<0x%02X>", b);
            v->byte_tok[b] = map_get(&v->ids, t, 6);
        }
        return 0;
    }
    if (ugm) {
        const int64_t kc = gguf_find_key(g, "tokenizer.ggml.scores"), kp2 = gguf_find_key(g, "tokenizer.ggml.precompiled_charsmap");
        if (kc < 0 || gguf_get_arr_type(g, kc) != GGUF_TYPE_FLOAT32 || (int)gguf_get_arr_n(g, kc) != v->n) {
            ag_say(why, why_len, "the model's unigram tokenizer has no tokenizer.ggml.scores");
            return -1;
        }
        v->scores = gguf_get_arr_data(g, kc);
        if (kp2 >= 0 && gguf_get_arr_n(g, kp2) > 4) {
            const char *cm = gguf_get_arr_data(g, kp2);
            uint32_t blob;
            memcpy(&blob, cm, 4);
            v->xcda = (const uint32_t *)(cm + 4), v->xcda_n = blob / 4;
            v->repl = cm + 4 + blob, v->repl_n = gguf_get_arr_n(g, kp2) - 4 - blob;
        }
        const int64_t ka = gguf_find_key(g, "tokenizer.ggml.add_space_prefix"), kr = gguf_find_key(g, "tokenizer.ggml.remove_extra_whitespaces");
        v->add_space_prefix = ka >= 0 && gguf_get_val_bool(g, ka);
        v->remove_extra_ws = kr >= 0 && gguf_get_val_bool(g, kr);
        ugm_build(v);
        return 0;
    }
    int n_merges = (int)gguf_get_arr_n(g, kg);
    map_init(&v->ranks, (size_t)n_merges);
    for (int i = 0; i < n_merges; i++) {
        const char *w = gguf_get_arr_str(g, kg, i);
        map_put(&v->ranks, w, strlen(w), i, 1);
    }
    if (gemma4) {
        for (int b = 0; b < 256; b++) {
            char t[8];
            snprintf(t, sizeof(t), "<0x%02X>", b);
            v->byte_tok[b] = map_get(&v->ids, t, 6);
        }
        return 0;
    }
    int extra = 0;
    for (int i = 0; i < 324; i++) v->byte_dec[i] = -1;
    for (int b = 0; b < 256; b++) {
        uint32_t c = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) ? (uint32_t)b : 256u + (uint32_t)extra++;
        v->byte_enc_len[b] = (unsigned char)utf8_encode(c, v->byte_enc[b]);
        v->byte_dec[c] = (int16_t)b;
    }
    return 0;
}

void ag_vocab_free(ag_vocab *v) {
    if (!v) return;
    free(v->trie_k), free(v->trie_v), free(v->node_tok), free(v->user_defined);
    free(v->text);
    free(v->len);
    free(v->type);
    free(v->ids.slots);
    free(v->ranks.slots);
    free(v->special);
    free(v->eog);
    free(v->own_text), free(v->own_scores), free(v->own_file);
    free(v);
}

int ag_token_is_eog(const ag_model *m, int32_t id) {
    const ag_vocab *v = m->vocab;
    return v && id >= 0 && id < v->n && v->eog[id];
}

static uint32_t lower_ascii(uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

static size_t split_qwen(const uint32_t *c, size_t n, size_t *lens, unsigned letters, int digits) {
#define CPT(p) ((p) < n ? c[p] : OUT_OF_RANGE)
#define FL(p) ((p) < n ? cpt_flags(c[p]) : 0u)
#define ADD(end) (lens[k] = (end) - prev, k += (end) > prev, prev = (end))
    size_t k = 0, prev = 0, pos = 0;
    while (pos < n) {
        const uint32_t cpt = c[pos];
        const unsigned flags = cpt_flags(cpt);
        if (cpt == '\'' && pos + 1 < n) {
            uint32_t a = lower_ascii(CPT(pos + 1));
            if (a == 's' || a == 't' || a == 'm' || a == 'd') { ADD(pos + 2); pos += 2; continue; }
            if (pos + 2 < n) {
                uint32_t b = lower_ascii(CPT(pos + 2));
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) { ADD(pos + 3); pos += 3; continue; }
            }
        }
        if (!(cpt == '\r' || cpt == '\n' || (flags & F_NUMBER))) {
            if ((flags & letters) || (FL(pos + 1) & letters)) {
                pos++;
                while (FL(pos) & letters) pos++;
                ADD(pos);
                continue;
            }
        }
        if ((flags & F_NUMBER) && digits > 1) {
            size_t ini = pos;
            while (FL(pos) & F_NUMBER)
                if (++pos - ini >= (size_t)digits) { ADD(pos); ini = pos; }
            ADD(pos);
            continue;
        }
        if (flags & F_NUMBER) { pos++; ADD(pos); continue; }
        unsigned f2 = cpt == ' ' ? FL(pos + 1) : flags;
        if (!(f2 & (F_SPACE | letters | F_NUMBER)) && flags) {
            pos += cpt == ' ';
            while (!(f2 & (F_SPACE | letters | F_NUMBER)) && f2) { pos++; f2 = FL(pos); }
            uint32_t c2 = CPT(pos);
            while (c2 == '\r' || c2 == '\n') { pos++; c2 = CPT(pos); }
            ADD(pos);
            continue;
        }
        size_t nws = 0, last_rn = 0;
        while (FL(pos + nws) & F_SPACE) {
            uint32_t c2 = CPT(pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; ADD(pos); continue; }
        if (nws > 1 && CPT(pos + nws) != OUT_OF_RANGE) { pos += nws - 1; ADD(pos); continue; }
        if (nws > 0) { pos += nws; ADD(pos); continue; }
        pos++;
        ADD(pos);
    }
    return k;
#undef CPT
#undef FL
#undef ADD
}

static const uint32_t DS_LETTER[][2] = {{0x41, 0x5A}, {0x61, 0x7A}, {0xB5, 0xB5}, {0xC0, 0xD6}, {0xD8, 0xF6}, {0xF8, 0x1BA}, {0x1BC, 0x1BF}, {0x1C4, 0x293}, {0x295, 0x2AF}, {0x370, 0x373}, {0x376, 0x376}, {0x377, 0x377}, {0x37B, 0x37D}, {0x37F, 0x37F}, {0x386, 0x386}, {0x388, 0x38A}, {0x38C, 0x38C}, {0x38E, 0x3A1}, {0x3A3, 0x3F5}, {0x3F7, 0x481}, {0x48A, 0x52F}, {0x531, 0x556}, {0x10A0, 0x10C5}, {0x13A0, 0x13F5}, {0x13F8, 0x13FD}, {0x1C90, 0x1CBA}, {0x1CBD, 0x1CBF}, {0x1D00, 0x1D2B}, {0x1D6B, 0x1D77}, {0x1D79, 0x1D9A}, {0x1E00, 0x1F15}, {0x1F18, 0x1F1D}, {0x1F20, 0x1F45}, {0x1F48, 0x1F4D}, {0x1F50, 0x1F57}, {0x1F59, 0x1F59}, {0x1F5B, 0x1F5B}, {0x1F5D, 0x1F5D}, {0x1F5F, 0x1F7D}, {0x1F80, 0x1FB4}, {0x1FB6, 0x1FBC}, {0x1FBE, 0x1FBE}, {0x1FC2, 0x1FC4}, {0x1FC6, 0x1FCC}, {0x1FD0, 0x1FD3}, {0x1FD6, 0x1FDB}, {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FF4}, {0x1FF6, 0x1FFC}, {0x2102, 0x2102}, {0x2107, 0x2107}, {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D}, {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212A, 0x212D}, {0x212F, 0x2134}, {0x2139, 0x2139}, {0x213C, 0x213F}, {0x2145, 0x2149}, {0x214E, 0x214E}, {0x2183, 0x2183}, {0x2184, 0x2184}, {0x2C00, 0x2C7B}, {0x2C7E, 0x2CE4}, {0x2CEB, 0x2CEE}, {0x2CF2, 0x2CF2}, {0x2CF3, 0x2CF3}, {0xA640, 0xA66D}, {0xA680, 0xA69B}, {0xA722, 0xA76F}, {0xA771, 0xA787}, {0xA78B, 0xA78E}, {0xAB70, 0xABBF}, {0xFB00, 0xFB06}, {0xFB13, 0xFB17}, {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0x10400, 0x1044F}, {0x104B0, 0x104D3}, {0x104D8, 0x104FB}, {0x10C80, 0x10CB2}, {0x10CC0, 0x10CF2}, {0x118A0, 0x118DF}, {0x1E900, 0x1E943}};
static const uint32_t DS_PUNCT[][2] = {{0x21, 0x2F}, {0x3A, 0x7E}, {0xFF01, 0xFF0F}, {0xFF1A, 0xFF5E}, {0x2018, 0x201F}, {0x3000, 0x3002}};
static const uint32_t DS_CJK[][2] = {{0x4E00, 0x9FA5}, {0x800, 0x4E00}, {0xAC00, 0xD7FF}};

static int in_ranges(const uint32_t (*r)[2], size_t n, uint32_t c) {
    for (size_t i = 0; i < n; i++) if (c >= r[i][0] && c <= r[i][1]) return 1;
    return 0;
}
#define IN(tab, c) in_ranges(tab, sizeof(tab) / sizeof(*tab), c)

static int ds_space(uint32_t c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c > 0x7F && (cpt_flags(c) & F_SPACE)); }
static int ds_number(uint32_t c) { return c < 128 ? c >= '0' && c <= '9' : (cpt_flags(c) & F_NUMBER) != 0; }

static size_t ds_match(int k, const uint32_t *c, size_t i, size_t b) {
    size_t e = i;
    switch (k) {
        case 0: return c[i] == '\r' || c[i] == '\n' ? i + 1 : 0;
        case 1: case 2: {
            const uint32_t (*tab)[2] = k == 1 ? DS_LETTER : DS_PUNCT;
            const size_t nt = k == 1 ? sizeof(DS_LETTER) / sizeof(*DS_LETTER) : sizeof(DS_PUNCT) / sizeof(*DS_PUNCT);
            if (ds_space(c[i]) && i + 1 < b && in_ranges(tab, nt, c[i + 1])) e = i + 1;
            if (!in_ranges(tab, nt, c[e])) return 0;
            while (e < b && in_ranges(tab, nt, c[e])) e++;
            return e;
        }
        case 3: while (e < b && ds_space(c[e])) e++; return e == b && e > i ? e : 0;
        case 4: while (e < b && IN(DS_CJK, c[e])) e++; return e > i ? e : 0;
        default: while (e < b && ds_number(c[e])) e++; return e > i ? e : 0;
    }
}

static size_t split_deepseek_llm(const uint32_t *c, size_t n, size_t *lens) {
    size_t *a = malloc(sizeof(size_t) * (n + 1)), *b = malloc(sizeof(size_t) * (n + 1)), na = 0;
    if (n) a[na++] = n;
    for (int k = 0; k < 6; k++) {
        size_t nb = 0, at = 0;
        for (size_t p = 0; p < na; p++) {
            const size_t end = at + a[p];
            size_t pos = at;
            for (size_t i = at; i < end;) {
                const size_t e = ds_match(k, c, i, end);
                if (!e) { i++; continue; }
                if (i > pos) b[nb++] = i - pos;
                b[nb++] = e - i;
                pos = i = e;
            }
            if (end > pos) b[nb++] = end - pos;
            at = end;
        }
        size_t *t = a; a = b; b = t; na = nb;
    }
    for (size_t p = 0; p < na; p++) lens[p] = a[p];
    free(a), free(b);
    return na;
}
#undef IN

static size_t split_gpt2(const uint32_t *c, size_t n, size_t *lens, int digits_apart);

static int v3_space(uint32_t c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c > 0x7F && (cpt_flags(c) & F_SPACE)); }
static int v3_alpha(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int v3_ps(uint32_t c) { return c < 128 ? c > 0x20 && c < 0x7F && !v3_alpha(c) && !(c >= '0' && c <= '9') : (cpt_flags(c) & (F_PUNCT | F_SYMBOL)) != 0; }
static int v3_letter(uint32_t c) { return c < 128 ? v3_alpha(c) : (cpt_flags(c) & F_LETTER) != 0; }
static int v3_lm(uint32_t c) { return v3_letter(c) || (c > 0x7F && (cpt_flags(c) & F_MARK)); }
static int v3_cjk(uint32_t c) { return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF); }

static size_t v3_match(int k, const uint32_t *c, size_t i, size_t b) {
    size_t e = i;
    if (k == 0) { while (e < b && e < i + 3 && ds_number(c[e])) e++; return e > i ? e : 0; }
    if (k == 1) { while (e < b && v3_cjk(c[e])) e++; return e > i ? e : 0; }
    if (c[i] < 128 && v3_ps(c[i]) && i + 1 < b && v3_alpha(c[i + 1])) { e = i + 1; while (e < b && v3_alpha(c[e])) e++; return e; }
    if (c[i] != '\r' && c[i] != '\n' && !v3_letter(c[i]) && !v3_ps(c[i]) && i + 1 < b && v3_lm(c[i + 1])) { e = i + 1; while (e < b && v3_lm(c[e])) e++; return e; }
    if (v3_lm(c[i])) { while (e < b && v3_lm(c[e])) e++; return e; }
    if (c[i] == ' ' && i + 1 < b && v3_ps(c[i + 1])) e = i + 1;
    if (v3_ps(c[e])) { while (e < b && v3_ps(c[e])) e++; while (e < b && (c[e] == '\r' || c[e] == '\n')) e++; return e; }
    e = i;
    if (!v3_space(c[i])) return 0;
    size_t w = i;
    while (w < b && v3_space(c[w])) w++;
    for (size_t j = w; j > i; j--) if (c[j - 1] == '\r' || c[j - 1] == '\n') return j;
    if (w == b) return w;
    if (w - i >= 2) return w - 1;
    return w;
}

static size_t split_deepseek_v3(const uint32_t *c, size_t n, size_t *lens) {
    size_t *a = malloc(sizeof(size_t) * (n + 1)), *b = malloc(sizeof(size_t) * (n + 1)), na = 0;
    if (n) a[na++] = n;
    for (int k = 0; k < 3; k++) {
        size_t nb = 0, at = 0;
        for (size_t p = 0; p < na; p++) {
            const size_t end = at + a[p];
            size_t pos = at;
            for (size_t i = at; i < end;) {
                const size_t e = v3_match(k, c, i, end);
                if (!e) { i++; continue; }
                if (i > pos) b[nb++] = i - pos;
                b[nb++] = e - i;
                pos = i = e;
            }
            if (end > pos) b[nb++] = end - pos;
            at = end;
        }
        size_t *t = a; a = b; b = t; na = nb;
    }
    for (size_t p = 0; p < na; p++) lens[p] = a[p];
    free(a), free(b);
    return na;
}

static int cpt_is_han(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) ||
           (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) || (c >= 0x2CEB0 && c <= 0x2EBEF) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0x2F800 && c <= 0x2FA1F);
}

static size_t split_kimi_k2(const uint32_t *c, size_t n, size_t *lens) {
#define CPT(p) ((p) < n ? c[p] : OUT_OF_RANGE)
#define FL(p) ((p) < n ? cpt_flags(c[p]) : 0u)
#define LETTER(p) ((FL(p) & F_LETTER) && !cpt_is_han(CPT(p)))
#define ADD(end) (lens[k] = (end) - prev, k += (end) > prev, prev = (end))
    size_t k = 0, prev = 0, pos = 0;
    while (pos < n) {
        const uint32_t cpt = c[pos];
        const unsigned flags = cpt_flags(cpt);
        if (cpt_is_han(cpt)) {
            while (cpt_is_han(CPT(pos))) pos++;
            ADD(pos);
            continue;
        }
        const int lead = !(cpt == '\r' || cpt == '\n' || (flags & (F_LETTER | F_NUMBER)));
        if (((flags & F_LETTER) && !cpt_is_han(cpt)) || (lead && LETTER(pos + 1))) {
            pos += lead;
            int letters = 0;
            while (LETTER(pos)) letters = 1, pos++;
            if (letters || (!lead && LETTER(pos))) {
                if (!letters) pos++;
                while (LETTER(pos)) pos++;
                if (CPT(pos) == '\'' && pos + 1 < n) {
                    const uint32_t a = cpt_lower(CPT(pos + 1));
                    if (a == 's' || a == 't' || a == 'm' || a == 'd') pos += 2;
                    else if (pos + 2 < n) {
                        const uint32_t b = cpt_lower(CPT(pos + 2));
                        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) pos += 3;
                    }
                }
                ADD(pos);
                continue;
            }
            if (lead) pos--;
        }
        if (flags & F_NUMBER) {
            size_t ini = pos;
            while (FL(pos) & F_NUMBER)
                if (++pos - ini >= 3) { ADD(pos); ini = pos; }
            ADD(pos);
            continue;
        }
        unsigned f2 = cpt == ' ' ? FL(pos + 1) : flags;
        if (!(f2 & (F_SPACE | F_LETTER | F_NUMBER)) && f2) {
            pos += cpt == ' ';
            while (!(f2 & (F_SPACE | F_LETTER | F_NUMBER)) && f2) { pos++; f2 = FL(pos); }
            uint32_t c2 = CPT(pos);
            while (c2 == '\r' || c2 == '\n') { pos++; c2 = CPT(pos); }
            ADD(pos);
            continue;
        }
        size_t nws = 0, last_rn = 0;
        while (FL(pos + nws) & F_SPACE) {
            const uint32_t c2 = CPT(pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; ADD(pos); continue; }
        if (nws > 1 && CPT(pos + nws) != OUT_OF_RANGE) { pos += nws - 1; ADD(pos); continue; }
        if (nws > 0) { pos += nws; ADD(pos); continue; }
        pos++;
        ADD(pos);
    }
    return k;
#undef CPT
#undef FL
#undef LETTER
#undef ADD
}

static int dflt_punct(uint32_t c, int falcon) {
    if (c == '`') return falcon;
    if (c < 128) return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) || (c >= 0x5B && c <= 0x5F) || (c >= 0x7B && c <= 0x7E);
    return (cpt_flags(c) & F_PUNCT) != 0;
}
static size_t dflt_match(int k, const uint32_t *c, size_t i, size_t b, int falcon) {
    size_t e = i;
    if (k == 0) { while (e < b && dflt_punct(c[e], falcon)) e++; return e > i ? e : 0; }
    if (k == 2) { while (e < b && ds_number(c[e])) e++; return e > i ? e : 0; }
    for (; e < i + 3; e++) if (e >= b || c[e] < '0' || c[e] > '9') return 0;
    return e;
}
static size_t split_default(const uint32_t *c, size_t n, size_t *lens, int falcon) {
    size_t *a = malloc(sizeof(size_t) * (n + 1)), *b = malloc(sizeof(size_t) * (n + 1)), na = 0;
    if (n) a[na++] = n;
    for (int k = 0; k < 4; k++) {
        if (falcon && k == 2) continue;
        size_t nb = 0, at = 0;
        for (size_t p = 0; p < na; p++) {
            const size_t end = at + a[p];
            if (k == 1) nb += split_gpt2(c + at, a[p], b + nb, 0);
            else {
                size_t pos = at;
                for (size_t i = at; i < end;) {
                    const size_t e = dflt_match(k, c, i, end, falcon);
                    if (!e) { i++; continue; }
                    if (i > pos) b[nb++] = i - pos;
                    b[nb++] = e - i;
                    pos = i = e;
                }
                if (end > pos) b[nb++] = end - pos;
            }
            at = end;
        }
        size_t *t = a; a = b; b = t; na = nb;
    }
    for (size_t p = 0; p < na; p++) lens[p] = a[p];
    free(a), free(b);
    return na;
}

static size_t split_gpt2(const uint32_t *c, size_t n, size_t *lens, int digits_apart) {
    size_t k = 0, from = 0;
    while (from < n) {
        size_t to = n;
        if (digits_apart) {
            const int num = c[from] < 128 ? c[from] >= '0' && c[from] <= '9' : (cpt_flags(c[from]) & F_NUMBER) != 0;
            if (num) to = from + 1;
            else {
                to = from;
                while (to < n && !(c[to] < 128 ? c[to] >= '0' && c[to] <= '9' : (cpt_flags(c[to]) & F_NUMBER) != 0)) to++;
            }
        }
#define CPT(p) ((p) < to ? c[p] : OUT_OF_RANGE)
#define FL(p) ((p) < to ? cpt_flags(c[p]) : 0u)
#define ADD(end) (lens[k] = (end) - prev, k += (end) > prev, prev = (end))
        size_t prev = from, pos = from;
        while (pos < to) {
            const uint32_t cpt = c[pos];
            const unsigned flags = cpt_flags(cpt);
            if (cpt == '\'' && pos + 1 < to) {
                const uint32_t a = CPT(pos + 1);
                if (a == 's' || a == 't' || a == 'm' || a == 'd') { pos += 2; ADD(pos); continue; }
                if (pos + 2 < to) {
                    const uint32_t b = CPT(pos + 2);
                    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) { pos += 3; ADD(pos); continue; }
                }
            }
            unsigned f2 = cpt == ' ' ? FL(pos + 1) : flags;
            if (f2 & F_LETTER) { pos += cpt == ' '; while (f2 & F_LETTER) { pos++; f2 = FL(pos); } ADD(pos); continue; }
            if (f2 & F_NUMBER) { pos += cpt == ' '; while (f2 & F_NUMBER) { pos++; f2 = FL(pos); } ADD(pos); continue; }
            if (!(f2 & (F_SPACE | F_LETTER | F_NUMBER)) && f2) {
                pos += cpt == ' ';
                while (!(f2 & (F_SPACE | F_LETTER | F_NUMBER)) && f2) { pos++; f2 = FL(pos); }
                ADD(pos);
                continue;
            }
            size_t nws = 0;
            while (FL(pos + nws) & F_SPACE) nws++;
            if (nws > 1 && CPT(pos + nws) != OUT_OF_RANGE) { pos += nws - 1; ADD(pos); continue; }
            if (nws > 0) { pos += nws; ADD(pos); continue; }
            pos++;
            ADD(pos);
        }
#undef CPT
#undef FL
#undef ADD
        from = to;
    }
    return k;
}

enum { G_WS = 1, G_CRLF = 2, G_LET = 4, G_MRK = 8, G_UP = 16, G_LO = 32, G_NUM = 64 };

static unsigned g4_class(uint32_t c) {
    if (c < 128) {
        if (c == ' ' || (c >= '\t' && c <= '\r')) return G_WS | (c == '\r' || c == '\n' ? G_CRLF : 0);
        if (c >= 'A' && c <= 'Z') return G_LET | G_UP;
        if (c >= 'a' && c <= 'z') return G_LET | G_LO;
        return c >= '0' && c <= '9' ? G_NUM : 0;
    }
    const unsigned f = cpt_flags(c);
    if (f & F_SPACE) return G_WS;
    return f & F_NUMBER ? G_NUM : f & F_LETTER ? G_LET : f & F_MARK ? G_MRK : 0;
}

static size_t split_gpt4o(const uint32_t *c, size_t n, size_t *lens, int contractions, int digits) {
    unsigned *k = malloc(sizeof(unsigned) * (n ? n : 1));
    for (size_t i = 0; i < n; i++) k[i] = g4_class(c[i]);
#define K(p) ((p) < n ? k[p] : 0u)
#define P_(p) ((p) < n && !(k[p] & (G_CRLF | G_LET | G_NUM)))
#define A_(p) ((K(p) & (G_LET | G_MRK)) && !(K(p) & G_LO))
#define B_(p) ((K(p) & (G_LET | G_MRK)) && !(K(p) & G_UP))
#define Q_(p) ((p) < n && !(k[p] & (G_WS | G_LET | G_NUM)))
    size_t np = 0, i = 0;
    while (i < n) {
        size_t end = 0;
        for (int alt = 1; alt <= 2 && !end; alt++)
            for (int pre = P_(i) ? 1 : 0; pre >= 0 && !end; pre--) {
                const size_t j = i + (size_t)pre;
                size_t a = j;
                while (A_(a)) a++;
                size_t b = 0;
                if (alt == 1) {
                    for (size_t q = a + 1; q-- > j;)
                        if (B_(q)) { b = q; while (B_(b)) b++; break; }
                } else if (a > j) {
                    b = a;
                    while (B_(b)) b++;
                }
                if (!b) continue;
                if (contractions && b < n && c[b] == '\'' && b + 1 < n) {
                    const uint32_t x = lower_ascii(c[b + 1]), y = b + 2 < n ? lower_ascii(c[b + 2]) : 0;
                    if (x == 's' || x == 't' || x == 'm' || x == 'd') b += 2;
                    else if ((x == 'r' && y == 'e') || (x == 'v' && y == 'e') || (x == 'l' && y == 'l')) b += 3;
                }
                end = b;
            }
        if (!end && (K(i) & G_NUM)) {
            end = i + 1;
            while (end < n && end < i + (size_t)digits && (k[end] & G_NUM)) end++;
        }
        if (!end) {
            size_t j = c[i] == ' ' && Q_(i + 1) ? i + 1 : Q_(i) ? i : n + 1;
            if (j <= n) {
                while (Q_(j)) j++;
                while (j < n && (c[j] == '\r' || c[j] == '\n' || c[j] == '/')) j++;
                end = j;
            }
        }
        if (!end) {
            size_t s = i, last = 0;
            while (K(s) & G_WS) { if (k[s] & G_CRLF) last = s + 1; s++; }
            end = last ? last : s == n ? s : s - i >= 2 ? s - 1 : s;
        }
        if (end <= i) end = i + 1;
        lens[np++] = end - i;
        i = end;
    }
#undef K
#undef P_
#undef A_
#undef B_
#undef Q_
    free(k);
    return np;
}

typedef struct { int prev, next; const char *text; int n; } sym;
typedef struct { int left, right, rank, size; } bigram;
typedef struct { bigram *a; int n, cap; } heap;

static int before(const bigram *x, const bigram *y) { return x->rank < y->rank || (x->rank == y->rank && x->left < y->left); }

static void heap_push(heap *h, bigram b) {
    if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 64; h->a = realloc(h->a, sizeof(bigram) * (size_t)h->cap); }
    int i = h->n++;
    h->a[i] = b;
    while (i > 0 && before(&h->a[i], &h->a[(i - 1) / 2])) {
        bigram t = h->a[i]; h->a[i] = h->a[(i - 1) / 2]; h->a[(i - 1) / 2] = t;
        i = (i - 1) / 2;
    }
}

static bigram heap_pop(heap *h) {
    bigram top = h->a[0];
    h->a[0] = h->a[--h->n];
    for (int i = 0;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < h->n && before(&h->a[l], &h->a[m])) m = l;
        if (r < h->n && before(&h->a[r], &h->a[m])) m = r;
        if (m == i) break;
        bigram t = h->a[i]; h->a[i] = h->a[m]; h->a[m] = t;
        i = m;
    }
    return top;
}

typedef struct { int32_t *out; int max, n; } sink;
static void emit(sink *o, int32_t id) { if (o->n < o->max) o->out[o->n] = id; o->n++; }

static void add_bigram(const ag_vocab *v, const sym *s, heap *h, int left, int right, char *key) {
    if (left < 0 || right < 0) return;
    memcpy(key, s[left].text, (size_t)s[left].n);
    key[s[left].n] = ' ';
    memcpy(key + s[left].n + 1, s[right].text, (size_t)s[right].n);
    int32_t rank = map_get(&v->ranks, key, (size_t)s[left].n + 1 + (size_t)s[right].n);
    if (rank < 0) return;
    bigram b = {left, right, rank, s[left].n + s[right].n};
    heap_push(h, b);
}

static void bpe_piece(const ag_vocab *v, const char *w, int len, sink *o) {
    int cap = len;
    sym *s = malloc(sizeof(sym) * (size_t)(cap ? cap : 1));
    char *key = malloc((size_t)len + 2);
    int ns = 0;
    for (int off = 0; off < len;) {
        int cl = (int)utf8_len((unsigned char)w[off]);
        if (cl > len - off) cl = len - off;
        s[ns].text = w + off;
        s[ns].n = cl;
        off += cl;
        s[ns].prev = ns - 1;
        s[ns].next = off == len ? -1 : ns + 1;
        ns++;
    }
    heap h = {0};
    for (int i = 1; i < ns; i++) add_bigram(v, s, &h, i - 1, i, key);
    while (h.n > 0) {
        bigram b = heap_pop(&h);
        sym *l = &s[b.left], *r = &s[b.right];
        if (l->n == 0 || r->n == 0 || l->n + r->n != b.size) continue;
        l->n += r->n;
        r->n = 0;
        l->next = r->next;
        if (r->next >= 0) s[r->next].prev = b.left;
        add_bigram(v, s, &h, l->prev, b.left, key);
        add_bigram(v, s, &h, b.left, l->next, key);
    }
    for (int i = 0; i < ns; i++) {
        if (s[i].n == 0) continue;
        int32_t id = map_get(&v->ids, s[i].text, (size_t)s[i].n);
        if (id >= 0) { emit(o, id); continue; }
        for (int j = 0; j < s[i].n; j++) {
            int32_t b = v->gemma4 ? v->byte_tok[(unsigned char)s[i].text[j]] : map_get(&v->ids, s[i].text + j, 1);
            if (b >= 0) emit(o, b);
        }
    }
    free(h.a);
    free(key);
    free(s);
}

static void plain_gemma4(const ag_vocab *v, const char *text, size_t len, sink *o) {
    size_t spaces = 0;
    for (size_t i = 0; i < len; i++) spaces += text[i] == ' ';
    char *t = malloc(len + 2 * spaces + 1);
    size_t tl = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') { memcpy(t + tl, "\xE2\x96\x81", 3); tl += 3; }
        else t[tl++] = text[i];
    }
    for (size_t at = 0; at < tl;) {
        const int nl = t[at] == '\n';
        size_t end = at;
        while (end < tl && (t[end] == '\n') == nl) end++;
        const int32_t whole = nl ? map_get(&v->ids, t + at, end - at) : -1;
        if (whole >= 0) emit(o, whole);
        else bpe_piece(v, t + at, (int)(end - at), o);
        at = end;
    }
    free(t);
}

static void plain(const ag_vocab *v, const char *text, size_t len, sink *o) {
    if (!len) return;
    if (v->gemma4) { plain_gemma4(v, text, len, o); return; }
    uint32_t *c = malloc(sizeof(uint32_t) * len);
    size_t nc = utf8_decode((const unsigned char *)text, len, c);
    size_t *lens = malloc(sizeof(size_t) * nc);
    size_t np = v->deflt ? split_default(c, nc, lens, v->deflt == 2) : v->deepseek_v3 ? split_deepseek_v3(c, nc, lens) : v->kimi_k2 ? split_kimi_k2(c, nc, lens) : v->deepseek_llm ? split_deepseek_llm(c, nc, lens) : v->gpt2 ? split_gpt2(c, nc, lens, v->gpt2 == 2) : v->gpt4o ? split_gpt4o(c, nc, lens, v->gpt4o == 1, v->gpt4o == 1 ? 3 : 1)
                         : split_qwen(c, nc, lens, v->qwen2 || v->llama3 || v->dbrx ? F_LETTER : (F_LETTER | F_MARK), v->llama3 || v->dbrx ? 3 : 1);
    if (getenv("AG_SAY_PIECES"))
        for (size_t p = 0; p < np; p++) fprintf(stderr, "piece %zu: %zu\n", p, lens[p]);
    char *enc = malloc(nc * 4 * 2 + 1);
    for (size_t p = 0, at = 0; p < np; at += lens[p], p++) {
        size_t el = 0;
        for (size_t i = at; i < at + lens[p]; i++) {
            char u[4];
            size_t ul = utf8_encode(c[i], u);
            for (size_t b = 0; b < ul; b++) {
                unsigned char byte = (unsigned char)u[b];
                memcpy(enc + el, v->byte_enc[byte], v->byte_enc_len[byte]);
                el += v->byte_enc_len[byte];
            }
        }
        const int32_t whole = v->ignore_merges ? map_get(&v->ids, enc, el) : -1;
        if (whole >= 0) emit(o, whole);
        else bpe_piece(v, enc, (int)el, o);
    }
    free(enc);
    free(lens);
    free(c);
}

static int trie_child(const ag_vocab *v, int node, unsigned char c) {
    const uint64_t key = ((uint64_t)node << 8) | c;
    size_t i = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 20) & (v->trie_cap - 1);
    while (v->trie_k[i] != UINT64_MAX) {
        if (v->trie_k[i] == key) return v->trie_v[i];
        i = (i + 1) & (v->trie_cap - 1);
    }
    return -1;
}

static int trie_add(ag_vocab *v, int node, unsigned char c) {
    const uint64_t key = ((uint64_t)node << 8) | c;
    size_t i = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 20) & (v->trie_cap - 1);
    while (v->trie_k[i] != UINT64_MAX) {
        if (v->trie_k[i] == key) return v->trie_v[i];
        i = (i + 1) & (v->trie_cap - 1);
    }
    if (v->n_nodes == v->cap_nodes) v->node_tok = realloc(v->node_tok, sizeof(int32_t) * (size_t)(v->cap_nodes *= 2));
    v->node_tok[v->n_nodes] = -1;
    v->trie_k[i] = key, v->trie_v[i] = v->n_nodes;
    return v->n_nodes++;
}

static void ugm_build(ag_vocab *v) {
    size_t total = 0;
    for (int i = 0; i < v->n; i++) total += v->len[i];
    v->trie_cap = 1;
    while (v->trie_cap < total * 2 + 16) v->trie_cap <<= 1;
    v->trie_k = malloc(sizeof(uint64_t) * v->trie_cap);
    v->trie_v = malloc(sizeof(int32_t) * v->trie_cap);
    for (size_t i = 0; i < v->trie_cap; i++) v->trie_k[i] = UINT64_MAX;
    v->cap_nodes = 1024, v->n_nodes = 1;
    v->node_tok = malloc(sizeof(int32_t) * (size_t)v->cap_nodes);
    v->node_tok[0] = -1;
    float lo = 3.4e38f;
    v->user_defined = malloc(sizeof(int32_t) * (size_t)(v->n ? v->n : 1));
    for (int id = 0; id < v->n; id++) {
        const int normal = v->type[id] == 1, user = v->type[id] == TT_USER_DEFINED, unused = v->type[id] == 5;
        if (normal && v->scores && v->scores[id] < lo) lo = v->scores[id];
        if (normal || user || unused) {
            int node = 0;
            for (uint32_t k = 0; k < v->len[id]; k++) node = trie_add(v, node, (unsigned char)v->text[id][k]);
            v->node_tok[node] = id;
        }
        if (user) v->user_defined[v->n_user++] = id;
    }
    v->unk_score = (double)lo - 10.0;
}

static int pb_varint(const unsigned char **p, const unsigned char *end, uint64_t *v) {
    uint64_t r = 0;
    for (int sh = 0; *p < end && sh < 64; sh += 7) {
        const unsigned char b = *(*p)++;
        r |= (uint64_t)(b & 0x7f) << sh;
        if (!(b & 0x80)) { *v = r; return 0; }
    }
    return -1;
}

typedef struct { uint32_t field, wire; uint64_t v; const unsigned char *b; size_t n; } pb_field;

static int pb_next(const unsigned char **p, const unsigned char *end, pb_field *f) {
    uint64_t key;
    if (pb_varint(p, end, &key)) return -1;
    f->field = (uint32_t)(key >> 3), f->wire = (uint32_t)(key & 7), f->b = NULL, f->n = 0, f->v = 0;
    switch (f->wire) {
    case 0: return pb_varint(p, end, &f->v);
    case 1: if (end - *p < 8) return -1; f->b = *p, f->n = 8, *p += 8; return 0;
    case 2: if (pb_varint(p, end, &f->v) || f->v > (uint64_t)(end - *p)) return -1; f->b = *p, f->n = (size_t)f->v, *p += f->n; return 0;
    case 5: if (end - *p < 4) return -1; f->b = *p, f->n = 4, *p += 4; return 0;
    default: return -1;
    }
}

static ag_vocab *spiece_parse(unsigned char *buf, size_t fl, const char *path, char *why, size_t why_len);

ag_vocab *ag_vocab_spiece(const char *path, char *why, size_t why_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { ag_say(why, why_len, "%s could not be opened", path); return NULL; }
    fseek(fp, 0, SEEK_END);
    const long fl = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    unsigned char *buf = fl > 0 ? malloc((size_t)fl) : NULL;
    if (!buf || fread(buf, 1, (size_t)fl, fp) != (size_t)fl) { fclose(fp); free(buf); ag_say(why, why_len, "%s could not be read", path); return NULL; }
    fclose(fp);
    return spiece_parse(buf, (size_t)fl, path, why, why_len);
}

ag_vocab *ag_vocab_spiece_bytes(const void *data, size_t n, const char *name, char *why, size_t why_len) {
    unsigned char *buf = n ? malloc(n) : NULL;
    if (!buf) { ag_say(why, why_len, "%s is empty", name); return NULL; }
    memcpy(buf, data, n);
    return spiece_parse(buf, n, name, why, why_len);
}

static ag_vocab *spiece_parse(unsigned char *buf, size_t fl, const char *path, char *why, size_t why_len) {
    const unsigned char *end = buf + fl, *p;
    pb_field f, g;
    int n = 0;
    size_t bytes = 0;
    for (p = buf; p < end;) {
        if (pb_next(&p, end, &f)) goto bad;
        if (f.field != 1 || f.wire != 2) continue;
        n++;
        for (const unsigned char *q = f.b; q < f.b + f.n;) {
            if (pb_next(&q, f.b + f.n, &g)) goto bad;
            if (g.field == 1 && g.wire == 2) bytes += g.n + 1;
        }
    }
    if (!n) goto bad;
    ag_vocab *v = calloc(1, sizeof(*v));
    v->own_file = buf;
    v->n = n;
    v->text = calloc((size_t)n, sizeof(*v->text));
    v->len = calloc((size_t)n, sizeof(*v->len));
    v->type = calloc((size_t)n, sizeof(*v->type));
    v->own_scores = calloc((size_t)n, sizeof(float));
    v->own_text = malloc(bytes + 1);
    v->scores = v->own_scores;
    v->ugm = 1, v->add_space_prefix = 1, v->remove_extra_ws = 1, v->escape_ws = 1;
    int64_t unk = 0, eos = 2, kind = 1;
    size_t at = 0;
    int i = 0;
    for (p = buf; p < end;) {
        if (pb_next(&p, end, &f)) goto bad_v;
        if (f.wire != 2) continue;
        const unsigned char *q = f.b, *qe = f.b + f.n;
        if (f.field == 1) {
            v->text[i] = v->own_text + at, v->type[i] = 1;
            v->own_text[at] = 0;
            while (q < qe) {
                if (pb_next(&q, qe, &g)) goto bad_v;
                if (g.field == 1 && g.wire == 2) memcpy(v->own_text + at, g.b, g.n), v->own_text[at + g.n] = 0, v->len[i] = (uint32_t)g.n;
                else if (g.field == 2 && g.wire == 5) memcpy(&v->own_scores[i], g.b, 4);
                else if (g.field == 3 && g.wire == 0) v->type[i] = (int32_t)g.v;
            }
            at += v->len[i] + 1;
            i++;
        } else if (f.field == 2) {
            while (q < qe) {
                if (pb_next(&q, qe, &g)) goto bad_v;
                if (g.wire != 0) continue;
                if (g.field == 3) kind = (int64_t)g.v;
                else if (g.field == 35) v->byte_fallback = g.v != 0;
                else if (g.field == 40) unk = (int64_t)g.v;
                else if (g.field == 42) eos = (int64_t)g.v;
            }
        } else if (f.field == 3) {
            while (q < qe) {
                if (pb_next(&q, qe, &g)) goto bad_v;
                if (g.field == 2 && g.wire == 2 && g.n > 4) {
                    uint32_t blob;
                    memcpy(&blob, g.b, 4);
                    if ((size_t)blob + 4 > g.n) goto bad_v;
                    v->xcda = (const uint32_t *)(const void *)(g.b + 4), v->xcda_n = blob / 4;
                    v->repl = (const char *)g.b + 4 + blob, v->repl_n = g.n - 4 - blob;
                } else if (g.field == 3 && g.wire == 0) v->add_space_prefix = g.v != 0;
                else if (g.field == 4 && g.wire == 0) v->remove_extra_ws = g.v != 0;
                else if (g.field == 5 && g.wire == 0) v->escape_ws = g.v != 0;
            }
        }
    }
    if (kind != 1 && kind != 2) {
        ag_vocab_free(v);
        ag_say(why, why_len, "%s is a SentencePiece model of kind %lld, neither a unigram nor BPE", path, (long long)kind);
        return NULL;
    }
    v->unk = unk >= 0 && unk < n ? (int32_t)unk : -1;
    v->eos = eos >= 0 && eos < n ? (int32_t)eos : -1;
    v->bos = v->sep = -1;
    v->eog = calloc((size_t)n, 1);
    if (v->eos >= 0) v->eog[v->eos] = 1;
    vocab_index(v);
    for (int k = 0; k < v->n; k++)
        if ((int)v->len[k] > v->max_len) v->max_len = (int)v->len[k];
    if (kind == 1) { ugm_build(v); return v; }
    v->ugm = 0, v->spm_bpe = 1;
    v->user_defined = malloc(sizeof(int32_t) * (size_t)v->n);
    for (int b = 0; b < 256; b++) v->byte_tok[b] = v->unk;
    for (int k = 0; k < v->n; k++) {
        if (v->type[k] == TT_USER_DEFINED) v->user_defined[v->n_user++] = k;
        unsigned b;
        char tail;
        if (v->type[k] == 6 && v->len[k] == 6 && sscanf(v->text[k], "<0x%2X%c", &b, &tail) == 2 && tail == '>') v->byte_tok[b & 255] = k;
    }
    return v;
bad_v:
    ag_vocab_free(v);
    ag_say(why, why_len, "%s is not a SentencePiece model as its protobuf is written", path);
    return NULL;
bad:
    free(buf);
    ag_say(why, why_len, "%s is not a SentencePiece model as its protobuf is written", path);
    return NULL;
}

int32_t ag_vocab_eos(const ag_vocab *v) { return v->eos; }

static uint32_t xcda_node(const ag_vocab *v, size_t i) { return i < v->xcda_n ? v->xcda[i] : 0; }
static uint32_t xcda_base(const ag_vocab *v, size_t i) { const uint32_t p = xcda_node(v, i); return (p >> 10) << ((p & (1U << 9)) >> 6); }
static uint32_t xcda_lcheck(const ag_vocab *v, size_t i) { return xcda_node(v, i) & ((1U << 31) | 0xff); }
static int xcda_leaf(const ag_vocab *v, size_t i) { return (xcda_node(v, i) >> 8) & 1; }
static uint32_t xcda_value(const ag_vocab *v, size_t i) { return xcda_node(v, i) & ((1U << 31) - 1); }

static const char *ugm_prefix(const ag_vocab *v, const char *in, size_t n, size_t off, size_t *out_len, size_t *took) {
    if (off == n) { *out_len = 0, *took = 0; return in + off; }
    size_t best_user = 0;
    for (int u = 0; u < v->n_user; u++) {
        const int32_t id = v->user_defined[u];
        if (v->len[id] > best_user && v->len[id] <= n - off && !memcmp(in + off, v->text[id], v->len[id])) best_user = v->len[id];
    }
    if (best_user) { *out_len = best_user, *took = best_user; return in + off; }
    size_t longest = 0, at = 0;
    if (v->xcda_n) {
        uint32_t node = xcda_base(v, 0);
        for (size_t p = off; p < n; p++) {
            const unsigned char c = (unsigned char)in[p];
            if (!c) break;
            node ^= c;
            if (xcda_lcheck(v, node) != c) break;
            const int leaf = xcda_leaf(v, node);
            node ^= xcda_base(v, node);
            if (leaf) longest = p - off + 1, at = xcda_value(v, node);
        }
    }
    if (longest && at < v->repl_n) {
        size_t rl = 0;
        while (at + rl < v->repl_n && v->repl[at + rl]) rl++;
        *out_len = rl, *took = longest;
        return v->repl + at;
    }
    uint32_t cp;
    const size_t k = utf8_decode_one((const unsigned char *)in + off, n - off, &cp);
    if (cp == 0xFFFD && k == 1) { *out_len = 3, *took = 1; return "\xEF\xBF\xBD"; }
    *out_len = k, *took = k;
    return in + off;
}

static void ugm_plain(const ag_vocab *v, const char *text, size_t len, sink *o) {
    size_t cap = len * 3 + 64;
    char *norm = malloc(cap);
    size_t nl = 0;
    int prepended = 0, in_word = 0;
    for (size_t off = 0; off < len;) {
        size_t rl, took;
        const char *r = ugm_prefix(v, text, len, off, &rl, &took);
        if (nl + rl * 4 + 8 > cap) norm = realloc(norm, cap = (nl + rl * 4 + 8) * 2);
        for (size_t i = 0; i < rl; i++) {
            const char c = r[i];
            if (c != ' ') {
                if (!in_word) {
                    in_word = 1;
                    if ((v->add_space_prefix && !prepended) || v->remove_extra_ws) { memcpy(norm + nl, "\xE2\x96\x81", 3), nl += 3; prepended = 1; }
                }
                norm[nl++] = c;
            } else {
                in_word = 0;
                if (!v->remove_extra_ws) memcpy(norm + nl, "\xE2\x96\x81", 3), nl += 3;
            }
        }
        if (!took) break;
        off += took;
    }
    if (!nl) { free(norm); return; }
    typedef struct { int32_t id; size_t from; double score; } best_t;
    best_t *b = malloc(sizeof(best_t) * (nl + 1));
    for (size_t i = 0; i <= nl; i++) b[i] = (best_t){v->unk, 0, -1e308};
    b[0].score = 0;
    for (size_t off = 0; off < nl;) {
        size_t cu = utf8_len((unsigned char)norm[off]);
        if (cu > nl - off) cu = nl - off;
        int whole = 0;
        int node = 0;
        for (size_t p = off; p < nl; p++) {
            node = trie_child(v, node, (unsigned char)norm[p]);
            if (node < 0) break;
            const int32_t id = v->node_tok[node];
            if (id >= 0) {
                if (p + 1 - off == cu) whole = 1;
                const double s = b[off].score + (v->type[id] == TT_USER_DEFINED ? 0.0 : (double)v->scores[id]);
                if (s > b[p + 1].score) b[p + 1] = (best_t){id, off, s};
            }
        }
        if (!whole) {
            const double s = b[off].score + v->unk_score;
            if (s > b[off + cu].score) b[off + cu] = (best_t){v->unk, off, s};
        }
        off += cu;
    }
    int32_t *rev = malloc(sizeof(int32_t) * (nl + 1));
    int k = 0, prev_unk = 0;
    for (size_t at = nl;;) {
        const int unk = b[at].id == v->unk;
        if (!(prev_unk && unk)) rev[k++] = b[at].id;
        if (b[at].from == 0) break;
        prev_unk = unk;
        at = b[at].from;
    }
    while (k > 0) emit(o, rev[--k]);
    free(rev);
    free(b);
    free(norm);
}

static int is_chinese(uint32_t c) {
    return (c >= 0x04E00 && c <= 0x09FFF) || (c >= 0x03400 && c <= 0x04DBF) || (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F) ||
           (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B920 && c <= 0x2CEAF) || (c >= 0x0F900 && c <= 0x0FAFF) || (c >= 0x2F800 && c <= 0x2FA1F) ||
           (c >= 0x03000 && c <= 0x0303F) || (c >= 0x0FF00 && c <= 0x0FFEF);
}

static void wpm_word(const ag_vocab *v, const char *w, size_t wl, sink *o) {
    if (!wl) return;
    char *w1 = malloc(wl + 4);
    memcpy(w1, "\xE2\x96\x81", 3);
    memcpy(w1 + 3, w, wl);
    const int n = (int)wl + 3, before = o->n;
    for (int i = 0; i < n; ++i) {
        int match = 0;
        for (int j = n < i + v->max_len + 1 ? n : i + v->max_len + 1; j > i; j--) {
            const int32_t id = map_get(&v->ids, w1 + i, (size_t)(j - i));
            if (id >= 0) { emit(o, id); match = 1; i = j - 1; break; }
        }
        if (!match) { o->n = before; break; }
    }
    if (o->n == before) emit(o, v->unk);
    free(w1);
}

static void wpm_plain(const ag_vocab *v, const char *text, size_t len, sink *o) {
    if (!len) return;
    uint32_t *c = malloc(sizeof(uint32_t) * len);
    const size_t nc = utf8_decode((const unsigned char *)text, len, c);
    char *word = malloc(nc * 4 + 1);
    size_t wl = 0;
    for (size_t i = 0; i < nc; i++) {
        uint32_t cpt = v->strip_accents ? cpt_nfd(c[i]) : c[i];
        const unsigned fl = cpt_flags(cpt);
        if (fl & F_SPACE) { wpm_word(v, word, wl, o); wl = 0; continue; }
        if (cpt == 0 || cpt == 0xFFFD || (fl & F_CONTROL)) continue;
        if (v->strip_accents && (fl & F_MARK)) continue;
        char u[4];
        const size_t ul = utf8_encode(v->lowercase ? cpt_lower(cpt) : cpt, u);
        if ((fl & F_PUNCT) || (cpt < 0x7F && (fl & F_SYMBOL)) || is_chinese(cpt)) {
            wpm_word(v, word, wl, o);
            wpm_word(v, u, ul, o);
            wl = 0;
        } else {
            memcpy(word + wl, u, ul), wl += ul;
        }
    }
    wpm_word(v, word, wl, o);
    free(word);
    free(c);
}

typedef struct { int prev, next, frozen; const char *text; int n; } ssym;
typedef struct { int left, right, size; float score; } sbigram;
typedef struct { sbigram *a; int n, cap; } sheap;
typedef struct { const char *text; int n, left; } smerge;

static int sb_before(const sbigram *x, const sbigram *y) { return x->score > y->score || (x->score == y->score && x->left < y->left); }

static void sheap_push(sheap *h, sbigram b) {
    if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 64; h->a = realloc(h->a, sizeof(sbigram) * (size_t)h->cap); }
    int i = h->n++;
    h->a[i] = b;
    while (i > 0 && sb_before(&h->a[i], &h->a[(i - 1) / 2])) {
        sbigram t = h->a[i]; h->a[i] = h->a[(i - 1) / 2]; h->a[(i - 1) / 2] = t;
        i = (i - 1) / 2;
    }
}

static sbigram sheap_pop(sheap *h) {
    sbigram top = h->a[0];
    h->a[0] = h->a[--h->n];
    for (int i = 0;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < h->n && sb_before(&h->a[l], &h->a[m])) m = l;
        if (r < h->n && sb_before(&h->a[r], &h->a[m])) m = r;
        if (m == i) break;
        sbigram t = h->a[i]; h->a[i] = h->a[m]; h->a[m] = t;
        i = m;
    }
    return top;
}

static int32_t spm_piece(const ag_vocab *v, const char *s, size_t n) {
    const int32_t id = map_get(&v->ids, s, n);
    return id >= 0 && (v->type[id] == 1 || v->type[id] == TT_USER_DEFINED || v->type[id] == 5) ? id : -1;
}

static void spm_pair(const ag_vocab *v, const ssym *s, sheap *h, int left, int right) {
    if (left < 0 || right < 0 || s[left].frozen || s[right].frozen) return;
    const int32_t id = spm_piece(v, s[left].text, (size_t)(s[left].n + s[right].n));
    if (id >= 0) sheap_push(h, (sbigram){left, right, s[left].n + s[right].n, v->scores[id]});
}

static void spm_emit(const ag_vocab *v, const smerge *mg, int nmg, const char *t, int n, sink *o) {
    const int32_t id = spm_piece(v, t, (size_t)n);
    if (id >= 0 && v->type[id] == 5) {
        for (int k = nmg - 1; k >= 0; k--)
            if (mg[k].n == n && !memcmp(mg[k].text, t, (size_t)n)) {
                spm_emit(v, mg, nmg, t, mg[k].left, o);
                spm_emit(v, mg, nmg, t + mg[k].left, n - mg[k].left, o);
                return;
            }
    }
    if (id >= 0) { emit(o, id); return; }
    if (!v->byte_fallback) { emit(o, v->unk); return; }
    for (int j = 0; j < n; j++) emit(o, v->byte_tok[(unsigned char)t[j]]);
}

static void spm_llama_plain(const ag_vocab *v, const char *text, size_t len, int space_first, sink *o) {
    if (!len && !space_first) return;
    char *t = malloc(len * 3 + 4);
    size_t tl = 0;
    if (space_first) memcpy(t, "\xE2\x96\x81", 3), tl = 3;
    for (size_t i = 0; i < len; i++)
        if (text[i] == ' ') memcpy(t + tl, "\xE2\x96\x81", 3), tl += 3;
        else t[tl++] = text[i];
    ssym *s = malloc(sizeof(ssym) * (tl ? tl : 1));
    int ns = 0;
    for (size_t at = 0; at < tl;) {
        size_t n = utf8_len((unsigned char)t[at]);
        if (n > tl - at) n = tl - at;
        s[ns] = (ssym){ns - 1, at + n >= tl ? -1 : ns + 1, 0, t + at, (int)n};
        at += n, ns++;
    }
    sheap h = {0};
#define PAIR(l, r) do { if ((l) >= 0 && (r) >= 0) { const int32_t id_ = map_get(&v->ids, s[l].text, (size_t)(s[l].n + s[r].n)); \
                         if (id_ >= 0) sheap_push(&h, (sbigram){(l), (r), s[l].n + s[r].n, v->scores[id_]}); } } while (0)
    for (int i = 1; i < ns; i++) PAIR(i - 1, i);
    while (h.n > 0) {
        const sbigram b = sheap_pop(&h);
        ssym *l = &s[b.left], *r = &s[b.right];
        if (!l->n || !r->n || l->n + r->n != b.size) continue;
        l->n += r->n, r->n = 0;
        l->next = r->next;
        if (r->next >= 0) s[r->next].prev = b.left;
        PAIR(l->prev, b.left);
        PAIR(b.left, l->next);
    }
#undef PAIR
    for (int i = 0; i >= 0 && i < ns; i = s[i].next) {
        const int32_t id = map_get(&v->ids, s[i].text, (size_t)s[i].n);
        if (id >= 0) { emit(o, id); continue; }
        for (int j = 0; j < s[i].n; j++) emit(o, v->byte_tok[(unsigned char)s[i].text[j]]);
    }
    free(h.a), free(s), free(t);
}

static void spm_bpe_plain(const ag_vocab *v, const char *text, size_t len, sink *o) {
    if (!len) return;
    char *t = malloc(len * 3 + 1);
    size_t tl = 0;
    for (size_t i = 0; i < len;) {
        const unsigned char b = (unsigned char)text[i];
        size_t cl = utf8_len(b), ok = cl <= len - i && (cl > 1 || b < 0x80);
        for (size_t k = 1; ok && k < cl; k++) ok = ((unsigned char)text[i + k] & 0xC0) == 0x80;
        if (!ok) { memcpy(t + tl, "\xEF\xBF\xBD", 3), tl += 3, i++; continue; }
        if (b == ' ' && v->escape_ws) memcpy(t + tl, "\xE2\x96\x81", 3), tl += 3;
        else memcpy(t + tl, text + i, cl), tl += cl;
        i += cl;
    }
    ssym *s = malloc(sizeof(ssym) * (tl ? tl : 1));
    int ns = 0;
    for (size_t at = 0; at < tl;) {
        int n = 0, frozen = 0;
        for (int u = 0; u < v->n_user; u++) {
            const int32_t id = v->user_defined[u];
            if ((int)v->len[id] > n && v->len[id] <= tl - at && !memcmp(t + at, v->text[id], v->len[id])) n = (int)v->len[id], frozen = 1;
        }
        if (!frozen) n = (int)utf8_len((unsigned char)t[at]);
        s[ns] = (ssym){ns - 1, at + (size_t)n >= tl ? -1 : ns + 1, frozen, t + at, n};
        at += (size_t)n, ns++;
    }
    sheap h = {0};
    smerge *mg = NULL;
    int nmg = 0, cmg = 0;
    for (int i = 1; i < ns; i++) spm_pair(v, s, &h, i - 1, i);
    while (h.n > 0) {
        const sbigram b = sheap_pop(&h);
        ssym *l = &s[b.left], *r = &s[b.right];
        if (!l->n || !r->n || l->n + r->n != b.size) continue;
        const int32_t id = spm_piece(v, l->text, (size_t)b.size);
        if (id >= 0 && v->type[id] == 5) {
            if (nmg == cmg) cmg = cmg ? cmg * 2 : 16, mg = realloc(mg, sizeof(smerge) * (size_t)cmg);
            mg[nmg++] = (smerge){l->text, b.size, l->n};
        }
        l->n += r->n, r->n = 0;
        l->next = r->next;
        if (r->next >= 0) s[r->next].prev = b.left;
        spm_pair(v, s, &h, l->prev, b.left);
        spm_pair(v, s, &h, b.left, l->next);
    }
    for (int i = 0; i >= 0 && i < ns; i = s[i].next) spm_emit(v, mg, nmg, s[i].text, s[i].n, o);
    free(mg);
    free(h.a);
    free(s);
    free(t);
}

typedef struct { size_t off, len; int32_t id; } frag;

int ag_tokenize(const ag_model *m, const char *text, size_t len, int special, int32_t *out, int max, char *why, size_t why_len) {
    if (!m->vocab) { ag_say(why, why_len, "the model has no tokenizer"); return -1; }
    return ag_vocab_tokenize(m->vocab, text, len, special, out, max);
}

int ag_vocab_tokenize(const ag_vocab *v, const char *text, size_t len, int special, int32_t *out, int max) {
    if (v->spm_bpe) {
        sink o = {out, max, 0};
        spm_bpe_plain(v, text, len, &o);
        return o.n;
    }
    size_t cap = 16, nf = 1;
    frag *f = malloc(sizeof(frag) * cap);
    f[0].off = 0, f[0].len = len, f[0].id = -1;
    for (int si = 0; si < v->n_special && len; si++) {
        int32_t id = v->special[si];
        if (!special && (v->type[id] == TT_CONTROL || v->type[id] == TT_UNKNOWN)) continue;
        const char *t = v->text[id];
        size_t tl = v->len[id];
        if (!tl) continue;
        size_t i = 0;
        while (i < nf) {
            const char *at = f[i].id < 0 ? memmem(text + f[i].off, f[i].len, t, tl) : NULL;
            if (!at) { i++; continue; }
            size_t start = f[i].off, end = f[i].off + f[i].len, hit = (size_t)(at - text);
            frag repl[3];
            size_t nr = 0;
            if (hit > start) repl[nr++] = (frag){start, hit - start, -1};
            repl[nr++] = (frag){hit, tl, id};
            int after = hit + tl < end;
            if (after) repl[nr++] = (frag){hit + tl, end - hit - tl, -1};
            if (nf + nr > cap) { while (nf + nr > cap) cap *= 2; f = realloc(f, sizeof(frag) * cap); }
            memmove(f + i + nr, f + i + 1, sizeof(frag) * (nf - i - 1));
            memcpy(f + i, repl, sizeof(frag) * nr);
            nf += nr - 1;
            i += after ? nr - 1 : nr;
        }
    }
    sink o = {out, max, 0};
    int prev_special = 1;
    for (size_t i = 0; i < nf; i++) {
        if (f[i].id >= 0) emit(&o, f[i].id), prev_special = 1;
        else if (v->spm_llama) spm_llama_plain(v, text + f[i].off, f[i].len, v->add_space_prefix && prev_special, &o), prev_special = 0;
        else if (v->wpm) wpm_plain(v, text + f[i].off, f[i].len, &o);
        else if (v->ugm) ugm_plain(v, text + f[i].off, f[i].len, &o);
        else plain(v, text + f[i].off, f[i].len, &o);
    }
    free(f);
    return o.n;
}

int ag_token_type(const ag_model *m, int32_t id, const char **text, size_t *len) {
    const ag_vocab *v = m->vocab;
    if (!v || id < 0 || id >= v->n) return -1;
    if (text) *text = v->text[id];
    if (len) *len = v->len[id];
    return v->type[id];
}

int ag_token_piece(const ag_model *m, int32_t id, int special, char *buf, size_t len) {
    const ag_vocab *v = m->vocab;
    if (!v || id < 0 || id >= v->n) return -1;
    const char *t = v->text[id];
    size_t tl = v->len[id], n = 0;
    if (v->type[id] == TT_CONTROL || v->type[id] == TT_UNKNOWN) {
        if (!special) return 0;
        if (len) memcpy(buf, t, tl < len ? tl : len);
        return (int)tl;
    }
    if (v->type[id] == TT_USER_DEFINED) {
        if (len) memcpy(buf, t, tl < len ? tl : len);
        return (int)tl;
    }
    if (v->type[id] != 1 && v->type[id] != 6) return 0;
    if (v->gemma4 || v->spm_llama) {
        if (v->type[id] == 6 && tl == 6) {
            if (len) buf[0] = (char)strtol(t + 3, NULL, 16);
            return 1;
        }
        for (size_t i = 0; i < tl;) {
            if (i + 3 <= tl && !memcmp(t + i, "\xE2\x96\x81", 3)) { if (n < len) buf[n] = ' '; n++; i += 3; continue; }
            if (n < len) buf[n] = t[i];
            n++, i++;
        }
        return (int)n;
    }
    uint32_t *c = malloc(sizeof(uint32_t) * (tl ? tl : 1));
    size_t nc = utf8_decode((const unsigned char *)t, tl, c);
    for (size_t i = 0; i < nc; i++) {
        int b = c[i] < 324 ? v->byte_dec[c[i]] : -1;
        if (b >= 0) { if (n < len) buf[n] = (char)b; n++; continue; }
        char u[4];
        size_t ul = utf8_encode(c[i], u);
        for (size_t j = 0; j < ul; j++) { if (n < len) buf[n] = u[j]; n++; }
    }
    free(c);
    return (int)n;
}

int32_t ag_token_bos_added(const ag_model *m) {
    const ag_vocab *v = m->vocab;
    return v && v->add_bos && v->bos >= 0 ? v->bos : -1;
}

int32_t ag_token_eos_added(const ag_model *m) {
    const ag_vocab *v = m->vocab;
    return v && v->add_eos && v->eos >= 0 ? v->eos : -1;
}

int ag_tokenize_add(const ag_model *m, const char *text, size_t len, int32_t *out, int max, char *why, size_t why_len) {
    const ag_vocab *v = m->vocab;
    if (!v) { ag_say(why, why_len, "the model has no tokenizer"); return -1; }
    int n = 0;
    if (v->add_bos && v->bos >= 0) { if (n < max) out[n] = v->bos; n++; }
    const int k = ag_tokenize(m, text, len, 1, out ? out + (n < max ? n : max) : NULL, n < max ? max - n : 0, why, why_len);
    if (k < 0) return -1;
    n += k;
    if (v->add_eos && v->eos >= 0) { if (n < max) out[n] = v->eos; n++; }
    if (v->add_sep && v->sep >= 0) { if (n < max) out[n] = v->sep; n++; }
    return n;
}
