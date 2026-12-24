#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "model_internal.h"
#include "aigearbox/decide.h"
#include "aigearbox/vision.h"
#include "aigearbox/embed.h"
#include "card_ram.h"
#include "card_share.h"

#define AG_GRAPH_NODES 16384
#define AG_KV_PAD 256
#define AG_BATCH 2048
#define AG_CHECKPOINT_MIN_STEP 8192
size_t ag_card_room(void) {
    const char *e = getenv("AG_CARD_ROOM_MIB");
    return e && *e ? (size_t)atol(e) << 20 : (size_t)256 << 20;
}
#define AG_CARD_ROOM ag_card_room()
#define GiB(x) ((double)(x) / (1 << 30))

size_t ag_check_card_extra = 0;
size_t ag_check_memory_extra = 0;
int ag_check_on_nvme = -1;
size_t ag_card_others = 0;

int ag_card_on_wsl(void) { return access("/dev/dxg", F_OK) == 0; }

static const ag_family *families[] = {&ag_family_qwen35moe, &ag_family_qwen35, &ag_family_clef, &ag_family_qwen3next, &ag_family_sensenova_loop, &ag_family_gemma4, &ag_family_qwen3vl, &ag_family_qwen2vl, &ag_family_qwen25vl, &ag_family_qwen4exp, &ag_family_llama, &ag_family_qwen2, &ag_family_qwen3, &ag_family_qwen3moe, &ag_family_gemma, &ag_family_gemma2, &ag_family_gemma3, &ag_family_gemma3n, &ag_family_phi3, &ag_family_granite, &ag_family_granitemoe, &ag_family_gptoss, &ag_family_mistral3, &ag_family_llama4, &ag_family_olmo2, &ag_family_smollm3, &ag_family_starcoder2, &ag_family_command_r, &ag_family_cohere2, &ag_family_deepseek2, &ag_family_deepseekocr, &ag_family_deepseek2ocr, &ag_family_glm4moelite, &ag_family_olmoe, &ag_family_granitehybrid, &ag_family_glm4, &ag_family_chatglm, &ag_family_starcoder, &ag_family_exaone, &ag_family_phi2, &ag_family_stablelm, &ag_family_falcon, &ag_family_internlm2, &ag_family_lfm2, &ag_family_lfm2moe, &ag_family_lfm3, &ag_family_nemotron_h, &ag_family_nemotron_h_moe, &ag_family_nemotron_h_omni, &ag_family_olmo3, &ag_family_nemotron, &ag_family_inkling2, &ag_family_inkling2_loop, &ag_family_dory2};

int ag_swa_cells(const ag_model *m, int n_ctx) {
    if (m->hp.n_swa <= 0) return 0;
    const int w = (m->hp.n_swa + AG_UBATCH + AG_BLOCK - 1) / AG_BLOCK * AG_BLOCK;
    return w < n_ctx ? w : n_ctx;
}

int ag_ubatch_for(const ag_model *m, int n_mem) {
    const char *e = getenv("AG_UBATCH_MOE");
    const int want = e && *e ? atoi(e) : AG_UBATCH_MOE;
    if (want <= AG_UBATCH || n_mem <= 0 || m->hp.n_swa > 0) return AG_UBATCH;
    return want > AG_UBATCH_MOST ? AG_UBATCH_MOST : want / AG_UBATCH * AG_UBATCH;
}

enum ggml_type ag_kv_type(const ag_session *s, int64_t head_dim) {
    return s->m->kv_bits == 16 || head_dim % ggml_blck_size(GGML_TYPE_Q8_0) ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
}

int ag_layer_ring(const ag_session *s, int il) { return s->swa_cells > 0 && il < s->m->hp.n_layer && s->m->layers[il].swa && s->k[il]; }

static int swa_masked(const ag_hparams *hp, int p0, int p1) {
    if (hp->swa_chunked) return p0 < (p1 / hp->n_swa) * hp->n_swa;
    return p1 - p0 >= hp->n_swa;
}

static void ring_place(ag_session *s, int sl, int past, int n, int *out) {
    const int W = s->swa_cells;
    int *pos = s->swa_pos + (size_t)sl * W;
    int used = 0, pmax = -1;
    for (int c = 0; c < W; c++)
        if (pos[c] >= 0) { used++; if (pos[c] > pmax) pmax = pos[c]; }
    int head = s->swa_head[sl], got = 0, tested = 0;
    if (head > used + 2 * n) head = 0;
    while (got < n && tested < W + n) {
        if (head + 1 > W) { tested += W - head; head = 0; continue; }
        const int c = head++;
        tested++;
        if (pos[c] < 0 || swa_masked(&s->m->hp, pos[c], pmax + 1)) out[got++] = c;
    }
    int max_rm = -1;
    for (int i = 0; i < got; i++) {
        if (pos[out[i]] > max_rm) max_rm = pos[out[i]];
        pos[out[i]] = past + i;
    }
    if (max_rm >= 0) {
        int pmin = -1;
        for (int c = 0; c < W; c++)
            if (pos[c] >= 0 && (pmin < 0 || pos[c] < pmin)) pmin = pos[c];
        if (pmin >= 0 && pmin <= max_rm)
            for (int c = 0; c < W; c++)
                if (pos[c] >= pmin && pos[c] <= max_rm) pos[c] = -1;
    }
    if (got > 0) s->swa_head[sl] = out[got - 1] + 1;
}

static void ring_cut(ag_session *s, int sl, int n) {
    if (!s->swa_pos) return;
    const int W = s->swa_cells;
    int *pos = s->swa_pos + (size_t)sl * W, first = -1;
    for (int c = 0; c < W; c++)
        if (pos[c] >= n) { pos[c] = -1; if (first < 0) first = c; }
    if (first >= 0 && first < s->swa_head[sl]) s->swa_head[sl] = first;
}

static int ring_used_top(const ag_session *s, int sl) {
    const int *pos = s->swa_pos + (size_t)sl * s->swa_cells;
    for (int c = s->swa_cells - 1; c >= 0; c--)
        if (pos[c] >= 0) return c + 1;
    return 0;
}

void ag_say(char *why, size_t why_len, const char *fmt, ...) {
    if (!why || !why_len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, why_len, fmt, ap);
    va_end(ap);
}

static void backends_loaded(void) {
    static int done = 0;
    if (!done) { ggml_backend_load_all(); done = 1; }
}

ggml_backend_dev_t ag_card_dev(int index) {
    backends_loaded();
    int k = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (k++ == index) return d;
    }
    return NULL;
}

int ag_cards(ag_card *out, int max) {
    int k = 0;
    for (ggml_backend_dev_t d; (d = ag_card_dev(k)) != NULL; k++) {
        if (k >= max) continue;
        snprintf(out[k].name, sizeof(out[k].name), "%s", ggml_backend_dev_name(d));
        snprintf(out[k].description, sizeof(out[k].description), "%s", ggml_backend_dev_description(d));
        ggml_backend_dev_memory(d, &out[k].memory_free, &out[k].memory_total);
        out[k].memory_free = out[k].memory_free > ag_card_others ? out[k].memory_free - ag_card_others : 0;
        out[k].compute_major = out[k].compute_minor = out[k].sms = out[k].sm_step = 0;
        out[k].driver[0] = 0;
        ag_card_facts(k, &out[k].compute_major, &out[k].compute_minor, &out[k].sms, &out[k].sm_step, out[k].driver, sizeof(out[k].driver));
    }
    return k;
}

int ag_card_tops(int card, double *tops) {
    *tops = 0;
    if (!ag_card_dev(card)) return -1;
    return ag_card_tops_int8(card, tops);
}

static long long read_number(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char buf[64] = {0};
    long long v = -1;
    if (fgets(buf, sizeof(buf), f) && buf[0] >= '0' && buf[0] <= '9') v = atoll(buf);
    fclose(f);
    return v;
}

int ag_memory(size_t *total, size_t *available) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long t = -1, a = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemTotal: %lld kB", &t) == 1) continue;
        sscanf(line, "MemAvailable: %lld kB", &a);
    }
    fclose(f);
    if (t < 0 || a < 0) return -1;
    t *= 1024, a *= 1024;
    long long lim = read_number("/sys/fs/cgroup/memory.max"), cur = read_number("/sys/fs/cgroup/memory.current");
    if (lim > 0 && lim < t) t = lim;
    if (lim > 0 && cur >= 0) {
        long long files = 0, v;
        if ((f = fopen("/sys/fs/cgroup/memory.stat", "r"))) {
            while (fgets(line, sizeof(line), f))
                if (sscanf(line, "inactive_file %lld", &v) == 1 || sscanf(line, "active_file %lld", &v) == 1) files += v;
            fclose(f);
        }
        if (lim - cur + files < a) a = lim - cur + files;
    }
    if (ag_check_memory_extra) a += (long long)ag_check_memory_extra;
    if (a > t) a = t;
    *total = (size_t)t;
    *available = (size_t)(a > 0 ? a : 0);
    return 0;
}

static int block_is_nvme(const char *sys, int depth) {
    char real[PATH_MAX], dir[PATH_MAX + 16];
    if (depth > 4 || !realpath(sys, real)) return 0;
    if (strstr(real, "/nvme")) return 1;
    for (int up = 0; up < 2; up++) {
        snprintf(dir, sizeof(dir), "%s/slaves", real);
        DIR *d = opendir(dir);
        if (d) {
            int yes = 0;
            for (struct dirent *e; !yes && (e = readdir(d)) != NULL;) {
                if (e->d_name[0] == '.') continue;
                char next[PATH_MAX + 300];
                snprintf(next, sizeof(next), "%s/%s", dir, e->d_name);
                yes = block_is_nvme(next, depth + 1);
            }
            closedir(d);
            return yes;
        }
        char *slash = strrchr(real, '/');
        if (!slash) break;
        *slash = 0;
    }
    return 0;
}

int ag_on_nvme(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    char sys[64];
    snprintf(sys, sizeof(sys), "/sys/dev/block/%u:%u", major(st.st_dev), minor(st.st_dev));
    return block_is_nvme(sys, 0);
}

static int part_path(const char *first, int k, int n, char *out, size_t cap) {
    char want[32];
    snprintf(want, sizeof(want), "-%05d-of-%05d.gguf", k, n);
    const char *one = strstr(first, "-00001-of-");
    if (one) {
        snprintf(out, cap, "%.*s%s", (int)(one - first), first, want);
        return access(out, R_OK) == 0 ? 0 : -1;
    }
    snprintf(out, cap, "%s.part%d", first, k);
    if (access(out, R_OK) == 0) return 0;
    const char *blobs = strstr(first, "/blobs/sha256-");
    if (!blobs) return -1;
    char dir[4200];
    snprintf(dir, sizeof(dir), "%.*s/companions/%s", (int)(blobs - first), first, blobs + 14);
    DIR *d = opendir(dir);
    if (!d) return -1;
    const struct dirent *e;
    int found = -1;
    while (found < 0 && (e = readdir(d))) {
        const size_t ln = strlen(e->d_name), lw = strlen(want);
        if (ln > lw && !strcmp(e->d_name + ln - lw, want)) snprintf(out, cap, "%s/%s", dir, e->d_name), found = access(out, R_OK) == 0 ? 0 : -1;
    }
    closedir(d);
    return found;
}

static void *map_file(const char *path, size_t *len, char *why, size_t why_len) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        ag_say(why, why_len, "%s could not be opened: %s", path, strerror(errno));
        if (fd >= 0) close(fd);
        return NULL;
    }
    *len = (size_t)st.st_size;
    void *p = mmap(NULL, *len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { ag_say(why, why_len, "%s could not be mapped: %s", path, strerror(errno)); return NULL; }
    return p;
}

static int parts_join(ag_model *m, const char *path, int n, char *why, size_t why_len) {
    if (n > AG_PARTS) { ag_say(why, why_len, "%s is in %d parts, more than the %d AIGearbox takes", path, n, AG_PARTS); return -1; }
    struct gguf_context *g[AG_PARTS] = {0};
    struct ggml_context *meta[AG_PARTS] = {0};
    size_t total = (size_t)gguf_get_n_tensors(m->gguf);
    int rc = -1;
    for (int k = 2; k <= n; k++) {
        char pp[4600];
        if (part_path(path, k, n, pp, sizeof(pp)) != 0) { ag_say(why, why_len, "%s is part 1 of %d and its part %d is not beside it", path, n, k); goto done; }
        struct gguf_init_params gp = {true, &meta[k - 1]};
        if (!(g[k - 1] = gguf_init_from_file(pp, gp))) { ag_say(why, why_len, "%s is not a GGUF file ggml can read", pp); goto done; }
        total += (size_t)gguf_get_n_tensors(g[k - 1]);
        if (!(m->part_map[k - 1] = map_file(pp, &m->part_len[k - 1], why, why_len))) goto done;
        m->part_weights[k - 1] = ggml_backend_cpu_buffer_from_ptr(m->part_map[k - 1], m->part_len[k - 1]);
        ggml_backend_buffer_set_usage(m->part_weights[k - 1], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    m->n_parts = n;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (total + 8), NULL, true};
    struct ggml_context *all = ggml_init(ip);
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) ggml_set_name(ggml_dup_tensor(all, t), t->name);
    for (int k = 2; k <= n; k++)
        for (int64_t i = 0; i < gguf_get_n_tensors(g[k - 1]); i++) {
            const char *name = gguf_get_tensor_name(g[k - 1], i);
            if (ggml_get_tensor(all, name)) { ag_say(why, why_len, "tensor %s is in two of the model's parts", name); ggml_free(all); goto done; }
            struct ggml_tensor *t = ggml_set_name(ggml_dup_tensor(all, ggml_get_tensor(meta[k - 1], name)), name);
            const size_t off = gguf_get_data_offset(g[k - 1]) + gguf_get_tensor_offset(g[k - 1], i);
            if (off + ggml_nbytes(t) > m->part_len[k - 1] ||
                ggml_backend_tensor_alloc(m->part_weights[k - 1], t, (char *)m->part_map[k - 1] + off) != GGML_STATUS_SUCCESS) {
                ag_say(why, why_len, "the model's part %d is cut short: tensor %s lies past its end", k, name);
                ggml_free(all);
                goto done;
            }
        }
    const size_t base = gguf_get_data_offset(m->gguf);
    for (int64_t i = 0; i < gguf_get_n_tensors(m->gguf); i++) {
        const char *name = gguf_get_tensor_name(m->gguf, i);
        struct ggml_tensor *t = ggml_get_tensor(all, name);
        const size_t off = base + gguf_get_tensor_offset(m->gguf, i);
        if (off + ggml_nbytes(t) > m->map_len || ggml_backend_tensor_alloc(m->weights, t, (char *)m->map + off) != GGML_STATUS_SUCCESS) {
            ag_say(why, why_len, "%s is cut short: tensor %s lies past its end", path, name);
            ggml_free(all);
            goto done;
        }
    }
    ggml_free(m->meta);
    m->meta = all;
    rc = 0;
done:
    for (int k = 0; k < AG_PARTS; k++) {
        if (g[k]) gguf_free(g[k]);
        if (meta[k]) ggml_free(meta[k]);
    }
    return rc;
}

static void gptoss_keys(struct gguf_context *g, struct ggml_context *meta) {
    const int64_t n = gguf_get_n_kv(g);
    for (int64_t i = 0; i < n; i++) {
        char nk[256];
        if (strncmp(gguf_get_key(g, i), "gptoss.", 7) != 0) continue;
        snprintf(nk, sizeof(nk), "gpt-oss.%s", gguf_get_key(g, i) + 7);
        switch (gguf_get_kv_type(g, i)) {
            case GGUF_TYPE_UINT8: gguf_set_val_u8(g, nk, gguf_get_val_u8(g, i)); break;
            case GGUF_TYPE_INT8: gguf_set_val_i8(g, nk, gguf_get_val_i8(g, i)); break;
            case GGUF_TYPE_UINT16: gguf_set_val_u16(g, nk, gguf_get_val_u16(g, i)); break;
            case GGUF_TYPE_INT16: gguf_set_val_i16(g, nk, gguf_get_val_i16(g, i)); break;
            case GGUF_TYPE_UINT32: gguf_set_val_u32(g, nk, gguf_get_val_u32(g, i)); break;
            case GGUF_TYPE_INT32: gguf_set_val_i32(g, nk, gguf_get_val_i32(g, i)); break;
            case GGUF_TYPE_FLOAT32: gguf_set_val_f32(g, nk, gguf_get_val_f32(g, i)); break;
            case GGUF_TYPE_UINT64: gguf_set_val_u64(g, nk, gguf_get_val_u64(g, i)); break;
            case GGUF_TYPE_INT64: gguf_set_val_i64(g, nk, gguf_get_val_i64(g, i)); break;
            case GGUF_TYPE_FLOAT64: gguf_set_val_f64(g, nk, gguf_get_val_f64(g, i)); break;
            case GGUF_TYPE_BOOL: gguf_set_val_bool(g, nk, gguf_get_val_bool(g, i)); break;
            case GGUF_TYPE_STRING: {
                char *v = strdup(gguf_get_val_str(g, i));
                gguf_set_val_str(g, nk, v);
                free(v);
                break;
            }
            case GGUF_TYPE_ARRAY: {
                const enum gguf_type at = gguf_get_arr_type(g, i);
                const size_t an = gguf_get_arr_n(g, i);
                if (at != GGUF_TYPE_STRING) { gguf_set_arr_data(g, nk, at, gguf_get_arr_data(g, i), an); break; }
                char **s = calloc(an ? an : 1, sizeof(*s));
                for (size_t k = 0; k < an; k++) s[k] = strdup(gguf_get_arr_str(g, i, k));
                gguf_set_arr_str(g, nk, (const char **)s, an);
                for (size_t k = 0; k < an; k++) free(s[k]);
                free(s);
                break;
            }
            default: break;
        }
    }
    const struct ggml_tensor *gate = ggml_get_tensor(meta, "blk.0.ffn_gate_exps.weight");
    if (gguf_find_key(g, "gpt-oss.expert_feed_forward_length") < 0 && gate) gguf_set_val_u32(g, "gpt-oss.expert_feed_forward_length", (uint32_t)gate->ne[1]);
    if (gguf_find_key(g, "gpt-oss.rope.scaling.type") < 0) gguf_set_val_str(g, "gpt-oss.rope.scaling.type", "yarn");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "gpt-4o");
    gguf_set_val_str(g, "general.architecture", "gpt-oss");
}
static void gptoss_tensors(struct ggml_context *meta) {
    static const char *const from[] = {".attn_out.", ".ffn_norm."}, *const to[] = {".attn_output.", ".post_attention_norm."};
    for (struct ggml_tensor *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        char name[GGML_MAX_NAME * 2];
        snprintf(name, sizeof(name), "%s", t->name);
        for (int r = 0; r < 2; r++) {
            char *at = strstr(name, from[r]);
            if (!at) continue;
            char rest[GGML_MAX_NAME * 2];
            snprintf(rest, sizeof(rest), "%s", at + strlen(from[r]));
            snprintf(at, sizeof(name) - (size_t)(at - name), "%s%s", to[r], rest);
            break;
        }
        const size_t ln = strlen(name);
        if (ln > 11 && !strcmp(name + ln - 11, ".attn_sinks")) snprintf(name + ln, sizeof(name) - ln, ".weight");
        if (strcmp(name, t->name) != 0) ggml_set_name(t, name);
    }
}

ag_model *ag_model_open(const char *path, char *why, size_t why_len) {
    ag_model *m = calloc(1, sizeof(*m));
    struct gguf_init_params gp = {true, &m->meta};
    m->gguf = gguf_init_from_file(path, gp);
    if (!m->gguf) {
        ag_say(why, why_len, "%s is not a GGUF file ggml can read", path);
        free(m);
        return NULL;
    }
    const int64_t kg = gguf_find_key(m->gguf, "general.architecture");
    const int gptoss = kg >= 0 && gguf_get_kv_type(m->gguf, kg) == GGUF_TYPE_STRING && !strcmp(gguf_get_val_str(m->gguf, kg), "gptoss");
    if (gptoss) gptoss_keys(m->gguf, m->meta);
    int64_t ka = gguf_find_key(m->gguf, "general.architecture");
    if (ka < 0 || gguf_get_kv_type(m->gguf, ka) != GGUF_TYPE_STRING) {
        ag_say(why, why_len, "%s names no general.architecture", path);
        goto fail;
    }
    snprintf(m->arch, sizeof(m->arch), "%s", gguf_get_val_str(m->gguf, ka));
    if (ag_embedding_arch(m->gguf, m->arch)) m->embedding = 1;
    const int decider = ag_decider_is(m);
    for (size_t i = 0; i < sizeof(families) / sizeof(families[0]) && !m->embedding && !decider; i++)
        if (strcmp(families[i]->arch, m->arch) == 0) m->fam = families[i];
    if (!m->fam && !m->embedding && !decider) {
        ag_say(why, why_len, "%s is a %s model, a family AIGearbox does not run yet", path, m->arch);
        goto fail;
    }

    if (!(m->map = map_file(path, &m->map_len, why, why_len))) goto fail;
    m->weights = ggml_backend_cpu_buffer_from_ptr(m->map, m->map_len);
    ggml_backend_buffer_set_usage(m->weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        const int64_t ks = gguf_find_key(m->gguf, "split.count");
        const int n_split = ks >= 0 && gguf_get_kv_type(m->gguf, ks) == GGUF_TYPE_UINT16 ? gguf_get_val_u16(m->gguf, ks) : 1;
        if (n_split > 1) {
            if (parts_join(m, path, n_split, why, why_len) != 0) goto fail;
            goto joined;
        }
    }
    size_t base = gguf_get_data_offset(m->gguf);
    for (int64_t i = 0; i < gguf_get_n_tensors(m->gguf); i++) {
        const char *name = gguf_get_tensor_name(m->gguf, i);
        struct ggml_tensor *t = ggml_get_tensor(m->meta, name);
        size_t off = base + gguf_get_tensor_offset(m->gguf, i);
        if (!t || off + ggml_nbytes(t) > m->map_len) {
            ag_say(why, why_len, "%s is cut short: tensor %s lies past its end", path, name);
            goto fail;
        }
        if (ggml_backend_tensor_alloc(m->weights, t, (char *)m->map + off) != GGML_STATUS_SUCCESS) {
            ag_say(why, why_len, "tensor %s could not be placed in the mapping", name);
            goto fail;
        }
    }
joined:
    if (gptoss) gptoss_tensors(m->meta);
    snprintf(m->path, sizeof(m->path), "%s", path);
    if ((m->fam && m->fam->bind(m, why, why_len) != 0) || ag_vocab_load(m, why, why_len) != 0) goto fail;
    if (m->fam) {
        int n_scales = 0, il;
        for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
            const size_t ln = strlen(t->name);
            const int scale = (ln > 6 && !strcmp(t->name + ln - 6, ".scale")) || (ln > 12 && !strcmp(t->name + ln - 12, ".input_scale"));
            if (scale && !(sscanf(t->name, "blk.%d.", &il) == 1 && il >= m->hp.n_layer)) n_scales++;
        }
        if (n_scales > m->n_scales_bound) {
            ag_say(why, why_len, "the model holds %d weights with their own scales (NVFP4's) and AIGearbox reads %d of them for %s yet", n_scales,
                   m->n_scales_bound, m->arch);
            goto fail;
        }
    }
    return m;
fail:
    ag_model_close(m);
    return NULL;
}

const char *ag_model_meta_str(const ag_model *m, const char *key) {
    if (!m || !m->gguf) return NULL;
    const int64_t k = gguf_find_key(m->gguf, key);
    return k >= 0 && gguf_get_kv_type(m->gguf, k) == GGUF_TYPE_STRING ? gguf_get_val_str(m->gguf, k) : NULL;
}

int ag_model_meta_number(const ag_model *m, const char *key, double *out) {
    if (!m || !m->gguf) return -1;
    const int64_t k = gguf_find_key(m->gguf, key);
    if (k < 0) return -1;
    switch (gguf_get_kv_type(m->gguf, k)) {
        case GGUF_TYPE_FLOAT32: *out = gguf_get_val_f32(m->gguf, k); return 0;
        case GGUF_TYPE_FLOAT64: *out = gguf_get_val_f64(m->gguf, k); return 0;
        case GGUF_TYPE_INT32: *out = gguf_get_val_i32(m->gguf, k); return 0;
        case GGUF_TYPE_UINT32: *out = gguf_get_val_u32(m->gguf, k); return 0;
        case GGUF_TYPE_INT64: *out = (double)gguf_get_val_i64(m->gguf, k); return 0;
        case GGUF_TYPE_UINT64: *out = (double)gguf_get_val_u64(m->gguf, k); return 0;
        case GGUF_TYPE_INT16: *out = gguf_get_val_i16(m->gguf, k); return 0;
        case GGUF_TYPE_UINT16: *out = gguf_get_val_u16(m->gguf, k); return 0;
        case GGUF_TYPE_INT8: *out = gguf_get_val_i8(m->gguf, k); return 0;
        case GGUF_TYPE_UINT8: *out = gguf_get_val_u8(m->gguf, k); return 0;
        default: return -1;
    }
}

int ag_file_is_gguf(const char *path) {
    char magic[4];
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return 0;
    const int its = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "GGUF", 4);
    fclose(f);
    return its;
}

void ag_model_close(ag_model *m) {
    if (!m) return;
    ag_vocab_free(m->vocab);
    if (m->card_weights) ggml_backend_buffer_free(m->card_weights);
    free(m->refill_t), free(m->refill_src);
    if (m->memory_weights) ggml_backend_buffer_free(m->memory_weights);
    if (m->ram_weights) ggml_backend_buffer_free(m->ram_weights);
    if (m->experts_ram) ggml_backend_buffer_free(m->experts_ram);
    if (m->card) ggml_backend_free(m->card);
    if (m->cpu) ggml_backend_free(m->cpu);
    if (m->threads && m->threads_free) m->threads_free(m->threads);
    if (m->weights) ggml_backend_buffer_free(m->weights);
    if (m->map) munmap(m->map, m->map_len);
    for (int k = 0; k < AG_PARTS; k++) {
        if (m->part_weights[k]) ggml_backend_buffer_free(m->part_weights[k]);
        if (m->part_map[k]) munmap(m->part_map[k], m->part_len[k]);
    }
    if (m->gguf) gguf_free(m->gguf);
    if (m->meta) ggml_free(m->meta);
    if (m->mtp_buf) ggml_backend_buffer_free(m->mtp_buf);
    if (m->mtp_mem_buf) ggml_backend_buffer_free(m->mtp_mem_buf);
    if (m->mtp_ctx) ggml_free(m->mtp_ctx);
    free(m->mtp);
    free(m->layers);
    free(m->own);
    free(m->expert_rank);
    free(m);
}

int ag_model_add_mtp(ag_model *m, const char *path, char *why, size_t why_len) {
    if (m->fam == &ag_family_qwen4exp) {
        if (m->mtp) return 0;
        if (!path || !*path || !m->card) { ag_say(why, why_len, "Qwen 4's MTP layer comes from its own file, once the model is placed"); return -1; }
        return ag_qwen4exp_mtp_load(m, path, why, why_len);
    }
    if (m->fam != &ag_family_qwen35 && m->fam != &ag_family_qwen35moe && m->fam != &ag_family_sensenova_loop) {
        ag_say(why, why_len, "an MTP layer is taken by Qwen3.5's models alone (this is %s)", m->arch);
        return -1;
    }
    if (m->mtp) return 0;
    if (path && *path && !m->card) { ag_say(why, why_len, "the model is not placed on a card yet"); return -1; }
    return ag_qwen35_mtp_load(m, path, why, why_len);
}

const char *ag_model_family(const ag_model *m) { return m->arch; }
int ag_model_has_mtp(const ag_model *m) { return m->mtp != NULL; }
int ag_model_has_draft(const ag_model *m) { return m->draft_from > 0; }

int ag_session_warm_parts(const ag_session *s, size_t *off, size_t *len, int most) {
    if (!s->state_buf || !s->state_ctx) return 0;
    const char *base = (const char *)ggml_backend_buffer_get_base(s->state_buf);
    const int nl = s->m->hp.n_layer;
    int n = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(s->state_ctx); t; t = ggml_get_next_tensor(s->state_ctx, t)) {
        if (t->buffer != s->state_buf || !t->data) continue;
        int kv = 0, scratch = t == s->draft_keep;
        for (int il = 0; il < nl && !kv && !scratch; il++) {
            kv = (s->k && t == s->k[il]) || (s->v && t == s->v[il]);
            scratch = (s->ssm_snap && t == s->ssm_snap[il]) || (s->conv_snap && t == s->conv_snap[il]);
        }
        if (scratch) continue;
        const size_t o = (size_t)((const char *)t->data - base);
        const int pool = kv && ggml_n_dims(t) == 2 && t->ne[1] == s->n_cells && s->block_used;
        for (int b = 0; b < (pool ? s->n_blocks : 1); b++) {
            if (pool && !s->block_used[b]) continue;
            const size_t po = pool ? o + (size_t)b * AG_BLOCK * t->nb[1] : o, pl = pool ? (size_t)AG_BLOCK * t->nb[1] : ggml_nbytes(t);
            if (n > 0 && off[n - 1] + len[n - 1] == po) len[n - 1] += pl;
            else if (n >= most) return -1;
            else off[n] = po, len[n] = pl, n++;
        }
    }
    return n;
}
int ag_model_n_vocab(const ag_model *m) { return m->hp.n_vocab; }

int ag_model_eos(const ag_model *m) {
    int64_t k = gguf_find_key(m->gguf, "tokenizer.ggml.eos_token_id");
    return k < 0 ? -1 : (int)gguf_get_val_u32(m->gguf, k);
}

#define HOME_MAPPED (-3)
static int tensor_home(const ag_model *m, const struct ggml_tensor *t) {
    if (t == m->ple_table) return HOME_MAPPED;
    if (t == m->tok_embd && m->output != m->tok_embd) return -1;
    int il, end = 0;
    if (sscanf(t->name, "blk.%d.", &il) == 1 && il >= m->hp.n_layer) return -1;
    if (!strncmp(t->name, "mtp.", 4)) return -1;
    if (ag_vision_in_model_family(m->arch) && (!strncmp(t->name, "v.", 2) || !strncmp(t->name, "s.", 2) || !strncmp(t->name, "mm.", 3) || !strncmp(t->name, "a.", 2)))
        return HOME_MAPPED;
    if (!strcmp(m->arch, "clef") && (!strncmp(t->name, "dec.", 4) || !strncmp(t->name, "decision.", 9) || !strncmp(t->name, "token_types.", 12)))
        return HOME_MAPPED;
    if (sscanf(t->name, "blk.%d.ffn_%n", &il, &end) == 1 && end > 0) {
        const char *kind = t->name + end, *e = strstr(kind, "_exps.");
        int letters = e && e > kind;
        for (const char *ch = kind; letters && ch < e; ch++) letters = (*ch >= 'a' && *ch <= 'z') || *ch == '_';
        if (letters && (!strcmp(e, "_exps.weight") || !strcmp(e, "_exps.bias"))) return m->expert_rank ? m->expert_rank[il] : il;
    }
    return -2;
}

static struct ggml_context *ram_state_ctx(const ag_model *m) {
    const char *h = getenv("AG_QSA_HOST"), *e = getenv("AG_EXPERT_POOL");
    if (!(h && !strcmp(h, "1")) && !(e && atol(e) > 0)) return NULL;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(4 * m->hp.n_layer + 4), NULL, true};
    return ggml_init(ip);
}

static size_t state_bytes(ag_model *m, int n_ctx, int n_slots) {
    ag_session s = {0};
    s.m = m;
    s.n_ctx = n_ctx;
    s.n_slots = n_slots;
    s.n_cells = n_ctx * n_slots;
    s.ubatch = AG_UBATCH;
    s.swa_cells = ag_swa_cells(m, n_ctx);
    int nl = m->hp.n_layer;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(6 * nl + 8), NULL, true};
    s.state_ctx = ggml_init(ip);
    s.k = calloc((size_t)nl + 1, sizeof(*s.k));
    s.v = calloc((size_t)nl + 1, sizeof(*s.v));
    s.conv = calloc((size_t)nl, sizeof(*s.conv));
    s.ssm = calloc((size_t)nl, sizeof(*s.ssm));
    s.ssm_snap = calloc((size_t)nl, sizeof(*s.ssm_snap));
    s.conv_snap = calloc((size_t)nl, sizeof(*s.conv_snap));
    s.kv_ram_ctx = ram_state_ctx(m);
    m->fam->state(&s);
    size_t total = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(s.state_ctx); t; t = ggml_get_next_tensor(s.state_ctx, t))
        if (!t->view_src) total += ggml_nbytes(t);
    free(s.k), free(s.v), free(s.conv), free(s.ssm), free(s.ssm_snap), free(s.conv_snap), free(s.ki), free(s.tab), free(s.etab);
    ggml_free(s.state_ctx);
    if (s.kv_ram_ctx) ggml_free(s.kv_ram_ctx);
    return total;
}

static size_t graph_meta_size(void);
static struct ggml_context *graph_ctx(ag_session *s);
static void pass_shape(const ag_session *s, ag_pass *p, const int *seqs, int n_seqs, int n_seq_tokens);
static int one_pass_ex(ag_session *s, const int32_t *tokens, const float *embd, const int32_t *pos4, const int *seqs, int n_seqs, int nst,
                       const int *outs, int n_outs, float *logits, int n_cand, int32_t *cand_ids, float *cand_vals, char *why, size_t why_len);

static void measure_work(ag_model *m, ggml_backend_t card, ggml_backend_dev_t dev, int n_mem, int n_ctx, int n_slots, size_t *card_work,
                         size_t *memory_work) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(card);
    ggml_backend_buffer_t dummy = ggml_backend_buft_alloc_buffer(buft, 0);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ag_session fs = {0};
    fs.m = m;
    fs.n_ctx = n_ctx;
    fs.n_slots = n_slots;
    fs.n_cells = n_ctx * n_slots;
    fs.swa_cells = ag_swa_cells(m, n_ctx);
    fs.n_blocks = fs.n_cells / AG_BLOCK;
    fs.past = calloc((size_t)n_slots, sizeof(int));
    fs.shift = calloc((size_t)n_slots, sizeof(int));
    fs.blocks = calloc((size_t)n_slots * (size_t)fs.n_blocks, sizeof(int));
    fs.n_blocks_of = calloc((size_t)n_slots, sizeof(int));
    fs.block_used = calloc((size_t)fs.n_blocks, sizeof(int));
    fs.meta = malloc(graph_meta_size());
    const int nl = m->hp.n_layer;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(6 * nl + 8), NULL, true};
    fs.state_ctx = ggml_init(ip);
    fs.k = calloc((size_t)nl + 1, sizeof(*fs.k));
    fs.v = calloc((size_t)nl + 1, sizeof(*fs.v));
    fs.conv = calloc((size_t)nl, sizeof(*fs.conv));
    fs.ssm = calloc((size_t)nl, sizeof(*fs.ssm));
    fs.ssm_snap = calloc((size_t)nl, sizeof(*fs.ssm_snap));
    fs.conv_snap = calloc((size_t)nl, sizeof(*fs.conv_snap));
    fs.kv_ram_ctx = ram_state_ctx(m);
    const int ub = ag_ubatch_for(m, n_mem);
    fs.ubatch = ub;
    m->fam->state(&fs);
    for (struct ggml_tensor *t = ggml_get_first_tensor(fs.state_ctx); t; t = ggml_get_next_tensor(fs.state_ctx, t)) t->buffer = dummy;
    if (fs.kv_ram_ctx)
        for (struct ggml_tensor *t = ggml_get_first_tensor(fs.kv_ram_ctx); t; t = ggml_get_next_tensor(fs.kv_ram_ctx, t)) t->buffer = dummy;
    int64_t n_t = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) n_t++;
    ggml_backend_buffer_t *was = malloc(sizeof(*was) * (size_t)(n_t ? n_t : 1));
    int64_t i = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t), i++) {
        was[i] = t->buffer;
        const int home = tensor_home(m, t);
        if (!(home == -1 || home == HOME_MAPPED || (home >= 0 && home < n_mem))) t->buffer = dummy;
    }
    ggml_backend_t backends[2] = {card, cpu};
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_type_t bufts[2] = {buft, host ? host : ggml_backend_cpu_buffer_type()};
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, AG_GRAPH_NODES, false, true);
    int sizes[2][2] = {{1, n_ctx < ub ? n_ctx : ub}, {n_slots, ub / n_slots > 0 ? ub / n_slots : 1}};
    int all_slots[512];
    for (int k = 0; k < n_slots && k < 512; k++) all_slots[k] = k;
    *card_work = *memory_work = 0;
    for (int k = 0; k < (n_slots > 1 ? 2 : 1); k++) {
        ag_pass p;
        pass_shape(&fs, &p, all_slots, sizes[k][0], sizes[k][1]);
        p.n_kv = p.n_kv_rows = fs.n_cells;
        p.n_kv_rows_swa = fs.swa_cells;
        p.n_kv_swa = p.swa_off >= 0 ? fs.swa_cells : fs.swa_cells * n_slots;
        p.seq_run = -1;
        struct ggml_context *c = graph_ctx(&fs);
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, AG_GRAPH_NODES, false);
        m->fam->graph(&fs, c, gf, &p);
        size_t got[2] = {0, 0};
        ggml_backend_sched_reserve_size(sched, gf, got);
        if (got[0] > *card_work) *card_work = got[0];
        if (got[1] > *memory_work) *memory_work = got[1];
        ggml_free(c);
        ggml_backend_sched_reset(sched);
    }
    i = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t), i++) t->buffer = was[i];
    free(was);
    ggml_backend_sched_free(sched);
    ggml_free(fs.state_ctx);
    if (fs.kv_ram_ctx) ggml_free(fs.kv_ram_ctx);
    free(fs.k), free(fs.v), free(fs.conv), free(fs.ssm), free(fs.ssm_snap), free(fs.conv_snap), free(fs.ki), free(fs.tab), free(fs.etab), free(fs.esel);
    free(fs.past), free(fs.shift), free(fs.blocks), free(fs.n_blocks_of), free(fs.block_used), free(fs.meta);
    ggml_backend_free(cpu);
    ggml_backend_buffer_free(dummy);
}

static int shape_fits(ag_model *m, ggml_backend_t card, ggml_backend_dev_t dev, int n_mem, int n_ctx, int n_slots, size_t weights,
                      size_t room) {
    size_t w = 0, wm = 0;
    measure_work(m, card, dev, n_mem, n_ctx, n_slots, &w, &wm);
    return weights + state_bytes(m, n_ctx, n_slots) + w <= room;
}

static void most_that_fit(ag_model *m, ggml_backend_t card, ggml_backend_dev_t dev, int n_mem, int n_ctx, int n_slots, size_t weights,
                          size_t room, int *slots_fit, int *ctx_fit) {
    int lo = 0, hi = n_slots - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (shape_fits(m, card, dev, n_mem, n_ctx, mid, weights, room)) lo = mid; else hi = mid - 1;
    }
    *slots_fit = lo;
    lo = 0, hi = n_ctx / AG_BLOCK - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (shape_fits(m, card, dev, n_mem, mid * AG_BLOCK, n_slots, weights, room)) lo = mid; else hi = mid - 1;
    }
    *ctx_fit = lo * AG_BLOCK;
}

int ag_model_place(ag_model *m, ag_place *pl, char *why, size_t why_len) {
    if (m->card) { ag_say(why, why_len, "the model is placed already"); return -1; }
    if (m->embedding) { ag_say(why, why_len, "an embedding model is placed by its embedder, whole on the card"); return -1; }
    ag_card cards[16];
    int n_cards = ag_cards(cards, 16);
    if (n_cards == 0) {
        ag_say(why, why_len, "this machine has no card (GPU) AIGearbox can work on; it never works a model on the CPU alone");
        return -1;
    }
    if (pl->card < 0 || pl->card >= n_cards) {
        ag_say(why, why_len, "there is no card %d; this machine has %d (0 to %d)", pl->card, n_cards, n_cards - 1);
        return -1;
    }
    if (pl->n_ctx <= 0 || pl->n_threads <= 0) {
        ag_say(why, why_len, "a placement needs a context and threads above 0 (asked %d tokens, %d threads)", pl->n_ctx, pl->n_threads);
        return -1;
    }
    if (pl->n_slots <= 0) pl->n_slots = 1;
    if (!pl->cache_bits && getenv("AG_CACHE_BITS")) pl->cache_bits = atoi(getenv("AG_CACHE_BITS"));
    if (pl->cache_bits && pl->cache_bits != 8 && pl->cache_bits != 16) {
        ag_say(why, why_len, "the attention cache is 8 bits (the default) or 16 (exact), not %d", pl->cache_bits);
        return -1;
    }
    pl->cache_bits = m->kv_bits = pl->cache_bits == 16 ? 16 : 8;
    pl->n_ctx = (pl->n_ctx + AG_KV_PAD - 1) / AG_KV_PAD * AG_KV_PAD;
    if (pl->n_ctx > m->hp.n_ctx_train) pl->n_ctx = m->hp.n_ctx_train;
    ggml_backend_dev_t dev = ag_card_dev(pl->card);
    ggml_backend_t card = ggml_backend_dev_init(dev, NULL);
    if (!card) { ag_say(why, why_len, "card %d (%s) could not be started", pl->card, cards[pl->card].description); return -1; }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(card);
    size_t align = ggml_backend_buft_get_alignment(buft), card_free = 0, card_total = 0;
    ggml_backend_dev_memory(dev, &card_free, &card_total);
    card_free = card_free > ag_card_others ? card_free - ag_card_others : 0;
    if (pl->check_only && ag_check_card_extra) {
        card_free += ag_check_card_extra;
        if (card_free > card_total) card_free = card_total;
    }

    int nl = m->hp.n_layer;
    size_t fixed = 0, always_memory = 0, *experts = calloc((size_t)nl, sizeof(size_t)), *experts_memory = calloc((size_t)nl, sizeof(size_t));
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
        int home = tensor_home(m, t);
        size_t need = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        if (home == HOME_MAPPED) continue;
        if (home == -1) always_memory += ggml_nbytes(t);
        else if (home >= 0 && home < nl) { experts[home] += need; experts_memory[home] += ggml_nbytes(t); }
        else fixed += need;
    }
    size_t state = state_bytes(m, pl->n_ctx, pl->n_slots), all_experts = 0;
    for (int il = 0; il < nl; il++) all_experts += experts[il];
    const size_t keep = AG_CARD_ROOM + card_total / 20 + pl->card_reserve;
    size_t room = card_free > keep ? card_free - keep : 0;
    int n_mem = pl->placement == AG_PLACE_CARD ? 0 : pl->keep_split ? pl->n_layers_experts_in_memory : nl;
    if (n_mem < 0) n_mem = 0;
    if (n_mem > nl) n_mem = nl;
    size_t work = 0, work_memory = 0, on_card_need = 0, ram_need = 0;
    if (pl->placement != AG_PLACE_CARD && !pl->keep_split) {
        size_t used = fixed + state;
        while (n_mem > 0 && used + experts[n_mem - 1] <= room) used += experts[--n_mem];
    }
    for (;;) {
        on_card_need = fixed + state;
        for (int il = n_mem; il < nl; il++) on_card_need += experts[il];
        measure_work(m, card, dev, n_mem, pl->n_ctx, pl->n_slots, &work, &work_memory);
        if (getenv("AG_SAY_PLACE"))
            fprintf(stderr, "place: %d of %d layers' experts in memory, the card needing %.2f GiB (weights and state %.2f, working memory %.2f) "
                    "of %.2f\n", n_mem, nl, GiB(on_card_need + work), GiB(on_card_need), GiB(work), GiB(room));
        if (on_card_need + work <= room) break;
        if (pl->placement == AG_PLACE_CARD || pl->keep_split || n_mem == nl) {
            if (pl->ram_ok && ag_ram_buft(card) && on_card_need + work - room <= on_card_need - state) {
                ram_need = on_card_need + work - room;
                break;
            }
            int slots_fit = 0, ctx_fit = 0;
            if (!pl->keep_split) most_that_fit(m, card, dev, n_mem, pl->n_ctx, pl->n_slots, on_card_need - state, room, &slots_fit, &ctx_fit);
            char instead[256] = "";
            if (pl->keep_split) instead[0] = '\0';
            else if (slots_fit > 0 && ctx_fit > 0)
                snprintf(instead, sizeof(instead), "; placed so, %d slots of %d tokens fit, or %d slots of %d tokens", slots_fit, pl->n_ctx,
                         pl->n_slots, ctx_fit);
            else if (slots_fit > 0) snprintf(instead, sizeof(instead), "; placed so, %d slots of %d tokens fit", slots_fit, pl->n_ctx);
            else if (ctx_fit > 0) snprintf(instead, sizeof(instead), "; placed so, %d slots of %d tokens fit", pl->n_slots, ctx_fit);
            else snprintf(instead, sizeof(instead), "; placed so, not even one slot of %d tokens fits", AG_BLOCK);
            state_bytes(m, pl->n_ctx, pl->n_slots);
            pl->card_short = on_card_need + work - room;
            ag_say(why, why_len, "%s the model needs %.2f GiB on the card (its weights %.2f, its state for %d slots of %d tokens %.2f, the "
                   "working memory of its largest pass %.2f) and %s has %.2f GiB free, %.2f of it kept (the card's own needs and 5%% of "
                   "the whole card, which always stays free)%s%s",
                   pl->placement == AG_PLACE_CARD ? "the whole of it on the card," : pl->keep_split ? "placed the same as before," :
                   "even with every expert in memory", GiB(on_card_need + work), GiB(on_card_need - state), pl->n_slots, pl->n_ctx,
                   GiB(state), GiB(work), cards[pl->card].description, GiB(card_free), GiB(keep),
                   instead, pl->placement == AG_PLACE_CARD ? "; placed as card and memory its experts could stay in memory" : "");
            goto refuse;
        }
        n_mem++;
    }
    pl->work_bytes = work;
    size_t memory = always_memory;
    for (int il = 0; il < n_mem; il++) memory += experts_memory[il];
    size_t mem_total = 0, mem_free = 0;
    pl->on_nvme = pl->check_only && ag_check_on_nvme >= 0 ? ag_check_on_nvme : ag_on_nvme(m->path);
    if (ag_memory(&mem_total, &mem_free) != 0) {
        ag_say(why, why_len, "the machine's memory could not be read (/proc/meminfo)");
        goto refuse;
    }
    if (pl->placement == AG_PLACE_CARD_MEMORY_NVME && !pl->on_nvme) {
        ag_say(why, why_len, "placed as card, memory and NVMe the model's file must lie on an NVMe drive, and %s does not; place it as card "
               "and memory, %.2f GiB of it then held in the machine's memory (%.2f GiB available)", m->path, GiB(memory), GiB(mem_free));
        goto refuse;
    }
    if (ram_need && memory + ram_need > mem_free) {
        ag_say(why, why_len, "the card lacks %.2f GiB of the model's weights, to be held in the computer's memory beside the %.2f GiB it keeps "
               "there already, and it has %.2f GiB available", GiB(ram_need), GiB(memory), GiB(mem_free));
        goto refuse;
    }
    if (pl->placement != AG_PLACE_CARD_MEMORY_NVME && memory > mem_free) {
        ag_say(why, why_len, "%.2f GiB of the model stays in the machine's memory (%d layers' experts and the input embeddings) and it "
               "has %.2f GiB available; %s", GiB(memory), n_mem, GiB(mem_free),
               pl->on_nvme ? "its file lies on an NVMe drive, so placed as card, memory and NVMe what the memory cannot hold is read from it"
                           : "the model's file is not on an NVMe drive, so it must fit the card and the memory");
        goto refuse;
    }

    size_t on_card = fixed + state;
    for (int il = n_mem; il < nl; il++) on_card += experts[il];
    if (pl->check_only) {
        pl->work_bytes = work;
        pl->n_layers_experts_in_memory = n_mem;
        pl->card_bytes = on_card - ram_need;
        pl->ram_bytes = ram_need;
        pl->memory_bytes = memory;
        pl->card_free = card_free;
        free(experts);
        free(experts_memory);
        ggml_backend_free(card);
        return 0;
    }
    size_t n_t = 0, ram_taken = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) n_t++;
    char *to_ram = calloc(n_t ? n_t : 1, 1);
    if (ram_need) {
        struct ggml_tensor **list = malloc(sizeof(*list) * (n_t ? n_t : 1));
        size_t i = 0;
        for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) list[i++] = t;
        for (size_t j = n_t; j-- > 0 && ram_taken < ram_need;) {
            const int home = tensor_home(m, list[j]);
            if (home == -1 || home == HOME_MAPPED || (home >= 0 && home < n_mem)) continue;
            to_ram[j] = 1;
            ram_taken += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, list[j]), align);
        }
        free(list);
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, on_card - state - (ram_taken < on_card - state ? ram_taken : 0) + align);
    ggml_backend_buffer_t ram_buf = ram_taken ? ggml_backend_buft_alloc_buffer(ag_ram_buft(card), ram_taken + align) : NULL;
    if (!buf || (ram_taken && !ram_buf)) {
        if (!buf) ag_say(why, why_len, "%s refused %.2f GiB for the model's weights", cards[pl->card].description, GiB(on_card - state - ram_taken));
        else ag_say(why, why_len, "the computer's memory refused %.2f GiB of the model's weights pinned for the card to read", GiB(ram_taken));
        if (buf) ggml_backend_buffer_free(buf);
        free(to_ram);
        goto refuse;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ram_buf) ggml_backend_buffer_set_usage(ram_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    struct ggml_tallocr ta = ggml_tallocr_new(buf), tr = {0};
    if (ram_buf) tr = ggml_tallocr_new(ram_buf);
    size_t ti = 0;
    free(m->refill_t), free(m->refill_src);
    m->refill_t = malloc(sizeof(*m->refill_t) * (n_t ? n_t : 1)), m->refill_src = malloc(sizeof(*m->refill_src) * (n_t ? n_t : 1)), m->n_refill = 0;
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t), ti++) {
        int home = tensor_home(m, t);
        if (home == -1 || home == HOME_MAPPED || (home >= 0 && home < n_mem)) continue;
        void *src = t->data;
        t->data = NULL;
        t->buffer = NULL;
        if (ggml_tallocr_alloc(to_ram[ti] ? &tr : &ta, t) != GGML_STATUS_SUCCESS) {
            ag_say(why, why_len, "tensor %s found no room in the card's buffer; close the model", t->name);
            ggml_backend_buffer_free(buf);
            if (ram_buf) ggml_backend_buffer_free(ram_buf);
            free(to_ram);
            goto refuse;
        }
        ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
        if (!to_ram[ti] && m->refill_t && m->refill_src) m->refill_t[m->n_refill] = t, m->refill_src[m->n_refill++] = src;
    }
    free(to_ram);
    ggml_backend_buffer_t exp_ram = NULL;
    const char *er_env = getenv("AG_EXPERTS_RAM");
    const int experts_ram = er_env && !strcmp(er_env, "1") && n_mem > 0 && ag_ram_buft(card) != NULL;
    if (experts_ram) {
        const char *pc = getenv("AG_EXPERT_PROMPT_CPU");
        ggml_backend_buffer_type_t rb = pc && !strcmp(pc, "1") && ag_ram_host_buft(card) ? ag_ram_host_buft(card) : ag_ram_buft(card);
        const size_t ra = ggml_backend_buft_get_alignment(rb);
        size_t need = ra;
        for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
            const int home = tensor_home(m, t);
            if (home >= 0 && home < n_mem) need += GGML_PAD(ggml_backend_buft_get_alloc_size(rb, t), ra);
        }
        exp_ram = ggml_backend_buft_alloc_buffer(rb, need);
        if (!exp_ram) {
            ag_say(why, why_len, "the computer's memory refused %.2f GiB of experts pinned for the card to read", GiB(need));
            ggml_backend_buffer_free(buf);
            if (ram_buf) ggml_backend_buffer_free(ram_buf);
            goto refuse;
        }
        ggml_backend_buffer_set_usage(exp_ram, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        struct ggml_tallocr er = ggml_tallocr_new(exp_ram);
        for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
            const int home = tensor_home(m, t);
            if (!(home >= 0 && home < n_mem)) continue;
            void *src = t->data;
            t->data = NULL;
            t->buffer = NULL;
            if (ggml_tallocr_alloc(&er, t) != GGML_STATUS_SUCCESS) {
                ag_say(why, why_len, "tensor %s found no room in the experts' pinned buffer; close the model", t->name);
                ggml_backend_buffer_free(exp_ram);
                ggml_backend_buffer_free(buf);
                if (ram_buf) ggml_backend_buffer_free(ram_buf);
                goto refuse;
            }
            memcpy(t->data, src, ggml_nbytes(t));
        }
    }
    ggml_backend_buffer_t mem_buf = NULL;
    if (pl->placement != AG_PLACE_CARD_MEMORY_NVME) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        if (!host) host = ggml_backend_cpu_buffer_type();
        const size_t halign = ggml_backend_buft_get_alignment(host);
        size_t need = halign;
        for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
            int home = tensor_home(m, t);
            if (home == -1 || (!experts_ram && home >= 0 && home < n_mem)) need += GGML_PAD(ggml_backend_buft_get_alloc_size(host, t), halign);
        }
        mem_buf = ggml_backend_buft_alloc_buffer(host, need);
        if (!mem_buf) {
            ag_say(why, why_len, "the machine's memory refused %.2f GiB for the part of the model it holds", GiB(need));
            ggml_backend_buffer_free(buf);
            if (ram_buf) ggml_backend_buffer_free(ram_buf);
            if (exp_ram) ggml_backend_buffer_free(exp_ram);
            goto refuse;
        }
        ggml_backend_buffer_set_usage(mem_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        struct ggml_tallocr hm = ggml_tallocr_new(mem_buf);
        for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
            int home = tensor_home(m, t);
            if (!(home == -1 || (!experts_ram && home >= 0 && home < n_mem))) continue;
            void *src = t->data;
            t->data = NULL;
            t->buffer = NULL;
            if (ggml_tallocr_alloc(&hm, t) != GGML_STATUS_SUCCESS) {
                ag_say(why, why_len, "tensor %s found no room in the memory's buffer; close the model", t->name);
                ggml_backend_buffer_free(mem_buf);
                ggml_backend_buffer_free(buf);
                if (ram_buf) ggml_backend_buffer_free(ram_buf);
                if (exp_ram) ggml_backend_buffer_free(exp_ram);
                goto refuse;
            }
            memcpy(t->data, src, ggml_nbytes(t));
        }
    }
    free(experts);
    free(experts_memory);
    m->card_dev = dev;
    m->card = card;
    m->card_weights = buf;
    m->memory_weights = mem_buf;
    m->ram_weights = ram_buf;
    m->experts_ram = exp_ram;
    m->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_set_n_threads_t set_threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(ggml_backend_get_device(m->cpu)), "ggml_backend_set_n_threads");
    if (set_threads) set_threads(m->cpu, pl->n_threads);
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(m->cpu));
    struct ggml_threadpool *(*tp_new)(struct ggml_threadpool_params *) =
        (struct ggml_threadpool *(*)(struct ggml_threadpool_params *))ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
    void (*tp_set)(ggml_backend_t, struct ggml_threadpool *) =
        (void (*)(ggml_backend_t, struct ggml_threadpool *))ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
    if (tp_new && tp_set && !getenv("AG_NO_THREADPOOL")) {
        struct ggml_threadpool_params tpp;
        ggml_threadpool_params_init(&tpp, pl->n_threads);
        const char *poll = getenv("AG_POLL");
        tpp.poll = poll && *poll ? atoi(poll) : 0;
        if ((m->threads = tp_new(&tpp))) tp_set(m->cpu, m->threads);
        m->threads_free = (void (*)(struct ggml_threadpool *))ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
    }
    pl->n_layers_experts_in_memory = n_mem;
    pl->card_bytes = on_card - ram_taken;
    pl->ram_bytes = ram_taken;
    pl->memory_bytes = memory;
    pl->card_free = card_free;
    m->place = *pl;
    if (ram_taken)
        fprintf(stderr, "aigearbox: %.2f GiB of the model's weights are held in the computer's memory, the card reading them there: "
                        "slower, as the card has no room for them\n", GiB(ram_taken));
    return 0;
refuse:
    free(experts);
    free(experts_memory);
    ggml_backend_free(card);
    return -1;
}

static int cell_of(const ag_session *s, int slot, int pos) { return s->blocks[slot * s->n_blocks + pos / AG_BLOCK] * AG_BLOCK + pos % AG_BLOCK; }

static int take_blocks(ag_session *s, int slot, int need) {
    while (s->n_blocks_of[slot] * AG_BLOCK < need) {
        int b = 0;
        while (b < s->n_blocks && s->block_used[b]) b++;
        if (b == s->n_blocks) return -1;
        s->block_used[b] = 1;
        s->blocks[slot * s->n_blocks + s->n_blocks_of[slot]++] = b;
    }
    return 0;
}

static void pass_shape(const ag_session *s, ag_pass *p, const int *seqs, int n_seqs, int n_seq_tokens) {
    memset(p, 0, sizeof(*p));
    p->seqs = seqs;
    p->n_seqs = n_seqs;
    p->n_seq_tokens = n_seq_tokens;
    p->n = n_seqs * n_seq_tokens;
    p->n_out = n_seqs;
    p->seq_run = getenv("AG_NO_STATE_IN_PLACE") ? -1 : seqs[0];
    for (int i = 1; i < n_seqs && p->seq_run >= 0; i++)
        if (seqs[i] != seqs[0] + i) p->seq_run = -1;
    int used = 0, top = 0;
    for (int i = 0; i < n_seqs; i++) {
        const int sl = seqs[i], have = s->past[sl] + n_seq_tokens;
        if (have > used) used = have;
        for (int b = 0; b < s->n_blocks_of[sl]; b++)
            if ((s->blocks[sl * s->n_blocks + b] + 1) * AG_BLOCK > top) top = (s->blocks[sl * s->n_blocks + b] + 1) * AG_BLOCK;
    }
    p->n_kv_rows = (used + AG_KV_PAD - 1) / AG_KV_PAD * AG_KV_PAD;
    if (p->n_kv_rows > s->n_cells) p->n_kv_rows = s->n_cells;
    p->n_kv = (top + AG_KV_PAD - 1) / AG_KV_PAD * AG_KV_PAD;
    if (p->n_kv < p->n_kv_rows) p->n_kv = p->n_kv_rows;
    if (p->n_kv > s->n_cells) p->n_kv = s->n_cells;
    if (s->swa_cells > 0) {
        const int W = s->swa_cells;
        int most = 0, top = 0;
        for (int i = 0; i < n_seqs; i++) {
            const int sl = seqs[i];
            int k = 0;
            if (s->swa_pos) {
                const int *pos = s->swa_pos + (size_t)sl * W;
                for (int c = 0; c < W; c++) k += pos[c] >= 0 && !swa_masked(&s->m->hp, pos[c], s->past[sl]);
                const int t = ring_used_top(s, sl);
                if (k > t) k = t;
                if (t > top) top = t;
            } else {
                k = top = W;
            }
            if (k > most) most = k;
        }
        p->n_kv_rows_swa = (most + AG_KV_PAD - 1) / AG_KV_PAD * AG_KV_PAD;
        if (p->n_kv_rows_swa < AG_KV_PAD) p->n_kv_rows_swa = AG_KV_PAD;
        if (p->n_kv_rows_swa > W) p->n_kv_rows_swa = W;
        p->n_kv_swa = (top + AG_KV_PAD - 1) / AG_KV_PAD * AG_KV_PAD;
        if (p->n_kv_swa < AG_KV_PAD) p->n_kv_swa = AG_KV_PAD;
        if (p->n_kv_swa > W) p->n_kv_swa = W;
        if (s->n_slots > 1) p->n_kv_swa = W * s->n_slots;
    }
    p->kv_off = p->swa_off = -1;
    if (n_seqs == 1 && s->m->fam->one_slot_dense && !getenv("AG_ROWS_ALWAYS") && !s->ki) {
        const int sl = seqs[0];
        if (s->swa_pos) {
            const int t = ring_used_top(s, sl);
            p->swa_off = sl * s->swa_cells;
            p->n_kv_swa = (t + AG_KV_PAD - 1) / AG_KV_PAD * AG_KV_PAD;
            if (p->n_kv_swa < AG_KV_PAD) p->n_kv_swa = AG_KV_PAD;
            if (p->n_kv_swa > s->swa_cells) p->n_kv_swa = s->swa_cells;
            p->n_kv_rows_swa = p->n_kv_swa;
        }
        const int nb = s->n_blocks_of[sl], b0 = nb > 0 ? s->blocks[sl * s->n_blocks] : 0;
        int in_order = nb > 0;
        for (int b = 1; b < nb && in_order; b++) in_order = s->blocks[sl * s->n_blocks + b] == b0 + b;
        if (in_order && b0 * AG_BLOCK + p->n_kv_rows <= s->n_cells) p->kv_off = b0 * AG_BLOCK;
    }
}

static size_t graph_meta_size(void) { return ggml_tensor_overhead() * AG_GRAPH_NODES + ggml_graph_overhead_custom(AG_GRAPH_NODES, false); }

static struct ggml_context *graph_ctx_in(void *meta) {
    struct ggml_init_params ip = {graph_meta_size(), meta, true};
    return ggml_init(ip);
}

static struct ggml_context *graph_ctx(ag_session *s) { return graph_ctx_in(s->meta); }

static bool trace_tensor(struct ggml_tensor *t, bool ask, void *ud);

static double prof_t, prof_expert[128], prof_rest[128], prof_tail, prof_in[128], prof_mid[128];
static int prof_last = -1, prof_passes;
static double prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static bool profile_tensor(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    int il = -1, kind = 0;
    if (sscanf(t->name, "ffn_moe_topk-%d", &il) == 1) kind = 1;
    else if (sscanf(t->name, "ffn_moe_out-%d", &il) == 1) kind = 2;
    else if (strcmp(t->name, "result_output") == 0) kind = 3;
    else if (sscanf(t->name, "ffn_moe_up-%d", &il) == 1) kind = 4;
    else if (sscanf(t->name, "ffn_moe_down-%d", &il) == 1) kind = 5;
    if (ask) return kind != 0;
    const double now = prof_now();
    if (kind == 1) {
        if (il == 0) prof_t = now;
        else if (prof_last >= 0 && il < 128) prof_rest[il - 1] += now - prof_t;
        prof_t = now;
    } else if (kind == 4 && il >= 0 && il < 128) {
        prof_in[il] += now - prof_t;
        prof_expert[il] += now - prof_t;
        prof_t = now;
    } else if (kind == 5 && il >= 0 && il < 128) {
        prof_mid[il] += now - prof_t;
        prof_expert[il] += now - prof_t;
        prof_t = now;
    } else if (kind == 2 && il >= 0 && il < 128) {
        prof_expert[il] += now - prof_t;
        prof_t = now;
        prof_last = il;
    } else if (kind == 3) {
        prof_tail += now - prof_t;
        prof_last = -1;
        if (t->ne[1] == 1 && ++prof_passes % 64 == 0) {
            double e = 0, r = 0;
            fprintf(stderr, "profile, a word's ms over %d passes: the experts, layer by layer:", prof_passes);
            for (int i = 0; i < 40; i++) { fprintf(stderr, " %.2f", prof_expert[i] / prof_passes); e += prof_expert[i]; r += prof_rest[i]; }
            double in = 0, mid = 0, e22 = 0;
            for (int i = 0; i < 22; i++) { in += prof_in[i]; mid += prof_mid[i]; e22 += prof_expert[i]; }
            fprintf(stderr, "\nprofile: experts %.1f ms, the rest of the layers %.1f ms, the output head %.1f ms\n", e / prof_passes,
                    r / prof_passes, prof_tail / prof_passes);
            fprintf(stderr, "profile, the first 22 layers' experts: the hand-off and up %.2f ms a layer, gate SwiGLU and down %.2f, "
                    "the weighting and sum %.2f\n", in / prof_passes / 22, mid / prof_passes / 22,
                    (e22 - in - mid) / prof_passes / 22);
        }
    }
    return true;
}

ag_session *ag_session_new(ag_model *m, char *why, size_t why_len) { return ag_session_new_slots(m, 1, why, why_len); }

ag_session *ag_session_new_slots(ag_model *m, int n_slots, char *why, size_t why_len) {
    if (n_slots < 1) {
        ag_say(why, why_len, "a session needs at least one slot (asked %d)", n_slots);
        return NULL;
    }
    if (!m->card) {
        ag_say(why, why_len, "the model is not placed on a card (ag_model_place); AIGearbox never works it on the CPU alone");
        return NULL;
    }
    if (n_slots > m->place.n_slots) {
        ag_say(why, why_len, "the model was placed for %d conversations at once and %d were asked; place it for them (its fit counts "
               "each one's cache and state)", m->place.n_slots, n_slots);
        return NULL;
    }
    ag_session *s = calloc(1, sizeof(*s));
    s->m = m;
    s->n_ctx = m->place.n_ctx;
    s->ubatch = ag_ubatch_for(m, m->place.n_layers_experts_in_memory);
    s->n_slots = n_slots;
    s->past = calloc((size_t)n_slots, sizeof(int));
    s->shift = calloc((size_t)n_slots, sizeof(int));
    s->meta = malloc(graph_meta_size());
    s->n_cells = s->n_ctx * n_slots;
    s->swa_cells = ag_swa_cells(m, s->n_ctx);
    if (s->swa_cells > 0) {
        s->swa_pos = malloc(sizeof(int) * (size_t)s->swa_cells * (size_t)n_slots);
        for (int c = 0; c < s->swa_cells * n_slots; c++) s->swa_pos[c] = -1;
        s->swa_head = calloc((size_t)n_slots, sizeof(int));
        s->swa_cell_of = malloc(sizeof(int) * AG_UBATCH);
    }
    s->n_blocks = s->n_cells / AG_BLOCK;
    s->blocks = calloc((size_t)n_slots * (size_t)s->n_blocks, sizeof(int));
    s->n_blocks_of = calloc((size_t)n_slots, sizeof(int));
    s->block_used = calloc((size_t)s->n_blocks, sizeof(int));
    int nl = m->hp.n_layer;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(6 * nl + 8), NULL, true};
    s->state_ctx = ggml_init(ip);
    s->k = calloc((size_t)nl + 1, sizeof(*s->k));
    s->v = calloc((size_t)nl + 1, sizeof(*s->v));
    s->conv = calloc((size_t)nl, sizeof(*s->conv));
    s->ssm = calloc((size_t)nl, sizeof(*s->ssm));
    s->ssm_snap = calloc((size_t)nl, sizeof(*s->ssm_snap));
    s->conv_snap = calloc((size_t)nl, sizeof(*s->conv_snap));
    s->kv_ram_ctx = ram_state_ctx(m);
    m->fam->state(s);
    if (getenv("AG_CHECK_CAND")) s->check_logits = malloc(sizeof(float) * (size_t)m->hp.n_vocab * (size_t)n_slots);
    s->state_buf = ggml_backend_alloc_ctx_tensors(s->state_ctx, m->card);
    if (!s->state_buf) {
        ag_say(why, why_len, "the card has no room for the session's state (a pool of %d cells for %d slots)", s->n_cells, s->n_slots);
        ag_session_free(s);
        return NULL;
    }
    ggml_backend_buffer_clear(s->state_buf, 0);
    if (s->kv_ram_ctx && ggml_get_first_tensor(s->kv_ram_ctx)) {
        ggml_backend_buffer_type_t ram = ag_ram_buft(m->card);
        s->kv_ram_buf = ram ? ggml_backend_alloc_ctx_tensors_from_buft(s->kv_ram_ctx, ram) : NULL;
        if (!s->kv_ram_buf) {
            ag_say(why, why_len, "the computer's memory has no room pinned for the sparse layers' cache (%d cells for %d slots)", s->n_cells, s->n_slots);
            ag_session_free(s);
            return NULL;
        }
        ggml_backend_buffer_clear(s->kv_ram_buf, 0);
    }

    ggml_backend_t backends[2] = {m->card, m->cpu};
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(m->card_dev);
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), host ? host : ggml_backend_cpu_buffer_type()};
    s->sched = ggml_backend_sched_new(backends, bufts, 2, AG_GRAPH_NODES, false, true);
    const char *trace = getenv("AG_TRACE");
    if (trace && *trace) ggml_backend_sched_set_eval_callback(s->sched, trace_tensor, (void *)trace);
    else if (getenv("AG_PROFILE")) ggml_backend_sched_set_eval_callback(s->sched, profile_tensor, NULL);

    const int ub = s->ubatch;
    int ok = 1, sizes[2][2] = {{1, s->n_ctx < ub ? s->n_ctx : ub}, {n_slots, ub / n_slots > 0 ? ub / n_slots : 1}};
    int all_slots[512];
    for (int k = 0; k < n_slots && k < 512; k++) all_slots[k] = k;
    ag_pass p;
    for (int k = 0; ok && k < (n_slots > 1 ? 2 : 1); k++) {
        pass_shape(s, &p, all_slots, sizes[k][0], sizes[k][1]);
        p.n_kv = p.n_kv_rows = s->n_cells;
        p.n_kv_rows_swa = s->swa_cells;
        p.n_kv_swa = p.swa_off >= 0 ? s->swa_cells : s->swa_cells * n_slots;
        p.seq_run = -1;
        struct ggml_context *c = graph_ctx(s);
        struct ggml_cgraph *gf = ggml_new_graph_custom(c, AG_GRAPH_NODES, false);
        m->fam->graph(s, c, gf, &p);
        ok = ggml_backend_sched_reserve(s->sched, gf);
        ggml_free(c);
    }
    if (ok && getenv("AG_SAY_MEMORY")) {
        fprintf(stderr, "session: %d slots, state %.2f GiB on the card, working memory %.2f GiB on the card and %.2f GiB in memory\n",
                n_slots, ggml_backend_buffer_get_size(s->state_buf) / 1073741824.0,
                ggml_backend_sched_get_buffer_size(s->sched, m->card) / 1073741824.0,
                ggml_backend_sched_get_buffer_size(s->sched, m->cpu) / 1073741824.0);
    }
    if (!ok) {
        ag_say(why, why_len, "the card has no room left for a pass of %d tokens over %d of cache", p.n, s->n_ctx);
        ag_session_free(s);
        return NULL;
    }
    return s;
}

static int trace_wanted(const char *name, const char *list) {
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ',');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        if (n && strncmp(name, p, n) == 0) return 1;
        if (!e) break;
        p = e + 1;
    }
    return 0;
}

static bool trace_tensor(struct ggml_tensor *t, bool ask, void *ud) {
    if (ask) return trace_wanted(t->name, (const char *)ud);
    const char *ids_to = getenv("AG_TRACE_IDS");
    if (ids_to && t->type == GGML_TYPE_I32 && t->nb[0] == sizeof(int32_t) && t->ne[2] == 1 && t->ne[3] == 1) {
        static FILE *ids;
        if (!ids) ids = fopen(ids_to, "ab");
        const size_t ne0 = (size_t)t->ne[0], ne1 = (size_t)t->ne[1], span = ggml_nbytes(t);
        char *raw = ids ? malloc(span) : NULL;
        int32_t *v = raw ? malloc(ne0 * ne1 * sizeof(int32_t)) : NULL;
        if (v) {
            const char *dash = strrchr(t->name, '-');
            const int32_t rec[4] = {dash ? atoi(dash + 1) : -1, (int32_t)ne0, (int32_t)ne1, 0};
            ggml_backend_tensor_get(t, raw, 0, span);
            for (size_t r = 0; r < ne1; r++) memcpy(v + r * ne0, raw + r * t->nb[1], ne0 * sizeof(int32_t));
            fwrite(rec, sizeof rec, 1, ids);
            fwrite(v, sizeof(int32_t), ne0 * ne1, ids);
            fflush(ids);
        }
        free(raw), free(v);
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        uint64_t h = 1469598103934665603ULL;
        const size_t nb = ggml_is_contiguous(t) ? ggml_nbytes(t) : 0;
        unsigned char *raw = nb ? malloc(nb) : NULL;
        if (raw) {
            ggml_backend_tensor_get(t, raw, 0, nb);
            for (size_t i = 0; i < nb; i++) h = (h ^ raw[i]) * 1099511628211ULL;
            free(raw);
            fprintf(stderr, "trace %-26s type %s [%lld,%lld,%lld,%lld] bytes %016llx\n", t->name, ggml_type_name(t->type), (long long)t->ne[0],
                    (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], (unsigned long long)h);
        } else fprintf(stderr, "trace %-26s type %s, not summed\n", t->name, ggml_type_name(t->type));
        return true;
    }
    const size_t n = (size_t)ggml_nelements(t), row = (size_t)t->ne[0];
    float *b = malloc(n * sizeof(float));
    if (!b) return true;
    ggml_backend_tensor_get(t, b, 0, n * sizeof(float));
    double sum = 0, abs_sum = 0, last = 0;
    for (size_t i = 0; i < n; i++) { sum += b[i]; abs_sum += fabs(b[i]); }
    for (size_t i = n - row; i < n; i++) last += b[i];
    fprintf(stderr, "trace %-26s [%lld,%lld,%lld] sum %.6f abs %.6f last %.6f first %.6f %.6f %.6f\n", t->name, (long long)t->ne[0],
            (long long)t->ne[1], (long long)t->ne[2], sum, abs_sum, last, b[0], b[1], b[2]);
    if (getenv("AG_TRACE_LAST")) {
        const int64_t ne0 = t->ne[0], rows_per = t->ne[2] > 1 ? t->ne[1] : 1, ntok = t->ne[2] > 1 ? t->ne[2] : t->ne[1];
        const float *lt = b + (size_t)(ntok - 1) * (size_t)rows_per * (size_t)ne0;
        for (int64_t r = 0; r < rows_per && ne0 >= 6; r++) {
            const float *q = lt + (size_t)r * (size_t)ne0;
            fprintf(stderr, "      last %lld: %.4f %.4f %.4f ... %.4f %.4f %.4f\n", (long long)r, q[0], q[1], q[2], q[ne0 - 3], q[ne0 - 2], q[ne0 - 1]);
        }
    }
    const char *tk = getenv("AG_TRACE_TOKENS");
    int want_n = 0, off = 0;
    if (tk && sscanf(tk, "%d:%n", &want_n, &off) == 1 && want_n > 0 && n % (size_t)want_n == 0 &&
        (t->ne[1] == want_n || t->ne[2] == want_n || t->ne[3] == want_n)) {
        const size_t per = n / (size_t)want_n;
        fprintf(stderr, "      tokens:");
        for (const char *q = tk + off; *q;) {
            const int i = atoi(q);
            double ts = 0;
            if (i >= 0 && i < want_n) for (size_t j = 0; j < per; j++) ts += b[(size_t)i * per + j];
            fprintf(stderr, " %d %.5f", i, ts);
            const char *e = strchr(q, ',');
            if (!e) break;
            q = e + 1;
        }
        fprintf(stderr, "\n");
    }
    free(b);
    return true;
}

static void qsa_trace(ag_session *s, int n_seqs, const int *seqs) {
    static int pass_no = 0;
    const char *to = getenv("AG_QSA_TRACE");
    if (!to) return;
    static int said = 0;
    if (!s->qsa_trace && !(s->qsa_trace = fopen(to, "ab"))) {
        if (!said++) fprintf(stderr, "AG_QSA_TRACE: %s not opened: %s\n", to, strerror(errno));
        return;
    }
    pass_no++;
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        struct ggml_tensor *t = s->qsa_top[il];
        if (!t) continue;
        if (!t->buffer || t->type != GGML_TYPE_I32) {
            if (!said++) fprintf(stderr, "AG_QSA_TRACE: layer %d's picks not read: %s, type %s\n", il, t->buffer ? "kept" : "no buffer", ggml_type_name(t->type));
            continue;
        }
        const size_t bytes = ggml_nbytes(t);
        int32_t *ids = malloc(bytes);
        if (!ids) continue;
        ggml_backend_tensor_get(t, ids, 0, bytes);
        const int32_t rec[8] = {il, (int32_t)t->ne[0], (int32_t)t->ne[1], (int32_t)t->ne[2], n_seqs, seqs[0], s->past[seqs[0]], pass_no};
        fwrite(rec, sizeof rec, 1, s->qsa_trace);
        fwrite(ids, bytes, 1, s->qsa_trace);
        free(ids);
    }
    fflush(s->qsa_trace);
}

void ag_session_free(ag_session *s) {
    if (!s) return;
    free(s->check_logits);
    if (s->sched) ggml_backend_sched_free(s->sched);
    if (s->state_buf) ggml_backend_buffer_free(s->state_buf);
    if (s->state_ctx) ggml_free(s->state_ctx);
    free(s->k);
    free(s->ki);
    free(s->tab);
    ag_qsa_pool_free(s->qpool);
    free(s->etab), free(s->esel);
    ag_expert_pool_free(s->epool);
    if (s->kv_ram_buf) ggml_backend_buffer_free(s->kv_ram_buf);
    if (s->kv_ram_ctx) ggml_free(s->kv_ram_ctx);
    free(s->qsa_top);
    if (s->qsa_trace) fclose(s->qsa_trace);
    free(s->v);
    free(s->conv);
    free(s->ssm);
    free(s->ssm_snap);
    free(s->conv_snap);
    free(s->past);
    free(s->shift);
    if (s->g_ctx) ggml_free(s->g_ctx);
    free(s->meta);
    if (s->mtp_g_ctx) ggml_free(s->mtp_g_ctx);
    if (s->mtp_sched) ggml_backend_sched_free(s->mtp_sched);
    free(s->mtp_meta);
    free(s->blocks);
    free(s->n_blocks_of);
    free(s->block_used);
    free(s->swa_pos);
    free(s->swa_head);
    free(s->swa_cell_of);
    free(s);
}

int ag_session_n_past(const ag_session *s) { return s->past[0]; }
int ag_session_slots(const ag_session *s) { return s->n_slots; }
int ag_session_ubatch(const ag_session *s) { return s->ubatch > 0 ? s->ubatch : AG_UBATCH; }
int ag_session_slot_past(const ag_session *s, int slot) { return slot >= 0 && slot < s->n_slots ? s->past[slot] : -1; }

static size_t ring_bytes(const ag_session *s, const struct ggml_tensor *t);

int ag_session_window(const ag_session *s) { return s->swa_pos ? s->m->hp.n_swa : 0; }

static int ring_pos_min(const ag_session *s, int sl) {
    const int *pos = s->swa_pos + (size_t)sl * s->swa_cells;
    int mn = -1;
    for (int c = 0; c < s->swa_cells; c++)
        if (pos[c] >= 0 && (mn < 0 || pos[c] < mn)) mn = pos[c];
    return mn;
}

int ag_session_slot_pos_min(const ag_session *s, int slot) {
    if (slot < 0 || slot >= s->n_slots) return -1;
    return s->swa_pos ? ring_pos_min(s, slot) : s->past[slot] - 1;
}

int ag_session_state_pos_min(const ag_session *s, const void *state) { return s->swa_pos ? ((const int *)state)[1] : -1; }

void ag_session_reset(ag_session *s) {
    ggml_backend_buffer_clear(s->state_buf, 0);
    for (int k = 0; s->swa_pos && k < s->n_slots; k++) { ring_cut(s, k, 0); s->swa_head[k] = 0; }
    memset(s->past, 0, sizeof(int) * (size_t)s->n_slots);
    memset(s->n_blocks_of, 0, sizeof(int) * (size_t)s->n_slots);
    memset(s->block_used, 0, sizeof(int) * (size_t)s->n_blocks);
}

int ag_session_free_blocks(const ag_session *s) {
    int n = 0;
    for (int b = 0; b < s->n_blocks; b++) n += !s->block_used[b];
    return n;
}

int ag_session_slot_spare(const ag_session *s, int slot) { return s->n_blocks_of[slot] * AG_BLOCK - s->past[slot]; }
int ag_session_pool_cells(const ag_session *s) { return s->n_cells; }

int ag_session_blocks_needed(const ag_session *s, int slot, int n_more) {
    const int need = (s->past[slot] + n_more + AG_BLOCK - 1) / AG_BLOCK - s->n_blocks_of[slot];
    return need > 0 ? need : 0;
}

static size_t ring_bytes(const ag_session *s, const struct ggml_tensor *t) { return t->nb[1] * (size_t)s->swa_cells; }

static size_t state_bytes_for(const ag_session *s, int n_ring) {
    size_t b = s->swa_pos ? sizeof(int) * (2 + (size_t)n_ring) : 0;
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        b += (s->conv[il] ? s->conv[il]->nb[1] : 0) + (s->ssm[il] ? s->ssm[il]->nb[1] : 0);
        if (ag_layer_ring(s, il)) b += (s->k[il]->nb[1] + s->v[il]->nb[1]) * (size_t)n_ring;
    }
    return b;
}

static int ring_kept(const ag_session *s, int sl, int *cells);

size_t ag_session_slot_state_size(const ag_session *s) {
    const int w = s->swa_pos ? s->m->hp.n_swa : 0;
    return state_bytes_for(s, s->swa_pos ? (w > 0 && w < s->swa_cells ? w : s->swa_cells) : 0);
}

size_t ag_session_slot_state_used(const ag_session *s, int slot) { return state_bytes_for(s, s->swa_pos ? ring_kept(s, slot, NULL) : 0); }

size_t ag_session_state_bytes(const ag_session *s, const void *state) { return state_bytes_for(s, s->swa_pos ? ((const int *)state)[0] : 0); }

static int ring_kept(const ag_session *s, int sl, int *cells) {
    const int W = s->swa_cells;
    const int *pos = s->swa_pos + (size_t)sl * W;
    int pmax = -1, n = 0;
    for (int c = 0; c < W; c++)
        if (pos[c] > pmax) pmax = pos[c];
    for (int c = 0; c < W; c++)
        if (pos[c] >= 0 && !swa_masked(&s->m->hp, pos[c], pmax)) {
            if (cells) cells[n] = c;
            n++;
        }
    return n;
}

static void ring_rows_get(const ag_session *s, struct ggml_tensor *t, int sl, const int *cells, int n, char *dst) {
    const size_t row = t->nb[1], base = (size_t)sl * (size_t)s->swa_cells;
    for (int i = 0; i < n;) {
        int j = i + 1;
        while (j < n && cells[j] == cells[j - 1] + 1) j++;
        ggml_backend_tensor_get(t, dst + (size_t)i * row, (base + (size_t)cells[i]) * row, (size_t)(j - i) * row);
        i = j;
    }
}

void ag_session_save_slot(const ag_session *s, int slot, void *buf) {
    char *b = buf;
    int *kept = s->swa_pos ? malloc(sizeof(int) * (size_t)s->swa_cells) : NULL;
    const int n = kept ? ring_kept(s, slot, kept) : 0;
    if (kept) {
        int *meta = (int *)b;
        meta[0] = n;
        meta[1] = ring_pos_min(s, slot);
        for (int i = 0; i < n; i++) meta[2 + i] = s->swa_pos[(size_t)slot * s->swa_cells + kept[i]];
        b += sizeof(int) * (2 + (size_t)n);
    }
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        if (s->conv[il]) { ggml_backend_tensor_get(s->conv[il], b, (size_t)slot * s->conv[il]->nb[1], s->conv[il]->nb[1]); b += s->conv[il]->nb[1]; }
        if (s->ssm[il]) { ggml_backend_tensor_get(s->ssm[il], b, (size_t)slot * s->ssm[il]->nb[1], s->ssm[il]->nb[1]); b += s->ssm[il]->nb[1]; }
        if (ag_layer_ring(s, il)) {
            ring_rows_get(s, s->k[il], slot, kept, n, b);
            b += s->k[il]->nb[1] * (size_t)n;
            ring_rows_get(s, s->v[il], slot, kept, n, b);
            b += s->v[il]->nb[1] * (size_t)n;
        }
    }
    free(kept);
}

int ag_session_copy_state(ag_session *s, int from, int to, char *why, size_t why_len) {
    if (from < 0 || to < 0 || from >= s->n_slots || to >= s->n_slots || from == to) {
        ag_say(why, why_len, "the state of slot %d cannot be copied to slot %d", from, to);
        return -1;
    }
    const int nl = s->m->hp.n_layer;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(6 * nl + 8) + ggml_graph_overhead(), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph(c);
    for (int il = 0; il < nl; il++) {
        const int ring = ag_layer_ring(s, il);
        struct ggml_tensor *ts[2] = {ring ? s->k[il] : s->conv[il], ring ? s->v[il] : s->ssm[il]};
        for (int k = 0; k < 2; k++) {
            struct ggml_tensor *t = ts[k];
            if (!t) continue;
            const size_t row = ring ? ring_bytes(s, t) : t->nb[1];
            struct ggml_tensor *a = ggml_view_1d(c, t, (int64_t)(row / ggml_type_size(t->type)), (size_t)from * row);
            struct ggml_tensor *b = ggml_view_1d(c, t, (int64_t)(row / ggml_type_size(t->type)), (size_t)to * row);
            ggml_backend_view_init(a);
            ggml_backend_view_init(b);
            struct ggml_tensor *cp = ggml_cpy(c, a, b);
            ggml_backend_view_init(cp);
            ggml_build_forward_expand(gf, cp);
        }
    }
    const enum ggml_status st = ggml_backend_graph_compute(s->m->card, gf);
    ggml_free(c);
    if (st != GGML_STATUS_SUCCESS) { ag_say(why, why_len, "the state could not be copied on the card (status %d)", (int)st); return -1; }
    if (s->swa_pos) {
        memcpy(s->swa_pos + (size_t)to * s->swa_cells, s->swa_pos + (size_t)from * s->swa_cells, sizeof(int) * (size_t)s->swa_cells);
        s->swa_head[to] = s->swa_head[from];
    }
    return 0;
}

static int ring_put_at(ag_session *s, int sl, int n) {
    ring_cut(s, sl, 0);
    int h = s->swa_head[sl];
    if (h > 2 * n) h = 0;
    if (h >= s->swa_cells) h = 0;
    return h;
}

void ag_session_load_slot(ag_session *s, int slot, const void *buf) {
    const char *b = buf;
    const int W = s->swa_cells;
    int n = 0, h = 0;
    if (s->swa_pos) {
        const int *meta = (const int *)b;
        n = meta[0];
        h = ring_put_at(s, slot, n);
        for (int i = 0; i < n; i++) s->swa_pos[(size_t)slot * W + (h + i) % W] = meta[2 + i];
        if (n > 0) s->swa_head[slot] = (h + n - 1) % W + 1;
        b += sizeof(int) * (2 + (size_t)n);
    }
    const int first = n < W - h ? n : W - h;
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        if (s->conv[il]) { ggml_backend_tensor_set(s->conv[il], b, (size_t)slot * s->conv[il]->nb[1], s->conv[il]->nb[1]); b += s->conv[il]->nb[1]; }
        if (s->ssm[il]) { ggml_backend_tensor_set(s->ssm[il], b, (size_t)slot * s->ssm[il]->nb[1], s->ssm[il]->nb[1]); b += s->ssm[il]->nb[1]; }
        if (ag_layer_ring(s, il)) {
            struct ggml_tensor *ts[2] = {s->k[il], s->v[il]};
            for (int k = 0; k < 2; k++) {
                const size_t row = ts[k]->nb[1], base = (size_t)slot * (size_t)W;
                if (first > 0) ggml_backend_tensor_set(ts[k], b, (base + (size_t)h) * row, (size_t)first * row);
                if (n > first) ggml_backend_tensor_set(ts[k], b + (size_t)first * row, base * row, (size_t)(n - first) * row);
                b += row * (size_t)n;
            }
        }
    }
}

static size_t cell_bytes(const ag_session *s, int il) {
    return s->k[il]->nb[1] + s->v[il]->nb[1] + (s->ki && s->ki[il] ? s->ki[il]->nb[1] : 0);
}

size_t ag_session_slot_full_size(const ag_session *s, int slot) {
    size_t n = ag_session_slot_state_used(s, slot);
    for (int il = 0; il < s->m->hp.n_layer; il++)
        if (s->k[il] && !ag_layer_ring(s, il)) n += cell_bytes(s, il) * (size_t)s->past[slot];
    return n;
}

size_t ag_session_full_size_for(const ag_session *s, int n_tokens) {
    size_t n = ag_session_slot_state_size(s);
    for (int il = 0; il < s->m->hp.n_layer; il++)
        if (s->k[il] && !ag_layer_ring(s, il)) n += cell_bytes(s, il) * (size_t)n_tokens;
    return n;
}

static void slot_cells(ag_session *s, int slot, char *b, int put) {
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        if (!s->k[il] || ag_layer_ring(s, il)) continue;
        const size_t rk = s->k[il]->nb[1], rv = s->v[il]->nb[1];
        for (int pos = 0; pos < s->past[slot];) {
            const int run = AG_BLOCK - pos % AG_BLOCK < s->past[slot] - pos ? AG_BLOCK - pos % AG_BLOCK : s->past[slot] - pos;
            const size_t cell = (size_t)cell_of(s, slot, pos);
            struct ggml_tensor *ki = s->ki ? s->ki[il] : NULL;
            const size_t ri = ki ? ki->nb[1] : 0;
            if (put) {
                ggml_backend_tensor_set(s->k[il], b, cell * rk, rk * (size_t)run); b += rk * (size_t)run;
                ggml_backend_tensor_set(s->v[il], b, cell * rv, rv * (size_t)run); b += rv * (size_t)run;
                if (ki) { ggml_backend_tensor_set(ki, b, cell * ri, ri * (size_t)run); b += ri * (size_t)run; }
            } else {
                ggml_backend_tensor_get(s->k[il], b, cell * rk, rk * (size_t)run); b += rk * (size_t)run;
                ggml_backend_tensor_get(s->v[il], b, cell * rv, rv * (size_t)run); b += rv * (size_t)run;
                if (ki) { ggml_backend_tensor_get(ki, b, cell * ri, ri * (size_t)run); b += ri * (size_t)run; }
            }
            pos += run;
        }
    }
}

void ag_session_save_slot_full(const ag_session *s, int slot, void *buf) {
    ag_session_save_slot(s, slot, buf);
    slot_cells((ag_session *)s, slot, (char *)buf + ag_session_state_bytes(s, buf), 0);
}

int ag_session_load_slot_full(ag_session *s, int slot, const void *buf, int n_tokens) {
    if (slot < 0 || slot >= s->n_slots || n_tokens < 0 || n_tokens > s->n_cells) return -1;
    ag_session_reset_slot(s, slot);
    if (take_blocks(s, slot, n_tokens) != 0) { ag_session_reset_slot(s, slot); return -1; }
    s->past[slot] = n_tokens;
    ag_session_load_slot(s, slot, buf);
    slot_cells(s, slot, (char *)buf + ag_session_state_bytes(s, buf), 1);
    return 0;
}

void *ag_session_pinned_new(ag_session *s, size_t n, void **base) {
    ggml_backend_buffer_type_t host = s->m->card_dev ? ggml_backend_dev_host_buffer_type(s->m->card_dev) : NULL;
    ggml_backend_buffer_t b = host ? ggml_backend_buft_alloc_buffer(host, n) : NULL;
    *base = b ? ggml_backend_buffer_get_base(b) : NULL;
    return b;
}

void ag_session_pinned_free(void *h) {
    if (h) ggml_backend_buffer_free((ggml_backend_buffer_t)h);
}

int ag_session_share_start(ag_session *s, int dst, int src, int n) {
    if (dst == src || dst < 0 || src < 0 || dst >= s->n_slots || src >= s->n_slots || n <= 0 || n > s->past[src] || s->past[dst] != 0 ||
        s->n_blocks_of[dst] != 0) return -1;
    const int full = n / AG_BLOCK, rem = n % AG_BLOCK;
    for (int b = 0; b < full; b++) {
        const int blk = s->blocks[src * s->n_blocks + b];
        s->blocks[dst * s->n_blocks + b] = blk;
        s->block_used[blk]++;
    }
    s->n_blocks_of[dst] = full;
    if (rem > 0) {
        int b = 0;
        while (b < s->n_blocks && s->block_used[b]) b++;
        if (b == s->n_blocks) { ag_session_reset_slot(s, dst); return -1; }
        s->block_used[b] = 1;
        s->blocks[dst * s->n_blocks + s->n_blocks_of[dst]++] = b;
        const size_t from = (size_t)s->blocks[src * s->n_blocks + full] * AG_BLOCK, to = (size_t)b * AG_BLOCK;
        for (int il = 0; il < s->m->hp.n_layer; il++) {
            if (!s->k[il] || ag_layer_ring(s, il)) continue;
            struct ggml_tensor *kv[3] = {s->k[il], s->v[il], s->ki ? s->ki[il] : NULL};
            for (int t = 0; t < 3; t++) {
                if (!kv[t]) continue;
                const size_t row = kv[t]->nb[1], len = row * (size_t)rem;
                void *tmp = malloc(len);
                ggml_backend_tensor_get(kv[t], tmp, from * row, len);
                ggml_backend_tensor_set(kv[t], tmp, to * row, len);
                free(tmp);
            }
        }
    }
    s->past[dst] = n;
    return 0;
}

void ag_session_truncate_slot(ag_session *s, int slot, int n) {
    if (slot < 0 || slot >= s->n_slots || n < 0 || n > s->past[slot]) return;
    if (s->qpool) ag_qsa_pool_forget(s, slot);
    const int keep = (n + AG_BLOCK - 1) / AG_BLOCK;
    for (int b = keep; b < s->n_blocks_of[slot]; b++) s->block_used[s->blocks[slot * s->n_blocks + b]]--;
    if (s->n_blocks_of[slot] > keep) s->n_blocks_of[slot] = keep;
    s->past[slot] = n;
    ring_cut(s, slot, n);
}

void ag_session_set_shift(ag_session *s, int slot, int shift) {
    if (slot >= 0 && slot < s->n_slots) s->shift[slot] = shift;
}

int ag_session_shift(const ag_session *s, int slot) { return slot >= 0 && slot < s->n_slots ? s->shift[slot] : 0; }

int ag_session_pass_embd(ag_session *s, int slot, int n, const float *embd, const int32_t *pos4, int noncausal_swa, char *why, size_t why_len) {
    if (slot < 0 || slot >= s->n_slots || n < 1 || n > s->ubatch || !embd || !pos4) {
        ag_say(why, why_len, "a picture's pass of %d tokens for slot %d is not one this session takes", n, slot);
        return -1;
    }
    if (s->past[slot] + n > s->n_cells) {
        ag_say(why, why_len, "slot %d would hold %d tokens, past the pool's %d cells", slot, s->past[slot] + n, s->n_cells);
        return -1;
    }
    const int seqs[1] = {slot};
    s->noncausal_swa = noncausal_swa;
    const int rc = one_pass_ex(s, NULL, embd, pos4, seqs, 1, n, NULL, -1, NULL, 0, NULL, NULL, why, why_len);
    s->noncausal_swa = 0;
    return rc;
}

int ag_session_pass_hidden(ag_session *s, int slot, int n, const int32_t *tokens, const float *embd, float *hidden, float *logits, char *why,
                           size_t why_len) {
    if (slot < 0 || slot >= s->n_slots || n < 1 || n > s->ubatch || (!tokens && !embd) || !hidden) {
        ag_say(why, why_len, "a pass of %d tokens for slot %d is not one this session takes", n, slot);
        return -1;
    }
    if (s->past[slot] + n > s->n_cells) {
        ag_say(why, why_len, "slot %d would hold %d tokens, past the pool's %d cells", slot, s->past[slot] + n, s->n_cells);
        return -1;
    }
    const int seqs[1] = {slot};
    s->hidden_to = hidden;
    const int rc = one_pass_ex(s, embd ? NULL : tokens, embd, NULL, seqs, 1, n, NULL, 0, logits, 0, NULL, NULL, why, why_len);
    s->hidden_to = NULL;
    return rc;
}

int ag_session_pass_hidden_rows(ag_session *s, int slot, int n, const int32_t *tokens, float *hidden, char *why, size_t why_len) {
    if (slot < 0 || slot >= s->n_slots || n < 1 || n > s->ubatch || !tokens || !hidden) {
        ag_say(why, why_len, "a pass of %d tokens for slot %d is not one this session takes", n, slot);
        return -1;
    }
    if (s->past[slot] + n > s->n_cells) {
        ag_say(why, why_len, "slot %d would hold %d tokens, past the pool's %d cells", slot, s->past[slot] + n, s->n_cells);
        return -1;
    }
    const int seqs[1] = {slot};
    int *outs = malloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) outs[i] = i;
    s->hidden_to = hidden;
    const int rc = one_pass_ex(s, tokens, NULL, NULL, seqs, 1, n, outs, n, NULL, 0, NULL, NULL, why, why_len);
    s->hidden_to = NULL;
    free(outs);
    return rc;
}

int ag_session_pass_embd_hidden_rows(ag_session *s, int slot, int n, const float *embd, const int32_t *pos4, int noncausal_swa, float *hidden,
                                     char *why, size_t why_len) {
    if (slot < 0 || slot >= s->n_slots || n < 1 || n > s->ubatch || !embd || !pos4 || !hidden) {
        ag_say(why, why_len, "a picture's pass of %d tokens for slot %d is not one this session takes", n, slot);
        return -1;
    }
    if (s->past[slot] + n > s->n_cells) {
        ag_say(why, why_len, "slot %d would hold %d tokens, past the pool's %d cells", slot, s->past[slot] + n, s->n_cells);
        return -1;
    }
    const int seqs[1] = {slot};
    int *outs = malloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) outs[i] = i;
    s->hidden_to = hidden, s->noncausal_swa = noncausal_swa;
    const int rc = one_pass_ex(s, NULL, embd, pos4, seqs, 1, n, outs, n, NULL, 0, NULL, NULL, why, why_len);
    s->hidden_to = NULL, s->noncausal_swa = 0;
    free(outs);
    return rc;
}

void ag_session_reset_slot(ag_session *s, int slot) {
    if (slot < 0 || slot >= s->n_slots) return;
    if (s->qpool) ag_qsa_pool_forget(s, slot);
    s->shift[slot] = 0;
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        if (s->conv[il]) ggml_backend_tensor_memset(s->conv[il], 0, (size_t)slot * s->conv[il]->nb[1], s->conv[il]->nb[1]);
        if (s->ssm[il]) ggml_backend_tensor_memset(s->ssm[il], 0, (size_t)slot * s->ssm[il]->nb[1], s->ssm[il]->nb[1]);
    }
    for (int b = 0; b < s->n_blocks_of[slot]; b++) s->block_used[s->blocks[slot * s->n_blocks + b]]--;
    s->n_blocks_of[slot] = 0;
    s->past[slot] = 0;
    ring_cut(s, slot, 0);
}

static double t_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
double ag_times[4];
long ag_times_n;

static int one_pass_ex(ag_session *s, const int32_t *tokens, const float *embd, const int32_t *pos4, const int *seqs, int n_seqs, int nst,
                       const int *outs, int n_outs, float *logits, int n_cand, int32_t *cand_ids, float *cand_vals, char *why, size_t why_len);
static int one_pass(ag_session *s, const int32_t *tokens, const int *seqs, int n_seqs, int nst, const int *outs, int n_outs, float *logits,
                    int n_cand, int32_t *cand_ids, float *cand_vals, char *why, size_t why_len) {
    return one_pass_ex(s, tokens, NULL, NULL, seqs, n_seqs, nst, outs, n_outs, logits, n_cand, cand_ids, cand_vals, why, why_len);
}

static int one_pass_ex(ag_session *s, const int32_t *tokens, const float *embd, const int32_t *pos4, const int *seqs, int n_seqs, int nst,
                       const int *outs, int n_outs, float *logits, int n_cand, int32_t *cand_ids, float *cand_vals, char *why, size_t why_len) {
    const ag_model *m = s->m;
    const double ta = t_ms();
    for (int q = 0; q < n_seqs; q++)
        if (take_blocks(s, seqs[q], s->past[seqs[q]] + nst) != 0) {
            ag_say(why, why_len, "the cache's pool has no free block for slot %d (%d blocks of %d cells, all held)", seqs[q], s->n_blocks, AG_BLOCK);
            return -1;
        }
    if (s->swa_pos && !s->mtp_next)
        for (int q = 0; q < n_seqs; q++) ring_place(s, seqs[q], s->past[seqs[q]], nst, s->swa_cell_of + q * nst);
    ag_pass p;
    pass_shape(s, &p, seqs, n_seqs, nst);
    p.mtp = s->mtp_next;
    p.hid_row0 = p.mtp ? s->mtp_row0 : 0;
    p.mtp_chain = p.mtp && s->mtp_chain;
    p.draft = s->draft_next;
    p.snap = !p.mtp && !p.draft && n_seqs == 1 && s->check_next == nst ? s->check_next : 0;
    if (p.snap && tokens)
        for (int i = 0; i < nst; i++) s->check_tok[i] = tokens[i];
    s->mtp_next = 0, s->check_next = 0, s->draft_next = 0;
    p.hidden_on = s->hidden_to != NULL;
    p.fam_shape = m->fam->shape ? m->fam->shape(s, &p) : 0;
    const int alt = p.mtp || p.draft;
    if (alt && !s->mtp_sched) {
        ggml_backend_t backends[2] = {m->card, m->cpu};
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(m->card_dev);
        ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), host ? host : ggml_backend_cpu_buffer_type()};
        s->mtp_sched = ggml_backend_sched_new(backends, bufts, 2, AG_GRAPH_NODES, false, true);
        s->mtp_meta = malloc(graph_meta_size());
    }
    ggml_backend_sched_t sched = alt ? s->mtp_sched : s->sched;
    struct ggml_context **gc = alt ? &s->mtp_g_ctx : &s->g_ctx;
    struct ggml_cgraph **ggf = alt ? &s->mtp_g_gf : &s->g_gf;
    ag_pass *gp = alt ? &s->mtp_g_pass : &s->g_pass;
    int *gok = alt ? &s->mtp_g_ok : &s->g_ok;
    void *meta = alt ? s->mtp_meta : s->meta;
    if (outs && n_outs > 0) p.n_out = n_outs;
    if (n_outs < 0) p.n_out = 0;
    p.n_cand = n_cand;
    int *oidx = malloc(sizeof(int) * (size_t)(p.n_out > 0 ? p.n_out : 1));
    for (int q = 0; q < p.n_out; q++) oidx[q] = outs && n_outs > 0 ? outs[q] : q * nst + nst - 1;
    p.n_slice_out = 0;
    for (int q = 0; q < n_seqs; q++) {
        int k = 0;
        for (int j = 0; j < p.n_out; j++) k += oidx[j] / nst == q;
        if (k > p.n_slice_out) p.n_slice_out = k;
    }
    p.embd_in = embd != NULL;
    const int n = p.n;
    struct ggml_cgraph *gf;
    const ag_pass *g = gp;
    if (*gok && g->n == p.n && g->n_seqs == p.n_seqs && g->n_seq_tokens == p.n_seq_tokens && g->n_kv == p.n_kv &&
        g->n_kv_rows == p.n_kv_rows && g->n_kv_rows_swa == p.n_kv_rows_swa && g->n_kv_swa == p.n_kv_swa && g->kv_off == p.kv_off && g->swa_off == p.swa_off && g->n_out == p.n_out && g->n_cand == p.n_cand && g->mtp == p.mtp && g->draft == p.draft &&
        g->seq_run == p.seq_run && g->embd_in == p.embd_in && g->n_slice_out == p.n_slice_out && g->fam_shape == p.fam_shape && g->hidden_on == p.hidden_on && g->snap == p.snap && g->hid_row0 == p.hid_row0 && g->mtp_chain == p.mtp_chain && !getenv("AG_NO_GRAPH_REUSE")) {
        const int *keep_seqs = p.seqs;
        p = *g;
        p.seqs = keep_seqs;
        gf = *ggf;
    } else {
        if (*gc) ggml_free(*gc);
        *gok = 0;
        *gc = graph_ctx_in(meta);
        gf = ggml_new_graph_custom(*gc, AG_GRAPH_NODES, false);
        m->fam->graph(s, *gc, gf, &p);
        p.hidden = NULL;
        if (p.hidden_on && (p.hidden = ggml_graph_get_tensor(gf, "result_norm")) != NULL) ggml_set_output(p.hidden);
        if (p.n_cand > 0) {
            p.cand_ids = ggml_top_k(*gc, p.logits, p.n_cand);
            p.cand_vals = ggml_get_rows(*gc, ggml_reshape_3d(*gc, p.logits, 1, p.logits->ne[0], p.logits->ne[1]), p.cand_ids);
            ggml_set_output(p.cand_ids);
            ggml_set_output(p.cand_vals);
            ggml_build_forward_expand(gf, p.cand_vals);
        }
        ggml_backend_sched_reset(sched);
        for (int k = 0; k < s->n_cpu_pin; k++) ggml_backend_sched_set_tensor_backend(sched, s->cpu_pin[k], m->cpu);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            ag_say(why, why_len, "a pass of %d tokens found no room; nothing of it is kept", n);
            ggml_backend_sched_reset(sched);
            ggml_free(*gc);
            *gc = NULL;
            free(oidx);
            return -1;
        }
        *ggf = gf;
        *gp = p;
        *gok = 1;
    }
    const double tg = t_ms();
    if (p.tokens) ggml_backend_tensor_set(p.tokens, tokens, 0, sizeof(int32_t) * (size_t)n);
    if (p.embd) ggml_backend_tensor_set(p.embd, embd, 0, ggml_nbytes(p.embd));
    if (p.seq_ids->buffer)
        ggml_backend_tensor_set(p.seq_ids, seqs, 0, sizeof(int32_t) * (size_t)n_seqs);
    int64_t np = p.pos->ne[0];
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)np);
    if (pos4) memcpy(pos, pos4, sizeof(int32_t) * (size_t)np);
    else
        for (int64_t j = 0; j < np; j++) {
            const int i = (int)(j % n);
            pos[j] = (j / n == 3) ? 0 : s->past[seqs[i / nst]] + i % nst + s->shift[seqs[i / nst]];
        }
    if (p.pos->buffer) ggml_backend_tensor_set(p.pos, pos, 0, sizeof(int32_t) * (size_t)np);
    free(pos);
    int32_t *rows = malloc(sizeof(int32_t) * (size_t)p.n_kv_rows * (size_t)n_seqs);
    ggml_fp16_t *mask = malloc(sizeof(ggml_fp16_t) * (size_t)p.n_kv_rows * (size_t)n);
    ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), never = ggml_fp32_to_fp16(-INFINITY);
    for (int q = 0; q < n_seqs; q++) {
        const int sl = seqs[q], have = s->past[sl] + nst;
        for (int r = 0; r < p.n_kv_rows; r++) rows[(size_t)q * p.n_kv_rows + r] = r < have ? cell_of(s, sl, r) : -1;
        for (int i = 0; i < nst; i++)
            for (int r = 0; r < p.n_kv_rows; r++)
                mask[((size_t)q * nst + i) * p.n_kv_rows + r] = r < have && (s->noncausal_swa == 2 || r <= s->past[sl] + i) ? zero : never;
    }
    if (p.kv_rows) ggml_backend_tensor_set(p.kv_rows, rows, 0, ggml_nbytes(p.kv_rows));
    if (p.mask->buffer) ggml_backend_tensor_set(p.mask, mask, 0, ggml_nbytes(p.mask));
    if (p.rel_pos && p.rel_pos->buffer) {
        const int ext = m->hp.rel_extent;
        int32_t *dist = malloc(sizeof(int32_t) * (size_t)p.n_kv_rows * (size_t)n);
        for (int q = 0; q < n_seqs; q++) {
            const int sl = seqs[q], have = s->past[sl] + nst;
            for (int i = 0; i < nst; i++)
                for (int r = 0; r < p.n_kv_rows; r++) {
                    const int d = r < have ? s->past[sl] + i - r : -1;
                    dist[((size_t)q * nst + i) * p.n_kv_rows + r] = d >= 0 && d < ext ? d : ext;
                }
        }
        ggml_backend_tensor_set(p.rel_pos, dist, 0, ggml_nbytes(p.rel_pos));
        free(dist);
    }
    int *take = NULL;
    const int nso = p.n_slice_out;
    if (p.prune_ids) {
        take = malloc(sizeof(int) * (size_t)(n_seqs * nso > 0 ? n_seqs * nso : 1));
        int32_t *keep = malloc(sizeof(int32_t) * (size_t)(p.n_out > 0 ? p.n_out : 1));
        int nt = 0, nk = 0;
        for (int q = 0; q < n_seqs; q++) {
            int got = 0, lastid = q * nst;
            for (int j = 0; j < p.n_out; j++)
                if (oidx[j] / nst == q) keep[nk++] = q * nso + got, take[nt++] = oidx[j], lastid = oidx[j], got++;
            for (; got < nso; got++) take[nt++] = lastid;
        }
        if (nt) {
            int32_t *t32 = malloc(sizeof(int32_t) * (size_t)nt);
            for (int i = 0; i < nt; i++) t32[i] = take[i];
            if (p.prune_ids->buffer) ggml_backend_tensor_set(p.prune_ids, t32, 0, sizeof(int32_t) * (size_t)nt);
            free(t32);
            ggml_fp16_t *om = malloc(sizeof(ggml_fp16_t) * (size_t)p.n_kv_rows * (size_t)nt);
            for (int i = 0; i < nt; i++) memcpy(om + (size_t)i * p.n_kv_rows, mask + (size_t)take[i] * p.n_kv_rows, sizeof(ggml_fp16_t) * (size_t)p.n_kv_rows);
            if (p.out_mask->buffer) ggml_backend_tensor_set(p.out_mask, om, 0, ggml_nbytes(p.out_mask));
            free(om);
        }
        if (nk && p.prune_keep->buffer) ggml_backend_tensor_set(p.prune_keep, keep, 0, sizeof(int32_t) * (size_t)nk);
        free(keep);
    }
    free(rows);
    free(mask);
    int32_t *last = malloc(sizeof(int32_t) * (size_t)p.n_out);
    for (int q = 0; q < p.n_out; q++) last[q] = outs && n_outs > 0 ? outs[q] : q * nst + nst - 1;
    if (p.out_ids->buffer) ggml_backend_tensor_set(p.out_ids, last, 0, sizeof(int32_t) * (size_t)p.n_out);
    free(last);
    int64_t *idxs = malloc(sizeof(int64_t) * (size_t)n);
    for (int i = 0; i < n; i++) idxs[i] = cell_of(s, seqs[i / nst], s->past[seqs[i / nst]] + i % nst);
    ggml_backend_tensor_set(p.kv_idxs, idxs, 0, sizeof(int64_t) * (size_t)n);
    free(idxs);
    if (p.mask_swa && s->swa_pos) {
        const int causal = !s->noncausal_swa;
        const int W = s->swa_cells, R = p.n_kv_rows_swa;
        int32_t *rw = p.kv_rows_swa ? malloc(sizeof(int32_t) * (size_t)R * (size_t)n_seqs) : NULL;
        ggml_fp16_t *mw = malloc(sizeof(ggml_fp16_t) * (size_t)R * (size_t)n);
        int64_t *iw = malloc(sizeof(int64_t) * (size_t)n);
        for (int q = 0; q < n_seqs; q++) {
            const int sl = seqs[q], past = s->past[sl];
            const int *pos = s->swa_pos + (size_t)sl * W;
            if (rw) {
                int k = 0;
                for (int c = 0; c < W && k < R; c++)
                    if (pos[c] >= 0 && !swa_masked(&m->hp, pos[c], past)) rw[(size_t)q * R + k++] = sl * W + c;
                for (; k < R; k++) rw[(size_t)q * R + k] = -1;
            }
            for (int i = 0; i < nst; i++) {
                const int p1 = past + i;
                for (int r = 0; r < R; r++) {
                    const int cell = rw ? rw[(size_t)q * R + r] : sl * W + r, p0 = cell >= 0 ? s->swa_pos[cell] : -1;
                    mw[((size_t)q * nst + i) * R + r] = p0 >= 0 && (p0 <= p1 || !causal) && !swa_masked(&m->hp, p0, p1) ? zero : never;
                }
                iw[q * nst + i] = sl * W + s->swa_cell_of[q * nst + i];
            }
        }
        if (rw) ggml_backend_tensor_set(p.kv_rows_swa, rw, 0, ggml_nbytes(p.kv_rows_swa));
        ggml_backend_tensor_set(p.mask_swa, mw, 0, ggml_nbytes(p.mask_swa));
        if (p.rel_pos_swa && p.rel_pos_swa->buffer) {
            int32_t *dw = malloc(sizeof(int32_t) * (size_t)R * (size_t)n);
            for (int q = 0; q < n_seqs; q++) {
                const int sl = seqs[q], past = s->past[sl];
                for (int i = 0; i < nst; i++)
                    for (int r = 0; r < R; r++) {
                        const int cell = rw ? rw[(size_t)q * R + r] : sl * W + r, p0 = cell >= 0 ? s->swa_pos[cell] : -1;
                        const int d = p0 >= 0 ? past + i - p0 : -1;
                        dw[((size_t)q * nst + i) * R + r] = d >= 0 && d < m->hp.n_swa ? d : m->hp.n_swa;
                    }
            }
            ggml_backend_tensor_set(p.rel_pos_swa, dw, 0, ggml_nbytes(p.rel_pos_swa));
            free(dw);
        }
        if (p.out_mask_swa && take && n_seqs * nso > 0) {
            const int nt = n_seqs * nso;
            ggml_fp16_t *om = malloc(sizeof(ggml_fp16_t) * (size_t)R * (size_t)nt);
            for (int i = 0; i < nt; i++) memcpy(om + (size_t)i * R, mw + (size_t)take[i] * R, sizeof(ggml_fp16_t) * (size_t)R);
            if (p.out_mask_swa->buffer) ggml_backend_tensor_set(p.out_mask_swa, om, 0, ggml_nbytes(p.out_mask_swa));
            free(om);
        }
        ggml_backend_tensor_set(p.kv_idxs_swa, iw, 0, ggml_nbytes(p.kv_idxs_swa));
        free(rw), free(mw), free(iw);
    }
    if (p.ple_pad) { const int32_t zero_id = 0; ggml_backend_tensor_set(p.ple_pad, &zero_id, 0, sizeof(zero_id)); }
    if (m->fam && m->fam->inputs) m->fam->inputs(s, &p, tokens);
    free(take);
    free(oidx);

    const double tb = t_ms();
    if (getenv("AG_SAY_PASSES")) {
        const int sl0 = seqs[0];
        fprintf(stderr, "pass: %d tokens, %d slots x %d, kv %d rows %d out %d, slot %d past %d first cell %d, graph %s\n", n, n_seqs, nst, p.n_kv,
                p.n_kv_rows, p.n_out, sl0, s->past[sl0], s->n_blocks_of[sl0] ? cell_of(s, sl0, 0) : -1, gf == *ggf && *gok ? "kept" : "new");
    }
    enum ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ag_say(why, why_len, "a pass of %d tokens failed in ggml (status %d); its working memory is freed", n, (int)st);
        ggml_backend_sched_reset(sched);
        ggml_free(*gc);
        *gc = NULL;
        *gok = 0;
        return -1;
    }
    const double tc = t_ms();
    if (s->qsa_top) qsa_trace(s, n_seqs, seqs);
    if (m->fam->after) m->fam->after(s, &p);
    s->last_logits = p.logits, s->last_n_out = p.n_out;
    if (s->hidden_to) {
        if (!p.hidden || p.hidden->ne[0] != m->hp.n_embd || p.hidden->ne[1] < p.n_out) {
            ag_say(why, why_len, "this model's pass keeps no final hidden state to read");
            s->hidden_to = NULL;
            return -1;
        }
        ggml_backend_tensor_get(p.hidden, s->hidden_to, 0, sizeof(float) * (size_t)m->hp.n_embd * (size_t)p.n_out);
        s->hidden_to = NULL;
    }
    if (p.n_cand > 0) {
        ggml_backend_tensor_get(p.cand_ids, cand_ids, 0, sizeof(int32_t) * (size_t)p.n_cand * (size_t)p.n_out);
        ggml_backend_tensor_get(p.cand_vals, cand_vals, 0, sizeof(float) * (size_t)p.n_cand * (size_t)p.n_out);
        if (logits) ggml_backend_tensor_get(p.logits, logits, 0, sizeof(float) * (size_t)m->hp.n_vocab * (size_t)p.n_out);
    } else if (logits) {
        ggml_backend_tensor_get(p.logits, logits, 0, sizeof(float) * (size_t)m->hp.n_vocab * (size_t)p.n_out);
    }
    if (getenv("AG_SAY_TIMES") && n > 1)
        fprintf(stderr, "times of a %d-token pass (kv %d, rows %d): its graph %.3f ms, inputs %.3f, the card %.3f, the logits read %.3f, begun at %.1f\n",
                n, p.n_kv, p.n_kv_rows, tg - ta, tb - tg, tc - tb, t_ms() - tc, ta);
    if (getenv("AG_SAY_TIMES") && n == 1) {
        ag_times[0] += tb - ta, ag_times[1] += tc - tb, ag_times[2] += t_ms() - tc;
        if (++ag_times_n % 128 == 0)
            fprintf(stderr, "times of a 1-token pass, over %ld: inputs %.3f ms, the card %.3f, the logits read %.3f, the word chosen %.3f; "
                    "its graph in %d parts\n", ag_times_n, ag_times[0] / ag_times_n, ag_times[1] / ag_times_n, ag_times[2] / ag_times_n,
                    ag_times[3] / ag_times_n, ggml_backend_sched_get_n_splits(sched));
    }
    if (logits && !p.n_cand && getenv("AG_HASH_LOGITS")) {
        static FILE *hf;
        static long n_hashed;
        if (!hf) hf = fopen(getenv("AG_HASH_LOGITS"), "wb");
        uint64_t h = 1469598103934665603ULL;
        const uint32_t *b = (const uint32_t *)logits;
        for (size_t i = 0; i < (size_t)m->hp.n_vocab * (size_t)p.n_out; i += 64) h = (h ^ b[i]) * 1099511628211ULL;
        if (hf) { fwrite(&h, sizeof(h), 1, hf); if (++n_hashed % 64 == 0) fflush(hf); }
    }
    if (!p.mtp && !p.draft)
        for (int q = 0; q < n_seqs; q++) s->past[seqs[q]] += nst;
    return 0;
}

static int pass_checks(const ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, char *why, size_t why_len) {
    if (n_seqs < 1 || n_seqs > s->n_slots || n_seq_tokens < 1 || n_seqs * n_seq_tokens > s->ubatch) {
        ag_say(why, why_len, "a pass of %d slots, %d tokens each, is not one this session of %d slots takes (at most %d tokens a pass)",
               n_seqs, n_seq_tokens, s->n_slots, s->ubatch);
        return -1;
    }
    for (int q = 0; q < n_seqs; q++) {
        if (seqs[q] < 0 || seqs[q] >= s->n_slots) {
            ag_say(why, why_len, "there is no slot %d; this session has %d", seqs[q], s->n_slots);
            return -1;
        }
        for (int k = 0; k < q; k++)
            if (seqs[k] == seqs[q]) { ag_say(why, why_len, "slot %d is twice in one pass", seqs[q]); return -1; }
        if (s->past[seqs[q]] + n_seq_tokens > s->n_cells) {
            ag_say(why, why_len, "slot %d would hold %d tokens, past the pool's %d cells", seqs[q], s->past[seqs[q]] + n_seq_tokens, s->n_cells);
            return -1;
        }
    }
    for (int i = 0; i < n_seqs * n_seq_tokens; i++)
        if (tokens[i] < 0 || tokens[i] >= s->m->hp.n_vocab) {
            ag_say(why, why_len, "token %d (at %d) is outside the vocabulary of %d", tokens[i], i, s->m->hp.n_vocab);
            return -1;
        }
    return 0;
}

int ag_session_pass(ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, float *logits, char *why,
                    size_t why_len) {
    if (pass_checks(s, seqs, n_seqs, n_seq_tokens, tokens, why, why_len) != 0) return -1;
    return one_pass(s, tokens, seqs, n_seqs, n_seq_tokens, NULL, 0, logits, 0, NULL, NULL, why, why_len);
}

int ag_session_pass_out(ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, const int *outs, int n_outs,
                        float *logits, char *why, size_t why_len) {
    if (pass_checks(s, seqs, n_seqs, n_seq_tokens, tokens, why, why_len) != 0) return -1;
    if (n_outs < 0 || n_outs > n_seqs * n_seq_tokens) {
        ag_say(why, why_len, "a pass of %d slots makes at most %d outputs (asked %d)", n_seqs, n_seqs * n_seq_tokens, n_outs);
        return -1;
    }
    for (int k = 0; k < n_outs; k++)
        if (outs[k] < 0 || outs[k] >= n_seqs * n_seq_tokens || (k && outs[k] <= outs[k - 1])) {
            ag_say(why, why_len, "output %d (token %d) is not a token of the pass in its order", k, outs[k]);
            return -1;
        }
    return one_pass(s, tokens, seqs, n_seqs, n_seq_tokens, n_outs ? outs : NULL, n_outs ? n_outs : -1, logits, 0, NULL, NULL, why, why_len);
}

const float *ag_session_check_logits(const ag_session *s) { return s->check_logits; }

int ag_session_last_logits(const ag_session *s, int o, float *out, char *why, size_t why_len) {
    if (!s->last_logits || o < 0 || o >= s->last_n_out) {
        ag_say(why, why_len, "the last pass has no output %d (it made %d)", o, s->last_logits ? s->last_n_out : 0);
        return -1;
    }
    const size_t row = sizeof(float) * (size_t)s->m->hp.n_vocab;
    ggml_backend_tensor_get(s->last_logits, out, row * (size_t)o, row);
    return 0;
}

int ag_session_pass_cand(ag_session *s, const int *seqs, int n_seqs, int n_seq_tokens, const int32_t *tokens, const int *outs, int n_outs,
                         int n_cand, int32_t *cand_ids, float *cand_vals, char *why, size_t why_len) {
    if (pass_checks(s, seqs, n_seqs, n_seq_tokens, tokens, why, why_len) != 0) return -1;
    if (n_outs < 1 || n_outs > n_seqs * n_seq_tokens || n_cand < 1 || n_cand > s->m->hp.n_vocab) {
        ag_say(why, why_len, "a pass with its word chosen on the card needs 1 to %d outputs and 1 to %d candidates (asked %d, %d)", n_seqs * n_seq_tokens,
               s->m->hp.n_vocab, n_outs, n_cand);
        return -1;
    }
    for (int k = 0; k < n_outs; k++)
        if (outs[k] < 0 || outs[k] >= n_seqs * n_seq_tokens || (k && outs[k] <= outs[k - 1])) {
            ag_say(why, why_len, "output %d (token %d) is not a token of the pass in its order", k, outs[k]);
            return -1;
        }
    return one_pass(s, tokens, seqs, n_seqs, n_seq_tokens, outs, n_outs, getenv("AG_CHECK_CAND") ? s->check_logits : NULL, n_cand, cand_ids,
                    cand_vals, why, why_len);
}

int ag_session_pass_greedy_all(ag_session *s, int slot, int n, const int32_t *tokens, int32_t *best, char *why, size_t why_len) {
    const int seqs[1] = {slot};
    if (pass_checks(s, seqs, 1, n, tokens, why, why_len) != 0) return -1;
    int *outs = malloc(sizeof(int) * (size_t)n);
    float *vals = malloc(sizeof(float) * (size_t)n);
    if (!outs || !vals) { free(outs), free(vals); ag_say(why, why_len, "no memory for a pass's outputs"); return -1; }
    for (int i = 0; i < n; i++) outs[i] = i;
    const int rc = one_pass(s, tokens, seqs, 1, n, outs, n, NULL, 1, best, vals, why, why_len);
    free(outs), free(vals);
    return rc;
}

int ag_session_pass_mtp_at(ag_session *s, int slot, int n, int row0, const int32_t *next, int32_t *best, char *why, size_t why_len) {
    if (row0 < 0 || row0 + n > s->ubatch) { ag_say(why, why_len, "an MTP pass of %d places from row %d is past the kept rows", n, row0); return -1; }
    s->mtp_row0 = row0;
    const int rc = ag_session_pass_mtp(s, slot, n, next, best, why, why_len);
    s->mtp_row0 = 0;
    return rc;
}

int ag_session_pass_mtp_ahead(ag_session *s, int slot, int k, int32_t token, int32_t *best, char *why, size_t why_len) {
    if (!s->mtp_hid || k < 0 || k + 2 > AG_SNAP_MOST) { ag_say(why, why_len, "an MTP guess %d places ahead is not one this session makes", k + 1); return -1; }
    s->past[slot] += k + 1;
    s->mtp_chain = 1;
    const int rc = ag_session_pass_mtp(s, slot, 1, &token, best, why, why_len);
    s->mtp_chain = 0;
    s->past[slot] -= k + 1;
    return rc;
}

void ag_session_check_next(ag_session *s, int n) { s->check_next = (s->m->mtp || s->m->draft_from) && n > 1 && n <= AG_SNAP_MOST ? n : 0; }

int ag_session_pass_draft(ag_session *s, int slot, int n, const int32_t *next, int32_t *best, char *why, size_t why_len) {
    if (!s->m->draft_from) { ag_say(why, why_len, "the model has no draft of its own"); return -1; }
    if (slot < 0 || slot >= s->n_slots || n < 1 || n > s->ubatch || n > s->past[slot]) {
        ag_say(why, why_len, "a draft pass of %d places for slot %d is not one this session takes", n, slot);
        return -1;
    }
    const int seqs[1] = {slot}, outs[1] = {n - 1};
    float val;
    s->past[slot] -= n;
    s->draft_next = 1;
    const int rc = pass_checks(s, seqs, 1, n, next, why, why_len) != 0 ? -1 : one_pass(s, next, seqs, 1, n, outs, 1, NULL, 1, best, &val, why, why_len);
    s->draft_next = 0;
    s->past[slot] += n;
    return rc;
}

static int draft_states(ag_session *s, int slot, int back) {
    const int nl = s->m->hp.n_layer;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(6 * nl + 8) + ggml_graph_overhead(), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph(c);
    size_t off = 0;
    for (int il = s->m->draft_from; il < nl; il++) {
        struct ggml_tensor *rows[2] = {s->ssm[il], s->conv[il]};
        for (int r = 0; r < 2; r++) {
            if (!rows[r]) continue;
            const int64_t sz = rows[r]->ne[0];
            struct ggml_tensor *a = ggml_view_1d(c, rows[r], sz, (size_t)slot * rows[r]->nb[1]);
            struct ggml_tensor *b = ggml_view_1d(c, s->draft_keep, sz, off);
            off += ggml_row_size(s->draft_keep->type, sz);
            ggml_backend_view_init(a);
            ggml_backend_view_init(b);
            struct ggml_tensor *cp = back ? ggml_cpy(c, b, a) : ggml_cpy(c, a, b);
            ggml_backend_view_init(cp);
            ggml_build_forward_expand(gf, cp);
        }
    }
    const enum ggml_status st = ggml_backend_graph_compute(s->m->card, gf);
    ggml_free(c);
    return st == GGML_STATUS_SUCCESS ? 0 : -1;
}

int ag_session_draft_ahead(ag_session *s, int slot, int32_t first, int n, int32_t *out, char *why, size_t why_len) {
    if (!s->m->draft_from || !s->draft_keep || n < 1 || n + 1 > AG_SNAP_MOST || slot < 0 || slot >= s->n_slots) return 0;
    if (draft_states(s, slot, 0) != 0) { ag_say(why, why_len, "the draft's states could not be kept"); return -1; }
    const int past0 = s->past[slot], seqs[1] = {slot}, outs[1] = {0};
    int made = 0, rc = 0;
    int32_t tok = first;
    for (int i = 0; i < n && rc == 0; i++) {
        float val;
        int32_t best = -1;
        s->past[slot] = past0 + i;
        s->draft_next = 1;
        rc = one_pass(s, &tok, seqs, 1, 1, outs, 1, NULL, 1, &best, &val, why, why_len);
        s->draft_next = 0;
        if (rc == 0 && best >= 0) out[made++] = tok = best;
    }
    s->past[slot] = past0;
    if (draft_states(s, slot, 1) != 0) { ag_say(why, why_len, "the draft's states could not be put back"); return -1; }
    return made;
}

int ag_session_check_keep(ag_session *s, int slot, int n, int keep, char *why, size_t why_len) {
    if (keep >= n) return 0;
    if (keep < 1 || n > AG_SNAP_MOST || slot < 0 || slot >= s->n_slots || s->past[slot] < n) {
        ag_say(why, why_len, "a check pass of %d words cannot keep %d for slot %d", n, keep, slot);
        return -1;
    }
    const int nl = s->m->hp.n_layer;
    struct ggml_init_params ip = {ggml_tensor_overhead() * (size_t)(6 * nl + 8) + ggml_graph_overhead(), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph(c);
    for (int il = 0; il < nl; il++) {
        if (!s->ssm_snap[il] || !s->conv_snap[il]) continue;
        struct ggml_tensor *st = s->ssm[il], *sn = s->ssm_snap[il];
        const int64_t sz = st->ne[0];
        struct ggml_tensor *a = ggml_view_1d(c, sn, sz, (size_t)(n - keep) * (size_t)(s->snap_steps > 0 ? s->snap_steps : 1) * ggml_row_size(sn->type, sz));
        struct ggml_tensor *b = ggml_view_1d(c, st, sz, (size_t)slot * st->nb[1]);
        struct ggml_tensor *cw = s->conv[il], *cs = s->conv_snap[il];
        const ag_hparams *hp = &s->m->hp;
        const int64_t ch = s->snap_conv_ch ? s->snap_conv_ch : 2 * (int64_t)hp->ssm_d_state * hp->ssm_n_group + hp->ssm_d_inner, w = hp->ssm_d_conv - 1,
                      span = w + n;
        struct ggml_tensor *ca = ggml_view_2d(c, cs, w, ch, ggml_row_size(cs->type, span), ggml_row_size(cs->type, keep));
        struct ggml_tensor *cb = ggml_view_2d(c, cw, w, ch, ggml_row_size(cw->type, w), (size_t)slot * cw->nb[1]);
        struct ggml_tensor *vs[4] = {a, b, ca, cb};
        for (int k = 0; k < 4; k++) ggml_backend_view_init(vs[k]);
        struct ggml_tensor *c1 = ggml_cpy(c, a, b), *c2 = ggml_cpy(c, ca, cb);
        ggml_backend_view_init(c1);
        ggml_backend_view_init(c2);
        ggml_build_forward_expand(gf, c1);
        ggml_build_forward_expand(gf, c2);
    }
    const enum ggml_status stc = ggml_backend_graph_compute(s->m->card, gf);
    ggml_free(c);
    if (stc != GGML_STATUS_SUCCESS) { ag_say(why, why_len, "a check pass's kept state could not be put back on the card (status %d)", (int)stc); return -1; }
    if (s->m->fam->keep && s->m->fam->keep(s, slot, n, keep) != 0) { ag_say(why, why_len, "a check pass's kept state could not be put back (%s's own)", s->m->arch); return -1; }
    ag_session_truncate_slot(s, slot, s->past[slot] - (n - keep));
    return 0;
}

int ag_session_pass_mtp(ag_session *s, int slot, int n, const int32_t *next, int32_t *best, char *why, size_t why_len) {
    if (!s->m->mtp || !s->hid) { ag_say(why, why_len, "the model has no MTP layer"); return -1; }
    if (slot < 0 || slot >= s->n_slots || n < 1 || n > s->ubatch || n > s->past[slot]) {
        ag_say(why, why_len, "an MTP pass of %d places for slot %d is not one this session takes", n, slot);
        return -1;
    }
    const int seqs[1] = {slot}, outs[1] = {n - 1};
    float val;
    s->past[slot] -= n;
    s->mtp_next = 1;
    const int rc = pass_checks(s, seqs, 1, n, next, why, why_len) != 0 ? -1 : one_pass(s, next, seqs, 1, n, outs, 1, NULL, 1, best, &val, why, why_len);
    s->mtp_next = 0;
    s->past[slot] += n;
    return rc;
}

int ag_session_eval(ag_session *s, const int32_t *tokens, int n, float *logits, char *why, size_t why_len) {
    const ag_model *m = s->m;
    if (n <= 0) {
        ag_say(why, why_len, "a pass needs at least one token");
        return -1;
    }
    if (s->past[0] + n > s->n_cells) {
        ag_say(why, why_len, "the conversation would be %d tokens, past the %d this session holds", s->past[0] + n, s->n_cells);
        return -1;
    }
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= m->hp.n_vocab) {
            ag_say(why, why_len, "token %d (at %d) is outside the vocabulary of %d", tokens[i], i, m->hp.n_vocab);
            return -1;
        }
    for (int at = 0; at < n; at += s->ubatch) {
        int k = n - at < s->ubatch ? n - at : s->ubatch;
        static const int slot0[1] = {0};
        if (one_pass(s, tokens + at, slot0, 1, k, NULL, 0, at + k == n ? logits : NULL, 0, NULL, NULL, why, why_len) != 0) return -1;
    }
    return 0;
}

static int is_user_start(const int *starts, int n_starts, int pos) {
    for (int i = 0; i < n_starts; i++)
        if (starts[i] == pos) return 1;
    return 0;
}

int ag_prompt_fill(int n, const int *user_starts, int n_starts, int start, int room, int *checkpoint) {
    const int last_user = n_starts > 0 ? user_starts[n_starts - 1] : -1;
    const int last_a = AG_BATCH < 4 + AG_UBATCH ? AG_BATCH : 4 + AG_UBATCH, last_b = AG_BATCH < 4 ? AG_BATCH : 4;
    int done = start;
    while (done < n && done - start < room) {
        done++;
        if (is_user_start(user_starts, n_starts, done) &&
            (done == last_user || *checkpoint < 0 || done > *checkpoint + AG_CHECKPOINT_MIN_STEP)) break;
        if (n == done + last_a || n == done + last_b) break;
    }
    int keep = 1;
    const int near_end = n < done + AG_UBATCH;
    if (done < n && !is_user_start(user_starts, n_starts, start) && !near_end) keep = 0;
    if (start == 0) keep = 0;
    keep = keep && (*checkpoint < 0 || start == last_user || near_end || start > *checkpoint + AG_CHECKPOINT_MIN_STEP);
    if (keep) *checkpoint = start;
    return done;
}

static int prompt_batches_of(int n, const int *user_starts, int n_starts, int *ends, int max_ends, int batch) {
    int start = 0, made = 0, checkpoint = -1;
    while (start < n) {
        const int done = ag_prompt_fill(n, user_starts, n_starts, start, batch, &checkpoint);
        if (made < max_ends) ends[made] = done;
        made++;
        start = done;
    }
    return made;
}

int ag_prompt_batches(int n, const int *user_starts, int n_starts, int *ends, int max_ends) {
    return prompt_batches_of(n, user_starts, n_starts, ends, max_ends, AG_BATCH);
}

int ag_session_read_prompt(ag_session *s, const int32_t *tokens, int n, const int *user_starts, int n_starts, float *logits, char *why,
                           size_t why_len) {
    if (n <= 0) {
        ag_say(why, why_len, "a prompt needs at least one token");
        return -1;
    }
    int *ends = malloc(sizeof(int) * (size_t)n);
    if (!ends) {
        ag_say(why, why_len, "no memory to plan a prompt of %d tokens", n);
        return -1;
    }
    const int made = prompt_batches_of(n, user_starts, n_starts, ends, n, s->ubatch > AG_BATCH ? s->ubatch : AG_BATCH);
    int start = 0, rc = 0;
    for (int b = 0; b < made && rc == 0; b++) {
        rc = ag_session_eval(s, tokens + start, ends[b] - start, ends[b] == n ? logits : NULL, why, why_len);
        start = ends[b];
    }
    free(ends);
    return rc;
}

int ag_split_equal(const int *slot, int n, int n_ubatch, int sequential, ag_split *out, int max, int *order) {
    if (n_ubatch < 1) n_ubatch = 1;
    char *used = calloc((size_t)(n > 0 ? n : 1), 1);
    int made = 0, n_used = 0, at = 0;
    while (n_used < n) {
        int seqs[512], n_seqs = 0, last = -1;
        for (int i = 0; i < n && n_seqs <= n_ubatch && n_seqs < 512; i++) {
            if (used[i]) continue;
            int seen = 0;
            for (int k = 0; k < n_seqs; k++) seen |= seqs[k] == slot[i];
            if (seen) continue;
            if (n_seqs == 0 || !sequential || slot[i] == last + 1) {
                seqs[n_seqs++] = slot[i];
                last = slot[i];
            }
        }
        if (n_seqs > n_ubatch) n_seqs = n_ubatch;
        int cur[512], taken = 0, *per = malloc(sizeof(int) * (size_t)n_seqs * (size_t)(n_ubatch + 1));
        for (int k = 0; k < n_seqs; k++) cur[k] = 0;
        for (;;) {
            int can = 1, next[512];
            for (int k = 0; k < n_seqs && can; k++) {
                int i = cur[k];
                while (i < n && (used[i] || slot[i] != seqs[k])) i++;
                if (i >= n) can = 0;
                else next[k] = i;
            }
            if (!can) break;
            for (int k = 0; k < n_seqs; k++) {
                per[k * (n_ubatch + 1) + taken] = next[k];
                used[next[k]] = 1;
                n_used++;
                cur[k] = next[k] + 1;
            }
            taken++;
            if ((taken + 1) * n_seqs > n_ubatch) break;
        }
        if (made >= max) { free(per); free(used); return -1; }
        ag_split *o = &out[made++];
        o->s0 = seqs[0];
        o->n_seqs = n_seqs;
        o->n_seq_tokens = taken;
        for (int k = 0; k < n_seqs; k++) o->seqs[k] = seqs[k];
        o->idx = order + at;
        for (int k = 0; k < n_seqs; k++)
            for (int t = 0; t < taken; t++) o->idx[k * taken + t] = per[k * (n_ubatch + 1) + t];
        at += n_seqs * taken;
        free(per);
    }
    free(used);
    return made;
}
