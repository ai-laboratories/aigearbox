#define _GNU_SOURCE
#include "aigearbox/vision.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "model_internal.h"
#include "part_load.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_FAILURE_USERMSG
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#endif
#include "../third_party/stb/stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#define VISION_GRAPH_NODES 8192
#define AG_RESIZE_TORCH 2

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static int key_u32(const struct gguf_context *g, const char *k, int *out) {
    const int64_t i = gguf_find_key(g, k);
    if (i < 0) return -1;
    const enum gguf_type t = gguf_get_kv_type(g, i);
    if (t == GGUF_TYPE_UINT32) *out = (int)gguf_get_val_u32(g, i);
    else if (t == GGUF_TYPE_INT32) *out = gguf_get_val_i32(g, i);
    else return -1;
    return 0;
}

static void read_norm_facts(const struct gguf_context *g, ag_vision_facts *f) {
    const int64_t ke = gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
    f->eps = ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, ke) : 1e-6f;
    for (int c = 0; c < 3; c++) f->mean[c] = 0.5f, f->std[c] = 0.5f;
    const char *arrs[2] = {"clip.vision.image_mean", "clip.vision.image_std"};
    for (int a = 0; a < 2; a++) {
        const int64_t k = gguf_find_key(g, arrs[a]);
        if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, k) == GGUF_TYPE_FLOAT32 && gguf_get_arr_n(g, k) == 3)
            memcpy(a ? f->std : f->mean, gguf_get_arr_data(g, k), 3 * sizeof(float));
    }
}

static int read_facts_gemma4uv(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_GEMMA4UV, f->round_even = 0, f->noncausal_swa = 1, f->beg = "<|image>", f->end = "<image|>";
    int ps = 0, kernel = 3;
    key_u32(g, "clip.vision.projector.scale_factor", &kernel);
    if (key_u32(g, "clip.vision.patch_size", &ps) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) || ps <= 0 || kernel <= 0) {
        say(why, why_len, "its picture part's settings are not whole (patch, width)");
        return -1;
    }
    f->patch_size = ps * kernel, f->merge = 1;
    read_norm_facts(g, f);
    const struct ggml_tensor *pw = ggml_get_tensor(meta, "v.patch_embd.weight"), *pe = ggml_get_tensor(meta, "v.position_embd.weight"),
                             *mm = ggml_get_tensor(meta, "mm.input_projection.weight");
    if (!pw || !pe || !mm || pw->ne[0] != (int64_t)f->patch_size * f->patch_size * 3 || pw->ne[1] != f->n_embd || pe->ne[0] != f->n_embd ||
        pe->ne[2] != 2 || mm->ne[0] != f->n_embd) {
        say(why, why_len, "its picture part's patch embedding, position tables or projection are not Gemma 4's");
        return -1;
    }
    f->n_pos_grid = (int)pe->ne[1];
    f->n_out = (int)mm->ne[1];
    const long long area = (long long)f->patch_size * f->patch_size;
    const int most = 1120 < AG_UBATCH ? 1120 : AG_UBATCH;
    f->max_pixels = most * area, f->min_pixels = (70 < most ? 70 : most) * area;
    return 0;
}

static int read_facts_gemma4v(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_GEMMA4V, f->round_even = 0, f->beg = "<|image>", f->end = "<image|>";
    f->merge = 3;
    key_u32(g, "clip.vision.projector.scale_factor", &f->merge);
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || f->patch_size <= 0 || f->merge <= 0 || f->n_head <= 0 || f->n_embd % f->n_head) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads)");
        return -1;
    }
    read_norm_facts(g, f);
    const struct ggml_tensor *pw = ggml_get_tensor(meta, "v.patch_embd.weight"), *pe = ggml_get_tensor(meta, "v.position_embd.weight"),
                             *mm = ggml_get_tensor(meta, "mm.input_projection.weight");
    if (!pw || !pe || !mm || pw->ne[0] != f->patch_size || pw->ne[3] != f->n_embd || pe->ne[0] != f->n_embd || pe->ne[2] != 2 || mm->ne[0] != f->n_embd) {
        say(why, why_len, "its picture part's patch embedding, position tables or projection are not Gemma 4's tower's");
        return -1;
    }
    f->n_pos_grid = (int)pe->ne[1];
    f->n_out = (int)mm->ne[1];
    f->noncausal_swa = f->n_out != 1536 && f->n_out != 2560;
    const long long area = (long long)f->patch_size * f->merge * f->patch_size * f->merge;
    const int most = f->noncausal_swa ? (1120 < AG_UBATCH ? 1120 : AG_UBATCH) : 1120;
    f->max_pixels = most * area, f->min_pixels = (70 < most ? 70 : most) * area;
    return 0;
}

static int read_facts_gemma3(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_GEMMA3, f->round_even = 0, f->noncausal_swa = 2, f->beg = "<start_of_image>", f->end = "<end_of_image>", f->bilinear = 1;
    f->merge = 4;
    key_u32(g, "clip.vision.projector.scale_factor", &f->merge);
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || key_u32(g, "clip.vision.image_size", &f->image_size) || f->patch_size <= 0 ||
        f->merge <= 0 || f->n_head <= 0 || f->n_embd % f->n_head || f->image_size % (f->patch_size * f->merge)) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads, its square)");
        return -1;
    }
    read_norm_facts(g, f);
    const int side = f->image_size / f->patch_size;
    const struct ggml_tensor *pe = ggml_get_tensor(meta, "v.position_embd.weight"), *mm = ggml_get_tensor(meta, "mm.input_projection.weight");
    if (!pe || !mm || pe->ne[0] != f->n_embd || pe->ne[1] != (int64_t)side * side || mm->ne[1] != f->n_embd) {
        say(why, why_len, "its picture part's position embeddings or projection are not Gemma 3's");
        return -1;
    }
    f->n_pos_grid = side;
    f->n_out = (int)mm->ne[0];
    f->min_pixels = f->max_pixels = (long long)f->image_size * f->image_size;
    return 0;
}

static int read_facts_llava(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_LLAVA, f->round_even = 0, f->noncausal_swa = 0, f->beg = "", f->end = "", f->merge = 1;
    f->pad[0] = 122, f->pad[1] = 116, f->pad[2] = 104;
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || key_u32(g, "clip.vision.image_size", &f->image_size) || f->patch_size <= 0 ||
        f->n_head <= 0 || f->n_embd % f->n_head || f->image_size < f->patch_size || f->n_layer < 2) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads, its square)");
        return -1;
    }
    const int64_t kg = gguf_find_key(g, "clip.use_gelu"), kp = gguf_find_key(g, "clip.vision.image_grid_pinpoints");
    f->quick_gelu = !(kg >= 0 && gguf_get_kv_type(g, kg) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, kg));
    if (kp >= 0) {
        const enum gguf_type at = gguf_get_kv_type(g, kp) == GGUF_TYPE_ARRAY ? gguf_get_arr_type(g, kp) : GGUF_TYPE_COUNT;
        const size_t n = at == GGUF_TYPE_INT32 || at == GGUF_TYPE_UINT32 ? gguf_get_arr_n(g, kp) : 0;
        if (!n || n % 2 || n > sizeof(f->pinpoints) / sizeof(f->pinpoints[0])) {
            say(why, why_len, "its picture part's pinpoints are not pairs AIGearbox reads (%zu of them)", n);
            return -1;
        }
        const int32_t *pp = gguf_get_arr_data(g, kp);
        for (size_t i = 0; i < n; i++) {
            if (pp[i] <= 0 || pp[i] % f->image_size) {
                say(why, why_len, "its picture part cuts a picture to %d, not whole squares of %d", pp[i], f->image_size);
                return -1;
            }
            f->pinpoints[i] = pp[i];
        }
        f->n_pinpoints = (int)(n / 2);
    }
    const int64_t kf = gguf_find_key(g, "clip.vision.feature_layer");
    if (kf >= 0) {
        const enum gguf_type at = gguf_get_kv_type(g, kf) == GGUF_TYPE_ARRAY ? gguf_get_arr_type(g, kf) : GGUF_TYPE_COUNT;
        const size_t n = at == GGUF_TYPE_INT32 || at == GGUF_TYPE_UINT32 ? gguf_get_arr_n(g, kf) : 0;
        if (n > sizeof(f->feature_layers) / sizeof(f->feature_layers[0])) { say(why, why_len, "its picture part joins %zu blocks", n); return -1; }
        const int32_t *fl = n ? gguf_get_arr_data(g, kf) : NULL;
        for (size_t i = 0; i < n; i++) {
            if (fl[i] < 0 || fl[i] > f->n_layer) { say(why, why_len, "its picture part joins block %d of %d", fl[i], f->n_layer); return -1; }
            for (size_t j = 0; j < i; j++)
                if (fl[j] == fl[i]) { say(why, why_len, "its picture part joins block %d twice", fl[i]); return -1; }
            f->feature_layers[i] = fl[i];
        }
        f->n_feature_layers = (int)n;
    }
    read_norm_facts(g, f);
    const int side = f->image_size / f->patch_size;
    const struct ggml_tensor *pe = ggml_get_tensor(meta, "v.position_embd.weight"), *mm2 = ggml_get_tensor(meta, "mm.2.weight"),
                             *cls = ggml_get_tensor(meta, "v.class_embd");
    if (!pe || !mm2 || pe->ne[0] != f->n_embd || pe->ne[1] != (int64_t)side * side + (cls ? 1 : 0)) {
        say(why, why_len, "its picture part's positions or projection are not LLaVA's");
        return -1;
    }
    const struct ggml_tensor *mm0 = ggml_get_tensor(meta, "mm.0.weight");
    if (!mm0 || mm0->ne[0] != (int64_t)f->n_embd * (f->n_feature_layers ? f->n_feature_layers : 1)) {
        say(why, why_len, "its picture part's projection does not take its %d joined blocks", f->n_feature_layers ? f->n_feature_layers : 1);
        return -1;
    }
    f->n_pos_grid = side;
    f->n_out = (int)mm2->ne[1];
    f->min_pixels = f->max_pixels = (long long)f->image_size * f->image_size;
    return 0;
}

static int read_facts_minicpmv(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_MINICPMV, f->round_even = 0, f->noncausal_swa = 0, f->merge = 1;
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || key_u32(g, "clip.vision.image_size", &f->image_size) || f->patch_size <= 0 ||
        f->n_head <= 0 || f->n_embd % f->n_head || f->image_size < f->patch_size) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads, its square)");
        return -1;
    }
    int version = 2;
    const int64_t kv = gguf_find_key(g, "clip.minicpmv_version");
    if (kv >= 0 && gguf_get_kv_type(g, kv) == GGUF_TYPE_INT32) version = gguf_get_val_i32(g, kv);
    else if (kv >= 0 && gguf_get_kv_type(g, kv) == GGUF_TYPE_UINT32) version = (int)gguf_get_val_u32(g, kv);
    if (version != 3 && version != 4 && version != 5 && version != 6 && version != 100045) {
        say(why, why_len, "its picture part is MiniCPM-V version %d, whose words around its slices AIGearbox does not read yet", version);
        return -1;
    }
    f->query_num = 64, f->max_slices = 9;
    key_u32(g, "clip.minicpmv_query_num", &f->query_num);
    key_u32(g, "clip.vision.max_slice_nums", &f->max_slices);
    if (f->max_slices <= 0) f->max_slices = 9;
    const int64_t kg = gguf_find_key(g, "clip.use_gelu");
    f->quick_gelu = !(kg >= 0 && gguf_get_kv_type(g, kg) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, kg));
    read_norm_facts(g, f);
    const struct ggml_tensor *pe = ggml_get_tensor(meta, "v.position_embd.weight"), *q = ggml_get_tensor(meta, "resampler.query"),
                             *proj = ggml_get_tensor(meta, "resampler.proj.weight");
    if (!pe || pe->ne[1] != 70 * 70 || !q || !proj || q->ne[1] != f->query_num || q->ne[0] != proj->ne[1] || proj->ne[1] % 128) {
        say(why, why_len, "its picture part's positions or resampler are not MiniCPM-V's");
        return -1;
    }
    f->n_out = (int)proj->ne[1];
    f->n_pos_grid = 70;
    f->beg = "<image>", f->end = "</image>", f->slice_beg = "<slice>", f->slice_end = "</slice>", f->row_end = "\n";
    f->min_pixels = f->max_pixels = (long long)f->image_size * f->image_size;
    return 0;
}

static int read_facts_glm4v(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_GLM4V, f->round_even = 0, f->pad_fit = 1, f->beg = "<|begin_of_image|>", f->end = "<|end_of_image|>", f->merge = 2;
    key_u32(g, "clip.vision.spatial_merge_size", &f->merge);
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || f->merge != 2 || f->n_head <= 0 || f->n_embd % f->n_head) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads; a 2x2 merge)");
        return -1;
    }
    read_norm_facts(g, f);
    const struct ggml_tensor *down = ggml_get_tensor(meta, "mm.down.weight"), *merger = ggml_get_tensor(meta, "mm.patch_merger.weight");
    if (!down || !merger || ggml_get_tensor(meta, "v.position_embd.weight")) {
        say(why, why_len, "its picture part is a GLM-4V tower AIGearbox does not read yet (learned positions, or no merger)");
        return -1;
    }
    f->n_out = (int)down->ne[1];
    const long long area = (long long)f->patch_size * f->patch_size * f->merge * f->merge;
    f->min_pixels = 8 * area, f->max_pixels = 4096 * area;
    return 0;
}

static int read_facts_lfm2(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_LFM2, f->round_even = 1, f->noncausal_swa = 0, f->merge = 2, f->ov_last = 1;
    key_u32(g, "clip.vision.projector.scale_factor", &f->merge);
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || f->merge < 2 || f->n_head <= 0 || f->n_embd % f->n_head || f->patch_size <= 0) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads, its unshuffle)");
        return -1;
    }
    const int64_t kg = gguf_find_key(g, "clip.use_gelu");
    f->quick_gelu = !(kg >= 0 && gguf_get_kv_type(g, kg) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, kg));
    read_norm_facts(g, f);
    const int64_t kr = gguf_find_key(g, "clip.vision.image_resize_algo");
    const char *algo = kr >= 0 && gguf_get_kv_type(g, kr) == GGUF_TYPE_STRING ? gguf_get_val_str(g, kr) : "bilinear";
    if (!strcmp(algo, "bilinear")) f->resize_mode = 1 | AG_RESIZE_TORCH;
    else if (!strcmp(algo, "bicubic")) f->resize_mode = AG_RESIZE_TORCH;
    else { say(why, why_len, "its picture part resizes by %s, which AIGearbox does not read yet", algo); return -1; }
    f->min_tiles = 2, f->max_tiles = 10, f->tile_size = 512, f->tile_tolerance = 2.0f;
    key_u32(g, "clip.vision.preproc_min_tiles", &f->min_tiles);
    key_u32(g, "clip.vision.preproc_max_tiles", &f->max_tiles);
    key_u32(g, "clip.vision.preproc_tile_size", &f->tile_size);
    const int64_t kt = gguf_find_key(g, "clip.vision.preproc_max_pixels_tolerance");
    if (kt >= 0 && gguf_get_kv_type(g, kt) == GGUF_TYPE_FLOAT32) f->tile_tolerance = gguf_get_val_f32(g, kt);
    const struct ggml_tensor *pe = ggml_get_tensor(meta, "v.position_embd.weight"), *mm1 = ggml_get_tensor(meta, "mm.1.weight"),
                             *mm2 = ggml_get_tensor(meta, "mm.2.weight");
    if (!pe || !mm1 || !mm2 || mm1->ne[0] != (int64_t)f->n_embd * f->merge * f->merge || f->min_tiles < 1 || f->min_tiles > f->max_tiles) {
        say(why, why_len, "its picture part's positions or projection are not LFM2-VL's");
        return -1;
    }
    f->n_pos_grid = (int)lround(sqrt((double)pe->ne[1]));
    f->n_out = (int)mm2->ne[1];
    const long long area = (long long)f->patch_size * f->patch_size * f->merge * f->merge;
    f->min_pixels = 64 * area, f->max_pixels = 256 * area;
    f->beg = "<|image_start|>", f->end = "<|image_end|>", f->tile_word = "<|img_row_%d_col_%d|>", f->thumb_word = "<|img_thumbnail|>";
    return 0;
}

static int read_facts_lfm3vl(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_LFM3VL, f->round_even = 1, f->noncausal_swa = 0, f->merge = 2;
    f->beg = "<|vision_start|>", f->end = "<|vision_end|>";
    int minp = 0, maxp = 0;
    key_u32(g, "clip.vision.spatial_merge_size", &f->merge);
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.attention.head_count_kv", &f->n_head_kv) || key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) ||
        key_u32(g, "clip.vision.image_min_pixels", &minp) || key_u32(g, "clip.vision.image_max_pixels", &maxp) || f->merge != 2 ||
        f->n_head <= 0 || f->n_head_kv <= 0 || f->n_head % f->n_head_kv || f->n_embd % f->n_head || minp <= 0 || maxp < minp) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads, its pixels; a 2x2 merge)");
        return -1;
    }
    read_norm_facts(g, f);
    const int64_t kr = gguf_find_key(g, "clip.vision.image_resize_algo");
    const char *algo = kr >= 0 && gguf_get_kv_type(g, kr) == GGUF_TYPE_STRING ? gguf_get_val_str(g, kr) : "";
    if (!strcmp(algo, "bilinear")) f->resize_mode = 1 | AG_RESIZE_TORCH;
    else if (!strcmp(algo, "bicubic")) f->resize_mode = AG_RESIZE_TORCH;
    else { say(why, why_len, "its picture part resizes by \"%s\", which AIGearbox does not read", algo); return -1; }
    const struct ggml_tensor *mm2 = ggml_get_tensor(meta, "mm.2.weight"), *en = ggml_get_tensor(meta, "v.embedding_norm.weight");
    if (!mm2 || !en) { say(why, why_len, "its picture part has no projection or no embedding norm"); return -1; }
    f->n_out = (int)mm2->ne[1];
    const long long area = (long long)f->patch_size * f->patch_size * f->merge * f->merge;
    const long long most = maxp / area < 4096 ? maxp / area : 4096;
    f->min_pixels = (minp / area) * area, f->max_pixels = most * area;
    return 0;
}

int ag_vision_in_model_family(const char *family) {
    return family && (!strcmp(family, "qwen25vl") || !strcmp(family, "nemotron_h_omni") || !strcmp(family, "deepseekocr"));
}

static const struct ggml_tensor *meta_either(struct ggml_context *meta, const char *a, const char *b);

static int read_facts_nemotron(const struct gguf_context *g, struct ggml_context *meta, int in_model, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_NEMOTRON, f->round_even = 0, f->beg = "<img>", f->end = "</img>", f->in_model = in_model, f->merge = 2;
    const char *pre = in_model ? "nemotron_h_omni.vision." : "clip.vision.";
    char k[96];
    int minp = 0, maxp = 0;
#define KEY(name, dst) (snprintf(k, sizeof(k), "%s%s", pre, name), key_u32(g, k, dst))
    KEY("projector.scale_factor", &f->merge);
    if (KEY("patch_size", &f->patch_size) || KEY("embedding_length", &f->n_embd) || KEY("block_count", &f->n_layer) ||
        KEY("attention.head_count", &f->n_head) || KEY("feed_forward_length", &f->n_ff) || f->merge != 2 || f->n_head <= 0 ||
        f->n_embd % f->n_head || f->patch_size <= 0) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads, feed-forward; a 2x2 unshuffle)");
        return -1;
    }
    if (in_model ? KEY("min_num_patches", &minp) || KEY("max_num_patches", &maxp) : KEY("image_min_pixels", &minp) || KEY("image_max_pixels", &maxp)) {
        say(why, why_len, "its picture part names no picture sizes");
        return -1;
    }
#undef KEY
    const long long pp = (long long)f->patch_size * f->patch_size;
    f->min_pixels = in_model ? minp * pp : minp, f->max_pixels = in_model ? maxp * pp : maxp;
    snprintf(k, sizeof(k), "%sattention.layer_norm_epsilon", pre);
    const int64_t ke = gguf_find_key(g, k);
    f->eps = ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, ke) : 1e-6f;
    for (int a = 0; a < 2; a++) {
        snprintf(k, sizeof(k), "%s%s", pre, a ? "image_std" : "image_mean");
        const int64_t ka = gguf_find_key(g, k);
        if (!(ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, ka) == GGUF_TYPE_FLOAT32 && gguf_get_arr_n(g, ka) == 3)) {
            say(why, why_len, "its picture part names no image mean and deviation");
            return -1;
        }
        memcpy(a ? f->std : f->mean, gguf_get_arr_data(g, ka), 3 * sizeof(float));
    }
    const struct ggml_tensor *mm3 = meta_either(meta, "mm.2.weight", "mm.model.mlp.3.weight"), *cls = meta_either(meta, "v.cls_embd", "v.class_embd");
    const struct ggml_tensor *pe = meta_either(meta, "v.position_embd", "v.position_embd.weight");
    if (!mm3 || !cls || !pe) { say(why, why_len, "its picture part has no projection, no registers or no positions"); return -1; }
    f->n_out = (int)mm3->ne[1], f->n_registers = (int)cls->ne[1], f->n_pos_grid = (int)lround(sqrt((double)pe->ne[1]));
    if (in_model)
        for (struct ggml_tensor *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t))
            if (!strncmp(t->name, "v.", 2) || (!strncmp(t->name, "mm.", 3) && strncmp(t->name, "mm.a.", 5))) f->part_bytes += (long long)ggml_nbytes(t);
    return 0;
}

static int read_facts_gemma3nv(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_GEMMA3NV, f->beg = "<start_of_image>", f->end = "<end_of_image>", f->bilinear = 1, f->merge = 1, f->eps = 1e-6f;
    if (key_u32(g, "clip.vision.image_size", &f->image_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) || f->image_size % 16) {
        say(why, why_len, "its picture part's settings are not whole (its square, its width)");
        return -1;
    }
    key_u32(g, "clip.vision.attention.head_count", &f->n_head);
    f->patch_size = f->image_size / 16;
    read_norm_facts(g, f);
    const struct ggml_tensor *proj = ggml_get_tensor(meta, "mm.input_projection.weight");
    if (!proj || !ggml_get_tensor(meta, "v.conv_stem.conv.weight")) { say(why, why_len, "its picture part has no stem or no projection"); return -1; }
    f->n_out = (int)proj->ne[1];
    return 0;
}

static int read_facts_dsocr(const struct gguf_context *g, struct ggml_context *meta, int in_model, ag_vision_facts *f, char *why, size_t why_len) {
    f->kind = AG_VISION_DEEPSEEKOCR, f->in_model = in_model, f->beg = "", f->end = "\n", f->tile_word = "", f->thumb_word = NULL, f->ov_last = 1;
    f->patch_size = 16, f->merge = 1, f->image_size = 1024, f->tile_size = 640, f->min_tiles = 2, f->max_tiles = 9, f->window = 14;
    f->quick_gelu = 1, f->eps = 1e-5f;
    f->pad[0] = f->pad[1] = f->pad[2] = 127;
    for (int c = 0; c < 3; c++) f->mean[c] = 0.5f, f->std[c] = 0.5f;
    const char *pre = in_model ? "deepseekocr.vision." : "clip.vision.", *spre = in_model ? "deepseekocr.sam." : "clip.vision.sam.";
    char k[96];
#define KEY(p, name, dst) (snprintf(k, sizeof(k), "%s%s", p, name), key_u32(g, k, dst))
    if (KEY(pre, "embedding_length", &f->n_embd) || KEY(pre, "block_count", &f->n_layer) || KEY(pre, in_model ? "head_count" : "attention.head_count", &f->n_head) ||
        KEY(spre, "embedding_length", &f->sam_embd) || KEY(spre, "block_count", &f->sam_layer) || KEY(spre, "head_count", &f->sam_head) ||
        f->n_head <= 0 || f->n_embd % f->n_head || f->sam_head <= 0 || f->sam_embd % f->sam_head || f->sam_layer < 12) {
        say(why, why_len, "its picture part's settings are not whole (CLIP's width, blocks, heads; SAM's width, blocks, heads)");
        return -1;
    }
    if (!in_model) {
        KEY(pre, "window_size", &f->window), KEY(pre, "preproc_min_tiles", &f->min_tiles), KEY(pre, "preproc_max_tiles", &f->max_tiles);
        read_norm_facts(g, f);
    }
#undef KEY
    const struct ggml_tensor *fc = meta_either(meta, "mm.layers.weight", "mm.model.fc.weight"), *up = meta_either(meta, "v.blk.0.mlp.fc1.weight", "v.blk.0.ffn_up.weight");
    if (!fc || !up || fc->ne[0] != 2 * f->n_embd) { say(why, why_len, "its picture part has no projection of CLIP's and SAM's outputs joined"); return -1; }
    f->n_out = (int)fc->ne[1], f->n_ff = (int)up->ne[1];
    if (in_model)
        for (struct ggml_tensor *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t))
            if (!strncmp(t->name, "v.", 2) || !strncmp(t->name, "s.", 2) || !strncmp(t->name, "mm.", 3)) f->part_bytes += (long long)ggml_nbytes(t);
    return 0;
}

static const struct ggml_tensor *meta_either(struct ggml_context *meta, const char *a, const char *b) {
    const struct ggml_tensor *t = ggml_get_tensor(meta, a);
    return t ? t : ggml_get_tensor(meta, b);
}

static int read_facts_qwen25vl(const struct gguf_context *g, struct ggml_context *meta, int in_model, ag_vision_facts *f, char *why,
                               size_t why_len) {
    f->kind = AG_VISION_QWEN25VL, f->round_even = 1, f->beg = "<|vision_start|>", f->end = "<|vision_end|>", f->in_model = in_model;
    const char *pre = in_model ? "qwen25vl.vision." : "clip.vision.";
    char k[96];
    f->merge = 2, f->window = 112, f->wa_pattern = 8;
#define KEY(name, dst) (snprintf(k, sizeof(k), "%s%s", pre, name), key_u32(g, k, dst))
    KEY("spatial_merge_size", &f->merge);
    KEY("window_size", &f->window);
    if (KEY("patch_size", &f->patch_size) || KEY("embedding_length", &f->n_embd) || KEY("block_count", &f->n_layer) ||
        KEY("attention.head_count", &f->n_head) || f->merge != 2 || f->n_head <= 0 || f->n_embd % f->n_head || f->patch_size <= 0) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads; a 2x2 merge)");
        return -1;
    }
#undef KEY
    if (in_model) {
        const int64_t kf = gguf_find_key(g, "qwen25vl.vision.fullatt_block_indexes");
        if (kf >= 0 && gguf_get_kv_type(g, kf) == GGUF_TYPE_ARRAY && gguf_get_arr_n(g, kf) > 0) {
            const enum gguf_type at = gguf_get_arr_type(g, kf);
            const int first = at == GGUF_TYPE_INT32 || at == GGUF_TYPE_UINT32 ? ((const int32_t *)gguf_get_arr_data(g, kf))[0]
                            : at == GGUF_TYPE_INT64 || at == GGUF_TYPE_UINT64 ? (int)((const int64_t *)gguf_get_arr_data(g, kf))[0] : -1;
            if (first >= 0) f->wa_pattern = first + 1;
        }
    } else {
        f->wa_pattern = 0;
        if (key_u32(g, "clip.vision.n_wa_pattern", &f->wa_pattern) || f->wa_pattern <= 0) {
            say(why, why_len, "its picture part names no window pattern (clip.vision.n_wa_pattern)");
            return -1;
        }
    }
    const int64_t ke = gguf_find_key(g, in_model ? "qwen25vl.vision.attention.layer_norm_epsilon" : "clip.vision.attention.layer_norm_epsilon");
    f->eps = ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, ke) : 1e-6f;
    static const float clip_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, clip_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    memcpy(f->mean, clip_mean, sizeof(clip_mean)), memcpy(f->std, clip_std, sizeof(clip_std));
    const char *arrs[2] = {in_model ? "qwen25vl.vision.image_mean" : "clip.vision.image_mean", in_model ? "qwen25vl.vision.image_std" : "clip.vision.image_std"};
    for (int a = 0; a < 2; a++) {
        const int64_t ka = gguf_find_key(g, arrs[a]);
        if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, ka) == GGUF_TYPE_FLOAT32 && gguf_get_arr_n(g, ka) == 3)
            memcpy(a ? f->std : f->mean, gguf_get_arr_data(g, ka), 3 * sizeof(float));
    }
    const struct ggml_tensor *mm2 = meta_either(meta, "v.merger.mlp.2.weight", "mm.2.weight");
    const struct ggml_tensor *up = ggml_get_tensor(meta, "v.blk.0.ffn_up.weight");
    if (!mm2 || !up) { say(why, why_len, "its picture part has no projection or no feed-forward"); return -1; }
    f->n_out = (int)mm2->ne[1], f->n_ff = (int)up->ne[1];
    if (in_model)
        for (struct ggml_tensor *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t))
            if (!strncmp(t->name, "v.", 2) || !strncmp(t->name, "mm.", 3)) f->part_bytes += (long long)ggml_nbytes(t);
    const long long area = (long long)f->patch_size * f->patch_size * f->merge * f->merge;
    f->min_pixels = 8 * area, f->max_pixels = 4096 * area;
    return 0;
}

static int read_facts(const struct gguf_context *g, struct ggml_context *meta, ag_vision_facts *f, char *why, size_t why_len) {
    memset(f, 0, sizeof(*f));
    int64_t kt = gguf_find_key(g, "clip.projector_type");
    if (kt < 0) kt = gguf_find_key(g, "clip.vision.projector_type");
    const char *type = kt >= 0 && gguf_get_kv_type(g, kt) == GGUF_TYPE_STRING ? gguf_get_val_str(g, kt) : "";
    if (!*type) {
        const int64_t ka = gguf_find_key(g, "general.architecture");
        const char *arch = ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING ? gguf_get_val_str(g, ka) : "";
        char kb[96];
        snprintf(kb, sizeof(kb), "%s.vision.block_count", arch);
        if (!strcmp(arch, "nemotron_h_omni") && gguf_find_key(g, kb) >= 0) return read_facts_nemotron(g, meta, 1, f, why, why_len);
        if (!strcmp(arch, "deepseekocr") && gguf_find_key(g, kb) >= 0) return read_facts_dsocr(g, meta, 1, f, why, why_len);
        if (ag_vision_in_model_family(arch) && gguf_find_key(g, kb) >= 0) return read_facts_qwen25vl(g, meta, 1, f, why, why_len);
    }
    if (!strcmp(type, "qwen2.5vl_merger")) return read_facts_qwen25vl(g, meta, 0, f, why, why_len);
    if (!strcmp(type, "gemma4uv")) return read_facts_gemma4uv(g, meta, f, why, why_len);
    if (!strcmp(type, "gemma4v")) return read_facts_gemma4v(g, meta, f, why, why_len);
    if (!strcmp(type, "gemma3")) return read_facts_gemma3(g, meta, f, why, why_len);
    if (!strcmp(type, "mlp")) return read_facts_llava(g, meta, f, why, why_len);
    if (!strcmp(type, "resampler")) return read_facts_minicpmv(g, meta, f, why, why_len);
    if (!strcmp(type, "glm4v")) return read_facts_glm4v(g, meta, f, why, why_len);
    if (!strcmp(type, "lfm2")) return read_facts_lfm2(g, meta, f, why, why_len);
    if (!strcmp(type, "d1omni_v")) {
        const int rc = read_facts_lfm2(g, meta, f, why, why_len);
        if (rc == 0) f->proj_gelu_erf = 1, f->beg = f->end = "", f->tile_word = "", f->thumb_word = NULL;
        return rc;
    }
    if (!strcmp(type, "lfm3vl")) return read_facts_lfm3vl(g, meta, f, why, why_len);
    if (!strcmp(type, "nemotron_omni")) return read_facts_nemotron(g, meta, 0, f, why, why_len);
    if (!strcmp(type, "deepseekocr")) return read_facts_dsocr(g, meta, 0, f, why, why_len);
    if (!strcmp(type, "gemma3nv")) return read_facts_gemma3nv(g, meta, f, why, why_len);
    if (strcmp(type, "qwen3vl_merger")) {
        say(why, why_len, "its picture part is a %s projector; AIGearbox reads Qwen3.5's (qwen3vl_merger), Qwen2.5-VL's (qwen2.5vl_merger, or in Ollama's own file), Gemma 4's (gemma4uv, gemma4v), Gemma 3's (gemma3), LLaVA's (mlp), MiniCPM-V's (resampler), GLM-4V's (glm4v), LFM2-VL's (lfm2) and LFM3-VL's (lfm3vl)",
            *type ? type : "nameless");
        return -1;
    }
    f->kind = AG_VISION_QWEN3VL, f->round_even = 1, f->beg = "<|vision_start|>", f->end = "<|vision_end|>";
    f->merge = 2;
    key_u32(g, "clip.vision.spatial_merge_size", &f->merge);
    if (key_u32(g, "clip.vision.patch_size", &f->patch_size) || key_u32(g, "clip.vision.embedding_length", &f->n_embd) ||
        key_u32(g, "clip.vision.block_count", &f->n_layer) || key_u32(g, "clip.vision.attention.head_count", &f->n_head) ||
        key_u32(g, "clip.vision.feed_forward_length", &f->n_ff) || f->merge != 2 || f->n_head <= 0 || f->n_embd % f->n_head) {
        say(why, why_len, "its picture part's settings are not whole (patch, width, blocks, heads; a 2x2 merge)");
        return -1;
    }
    read_norm_facts(g, f);
    for (int il = 0; il < f->n_layer; il++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "v.deepstack.%d.fc1.weight", il);
        f->n_deepstack += ggml_get_tensor(meta, nm) != NULL;
    }
    const struct ggml_tensor *pe = ggml_get_tensor(meta, "v.position_embd.weight"), *mm2 = ggml_get_tensor(meta, "mm.2.weight");
    if (!pe || !mm2) { say(why, why_len, "its picture part has no position embeddings or no projection"); return -1; }
    f->n_pos_grid = (int)lround(sqrt((double)pe->ne[1]));
    f->n_out = (int)mm2->ne[1] * (1 + f->n_deepstack);
    const long long area = (long long)f->patch_size * f->patch_size * f->merge * f->merge;
    f->min_pixels = 8 * area, f->max_pixels = 4096 * area;
    return 0;
}

size_t ag_vision_card_reserve(const ag_vision_facts *f, long long file_bytes) {
    if (f->kind == AG_VISION_GEMMA3NV) return (size_t)file_bytes + ((size_t)3 << 29);
    if (f->kind == AG_VISION_DEEPSEEKOCR) {
        return (size_t)(f->in_model ? f->part_bytes : file_bytes) + ((size_t)5 << 29);
    }
    if (f->kind == AG_VISION_GEMMA4UV) {
        const double tokens = (double)f->max_pixels / ((double)f->patch_size * f->patch_size), pix = 3.0 * f->patch_size * f->patch_size;
        return (size_t)file_bytes + (size_t)(tokens * (2.0 * pix + 6.0 * f->n_out) * 4.0 * 1.5);
    }
    const double patches = (double)f->max_pixels / ((double)f->patch_size * f->patch_size);
    const long long own = f->in_model ? f->part_bytes : file_bytes;
    const double mask = f->kind == AG_VISION_QWEN25VL && f->wa_pattern > 0 ? patches * patches * 2.0 : 0.0;
    return (size_t)own + (size_t)(patches * (5.0 * f->n_embd + f->n_ff) * 4.0 * 1.5 + mask);
}

int ag_vision_facts_of(const char *path, ag_vision_facts *f, char *why, size_t why_len) {
    struct ggml_context *meta = NULL;
    struct gguf_init_params gp = {true, &meta};
    struct gguf_context *g = gguf_init_from_file(path, gp);
    if (!g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); return -1; }
    const int rc = read_facts(g, meta, f, why, why_len);
    gguf_free(g);
    if (meta) ggml_free(meta);
    return rc;
}

#define PRECISION_BITS 22

static double bicubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

static unsigned char clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (unsigned char)v; }

static double triangle(double x) {
    if (x < 0.0) x = -x;
    return x < 1.0 ? 1.0 - x : 0.0;
}

static int weights_of(int in, int out, int mode, int **bounds_out, int32_t **weights_out) {
    const int bilinear = mode & 1, torch = mode & AG_RESIZE_TORCH;
    double filterscale, scale;
    filterscale = scale = (double)in / out;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = (bilinear ? 1.0 : 2.0) * filterscale;
    const int ksize = (int)ceil(support) * 2 + 1;
    double *pre = calloc((size_t)out * ksize, sizeof(double));
    int *bounds = malloc(sizeof(int) * (size_t)out * 2);
    for (int xx = 0; xx < out; xx++) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
        double ww = 0.0;
        int xmin = (int)(center - support + 0.5), xmax = (int)(center + support + 0.5), x;
        if (xmin < 0) xmin = 0;
        if (xmax > in) xmax = in;
        xmax -= xmin;
        for (x = 0; x < xmax; x++) {
            const double w = bilinear ? triangle((x + xmin - center + 0.5) * ss) : bicubic((x + xmin - center + 0.5) * ss);
            pre[(size_t)xx * ksize + x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; x++)
            if (ww != 0.0) pre[(size_t)xx * ksize + x] /= ww;
        for (; x < ksize; x++) pre[(size_t)xx * ksize + x] = 0;
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    int32_t *weights = malloc(sizeof(int32_t) * (size_t)out * ksize);
    int precision = PRECISION_BITS;
    if (torch) {
        double wmax = pre[0];
        for (size_t i = 1; i < (size_t)out * ksize; i++) wmax = pre[i] > wmax ? pre[i] : wmax;
        for (precision = 0; precision < PRECISION_BITS; precision++)
            if ((int)(0.5 + wmax * (1 << (precision + 1))) >= (1 << 15)) break;
    }
    const double fxp = ldexp(1.0, precision);
    for (size_t i = 0; i < (size_t)out * ksize; i++) {
        const double r = pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5);
        weights[i] = (int32_t)r * (1 << (PRECISION_BITS - precision));
    }
    free(pre);
    *bounds_out = bounds;
    *weights_out = weights;
    return ksize;
}

static unsigned char *resample_horizontal(const unsigned char *src, int in_nx, int in_ny, int out_nx, int ksize, const int *bounds,
                                          const int32_t *weights) {
    unsigned char *out = malloc((size_t)out_nx * in_ny * 3);
    for (int yy = 0; yy < in_ny; yy++) {
        const unsigned char *row = src + (size_t)yy * in_nx * 3;
        unsigned char *dst = out + (size_t)yy * out_nx * 3;
        for (int xx = 0; xx < out_nx; xx++) {
            const int xmin = bounds[xx * 2], xcnt = bounds[xx * 2 + 1];
            const int32_t *k = &weights[(size_t)xx * ksize];
            const unsigned char *p = row + (size_t)xmin * 3;
            int32_t s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
            for (int x = 0; x < xcnt; x++, p += 3) s0 += p[0] * k[x], s1 += p[1] * k[x], s2 += p[2] * k[x];
            dst[xx * 3 + 0] = clip8(s0 >> PRECISION_BITS);
            dst[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
            dst[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
        }
    }
    return out;
}

static unsigned char *resample_vertical(const unsigned char *src, int in_nx, int out_ny, int ksize, const int *bounds, const int32_t *weights) {
    const size_t row = (size_t)in_nx * 3;
    unsigned char *out = malloc(row * out_ny);
    int32_t *acc = malloc(sizeof(int32_t) * row);
    for (int yy = 0; yy < out_ny; yy++) {
        const int ymin = bounds[yy * 2], ycnt = bounds[yy * 2 + 1];
        const int32_t *k = &weights[(size_t)yy * ksize];
        for (size_t i = 0; i < row; i++) acc[i] = 1 << (PRECISION_BITS - 1);
        for (int y = 0; y < ycnt; y++) {
            const unsigned char *s = src + (size_t)(ymin + y) * row;
            const int32_t w = k[y];
            for (size_t i = 0; i < row; i++) acc[i] += s[i] * w;
        }
        unsigned char *dst = out + (size_t)yy * row;
        for (size_t i = 0; i < row; i++) dst[i] = clip8(acc[i] >> PRECISION_BITS);
    }
    free(acc);
    return out;
}

static unsigned char *resize_pillow(const unsigned char *src, int w, int h, int tw, int th, int mode) {
    if (tw == w && th == h) {
        unsigned char *out = malloc((size_t)w * h * 3);
        memcpy(out, src, (size_t)w * h * 3);
        return out;
    }
    int *bh = NULL, *bv = NULL;
    int32_t *kh = NULL, *kv = NULL;
    const int need_h = tw != w, need_v = th != h;
    const int ksh = need_h ? weights_of(w, tw, mode, &bh, &kh) : 0, ksv = need_v ? weights_of(h, th, mode, &bv, &kv) : 0;
    unsigned char *out;
    if (need_h && need_v) {
        unsigned char *tmp = resample_horizontal(src, w, h, tw, ksh, bh, kh);
        out = resample_vertical(tmp, tw, th, ksv, bv, kv);
        free(tmp);
    } else if (need_h) {
        out = resample_horizontal(src, w, h, tw, ksh, bh, kh);
    } else {
        out = resample_vertical(src, w, th, ksv, bv, kv);
    }
    free(bh), free(bv), free(kh), free(kv);
    return out;
}

static void smart_size(int width, int height, int align, long long min_px, long long max_px, int even, int *tw, int *th) {
    const float f = (float)align, qw = (float)width / f, qh = (float)height / f;
    int w_bar = (int)(even ? nearbyintf(qw) : roundf(qw)) * align, h_bar = (int)(even ? nearbyintf(qh) : roundf(qh)) * align;
    if (w_bar < align) w_bar = align;
    if (h_bar < align) h_bar = align;
    if (max_px > 0 && (long long)h_bar * w_bar > max_px) {
        const float beta = sqrtf((float)height * width / (float)max_px);
        h_bar = (int)floorf(((float)height / beta) / f) * align;
        w_bar = (int)floorf(((float)width / beta) / f) * align;
        if (h_bar < align) h_bar = align;
        if (w_bar < align) w_bar = align;
    } else if (min_px > 0 && (long long)h_bar * w_bar < min_px) {
        const float beta = sqrtf((float)min_px / ((float)height * width));
        h_bar = (int)ceilf(((float)height * beta) / f) * align;
        w_bar = (int)ceilf(((float)width * beta) / f) * align;
    }
    *tw = w_bar, *th = h_bar;
}

static int turned(const unsigned char *b, size_t n) {
    if (n < 4 || b[0] != 0xFF || b[1] != 0xD8) return 1;
    for (size_t i = 2; i + 4 <= n && b[i] == 0xFF && b[i + 1] != 0xDA;) {
        const size_t len = (size_t)b[i + 2] << 8 | b[i + 3];
        if (len < 2 || i + 2 + len > n) return 1;
        const unsigned char *t = b + i + 10;
        const size_t tn = len >= 8 ? len - 8 : 0;
        if (b[i + 1] == 0xE1 && tn >= 14 && !memcmp(b + i + 4, "Exif\0", 6)) {
            const int le = t[0] == 'I';
#define U16(o) (le ? (unsigned)t[o] | (unsigned)t[(o) + 1] << 8 : (unsigned)t[o] << 8 | (unsigned)t[(o) + 1])
            const size_t dir = le ? (size_t)t[4] | (size_t)t[5] << 8 | (size_t)t[6] << 16 | (size_t)t[7] << 24 : (size_t)t[4] << 24 | (size_t)t[5] << 16 | (size_t)t[6] << 8 | t[7];
            if (dir > tn - 2) return 1;
            const unsigned k = U16(dir);
            for (unsigned e = 0; e < k && dir + 2 + 12 * (size_t)(e + 1) <= tn; e++) {
                const size_t at = dir + 2 + 12 * (size_t)e;
                if (U16(at) == 0x0112) { const unsigned v = U16(at + 8); return v >= 1 && v <= 8 ? (int)v : 1; }
            }
#undef U16
            return 1;
        }
        i += 2 + len;
    }
    return 1;
}

static unsigned char *upright(unsigned char *rgb, int *w, int *h, int o) {
    const int W = *w, H = *h, side = o >= 5, nw = side ? H : W, nh = side ? W : H;
    unsigned char *out = o > 1 ? malloc((size_t)W * H * 3) : NULL;
    if (!out) return rgb;
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++) {
            int sx = side ? y : x, sy = side ? x : y;
            if (o == 2 || o == 3 || o == 7 || o == 8) sx = W - 1 - sx;
            if (o == 3 || o == 4 || o == 6 || o == 7) sy = H - 1 - sy;
            memcpy(out + ((size_t)y * nw + x) * 3, rgb + ((size_t)sy * W + sx) * 3, 3);
        }
    free(rgb);
    *w = nw, *h = nh;
    return out;
}

unsigned char *ag_picture_rgb(const unsigned char *bytes, size_t n, int *w, int *h, char *why, size_t why_len) {
    *w = *h = 0;
    if (!n || n > (size_t)1 << 30) { say(why, why_len, "the picture is empty or too large"); return NULL; }
    int c = 0;
    unsigned char *rgb = stbi_load_from_memory(bytes, (int)n, w, h, &c, 3);
    if (!rgb) { say(why, why_len, "the picture could not be read: %s", stbi_failure_reason()); return NULL; }
    const size_t pn = (size_t)*w * (size_t)*h * 3;
    unsigned char *out = malloc(pn);
    if (out) memcpy(out, rgb, pn);
    else say(why, why_len, "no memory for the picture");
    stbi_image_free(rgb);
    return out ? upright(out, w, h, turned(bytes, n)) : NULL;
}

static unsigned char *fit_into(const unsigned char *rgb, int w, int h, int tw, int th, int bilinear, const unsigned char colour[3]) {
    if (w == tw && h == th) return resize_pillow(rgb, w, h, tw, th, bilinear);
    const float sw = (float)tw / (float)w, sh = (float)th / (float)h, sc = sw < sh ? sw : sh;
    int nw = (int)ceilf((float)w * sc), nh = (int)ceilf((float)h * sc);
    if (nw > tw) nw = tw;
    if (nh > th) nh = th;
    unsigned char *fit = resize_pillow(rgb, w, h, nw, nh, bilinear), *out = malloc((size_t)tw * th * 3);
    for (size_t q = 0; q < (size_t)tw * th; q++) memcpy(out + q * 3, colour, 3);
    const int ox = (tw - nw) / 2, oy = (th - nh) / 2;
    for (int y = 0; y < nh; y++) memcpy(out + ((size_t)(y + oy) * tw + ox) * 3, fit + (size_t)y * nw * 3, (size_t)nw * 3);
    free(fit);
    return out;
}

static void best_pinpoint(const ag_vision_facts *f, int w, int h, int *bw, int *bh) {
    int best_eff = 0, best_waste = INT32_MAX;
    *bw = f->pinpoints[0], *bh = f->pinpoints[1];
    for (int i = 0; i < f->n_pinpoints; i++) {
        const int cw = f->pinpoints[2 * i], ch = f->pinpoints[2 * i + 1];
        const float sw = (float)cw / (float)w, sh = (float)ch / (float)h, sc = sw < sh ? sw : sh;
        const int tw = (int)((float)w * sc), th = (int)((float)h * sc);
        const int eff = tw * th < w * h ? tw * th : w * h, waste = cw * ch - eff;
        if (eff > best_eff || (eff == best_eff && waste < best_waste)) best_eff = eff, best_waste = waste, *bw = cw, *bh = ch;
    }
}

static int read_tiled(const ag_vision_facts *f, unsigned char *rgb, int w, int h, ag_picture *p) {
    static const unsigned char black[3] = {0, 0, 0};
    const int S = f->image_size;
    int cw = 0, ch = 0, parts = 1;
    unsigned char *ref = NULL;
    if (w > S || h > S) {
        best_pinpoint(f, w, h, &cw, &ch);
        ref = fit_into(rgb, w, h, cw, ch, f->bilinear, black);
        parts += (cw / S) * (ch / S);
    }
    const size_t sq = (size_t)S * S;
    p->pixels = malloc(sizeof(float) * sq * 3 * (size_t)parts);
    unsigned char *one = malloc(sq * 3);
    for (int k = 0; k < parts; k++) {
        if (k < parts - 1) {
            const int x0 = (k % (cw / S)) * S, y0 = (k / (cw / S)) * S;
            for (int y = 0; y < S; y++) memcpy(one + (size_t)y * S * 3, ref + ((size_t)(y0 + y) * cw + x0) * 3, (size_t)S * 3);
        } else {
            unsigned char *ov = resize_pillow(rgb, w, h, S, S, f->bilinear);
            memcpy(one, ov, sq * 3);
            free(ov);
        }
        float *px = p->pixels + (size_t)k * sq * 3;
        for (size_t i = 0; i < sq; i++)
            for (int c = 0; c < 3; c++) px[(size_t)c * sq + i] = ((float)one[i * 3 + c] / 255.0f - f->mean[c]) / f->std[c];
    }
    free(one), free(ref);
    p->width = p->height = S, p->parts = parts, p->nx = S / f->patch_size, p->ny = (S / f->patch_size) * parts;
    return 0;
}

static int ensure_divide(int length, int patch) {
    const int v = (int)round((double)length / patch) * patch;
    return v > patch ? v : patch;
}

static void best_resize(int w, int h, int scale, int patch, int allow_up, int *ow, int *oh) {
    if ((long long)w * h > (long long)scale * scale || allow_up) {
        const float r = (float)w / (float)h;
        h = (int)((float)scale / sqrtf(r));
        w = (int)((float)h * r);
    }
    *ow = ensure_divide(w, patch), *oh = ensure_divide(h, patch);
}

static void best_grid(int max_slices, int multiple, float log_ratio, int *gw, int *gh) {
    float min_error = INFINITY;
    *gw = 1, *gh = 1;
    const int cands[3] = {multiple - 1, multiple, multiple + 1};
    for (int c = 0; c < 3; c++) {
        const int num = cands[c];
        if (num == 1 || num > max_slices) continue;
        for (int m = 1; m <= num; m++) {
            if (num % m) continue;
            const float error = (float)fabs((double)log_ratio - log(1.0 * m / (num / m)));
            if (error < min_error) *gw = m, *gh = num / m, min_error = error;
        }
    }
}

static void normalize_into(const ag_vision_facts *f, const unsigned char *rgb, int w, int h, ag_picture *p) {
    const size_t np = (size_t)w * h;
    p->pixels = malloc(sizeof(float) * np * 3);
    for (size_t i = 0; i < np; i++)
        for (int c = 0; c < 3; c++) p->pixels[(size_t)c * np + i] = ((float)rgb[i * 3 + c] / 255.0f - f->mean[c]) / f->std[c];
    p->width = w, p->height = h, p->nx = f->query_num, p->ny = 1, p->plain = 1;
}

static void read_minicpmv(const ag_vision_facts *f, const unsigned char *rgb, int w, int h, ag_picture *p) {
    static const unsigned char black[3] = {0, 0, 0};
    const int S = f->image_size, ps = f->patch_size;
    if (!(w > S || h > S)) {
        unsigned char *ov = resize_pillow(rgb, w, h, S, S, 0);
        normalize_into(f, ov, S, S, p);
        free(ov);
        return;
    }
    int ow, oh, gw, gh;
    best_resize(w, h, S, ps, 0, &ow, &oh);
    const float log_ratio = logf((float)w / (float)h), ratio = (float)w * (float)h / (float)(S * S);
    const int multiple = (int)fmin((double)ceilf(ratio), (double)f->max_slices);
    best_grid(f->max_slices, multiple, log_ratio, &gw, &gh);
    int rw, rh, cw, ch;
    best_resize(ensure_divide(w, gw) / gw, ensure_divide(h, gh) / gh, S, ps, 1, &cw, &ch);
    rw = cw * gw, rh = ch * gh;
    unsigned char *ov = resize_pillow(rgb, w, h, ow, oh, 0);
    normalize_into(f, ov, ow, oh, p);
    free(ov);
    unsigned char *ref = fit_into(rgb, w, h, rw, rh, 0, black), *one = malloc((size_t)cw * ch * 3);
    p->n_subs = gw * gh, p->grid_x = gw;
    p->subs = calloc((size_t)p->n_subs, sizeof(ag_picture));
    for (int k = 0; k < p->n_subs; k++) {
        const int x0 = (k % gw) * cw, y0 = (k / gw) * ch;
        for (int y = 0; y < ch; y++) memcpy(one + (size_t)y * cw * 3, ref + ((size_t)(y0 + y) * rw + x0) * 3, (size_t)cw * 3);
        normalize_into(f, one, cw, ch, &p->subs[k]);
    }
    free(one), free(ref);
}

static void normalize_pass(const ag_vision_facts *f, const unsigned char *rgb, int w, int h, int nx, int ny, ag_picture *p) {
    normalize_into(f, rgb, w, h, p);
    p->nx = nx, p->ny = ny;
}

static void read_lfm2(const ag_vision_facts *f, const unsigned char *rgb, int w, int h, ag_picture *p) {
    const int ps = f->patch_size, align = ps * f->merge, T = f->tile_size;
    const double H = h, Wd = w;
    int hb = (int)nearbyint(H / align) * align, wb = (int)nearbyint(Wd / align) * align;
    hb = hb > align ? hb : align, wb = wb > align ? wb : align;
    if ((double)hb * wb > (double)f->max_pixels) {
        const double beta = sqrt(H * Wd / (double)f->max_pixels);
        hb = (int)floor(H / beta / align) * align, wb = (int)floor(Wd / beta / align) * align;
        hb = hb > align ? hb : align, wb = wb > align ? wb : align;
    } else if ((double)hb * wb < (double)f->min_pixels) {
        const double beta = sqrt((double)f->min_pixels / (H * Wd));
        hb = (int)ceil(H * beta / align) * align, wb = (int)ceil(Wd * beta / align) * align;
    }
    const int tokens_of_w = (wb / ps + f->merge - 1) / f->merge, tokens_of_h = (hb / ps + f->merge - 1) / f->merge;
    unsigned char *ov = resize_pillow(rgb, w, h, wb, hb, f->resize_mode);
    normalize_pass(f, ov, wb, hb, tokens_of_w, tokens_of_h, p);
    free(ov);
    int th = (int)nearbyint((double)h / align) * align, tw = (int)nearbyint((double)w / align) * align;
    th = th > ps ? th : ps, tw = tw > ps ? tw : ps;
    if (!(f->max_tiles > 1 && (double)th * (double)tw > (double)f->max_pixels * f->tile_tolerance)) return;
    int rw[128], rh[128], nr = 0;
    for (int n = f->min_tiles; n <= f->max_tiles; n++)
        for (int a = 1; a <= n; a++)
            for (int b = 1; b <= n; b++) {
                if (a * b < f->min_tiles || a * b > f->max_tiles || nr >= 128) continue;
                int found = 0;
                for (int r = 0; r < nr; r++) found |= rw[r] == a && rh[r] == b;
                if (!found) rw[nr] = a, rh[nr] = b, nr++;
            }
    for (int i = 1; i < nr; i++)
        for (int j = i; j > 0 && rw[j - 1] * rh[j - 1] > rw[j] * rh[j]; j--) {
            int t = rw[j]; rw[j] = rw[j - 1], rw[j - 1] = t;
            t = rh[j]; rh[j] = rh[j - 1], rh[j - 1] = t;
        }
    const double aspect = (double)w / h, area = (double)w * h;
    double best = DBL_MAX;
    int gw = 1, gh = 1;
    for (int r = 0; r < nr; r++) {
        const double diff = fabs(aspect - (double)rw[r] / rh[r]);
        if (diff < best) best = diff, gw = rw[r], gh = rh[r];
        else if (diff == best && area > 0.5 * (double)(T * T * rw[r] * rh[r])) gw = rw[r], gh = rh[r];
    }
    unsigned char *ref = resize_pillow(rgb, w, h, T * gw, T * gh, f->resize_mode), *one = malloc((size_t)T * T * 3);
    p->n_subs = gw * gh, p->grid_x = gw;
    p->subs = calloc((size_t)p->n_subs, sizeof(ag_picture));
    const int tt = (T / ps + f->merge - 1) / f->merge;
    for (int k = 0; k < p->n_subs; k++) {
        const int x0 = (k % gw) * T, y0 = (k / gw) * T;
        for (int y = 0; y < T; y++) memcpy(one + (size_t)y * T * 3, ref + ((size_t)(y0 + y) * T * gw + x0) * 3, (size_t)T * 3);
        normalize_pass(f, one, T, T, tt, tt, &p->subs[k]);
    }
    free(one), free(ref);
}

static void read_dsocr(const ag_vision_facts *f, const unsigned char *rgb, int w, int h, ag_picture *p) {
    const int S = f->image_size, T = f->tile_size, q = S / (f->patch_size * 4), qt = T / (f->patch_size * 4);
    unsigned char *ov;
    if (w == S && h == S) ov = resize_pillow(rgb, w, h, S, S, 0);
    else {
        const float sw = (float)S / (float)w, sh = (float)S / (float)h, sc = sw < sh ? sw : sh;
        int nw = (int)roundf((float)w * sc), nh = (int)roundf((float)h * sc);
        nw = nw < S ? nw : S, nh = nh < S ? nh : S;
        unsigned char *fit = resize_pillow(rgb, w, h, nw, nh, 0);
        ov = malloc((size_t)S * S * 3);
        for (size_t i = 0; i < (size_t)S * S; i++) memcpy(ov + i * 3, f->pad, 3);
        const int ox = (int)roundf((float)(S - nw) / 2.0f), oy = (int)roundf((float)(S - nh) / 2.0f);
        for (int y = 0; y < nh; y++) memcpy(ov + ((size_t)(y + oy) * S + ox) * 3, fit + (size_t)y * nw * 3, (size_t)nw * 3);
        free(fit);
    }
    normalize_into(f, ov, S, S, p);
    free(ov);
    p->nx = q * (q + 1) + 1, p->ny = 1;
    if (!(w > T || h > T)) return;
    int rw[128], rh[128], nr = 0;
    for (int n = f->min_tiles; n <= f->max_tiles; n++)
        for (int a = 1; a <= n; a++)
            for (int b = 1; b <= n; b++) {
                if (a * b < f->min_tiles || a * b > f->max_tiles || nr >= 128) continue;
                int found = 0;
                for (int r = 0; r < nr; r++) found |= rw[r] == a && rh[r] == b;
                if (!found) rw[nr] = a, rh[nr] = b, nr++;
            }
    for (int i = 1; i < nr; i++)
        for (int j = i; j > 0 && rw[j - 1] * rh[j - 1] > rw[j] * rh[j]; j--) {
            int t = rw[j]; rw[j] = rw[j - 1], rw[j - 1] = t;
            t = rh[j]; rh[j] = rh[j - 1], rh[j - 1] = t;
        }
    const float aspect = (float)w / (float)h, area = (float)(w * h);
    float best = FLT_MAX;
    int gw = 1, gh = 1;
    for (int r = 0; r < nr; r++) {
        const float diff = fabsf(aspect - (float)rw[r] / (float)rh[r]);
        if (diff < best) best = diff, gw = rw[r], gh = rh[r];
        else if (diff == best && area > 0.5f * (float)(T * T * rw[r] * rh[r])) gw = rw[r], gh = rh[r];
    }
    unsigned char *ref = resize_pillow(rgb, w, h, T * gw, T * gh, 0), *row = malloc((size_t)T * T * gw * 3);
    p->n_subs = gh, p->grid_x = 1;
    p->subs = calloc((size_t)gh, sizeof(ag_picture));
    for (int r = 0; r < gh; r++) {
        for (int col = 0; col < gw; col++)
            for (int py = 0; py < T; py++)
                memcpy(row + ((size_t)(col * T + py) * T) * 3, ref + ((size_t)(r * T + py) * (T * gw) + (size_t)col * T) * 3, (size_t)T * 3);
        normalize_into(f, row, T, T * gw, &p->subs[r]);
        p->subs[r].nx = (qt * gw + 1) * qt, p->subs[r].ny = 1;
    }
    free(row), free(ref);
}

int ag_picture_read(const ag_vision_facts *f, const unsigned char *bytes, size_t n, ag_picture *p, char *why, size_t why_len) {
    memset(p, 0, sizeof(*p));
    if (!n || n > (size_t)1 << 30) { say(why, why_len, "the picture is empty or too large"); return -1; }
    int w = 0, h = 0;
    unsigned char *rgb = ag_picture_rgb(bytes, n, &w, &h, why, why_len);
    if (!rgb) return -1;
    const int align = f->patch_size * f->merge;
    int tw, th;
    unsigned char *sized;
    if (f->kind == AG_VISION_LFM3VL) {
        const int fac = f->patch_size * f->merge;
        const double H = h, Wd = w;
        int hb = (int)nearbyint(H / fac) * fac, wb = (int)nearbyint(Wd / fac) * fac;
        if ((long long)hb * wb > f->max_pixels) {
            const double beta = sqrt(H * Wd / (double)f->max_pixels);
            hb = (int)floor(H / beta / fac) * fac, wb = (int)floor(Wd / beta / fac) * fac;
        } else if ((long long)hb * wb < f->min_pixels) {
            const double beta = sqrt((double)f->min_pixels / (H * Wd));
            hb = (int)ceil(H * beta / fac) * fac, wb = (int)ceil(Wd * beta / fac) * fac;
        }
        hb = hb > fac ? hb : fac, wb = wb > fac ? wb : fac;
        unsigned char *sz = resize_pillow(rgb, w, h, wb, hb, f->resize_mode);
        normalize_into(f, sz, wb, hb, p);
        free(sz), free(rgb);
        p->nx = wb / fac, p->ny = hb / fac, p->plain = 1;
        uint64_t hash = 1469598103934665603ULL;
        for (size_t i = 0; i < n; i++) hash = (hash ^ bytes[i]) * 1099511628211ULL;
        p->hash = hash;
        return 0;
    }
    if (f->kind == AG_VISION_MINICPMV || f->kind == AG_VISION_LFM2 || f->kind == AG_VISION_DEEPSEEKOCR) {
        if (f->kind == AG_VISION_LFM2) read_lfm2(f, rgb, w, h, p);
        else if (f->kind == AG_VISION_DEEPSEEKOCR) read_dsocr(f, rgb, w, h, p);
        else read_minicpmv(f, rgb, w, h, p);
        free(rgb);
        uint64_t hash = 1469598103934665603ULL;
        for (size_t i = 0; i < n; i++) hash = (hash ^ bytes[i]) * 1099511628211ULL;
        p->hash = hash;
        for (int k = 0; k < p->n_subs; k++) p->subs[k].hash = hash ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(k + 1));
        return 0;
    }
    if (f->image_size && f->n_pinpoints) {
        read_tiled(f, rgb, w, h, p);
        free(rgb);
        p->plain = 1;
        uint64_t hash = 1469598103934665603ULL;
        for (size_t i = 0; i < n; i++) hash = (hash ^ bytes[i]) * 1099511628211ULL;
        p->hash = hash;
        return 0;
    }
    if (f->image_size) {
        const int S = f->image_size;
        tw = th = S;
        if (w == S && h == S) sized = resize_pillow(rgb, w, h, S, S, f->bilinear);
        else {
            const float sw = (float)S / (float)w, sh = (float)S / (float)h, sc = sw < sh ? sw : sh;
            int nw = (int)ceilf((float)w * sc), nh = (int)ceilf((float)h * sc);
            if (nw > S) nw = S;
            if (nh > S) nh = S;
            unsigned char *fit = resize_pillow(rgb, w, h, nw, nh, f->bilinear);
            sized = malloc((size_t)S * S * 3);
            for (size_t q = 0; q < (size_t)S * S; q++) memcpy(sized + q * 3, f->pad, 3);
            const int ox = (S - nw) / 2, oy = (S - nh) / 2;
            for (int y = 0; y < nh; y++) memcpy(sized + ((size_t)(y + oy) * S + ox) * 3, fit + (size_t)y * nw * 3, (size_t)nw * 3);
            free(fit);
        }
    } else {
        smart_size(w, h, align, f->min_pixels, f->max_pixels, f->round_even, &tw, &th);
        static const unsigned char black[3] = {0, 0, 0};
        sized = f->pad_fit ? fit_into(rgb, w, h, tw, th, 0, black) : resize_pillow(rgb, w, h, tw, th, 0);
    }
    free(rgb);
    const size_t np = (size_t)tw * th;
    p->pixels = malloc(sizeof(float) * np * 3);
    for (size_t i = 0; i < np; i++)
        for (int ch = 0; ch < 3; ch++) p->pixels[(size_t)ch * np + i] = ((float)sized[i * 3 + ch] / 255.0f - f->mean[ch]) / f->std[ch];
    free(sized);
    p->width = tw, p->height = th, p->nx = tw / align, p->ny = th / align;
    p->plain = f->kind == AG_VISION_GEMMA4UV || f->kind == AG_VISION_GEMMA4V || f->kind == AG_VISION_GEMMA3 || f->kind == AG_VISION_LLAVA ||
               f->kind == AG_VISION_NEMOTRON || f->kind == AG_VISION_GEMMA3NV;
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) hash = (hash ^ bytes[i]) * 1099511628211ULL;
    p->hash = hash;
    return 0;
}

void ag_picture_free(ag_picture *p) {
    if (!p) return;
    free(p->pixels);
    p->pixels = NULL;
    for (int k = 0; k < p->n_subs; k++) ag_picture_free(&p->subs[k]);
    free(p->subs);
    p->subs = NULL, p->n_subs = 0;
}

typedef struct { float in_min, in_max, out_min, out_max; } clamp_t;

typedef struct {
    struct ggml_tensor *ln1_w, *ln1_b, *ln2_w, *ln2_b, *qkv_w, *qkv_b, *o_w, *o_b, *up_w, *up_b, *down_w, *down_b;
    struct ggml_tensor *q_w, *k_w, *v_w, *q_norm, *k_norm, *attn_post, *ffn_post, *gate_w;
    struct ggml_tensor *q_b, *k_b, *v_b;
    struct ggml_tensor *gate_b;
    struct ggml_tensor *cv_in, *cv_out, *cv_sp;
    struct ggml_tensor *rel_h, *rel_w;
    clamp_t cq, ck, cv, co, cup, cgate, cdown;
    struct ggml_tensor *ds_norm_w, *ds_norm_b, *ds_fc1_w, *ds_fc1_b, *ds_fc2_w, *ds_fc2_b;
} vlayer_t;

struct ag_vision {
    ag_vision_facts f;
    struct ag_model *m;
    struct ggml_context *meta, *wctx;
    struct gguf_context *g;
    ggml_backend_buffer_t weights;
    ggml_backend_t cpu;
    ggml_backend_sched_t sched;
    struct ggml_tensor *patch0, *patch1, *patch_b, *pos_embd, *post_w, *post_b, *mm0_w, *mm0_b, *mm2_w, *mm2_b;
    struct ggml_tensor *norm_w[3], *norm_b[3], *proj_w;
    clamp_t cproj;
    struct ggml_tensor *soft_norm;
    struct ggml_tensor *cls, *pre_w, *pre_b;
    struct ggml_tensor *rs_query, *rs_kv, *rs_lnq_w, *rs_lnq_b, *rs_lnkv_w, *rs_lnkv_b, *rs_lnpost_w, *rs_lnpost_b, *rs_proj;
    struct ggml_tensor *rs_q_w, *rs_q_b, *rs_k_w, *rs_k_b, *rs_v_w, *rs_v_b, *rs_o_w, *rs_o_b;
    struct ggml_tensor *mg_w, *mg_b, *fc_w, *pn_w, *pn_b, *mup_w, *mup_b, *mgate_w, *mgate_b, *mdown_w, *mdown_b;
    struct ggml_tensor *mm_in_w, *mm_in_b;
    struct ggml_tensor *emb_norm;
    struct ggml_tensor *sam_patch, *sam_patch_b, *sam_pos, *neck_w[4], *neck_b[4], *net2, *net3, *newline, *viewsep;
    vlayer_t *sam;
    struct mnv5_block {
        struct ggml_tensor *s0_exp, *s0_bn1, *s0_pwl, *s0_bn2, *dw_start, *dw_start_bn, *pw_exp, *pw_exp_bn, *dw_mid, *dw_mid_bn, *pw_proj,
            *pw_proj_bn, *layer_scale, *aq, *ak, *av, *ao, *ak_dw, *ak_norm, *av_dw, *av_norm, *attn_norm;
    } *mnv;
    int n_mnv, mnv_stage_end[4], n_mnv_stages;
    struct ggml_tensor *stem_w, *stem_b, *stem_bn, *msfa_exp, *msfa_exp_bn, *msfa_proj, *msfa_proj_bn, *msfa_norm;
    vlayer_t *layers;
    int flash;
};

static struct ggml_tensor *need(ag_vision *v, const char *name, int *missing) {
    struct ggml_tensor *t = ggml_get_tensor(v->wctx, name);
    if (!t) *missing = 1;
    return t;
}

static struct ggml_tensor *need2(ag_vision *v, const char *ollama, const char *lcpp, int *missing) {
    struct ggml_tensor *t = ggml_get_tensor(v->wctx, ollama);
    return t ? t : need(v, lcpp, missing);
}

static float scalar_of(ag_vision *v, const char *name, float dflt) {
    struct ggml_tensor *t = ggml_get_tensor(v->wctx, name);
    if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) < 1) return dflt;
    float x = dflt;
    ggml_backend_tensor_get(t, &x, 0, sizeof(float));
    return x;
}

static clamp_t clamp_of(ag_vision *v, const char *stem) {
    char nm[128];
    clamp_t c;
    snprintf(nm, sizeof(nm), "%s.input_max", stem), c.in_max = scalar_of(v, nm, FLT_MAX);
    snprintf(nm, sizeof(nm), "%s.input_min", stem), c.in_min = scalar_of(v, nm, -FLT_MAX);
    snprintf(nm, sizeof(nm), "%s.output_max", stem), c.out_max = scalar_of(v, nm, FLT_MAX);
    snprintf(nm, sizeof(nm), "%s.output_min", stem), c.out_min = scalar_of(v, nm, -FLT_MAX);
    return c;
}

ag_vision *ag_vision_open(const char *path, struct ag_model *m, char *why, size_t why_len) {
    if (!m || !m->card) { say(why, why_len, "the model is not placed on a card, so its picture part cannot be"); return NULL; }
    ag_vision *v = calloc(1, sizeof(*v));
    v->m = m;
    v->flash = -1;
    struct gguf_init_params gp = {true, &v->meta};
    v->g = gguf_init_from_file(path, gp);
    if (!v->g) { say(why, why_len, "%s is not a GGUF file ggml can read", path); free(v); return NULL; }
    if (read_facts(v->g, v->meta, &v->f, why, why_len) != 0) { ag_vision_close(v); return NULL; }
    if (v->f.n_out != m->hp.n_embd * (1 + v->f.n_deepstack) || v->f.n_deepstack != m->hp.n_deepstack) {
        say(why, why_len, "its picture part gives tokens %d wide with %d DeepStack layers, its model takes %d with %d: they are not one model's",
            v->f.n_out / (1 + v->f.n_deepstack), v->f.n_deepstack, m->hp.n_embd, m->hp.n_deepstack);
        ag_vision_close(v);
        return NULL;
    }
    static const char *const sound[2] = {"a.", "mm.a."}, *const tower[3] = {"v.", "mm.", "!mm.a."}, *const dsocr[3] = {"v.", "mm.", "s."};
    if ((v->f.in_model ? ag_part_load(path, v->g, v->meta, v->f.kind == AG_VISION_DEEPSEEKOCR ? dsocr : tower, 3, 1, m->card, &v->wctx, &v->weights,
                                      why, why_len)
                       : ag_part_load(path, v->g, v->meta, sound, 2, 0, m->card, &v->wctx, &v->weights, why, why_len)) != 0) {
        ag_vision_close(v);
        return NULL;
    }
    int missing = 0;
    char nm[96];
    if (v->f.kind == AG_VISION_GEMMA4UV) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch_b = need(v, "v.patch_embd.bias", &missing);
        v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->proj_w = need(v, "mm.input_projection.weight", &missing);
        for (int i = 0; i < 3; i++) {
            snprintf(nm, sizeof(nm), "v.patch_norm.%d.weight", i + 1), v->norm_w[i] = need(v, nm, &missing);
            snprintf(nm, sizeof(nm), "v.patch_norm.%d.bias", i + 1), v->norm_b[i] = need(v, nm, &missing);
        }
    } else if (v->f.kind == AG_VISION_GEMMA4V) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->proj_w = need(v, "mm.input_projection.weight", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln2_w, "ln2.weight"), T(q_w, "attn_q.weight"), T(k_w, "attn_k.weight"), T(v_w, "attn_v.weight");
            T(o_w, "attn_out.weight"), T(q_norm, "attn_q_norm.weight"), T(k_norm, "attn_k_norm.weight"), T(attn_post, "attn_post_norm.weight");
            T(ffn_post, "ffn_post_norm.weight"), T(up_w, "ffn_up.weight"), T(gate_w, "ffn_gate.weight"), T(down_w, "ffn_down.weight");
#undef T
        }
    } else if (v->f.kind == AG_VISION_LLAVA) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch_b = ggml_get_tensor(v->wctx, "v.patch_embd.bias");
        v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->cls = ggml_get_tensor(v->wctx, "v.class_embd");
        v->pre_w = ggml_get_tensor(v->wctx, "v.pre_ln.weight"), v->pre_b = ggml_get_tensor(v->wctx, "v.pre_ln.bias");
        v->post_w = ggml_get_tensor(v->wctx, "v.post_ln.weight"), v->post_b = ggml_get_tensor(v->wctx, "v.post_ln.bias");
        v->mm0_w = need(v, "mm.0.weight", &missing);
        v->mm0_b = need(v, "mm.0.bias", &missing);
        v->mm2_w = need(v, "mm.2.weight", &missing);
        v->mm2_b = need(v, "mm.2.bias", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln1_b, "ln1.bias"), T(ln2_w, "ln2.weight"), T(ln2_b, "ln2.bias");
            T(q_w, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k_w, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v_w, "attn_v.weight"), T(v_b, "attn_v.bias");
            T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias"), T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
            if (!missing && L->down_w->ne[0] == v->f.n_embd) {
                struct ggml_tensor *t = L->up_w;
                L->up_w = L->down_w, L->down_w = t;
                t = L->up_b, L->up_b = L->down_b, L->down_b = t;
            }
        }
    } else if (v->f.kind == AG_VISION_NEMOTRON) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing), v->patch_b = ggml_get_tensor(v->wctx, "v.patch_embd.bias");
        v->pos_embd = need2(v, "v.position_embd", "v.position_embd.weight", &missing), v->cls = need2(v, "v.cls_embd", "v.class_embd", &missing);
        v->emb_norm = need2(v, "mm.norm.weight", "mm.model.mlp.0.weight", &missing);
        v->mm0_w = need2(v, "mm.1.weight", "mm.model.mlp.1.weight", &missing), v->mm2_w = need2(v, "mm.2.weight", "mm.model.mlp.3.weight", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln1_b, "ln1.bias"), T(ln2_w, "ln2.weight"), T(ln2_b, "ln2.bias");
            T(q_w, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k_w, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v_w, "attn_v.weight"), T(v_b, "attn_v.bias");
            T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias"), T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
        }
    } else if (v->f.kind == AG_VISION_GEMMA3NV) {
        v->stem_w = need(v, "v.conv_stem.conv.weight", &missing), v->stem_b = ggml_get_tensor(v->wctx, "v.conv_stem.conv.bias");
        v->stem_bn = ggml_get_tensor(v->wctx, "v.conv_stem.bn.weight");
        v->msfa_exp = ggml_get_tensor(v->wctx, "v.msfa.ffn.pw_exp.conv.weight"), v->msfa_exp_bn = ggml_get_tensor(v->wctx, "v.msfa.ffn.pw_exp.bn.weight");
        v->msfa_proj = ggml_get_tensor(v->wctx, "v.msfa.ffn.pw_proj.conv.weight"), v->msfa_proj_bn = ggml_get_tensor(v->wctx, "v.msfa.ffn.pw_proj.bn.weight");
        v->msfa_norm = ggml_get_tensor(v->wctx, "v.msfa.norm.weight");
        v->proj_w = need(v, "mm.input_projection.weight", &missing), v->soft_norm = need(v, "mm.soft_emb_norm.weight", &missing);
        int cap = 0;
        for (int st = 0; st < 4; st++) {
            int found = 0;
            for (int b = 0;; b++) {
#define G(suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%d.%s", st, b, suffix), ggml_get_tensor(v->wctx, nm))
                struct mnv5_block k = {0};
                int any = 0;
                if ((k.s0_exp = G("conv_exp.weight"))) any = 1, k.s0_bn1 = G("bn1.weight"), k.s0_pwl = G("conv_pwl.weight"), k.s0_bn2 = G("bn2.weight");
                else {
                    k.dw_start = G("dw_start.conv.weight"), k.pw_exp = G("pw_exp.conv.weight");
                    if (k.dw_start || k.pw_exp) {
                        any = 1;
                        if (k.dw_start) k.dw_start_bn = G("dw_start.bn.weight");
                        if (k.pw_exp) k.pw_exp_bn = G("pw_exp.bn.weight");
                        if ((k.dw_mid = G("dw_mid.conv.weight"))) k.dw_mid_bn = G("dw_mid.bn.weight");
                        if ((k.pw_proj = G("pw_proj.conv.weight"))) k.pw_proj_bn = G("pw_proj.bn.weight");
                        k.layer_scale = G("layer_scale.gamma");
                    }
                }
                if ((k.aq = G("attn.query.proj.weight"))) {
                    any = 1;
                    k.ak = G("attn.key.proj.weight"), k.av = G("attn.value.proj.weight"), k.ao = G("attn.output.proj.weight");
                    k.ak_dw = G("attn.key.down_conv.weight"), k.ak_norm = G("attn.key.norm.weight");
                    k.av_dw = G("attn.value.down_conv.weight"), k.av_norm = G("attn.value.norm.weight"), k.attn_norm = G("norm.weight");
                    if (!k.layer_scale) k.layer_scale = G("layer_scale.gamma");
                }
#undef G
                if (!any) break;
                if (v->n_mnv == cap) v->mnv = realloc(v->mnv, sizeof(*v->mnv) * (size_t)(cap = cap ? cap * 2 : 64));
                v->mnv[v->n_mnv++] = k, found++;
            }
            if (found) v->mnv_stage_end[v->n_mnv_stages++] = v->n_mnv - 1;
        }
        if (!v->n_mnv) missing = 1;
    } else if (v->f.kind == AG_VISION_DEEPSEEKOCR) {
        v->sam_patch = need2(v, "s.patch_embd.weight", "v.sam.patch_embd.weight", &missing);
        v->sam_patch_b = need2(v, "s.patch_embd.bias", "v.sam.patch_embd.bias", &missing);
        v->sam_pos = need2(v, "s.position_embd", "v.sam.pos_embd.weight", &missing);
        for (int i = 0; i < 4; i++) {
            char a[48], b[48];
            snprintf(a, sizeof(a), "s.neck.%d.weight", i), snprintf(b, sizeof(b), "v.sam.neck.%d.weight", i), v->neck_w[i] = need2(v, a, b, &missing);
            if (i & 1) snprintf(a, sizeof(a), "s.neck.%d.bias", i), snprintf(b, sizeof(b), "v.sam.neck.%d.bias", i), v->neck_b[i] = need2(v, a, b, &missing);
        }
        v->net2 = need2(v, "s.net_2.weight", "v.sam.net_2.weight", &missing), v->net3 = need2(v, "s.net_3.weight", "v.sam.net_3.weight", &missing);
        v->newline = need2(v, "mm.image_newline", "v.image_newline", &missing), v->viewsep = need2(v, "mm.view_seperator", "v.view_seperator", &missing);
        v->mm0_w = need2(v, "mm.layers.weight", "mm.model.fc.weight", &missing), v->mm0_b = need2(v, "mm.layers.bias", "mm.model.fc.bias", &missing);
        v->cls = need(v, "v.class_embd", &missing), v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->pre_w = need2(v, "v.pre_layrnorm.weight", "v.pre_ln.weight", &missing), v->pre_b = need2(v, "v.pre_layrnorm.bias", "v.pre_ln.bias", &missing);
        v->sam = calloc((size_t)v->f.sam_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.sam_layer && !missing; il++) {
            vlayer_t *L = &v->sam[il];
            char a[64], b[64];
#define S2(field, o, l) (snprintf(a, sizeof(a), "s.blk.%d.%s", il, o), snprintf(b, sizeof(b), "v.sam.blk.%d.%s", il, l), L->field = need2(v, a, b, &missing))
            S2(ln1_w, "norm1.weight", "pre_ln.weight"), S2(ln1_b, "norm1.bias", "pre_ln.bias"), S2(ln2_w, "norm2.weight", "post_ln.weight");
            S2(ln2_b, "norm2.bias", "post_ln.bias"), S2(qkv_w, "attn.qkv.weight", "attn.qkv.weight"), S2(qkv_b, "attn.qkv.bias", "attn.qkv.bias");
            S2(o_w, "attn.proj.weight", "attn.out.weight"), S2(o_b, "attn.proj.bias", "attn.out.bias"), S2(rel_h, "attn.rel_pos_h", "attn.pos_h.weight");
            S2(rel_w, "attn.rel_pos_w", "attn.pos_w.weight"), S2(up_w, "mlp.lin1.weight", "mlp.lin1.weight"), S2(up_b, "mlp.lin1.bias", "mlp.lin1.bias");
            S2(down_w, "mlp.lin2.weight", "mlp.lin2.weight"), S2(down_b, "mlp.lin2.bias", "mlp.lin2.bias");
#undef S2
        }
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
            char a[64], b[64];
#define V2(field, o, l) (snprintf(a, sizeof(a), "v.blk.%d.%s", il, o), snprintf(b, sizeof(b), "v.blk.%d.%s", il, l), L->field = need2(v, a, b, &missing))
            V2(ln1_w, "layer_norm1.weight", "ln1.weight"), V2(ln1_b, "layer_norm1.bias", "ln1.bias"), V2(ln2_w, "layer_norm2.weight", "ln2.weight");
            V2(ln2_b, "layer_norm2.bias", "ln2.bias"), V2(qkv_w, "self_attn.qkv_proj.weight", "attn_qkv.weight"), V2(qkv_b, "self_attn.qkv_proj.bias", "attn_qkv.bias");
            V2(o_w, "self_attn.out_proj.weight", "attn_out.weight"), V2(o_b, "self_attn.out_proj.bias", "attn_out.bias");
            V2(up_w, "mlp.fc1.weight", "ffn_up.weight"), V2(up_b, "mlp.fc1.bias", "ffn_up.bias"), V2(down_w, "mlp.fc2.weight", "ffn_down.weight");
            V2(down_b, "mlp.fc2.bias", "ffn_down.bias");
#undef V2
        }
    } else if (v->f.kind == AG_VISION_LFM3VL) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch1 = ggml_get_tensor(v->wctx, "v.patch_embd.weight.1");
        v->emb_norm = need(v, "v.embedding_norm.weight", &missing);
        v->mm_in_w = need(v, "mm.input_norm.weight", &missing), v->mm_in_b = need(v, "mm.input_norm.bias", &missing);
        v->mm0_w = need(v, "mm.0.weight", &missing), v->mm0_b = need(v, "mm.0.bias", &missing);
        v->mm2_w = need(v, "mm.2.weight", &missing), v->mm2_b = need(v, "mm.2.bias", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
#define O(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = ggml_get_tensor(v->wctx, nm))
            T(ln1_w, "ln1.weight"), T(ln2_w, "ln2.weight"), T(up_w, "ffn_up.weight"), T(gate_w, "ffn_gate.weight"), T(down_w, "ffn_down.weight");
            O(cv_in, "conv2d_in_proj.weight");
            if (L->cv_in) { T(cv_out, "conv2d_out_proj.weight"); O(cv_sp, "conv2d_spatial.weight"); }
            else {
                T(q_w, "attn_q.weight"), T(k_w, "attn_k.weight"), T(v_w, "attn_v.weight"), T(o_w, "attn_out.weight");
                O(q_norm, "attn_q_norm.weight"), O(k_norm, "attn_k_norm.weight"), O(o_b, "attn_out.bias");
            }
#undef O
#undef T
        }
    } else if (v->f.kind == AG_VISION_LFM2) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch_b = need(v, "v.patch_embd.bias", &missing);
        v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->post_w = ggml_get_tensor(v->wctx, "v.post_ln.weight"), v->post_b = ggml_get_tensor(v->wctx, "v.post_ln.bias");
        v->mm_in_w = ggml_get_tensor(v->wctx, "mm.input_norm.weight"), v->mm_in_b = ggml_get_tensor(v->wctx, "mm.input_norm.bias");
        v->mm0_w = need(v, "mm.1.weight", &missing), v->mm0_b = need(v, "mm.1.bias", &missing);
        v->mm2_w = need(v, "mm.2.weight", &missing), v->mm2_b = need(v, "mm.2.bias", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln1_b, "ln1.bias"), T(ln2_w, "ln2.weight"), T(ln2_b, "ln2.bias");
            T(q_w, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k_w, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v_w, "attn_v.weight"), T(v_b, "attn_v.bias");
            T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias"), T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
        }
    } else if (v->f.kind == AG_VISION_GLM4V) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch1 = need(v, "v.patch_embd.weight.1", &missing);
        v->patch_b = need(v, "v.patch_embd.bias", &missing);
        v->post_w = need(v, "v.post_ln.weight", &missing);
        v->mg_w = need(v, "mm.patch_merger.weight", &missing), v->mg_b = need(v, "mm.patch_merger.bias", &missing);
        v->fc_w = need(v, "mm.model.fc.weight", &missing);
        v->pn_w = need(v, "mm.post_norm.weight", &missing), v->pn_b = need(v, "mm.post_norm.bias", &missing);
        v->mup_w = need(v, "mm.up.weight", &missing), v->mgate_w = need(v, "mm.gate.weight", &missing), v->mdown_w = need(v, "mm.down.weight", &missing);
        v->mup_b = ggml_get_tensor(v->wctx, "mm.up.bias"), v->mgate_b = ggml_get_tensor(v->wctx, "mm.gate.bias");
        v->mdown_b = ggml_get_tensor(v->wctx, "mm.down.bias");
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln2_w, "ln2.weight"), T(qkv_w, "attn_qkv.weight"), T(qkv_b, "attn_qkv.bias");
            T(q_norm, "attn_q_norm.weight"), T(k_norm, "attn_k_norm.weight"), T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias");
            T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias"), T(gate_w, "ffn_gate.weight"), T(gate_b, "ffn_gate.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
        }
    } else if (v->f.kind == AG_VISION_MINICPMV) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch_b = need(v, "v.patch_embd.bias", &missing);
        v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->post_w = ggml_get_tensor(v->wctx, "v.post_ln.weight"), v->post_b = ggml_get_tensor(v->wctx, "v.post_ln.bias");
        v->rs_query = need(v, "resampler.query", &missing), v->rs_kv = need(v, "resampler.kv.weight", &missing);
        v->rs_proj = need(v, "resampler.proj.weight", &missing);
        v->rs_lnq_w = need(v, "resampler.ln_q.weight", &missing), v->rs_lnq_b = need(v, "resampler.ln_q.bias", &missing);
        v->rs_lnkv_w = need(v, "resampler.ln_kv.weight", &missing), v->rs_lnkv_b = need(v, "resampler.ln_kv.bias", &missing);
        v->rs_lnpost_w = need(v, "resampler.ln_post.weight", &missing), v->rs_lnpost_b = need(v, "resampler.ln_post.bias", &missing);
        v->rs_q_w = need(v, "resampler.attn.q.weight", &missing), v->rs_q_b = need(v, "resampler.attn.q.bias", &missing);
        v->rs_k_w = need(v, "resampler.attn.k.weight", &missing), v->rs_k_b = need(v, "resampler.attn.k.bias", &missing);
        v->rs_v_w = need(v, "resampler.attn.v.weight", &missing), v->rs_v_b = need(v, "resampler.attn.v.bias", &missing);
        v->rs_o_w = need(v, "resampler.attn.out.weight", &missing), v->rs_o_b = need(v, "resampler.attn.out.bias", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln1_b, "ln1.bias"), T(ln2_w, "ln2.weight"), T(ln2_b, "ln2.bias");
            T(q_w, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k_w, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v_w, "attn_v.weight"), T(v_b, "attn_v.bias");
            T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias"), T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
            if (!missing && L->down_w->ne[0] == v->f.n_embd) {
                struct ggml_tensor *t = L->up_w;
                L->up_w = L->down_w, L->down_w = t;
                t = L->up_b, L->up_b = L->down_b, L->down_b = t;
            }
        }
    } else if (v->f.kind == AG_VISION_QWEN25VL) {
        v->patch0 = need2(v, "v.patch_embd_0.weight", "v.patch_embd.weight", &missing);
        v->patch1 = need2(v, "v.patch_embd_1.weight", "v.patch_embd.weight.1", &missing);
        v->post_w = need2(v, "v.merger.ln_q.weight", "v.post_ln.weight", &missing);
        v->mm0_w = need2(v, "v.merger.mlp.0.weight", "mm.0.weight", &missing);
        v->mm0_b = need2(v, "v.merger.mlp.0.bias", "mm.0.bias", &missing);
        v->mm2_w = need2(v, "v.merger.mlp.2.weight", "mm.2.weight", &missing);
        v->mm2_b = need2(v, "v.merger.mlp.2.bias", "mm.2.bias", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
#define O(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = ggml_get_tensor(v->wctx, nm))
            T(ln1_w, "ln1.weight"), T(ln2_w, "ln2.weight"), T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias");
            T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias"), T(gate_w, "ffn_gate.weight"), T(gate_b, "ffn_gate.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
            O(qkv_w, "attn_qkv.weight"), O(qkv_b, "attn_qkv.bias");
            if (!L->qkv_w) T(q_w, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k_w, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v_w, "attn_v.weight"), T(v_b, "attn_v.bias");
            else if (!L->qkv_b) missing = 1;
#undef O
#undef T
        }
    } else if (v->f.kind == AG_VISION_GEMMA3) {
        v->patch0 = need(v, "v.patch_embd.weight", &missing);
        v->patch_b = need(v, "v.patch_embd.bias", &missing);
        v->pos_embd = need(v, "v.position_embd.weight", &missing);
        v->post_w = need(v, "v.post_ln.weight", &missing);
        v->post_b = need(v, "v.post_ln.bias", &missing);
        v->proj_w = need(v, "mm.input_projection.weight", &missing);
        v->soft_norm = need(v, "mm.soft_emb_norm.weight", &missing);
        v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
        for (int il = 0; il < v->f.n_layer && !missing; il++) {
            vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
            T(ln1_w, "ln1.weight"), T(ln1_b, "ln1.bias"), T(ln2_w, "ln2.weight"), T(ln2_b, "ln2.bias");
            T(q_w, "attn_q.weight"), T(q_b, "attn_q.bias"), T(k_w, "attn_k.weight"), T(k_b, "attn_k.bias"), T(v_w, "attn_v.weight"), T(v_b, "attn_v.bias");
            T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias"), T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias");
            T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
            if (!missing && L->down_w->ne[0] == v->f.n_embd) {
                struct ggml_tensor *t = L->up_w;
                L->up_w = L->down_w, L->down_w = t;
                t = L->up_b, L->up_b = L->down_b, L->down_b = t;
            }
        }
    } else {
    v->patch0 = need(v, "v.patch_embd.weight", &missing);
    v->patch1 = need(v, "v.patch_embd.weight.1", &missing);
    v->patch_b = need(v, "v.patch_embd.bias", &missing);
    v->pos_embd = need(v, "v.position_embd.weight", &missing);
    v->post_w = need(v, "v.post_ln.weight", &missing);
    v->post_b = need(v, "v.post_ln.bias", &missing);
    v->mm0_w = need(v, "mm.0.weight", &missing);
    v->mm0_b = need(v, "mm.0.bias", &missing);
    v->mm2_w = need(v, "mm.2.weight", &missing);
    v->mm2_b = need(v, "mm.2.bias", &missing);
    v->layers = calloc((size_t)v->f.n_layer, sizeof(vlayer_t));
    for (int il = 0; il < v->f.n_layer && !missing; il++) {
        vlayer_t *L = &v->layers[il];
#define T(field, suffix) (snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, suffix), L->field = need(v, nm, &missing))
        T(ln1_w, "ln1.weight"), T(ln1_b, "ln1.bias"), T(ln2_w, "ln2.weight"), T(ln2_b, "ln2.bias");
        T(qkv_w, "attn_qkv.weight"), T(qkv_b, "attn_qkv.bias"), T(o_w, "attn_out.weight"), T(o_b, "attn_out.bias");
        T(up_w, "ffn_up.weight"), T(up_b, "ffn_up.bias"), T(down_w, "ffn_down.weight"), T(down_b, "ffn_down.bias");
#undef T
#define D(field, suffix) (snprintf(nm, sizeof(nm), "v.deepstack.%d.%s", il, suffix), L->field = ggml_get_tensor(v->wctx, nm))
        D(ds_norm_w, "norm.weight"), D(ds_norm_b, "norm.bias"), D(ds_fc1_w, "fc1.weight"), D(ds_fc1_b, "fc1.bias");
        D(ds_fc2_w, "fc2.weight"), D(ds_fc2_b, "fc2.bias");
#undef D
        if (L->ds_fc1_w && !(L->ds_norm_w && L->ds_norm_b && L->ds_fc1_b && L->ds_fc2_w && L->ds_fc2_b)) missing = 1;
    }
    }
    if (missing) { say(why, why_len, "its picture part lacks a tensor its kind needs"); ag_vision_close(v); return NULL; }
    if (v->f.kind == AG_VISION_GEMMA4V) {
        v->cproj = clamp_of(v, "mm.input_projection");
        for (int il = 0; il < v->f.n_layer; il++) {
            vlayer_t *L = &v->layers[il];
            static const char *const names[7] = {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_gate", "ffn_down"};
            clamp_t *cs[7] = {&L->cq, &L->ck, &L->cv, &L->co, &L->cup, &L->cgate, &L->cdown};
            for (int k = 0; k < 7; k++) {
                snprintf(nm, sizeof(nm), "v.blk.%d.%s", il, names[k]);
                *cs[k] = clamp_of(v, nm);
            }
        }
    }
    v->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_t backends[2] = {m->card, v->cpu};
    ggml_backend_buffer_type_t bufts[2] = {ggml_backend_get_default_buffer_type(m->card), ggml_backend_cpu_buffer_type()};
    v->sched = ggml_backend_sched_new(backends, bufts, v->cpu ? 2 : 1, VISION_GRAPH_NODES, false, true);
    return v;
}

void ag_vision_close(ag_vision *v) {
    if (!v) return;
    if (v->sched) ggml_backend_sched_free(v->sched);
    if (v->cpu) ggml_backend_free(v->cpu);
    if (v->weights) ggml_backend_buffer_free(v->weights);
    if (v->wctx) ggml_free(v->wctx);
    if (v->g) gguf_free(v->g);
    if (v->meta) ggml_free(v->meta);
    free(v->layers);
    free(v->sam);
    free(v->mnv);
    free(v);
}

const ag_vision_facts *ag_vision_facts_get(const ag_vision *v) { return &v->f; }
size_t ag_vision_card_bytes(const ag_vision *v) { return v->weights ? ggml_backend_buffer_get_size(v->weights) : 0; }

static struct ggml_tensor *layer_norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, struct ggml_tensor *b, float eps) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b);
}

static struct ggml_tensor *merge_order(struct ggml_context *c, struct ggml_tensor *x, int E, int px, int py) {
    x = ggml_cont_4d(c, x, E * 2, px / 2, py, 1);
    x = ggml_reshape_4d(c, x, E * 2, px / 2, 2, py / 2);
    x = ggml_permute(c, x, 0, 2, 1, 3);
    return ggml_cont_3d(c, x, E, px * py, 1);
}

static struct ggml_tensor *build(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                 struct ggml_tensor **raw_out, struct ggml_tensor **pos_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, dh = E / nh;
    const float scale = 1.0f / sqrtf((float)dh);
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw");
    ggml_set_input(raw);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)np * 4);
    ggml_set_name(pos, "positions");
    ggml_set_input(pos);
    *raw_out = raw, *pos_out = pos, *fa_node = NULL;
    struct ggml_tensor *x = ggml_add(c, ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1), ggml_conv_2d(c, v->patch1, raw, ps, ps, 0, 0, 1, 1));
    x = ggml_permute(c, x, 1, 2, 0, 3);
    x = merge_order(c, x, E, px, py);
    x = ggml_add(c, x, v->patch_b);
    struct ggml_tensor *pe = v->pos_embd;
    const int side = f->n_pos_grid;
    if (!(py == side && px == side)) {
        pe = ggml_reshape_3d(c, pe, E, side, side);
        pe = ggml_permute(c, pe, 2, 0, 1, 3);
        pe = ggml_interpolate(c, pe, px, py, E, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        pe = ggml_permute(c, pe, 1, 2, 0, 3);
        pe = ggml_cont_2d(c, pe, E, px * py);
    }
    x = ggml_add(c, x, merge_order(c, pe, E, px, py));
    int sections[4] = {dh / 4, dh / 4, dh / 4, dh / 4};
    struct ggml_tensor *deepstack = NULL;
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, f->eps);
        cur = ggml_add(c, ggml_mul_mat(c, L->qkv_w, cur), L->qkv_b);
        struct ggml_tensor *q = ggml_view_3d(c, cur, dh, nh, np, ggml_row_size(cur->type, dh), cur->nb[1], 0);
        struct ggml_tensor *k = ggml_view_3d(c, cur, dh, nh, np, ggml_row_size(cur->type, dh), cur->nb[1], ggml_row_size(cur->type, E));
        struct ggml_tensor *vv = ggml_view_3d(c, cur, dh, nh, np, ggml_row_size(cur->type, dh), cur->nb[1], ggml_row_size(cur->type, 2 * E));
        q = ggml_rope_multi(c, q, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        k = ggml_rope_multi(c, k, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, vv);
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
        if (flash) {
            struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), NULL, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            if (!*fa_node) *fa_node = att;
            att = ggml_reshape_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), NULL, scale, 0.0f);
            att = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
            att = ggml_cont_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        }
        att = ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b);
        x = ggml_add(c, att, x);
        cur = layer_norm(c, x, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b));
        cur = ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b);
        x = ggml_add(c, x, cur);
        if (L->ds_fc1_w) {
            struct ggml_tensor *feat = ggml_reshape_3d(c, x, E * 4, np / 4, 1);
            feat = layer_norm(c, feat, L->ds_norm_w, L->ds_norm_b, f->eps);
            feat = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, L->ds_fc1_w, feat), L->ds_fc1_b));
            feat = ggml_add(c, ggml_mul_mat(c, L->ds_fc2_w, feat), L->ds_fc2_b);
            deepstack = deepstack ? ggml_concat(c, deepstack, feat, 0) : feat;
        }
    }
    x = layer_norm(c, x, v->post_w, v->post_b, f->eps);
    x = ggml_reshape_3d(c, x, E * 4, np / 4, 1);
    x = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, v->mm0_w, x), v->mm0_b));
    x = ggml_add(c, ggml_mul_mat(c, v->mm2_w, x), v->mm2_b);
    if (deepstack) x = ggml_concat(c, x, deepstack, 0);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static struct ggml_tensor *build_gemma4uv(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, struct ggml_tensor **raw_out,
                                          struct ggml_tensor **px_out, struct ggml_tensor **py_out) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, np = (W / ps) * (H / ps), E = f->n_embd;
    const float eps = 1e-5f;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw");
    ggml_set_input(raw);
    struct ggml_tensor *kernel = ggml_new_tensor_3d(c, GGML_TYPE_F32, ps, ps, 3);
    struct ggml_tensor *x = ggml_im2col(c, kernel, raw, ps, ps, 0, 0, 1, 1, true, GGML_TYPE_F32);
    x = ggml_reshape_2d(c, x, x->ne[0], x->ne[1] * x->ne[2] * x->ne[3]);
    x = layer_norm(c, x, v->norm_w[0], v->norm_b[0], eps);
    x = ggml_add(c, ggml_mul_mat(c, v->patch0, x), v->patch_b);
    x = layer_norm(c, x, v->norm_w[1], v->norm_b[1], eps);
    struct ggml_tensor *pos_x = ggml_new_tensor_1d(c, GGML_TYPE_I32, np), *pos_y = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    ggml_set_name(pos_x, "pos_x"), ggml_set_input(pos_x);
    ggml_set_name(pos_y, "pos_y"), ggml_set_input(pos_y);
    const int64_t rows = v->pos_embd->ne[1];
    const size_t nb1 = ggml_row_size(v->pos_embd->type, E);
    struct ggml_tensor *tx = ggml_view_2d(c, v->pos_embd, E, rows, nb1, 0), *ty = ggml_view_2d(c, v->pos_embd, E, rows, nb1, rows * nb1);
    x = ggml_add(c, x, ggml_get_rows(c, tx, pos_x));
    x = ggml_add(c, x, ggml_get_rows(c, ty, pos_y));
    x = layer_norm(c, x, v->norm_w[2], v->norm_b[2], eps);
    x = ggml_mul_mat(c, v->proj_w, ggml_rms_norm(c, x, f->eps));
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    *raw_out = raw, *px_out = pos_x, *py_out = pos_y;
    return x;
}

static struct ggml_tensor *clamped_mm(struct ggml_context *c, struct ggml_tensor *w, const clamp_t *cl, struct ggml_tensor *x) {
    x = ggml_clamp(c, x, cl->in_min, cl->in_max);
    x = ggml_mul_mat(c, w, x);
    return ggml_clamp(c, x, cl->out_min, cl->out_max);
}

static struct ggml_tensor *rope_2d_neox(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *pos_x, struct ggml_tensor *pos_y) {
    const int n_dim = (int)x->ne[0];
    x = ggml_rope_ext(c, x, pos_x, NULL, n_dim / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    x = ggml_rope_ext(c, x, pos_y, NULL, n_dim / 2, GGML_ROPE_TYPE_NEOX, 0, 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_rope_set_offset(x, n_dim / 2);
}

static struct ggml_tensor *build_gemma4v(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                         struct ggml_tensor **raw_out, struct ggml_tensor **px_out, struct ggml_tensor **py_out,
                                         struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, npx = W / ps, npy = H / ps, np = npx * npy, E = f->n_embd, nh = f->n_head, dh = E / nh, k = f->merge;
    const float eps = f->eps;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw");
    ggml_set_input(raw);
    struct ggml_tensor *x = ggml_scale_bias(c, raw, 2.0f, -1.0f);
    x = ggml_conv_2d(c, v->patch0, x, ps, ps, 0, 0, 1, 1);
    x = ggml_reshape_3d(c, x, np, E, 1);
    x = ggml_cont(c, ggml_transpose(c, x));
    struct ggml_tensor *pos_x = ggml_new_tensor_1d(c, GGML_TYPE_I32, np), *pos_y = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    ggml_set_name(pos_x, "pos_x"), ggml_set_input(pos_x);
    ggml_set_name(pos_y, "pos_y"), ggml_set_input(pos_y);
    const int64_t rows = v->pos_embd->ne[1];
    const size_t nb1 = ggml_row_size(v->pos_embd->type, E);
    struct ggml_tensor *tx = ggml_view_2d(c, v->pos_embd, E, rows, nb1, 0), *ty = ggml_view_2d(c, v->pos_embd, E, rows, nb1, rows * nb1);
    x = ggml_add(c, x, ggml_get_rows(c, tx, pos_x));
    x = ggml_add(c, x, ggml_get_rows(c, ty, pos_y));
    x = ggml_reshape_2d(c, x, E, np);
    *fa_node = NULL;
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = ggml_mul(c, ggml_rms_norm(c, x, eps), L->ln1_w);
        struct ggml_tensor *q = clamped_mm(c, L->q_w, &L->cq, cur), *kk = clamped_mm(c, L->k_w, &L->ck, cur), *vv = clamped_mm(c, L->v_w, &L->cv, cur);
        q = ggml_reshape_4d(c, q, dh, nh, np, 1);
        kk = ggml_reshape_4d(c, kk, dh, nh, np, 1);
        vv = ggml_reshape_4d(c, vv, dh, nh, np, 1);
        q = ggml_mul(c, ggml_rms_norm(c, q, eps), L->q_norm);
        kk = ggml_mul(c, ggml_rms_norm(c, kk, eps), L->k_norm);
        q = rope_2d_neox(c, q, pos_x, pos_y);
        kk = rope_2d_neox(c, kk, pos_x, pos_y);
        vv = ggml_rms_norm(c, vv, eps);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, kk);
        ggml_build_forward_expand(gf, vv);
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, kk, 0, 2, 1, 3), *att;
        if (flash) {
            struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), NULL, 1.0f, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            if (!*fa_node) *fa_node = att;
            att = ggml_reshape_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), NULL, 1.0f, 0.0f);
            att = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
            att = ggml_cont_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        }
        att = clamped_mm(c, L->o_w, &L->co, att);
        att = ggml_mul(c, ggml_rms_norm(c, att, eps), L->attn_post);
        x = ggml_add(c, att, x);
        cur = ggml_mul(c, ggml_rms_norm(c, x, eps), L->ln2_w);
        struct ggml_tensor *up = clamped_mm(c, L->up_w, &L->cup, cur), *gate = clamped_mm(c, L->gate_w, &L->cgate, cur);
        cur = clamped_mm(c, L->down_w, &L->cdown, ggml_geglu_split(c, gate, up));
        cur = ggml_mul(c, ggml_rms_norm(c, cur, eps), L->ffn_post);
        x = ggml_add(c, x, cur);
    }
    struct ggml_tensor *cur = ggml_cont_4d(c, ggml_transpose(c, x), npx, npy, E, 1);
    cur = ggml_pool_2d(c, cur, GGML_OP_POOL_AVG, k, k, k, k, 0, 0);
    cur = ggml_reshape_3d(c, cur, (npx / k) * (npy / k), E, 1);
    cur = ggml_cont(c, ggml_transpose(c, cur));
    cur = ggml_scale(c, cur, sqrtf((float)E));
    cur = clamped_mm(c, v->proj_w, &v->cproj, ggml_rms_norm(c, cur, eps));
    ggml_set_name(cur, "picture_embd");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    *raw_out = raw, *px_out = pos_x, *py_out = pos_y;
    return cur;
}

static bool vision_trace(struct ggml_tensor *t, bool ask, void *ud);

static int encode_gemma4v(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, align = ps * f->merge, npx = p->width / ps, np = npx * (p->height / ps);
    if (p->width % align || p->height % align || !p->pixels || npx > f->n_pos_grid || p->height / ps > f->n_pos_grid) {
        say(why, why_len, "the picture is not sized for its picture part");
        return -1;
    }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *pos_x = NULL, *pos_y = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_gemma4v(v, c, gf, p->width, p->height, flash, &raw, &pos_x, &pos_y, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *px = malloc(sizeof(int32_t) * (size_t)np * 2), *py = px + np;
    for (int i = 0; i < np; i++) px[i] = i % npx, py[i] = i / npx;
    ggml_backend_tensor_set(pos_x, px, 0, sizeof(int32_t) * (size_t)np);
    ggml_backend_tensor_set(pos_y, py, 0, sizeof(int32_t) * (size_t)np);
    free(px);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(np / (f->merge * f->merge)));
    ggml_free(c);
    return 0;
}

static bool vision_trace(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    const size_t n = (size_t)ggml_nelements(t), row = (size_t)t->ne[0];
    float *b = malloc(n * sizeof(float));
    ggml_backend_tensor_get(t, b, 0, n * sizeof(float));
    double s0 = 0, s6 = 0, all = 0;
    for (size_t i = 0; i < n; i++) all += b[i];
    for (size_t i = 0; i < row && i < n; i++) s0 += b[i];
    for (size_t i = 6 * row; i < 7 * row && i < n; i++) s6 += b[i];
    fprintf(stderr, "vtrace %-10s %-28s [%lld,%lld] sum %.6f tok0 %.9g tok6 %.9g on %s\n", ggml_op_name(t->op), t->name, (long long)t->ne[0], (long long)t->ne[1], all, s0, s6,
            t->buffer ? ggml_backend_buffer_name(t->buffer) : "?");
    free(b);
    return true;
}

static int encode_gemma4uv(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, nx = p->width / ps, np = nx * (p->height / ps);
    if (p->width % ps || p->height % ps || !p->pixels || nx > f->n_pos_grid || p->height / ps > f->n_pos_grid) {
        say(why, why_len, "the picture is not sized for its picture part");
        return -1;
    }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
    struct ggml_tensor *raw = NULL, *pos_x = NULL, *pos_y = NULL;
    struct ggml_tensor *emb = build_gemma4uv(v, c, gf, p->width, p->height, &raw, &pos_x, &pos_y);
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *px = malloc(sizeof(int32_t) * (size_t)np * 2), *py = px + np;
    for (int i = 0; i < np; i++) px[i] = i % nx, py[i] = i / nx;
    ggml_backend_tensor_set(pos_x, px, 0, sizeof(int32_t) * (size_t)np);
    ggml_backend_tensor_set(pos_y, py, 0, sizeof(int32_t) * (size_t)np);
    free(px);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)np);
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *build_gemma3(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                        struct ggml_tensor **raw_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, dh = E / nh;
    const float scale = 1.0f / sqrtf((float)dh);
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw");
    ggml_set_input(raw);
    *raw_out = raw, *fa_node = NULL;
    struct ggml_tensor *x = ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1);
    x = ggml_cont(c, ggml_transpose(c, ggml_reshape_3d(c, x, np, E, 1)));
    x = ggml_add(c, x, v->patch_b);
    x = ggml_add(c, x, v->pos_embd);
    x = ggml_reshape_2d(c, x, E, np);
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, f->eps);
        struct ggml_tensor *q = ggml_add(c, ggml_mul_mat(c, L->q_w, cur), L->q_b);
        struct ggml_tensor *k = ggml_add(c, ggml_mul_mat(c, L->k_w, cur), L->k_b);
        struct ggml_tensor *vv = ggml_add(c, ggml_mul_mat(c, L->v_w, cur), L->v_b);
        q = ggml_reshape_4d(c, q, dh, nh, np, 1), k = ggml_reshape_4d(c, k, dh, nh, np, 1), vv = ggml_reshape_4d(c, vv, dh, nh, np, 1);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, vv);
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
        if (flash) {
            struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), NULL, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            if (!*fa_node) *fa_node = att;
            att = ggml_reshape_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), NULL, scale, 0.0f);
            att = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
            att = ggml_cont_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        }
        att = ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b);
        x = ggml_add(c, att, x);
        cur = layer_norm(c, x, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b));
        cur = ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b);
        x = ggml_add(c, x, cur);
    }
    x = layer_norm(c, x, v->post_w, v->post_b, f->eps);
    const int k = f->merge;
    x = ggml_cont_4d(c, ggml_transpose(c, x), px, py, E, 1);
    x = ggml_pool_2d(c, x, GGML_OP_POOL_AVG, k, k, k, k, 0, 0);
    x = ggml_reshape_3d(c, x, x->ne[0] * x->ne[1], E, 1);
    x = ggml_cont(c, ggml_transpose(c, x));
    x = ggml_mul(c, ggml_rms_norm(c, x, f->eps), v->soft_norm);
    x = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, v->proj_w)), x);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static int is_feature_layer(const ag_vision_facts *f, int il) {
    for (int q = 0; q < f->n_feature_layers; q++)
        if (f->feature_layers[q] == il) return 1;
    return 0;
}

static struct ggml_tensor *build_llava(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                       struct ggml_tensor **raw_out, struct ggml_tensor **pos_out, struct ggml_tensor **rows_out,
                                       struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, np = (W / ps) * (H / ps), n_pos = np + (v->cls ? 1 : 0), E = f->n_embd, nh = f->n_head, dh = E / nh;
    const float scale = 1.0f / sqrtf((float)dh);
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw");
    ggml_set_input(raw);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pos), *rows = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    ggml_set_name(pos, "positions"), ggml_set_input(pos);
    ggml_set_name(rows, "patches"), ggml_set_input(rows);
    *raw_out = raw, *pos_out = pos, *rows_out = rows, *fa_node = NULL;
    struct ggml_tensor *x = ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1);
    x = ggml_cont(c, ggml_transpose(c, ggml_reshape_3d(c, x, np, E, 1)));
    if (v->patch_b) x = ggml_add(c, x, v->patch_b);
    if (v->cls) x = ggml_set_name(ggml_concat(c, x, v->cls, 1), "concat_cls");
    x = ggml_add(c, x, ggml_get_rows(c, v->pos_embd, pos));
    if (v->pre_w) x = ggml_set_name(layer_norm(c, x, v->pre_w, v->pre_b, f->eps), "pre_ln");
    int deepest = f->n_layer - 1;
    if (f->n_feature_layers) {
        deepest = -1;
        for (int i = 0; i < f->n_feature_layers; i++) deepest = f->feature_layers[i] > deepest ? f->feature_layers[i] : deepest;
    }
    struct ggml_tensor *stack[8];
    int n_stack = 0;
    for (int il = 0; il < deepest; il++) {
        const vlayer_t *L = &v->layers[il];
        if (is_feature_layer(f, il)) stack[n_stack++] = x;
        struct ggml_tensor *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, f->eps);
        struct ggml_tensor *q = ggml_add(c, ggml_mul_mat(c, L->q_w, cur), L->q_b);
        struct ggml_tensor *k = ggml_add(c, ggml_mul_mat(c, L->k_w, cur), L->k_b);
        struct ggml_tensor *vv = ggml_add(c, ggml_mul_mat(c, L->v_w, cur), L->v_b);
        q = ggml_reshape_3d(c, q, dh, nh, n_pos), k = ggml_reshape_3d(c, k, dh, nh, n_pos), vv = ggml_reshape_3d(c, vv, dh, nh, n_pos);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, vv);
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
        if (flash) {
            struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), NULL, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            if (!*fa_node) *fa_node = att;
            att = ggml_reshape_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), NULL, scale, 0.0f);
            att = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
            att = ggml_cont_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        }
        att = ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b);
        x = ggml_add(c, att, x);
        cur = layer_norm(c, x, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b);
        cur = f->quick_gelu ? ggml_gelu_quick(c, cur) : ggml_gelu(c, cur);
        cur = ggml_format_name(ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b), "ffn_out-%d", il);
        x = ggml_format_name(ggml_add(c, x, cur), "layer_out-%d", il);
    }
    if (v->post_w) x = layer_norm(c, x, v->post_w, v->post_b, f->eps);
    if (is_feature_layer(f, deepest)) stack[n_stack++] = x;
    if (n_stack) {
        x = stack[0];
        for (int i = 1; i < n_stack; i++) x = ggml_concat(c, x, stack[i], 0);
        ggml_set_name(x, "feature_stack");
    }
    x = ggml_set_name(ggml_get_rows(c, ggml_reshape_2d(c, x, x->ne[0], x->ne[1]), rows), "proj_rows");
    x = ggml_set_name(ggml_mul_mat(c, v->mm0_w, x), "mm0");
    x = ggml_set_name(ggml_add(c, x, v->mm0_b), "mm0_b");
    x = ggml_set_name(ggml_gelu(c, x), "mm_gelu");
    x = ggml_set_name(ggml_mul_mat(c, v->mm2_w, x), "mm2");
    x = ggml_add(c, x, v->mm2_b);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static struct ggml_tensor *build_qwen25vl(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                          struct ggml_tensor **raw_out, struct ggml_tensor **pos_out, struct ggml_tensor **mask_out,
                                          struct ggml_tensor **widx_out, struct ggml_tensor **iwidx_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, dh = E / nh;
    const int windows = f->wa_pattern > 0;
    const float scale = 1.0f / sqrtf((float)dh);
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw");
    ggml_set_input(raw);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)np * 4);
    ggml_set_name(pos, "positions");
    ggml_set_input(pos);
    *raw_out = raw, *pos_out = pos, *mask_out = *widx_out = *iwidx_out = *fa_node = NULL;
    struct ggml_tensor *x = ggml_add(c, ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1), ggml_conv_2d(c, v->patch1, raw, ps, ps, 0, 0, 1, 1));
    x = ggml_permute(c, x, 1, 2, 0, 3);
    x = merge_order(c, x, E, px, py);
    struct ggml_tensor *mask = NULL;
    if (windows) {
        struct ggml_tensor *iwidx = ggml_new_tensor_1d(c, GGML_TYPE_I32, np / 4);
        ggml_set_name(iwidx, "inv_window_idx");
        ggml_set_input(iwidx);
        mask = ggml_new_tensor_2d(c, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, np, np);
        ggml_set_name(mask, "window_mask");
        ggml_set_input(mask);
        struct ggml_tensor *widx = ggml_new_tensor_1d(c, GGML_TYPE_I32, np / 4);
        ggml_set_name(widx, "window_idx");
        ggml_set_input(widx);
        *iwidx_out = iwidx, *mask_out = mask, *widx_out = widx;
        x = ggml_reshape_2d(c, x, (int64_t)E * 4, np / 4);
        x = ggml_get_rows(c, x, iwidx);
        x = ggml_reshape_3d(c, x, E, np, 1);
    }
    int sections[4] = {dh / 4, dh / 4, dh / 4, dh / 4};
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        const int whole = !windows || (il + 1) % f->wa_pattern == 0;
        struct ggml_tensor *cur = ggml_mul(c, ggml_rms_norm(c, x, f->eps), L->ln1_w), *q, *k, *vv;
        if (L->qkv_w) {
            struct ggml_tensor *qkv = ggml_add(c, ggml_mul_mat(c, L->qkv_w, cur), L->qkv_b);
            q = ggml_view_3d(c, qkv, dh, nh, np, ggml_row_size(qkv->type, dh), qkv->nb[1], 0);
            k = ggml_view_3d(c, qkv, dh, nh, np, ggml_row_size(qkv->type, dh), qkv->nb[1], ggml_row_size(qkv->type, E));
            vv = ggml_view_3d(c, qkv, dh, nh, np, ggml_row_size(qkv->type, dh), qkv->nb[1], ggml_row_size(qkv->type, 2 * E));
        } else {
            q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->q_w, cur), L->q_b), dh, nh, np);
            k = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->k_w, cur), L->k_b), dh, nh, np);
            vv = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->v_w, cur), L->v_b), dh, nh, np);
        }
        q = ggml_rope_multi(c, q, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        k = ggml_rope_multi(c, k, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, vv);
        struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
        struct ggml_tensor *kq_mask = whole ? NULL : mask;
        if (flash) {
            struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
            att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), kq_mask, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(att, GGML_PREC_F32);
            if (!*fa_node || kq_mask) *fa_node = att;
            att = ggml_reshape_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        } else {
            struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
            struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), kq_mask, scale, 0.0f);
            att = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
            att = ggml_cont_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
        }
        att = ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b);
        x = ggml_add(c, att, x);
        cur = ggml_mul(c, ggml_rms_norm(c, x, f->eps), L->ln2_w);
        struct ggml_tensor *up = ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b);
        cur = ggml_swiglu_split(c, ggml_add(c, ggml_mul_mat(c, L->gate_w, cur), L->gate_b), up);
        cur = ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b);
        ggml_format_name(cur, "ffn_out-%d", il);
        x = ggml_add(c, x, cur);
        ggml_format_name(x, "layer_out-%d", il);
    }
    x = ggml_mul(c, ggml_rms_norm(c, x, f->eps), v->post_w);
    x = ggml_reshape_3d(c, x, (int64_t)E * 4, np / 4, 1);
    x = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, v->mm0_w, x), v->mm0_b));
    x = ggml_add(c, ggml_mul_mat(c, v->mm2_w, x), v->mm2_b);
    if (windows) x = ggml_get_rows(c, ggml_reshape_2d(c, x, f->n_out, np / 4), *widx_out);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static int encode_qwen25vl(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = p->width / ps, py = p->height / ps, np = px * py, pw = px / 2, ph = py / 2, nt = pw * ph;
    if (p->width % (ps * 2) || p->height % (ps * 2) || !p->pixels) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *pos = NULL, *mask = NULL, *widx = NULL, *iwidx = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_qwen25vl(v, c, gf, p->width, p->height, flash, &raw, &pos, &mask, &widx, &iwidx, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *idx = malloc(sizeof(int32_t) * (size_t)nt), *inv = malloc(sizeof(int32_t) * (size_t)nt);
    if (mask) {
        const int gw = f->window / ps / 2;
        const int half = mask->type == GGML_TYPE_F16;
        void *mv = malloc((size_t)np * np * (half ? sizeof(ggml_fp16_t) : sizeof(float)));
        const ggml_fp16_t h_closed = ggml_fp32_to_fp16(-FLT_MAX), h_open = ggml_fp32_to_fp16(0.0f);
        for (size_t i = 0; i < (size_t)np * np; i++) {
            if (half) ((ggml_fp16_t *)mv)[i] = h_closed;
            else ((float *)mv)[i] = -FLT_MAX;
        }
        int dst = 0, row = 0;
        for (int y = 0; y < ph; y += gw)
            for (int x = 0; x < pw; x += gw) {
                const int wh = gw < ph - y ? gw : ph - y, ww = gw < pw - x ? gw : pw - x, dst0 = dst;
                for (int dy = 0; dy < wh; dy++)
                    for (int dx = 0; dx < ww; dx++) {
                        const int src = (y + dy) * pw + (x + dx);
                        idx[src] = dst, inv[dst] = src, dst++;
                    }
                for (int r = 0; r < wh * ww * 4; r++, row++)
                    for (int col = dst0 * 4; col < dst * 4; col++) {
                        if (half) ((ggml_fp16_t *)mv)[(size_t)row * np + col] = h_open;
                        else ((float *)mv)[(size_t)row * np + col] = 0.0f;
                    }
            }
        ggml_backend_tensor_set(mask, mv, 0, ggml_nbytes(mask));
        free(mv);
        ggml_backend_tensor_set(widx, idx, 0, sizeof(int32_t) * (size_t)nt);
        ggml_backend_tensor_set(iwidx, inv, 0, sizeof(int32_t) * (size_t)nt);
    } else {
        for (int i = 0; i < nt; i++) idx[i] = i;
    }
    int32_t *positions = malloc(sizeof(int32_t) * (size_t)np * 4);
    int ptr = 0;
    for (int ty = 0; ty < ph; ty++)
        for (int tx = 0; tx < pw; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++, ptr++) {
                    const int at = idx[ptr / 4] * 4 + ptr % 4, y = ty * 2 + dy, x = tx * 2 + dx;
                    positions[at] = y, positions[np + at] = x, positions[2 * np + at] = y, positions[3 * np + at] = x;
                }
    ggml_backend_tensor_set(pos, positions, 0, sizeof(int32_t) * (size_t)np * 4);
    free(positions), free(idx), free(inv);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)nt);
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *attend(struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *q, struct ggml_tensor *k,
                                  struct ggml_tensor *vv, float scale, int flash, struct ggml_tensor **fa_node) {
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, vv);
    struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *att;
    if (flash) {
        struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
        att = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), NULL, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(att, GGML_PREC_F32);
        if (fa_node && !*fa_node) *fa_node = att;
        return ggml_reshape_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
    }
    struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
    struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), NULL, scale, 0.0f);
    att = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
    return ggml_cont_2d(c, att, att->ne[0] * att->ne[1], att->ne[2] * att->ne[3]);
}

static struct ggml_tensor *build_lfm2(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                      struct ggml_tensor **raw_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, dh = E / nh, m = f->merge;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw"), ggml_set_input(raw);
    *raw_out = raw, *fa_node = NULL;
    struct ggml_tensor *x = ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1);
    x = ggml_add(c, ggml_cont(c, ggml_transpose(c, ggml_reshape_3d(c, x, np, E, 1))), v->patch_b);
    struct ggml_tensor *pe = v->pos_embd;
    const int side = f->n_pos_grid;
    if (!(px == side && py == side)) {
        pe = ggml_permute(c, ggml_reshape_3d(c, pe, E, side, side), 2, 0, 1, 3);
        pe = ggml_interpolate(c, pe, px, py, E, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS);
        pe = ggml_cont_2d(c, ggml_permute(c, pe, 1, 2, 0, 3), E, px * py);
    }
    x = ggml_reshape_2d(c, ggml_add(c, x, pe), E, np);
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, f->eps);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->q_w, cur), L->q_b), dh, nh, np);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->k_w, cur), L->k_b), dh, nh, np);
        struct ggml_tensor *vv = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->v_w, cur), L->v_b), dh, nh, np);
        struct ggml_tensor *att = attend(c, gf, q, k, vv, 1.0f / sqrtf((float)dh), flash, fa_node);
        x = ggml_add(c, ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b), x);
        cur = layer_norm(c, x, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b);
        cur = f->quick_gelu ? ggml_gelu_quick(c, cur) : ggml_gelu(c, cur);
        cur = ggml_format_name(ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b), "ffn_out-%d", il);
        x = ggml_format_name(ggml_add(c, x, cur), "layer_out-%d", il);
    }
    if (v->post_w) x = layer_norm(c, x, v->post_w, v->post_b, f->eps);
    int wd = px, ht = py;
    const int pw = (wd + m - 1) / m * m - wd, phh = (ht + m - 1) / m * m - ht;
    x = ggml_reshape_3d(c, x, E, wd, ht);
    if (pw || phh) x = ggml_pad(c, x, 0, pw, phh, 0), wd += pw, ht += phh;
    x = ggml_permute(c, ggml_reshape_3d(c, x, (int64_t)E * m, wd / m, ht), 0, 2, 1, 3);
    x = ggml_permute(c, ggml_cont_3d(c, x, (int64_t)E * m * m, ht / m, wd / m), 0, 2, 1, 3);
    x = ggml_set_name(ggml_cont_2d(c, x, x->ne[0], x->ne[1] * x->ne[2]), "pixel_shuffle");
    if (v->mm_in_w) x = ggml_mul(c, ggml_norm(c, x, 1e-5f), v->mm_in_w);
    if (v->mm_in_b) x = ggml_add(c, x, v->mm_in_b);
    x = ggml_add(c, ggml_mul_mat(c, v->mm0_w, x), v->mm0_b);
    x = f->proj_gelu_erf ? ggml_gelu_erf(c, x) : ggml_gelu(c, x);
    x = ggml_add(c, ggml_mul_mat(c, v->mm2_w, x), v->mm2_b);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static int encode_lfm2(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    if (!p->pixels || p->width < f->patch_size || p->height < f->patch_size) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_lfm2(v, c, gf, p->width, p->height, flash, &raw, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(p->nx * p->ny));
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *build_lfm3vl(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                        struct ggml_tensor **raw_out, struct ggml_tensor **pos_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, nkv = f->n_head_kv, dh = E / nh;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw"), ggml_set_input(raw);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)np * 4);
    ggml_set_name(pos, "positions"), ggml_set_input(pos);
    *raw_out = raw, *pos_out = pos, *fa_node = NULL;
    struct ggml_tensor *x = ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1);
    if (v->patch1) x = ggml_add(c, x, ggml_conv_2d(c, v->patch1, raw, ps, ps, 0, 0, 1, 1));
    x = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, x, np, E)));
    x = ggml_set_name(ggml_mul(c, ggml_rms_norm(c, x, f->eps), v->emb_norm), "embedding_norm");
    int sections[4] = {dh / 4, dh / 4, 0, 0};
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = ggml_mul(c, ggml_rms_norm(c, x, f->eps), L->ln1_w);
        if (L->cv_in) {
            struct ggml_tensor *pr = ggml_mul_mat(c, L->cv_in, cur);
            struct ggml_tensor *first = ggml_view_2d(c, pr, E, np, pr->nb[1], 0);
            struct ggml_tensor *middle = ggml_view_2d(c, pr, E, np, pr->nb[1], ggml_row_size(pr->type, E));
            struct ggml_tensor *third = ggml_view_2d(c, pr, E, np, pr->nb[1], ggml_row_size(pr->type, 2 * E));
            struct ggml_tensor *gated = ggml_mul(c, first, third), *co = gated;
            if (L->cv_sp) {
                struct ggml_tensor *g2 = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, gated, E, px, py, 1), 2, 0, 1, 3));
                co = ggml_conv_2d_dw_direct(c, L->cv_sp, g2, 1, 1, 1, 1, 1, 1);
                co = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, co, 1, 2, 0, 3)), E, np);
            }
            cur = ggml_mul_mat(c, L->cv_out, ggml_mul(c, middle, co));
        } else {
            struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->q_w, cur), dh, nh, np);
            struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->k_w, cur), dh, nkv, np);
            struct ggml_tensor *vv = ggml_reshape_3d(c, ggml_mul_mat(c, L->v_w, cur), dh, nkv, np);
            if (L->q_norm) q = ggml_mul(c, ggml_rms_norm(c, q, f->eps), L->q_norm);
            if (L->k_norm) k = ggml_mul(c, ggml_rms_norm(c, k, f->eps), L->k_norm);
            q = ggml_rope_multi(c, q, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 1000000.0f, 1, 0, 1, 32, 1);
            k = ggml_rope_multi(c, k, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 1000000.0f, 1, 0, 1, 32, 1);
            cur = ggml_mul_mat(c, L->o_w, attend(c, gf, q, k, vv, 1.0f / sqrtf((float)dh), flash, fa_node));
            if (L->o_b) cur = ggml_add(c, cur, L->o_b);
        }
        x = ggml_add(c, cur, x);
        cur = ggml_mul(c, ggml_rms_norm(c, x, f->eps), L->ln2_w);
        struct ggml_tensor *up = ggml_mul_mat(c, L->up_w, cur);
        cur = ggml_mul_mat(c, L->down_w, ggml_swiglu_split(c, ggml_mul_mat(c, L->gate_w, cur), up));
        ggml_format_name(cur, "ffn_out-%d", il);
        x = ggml_format_name(ggml_add(c, x, cur), "layer_out-%d", il);
    }
    x = layer_norm(c, x, v->mm_in_w, v->mm_in_b, 1e-6f);
    x = ggml_reshape_3d(c, merge_order(c, x, E, px, py), (int64_t)E * 4, np / 4, 1);
    x = ggml_gelu_erf(c, ggml_add(c, ggml_mul_mat(c, v->mm0_w, x), v->mm0_b));
    x = ggml_add(c, ggml_mul_mat(c, v->mm2_w, x), v->mm2_b);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static int encode_lfm3vl(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = p->width / ps, py = p->height / ps, np = px * py;
    if (!p->pixels || p->width % (ps * 2) || p->height % (ps * 2)) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *pos = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_lfm3vl(v, c, gf, p->width, p->height, flash, &raw, &pos, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *positions = malloc(sizeof(int32_t) * (size_t)np * 4);
    for (int y = 0, at = 0; y < py; y++)
        for (int x = 0; x < px; x++, at++)
            positions[at] = y, positions[np + at] = x, positions[2 * np + at] = y, positions[3 * np + at] = x;
    ggml_backend_tensor_set(pos, positions, 0, sizeof(int32_t) * (size_t)np * 4);
    free(positions);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(np / 4));
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *build_nemotron(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                          struct ggml_tensor **raw_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, dh = E / nh, m = f->merge;
    const int nr = f->n_registers, n = np + nr;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw"), ggml_set_input(raw);
    *raw_out = raw, *fa_node = NULL;
    struct ggml_tensor *k = v->patch0;
    if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) k = ggml_cast(c, k, GGML_TYPE_F32);
    k = ggml_reshape_4d(c, k, ps, ps, 3, E);
    struct ggml_tensor *x = ggml_conv_2d(c, k, raw, ps, ps, 0, 0, 1, 1);
    x = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, x, np, E)));
    if (v->patch_b) x = ggml_add(c, x, v->patch_b);
    struct ggml_tensor *pe = v->pos_embd;
    if (pe->type != GGML_TYPE_F32) pe = ggml_cast(c, pe, GGML_TYPE_F32);
    const int side = f->n_pos_grid;
    if (!(px == side && py == side)) {
        pe = ggml_permute(c, ggml_reshape_3d(c, pe, E, side, side), 2, 0, 1, 3);
        pe = ggml_interpolate(c, pe, px, py, E, 1, GGML_SCALE_MODE_BILINEAR);
        pe = ggml_cont_2d(c, ggml_permute(c, pe, 1, 2, 0, 3), E, np);
    }
    x = ggml_add(c, x, pe);
    struct ggml_tensor *cls = v->cls->type == GGML_TYPE_F32 ? v->cls : ggml_cast(c, v->cls, GGML_TYPE_F32);
    x = ggml_concat(c, cls, x, 1);
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, f->eps);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->q_w, cur), L->q_b), dh, nh, n);
        struct ggml_tensor *kk = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->k_w, cur), L->k_b), dh, nh, n);
        struct ggml_tensor *vv = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->v_w, cur), L->v_b), dh, nh, n);
        struct ggml_tensor *att = attend(c, gf, q, kk, vv, 1.0f / sqrtf((float)dh), flash, fa_node);
        x = ggml_add(c, ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b), x);
        cur = layer_norm(c, x, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_gelu_erf(c, ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b));
        cur = ggml_format_name(ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b), "ffn_out-%d", il);
        x = ggml_format_name(ggml_add(c, x, cur), "layer_out-%d", il);
    }
    x = ggml_view_2d(c, x, E, np, ggml_row_size(x->type, E), (size_t)nr * ggml_row_size(x->type, E));
    int wd = px, ht = py;
    const int pw = (wd + m - 1) / m * m - wd, phh = (ht + m - 1) / m * m - ht;
    x = ggml_reshape_3d(c, ggml_cont(c, x), E, wd, ht);
    if (pw || phh) x = ggml_pad(c, x, 0, pw, phh, 0), wd += pw, ht += phh;
    x = ggml_permute(c, ggml_reshape_3d(c, x, (int64_t)E * m, wd / m, ht), 0, 2, 1, 3);
    x = ggml_permute(c, ggml_cont_3d(c, x, (int64_t)E * m * m, ht / m, wd / m), 0, 2, 1, 3);
    x = ggml_cont_2d(c, x, x->ne[0], x->ne[1] * x->ne[2]);
    x = ggml_mul(c, ggml_rms_norm(c, x, 1e-5f), v->emb_norm);
    x = ggml_relu(c, ggml_mul_mat(c, v->mm0_w, x));
    x = ggml_mul_mat(c, v->mm2_w, ggml_sqr(c, x));
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static int encode_nemotron(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    if (!p->pixels || p->width % f->patch_size || p->height % f->patch_size) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_nemotron(v, c, gf, p->width, p->height, flash, &raw, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(emb->ne[1]));
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *dsocr_conv(struct ggml_context *c, struct ggml_tensor *a, struct ggml_tensor *b, int s0, int s1, int p0, int p1) {
    const enum ggml_type it = a->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    struct ggml_tensor *im = ggml_im2col(c, a, b, s0, s1, p0, p1, 1, 1, true, it);
    struct ggml_tensor *r = ggml_mul_mat(c, ggml_reshape_2d(c, im, im->ne[0], im->ne[3] * im->ne[2] * im->ne[1]),
                                         ggml_reshape_2d(c, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]));
    r = ggml_reshape_4d(c, r, im->ne[1], im->ne[2], im->ne[3], a->ne[3]);
    return ggml_cont(c, ggml_permute(c, r, 0, 1, 3, 2));
}

static struct ggml_tensor *as_f32(struct ggml_context *c, struct ggml_tensor *t) { return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32); }

static struct ggml_tensor *dsocr_window_part(struct ggml_context *c, struct ggml_tensor *x, int win) {
    const int64_t ch = x->ne[0], w = x->ne[1], h = x->ne[2], b = x->ne[3];
    const int64_t px = (win - w % win) % win, py = (win - h % win) % win, npw = (w + px) / win, nph = (h + py) / win;
    struct ggml_tensor *cur = px || py ? ggml_pad(c, x, 0, (int)px, (int)py, 0) : x;
    cur = ggml_reshape_4d(c, cur, ch * win, npw, win, nph * b);
    cur = ggml_cont(c, ggml_permute(c, cur, 0, 2, 1, 3));
    return ggml_reshape_4d(c, cur, ch, win, win, npw * nph * b);
}

static struct ggml_tensor *dsocr_window_unpart(struct ggml_context *c, struct ggml_tensor *x, int w, int h, int win) {
    const int64_t ch = x->ne[0], px = (win - w % win) % win, py = (win - h % win) % win, npw = (w + px) / win, nph = (h + py) / win;
    const int64_t b = x->ne[3] / (npw * nph);
    struct ggml_tensor *cur = ggml_reshape_4d(c, x, ch * win, win, npw, nph * b);
    cur = ggml_cont(c, ggml_permute(c, cur, 0, 2, 1, 3));
    cur = ggml_reshape_4d(c, cur, ch, w + px, h + py, b);
    cur = ggml_view_4d(c, cur, cur->ne[0], w, h, cur->ne[3], cur->nb[1], cur->nb[2], cur->nb[3], 0);
    return ggml_cont(c, cur);
}

static struct ggml_tensor *dsocr_rel_pos(struct ggml_context *c, struct ggml_tensor *rel, struct ggml_tensor *idx, int qs, int ks) {
    const int64_t C = rel->ne[0], L = rel->ne[1];
    const int maxd = 2 * (qs > ks ? qs : ks) - 1;
    struct ggml_tensor *cur = rel;
    if (maxd != L) {
        const int64_t n0 = cur->ne[0], n1 = cur->ne[1], n2 = cur->ne[2], n3 = cur->ne[3];
        cur = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, cur, 1, 0, 2, 3)), n1, 1, n0 * n2 * n3);
        cur = ggml_reshape_4d(c, ggml_interpolate(c, cur, maxd, 1, n0 * n2 * n3, 1, GGML_SCALE_MODE_BILINEAR), maxd, n0, n2, n3);
        cur = ggml_cont(c, ggml_permute(c, cur, 1, 0, 2, 3));
    }
    return ggml_reshape_3d(c, ggml_get_rows(c, cur, ggml_reshape_1d(c, idx, (int64_t)qs * ks)), C, ks, qs);
}

static struct ggml_tensor *dsocr_attn(struct ggml_context *c, struct ggml_cgraph *gf, struct ggml_tensor *q, struct ggml_tensor *k,
                                      struct ggml_tensor *vv, struct ggml_tensor *mask, float scale, int flash, struct ggml_tensor **fa_node) {
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, vv);
    struct ggml_tensor *qp = ggml_permute(c, q, 0, 2, 1, 3), *kp = ggml_permute(c, k, 0, 2, 1, 3), *cur;
    if (flash) {
        struct ggml_tensor *vp = ggml_permute(c, vv, 0, 2, 1, 3);
        cur = ggml_flash_attn_ext(c, qp, ggml_cast(c, kp, GGML_TYPE_F16), ggml_cast(c, vp, GGML_TYPE_F16), mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        if (fa_node && !*fa_node) *fa_node = cur;
        return ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }
    struct ggml_tensor *vp = ggml_cont(c, ggml_permute(c, vv, 1, 2, 0, 3));
    struct ggml_tensor *kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), mask, scale, 0.0f);
    cur = ggml_permute(c, ggml_mul_mat(c, vp, kq), 0, 2, 1, 3);
    return ggml_cont_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
}

static struct ggml_tensor *build_dsocr(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int overview, int flash,
                                       struct ggml_tensor **raw_out, struct ggml_tensor **loc_out, struct ggml_tensor **glob_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int B = overview ? 1 : H / W, E = f->sam_embd, nh = f->sam_head, dh = E / nh, win = f->window;
    const float seps = 1e-6f;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw"), ggml_set_input(raw);
    *raw_out = raw, *fa_node = NULL;
    struct ggml_tensor *inp = raw;
    if (!overview) {
        inp = ggml_reshape_4d(c, inp, (int64_t)W * W, B, 3, 1);
        inp = ggml_cont(c, ggml_permute(c, inp, 0, 2, 1, 3));
        inp = ggml_reshape_4d(c, inp, W, W, 3, B);
    }
    struct ggml_tensor *x = dsocr_conv(c, v->sam_patch, inp, (int)v->sam_patch->ne[0], (int)v->sam_patch->ne[1], 0, 0);
    x = ggml_add(c, x, ggml_reshape_3d(c, v->sam_patch_b, 1, 1, E));
    x = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
    struct ggml_tensor *loc = ggml_new_tensor_2d(c, GGML_TYPE_I32, win, win), *glob = ggml_new_tensor_2d(c, GGML_TYPE_I32, x->ne[1], x->ne[2]);
    ggml_set_name(loc, "rel_pos_indices_local"), ggml_set_input(loc), ggml_set_name(glob, "rel_pos_indices_global"), ggml_set_input(glob);
    *loc_out = loc, *glob_out = glob;
    const int64_t tgt = x->ne[1];
    struct ggml_tensor *spos = as_f32(c, v->sam_pos);
    if (spos->ne[1] != tgt) {
        struct ggml_tensor *old = ggml_cont(c, ggml_permute(c, spos, 2, 0, 1, 3));
        struct ggml_tensor *np = ggml_interpolate(c, old, tgt, tgt, E, 1, GGML_SCALE_MODE_BICUBIC);
        x = ggml_add(c, x, ggml_cont(c, ggml_permute(c, np, 1, 2, 0, 3)));
    } else x = ggml_add(c, x, spos);
    for (int il = 0; il < f->sam_layer; il++) {
        const vlayer_t *L = &v->sam[il];
        const int global = il == 2 || il == 5 || il == 8 || il == 11;
        struct ggml_tensor *shortcut = x, *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, seps);
        const int w0 = (int)cur->ne[1], h0 = (int)cur->ne[2];
        struct ggml_tensor *idx = global ? glob : loc;
        if (!global) cur = dsocr_window_part(c, cur, win);
        const int64_t Wd = cur->ne[1], Hd = cur->ne[2], Bd = cur->ne[3];
        cur = ggml_add(c, ggml_mul_mat(c, L->qkv_w, cur), L->qkv_b);
        cur = ggml_reshape_4d(c, cur, E, 3, Wd * Hd, Bd);
        struct ggml_tensor *Q = ggml_reshape_4d(c, ggml_cont(c, ggml_view_3d(c, cur, E, Wd * Hd, Bd, cur->nb[2], cur->nb[3], 0)), dh, nh, Wd * Hd, Bd);
        struct ggml_tensor *K = ggml_reshape_4d(c, ggml_cont(c, ggml_view_3d(c, cur, E, Wd * Hd, Bd, cur->nb[2], cur->nb[3], cur->nb[1])), dh, nh, Wd * Hd, Bd);
        struct ggml_tensor *V = ggml_reshape_4d(c, ggml_cont(c, ggml_view_3d(c, cur, E, Wd * Hd, Bd, cur->nb[2], cur->nb[3], 2 * cur->nb[1])), dh, nh, Wd * Hd, Bd);
        struct ggml_tensor *rw = dsocr_rel_pos(c, as_f32(c, L->rel_w), idx, (int)Wd, (int)Wd), *rh = dsocr_rel_pos(c, as_f32(c, L->rel_h), idx, (int)Hd, (int)Hd);
        struct ggml_tensor *qr = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, Q, 0, 2, 1, 3)), dh, Wd, Hd, Bd * nh);
        rw = ggml_mul_mat(c, rw, ggml_cont(c, ggml_permute(c, qr, 0, 2, 1, 3)));
        rw = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, rw, 0, 2, 1, 3)), Wd, 1, Wd * Hd, nh * Bd);
        rw = ggml_repeat_4d(c, rw, Wd, Hd, Wd * Hd, nh * Bd);
        rh = ggml_reshape_4d(c, ggml_mul_mat(c, rh, qr), 1, Hd, Wd * Hd, nh * Bd);
        struct ggml_tensor *mask = ggml_reshape_4d(c, ggml_add(c, rw, rh), Wd * Hd, Wd * Hd, nh, Bd);
        if (flash) mask = ggml_cast(c, mask, GGML_TYPE_F16);
        cur = dsocr_attn(c, gf, Q, K, V, mask, 1.0f / sqrtf((float)dh), flash, fa_node);
        cur = ggml_add(c, ggml_mul_mat(c, L->o_w, cur), L->o_b);
        cur = ggml_reshape_4d(c, ggml_cont(c, cur), E, Wd, Hd, Bd);
        if (!global) cur = dsocr_window_unpart(c, cur, w0, h0, win);
        x = ggml_add(c, cur, shortcut);
        struct ggml_tensor *ffn_in = x;
        cur = layer_norm(c, ffn_in, L->ln2_w, L->ln2_b, seps);
        cur = ggml_gelu(c, ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b));
        cur = ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b);
        x = ggml_format_name(ggml_add(c, cur, ffn_in), "sam_layer_out-%d", il);
    }
    x = ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
    x = dsocr_conv(c, as_f32(c, v->neck_w[0]), x, 1, 1, 0, 0);
    x = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
    x = layer_norm(c, x, v->neck_w[1], v->neck_b[1], seps);
    x = ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
    x = dsocr_conv(c, as_f32(c, v->neck_w[2]), x, 1, 1, 1, 1);
    x = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
    x = layer_norm(c, x, v->neck_w[3], v->neck_b[3], seps);
    x = ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
    x = dsocr_conv(c, as_f32(c, v->net2), x, 2, 2, 1, 1);
    struct ggml_tensor *sam = ggml_set_name(dsocr_conv(c, as_f32(c, v->net3), x, 2, 2, 1, 1), "sam_output");
    const int np = (int)(sam->ne[0] * sam->ne[1]), CE = f->n_embd, cnh = f->n_head, cdh = CE / cnh;
    struct ggml_tensor *cin = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, sam, np, sam->ne[2], sam->ne[3]), 1, 0, 2, 3));
    struct ggml_tensor *pos = as_f32(c, v->pos_embd);
    int n_pos = (int)pos->ne[1];
    const int tgs = (int)lround(sqrt((double)np)), srs = (int)lround(sqrt((double)(n_pos - 1)));
    if (tgs != srs) {
        struct ggml_tensor *old = ggml_view_2d(c, pos, pos->ne[0], (int64_t)srs * srs, ggml_row_size(pos->type, pos->ne[0]), 0);
        struct ggml_tensor *clr = ggml_view_2d(c, pos, pos->ne[0], 1, ggml_row_size(pos->type, pos->ne[0]), (size_t)srs * srs);
        pos = ggml_interpolate(c, old, tgs, tgs, pos->ne[0], 1, GGML_SCALE_MODE_BICUBIC);
        pos = ggml_concat(c, ggml_reshape_3d(c, pos, CE, (int64_t)tgs * tgs, 1), clr, 1);
        n_pos = tgs * tgs + 1;
    }
    struct ggml_tensor *cls = ggml_repeat_4d(c, as_f32(c, v->cls), CE, 1, B, 1);
    cin = ggml_concat(c, cls, cin, 1);
    struct ggml_tensor *posr = ggml_get_rows(c, pos, ggml_cast(c, ggml_arange(c, 0, (float)n_pos, 1), GGML_TYPE_I32));
    cin = ggml_add(c, cin, posr);
    struct ggml_tensor *y = ggml_reshape_2d(c, cin, CE, (int64_t)n_pos * B);
    y = layer_norm(c, y, v->pre_w, v->pre_b, f->eps);
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = layer_norm(c, y, L->ln1_w, L->ln1_b, f->eps);
        cur = ggml_add(c, ggml_mul_mat(c, L->qkv_w, cur), L->qkv_b);
        const size_t hs = ggml_row_size(cur->type, cdh);
        struct ggml_tensor *q = ggml_view_4d(c, cur, cdh, cnh, n_pos, B, hs, cur->nb[1], cur->nb[1] * n_pos, 0);
        struct ggml_tensor *k = ggml_view_4d(c, cur, cdh, cnh, n_pos, B, hs, cur->nb[1], cur->nb[1] * n_pos, ggml_row_size(cur->type, CE));
        struct ggml_tensor *vv = ggml_view_4d(c, cur, cdh, cnh, n_pos, B, hs, cur->nb[1], cur->nb[1] * n_pos, ggml_row_size(cur->type, 2 * CE));
        cur = dsocr_attn(c, gf, q, k, vv, NULL, 1.0f / sqrtf((float)cdh), flash, fa_node);
        y = ggml_add(c, ggml_add(c, ggml_mul_mat(c, L->o_w, cur), L->o_b), y);
        cur = layer_norm(c, y, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_gelu_quick(c, ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b));
        y = ggml_format_name(ggml_add(c, y, ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b)), "clip_layer_out-%d", il);
    }
    y = ggml_reshape_3d(c, y, CE, n_pos, B);
    struct ggml_tensor *clip = ggml_view_3d(c, y, CE, np, B, y->nb[1], y->nb[2], y->nb[1]);
    struct ggml_tensor *samr = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c, sam, 1, 2, 0, 3)), sam->ne[2], np, B);
    struct ggml_tensor *cur = ggml_concat(c, clip, samr, 0);
    cur = ggml_add(c, ggml_mul_mat(c, v->mm0_w, cur), v->mm0_b);
    const int64_t nd = cur->ne[0];
    if (overview) {
        const int hh = tgs;
        struct ggml_tensor *nl = ggml_repeat_4d(c, v->newline, nd, 1, hh, 1);
        cur = ggml_reshape_3d(c, ggml_concat(c, ggml_reshape_4d(c, cur, nd, hh, hh, 1), nl, 1), nd, (int64_t)(hh + 1) * hh, 1);
        cur = ggml_concat(c, cur, ggml_repeat_4d(c, v->viewsep, nd, 1, 1, 1), 1);
    } else {
        const int g = tgs;
        cur = ggml_reshape_4d(c, cur, nd * g, g, B, 1);
        cur = ggml_cont(c, ggml_permute(c, cur, 0, 2, 1, 3));
        cur = ggml_reshape_4d(c, cur, nd, (int64_t)g * B, g, 1);
        cur = ggml_concat(c, cur, ggml_repeat_4d(c, v->newline, nd, 1, g, 1), 1);
        cur = ggml_reshape_3d(c, cur, nd, ((int64_t)g * B + 1) * g, 1);
    }
    cur = ggml_set_name(ggml_cont(c, cur), "dsocr_output");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

static int encode_dsocr(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    if (!p->pixels || (p->width != p->height && p->height % p->width)) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES * 2 + ggml_graph_overhead_custom(VISION_GRAPH_NODES * 2, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *loc = NULL, *glob = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES * 2, false);
        const int q = p->width / (f->patch_size * 4), overview = p->width == p->height && ag_picture_tokens(p) == q * (q + 1) + 1;
        emb = build_dsocr(v, c, gf, p->width, p->height, overview, flash, &raw, &loc, &glob, &fa);
        if (flash && v->flash < 0) {
            int ok = 1, any = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                struct ggml_tensor *t = ggml_graph_node(gf, i);
                if (t->op == GGML_OP_FLASH_ATTN_EXT) any = 1, ok &= ggml_backend_supports_op(v->m->card, t) ? 1 : 0;
            }
            v->flash = any && ok;
        }
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    const int win = f->window, pw = (int)glob->ne[0];
    int32_t *li = malloc(sizeof(int32_t) * (size_t)win * win), *gi = malloc(sizeof(int32_t) * (size_t)pw * pw);
    for (int q = 0; q < win; q++)
        for (int k = 0; k < win; k++) li[q * win + k] = q - k + win - 1;
    for (int q = 0; q < pw; q++)
        for (int k = 0; k < pw; k++) gi[q * pw + k] = q - k + pw - 1;
    ggml_backend_tensor_set(loc, li, 0, sizeof(int32_t) * (size_t)win * win), ggml_backend_tensor_set(glob, gi, 0, sizeof(int32_t) * (size_t)pw * pw);
    free(li), free(gi);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)emb->ne[1]);
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *mnv_norm(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    struct ggml_tensor *cur = ggml_rms_norm(c, ggml_cont(c, ggml_permute(c, x, 2, 1, 0, 3)), eps);
    if (w) cur = ggml_mul(c, cur, w);
    return ggml_cont(c, ggml_permute(c, cur, 2, 1, 0, 3));
}

static struct ggml_tensor *mnv_pad_same(struct ggml_context *c, struct ggml_tensor *x, int kh, int kw, int sh, int sw) {
    const int64_t ih = x->ne[1], iw = x->ne[0], oh = (ih + sh - 1) / sh, ow = (iw + sw - 1) / sw;
    int64_t ph = (oh - 1) * sh + (kh - 1) + 1 - ih, pw = (ow - 1) * sw + (kw - 1) + 1 - iw;
    ph = ph > 0 ? ph : 0, pw = pw > 0 ? pw : 0;
    if (!ph && !pw) return x;
    return ggml_pad_ext(c, x, (int)(pw / 2), (int)(pw - pw / 2), (int)(ph / 2), (int)(ph - ph / 2), 0, 0, 0, 0);
}

static struct ggml_tensor *mnv_edge(struct ggml_context *c, struct ggml_tensor *inp, const struct mnv5_block *b, int stride) {
    struct ggml_tensor *cur = inp;
    if (stride == 2) cur = ggml_conv_2d_direct(c, b->s0_exp, mnv_pad_same(c, cur, 3, 3, 2, 2), 2, 2, 0, 0, 1, 1);
    else cur = ggml_conv_2d_direct(c, b->s0_exp, cur, stride, stride, 1, 1, 1, 1);
    if (b->s0_bn1) cur = mnv_norm(c, cur, b->s0_bn1, 1e-6f);
    cur = ggml_conv_2d_direct(c, b->s0_pwl, ggml_gelu(c, cur), 1, 1, 0, 0, 1, 1);
    if (b->s0_bn2) cur = mnv_norm(c, cur, b->s0_bn2, 1e-6f);
    if (stride == 1 && inp->ne[2] == cur->ne[2] && inp->ne[0] == cur->ne[0]) cur = ggml_add(c, cur, inp);
    return cur;
}

static struct ggml_tensor *mnv_uir(struct ggml_context *c, struct ggml_tensor *inp, const struct mnv5_block *b, int stride) {
    struct ggml_tensor *cur = inp;
    if (b->dw_start) {
        const int k = (int)b->dw_start->ne[0], p = k / 2;
        cur = ggml_conv_2d_dw(c, b->dw_start, cur, 1, 1, p, p, 1, 1);
        if (b->dw_start_bn) cur = mnv_norm(c, cur, b->dw_start_bn, 1e-6f);
    }
    if (b->pw_exp) {
        cur = ggml_conv_2d_direct(c, b->pw_exp, cur, 1, 1, 0, 0, 1, 1);
        if (b->pw_exp_bn) cur = mnv_norm(c, cur, b->pw_exp_bn, 1e-6f);
        cur = ggml_gelu(c, cur);
    }
    if (b->dw_mid) {
        const int k = (int)b->dw_mid->ne[0];
        if (stride > 1) cur = ggml_conv_2d_dw(c, b->dw_mid, mnv_pad_same(c, cur, k, k, stride, stride), stride, stride, 0, 0, 1, 1);
        else cur = ggml_conv_2d_dw(c, b->dw_mid, cur, stride, stride, k / 2, k / 2, 1, 1);
        if (b->dw_mid_bn) cur = mnv_norm(c, cur, b->dw_mid_bn, 1e-6f);
        cur = ggml_gelu(c, cur);
    }
    if (b->pw_proj) {
        cur = ggml_conv_2d_direct(c, b->pw_proj, cur, 1, 1, 0, 0, 1, 1);
        if (b->pw_proj_bn) cur = mnv_norm(c, cur, b->pw_proj_bn, 1e-6f);
    }
    if (b->layer_scale) cur = ggml_mul(c, cur, b->layer_scale);
    if (inp->ne[0] == cur->ne[0] && inp->ne[1] == cur->ne[1] && inp->ne[2] == cur->ne[2]) cur = ggml_add(c, cur, inp);
    return cur;
}

static struct ggml_tensor *mnv_attn(struct ggml_context *c, struct ggml_tensor *inp, const struct mnv5_block *b) {
    struct ggml_tensor *cur = inp;
    if (b->attn_norm) cur = mnv_norm(c, cur, b->attn_norm, 1e-6f);
    struct ggml_tensor *q = ggml_conv_2d_direct(c, b->aq, cur, 1, 1, 0, 0, 1, 1);
    struct ggml_tensor *ki = cur, *vi = cur;
    if (b->ak_dw) {
        const int ks = (int)b->ak_dw->ne[0];
        ki = ggml_conv_2d_dw(c, b->ak_dw, mnv_pad_same(c, cur, ks, ks, 2, 2), 2, 2, 0, 0, 1, 1);
        if (b->ak_norm) ki = mnv_norm(c, ki, b->ak_norm, 1e-6f);
    }
    struct ggml_tensor *k = ggml_conv_2d_direct(c, b->ak, ki, 1, 1, 0, 0, 1, 1);
    if (b->av_dw) {
        const int vs = (int)b->av_dw->ne[0];
        vi = ggml_conv_2d_dw(c, b->av_dw, mnv_pad_same(c, cur, vs, vs, 2, 2), 2, 2, 0, 0, 1, 1);
        if (b->av_norm) vi = mnv_norm(c, vi, b->av_norm, 1e-6f);
    }
    struct ggml_tensor *vv = ggml_conv_2d_direct(c, b->av, vi, 1, 1, 0, 0, 1, 1);
    const int W = (int)cur->ne[0], H = (int)cur->ne[1], B = (int)cur->ne[3], D = (int)k->ne[2], nh = (int)(q->ne[2] / D), N = W * H;
    q = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, ggml_reshape_3d(c, q, N, (int64_t)D * nh, B), N, D, nh, B), 1, 0, 2, 3));
    const int M = (int)(k->ne[0] * k->ne[1]);
    k = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, ggml_reshape_3d(c, k, M, D, B), M, D, 1, B), 1, 0, 2, 3));
    vv = ggml_cont(c, ggml_reshape_4d(c, ggml_reshape_3d(c, vv, M, D, B), M, D, 1, B));
    struct ggml_tensor *sc = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k, q), 1.0f / sqrtf((float)D)));
    struct ggml_tensor *kqv = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, vv, sc), 1, 0, 2, 3));
    kqv = ggml_cont(c, ggml_reshape_4d(c, ggml_reshape_3d(c, kqv, N, (int64_t)D * nh, B), W, H, (int64_t)D * nh, B));
    cur = ggml_conv_2d_direct(c, b->ao, kqv, 1, 1, 0, 0, 1, 1);
    if (inp->ne[0] == cur->ne[0] && inp->ne[2] == cur->ne[2]) {
        if (b->layer_scale) cur = ggml_mul(c, cur, b->layer_scale);
        cur = ggml_add(c, cur, inp);
    }
    return cur;
}

static struct ggml_tensor *build_gemma3nv(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, struct ggml_tensor **raw_out) {
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3);
    ggml_set_name(raw, "inp_raw"), ggml_set_input(raw);
    *raw_out = raw;
    struct ggml_tensor *cur = ggml_conv_2d_direct(c, v->stem_w, mnv_pad_same(c, raw, 3, 3, 2, 2), 2, 2, 0, 0, 1, 1);
    if (v->stem_b) cur = ggml_add(c, cur, v->stem_b);
    if (v->stem_bn) cur = mnv_norm(c, cur, v->stem_bn, 1e-6f);
    cur = ggml_gelu(c, cur);
    struct ggml_tensor *feats[8];
    int n_feats = 0;
    for (int i = 0; i < v->n_mnv; i++) {
        const struct mnv5_block *b = &v->mnv[i];
        int start = i == 0;
        for (int s = 0; s < v->n_mnv_stages; s++) start |= i == v->mnv_stage_end[s] + 1;
        const int stride = start ? 2 : 1;
        if (b->s0_exp) cur = mnv_edge(c, cur, b, stride);
        else if (b->aq) cur = mnv_attn(c, cur, b);
        else cur = mnv_uir(c, cur, b, stride);
        const int fuse = v->n_mnv_stages >= 4 ? (i == v->mnv_stage_end[2] || i == v->mnv_stage_end[3]) : i == v->n_mnv - 1;
        if (fuse && n_feats < 8) feats[n_feats++] = cur;
    }
    if (n_feats) {
        const int hw = (int)feats[0]->ne[0], hh = (int)feats[0]->ne[1];
        cur = feats[0];
        for (int k = 1; k < n_feats; k++) {
            struct ggml_tensor *f = feats[k];
            if (f->ne[0] < hw || f->ne[1] < hh) f = ggml_upscale(c, f, (int)(hw / f->ne[0]), GGML_SCALE_MODE_NEAREST);
            cur = ggml_concat(c, cur, f, 2);
        }
        if (v->msfa_exp) {
            cur = ggml_conv_2d_direct(c, v->msfa_exp, cur, 1, 1, 0, 0, 1, 1);
            if (v->msfa_exp_bn) cur = mnv_norm(c, cur, v->msfa_exp_bn, 1e-6f);
            cur = ggml_gelu(c, cur);
        }
        if (v->msfa_proj) {
            cur = ggml_conv_2d_direct(c, v->msfa_proj, cur, 1, 1, 0, 0, 1, 1);
            if (v->msfa_proj_bn) cur = mnv_norm(c, cur, v->msfa_proj_bn, 1e-6f);
        }
        if (cur->ne[0] > 16) {
            const int s = (int)(cur->ne[0] / 16);
            cur = ggml_pool_2d(c, cur, GGML_OP_POOL_AVG, s, s, s, s, 0, 0);
        }
        if (v->msfa_norm) cur = mnv_norm(c, cur, v->msfa_norm, 1e-6f);
    }
    const int Wt = (int)cur->ne[0], Ht = (int)cur->ne[1], C = (int)cur->ne[2], B = (int)cur->ne[3];
    cur = ggml_permute(c, ggml_permute(c, cur, 2, 1, 0, 3), 0, 2, 1, 3);
    cur = ggml_cont(c, ggml_reshape_3d(c, ggml_cont(c, cur), C, (int64_t)Wt * Ht, B));
    cur = ggml_scale(c, cur, sqrtf((float)C));
    cur = ggml_mul(c, ggml_rms_norm(c, cur, 1e-6f), v->soft_norm);
    cur = ggml_rms_norm(c, ggml_mul_mat(c, v->proj_w, cur), 1e-6f);
    ggml_set_name(cur, "picture_embd");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

static int encode_gemma3nv(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    if (!p->pixels || p->width != f->image_size || p->height != f->image_size) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = ggml_init(ip);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
    struct ggml_tensor *raw = NULL, *emb = build_gemma3nv(v, c, gf, p->width, p->height, &raw);
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)emb->ne[1]);
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *build_glm4v(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                       struct ggml_tensor **raw_out, struct ggml_tensor **pos_out, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = W / ps, py = H / ps, np = px * py, E = f->n_embd, nh = f->n_head, dh = E / nh;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)np * 4);
    ggml_set_name(raw, "inp_raw"), ggml_set_input(raw);
    ggml_set_name(pos, "positions"), ggml_set_input(pos);
    *raw_out = raw, *pos_out = pos, *fa_node = NULL;
    struct ggml_tensor *x = ggml_add(c, ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1), ggml_conv_2d(c, v->patch1, raw, ps, ps, 0, 0, 1, 1));
    x = ggml_permute(c, x, 1, 2, 0, 3);
    x = merge_order(c, x, E, px, py);
    x = ggml_add(c, x, v->patch_b);
    x = ggml_reshape_2d(c, x, E, np);
    int sections[4] = {dh / 4, dh / 4, dh / 4, dh / 4};
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = ggml_mul(c, ggml_rms_norm(c, x, f->eps), L->ln1_w);
        struct ggml_tensor *qkv = ggml_add(c, ggml_mul_mat(c, L->qkv_w, cur), L->qkv_b);
        struct ggml_tensor *q = ggml_view_3d(c, qkv, dh, nh, np, ggml_row_size(qkv->type, dh), qkv->nb[1], 0);
        struct ggml_tensor *k = ggml_view_3d(c, qkv, dh, nh, np, ggml_row_size(qkv->type, dh), qkv->nb[1], ggml_row_size(qkv->type, E));
        struct ggml_tensor *vv = ggml_view_3d(c, qkv, dh, nh, np, ggml_row_size(qkv->type, dh), qkv->nb[1], ggml_row_size(qkv->type, 2 * E));
        q = ggml_mul(c, ggml_rms_norm(c, q, f->eps), L->q_norm);
        k = ggml_mul(c, ggml_rms_norm(c, k, f->eps), L->k_norm);
        q = ggml_rope_multi(c, q, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        k = ggml_rope_multi(c, k, pos, NULL, dh / 2, sections, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        struct ggml_tensor *att = attend(c, gf, q, k, vv, 1.0f / sqrtf((float)dh), flash, fa_node);
        att = ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b);
        x = ggml_add(c, att, x);
        cur = ggml_mul(c, ggml_rms_norm(c, x, f->eps), L->ln2_w);
        struct ggml_tensor *up = ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b);
        cur = ggml_swiglu_split(c, ggml_add(c, ggml_mul_mat(c, L->gate_w, cur), L->gate_b), up);
        cur = ggml_format_name(ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b), "ffn_out-%d", il);
        x = ggml_format_name(ggml_add(c, x, cur), "layer_out-%d", il);
    }
    x = ggml_set_name(ggml_mul(c, ggml_rms_norm(c, x, f->eps), v->post_w), "vit_out");
    const int nt = np / 4;
    x = ggml_cont(c, ggml_permute(c, ggml_reshape_4d(c, x, E, 2, 2, nt), 2, 0, 1, 3));
    x = ggml_conv_2d(c, v->mg_w, x, 2, 2, 0, 0, 1, 1);
    x = ggml_add(c, ggml_reshape_2d(c, x, x->ne[2], nt), v->mg_b);
    x = ggml_mul_mat(c, v->fc_w, x);
    x = ggml_gelu_erf(c, layer_norm(c, x, v->pn_w, v->pn_b, 1e-5f));
    struct ggml_tensor *up = ggml_mul_mat(c, v->mup_w, x), *gate = ggml_mul_mat(c, v->mgate_w, x);
    if (v->mup_b) up = ggml_add(c, up, v->mup_b);
    if (v->mgate_b) gate = ggml_add(c, gate, v->mgate_b);
    x = ggml_mul_mat(c, v->mdown_w, ggml_swiglu_split(c, gate, up));
    if (v->mdown_b) x = ggml_add(c, x, v->mdown_b);
    ggml_set_name(x, "picture_embd");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return x;
}

static int encode_glm4v(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = p->width / ps, py = p->height / ps, np = px * py;
    if (p->width % (ps * 2) || p->height % (ps * 2) || !p->pixels) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *pos = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_glm4v(v, c, gf, p->width, p->height, flash, &raw, &pos, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *positions = malloc(sizeof(int32_t) * (size_t)np * 4);
    int ptr = 0;
    for (int ty = 0; ty < py / 2; ty++)
        for (int tx = 0; tx < px / 2; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++, ptr++) {
                    const int y = ty * 2 + dy, x = tx * 2 + dx;
                    positions[ptr] = y, positions[np + ptr] = x, positions[2 * np + ptr] = y, positions[3 * np + ptr] = x;
                }
    ggml_backend_tensor_set(pos, positions, 0, sizeof(int32_t) * (size_t)np * 4);
    free(positions);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(np / 4));
    ggml_free(c);
    return 0;
}

static struct ggml_tensor *build_minicpmv(ag_vision *v, struct ggml_context *c, struct ggml_cgraph *gf, int W, int H, int flash,
                                          struct ggml_tensor **in, struct ggml_tensor **fa_node) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, np = (W / ps) * (H / ps), E = f->n_embd, nh = f->n_head, dh = E / nh, P = f->n_out;
    struct ggml_tensor *raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, H, 3), *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    struct ggml_tensor *omega = ggml_new_tensor_1d(c, GGML_TYPE_F32, P / 4), *pos_h = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, np),
                       *pos_w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, np);
    struct ggml_tensor *ins[5] = {raw, pos, omega, pos_h, pos_w};
    static const char *const names[5] = {"inp_raw", "positions", "omega", "pos_h", "pos_w"};
    for (int i = 0; i < 5; i++) ggml_set_name(ins[i], names[i]), ggml_set_input(ins[i]), in[i] = ins[i];
    *fa_node = NULL;
    struct ggml_tensor *x = ggml_conv_2d(c, v->patch0, raw, ps, ps, 0, 0, 1, 1);
    x = ggml_cont(c, ggml_transpose(c, ggml_reshape_3d(c, x, np, E, 1)));
    x = ggml_add(c, x, v->patch_b);
    x = ggml_add(c, x, ggml_get_rows(c, v->pos_embd, pos));
    x = ggml_reshape_2d(c, x, E, np);
    for (int il = 0; il < f->n_layer; il++) {
        const vlayer_t *L = &v->layers[il];
        struct ggml_tensor *cur = layer_norm(c, x, L->ln1_w, L->ln1_b, f->eps);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->q_w, cur), L->q_b), dh, nh, np);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->k_w, cur), L->k_b), dh, nh, np);
        struct ggml_tensor *vv = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, L->v_w, cur), L->v_b), dh, nh, np);
        struct ggml_tensor *att = attend(c, gf, q, k, vv, 1.0f / sqrtf((float)dh), flash, fa_node);
        att = ggml_add(c, ggml_mul_mat(c, L->o_w, att), L->o_b);
        x = ggml_add(c, att, x);
        cur = layer_norm(c, x, L->ln2_w, L->ln2_b, f->eps);
        cur = ggml_add(c, ggml_mul_mat(c, L->up_w, cur), L->up_b);
        cur = f->quick_gelu ? ggml_gelu_quick(c, cur) : ggml_gelu(c, cur);
        cur = ggml_format_name(ggml_add(c, ggml_mul_mat(c, L->down_w, cur), L->down_b), "ffn_out-%d", il);
        x = ggml_format_name(ggml_add(c, x, cur), "layer_out-%d", il);
    }
    if (v->post_w) x = layer_norm(c, x, v->post_w, v->post_b, f->eps);
    struct ggml_tensor *kv = ggml_mul_mat(c, v->rs_kv, x);
    struct ggml_tensor *q = layer_norm(c, v->rs_query, v->rs_lnq_w, v->rs_lnq_b, f->eps);
    kv = layer_norm(c, kv, v->rs_lnkv_w, v->rs_lnkv_b, f->eps);
    struct ggml_tensor *omega_b = ggml_repeat_4d(c, omega, P / 4, np, 1, 1);
    struct ggml_tensor *tx = ggml_mul(c, omega_b, pos_w), *ty = ggml_mul(c, omega_b, pos_h);
    struct ggml_tensor *pe = ggml_concat(c, ggml_concat(c, ggml_sin(c, tx), ggml_cos(c, tx), 0), ggml_concat(c, ggml_sin(c, ty), ggml_cos(c, ty), 0), 0);
    struct ggml_tensor *k = ggml_add(c, kv, pe);
    const int rh = P / 128, nq = f->query_num;
    struct ggml_tensor *Q = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, v->rs_q_w, q), v->rs_q_b), 128, rh, nq);
    struct ggml_tensor *K = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, v->rs_k_w, k), v->rs_k_b), 128, rh, np);
    struct ggml_tensor *V = ggml_reshape_3d(c, ggml_add(c, ggml_mul_mat(c, v->rs_v_w, kv), v->rs_v_b), 128, rh, np);
    struct ggml_tensor *r = attend(c, gf, Q, K, V, 1.0f / sqrtf(128.0f), flash, NULL);
    r = ggml_set_name(ggml_add(c, ggml_mul_mat(c, v->rs_o_w, r), v->rs_o_b), "resampler_attn_out");
    r = layer_norm(c, r, v->rs_lnpost_w, v->rs_lnpost_b, f->eps);
    r = ggml_mul_mat(c, v->rs_proj, r);
    ggml_set_name(r, "picture_embd");
    ggml_set_output(r);
    ggml_build_forward_expand(gf, r);
    return r;
}

static int encode_minicpmv(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, pw = p->width / ps, ph = p->height / ps, np = pw * ph, P = f->n_out;
    if (!p->pixels || pw < 1 || ph < 1) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *in[5] = {0}, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_minicpmv(v, c, gf, p->width, p->height, flash, in, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(in[0], p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *pos = malloc(sizeof(int32_t) * (size_t)np);
    float *hw = malloc(sizeof(float) * (size_t)np * 2), *om = malloc(sizeof(float) * (size_t)(P / 4));
    for (int i = 0, id = 0; i < ph; i++)
        for (int j = 0; j < pw; j++) pos[id++] = (int)floor(70.0 * i / ph) * 70 + (int)floor(70.0 * j / pw);
    for (int i = 0; i < np; i++) hw[i] = (float)(i / pw), hw[np + i] = (float)(i % pw);
    for (int i = 0; i < P / 4; i++) om[i] = 1.0f / powf(10000.0f, (float)i / (float)(P / 4));
    ggml_backend_tensor_set(in[1], pos, 0, sizeof(int32_t) * (size_t)np);
    ggml_backend_tensor_set(in[2], om, 0, sizeof(float) * (size_t)(P / 4));
    ggml_backend_tensor_set(in[3], hw, 0, sizeof(float) * (size_t)np);
    ggml_backend_tensor_set(in[4], hw + np, 0, sizeof(float) * (size_t)np);
    free(pos), free(hw), free(om);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)P * (size_t)f->query_num);
    ggml_free(c);
    return 0;
}

static int encode_llava(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    if (p->width != f->image_size || p->height != f->image_size || !p->pixels) { say(why, why_len, "the picture is not sized for its picture part"); return -1; }
    const int np = (p->width / f->patch_size) * (p->height / f->patch_size);
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *pos = NULL, *rows = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_llava(v, c, gf, p->width, p->height, flash, &raw, &pos, &rows, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    const int has_cls = v->cls != NULL, n_pos = np + has_cls;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n_pos + np)), *rw = ids + n_pos;
    for (int i = 0; i < n_pos; i++) ids[i] = i;
    for (int i = 0; i < np; i++) rw[i] = i + has_cls;
    const int parts = p->parts > 1 ? p->parts : 1;
    const size_t px = (size_t)p->width * p->height * 3;
    for (int k = 0; k < parts; k++) {
        ggml_backend_tensor_set(raw, p->pixels + (size_t)k * px, 0, sizeof(float) * px);
        ggml_backend_tensor_set(pos, ids, 0, sizeof(int32_t) * (size_t)n_pos);
        ggml_backend_tensor_set(rows, rw, 0, sizeof(int32_t) * (size_t)np);
        const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
        if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); free(ids); ggml_free(c); return -1; }
        ggml_backend_tensor_get(emb, out + (size_t)k * f->n_out * np, 0, sizeof(float) * (size_t)f->n_out * (size_t)np);
    }
    free(ids);
    ggml_free(c);
    return 0;
}

static int encode_gemma3(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    const ag_vision_facts *f = &v->f;
    if (p->width != f->image_size || p->height != f->image_size || !p->pixels) { say(why, why_len, "the picture is not sized for its picture part"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build_gemma3(v, c, gf, p->width, p->height, flash, &raw, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    ggml_backend_sched_set_eval_callback(v->sched, getenv("AG_TRACE_VISION") ? vision_trace : NULL, NULL);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(p->nx * p->ny));
    ggml_free(c);
    return 0;
}

int ag_vision_encode(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len) {
    if (v->f.kind == AG_VISION_GEMMA4UV) return encode_gemma4uv(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_GEMMA3) return encode_gemma3(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_LLAVA) return encode_llava(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_QWEN25VL) return encode_qwen25vl(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_MINICPMV) return encode_minicpmv(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_GLM4V) return encode_glm4v(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_LFM2) return encode_lfm2(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_LFM3VL) return encode_lfm3vl(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_NEMOTRON) return encode_nemotron(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_DEEPSEEKOCR) return encode_dsocr(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_GEMMA3NV) return encode_gemma3nv(v, p, out, why, why_len);
    if (v->f.kind == AG_VISION_GEMMA4V) return encode_gemma4v(v, p, out, why, why_len);
    const ag_vision_facts *f = &v->f;
    const int ps = f->patch_size, px = p->width / ps, py = p->height / ps, np = px * py;
    if (p->width % (ps * 2) || p->height % (ps * 2) || !p->pixels) { say(why, why_len, "the picture is not sized for the tower"); return -1; }
    struct ggml_init_params ip = {ggml_tensor_overhead() * VISION_GRAPH_NODES + ggml_graph_overhead_custom(VISION_GRAPH_NODES, false), NULL, true};
    struct ggml_context *c = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *raw = NULL, *pos = NULL, *fa = NULL, *emb = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        const int flash = v->flash != 0;
        c = ggml_init(ip);
        gf = ggml_new_graph_custom(c, VISION_GRAPH_NODES, false);
        emb = build(v, c, gf, p->width, p->height, flash, &raw, &pos, &fa);
        if (flash && v->flash < 0) v->flash = fa && ggml_backend_supports_op(v->m->card, fa) ? 1 : 0;
        if (flash && !v->flash) { ggml_free(c); continue; }
        break;
    }
    ggml_backend_sched_reset(v->sched);
    if (!ggml_backend_sched_alloc_graph(v->sched, gf)) {
        say(why, why_len, "the card has no room to read a picture of %d x %d", p->width, p->height);
        ggml_free(c);
        return -1;
    }
    ggml_backend_tensor_set(raw, p->pixels, 0, sizeof(float) * (size_t)p->width * p->height * 3);
    int32_t *positions = malloc(sizeof(int32_t) * (size_t)np * 4);
    int ptr = 0;
    for (int ty = 0; ty < py / 2; ty++)
        for (int tx = 0; tx < px / 2; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    const int y = ty * 2 + dy, x = tx * 2 + dx;
                    positions[ptr] = y, positions[np + ptr] = x, positions[2 * np + ptr] = y, positions[3 * np + ptr] = x;
                    ptr++;
                }
    ggml_backend_tensor_set(pos, positions, 0, sizeof(int32_t) * (size_t)np * 4);
    free(positions);
    const enum ggml_status st = ggml_backend_sched_graph_compute(v->sched, gf);
    if (st != GGML_STATUS_SUCCESS) { say(why, why_len, "the picture's pass failed (%d)", (int)st); ggml_free(c); return -1; }
    ggml_backend_tensor_get(emb, out, 0, sizeof(float) * (size_t)f->n_out * (size_t)(np / 4));
    ggml_free(c);
    return 0;
}
