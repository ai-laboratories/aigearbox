#ifndef AIGEARBOX_VISION_H
#define AIGEARBOX_VISION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { AG_VISION_QWEN3VL = 0, AG_VISION_GEMMA4UV = 1, AG_VISION_GEMMA4V = 2, AG_VISION_GEMMA3 = 3, AG_VISION_LLAVA = 4, AG_VISION_QWEN25VL = 5, AG_VISION_MINICPMV = 6, AG_VISION_GLM4V = 7, AG_VISION_LFM2 = 8, AG_VISION_LFM3VL = 9, AG_VISION_NEMOTRON = 10, AG_VISION_DEEPSEEKOCR = 11, AG_VISION_GEMMA3NV = 12 };
typedef struct ag_vision_facts {
    int kind;
    int patch_size, merge, n_embd, n_layer, n_head, n_ff, n_out, n_pos_grid;
    int round_even;
    int n_deepstack;
    int noncausal_swa;
    int image_size;
    int bilinear, quick_gelu;
    unsigned char pad[3];
    const char *beg, *end;
    float eps, mean[3], std[3];
    long long min_pixels, max_pixels;
    int wa_pattern, window;
    int in_model;
    long long part_bytes;
    int n_pinpoints, pinpoints[64];
    int n_feature_layers, feature_layers[8];
    int query_num, max_slices;
    const char *slice_beg, *slice_end, *row_end;
    int pad_fit;
    int resize_mode;
    int min_tiles, max_tiles, tile_size;
    float tile_tolerance;
    const char *tile_word, *thumb_word;
    int ov_last;
    int n_head_kv;
    int proj_gelu_erf;
    int n_registers;
    int sam_embd, sam_layer, sam_head;
} ag_vision_facts;

int ag_vision_in_model_family(const char *family);

int ag_vision_facts_of(const char *path, ag_vision_facts *f, char *why, size_t why_len);
size_t ag_vision_card_reserve(const ag_vision_facts *f, long long file_bytes);

typedef struct ag_picture {
    int width, height, nx, ny;
    int plain;
    int parts;
    float *pixels;
    uint64_t hash;
    struct ag_picture *subs;
    int n_subs, grid_x;
} ag_picture;

int ag_picture_read(const ag_vision_facts *f, const unsigned char *bytes, size_t n, ag_picture *p, char *why, size_t why_len);

unsigned char *ag_picture_rgb(const unsigned char *bytes, size_t n, int *w, int *h, char *why, size_t why_len);
void ag_picture_free(ag_picture *p);
static inline int ag_picture_tokens(const ag_picture *p) { return p->nx * p->ny; }
static inline int ag_picture_positions(const ag_picture *p) { return p->plain ? p->nx * p->ny : p->nx > p->ny ? p->nx : p->ny; }

struct ag_model;
typedef struct ag_vision ag_vision;

ag_vision *ag_vision_open(const char *path, struct ag_model *m, char *why, size_t why_len);
void ag_vision_close(ag_vision *v);
const ag_vision_facts *ag_vision_facts_get(const ag_vision *v);
size_t ag_vision_card_bytes(const ag_vision *v);

int ag_vision_encode(ag_vision *v, const ag_picture *p, float *out, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
