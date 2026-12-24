#ifndef AIGEARBOX_AUDIO_H
#define AIGEARBOX_AUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { AG_AUDIO_GEMMA4A = 0, AG_AUDIO_LFM3A = 1, AG_AUDIO_CONFORMER = 2 };
typedef struct ag_audio_facts {
    int kind;
    int n_embd, n_layer, n_head, n_ff, n_out;
    int n_mel, n_ch;
    int sample_rate, n_fft, window, hop;
    int segment;
    const char *beg, *end;
    int n_head_kv, attn_window;
    float eps;
    int d1omni;
} ag_audio_facts;

int ag_audio_facts_of(const char *path, ag_audio_facts *f, char *why, size_t why_len);
size_t ag_audio_card_reserve(const ag_audio_facts *f);

static inline int ag_audio_segments(const ag_audio_facts *f, int n) { return n <= 0 ? 0 : (n + f->segment - 1) / f->segment; }
int ag_audio_frames(const ag_audio_facts *f, int n);
int ag_audio_tokens(const ag_audio_facts *f, int n);

typedef struct ag_sound_piece {
    float *samples;
    int n;
    uint64_t hash;
} ag_sound_piece;
void ag_sound_piece_free(ag_sound_piece *s);
int ag_sound_pieces(const ag_audio_facts *f, const float *samples, int n, ag_sound_piece **pieces, int *n_pieces, char *why, size_t why_len);

struct ag_model;
typedef struct ag_audio ag_audio;

ag_audio *ag_audio_open(const char *path, struct ag_model *m, char *why, size_t why_len);
void ag_audio_close(ag_audio *a);
const ag_audio_facts *ag_audio_facts_get(const ag_audio *a);
size_t ag_audio_card_bytes(const ag_audio *a);

int ag_audio_mel(ag_audio *a, const float *samples, int n, float *mel, char *why, size_t why_len);
int ag_audio_encode(ag_audio *a, const float *mel, int frames, float *out, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
