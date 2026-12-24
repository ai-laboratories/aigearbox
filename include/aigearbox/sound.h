#ifndef AIGEARBOX_SOUND_H
#define AIGEARBOX_SOUND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int ag_ffmpeg_run(const unsigned char *b, size_t n, const char *const *args, unsigned char **out, size_t *out_len, char *err, size_t err_len,
                  char *why, size_t why_len);
int ag_ffmpeg_run_ex(const unsigned char *b, size_t n, const char *const *in_args, const char *const *args, const char *out_ext,
                     unsigned char **out, size_t *out_len, char *err, size_t err_len, char *why, size_t why_len);

typedef struct ag_ffmpeg_stream ag_ffmpeg_stream;
ag_ffmpeg_stream *ag_ffmpeg_open(const char *const *in_args, const char *const *args, const char *out_ext, int *missing, char *why,
                                 size_t why_len);
int ag_ffmpeg_write(ag_ffmpeg_stream *f, const void *b, size_t n);
int ag_ffmpeg_close(ag_ffmpeg_stream *f, unsigned char **out, size_t *out_len, char *err, size_t err_len, char *why, size_t why_len);

int ag_sound_read(const unsigned char *bytes, size_t n, int rate, float **pcm, int *n_samples, char *why, size_t why_len);
int ag_sound_read_stereo(const unsigned char *bytes, size_t n, int rate, float **pcm, int *frames, char *why, size_t why_len);
int ag_sound_is_audio(const unsigned char *bytes, size_t n);

int ag_sound_write(const float *pcm, int n, int rate, const char *format, unsigned char **out, size_t *out_len, const char **content_type,
                   char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
