#ifndef AIGEARBOX_SPEAK_H
#define AIGEARBOX_SPEAK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_speak_ask {
    char voice[64];
    float speed;
    uint64_t seed;
    int no_noise;
    const char *dump;
    char language[64];
} ag_speak_ask;

typedef struct ag_spoken {
    float *pcm;
    int n, rate;
} ag_spoken;
void ag_spoken_free(ag_spoken *s);

unsigned char *ag_spoken_wav(const ag_spoken *s, size_t *len);

const char *ag_speak_test_text(const char *path);
const char *ag_speak_family_of(const char *path);
int ag_speak_companion(const char *path, const char *ns, const char *repo, const char *file, char *out, size_t out_len);
char *ag_speak_voices_of(const char *path, const char *companions);
char *ag_speak_voices_spoken(const char *path, const char *companions);
int ag_speak_voice_ok(const char *path, const char *companions, const char *voice, char *why, size_t why_len);
char *ag_speak_voices_made(const char *path, const char *companions);
int ag_speak_makes_voices(const char *path);
int ag_speak_fit_voice(const char *path, const unsigned char *rec, size_t n, double *until_s, double *all_s, char *why, size_t why_len);
int ag_speak_unmake_voice(const char *path, const char *companions, const char *name, char *why, size_t why_len);
int ag_speak_voice_export(const char *path, const char *companions, const char *name, char **out, size_t *n, char *why, size_t why_len);
int ag_speak_voice_import(const char *path, const char *companions, const char *name, const char *file, size_t n, char *why, size_t why_len);
int ag_speak_language_ok(const char *path, const char *language, char *why, size_t why_len);
const char *ag_speak_languages(const char *path);
const char *ag_speak_language_codes(const char *path);
int ag_speak_takes_language(const char *path);

typedef struct ag_speaker ag_speaker;

ag_speaker *ag_speaker_open(const char *path, const char *companions, int card, char *why, size_t why_len);
void ag_speaker_close(ag_speaker *s);
size_t ag_speaker_card_bytes(const ag_speaker *s);
const char *ag_speaker_family(const ag_speaker *s);
char *ag_speaker_voices(const ag_speaker *s);

int ag_speak_sounds(ag_speaker *s, const char *sounds, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len);

int ag_speak_text(ag_speaker *s, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len);

int ag_speak_make_voice(ag_speaker *s, const unsigned char *rec, size_t n, const char *name, const char *ref_text, int *frames, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
