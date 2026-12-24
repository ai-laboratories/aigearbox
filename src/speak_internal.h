#ifndef AIGEARBOX_SPEAK_INTERNAL_H
#define AIGEARBOX_SPEAK_INTERNAL_H

#include "aigearbox/speak.h"

typedef struct ag_speak_family {
    const char *name;
    int (*is_its)(const char *path);
    void *(*open)(const char *path, const char *companions, int card, char *why, size_t why_len);
    int (*speak_sounds)(void *m, const char *sounds, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len);
    int (*speak_text)(void *m, const char *text, const ag_speak_ask *ask, ag_spoken *out, char *why, size_t why_len);
    char *(*voices)(const void *m);
    char *(*voices_in)(const char *path, const char *companions);
    const char *(*voice_language)(const void *m, const char *voice);
    size_t (*card_bytes)(const void *m);
    void (*close)(void *m);
    const char *test_text;
    int (*make_voice)(void *m, const unsigned char *rec, size_t n, const char *name, const char *ref_text, int *frames, char *why, size_t why_len);
    int (*unmake_voice)(const char *path, const char *companions, const char *name, char *why, size_t why_len);
    char *(*voices_made)(const char *path, const char *companions);
    int (*language_ok)(const char *language, char *why, size_t why_len);
    const char *languages;
    const char *codes;
    int (*fit_voice)(const unsigned char *rec, size_t n, double *until_s, double *all_s, char *why, size_t why_len);
    int (*voice_export)(const char *path, const char *companions, const char *name, char **out, size_t *n, char *why, size_t why_len);
    int (*voice_import)(const char *path, const char *companions, const char *name, const char *file, size_t n, char *why, size_t why_len);
} ag_speak_family;

void ag_speak_dump(const char *dir, const char *name, const float *x, size_t n);

#endif
