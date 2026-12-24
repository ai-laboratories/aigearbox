#ifndef AIGEARBOX_HEAR_H
#define AIGEARBOX_HEAR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AG_HEAR_RATE 16000

typedef struct ag_hear_ask {
    char language[16];
    int translate;
    float temperature;
} ag_hear_ask;

typedef struct ag_heard_line {
    int64_t t0, t1;
    char *text;
    float no_speech;
} ag_heard_line;

typedef struct ag_heard {
    char language[16];
    double duration;
    int n;
    ag_heard_line *lines;
} ag_heard;
void ag_heard_free(ag_heard *h);

char *ag_heard_json(const ag_heard *h, size_t *len);
int ag_heard_from_json(const char *s, size_t n, ag_heard *h, char *why, size_t why_len);

const char *ag_hear_family_of(const char *path);
int ag_hear_family_test_samples(const char *family);
int ag_hear_family_language(const char *family, const char *code, char *list, size_t list_len);

typedef struct ag_hearer ag_hearer;

ag_hearer *ag_hearer_open(const char *path, int card, char *why, size_t why_len);
void ag_hearer_close(ag_hearer *h);
size_t ag_hearer_card_bytes(const ag_hearer *h);
const char *ag_hearer_family(const ag_hearer *h);

int ag_hear(ag_hearer *h, const float *pcm, int n, const ag_hear_ask *ask, ag_heard *out, char *why, size_t why_len);

int ag_hear_language(const char *asked, char code[16]);
const char *ag_hear_language_name(const char *code);

#ifdef __cplusplus
}
#endif
#endif
