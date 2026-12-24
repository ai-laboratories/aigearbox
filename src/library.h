#ifndef AIGEARBOX_LIBRARY_H
#define AIGEARBOX_LIBRARY_H

#include <stddef.h>

#include "jinja.h"

enum { AG_FD_TEMPERATURE = 1, AG_FD_TOP_P = 2, AG_FD_TOP_K = 4, AG_FD_MIN_P = 8, AG_FD_REPEAT_PENALTY = 16, AG_FD_PRESENCE_PENALTY = 32,
       AG_FD_FREQUENCY_PENALTY = 64, AG_FD_REPEAT_LAST_N = 128 };

typedef struct {
    const char *pattern;
    unsigned has;
    double temperature, top_p;
    int top_k;
    double min_p, repeat_penalty, presence_penalty;
} ag_family_defaults;
extern const ag_family_defaults ag_family_defaults_table[];
extern const int ag_family_defaults_n;
const ag_family_defaults *ag_library_family_of(const char *id);
extern const ag_family_defaults ag_family_defaults_thinking_table[];
extern const int ag_family_defaults_thinking_n;
const ag_family_defaults *ag_library_family_thinking_of(const ag_family_defaults *fd);

typedef struct ag_entry {
    char name[256];
    char source[16];
    char file[4096];
    char mmproj[4096];
    char mtp[4096];
    char backend[64];
    long long size;
    long long mtime, mtime_ns;
    char digest[80];
    int n_ctx;
    int cache_bits;
    int loops;
    int self_spec;
    int threads;
    char cpu_cores[256];
    int card_sms;
    unsigned has;
    double temperature, top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty;
    int top_k, repeat_last_n;
    char template_[256];
    char license_[256];
    char system_[256];
    char params_[256];
    char renderer[64], parser[64], capabilities[256], model_type[32];
    char from[256];
    char card_file[512];
    int slots;
    int placement;
    int card;
    int keep;
    int own_ctx;
    int no_pictures;
    long long card_bytes;
    char system_prompt[4096];
    char stopwords[1024];
    char template_card[512];
    char companions[4096];
} ag_entry;

typedef struct ag_library ag_library;

ag_library *ag_library_open(const char *dir, char *why, size_t why_len);
void ag_library_close(ag_library *l);
const char *ag_library_dir(const ag_library *l);

void ag_library_scan(ag_library *l);
void ag_library_add_file(ag_library *l, const char *name, const char *path);

int ag_library_count(ag_library *l);
int ag_library_get(ag_library *l, int i, ag_entry *out);
int ag_library_find(ag_library *l, const char *name, ag_entry *out);

typedef int (*ag_pull_line)(const char *json, size_t len, void *ud);
int ag_library_pull(ag_library *l, const char *name, ag_pull_line line, void *ud, char *why, size_t why_len);
typedef struct {
    long long model_bytes, projector_bytes, total_bytes, header_bytes;
    int n_parts;
    char part_path[16][512], part_hex[16][65];
    long long part_bytes[16];
    char proj_path[512];
} ag_remote_head;
int ag_library_remote_head(const char *name, const char *path, ag_remote_head *h, char *why, size_t why_len);
void ag_library_remote_drop(const char *path);
int ag_library_remote_projector(const char *name, const char *path, long long *bytes, char *why, size_t why_len);
void ag_library_remote_keep(const char *models);
int ag_library_card_write(ag_library *l, const char *name, const char *from, const jv *settings, char *why, size_t why_len);
int ag_library_card_drop(ag_library *l, const char *name, char *why, size_t why_len);
jv *ag_library_card_settings(ag_library *l, jarena *a, const char *name);
char *ag_library_template_text(ag_library *l, const ag_entry *e);

int ag_library_remove(ag_library *l, const char *name, char *why, size_t why_len);
int ag_library_copy(ag_library *l, const char *from, const char *to, char *why, size_t why_len);

char *ag_library_blob_text(ag_library *l, const char *digest);

#endif
