#define _GNU_SOURCE
#include "known.h"
#include "aigearbox/separate.h"

#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "separate_torch.h"
#include "torch_module.h"

#define SIX "5c90dfd2-34c22ccb.th"

const char *ag_separate_family_of(const char *path) {
    const void *was;
    if (ag_known("separates", path, &was)) return was;
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return NULL;
    static const char NEEDLE[] = "demucs.htdemucs\nHTDemucs";
    char *b = malloc(1 << 20);
    const size_t n = b ? fread(b, 1, 1 << 20, f) : 0;
    fclose(f);
    const int is = n > 4 && b[0] == 'P' && b[1] == 'K' && memmem(b, n, NEEDLE, sizeof(NEEDLE) - 1) != NULL;
    free(b);
    return ag_keep("separates", path, is ? "demucs" : NULL);
}

const char *const *ag_separate_companions(const char *family) {
    static const char *const DEMUCS[] = {"dl.fbaipublicfiles.com/demucs/hybrid_transformer/" SIX, NULL};
    return family && !strcmp(family, "demucs") ? DEMUCS : NULL;
}

struct ag_separator {
    agt_demucs *d;
    agt_demucs_close_fn close;
    agt_demucs_parts_fn parts;
    agt_demucs_separate_fn separate;
    size_t card_bytes;
};

ag_separator *ag_separator_open(const char *path, const char *companions, int card, char *why, size_t why_len) {
    if (!ag_separate_family_of(path)) { snprintf(why, why_len, "%s is not a Demucs model", path); return NULL; }
    char home[1024], six[4400] = "", programs[1200];
    agt_demucs_open_fn open = (agt_demucs_open_fn)ag_torch_symbol("agt_demucs_open", home, sizeof(home), why, why_len);
    if (!open) return NULL;
    if (companions && *companions) {
        snprintf(six, sizeof(six), "%s/" SIX, companions);
        if (access(six, R_OK) != 0) six[0] = 0;
    }
    snprintf(programs, sizeof(programs), "%s/pytorch/demucs", home);
    ag_torch_ram_ask();
    agt_demucs *d = open(path, six, programs, card, why, why_len);
    if (!d) return NULL;
    ag_separator *s = calloc(1, sizeof(*s));
    s->d = d;
    s->close = (agt_demucs_close_fn)ag_torch_symbol("agt_demucs_close", NULL, 0, why, why_len);
    s->parts = (agt_demucs_parts_fn)ag_torch_symbol("agt_demucs_parts", NULL, 0, why, why_len);
    s->separate = (agt_demucs_separate_fn)ag_torch_symbol("agt_demucs_separate", NULL, 0, why, why_len);
    agt_demucs_card_bytes_fn cb = (agt_demucs_card_bytes_fn)ag_torch_symbol("agt_demucs_card_bytes", NULL, 0, why, why_len);
    s->card_bytes = cb ? cb(d) : 0;
    if (!s->close || !s->parts || !s->separate) { free(s); return NULL; }
    return s;
}

void ag_separator_close(ag_separator *s) {
    if (!s) return;
    s->close(s->d);
    free(s);
}

size_t ag_separator_card_bytes(const ag_separator *s) { return s ? s->card_bytes : 0; }

const char *ag_separator_parts(ag_separator *s, int six) { return s ? s->parts(s->d, six) : ""; }

int ag_separate(ag_separator *s, int six, const float *song, int n, float **out, int *n_parts, char *why, size_t why_len) {
    return s->separate(s->d, six, song, n, out, n_parts, why, why_len);
}
