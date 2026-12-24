#ifndef AIGEARBOX_OFFERS_H
#define AIGEARBOX_OFFERS_H

#include <stddef.h>

double ag_offer_card_gb(const char *name);

typedef struct { const char *from, *name; } ag_offer_build;
typedef struct {
    const char *model;
    const char *positions;
    int card_only;
    ag_offer_build builds[2];
    double card_gb;
    const char *torch, *torch_entry;
    int n_ctx;
} ag_offer;

extern const ag_offer AG_OFFERS[];
extern const size_t AG_N_OFFERS;

const char *ag_offer_title(const char *name);

int ag_offer_ctx(const char *title);

#endif
