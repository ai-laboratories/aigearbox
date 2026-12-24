#ifndef AIGEARBOX_CARD_SHARE_H
#define AIGEARBOX_CARD_SHARE_H

#include <stddef.h>

int ag_card_share(int card, int sms, int *given, char *why, size_t why_len);

int ag_card_used(int card, size_t *used);
int ag_card_memory(int card, size_t *total, size_t *used);
int ag_card_bus(int card, char *bus, size_t n);
int ag_card_memory_bus(const char *bus, size_t *total, size_t *used);

int ag_card_facts(int card, int *cc_major, int *cc_minor, int *sms, int *sm_step, char *driver, size_t driver_len);

int ag_card_bandwidth(int card, double *bytes_per_second);

int ag_card_tops_int8(int card, double *tops);

int ag_card_count(void);

#endif
