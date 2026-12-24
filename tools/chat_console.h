#ifndef AIGEARBOX_CHAT_CONSOLE_H
#define AIGEARBOX_CHAT_CONSOLE_H

#include "aigearbox/model.h"

typedef struct {
    char model[1024];
    ag_placement placement;
    int card, n_ctx, n_threads;
    int keep_split, n_layers_experts_in_memory;
    int think;
    float temp;
    char system[4096];
    char models[4096];
    int max_words;
} ag_console_config;

int ag_console_chat(const ag_console_config *cfg);

#endif
