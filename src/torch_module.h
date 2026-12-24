#ifndef AIGEARBOX_TORCH_MODULE_H
#define AIGEARBOX_TORCH_MODULE_H

#include <stddef.h>

void *ag_torch_symbol(const char *symbol, char *home, size_t home_len, char *why, size_t why_len);
int ag_torch_built_for(const char *family, const char *entry, int major, int minor);
void ag_torch_ram_ask(void);
size_t ag_torch_ram_took(void);

#endif
