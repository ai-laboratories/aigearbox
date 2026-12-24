#ifndef AIGEARBOX_AGENT_H
#define AIGEARBOX_AGENT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *base;
    const char *outputs;
    int with_b64;
} ag_agent_cfg;

int ag_agent_turn(const ag_agent_cfg *cfg, const char *messages_json, char **answer, char **files, char *why, size_t why_len);

int ag_agent_hear(const ag_agent_cfg *cfg, const char *path, char **text, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif

#endif
