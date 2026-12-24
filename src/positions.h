#ifndef AIGEARBOX_POSITIONS_H
#define AIGEARBOX_POSITIONS_H

#include <stddef.h>

#define AG_N_POSITIONS 10
extern const char *const AG_POSITIONS[AG_N_POSITIONS];

int ag_position_index(const char *name);
int ag_positions_read(const char *models, char out[AG_N_POSITIONS][256]);
int ag_positions_write(const char *models, char pos[AG_N_POSITIONS][256]);
long long ag_positions_stamp(const char *models);

typedef struct ag_library ag_library;
int ag_position_set(const char *models, ag_library *lib, const char *position, const char *model, char *why, size_t why_len);

#define AG_MAX_LINES 64
typedef struct { char position[32]; char model[256]; } ag_pos_line;
int ag_positions_lines(const char *models, ag_pos_line *out, int max);
int ag_position_custom_name(const char *name);
int ag_position_add(const char *models, ag_library *lib, const char *position, const char *model, int mosaic, char *why, size_t why_len);
int ag_position_drop(const char *models, const char *position, const char *model, char *why, size_t why_len);
const char *ag_model_kind(ag_library *lib, const char *model);

#endif
