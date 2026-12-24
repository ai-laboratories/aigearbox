#include "library.h"

const ag_family_defaults ag_family_defaults_table[] = {
    {"qwen3.5", AG_FD_TEMPERATURE | AG_FD_TOP_P | AG_FD_TOP_K | AG_FD_MIN_P | AG_FD_REPEAT_PENALTY | AG_FD_PRESENCE_PENALTY, 0.7, 0.8, 20, 0.0, 1.0, 1.5},
};
const int ag_family_defaults_n = (int)(sizeof(ag_family_defaults_table) / sizeof(*ag_family_defaults_table));

const ag_family_defaults ag_family_defaults_thinking_table[] = {
    {"qwen3.5", AG_FD_TEMPERATURE | AG_FD_TOP_P | AG_FD_TOP_K | AG_FD_MIN_P | AG_FD_REPEAT_PENALTY | AG_FD_PRESENCE_PENALTY, 1.0, 0.95, 20, 0.0, 1.0, 1.5},
};
const int ag_family_defaults_thinking_n = (int)(sizeof(ag_family_defaults_thinking_table) / sizeof(*ag_family_defaults_thinking_table));
