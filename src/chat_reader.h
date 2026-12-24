#ifndef AIGEARBOX_CHAT_READER_H
#define AIGEARBOX_CHAT_READER_H

#include "peg.h"

enum { AG_READ_REASONING = 1, AG_READ_CONTENT = 2 };
typedef int (*ag_reader_emit)(int kind, const char *s, size_t n, void *ud);

typedef struct ag_reader ag_reader;
ag_reader *ag_reader_new(const peg_arena *A, int format, int stream, const char *gen, size_t gen_len, const int32_t *gen_tokens,
                         int continued, int think_nl, const char *const *stops, const size_t *stop_len, int n_stops, char *why, size_t why_len);
struct ag_oparser;
struct jarena;
ag_reader *ag_reader_new_ollama(struct ag_oparser *p, struct jarena *pa, int stream, const char *const *stops, const size_t *stop_len,
                                int n_stops);
int ag_reader_token(ag_reader *r, int32_t tok, const char *piece, size_t n, int is_eog, ag_reader_emit emit, void *ud, char *why,
                    size_t why_len);
int ag_reader_finish(ag_reader *r, ag_reader_emit emit, void *ud, char *why, size_t why_len);
struct ag_direct;
void ag_reader_direct(ag_reader *r, struct ag_direct *d);
const pc_msg *ag_reader_msg(const ag_reader *r);
void ag_reader_free(ag_reader *r);

#endif
