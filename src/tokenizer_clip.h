#ifndef AIGEARBOX_TOKENIZER_CLIP_H
#define AIGEARBOX_TOKENIZER_CLIP_H

#include <stddef.h>
#include <stdint.h>

typedef struct ag_clip_tok ag_clip_tok;

ag_clip_tok *ag_clip_tok_open(const char *vocab_json, const char *merges_txt, char *why, size_t why_len);
void ag_clip_tok_close(ag_clip_tok *t);

int ag_clip_tokenize(const ag_clip_tok *t, const char *text, int32_t *ids, int len, char *why, size_t why_len);

#endif
