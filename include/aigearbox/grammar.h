#ifndef AIGEARBOX_GRAMMAR_H
#define AIGEARBOX_GRAMMAR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ag_model;

typedef struct ag_grammar_vocab ag_grammar_vocab;
ag_grammar_vocab *ag_grammar_vocab_new(const struct ag_model *m);
void ag_grammar_vocab_free(ag_grammar_vocab *v);

typedef struct ag_grammar ag_grammar;

ag_grammar *ag_grammar_new(const ag_grammar_vocab *v, const char *gbnf, const char *root, int lazy, const char *const *patterns, size_t n_patterns,
                           const int32_t *trigger_tokens, size_t n_trigger_tokens, char *why, size_t why_len);
ag_grammar *ag_grammar_clone(const ag_grammar *g);
void ag_grammar_free(ag_grammar *g);

void ag_grammar_apply(const ag_grammar *g, const int32_t *ids, float *logits, size_t n);
int ag_grammar_takes(const ag_grammar *g, int32_t id);
int ag_grammar_accept(ag_grammar *g, int32_t id, char *why, size_t why_len);
int ag_grammar_accept_str(ag_grammar *g, const char *text, char *why, size_t why_len);
int ag_grammar_awaiting(const ag_grammar *g);

int ag_grammar_print(const ag_grammar_vocab *v, const char *gbnf, FILE *out, char *why, size_t why_len);

#ifdef __cplusplus
}
#endif
#endif
