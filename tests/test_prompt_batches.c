#include <stdio.h>
#include <string.h>

#include "aigearbox/model.h"

static int failures = 0;

static void expect(const char *what, int n, const int *starts, int n_starts, const int *want, int n_want) {
    int got[64];
    const int made = ag_prompt_batches(n, starts, n_starts, got, 64);
    int ok = made == n_want;
    for (int i = 0; ok && i < made; i++) ok = got[i] == want[i];
    printf("%s %s: ends", ok ? "PASS" : "FAIL", what);
    for (int i = 0; i < made && i < 64; i++) printf(" %d", got[i]);
    printf("\n");
    failures += !ok;
}

int main(void) {
    expect("a 20-token prompt, 16 then 4 (the reference request's, the server's own passes)", 20, NULL, 0, (int[]){16, 20}, 2);
    expect("600 tokens: 84, then a full 512, then the last 4", 600, NULL, 0, (int[]){84, 596, 600}, 3);
    expect("3000 tokens: a full batch of 2048 first", 3000, NULL, 0, (int[]){2048, 2484, 2996, 3000}, 4);
    expect("5 tokens: 1 then 4", 5, NULL, 0, (int[]){1, 5}, 2);
    expect("4 tokens: one batch, nothing before the last 4", 4, NULL, 0, (int[]){4}, 1);
    expect("1 token", 1, NULL, 0, (int[]){1}, 1);
    expect("one user's message from the start: no break at 0", 20, (int[]){0}, 1, (int[]){16, 20}, 2);
    expect("three user's messages at 0, 30 and 60: a batch to each, then the last 4", 100, (int[]){0, 30, 60}, 3,
           (int[]){30, 60, 96, 100}, 4);
    expect("a user's message inside the last 4: the batch breaks there too", 100, (int[]){0, 98}, 2, (int[]){96, 98, 100}, 3);
    printf("%s\n", failures ? "SOME FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
