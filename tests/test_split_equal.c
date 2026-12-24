#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/model.h"

static int failures = 0;

static int sequential = 1;

static void expect(const char *what, const int *slot, int n, int n_ubatch, const char *want_shape, const int *want_ends) {
    ag_split *out = malloc(sizeof(ag_split) * 64);
    int *order = malloc(sizeof(int) * (size_t)n);
    const int made = ag_split_equal(slot, n, n_ubatch, sequential, out, 64, order);
    char got[512] = "";
    int ok = made > 0;
    for (int k = 0; k < made; k++) {
        char one[64];
        snprintf(one, sizeof(one), "%s%d:%d:%d", k ? "|" : "", out[k].s0, out[k].n_seqs, out[k].n_seq_tokens);
        if (!sequential && out[k].n_seqs > 1) {
            char who[32] = "";
            for (int q = 0; q < out[k].n_seqs && strlen(who) < 24; q++) { char w[8]; snprintf(w, sizeof(w), "%s%d", q ? "," : "", out[k].seqs[q]); strcat(who, w); }
            strncat(one, "(", sizeof(one) - strlen(one) - 1); strncat(one, who, sizeof(one) - strlen(one) - 1); strncat(one, ")", sizeof(one) - strlen(one) - 1);
        }
        strcat(got, one);
        const int last = out[k].n_seqs * out[k].n_seq_tokens - 1;
        if (want_ends && (out[k].idx[0] != want_ends[2 * k] || out[k].idx[last] != want_ends[2 * k + 1])) ok = 0;
    }
    ok = ok && strcmp(got, want_shape) == 0;
    printf("%s %s: %s\n", ok ? "PASS" : "FAIL", what, got);
    failures += !ok;
    free(out), free(order);
}

int main(void) {
    int a[1200];
    for (int i = 0; i < 20; i++) a[i] = 0;
    expect("one slot's prompt of 20", a, 20, 512, "0:1:20", (int[]){0, 19});

    for (int i = 0; i < 16; i++) a[i] = 0;
    for (int i = 16; i < 30; i++) a[i] = 1;
    expect("slot 0's 16 prompt tokens then slot 1's 14: 2 x 14, then slot 0's last 2", a, 30, 512, "0:2:14|0:1:2", (int[]){0, 29, 14, 15});

    expect("two slots' next tokens, 0 then 1: one pass of 2 x 1", (int[]){0, 1}, 2, 512, "0:2:1", (int[]){0, 1});
    expect("slot 1's token before slot 0's: two passes, 1 then 0", (int[]){1, 0}, 2, 512, "1:1:1|0:1:1", (int[]){0, 0, 1, 1});

    a[0] = 0;
    for (int i = 1; i < 11; i++) a[i] = 1;
    expect("slot 0's next token, then slot 1's 10 prompt tokens: 2 x 1, then 1 x 9", a, 11, 512, "0:2:1|1:1:9", (int[]){0, 1, 2, 10});

    for (int i = 0; i < 600; i++) a[i] = 0;
    expect("600 of one slot: 512, then 88", a, 600, 512, "0:1:512|0:1:88", (int[]){0, 511, 512, 599});

    static int big[6000];
    for (int i = 0; i < 5000; i++) big[i] = 0;
    expect("5000 of one slot at 4096: 4096, then 904", big, 5000, 4096, "0:1:4096|0:1:904", (int[]){0, 4095, 4096, 4999});
    for (int i = 0; i < 3000; i++) big[i] = 0;
    for (int i = 3000; i < 6000; i++) big[i] = 1;
    expect("3000 of each of two slots at 4096: 2 x 2048, then 2 x 952", big, 6000, 4096, "0:2:2048|0:2:952", (int[]){0, 5047, 2048, 5999});

    for (int i = 0; i < 300; i++) a[i] = 0;
    for (int i = 300; i < 600; i++) a[i] = 1;
    expect("300 of each of two slots: 2 x 256, then 2 x 44", a, 600, 512, "0:2:256|0:2:44", (int[]){0, 555, 256, 599});

    for (int i = 0; i < 5; i++) a[i] = 0;
    for (int i = 5; i < 10; i++) a[i] = 2;
    expect("slots 0 and 2, not consecutive: a pass each", a, 10, 512, "0:1:5|2:1:5", (int[]){0, 4, 5, 9});

    for (int i = 0; i < 4; i++) a[i] = 3 - (i % 4);
    expect("slots 3, 2, 1, 0 one token each: four passes", (int[]){3, 2, 1, 0}, 4, 512, "3:1:1|2:1:1|1:1:1|0:1:1", NULL);
    expect("slots 0, 2, 1, 3: 0 and 1 together, then 2 and 3", (int[]){0, 2, 1, 3}, 4, 512, "0:2:1|2:2:1", (int[]){0, 2, 1, 3});

    sequential = 0;
    expect("pool: slots 0 and 2 together", (int[]){0, 0, 2, 2}, 4, 512, "0:2:2(0,2)", (int[]){0, 3});
    expect("pool: slot 1's token before slot 0's: one pass, 1 then 0", (int[]){1, 0}, 2, 512, "1:2:1(1,0)", (int[]){0, 1});
    expect("pool: slots 3, 2, 1, 0 one token each: one pass in that order", (int[]){3, 2, 1, 0}, 4, 512, "3:4:1(3,2,1,0)", NULL);
    for (int i = 0; i < 16; i++) a[i] = 0;
    for (int i = 16; i < 30; i++) a[i] = 1;
    expect("pool: slot 0's 16 then slot 1's 14: as sequential", a, 30, 512, "0:2:14(0,1)|0:1:2", (int[]){0, 29, 14, 15});

    printf("%s\n", failures ? "SOME FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
