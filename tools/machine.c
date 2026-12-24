#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aigearbox/model.h"
#include "library.h"
#include "machine.h"

#define GiB(x) ((double)(x) / (1 << 30))

static void json_text(const char *s) {
    putchar('"');
    for (; *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c == '\n') printf("\\n");
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static const char *placement_name(ag_placement p) { return p == AG_PLACE_CARD ? "card" : p == AG_PLACE_CARD_MEMORY ? "memory" : "nvme"; }
static const char *placement_words(ag_placement p) {
    return p == AG_PLACE_CARD ? "the card" : p == AG_PLACE_CARD_MEMORY ? "card and memory" : "card, memory and NVMe";
}

static void tops_read(const char *path, const ag_card *cards, int n, double *tops) {
    for (int i = 0; i < n; i++) tops[i] = -1;
    FILE *f = path ? fopen(path, "r") : NULL;
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char *t1 = strchr(line, '\t'), *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
        if (!t2) continue;
        *t1 = 0, *t2 = 0;
        const int i = atoi(line);
        if (i >= 0 && i < n && !strcmp(t1 + 1, cards[i].description)) tops[i] = atof(t2 + 1);
    }
    fclose(f);
}

int ag_cli_cards(int argc, char **argv) {
    int json = 0, measure = 0;
    const char *tops_file = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--measure")) measure = 1;
        else if (!strcmp(argv[i], "--tops") && i + 1 < argc) tops_file = argv[++i];
        else { fprintf(stderr, "aigearbox cards [--json] [--measure] [--tops <file>]: %s is not one of its options\n", argv[i]); return 2; }
    }
    ag_card cards[16];
    const int n = ag_cards(cards, 16);
    double tops[16];
    if (measure) {
        FILE *f = tops_file ? fopen(tops_file, "w") : NULL;
        for (int i = 0; i < n && i < 16; i++) {
            if (ag_card_tops(i, &tops[i]) != 0) tops[i] = -1;
            else if (f) fprintf(f, "%d\t%s\t%.2f\n", i, cards[i].description, tops[i]);
        }
        if (f) fclose(f);
    } else tops_read(tops_file, cards, n < 16 ? n : 16, tops);
    size_t mt = 0, ma = 0;
    const int have_mem = ag_memory(&mt, &ma) == 0;
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (json) {
        printf("{\"cards\": [");
        for (int i = 0; i < n && i < 16; i++) {
            printf("%s{\"index\": %d, \"name\": ", i ? ", " : "", i);
            json_text(cards[i].name);
            printf(", \"description\": ");
            json_text(cards[i].description);
            printf(", \"memory_total\": %zu, \"memory_free\": %zu, \"compute\": \"%d.%d\", \"sms\": %d, \"sm_step\": %d, \"driver\": ", cards[i].memory_total,
                   cards[i].memory_free, cards[i].compute_major, cards[i].compute_minor, cards[i].sms, cards[i].sm_step);
            json_text(cards[i].driver);
            if (tops[i] >= 0) printf(", \"tops\": %.2f", tops[i]);
            printf("}");
        }
        printf("], \"memory\": {\"total\": %zu, \"available\": %zu}, \"cpus\": %ld}\n", have_mem ? mt : 0, have_mem ? ma : 0, cpus);
        return 0;
    }
    if (!n) printf("no card: the engine runs a model on a card, never the CPU alone (ruling 14)\n");
    for (int i = 0; i < n && i < 16; i++)
        printf("card %d: %s (%s), %.2f GiB of which %.2f free, compute %d.%d, %d SMs (shared in steps of %d), CUDA driver %s\n", i,
               cards[i].description, cards[i].name, GiB(cards[i].memory_total), GiB(cards[i].memory_free), cards[i].compute_major,
               cards[i].compute_minor, cards[i].sms, cards[i].sm_step, cards[i].driver[0] ? cards[i].driver : "unknown");
    for (int i = 0; i < n && i < 16; i++)
        if (tops[i] >= 0) printf("card %d: %.1f TOPS (a half-precision matrix product, measured)\n", i, tops[i]);
    if (have_mem) printf("memory: %.2f GiB of which %.2f available\n", GiB(mt), GiB(ma));
    printf("CPUs: %ld\n", cpus);
    return 0;
}

typedef struct {
    char model[4096], models[4096], file[4096], from[16], remote[4200], tmp[256];
    ag_placement placement;
    int placement_set, n_ctx, n_slots, card, json, download_in_fit;
    ag_remote_head head;
} args_t;

static int read_remote(args_t *a) {
    if (!strcmp(a->from, "hf") || !strcmp(a->from, "huggingface"))
        snprintf(a->remote, sizeof(a->remote), "%s%s", strncmp(a->model, "hf.co/", 6) ? "hf.co/" : "", a->model);
    else snprintf(a->remote, sizeof(a->remote), "%s", a->model);
    const char *td = getenv("TMPDIR");
    snprintf(a->tmp, sizeof(a->tmp), "%s/aigearbox-check-XXXXXX.gguf", td && *td ? td : "/tmp");
    const int fd = mkstemps(a->tmp, 5);
    if (fd < 0) { a->tmp[0] = 0; fprintf(stderr, "aigearbox: no room for the check's file in %s\n", td && *td ? td : "/tmp"); return 1; }
    close(fd);
    char why[1024];
    if (ag_library_remote_head(a->remote, a->tmp, &a->head, why, sizeof(why)) != 0) {
        if (a->json) { printf("{\"error\": "); json_text(why); printf("}\n"); }
        else fprintf(stderr, "aigearbox: %s\n", why);
        ag_library_remote_drop(a->tmp);
        a->tmp[0] = 0;
        return 1;
    }
    snprintf(a->file, sizeof(a->file), "%s", a->tmp);
    return 0;
}

static void say_download(const args_t *a) {
    if (!a->tmp[0]) return;
    const int hf = !strncmp(a->remote, "hf.co/", 6);
    if (a->json) {
        printf("\"download\": {\"from\": \"%s\", \"name\": ", hf ? "hf" : "ollama");
        json_text(a->remote);
        printf(", \"bytes\": %lld, \"model_bytes\": %lld, \"projector_bytes\": %lld, \"header_read\": %lld}, ", a->head.total_bytes,
               a->head.model_bytes, a->head.projector_bytes, a->head.header_bytes);
        return;
    }
    printf("%s %s, not downloaded: %.2f GiB to download (its picture part %.2f), checked from its first %.1f MiB\n",
           hf ? "Hugging Face's" : "Ollama's", a->remote, GiB(a->head.total_bytes), GiB(a->head.projector_bytes),
           (double)a->head.header_bytes / (1 << 20));
}

static int read_args(int argc, char **argv, args_t *a) {
    memset(a, 0, sizeof(*a));
    if (argc < 3 || !strncmp(argv[2], "--", 2)) return -1;
    snprintf(a->model, sizeof(a->model), "%s", argv[2]);
    const char *mp = getenv("AIGEARBOX_MODELS");
    if (mp && *mp) snprintf(a->models, sizeof(a->models), "%s", mp);
    a->placement = AG_PLACE_CARD_MEMORY;
    a->n_ctx = 4096;
    a->n_slots = 1;
    for (int i = 3; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(k, "--json")) { a->json = 1; continue; }
        if (!v) return -1;
        if (!strcmp(k, "--models")) snprintf(a->models, sizeof(a->models), "%s", v);
        else if (!strcmp(k, "--placement")) {
            a->placement = !strcmp(v, "card") ? AG_PLACE_CARD : !strcmp(v, "nvme") ? AG_PLACE_CARD_MEMORY_NVME : AG_PLACE_CARD_MEMORY;
            a->placement_set = 1;
        } else if (!strcmp(k, "--ctx")) a->n_ctx = atoi(v);
        else if (!strcmp(k, "--slots")) a->n_slots = atoi(v);
        else if (!strcmp(k, "--card")) a->card = atoi(v);
        else if (!strcmp(k, "--from")) {
            if (strcmp(v, "ollama") && strcmp(v, "hf") && strcmp(v, "huggingface")) return -1;
            snprintf(a->from, sizeof(a->from), "%s", v);
        } else return -1;
        i++;
    }
    snprintf(a->file, sizeof(a->file), "%s", a->model);
    if (a->from[0]) return read_remote(a) ? 1 : 0;
    if (access(a->file, R_OK) != 0 && a->models[0]) {
        char why[512];
        ag_entry e;
        ag_library *lib = ag_library_open(a->models, why, sizeof(why));
        if (lib && ag_library_find(lib, a->model, &e) == 0) {
            snprintf(a->file, sizeof(a->file), "%s", e.file);
            if (e.n_ctx > 0 && a->n_ctx == 4096) a->n_ctx = e.n_ctx;
        }
        if (lib) ag_library_close(lib);
    }
    if (access(a->file, R_OK) != 0 && !strncmp(a->model, "hf.co/", 6)) return read_remote(a) ? 1 : 0;
    return 0;
}

static void say_unknown(const args_t *a) {
    if (a->json) {
        printf("{\"error\": ");
        char w[8448];
        snprintf(w, sizeof(w), "no model called %s%s%s", a->model, a->models[0] ? " in " : "", a->models);
        json_text(w);
        printf("}\n");
    } else {
        fprintf(stderr, "aigearbox: no model called %s%s%s\n", a->model, a->models[0] ? " in " : "", a->models);
    }
}

static int check_one(ag_model *m, const args_t *a, int card, ag_placement placement, ag_place *pl, char *why, size_t why_len) {
    memset(pl, 0, sizeof(*pl));
    pl->card = card;
    pl->placement = placement;
    pl->n_ctx = a->n_ctx;
    pl->n_slots = a->n_slots;
    pl->n_threads = 1;
    pl->check_only = 1;
    return ag_model_place(m, pl, why, why_len);
}

static void say_fit(const args_t *a, const ag_place *pl, int fits, const char *why, int card, ag_placement placement, const ag_card *c) {
    if (a->json) {
        printf("{");
        if (a->download_in_fit) say_download(a);
        printf("\"card\": %d, \"placement\": \"%s\", \"context_size\": %d, \"slots\": %d, \"fits\": %s", card, placement_name(placement),
               a->n_ctx, a->n_slots, fits ? "true" : "false");
        if (fits)
            printf(", \"layers_experts_in_memory\": %d, \"card_bytes\": %zu, \"memory_bytes\": %zu, \"card_free\": %zu, \"work_bytes\": %zu}",
                   pl->n_layers_experts_in_memory, pl->card_bytes, pl->memory_bytes, pl->card_free, pl->work_bytes);
        else {
            printf(", \"card_short\": %zu, \"why\": ", pl->card_short);
            json_text(why);
            printf("}");
        }
        return;
    }
    printf("on card %d (%s), placed %s, %d slot%s of %d tokens: ", card, c ? c->description : "?", placement_words(placement), a->n_slots,
           a->n_slots == 1 ? "" : "s", a->n_ctx);
    if (!fits) { printf("does not fit: %s\n", why); return; }
    printf("fits; %.2f GiB on the card (%.2f free), its largest pass's working memory %.2f", GiB(pl->card_bytes), GiB(pl->card_free),
           GiB(pl->work_bytes));
    if (pl->n_layers_experts_in_memory) printf("; %.2f GiB in memory, the first %d layers' experts", GiB(pl->memory_bytes), pl->n_layers_experts_in_memory);
    printf("\n");
}

int ag_cli_check(int argc, char **argv) {
    args_t a;
    const int ra = read_args(argc, argv, &a);
    if (ra != 0) return ra < 0 ? 2 : 1;
    char why[2048];
    ag_model *m = ag_model_open(a.file, why, sizeof(why));
    if (a.tmp[0]) ag_library_remote_drop(a.tmp);
    if (!m) {
        if (access(a.file, R_OK) != 0) say_unknown(&a);
        else if (a.json) { printf("{\"error\": "); json_text(why); printf("}\n"); }
        else fprintf(stderr, "aigearbox: %s\n", why);
        return 1;
    }
    ag_card cards[16];
    const int n = ag_cards(cards, 16);
    ag_place pl;
    const int fits = check_one(m, &a, a.card, a.placement, &pl, why, sizeof(why)) == 0;
    a.download_in_fit = a.json;
    if (!a.json) say_download(&a);
    say_fit(&a, &pl, fits, why, a.card, a.placement, a.card < n ? &cards[a.card] : NULL);
    if (a.json) printf("\n");
    ag_model_close(m);
    return 0;
}

int ag_cli_options(int argc, char **argv) {
    args_t a;
    const int ra = read_args(argc, argv, &a);
    if (ra != 0) return ra < 0 ? 2 : 1;
    char why[2048];
    ag_model *m = ag_model_open(a.file, why, sizeof(why));
    if (a.tmp[0]) ag_library_remote_drop(a.tmp);
    if (!m) {
        if (access(a.file, R_OK) != 0) say_unknown(&a);
        else if (a.json) { printf("{\"error\": "); json_text(why); printf("}\n"); }
        else fprintf(stderr, "aigearbox: %s\n", why);
        return 1;
    }
    ag_card cards[16];
    const int n = ag_cards(cards, 16);
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    const ag_placement all[3] = {AG_PLACE_CARD, AG_PLACE_CARD_MEMORY, AG_PLACE_CARD_MEMORY_NVME};
    if (a.json) printf("{");
    say_download(&a);
    if (a.json) printf("\"cards\": [");
    for (int c = 0; c < n && c < 16; c++) {
        if (a.json) printf("%s{\"index\": %d, \"placements\": [", c ? ", " : "", c);
        else printf("card %d (%s):\n", c, cards[c].description);
        for (int p = 0; p < 3; p++) {
            ag_place pl;
            const int fits = check_one(m, &a, c, all[p], &pl, why, sizeof(why)) == 0;
            if (a.json) { if (p) printf(", "); }
            else printf("  ");
            say_fit(&a, &pl, fits, why, c, all[p], &cards[c]);
        }
        if (a.json)
            printf("], \"card_sms\": {\"sms\": %d, \"step\": %d}}", cards[c].sms, cards[c].sm_step);
        else if (cards[c].sms)
            printf("  its own share of the card's %d SMs (card_sms: N in its settings), in steps of %d\n", cards[c].sms, cards[c].sm_step);
    }
    const char *shard = n >= 2 ? "two or more cards: sharding a model across them is ruling 12's, not built yet"
                               : "one card: no sharding across cards (it needs two or more)";
    if (a.json) {
        printf("], \"cpu_cores\": %ld, \"sharding\": ", cpus);
        json_text(shard);
        printf("}\n");
    } else {
        printf("its own CPU cores (cpu_cores: \"0-3\" in its settings), of the machine's %ld\n%s\n", cpus, shard);
    }
    ag_model_close(m);
    return 0;
}
