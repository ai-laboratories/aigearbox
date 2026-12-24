#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "aigearbox/model.h"
#include "card_share.h"
#include "ggml.h"
#include "gguf.h"
#include "library.h"
#include "machine.h"
#include "model_internal.h"
#include "torch_module.h"
#include "offers.h"
#include "aigearbox/vision.h"
#include "aigearbox/audio.h"

typedef ag_offer_build build_t;
typedef ag_offer offer_t;
#define OFFERS AG_OFFERS

static const struct { const char *name, *words; int runs; } POSITIONS[] = {
    {"main", "thinking", 1}, {"internal", "thinking about the thinking", 1}, {"vision", "reading pictures", 1},
    {"classifier", "the Decision Model (checking policies)", 1}, {"stt", "hearing speech", 1}, {"tts", "speaking", 1},
    {"image", "making pictures", 1}, {"video", "making videos", 1}, {"music", "making music", 1},
    {"lipsync", "making a speaker's lips follow the words (ruling 50)", 1},
    {"separating", "separating a song into its parts (your own position, ruling 42)", 1}};

static int g_nvme;
#define MAX_FITS 5
#define USABLE_SECONDS 180

typedef struct { const unsigned char *p; size_t n; double sum; } sweep_t;

static void *sweep_main(void *ud) {
    sweep_t *s = ud;
    uint64_t acc = 0;
    const uint64_t *w = (const uint64_t *)s->p;
    for (size_t i = 0; i < s->n / 8; i++) acc += w[i];
    s->sum = (double)acc;
    return NULL;
}

static double memory_bandwidth(void) {
    const size_t n = (size_t)256 << 20;
    unsigned char *buf = malloc(n);
    if (!buf) return 0;
    memset(buf, 1, n);
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int t = cpus > 1 ? (int)((cpus + 1) / 2) : 1;
    if (t > 16) t = 16;
    pthread_t th[16];
    sweep_t sw[16];
    double best = 0;
    for (int round = 0; round < 8; round++) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int i = 0; i < t; i++) {
            sw[i].p = buf + n / (size_t)t * (size_t)i, sw[i].n = n / (size_t)t;
            pthread_create(&th[i], NULL, sweep_main, &sw[i]);
        }
        for (int i = 0; i < t; i++) pthread_join(th[i], NULL);
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double s = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
        if (s > 0 && (double)n / s > best) best = (double)n / s;
    }
    free(buf);
    return best;
}

typedef struct {
    int fits, placement_card, placement_nvme, ctx, layers_in_memory;
    int pictures;
    int pictures_left_off;
    size_t card_bytes, memory_bytes;
    size_t ram_bytes;
    double words_per_second;
    long long download;
    const offer_t *offer;
    char name[512], from[16], why[1024];
} fit_t;

static size_t g_reserve;

static int place_check_n(ag_model *m, ag_placement p, int ctx, int slots, ag_place *pl, char *why, size_t why_len) {
    memset(pl, 0, sizeof(*pl));
    pl->card = 0, pl->placement = p, pl->n_ctx = ctx, pl->n_slots = slots, pl->n_threads = 1, pl->check_only = 1;
    pl->card_reserve = g_reserve;
    return ag_model_place(m, pl, why, why_len);
}

static int place_check(ag_model *m, ag_placement p, int ctx, ag_place *pl, char *why, size_t why_len) {
    return place_check_n(m, p, ctx, 1, pl, why, why_len);
}

static double g_visit_secs;

static void bytes_per_word(const ag_model *m, int layers_in_memory, double *card, double *memory) {
    *card = *memory = 0;
    g_visit_secs = 0;
    const double share = m->hp.n_expert > 0 ? (double)m->hp.n_expert_used / (double)m->hp.n_expert : 1.0;
    int *visits = NULL, n_phys = 0;
    if (!strcmp(m->arch, "dory2") && m->layers) {
        for (int il = 0; il < m->hp.n_layer; il++)
            if (m->layers[il].phys + 1 > n_phys) n_phys = m->layers[il].phys + 1;
        visits = calloc((size_t)(n_phys > 0 ? n_phys : 1), sizeof(int));
        for (int il = 0; visits && il < m->hp.n_layer; il++) visits[m->layers[il].phys]++;
        g_visit_secs = (m->hp.n_layer - n_phys) * 0.000133;
    }
    for (struct ggml_tensor *t = ggml_get_first_tensor(m->meta); t; t = ggml_get_next_tensor(m->meta, t)) {
        const char *name = t->name;
        if (t == m->ple_table || !strcmp(name, "token_embd.weight")) continue;
        int layer = -1;
        sscanf(name, "blk.%d.", &layer);
        const double b = (double)ggml_nbytes(t) * (visits && layer >= 0 && layer < n_phys ? visits[layer] : 1);
        if (layer >= m->hp.n_layer) continue;
        if (!strstr(name, "_exps")) *card += b;
        else if (layer >= 0 && layer < layers_in_memory) *memory += b * share;
        else *card += b * share;
    }
    free(visits);
}

static double words_per_second(double card_bytes, double memory_bytes, double card_bw, double mem_bw) {
    const double secs = 0.002 + g_visit_secs + (card_bw > 0 ? card_bytes / (card_bw * 0.95) : 0) + (mem_bw > 0 ? memory_bytes / (mem_bw * 0.65) : 0);
    return 1.0 / secs;
}

static int fit_of(const offer_t *o, int vision, const ag_card *card, double card_bw, double mem_bw, size_t mem_avail, fit_t *f) {
    memset(f, 0, sizeof(*f));
    f->offer = o;
    const build_t *b = &o->builds[0];
    snprintf(f->name, sizeof(f->name), "%s", b->name);
    snprintf(f->from, sizeof(f->from), "%s", b->from);
    ag_remote_head h;
    if (o->card_gb > 0) {
        if (ag_library_remote_head(b->name, NULL, &h, f->why, sizeof(f->why)) == 0) f->download = h.total_bytes;
        f->why[0] = 0;
        const double gb = ag_offer_card_gb(b->name);
        size_t free_b = card->memory_free + ag_check_card_extra;
        if (free_b > card->memory_total) free_b = card->memory_total;
        const double need = gb * 1e9, keep = (double)((size_t)256 << 20) + (double)card->memory_total / 20;
        const double over = need + keep > (double)free_b ? need + keep - (double)free_b : 0;
        if (over > 0 && over + (double)((size_t)512 << 20) > (double)mem_avail) {
            snprintf(f->why, sizeof(f->why), "too big for this computer");
            return 0;
        }
        f->ram_bytes = (size_t)over;
        if (o->torch && !ag_torch_built_for(o->torch, o->torch_entry, card->compute_major, card->compute_minor)) {
            snprintf(f->why, sizeof(f->why), "not built for this graphics card's chip yet (sm_%d%d)", card->compute_major, card->compute_minor);
            return 0;
        }
        f->fits = 1, f->placement_card = 1, f->ctx = 0, f->card_bytes = (size_t)(need - over);
        return 0;
    }
    if (ag_library_remote_head(b->name, NULL, &h, f->why, sizeof(f->why)) != 0) return -1;
    f->download = h.total_bytes;
    const double room = (double)(card->memory_free + ag_check_card_extra) * 0.95 + (o->card_only ? 0 : (double)mem_avail * 0.8);
    if ((double)h.model_bytes > room && !(g_nvme && !o->card_only)) { snprintf(f->why, sizeof(f->why), "too big for this computer"); return 0; }
    char tmp[256];
    const char *td = getenv("TMPDIR");
    snprintf(tmp, sizeof(tmp), "%s/aigearbox-suggest-XXXXXX.gguf", td && *td ? td : "/tmp");
    const int fd = mkstemps(tmp, 5);
    if (fd < 0) { snprintf(f->why, sizeof(f->why), "no room for the check's file"); return -1; }
    close(fd);
    const int rc = ag_library_remote_head(b->name, tmp, &h, f->why, sizeof(f->why));
    ag_model *m = rc == 0 ? ag_model_open(tmp, f->why, sizeof(f->why)) : NULL;
    ag_vision_facts vin;
    const int in_model = m && h.projector_bytes <= 0 && ag_vision_facts_of(tmp, &vin, NULL, 0) == 0 && vin.in_model;
    ag_library_remote_drop(tmp);
    if (!m) return -1;
    size_t reserve = 0;
    if (h.projector_bytes > 0 && !strstr(o->positions, " classifier ")) {
        char ptmp[256];
        snprintf(ptmp, sizeof(ptmp), "%s/aigearbox-suggest-XXXXXX.gguf", td && *td ? td : "/tmp");
        const int pfd = mkstemps(ptmp, 5);
        if (pfd < 0) { snprintf(f->why, sizeof(f->why), "no room for the check's file"); ag_model_close(m); return -1; }
        close(pfd);
        long long pbytes = 0;
        ag_vision_facts vf;
        ag_audio_facts af;
        const int prc = ag_library_remote_projector(b->name, ptmp, &pbytes, f->why, sizeof(f->why));
        const int has_a = prc == 0 && ag_audio_facts_of(ptmp, &af, NULL, 0) == 0;
        const int frc = prc == 0 ? ag_vision_facts_of(ptmp, &vf, f->why, sizeof(f->why)) : -1;
        unlink(ptmp);
        if (prc < 0 || (prc == 0 && frc != 0 && !has_a)) { ag_model_close(m); return -1; }
        if (prc == 0) reserve = (frc == 0 ? ag_vision_card_reserve(&vf, pbytes) : (size_t)pbytes) + (has_a ? ag_audio_card_reserve(&af) : 0);
    } else if (in_model && !strstr(o->positions, " classifier ")) {
        reserve = ag_vision_card_reserve(&vin, 0);
    }
    ag_place pl;
    char why[1024];
    g_reserve = reserve;
    ag_placement p = AG_PLACE_CARD;
    int ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
    if (!ok && !o->card_only) p = AG_PLACE_CARD_MEMORY, ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
    if (!ok && !o->card_only && g_nvme && m->hp.n_expert > 0) p = AG_PLACE_CARD_MEMORY_NVME, ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
    f->pictures = reserve > 0;
    if (!ok && reserve > 0 && !vision) {
        g_reserve = 0, p = AG_PLACE_CARD;
        ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
        if (!ok && !o->card_only) p = AG_PLACE_CARD_MEMORY, ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
        if (!ok && !o->card_only && g_nvme && m->hp.n_expert > 0) p = AG_PLACE_CARD_MEMORY_NVME, ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
        if (ok) f->pictures = 0, f->pictures_left_off = 1;
    }
    if (!ok) {
        snprintf(f->why, sizeof(f->why), "too big for this computer");
        ag_model_close(m);
        return 0;
    }
    double cb = 0, mb = 0;
    bytes_per_word(m, pl.n_layers_experts_in_memory, &cb, &mb);
    f->words_per_second = words_per_second(cb, mb, card_bw, mem_bw);
    if (p == AG_PLACE_CARD_MEMORY_NVME && f->words_per_second < 10) {
        snprintf(f->why, sizeof(f->why), "too big for this computer");
        ag_model_close(m);
        return 0;
    }
    int hi = m->hp.n_ctx_train > 0 ? m->hp.n_ctx_train : 4096;
    const int usable = (int)(USABLE_SECONDS * 20.0 * f->words_per_second);
    if (usable > 4096 && usable < hi) hi = usable;
    int lo = 4096;
    ag_place best = pl;
    while (hi - lo >= 4096) {
        const int mid = (lo + (hi - lo) / 2) / 4096 * 4096;
        ag_place t;
        if (mid > lo && place_check(m, p, mid, &t, why, sizeof(why)) == 0) lo = mid, best = t;
        else if (mid > lo) hi = mid;
        else break;
    }
    if (hi / 4096 * 4096 > lo) {
        ag_place t;
        if (place_check(m, p, hi / 4096 * 4096, &t, why, sizeof(why)) == 0) lo = hi / 4096 * 4096, best = t;
    }
    f->fits = 1;
    f->placement_card = p == AG_PLACE_CARD;
    f->placement_nvme = p == AG_PLACE_CARD_MEMORY_NVME;
    f->ctx = lo;
    f->card_bytes = best.card_bytes + (f->pictures ? reserve : 0);
    f->memory_bytes = best.memory_bytes;
    f->layers_in_memory = best.n_layers_experts_in_memory;
    ag_model_close(m);
    return 0;
}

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

static void gb_words(double bytes, char *out, size_t n) {
    const double gb = bytes / 1e9;
    if (gb < 1) snprintf(out, n, "%.0f MB", bytes / 1e6);
    else if (gb < 10) snprintf(out, n, "%.1f GB", gb);
    else snprintf(out, n, "%.0f GB", gb);
}

static void fit_words(const fit_t *f, char *out, size_t n) {
    char c[32], m[32];
    gb_words((double)f->card_bytes, c, sizeof(c));
    gb_words((double)f->memory_bytes, m, sizeof(m));
    int k = snprintf(out, n, "fits your computer%s: about %s of your graphics card",
                     f->ram_bytes ? ", partly from its memory (slower: the graphics card has no room for all of it)"
                     : !f->pictures_left_off ? "" : " without reading pictures (its picture part leaves no room on this card; pictures go to "
                     "the model that reads them)", c);
    if (f->ram_bytes > 0) {
        char r[32];
        gb_words((double)f->ram_bytes, r, sizeof(r));
        k += snprintf(out + k, n - (size_t)k, " and %s of memory, which the card reads there", r);
    }
    if (f->memory_bytes > 0) k += snprintf(out + k, n - (size_t)k, f->placement_nvme ? ", its experts (%s) read from your NVMe drive" : " and %s of memory", m);
    if (f->words_per_second >= 1) snprintf(out + k, n - (size_t)k, ", about %.0f words a second", f->words_per_second);
}

int ag_cli_suggest(int argc, char **argv) {
    if (argc < 3 || argv[2][0] == '-') return 2;
    const char *pos = argv[2];
    int json = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--models") && i + 1 < argc) { ag_library_remote_keep(argv[i + 1]); g_nvme = ag_check_on_nvme = ag_on_nvme(argv[i + 1]); i++; }
        else if (!strcmp(argv[i], "--card-extra") && i + 1 < argc) i++;
    }
    int pi = -1;
    for (size_t i = 0; i < sizeof(POSITIONS) / sizeof(*POSITIONS); i++)
        if (!strcmp(POSITIONS[i].name, pos)) pi = (int)i;
    if (pi < 0) {
        if (json) printf("{\"error\": \"no position called %s: main, internal, vision, classifier, stt, tts, image, video, music, lipsync\"}\n", pos);
        else fprintf(stderr, "aigearbox: no position called %s: main, internal, vision, classifier, stt, tts, image, video, music, lipsync\n", pos);
        return 1;
    }
    ag_card cards[16];
    const int n_cards = ag_cards(cards, 16);
    size_t mt = 0, ma = 0;
    ag_memory(&mt, &ma);
    char none[300] = "";
    if (!POSITIONS[pi].runs) snprintf(none, sizeof(none), "AIGearbox does not run a model for %s yet", POSITIONS[pi].words);
    else if (n_cards <= 0) snprintf(none, sizeof(none), "this computer has no graphics card AIGearbox can work on; it never runs a model on the processor alone");
    double card_bw = 0;
    if (!none[0]) ag_card_bandwidth(0, &card_bw);
    const double mem_bw = none[0] ? 0 : memory_bandwidth();
    fit_t fits[MAX_FITS], too_big[16];
    int n_fits = 0, n_big = 0;
    char failed[2048] = "";
    for (size_t i = 0; !none[0] && i < AG_N_OFFERS && n_fits < MAX_FITS; i++) {
        char key[32];
        snprintf(key, sizeof(key), " %s ", pos);
        if (!strstr(OFFERS[i].positions, key)) continue;
        fit_t f;
        const int rc = fit_of(&OFFERS[i], !strcmp(pos, "vision"), &cards[0], card_bw, mem_bw, ma, &f);
        if (rc != 0) {
            const size_t k = strlen(failed);
            snprintf(failed + k, sizeof(failed) - k, "%s%s: %s", k ? "; " : "", OFFERS[i].model, f.why);
            continue;
        }
        if (f.fits) fits[n_fits++] = f;
        else if (n_big < 16 && !n_fits) too_big[n_big++] = f;
    }
    if (!none[0] && !n_fits) snprintf(none, sizeof(none), "no model AIGearbox runs for %s fits this computer", POSITIONS[pi].words);
    if (json) {
        printf("{\"position\": \"%s\", \"what\": ", pos);
        json_text(POSITIONS[pi].words);
        printf(", \"machine\": {\"card\": ");
        json_text(n_cards > 0 ? cards[0].description : "");
        printf(", \"card_memory\": %zu, \"card_free\": %zu, \"card_bandwidth\": %.0f, \"memory\": %zu, \"memory_available\": %zu, "
               "\"memory_bandwidth\": %.0f}, \"suggestions\": [", n_cards > 0 ? cards[0].memory_total : 0, n_cards > 0 ? cards[0].memory_free : 0,
               card_bw, mt, ma, mem_bw);
        for (int i = 0; i < n_fits; i++) {
            const fit_t *f = &fits[i];
            char w[300];
            fit_words(f, w, sizeof(w));
            printf("%s{\"model\": ", i ? ", " : "");
            json_text(f->offer->model);
            printf(", \"from\": \"%s\", \"name\": ", f->from);
            json_text(f->name);
            const offer_t *o = f->offer;
            if (o->builds[1].name) {
                printf(", \"also\": [{\"from\": \"%s\", \"name\": ", o->builds[1].from);
                json_text(o->builds[1].name);
                printf("}]");
            }
            printf(", \"download_bytes\": %lld, \"placement\": \"%s\", \"context_size\": %d, \"slots\": 1, \"card_bytes\": %zu, "
                   "\"memory_bytes\": %zu, \"layers_experts_in_memory\": %d, \"words_per_second\": %.0f, \"pictures\": %s, \"words\": ",
                   f->download, f->placement_card ? "card" : f->placement_nvme ? "nvme" : "memory", f->ctx, f->card_bytes, f->memory_bytes, f->layers_in_memory,
                   f->words_per_second, f->pictures ? "true" : "false");
            json_text(w);
            printf("}");
        }
        printf("], \"too_big\": [");
        for (int i = 0; i < n_big; i++) {
            printf("%s{\"model\": ", i ? ", " : "");
            json_text(too_big[i].offer->model);
            printf(", \"name\": ");
            json_text(too_big[i].name);
            printf(", \"words\": ");
            char w[300];
            snprintf(w, sizeof(w), "%s%s%s%s", too_big[i].why[0] ? too_big[i].why : "too big for this computer", n_fits ? "; " : "",
                     n_fits ? fits[0].offer->model : "", n_fits ? " instead" : "");
            json_text(w);
            printf("}");
        }
        printf("]");
        if (failed[0]) { printf(", \"not_read\": "); json_text(failed); }
        printf(", \"words\": ");
        char w[400];
        if (none[0]) snprintf(w, sizeof(w), "%s", none);
        else {
            char fw[300];
            fit_words(&fits[0], fw, sizeof(fw));
            snprintf(w, sizeof(w), "%s %s", fits[0].offer->model, fw);
        }
        json_text(w);
        printf("}\n");
        return 0;
    }
    printf("%s, on this computer:\n", POSITIONS[pi].words);
    if (none[0]) printf("  %s\n", none);
    for (int i = 0; i < n_big; i++) printf("  %s: too big for this computer\n", too_big[i].offer->model);
    for (int i = 0; i < n_fits; i++) {
        char w[300], d[32];
        fit_words(&fits[i], w, sizeof(w));
        gb_words((double)fits[i].download, d, sizeof(d));
        printf("  %s%s: %s; context %d, %s to download (%s %s)\n", i ? "  " : "* ", fits[i].offer->model, w, fits[i].ctx, d,
               !strcmp(fits[i].from, "hf") ? "Hugging Face's" : !strcmp(fits[i].from, "maker") ? "its makers'" : "Ollama's", fits[i].name);
    }
    if (failed[0]) printf("  not read: %s\n", failed);
    return 0;
}

static ag_model *open_where(const char *name, const char *from, const char *models, ag_remote_head *h, int *remote, char *why, size_t why_len) {
    memset(h, 0, sizeof(*h));
    *remote = 0;
    ag_library_remote_keep(models);
    char file[4096];
    snprintf(file, sizeof(file), "%s", name);
    if (!from[0] && access(file, R_OK) != 0 && models[0]) {
        ag_library *lib = ag_library_open(models, why, why_len);
        ag_entry e;
        if (lib && ag_library_find(lib, name, &e) == 0) snprintf(file, sizeof(file), "%s", e.file);
        if (lib) ag_library_close(lib);
    }
    if (!from[0] && access(file, R_OK) == 0) return ag_model_open(file, why, why_len);
    if (!from[0] && strncmp(name, "hf.co/", 6)) { snprintf(why, why_len, "no model called %s%s%s", name, models[0] ? " in " : "", models); return NULL; }
    char remote_name[600], tmp[256];
    snprintf(remote_name, sizeof(remote_name), "%s%s", (!strcmp(from, "hf") || !strcmp(from, "huggingface")) && strncmp(name, "hf.co/", 6) ? "hf.co/" : "", name);
    const char *td = getenv("TMPDIR");
    snprintf(tmp, sizeof(tmp), "%s/aigearbox-settings-XXXXXX.gguf", td && *td ? td : "/tmp");
    const int fd = mkstemps(tmp, 5);
    if (fd < 0) { snprintf(why, why_len, "no room for the check's file"); return NULL; }
    close(fd);
    ag_model *m = ag_library_remote_head(remote_name, tmp, h, why, why_len) == 0 ? ag_model_open(tmp, why, why_len) : NULL;
    ag_library_remote_drop(tmp);
    *remote = 1;
    return m;
}

static int largest(ag_model *m, ag_placement p, int which, int fixed, int lo, int hi, int step) {
    ag_place t;
    char why[512];
#define FITS(v) (place_check_n(m, p, which ? fixed : (v), which ? (v) : fixed, &t, why, sizeof(why)) == 0)
    if (!FITS(lo)) return lo - step;
    while (hi - lo >= step) {
        const int mid = (lo + (hi - lo) / 2) / step * step;
        if (mid <= lo) break;
        if (FITS(mid)) lo = mid;
        else hi = mid;
    }
    if (hi / step * step > lo && FITS(hi / step * step)) lo = hi / step * step;
#undef FITS
    return lo;
}

int ag_cli_settings(int argc, char **argv) {
    if (argc < 3 || argv[2][0] == '-') return 2;
    char from[16] = "", models[4096] = "";
    int json = 0;
    const char *mp = getenv("AIGEARBOX_MODELS");
    if (mp && *mp) snprintf(models, sizeof(models), "%s", mp);
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) { json = 1; continue; }
        if (i + 1 >= argc) return 2;
        if (!strcmp(argv[i], "--from")) snprintf(from, sizeof(from), "%s", argv[++i]);
        else if (!strcmp(argv[i], "--models")) snprintf(models, sizeof(models), "%s", argv[++i]);
        else return 2;
    }
    char why[2048];
    ag_remote_head h;
    int remote = 0;
    ag_model *m = open_where(argv[2], from, models, &h, &remote, why, sizeof(why));
    if (!m) {
        if (json) { printf("{\"error\": "); json_text(why); printf("}\n"); }
        else fprintf(stderr, "aigearbox: %s\n", why);
        return 1;
    }
    ag_card cards[16];
    const int n_cards = ag_cards(cards, 16);
    size_t mt = 0, ma = 0;
    ag_memory(&mt, &ma);
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    g_reserve = 0;
    ag_place pl;
    ag_placement p = AG_PLACE_CARD;
    int ok = n_cards > 0 && place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
    const int card_fits = ok;
    if (!ok && n_cards > 0) p = AG_PLACE_CARD_MEMORY, ok = place_check(m, p, 4096, &pl, why, sizeof(why)) == 0;
    const int memory_fits = n_cards > 0 && place_check(m, AG_PLACE_CARD_MEMORY, 4096, &(ag_place){0}, why, sizeof(why)) == 0;
    if (!ok) {
        if (n_cards <= 0) snprintf(why, sizeof(why), "this computer has no graphics card AIGearbox can work on; it never runs a model on the processor alone");
        if (json) { printf("{\"fits\": false, \"words\": \"too big for this computer\", \"why\": "); json_text(why); printf("}\n"); }
        else printf("too big for this computer: %s\n", why);
        ag_model_close(m);
        return 0;
    }
    double card_bw = 0, cb = 0, mb = 0;
    ag_card_bandwidth(0, &card_bw);
    const double mem_bw = pl.n_layers_experts_in_memory > 0 ? memory_bandwidth() : 0;
    bytes_per_word(m, pl.n_layers_experts_in_memory, &cb, &mb);
    const double wps = words_per_second(cb, mb, card_bw, mem_bw);
    const int trained = m->hp.n_ctx_train > 0 ? m->hp.n_ctx_train : 4096;
    const int ctx_max = largest(m, p, 0, 1, 4096, trained, 4096);
    int ctx_safe = (int)(USABLE_SECONDS * 20.0 * wps) / 4096 * 4096;
    if (ctx_safe > ctx_max) ctx_safe = ctx_max;
    if (ctx_safe < 4096) ctx_safe = 4096;
    const int slots_max = largest(m, p, 1, 4096, 1, 64, 1);
    int sms = 0, sm_step = 0, ccmaj = 0, ccmin = 0;
    char drv[16];
    ag_card_facts(0, &ccmaj, &ccmin, &sms, &sm_step, drv, sizeof(drv));
    const ag_family_defaults *fd = ag_library_family_of(argv[2]);
    if (!fd) fd = ag_library_family_of(m->path);
    if (!fd) {
        const char *gn = NULL;
        const int64_t k = gguf_find_key(m->gguf, "general.basename");
        if (k >= 0 && gguf_get_kv_type(m->gguf, k) == GGUF_TYPE_STRING) gn = gguf_get_val_str(m->gguf, k);
        const int64_t kb = gguf_find_key(m->gguf, "general.base_model.0.name");
        if (!fd && gn) fd = ag_library_family_of(gn);
        if (!fd && kb >= 0 && gguf_get_kv_type(m->gguf, kb) == GGUF_TYPE_STRING) fd = ag_library_family_of(gguf_get_val_str(m->gguf, kb));
    }
    const double temp = fd && (fd->has & AG_FD_TEMPERATURE) ? fd->temperature : 0.8, top_p = fd && (fd->has & AG_FD_TOP_P) ? fd->top_p : 0.95;
    const int top_k = fd && (fd->has & AG_FD_TOP_K) ? fd->top_k : 40;
    const double min_p = fd && (fd->has & AG_FD_MIN_P) ? fd->min_p : 0.05, presence = fd && (fd->has & AG_FD_PRESENCE_PENALTY) ? fd->presence_penalty : 0;
    const double repeat = fd && (fd->has & AG_FD_REPEAT_PENALTY) ? fd->repeat_penalty : 1.0;
    const int threads = cpus > 1 ? (int)((cpus + 1) / 2) : 1;
    ag_place safe;
    place_check(m, p, ctx_safe, &safe, why, sizeof(why));
    fit_t f = {0};
    f.card_bytes = safe.card_bytes, f.memory_bytes = safe.memory_bytes, f.words_per_second = wps;
    char words[300];
    fit_words(&f, words, sizeof(words));
    const char *pname = p == AG_PLACE_CARD ? "card" : "memory";
    if (!json) {
        printf("%s on this computer: %s\n", argv[2], words);
        printf("safe settings: placed %s, context %d, 1 conversation at once, %d threads, temperature %g, top_p %g, top_k %d, min_p %g, "
               "presence_penalty %g, repeat_penalty %g\n", p == AG_PLACE_CARD ? "on the card" : "on the card and in memory", ctx_safe,
               threads, temp, top_p, top_k, min_p, presence, repeat);
        printf("Advanced: context 4096 to %d, conversations at once 1 to %d (at 4096 each), placement %s%s, threads 1 to %ld, its own share "
               "of the card's %d SMs in steps of %d\n", ctx_max, slots_max < 1 ? 1 : slots_max, card_fits ? "card" : "",
               memory_fits ? (card_fits ? " or memory" : "memory") : "", cpus, sms, sm_step);
        ag_model_close(m);
        return 0;
    }
    printf("{\"model\": ");
    json_text(argv[2]);
    printf(", \"kind\": \"text\", \"fits\": true, \"words\": ");
    json_text(words);
    if (remote) printf(", \"download_bytes\": %lld", h.total_bytes);
    printf(", \"safe\": {\"placement\": \"%s\", \"context_size\": %d, \"slots\": 1, \"threads\": %d, \"temperature\": %g, \"top_p\": %g, "
           "\"top_k\": %d, \"min_p\": %g, \"presence_penalty\": %g, \"repeat_penalty\": %g, \"card_bytes\": %zu, \"memory_bytes\": %zu, "
           "\"words_per_second\": %.0f}", pname, ctx_safe, threads, temp, top_p, top_k, min_p, presence, repeat, safe.card_bytes,
           safe.memory_bytes, wps);
    printf(", \"advanced\": [");
    printf("{\"key\": \"context_size\", \"name\": \"Context\", \"meaning\": \"How much of a conversation it keeps in mind at once, in words "
           "(tokens): more lets it read longer things, and takes more of the card and more time to read\", \"type\": \"int\", \"min\": 4096, "
           "\"max\": %d, \"step\": 4096, \"default\": %d}", ctx_max, ctx_safe);
    printf(", {\"key\": \"slots\", \"name\": \"Conversations at once\", \"meaning\": \"How many conversations it answers at the same "
           "time, each with its own context: more serve more agents together, each slower and the card fuller\", \"type\": \"int\", \"min\": 1, "
           "\"max\": %d, \"default\": 1}", slots_max < 1 ? 1 : slots_max);
    printf(", {\"key\": \"placement\", \"name\": \"Where it runs\", \"meaning\": \"On the graphics card alone (fastest), or on the card "
           "with part of it in the computer's memory (a larger model, slower)\", \"type\": \"choice\", \"choices\": [");
    int first = 1;
    if (card_fits) printf("\"card\""), first = 0;
    if (memory_fits) printf("%s\"memory\"", first ? "" : ", ");
    printf("], \"default\": \"%s\"}", pname);
    printf(", {\"key\": \"temperature\", \"name\": \"Creativity\", \"meaning\": \"How freely it picks its words: lower is steadier and more "
           "exact, higher more varied\", \"type\": \"float\", \"min\": 0, \"max\": 2, \"step\": 0.05, \"default\": %g}", temp);
    printf(", {\"key\": \"top_p\", \"name\": \"Word choice\", \"meaning\": \"It picks only among the likeliest words that together make "
           "up this share\", \"type\": \"float\", \"min\": 0.05, \"max\": 1, \"step\": 0.05, \"default\": %g}", top_p);
    printf(", {\"key\": \"top_k\", \"name\": \"Words weighed\", \"meaning\": \"It picks only among this many of the likeliest words\", "
           "\"type\": \"int\", \"min\": 1, \"max\": 200, \"default\": %d}", top_k);
    printf(", {\"key\": \"min_p\", \"name\": \"Unlikely words left out\", \"meaning\": \"It leaves out any word less likely than this share "
           "of the likeliest one\", \"type\": \"float\", \"min\": 0, \"max\": 0.5, \"step\": 0.01, \"default\": %g}", min_p);
    printf(", {\"key\": \"presence_penalty\", \"name\": \"New topics\", \"meaning\": \"How much it steers away from what it has already "
           "said, toward something new\", \"type\": \"float\", \"min\": 0, \"max\": 2, \"step\": 0.1, \"default\": %g}", presence);
    printf(", {\"key\": \"repeat_penalty\", \"name\": \"Repeating\", \"meaning\": \"How strongly it avoids saying the same words again: "
           "1 does not hold it back\", \"type\": \"float\", \"min\": 1, \"max\": 2, \"step\": 0.05, \"default\": %g}", repeat);
    printf(", {\"key\": \"threads\", \"name\": \"Processor threads\", \"meaning\": \"How many of the processor's threads work the part "
           "of it kept in memory\", \"type\": \"int\", \"min\": 1, \"max\": %ld, \"default\": %d}", cpus, threads);
    printf(", {\"key\": \"cpu_cores\", \"name\": \"Its own processor cores\", \"meaning\": \"Which of the processor's cores it keeps "
           "to itself (as 0-3,6), so other work does not slow it; empty shares them all\", \"type\": \"text\", \"default\": \"\"}");
    if (sms > 0)
        printf(", {\"key\": \"card_sms\", \"name\": \"Its own share of the card\", \"meaning\": \"How much of the graphics card's compute "
               "it keeps to itself, so another model beside it does not slow it; 0 shares it all\", \"type\": \"int\", \"min\": 0, \"max\": %d, "
               "\"step\": %d, \"default\": 0}", sms, sm_step > 0 ? sm_step : 1);
    printf(", {\"key\": \"system_prompt\", \"name\": \"Standing instructions\", \"meaning\": \"What it is told before every conversation "
           "that gives it none of its own\", \"type\": \"text\", \"default\": \"\"}");
    printf(", {\"key\": \"stopwords\", \"name\": \"Stop words\", \"meaning\": \"Words at which it stops writing\", \"type\": \"list\", "
           "\"default\": []}");
    printf("]}\n");
    ag_model_close(m);
    return 0;
}
