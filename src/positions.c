#include "positions.h"

#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

const char *const AG_POSITIONS[AG_N_POSITIONS] = {"main", "internal", "vision", "classifier", "stt", "tts", "image", "video", "music",
                                                 "lipsync"};

int ag_position_index(const char *name) {
    for (int i = 0; name && i < AG_N_POSITIONS; i++)
        if (!strcmp(name, AG_POSITIONS[i])) return i;
    return -1;
}

static void path_of(const char *models, char *out, size_t n) { snprintf(out, n, "%s/aigearbox.positions", models ? models : "."); }

int ag_positions_read(const char *models, char out[AG_N_POSITIONS][256]) {
    for (int i = 0; i < AG_N_POSITIONS; i++) out[i][0] = 0;
    char p[4200], line[600];
    path_of(models, p, sizeof(p));
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        const int k = ag_position_index(line);
        if (k >= 0 && eq[1] && !out[k][0]) snprintf(out[k], 256, "%.255s", eq + 1);
    }
    fclose(f);
    return 0;
}

static int lines_write(const char *models, const ag_pos_line *l, int n) {
    char p[4200], tmp[4300];
    path_of(models, p, sizeof(p));
    snprintf(tmp, sizeof(tmp), "%s.new", p);
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    for (int i = 0; i < n; i++)
        if (l[i].position[0] && l[i].model[0]) fprintf(f, "%s=%s\n", l[i].position, l[i].model);
    if (fclose(f) != 0) return -1;
    return rename(tmp, p);
}

int ag_positions_lines(const char *models, ag_pos_line *out, int max) {
    char p[4200], line[600];
    path_of(models, p, sizeof(p));
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    int n = 0;
    while (n < max && fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *eq = strchr(line, '=');
        if (!eq || !eq[1]) continue;
        *eq = 0;
        if (ag_position_index(line) < 0 && !ag_position_custom_name(line)) continue;
        snprintf(out[n].position, sizeof(out[n].position), "%.31s", line);
        snprintf(out[n].model, sizeof(out[n].model), "%.255s", eq + 1);
        n++;
    }
    fclose(f);
    return n;
}

int ag_positions_write(const char *models, char pos[AG_N_POSITIONS][256]) {
    ag_pos_line old[AG_MAX_LINES], now[AG_MAX_LINES + AG_N_POSITIONS];
    const int n = ag_positions_lines(models, old, AG_MAX_LINES);
    int k = 0, seen[AG_N_POSITIONS] = {0};
    for (int i = 0; i < n; i++) {
        const int pk = ag_position_index(old[i].position);
        if (pk < 0) { now[k++] = old[i]; continue; }
        if (!seen[pk]) {
            seen[pk] = 1;
            if (pos[pk][0]) { now[k] = old[i]; snprintf(now[k].model, sizeof(now[k].model), "%s", pos[pk]); k++; }
            continue;
        }
        if (strcmp(old[i].model, pos[pk])) now[k++] = old[i];
    }
    for (int i = 0; i < AG_N_POSITIONS; i++)
        if (!seen[i] && pos[i][0]) {
            snprintf(now[k].position, sizeof(now[k].position), "%s", AG_POSITIONS[i]);
            snprintf(now[k].model, sizeof(now[k].model), "%s", pos[i]);
            k++;
        }
    return lines_write(models, now, k);
}

int ag_position_custom_name(const char *name) {
    if (!name || !(name[0] >= 'a' && name[0] <= 'z') || ag_position_index(name) >= 0) return 0;
    size_t n = 0;
    for (const char *c = name; *c; c++, n++)
        if (!((*c >= 'a' && *c <= 'z') || (*c >= '0' && *c <= '9') || *c == '_')) return 0;
    return n <= 24;
}

long long ag_positions_stamp(const char *models) {
    char p[4200];
    path_of(models, p, sizeof(p));
    struct stat st;
    return stat(p, &st) == 0 ? (long long)st.st_mtime * 1000000000LL + st.st_mtim.tv_nsec : 0;
}

#include <stdarg.h>

#include "gguf.h"
#include "model_internal.h"
#include "library.h"
#include "aigearbox/hear.h"
#include "aigearbox/music.h"
#include "aigearbox/picture.h"
#include "aigearbox/lips.h"
#include "aigearbox/separate.h"
#include "known.h"
#include "aigearbox/speak.h"
#include "aigearbox/video.h"

static void say(char *why, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void say(char *why, size_t n, const char *fmt, ...) {
    if (!why || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, n, fmt, ap);
    va_end(ap);
}

static const char *kind_read(const ag_entry *e) {
    if (ag_hear_family_of(e->file)) return "hears";
    if (ag_speak_family_of(e->file)) return "speaks";
    if (ag_paint_family_of(e->file)) return "paints";
    if (ag_film_family_of(e->file)) return "films";
    if (ag_compose_family_of(e->file)) return "composes";
    if (ag_separate_family_of(e->file)) return "separates";
    if (ag_lips_family_of(e->file)) return "lipsyncs";
    struct gguf_init_params ip = {.no_alloc = true, .ctx = NULL};
    struct gguf_context *g = ag_file_is_gguf(e->file) ? gguf_init_from_file(e->file, ip) : NULL;
    if (!g) return NULL;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    char key[160] = "";
    if (ka >= 0) snprintf(key, sizeof(key), "%s.decision.type", gguf_get_val_str(g, ka));
    const int64_t kd = key[0] ? gguf_find_key(g, key) : -1, ks = gguf_find_key(g, "tokenizer.chat_template.systemone");
    const int decides = kd >= 0 && !strcmp(gguf_get_val_str(g, kd), "pplx-decider") && ks >= 0;
    gguf_free(g);
    return decides ? "decides" : ka >= 0 ? "writes" : NULL;
}

static const char *kind_of(const ag_entry *e) {
    const void *was;
    return ag_known("kind", e->file, &was) ? was : ag_keep("kind", e->file, kind_read(e));
}

static const char *const TOOL_KINDS[] = {"writes", "hears", "speaks", "paints", "films", "composes", "separates", "lipsyncs", NULL};
static int tool_kind(const char *is) {
    for (int i = 0; is && TOOL_KINDS[i]; i++)
        if (!strcmp(is, TOOL_KINDS[i])) return 1;
    return 0;
}

const char *ag_model_kind(ag_library *lib, const char *model) {
    ag_entry e;
    return lib && model && ag_library_find(lib, model, &e) == 0 ? kind_of(&e) : NULL;
}

static int custom_set(const char *models, ag_library *lib, const char *position, const char *model, char *why, size_t why_len) {
    ag_pos_line l[AG_MAX_LINES];
    int n = ag_positions_lines(models, l, AG_MAX_LINES), k = 0;
    for (int i = 0; i < n; i++)
        if (strcmp(l[i].position, position)) l[k++] = l[i];
    if (model && *model) {
        ag_entry e;
        if (!lib || ag_library_find(lib, model, &e) != 0) { say(why, why_len, "AIGearbox holds no model called %s; pull it first", model); return -1; }
        const char *is = kind_of(&e);
        if (!tool_kind(is)) {
            say(why, why_len, "%s is no model a tool is written for (a custom position takes one that writes, hears, speaks, paints, films, "
                "composes, separates, syncs lips or makes 3D)", model);
            return -1;
        }
        if (k >= AG_MAX_LINES) { say(why, why_len, "the models folder keeps %d positions' models at most", AG_MAX_LINES); return -1; }
        snprintf(l[k].position, sizeof(l[k].position), "%s", position);
        snprintf(l[k].model, sizeof(l[k].model), "%s", e.name);
        k++;
    }
    if (lines_write(models, l, k) != 0) { say(why, why_len, "the positions could not be kept in the models folder"); return -1; }
    if (model && *model) say(why, why_len, "%s holds your own %s position", model, position);
    else say(why, why_len, "your own %s position is gone", position);
    return 0;
}

int ag_position_set(const char *models, ag_library *lib, const char *position, const char *model, char *why, size_t why_len) {
    const int k = ag_position_index(position);
    if (k < 0 && ag_position_custom_name(position)) return custom_set(models, lib, position, model, why, why_len);
    if (k < 0) {
        say(why, why_len, "%s is no position: they are main, internal, vision, classifier, stt, tts, image, video, music and lipsync, and a custom "
            "one is named in small letters, digits and _ (24 at most, a letter first)", position ? position : "that");
        return -1;
    }
    char pos[AG_N_POSITIONS][256];
    ag_positions_read(models, pos);
    if (!model || !*model) {
        pos[k][0] = 0;
        if (ag_positions_write(models, pos) != 0) { say(why, why_len, "the positions could not be kept in the models folder"); return -1; }
        say(why, why_len, "%s holds no model now", position);
        return 0;
    }
    ag_entry e;
    if (!lib || ag_library_find(lib, model, &e) != 0) { say(why, why_len, "AIGearbox holds no model called %s; pull it first", model); return -1; }
    static const char *const NEEDS[AG_N_POSITIONS] = {"writes", "writes", "writes", "decides", "hears", "speaks", "paints", "films", "composes",
                                                      "lipsyncs"};
    static const char *const WHAT[AG_N_POSITIONS] = {"a model that writes", "a model that writes", "a model that writes and reads pictures",
                                                     "a decision model (its file naming its decision type and System One prompt)",
                                                     "a model that hears", "a model that speaks", "a model that paints pictures",
                                                     "a model that films", "a model that composes music", "a model that syncs a speaker's lips"};
    const char *is = kind_of(&e);
    const int text_ok = is && !strcmp(is, "decides") && k <= 2 ? 0 : 1;
    if (!is || strcmp(is, NEEDS[k]) || !text_ok) { say(why, why_len, "%s is not %s, the %s position takes only that", model, WHAT[k], position); return -1; }
    if (k == 2 && !e.mmproj[0]) { say(why, why_len, "%s reads no pictures (no picture part beside it), the vision position takes a model that does", model); return -1; }
    for (int i = 0; i < AG_N_POSITIONS; i++) {
        if (i == k || !pos[i][0] || strcmp(pos[i], e.name)) continue;
        const int pair = (i <= 1 && k <= 1);
        if (!pair) { say(why, why_len, "%s already holds the %s position; one model holds one position (main and internal together alone)", model, AG_POSITIONS[i]); return -1; }
    }
    snprintf(pos[k], 256, "%.255s", e.name);
    if (ag_positions_write(models, pos) != 0) { say(why, why_len, "the positions could not be kept in the models folder"); return -1; }
    say(why, why_len, "%s holds the %s position", e.name, position);
    return 0;
}

int ag_position_add(const char *models, ag_library *lib, const char *position, const char *model, int mosaic, char *why, size_t why_len) {
    const int k = ag_position_index(position);
    if (k < 0 && !ag_position_custom_name(position)) return ag_position_set(models, lib, position, model, why, why_len);
    ag_pos_line l[AG_MAX_LINES];
    const int n = ag_positions_lines(models, l, AG_MAX_LINES);
    int held = 0;
    for (int i = 0; i < n; i++)
        if (!strcmp(l[i].position, position)) held++;
    if (!held) return ag_position_set(models, lib, position, model, why, why_len);
    if (!mosaic) {
        say(why, why_len, "a position holds one model while Mosaic is off; turn Mosaic on for %s to hold several", position);
        return -1;
    }
    ag_entry e;
    if (!lib || !model || ag_library_find(lib, model, &e) != 0) { say(why, why_len, "AIGearbox holds no model called %s; pull it first", model ? model : "that"); return -1; }
    for (int i = 0; i < n; i++)
        if (!strcmp(l[i].position, position) && !strcmp(l[i].model, e.name)) { say(why, why_len, "%s already holds %s", position, e.name); return 0; }
    const char *is = kind_of(&e), *own = NULL;
    for (int i = 0; i < n && !own; i++)
        if (!strcmp(l[i].position, position)) own = ag_model_kind(lib, l[i].model);
    if (!is || !own || strcmp(is, own)) { say(why, why_len, "%s is not the kind of model %s holds", e.name, position); return -1; }
    if (k == 2 && !e.mmproj[0]) { say(why, why_len, "%s reads no pictures (no picture part beside it), the vision position takes a model that does", e.name); return -1; }
    if (n >= AG_MAX_LINES) { say(why, why_len, "the models folder keeps %d positions' models at most", AG_MAX_LINES); return -1; }
    snprintf(l[n].position, sizeof(l[n].position), "%s", position);
    snprintf(l[n].model, sizeof(l[n].model), "%s", e.name);
    if (lines_write(models, l, n + 1) != 0) { say(why, why_len, "the positions could not be kept in the models folder"); return -1; }
    say(why, why_len, "%s holds %s too", position, e.name);
    return 0;
}

int ag_position_drop(const char *models, const char *position, const char *model, char *why, size_t why_len) {
    ag_pos_line l[AG_MAX_LINES];
    const int n = ag_positions_lines(models, l, AG_MAX_LINES);
    int k = 0, gone = 0;
    for (int i = 0; i < n; i++) {
        if (!strcmp(l[i].position, position) && (!model || !*model || !strcmp(l[i].model, model))) { gone++; continue; }
        l[k++] = l[i];
    }
    if (!gone) { say(why, why_len, "%s holds no %s", position, model && *model ? model : "model"); return -1; }
    if (lines_write(models, l, k) != 0) { say(why, why_len, "the positions could not be kept in the models folder"); return -1; }
    say(why, why_len, "%s no longer holds %s", position, model && *model ? model : "any model");
    return 0;
}
