#include "tools.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aigearbox/hear.h"
#include "aigearbox/music.h"
#include "aigearbox/picture.h"
#include "aigearbox/lips.h"
#include "limitations.h"
#include "aigearbox/separate.h"
#include "aigearbox/speak.h"
#include "aigearbox/video.h"

#define S(a, s) jv_str(a, s, strlen(s))

static jv *param(jarena *a, jv *props, const char *name, const char *type, const char *words) {
    jv *p = jv_map(a);
    jv_set(a, p, "type", S(a, type));
    jv_set(a, p, "description", S(a, words));
    jv_set(a, props, name, p);
    return p;
}

static void range(jarena *a, jv *p, double lo, double hi) { jv_set(a, p, "minimum", jv_float(a, lo)), jv_set(a, p, "maximum", jv_float(a, hi)); }

static jv *words_list(jarena *a, const char *spaced) {
    jv *l = jv_list(a);
    for (const char *p = spaced; p && *p;) {
        while (*p == ' ' || *p == ',') p++;
        const char *e = p;
        while (*e && *e != ' ' && *e != ',') e++;
        if (e > p) jv_push(a, l, jv_str(a, p, (size_t)(e - p)));
        p = e;
    }
    return l;
}

static jv *comma_list(jarena *a, const char *csv) {
    jv *l = jv_list(a);
    for (const char *p = csv; p && *p;) {
        while (*p == ' ' || *p == ',') p++;
        const char *e = p;
        while (*e && *e != ',') e++;
        const char *t = e;
        while (t > p && t[-1] == ' ') t--;
        if (t > p) jv_push(a, l, jv_str(a, p, (size_t)(t - p)));
        p = e;
    }
    return l;
}

static int has_word(const char *spaced, const char *w) {
    const size_t n = strlen(w);
    for (const char *p = spaced; p && (p = strstr(p, w)); p += n)
        if ((p == spaced || p[-1] == ' ') && (p[n] == 0 || p[n] == ' ')) return 1;
    return 0;
}

static const char *const MUSIC_PARTS = "vocals backing_vocals drums bass guitar keyboard percussion strings synth fx brass woodwinds";

jv *ag_tool_write(jarena *a, const char *position, const char *model, const char *title, int own, const char *kind, const char *path,
                  const char *companions, jv *limits) {
    if (!kind) return NULL;
    jv *props = jv_map(a), *req = jv_list(a), *returns = jv_map(a);
    char about[1200] = "", what[1600] = "";
    const char *name = NULL, *gives = NULL;
    const int custom = strcmp(position, "image") && strcmp(position, "video") && strcmp(position, "music") && strcmp(position, "tts") &&
                       strcmp(position, "stt") && strcmp(position, "main") && strcmp(position, "internal") && strcmp(position, "vision") && strcmp(position, "lipsync");

    if (!strcmp(kind, "composes")) {
        const char *fam = ag_compose_family_of(path), *ways = ag_compose_ways(path);
        const int sings = fam && !strcmp(fam, "acestep");
        name = "make_music", gives = "audio";
        snprintf(about, sizeof(about), "%s music up to 600 seconds from a description%s%s%s%s.", sings ? "Composes songs and" : "Composes instrumental",
                 sings ? ", singing the lyrics given in the style described" : " (it never sings)",
                 ways ? "; it takes the person's own piece: " : "", ways ? ways : "", ways ? ", or joins several of theirs" : "");
        snprintf(what, sizeof(what), "Compose music and save it as a file. %s", about);
        param(a, props, "prompt", "string", "what the music is: its style, mood, instruments, tempo, and the voice where it sings");
        jv_push(a, req, S(a, "prompt"));
        if (sings) param(a, props, "lyrics", "string", "the words to sing, in [verse] and [chorus] parts; left out for a tune without words");
        if (sings) {
            jv *st = param(a, props, "style_from", "string", "a recording of the person's whose SOUND the new tune takes: its instruments, its singer's colour, its mix (30 s of it are "
                                                              "listened to, from its start, its middle and its end). The tune is new, the description still says what it is. Not with from_file");
            jv_set(a, st, "x-file", S(a, "audio"));
        }
        range(a, param(a, props, "seconds", "integer", "how long the tune is (the whole tune, the person's piece in it)"), 1, 600);
        if (ways) {
            jv *f = param(a, props, "from_file", "string", "the person's own piece (a recording of theirs) to work from");
            jv_set(a, f, "x-file", S(a, "audio"));
            jv *m = param(a, props, "audio_mode", "string",
                          "with from_file: continue (their piece the beginning, carried on), rework (their piece made again as a new "
                          "performance, every part made again), redo (the stretch redo_from to redo_to made again), add (parts made over "
                          "their piece), pull_out (one of its parts given ALONE); none of them takes a part out and keeps the rest");
            jv_set(a, m, "enum", words_list(a, ways));
            if (has_word(ways, "redo")) {
                range(a, param(a, props, "redo_from", "number", "with redo: the second the stretch starts at"), 0, 600);
                range(a, param(a, props, "redo_to", "number", "with redo: the second it ends at"), 0, 600);
            }
            if (has_word(ways, "add")) {
                jv *pp = param(a, props, "parts", "array", "with add: the parts to make over their piece; with pull_out: the ONE part given alone");
                jv *it = jv_map(a);
                jv_set(a, it, "type", S(a, "string"));
                jv_set(a, it, "enum", words_list(a, MUSIC_PARTS));
                jv_set(a, pp, "items", it);
            }
            range(a, param(a, props, "strength", "number", "with rework: how far it is changed, 0 (as it is) to 1 (all new); 0.5 when left out"), 0, 1);
            jv *pcs = param(a, props, "pieces", "array", "2 to 4 recordings of the person's JOINED into one tune in this order, the stretch between each "
                                                         "two made new so that one flows into the next; prompt says what the whole is. Not with from_file"), *one = jv_map(a);
            jv_set(a, one, "type", S(a, "string"));
            jv_set(a, one, "x-file", S(a, "audio"));
            jv_set(a, pcs, "items", one);
            jv_set(a, pcs, "minItems", jv_int(a, 2)), jv_set(a, pcs, "maxItems", jv_int(a, AG_COMPOSE_PIECES));
            range(a, param(a, props, "gap_seconds", "number", "with pieces: how long each stretch made between two of them is, in seconds; 6 when left out"), 1, 30);
        }
        param(a, props, "seed", "integer", "the same seed and words give the same tune again");
    } else if (!strcmp(kind, "paints")) {
        name = "make_picture", gives = "picture";
        const int from = ag_paint_takes(ag_paint_family_of(path));
        char takes[160] = "";
        if (from > 1) snprintf(takes, sizeof(takes), ", or makes one from up to %d of the person's own pictures: several combined, or one changed, the rest of it kept", from);
        else if (from) snprintf(takes, sizeof(takes), ", or makes a variation of one picture of the person's: the same scene, its details painted anew");
        snprintf(about, sizeof(about), "Paints a picture from a description, 256 to 2048 pixels a side (1024 by 1024 its own)%s.", takes);
        snprintf(what, sizeof(what), "Make a picture and save it as a file. %s", about);
        param(a, props, "prompt", "string", "what the picture shows, its style and its light");
        jv_push(a, req, S(a, "prompt"));
        if (from == 1) {
            jv *pics = param(a, props, "pictures", "array", "ONE picture of the person's to make a VARIATION of: the same scene, where things stand kept, its details painted anew (another face, another "
                                                             "bag). It does not give it another style nor change one thing in it, and combines none: another picture model does those"), *one = jv_map(a);
            jv_set(a, one, "type", S(a, "string"));
            jv_set(a, one, "x-file", S(a, "image"));
            jv_set(a, pics, "items", one);
            jv_set(a, pics, "maxItems", jv_int(a, 1));
            jv *sg = param(a, props, "strength", "number", "how much of it is new: 0.6 its own, the same scene with its details redrawn; 0.75 more of it new; from 0.8 little more than where things stand");
            jv_set(a, sg, "minimum", jv_float(a, 0.1)), jv_set(a, sg, "maximum", jv_float(a, 1.0));
        } else if (from) {
            jv *pics = param(a, props, "pictures", "array", "the person's own pictures the new one is made from, 1 to 4, e.g. a person, a product and a place: the prompt says what to take from each, naming "
                                                             "them by their order (\"the woman from image 1 holds the bag from image 2 on the bridge from image 3\"). One alone is changed as the prompt says, "
                                                             "what it does not name kept. Left out, it is painted from the description alone"), *one = jv_map(a);
            jv_set(a, one, "type", S(a, "string"));
            jv_set(a, one, "x-file", S(a, "image"));
            jv_set(a, pics, "items", one);
            jv_set(a, pics, "maxItems", jv_int(a, from));
        }
        jv *sz = param(a, props, "size", "string", "its width x height in pixels: 1024x1024 square, 1344x768 wide, 768x1344 upright. A size or a shape the person asks for goes HERE, words in `prompt` do not "
                                                        "change it; left out, it is square");
        jv_set(a, sz, "pattern", S(a, "^[0-9]{3,4}x[0-9]{3,4}$"));
        range(a, param(a, props, "steps", "integer", "its sampler's steps; left out for the model's own"), 1, 100);
        param(a, props, "seed", "integer", "the same seed and words give the same picture again");
    } else if (!strcmp(kind, "films")) {
        name = "make_film", gives = "film";
        snprintf(about, sizeof(about), "Films a short clip from a description, starting from a picture of the person's, or passing "
                 "through several of them, 64 to 1280 pixels a side.");
        snprintf(what, sizeof(what), "Make a short film and save it as a file. %s", about);
        param(a, props, "prompt", "string", "what happens in the clip, its look and its camera");
        jv_push(a, req, S(a, "prompt"));
        jv *pic = param(a, props, "picture", "string", "a picture of the person's the clip starts from, its first picture; left out, it is "
                                                         "filmed from the description alone");
        jv_set(a, pic, "x-file", S(a, "image"));
        jv *pics = param(a, props, "pictures", "array", "SEVERAL pictures of the person's the clip passes through, in their order, instead of `picture`: it starts at the "
                                                         "first and reaches each of the others at its second (`at`), 2 to 10"), *one = jv_map(a);
        jv_set(a, one, "type", S(a, "string"));
        jv_set(a, one, "x-file", S(a, "image"));
        jv_set(a, pics, "items", one);
        jv_set(a, pics, "maxItems", jv_int(a, 10));
        jv *at = param(a, props, "at", "array", "the second each of `pictures` stands at, in the same order, the first 0; left out, they are spread evenly from the "
                                                "clip's start to its end"), *sec = jv_map(a);
        jv_set(a, sec, "type", S(a, "number"));
        jv_set(a, at, "items", sec);
        range(a, param(a, props, "seconds", "number", "how long the clip is, up to 300 (5 minutes); left out, 5 seconds. Say a length only "
                                                       "where the person asked for one: each second takes its while to film"), 1, 300);
        range(a, param(a, props, "width", "integer", "its width in pixels; left out with `height`, the clip has the shape of the picture it starts from, or is wide"), 64, 1280);
        range(a, param(a, props, "height", "integer", "its height in pixels"), 64, 1280);
        int ow = 0, oh = 0;
        ag_film_own_size(path, &ow, &oh);
        if (ow) {
            jv *own_size = jv_list(a);
            jv_push(a, own_size, jv_int(a, ow)), jv_push(a, own_size, jv_int(a, oh));
            jv_set(a, returns, "size", own_size);
        }
        param(a, props, "seed", "integer", "the same seed and words give the same clip again");
    } else if (!strcmp(kind, "speaks")) {
        name = "speak", gives = "audio";
        char *vs = ag_speak_voices_spoken(path, companions);
        const char *langs = ag_speak_languages(path);
        snprintf(about, sizeof(about), "Says words aloud%s%s.%s%s%s", vs && *vs ? " in one of its voices: " : "", vs && *vs ? vs : "",
                 *langs ? " Its voices speak " : "", langs, *langs ? ". Words in a language its voices do not speak are said by another "
                 "model that speaks it, never by this one." : "");
        snprintf(what, sizeof(what), "Say words aloud and save the speech as a file. %s", about);
        param(a, props, "text", "string", "the words to say");
        jv_push(a, req, S(a, "text"));
        if (vs && *vs) jv_set(a, param(a, props, "voice", "string", "the voice it speaks in; left out for its own"), "enum", comma_list(a, vs));
        if (ag_speak_takes_language(path))
            param(a, props, "language", "string", "the language of the words, a code (ro, en, de, ...) or its name; left out for it to find");
        free(vs);
    } else if (!strcmp(kind, "hears")) {
        name = "hear", gives = NULL;
        snprintf(about, sizeof(about), "Hears a recording and writes down what is said in it.");
        snprintf(what, sizeof(what), "Write down what is said in a recording. %s", about);
        jv *f = param(a, props, "recording", "string", "the person's recording to hear");
        jv_set(a, f, "x-file", S(a, "audio"));
        jv_push(a, req, S(a, "recording"));
        param(a, props, "language", "string", "the language spoken (en, de, ...); left out to hear it");
    } else if (!strcmp(kind, "separates")) {
        name = "separate", gives = "audio";
        snprintf(about, sizeof(about), "Separates a song into its parts (vocals, drums, bass, guitar, piano and the rest), exactly: the parts add "
                 "up to the song. It takes parts OUT of the song (remove) or gives them alone (pull_out).");
        snprintf(what, sizeof(what), "Take parts out of the person's song, or give its parts alone, each saved as a file. %s", about);
        jv *f = param(a, props, "song", "string", "the person's own song");
        jv_set(a, f, "x-file", S(a, "audio"));
        jv_push(a, req, S(a, "song"));
        jv *w = param(a, props, "way", "string", "remove: the song with the parts named left out (a song without its voice: parts [vocals]); "
                                                 "pull_out: each part named, alone");
        jv_set(a, w, "enum", words_list(a, "remove pull_out"));
        jv_push(a, req, S(a, "way"));
        jv *pp = param(a, props, "parts", "array", "the parts: vocals, drums, bass, guitar, piano, other (the rest)");
        jv *it = jv_map(a);
        jv_set(a, it, "type", S(a, "string"));
        jv_set(a, it, "enum", words_list(a, "vocals drums bass guitar piano other"));
        jv_set(a, pp, "items", it);
        jv_push(a, req, S(a, "parts"));
    } else if (!strcmp(kind, "lipsyncs")) {
        name = "sync_lips", gives = "film";
        snprintf(about, sizeof(about), "Makes the lips of the person seen speaking in a shot follow a recorded line, up to 5 minutes. One shot, one speaker at a time; their face is to be seen. Two people in one shot: run it twice, the second on the first one's film, each with their `face` and their own line.");
        snprintf(what, sizeof(what), "Make a speaker's lips in a film say a recorded line, and save the film as a file. %s", about);
        jv *f = param(a, props, "film", "string", "the person's film, one shot, its speaker's face seen");
        jv_set(a, f, "x-file", S(a, "video"));
        jv_push(a, req, S(a, "film"));
        jv *v = param(a, props, "voice", "string", "the recording of the line they say, from the shot's start");
        jv_set(a, v, "x-file", S(a, "audio"));
        jv_push(a, req, S(a, "voice"));
        jv_set(a, param(a, props, "face", "string", "whose lips, ONLY where two people are seen: the one on the left or on the right of the picture"), "enum", words_list(a, "left right"));
    } else if (!strcmp(kind, "writes")) {
        name = "ask", gives = NULL;
        snprintf(about, sizeof(about), "Writes an answer to what it is asked.");
        snprintf(what, sizeof(what), "Ask this model and read its answer. %s", about);
        param(a, props, "prompt", "string", "what to ask it");
        jv_push(a, req, S(a, "prompt"));
    } else return NULL;

    jv *params = jv_map(a), *tool = jv_map(a), *o = jv_map(a);
    jv_set(a, params, "type", S(a, "object"));
    jv_set(a, params, "properties", props);
    jv_set(a, params, "required", req);
    jv_set(a, returns, "files", gives ? S(a, gives) : jv_none());
    jv_set(a, returns, "words", jv_bool(!gives || !strcmp(kind, "separates")));
    jv_set(a, tool, "name", S(a, custom ? position : name));
    char weak[2400], told[4200];
    ag_limitations_line(limits, weak, sizeof(weak));
    snprintf(told, sizeof(told), "%s%s%s", what, weak[0] ? " ITS LIMITATIONS (tell the person the one that matters for what they asked, before you start): " : "", weak);
    if (limits) jv_set(a, o, "limits", limits);
    jv_set(a, tool, "description", S(a, told));
    jv_set(a, tool, "parameters", params);
    jv_set(a, tool, "returns", returns);
    jv_set(a, o, "position", S(a, position));
    jv_set(a, o, "model", S(a, model));
    jv_set(a, o, "title", S(a, title && *title ? title : model));
    jv_set(a, o, "kind", S(a, kind));
    jv_set(a, o, "own", jv_bool(own));
    jv_set(a, o, "about", S(a, about));
    jv_set(a, o, "tool", tool);
    if (!strcmp(kind, "speaks") && *ag_speak_language_codes(path)) jv_set(a, o, "languages", words_list(a, ag_speak_language_codes(path)));
    return o;
}

jv *ag_tool_write_clone(jarena *a, const char *position, const char *model, const char *title, int own, const char *path) {
    if (!ag_speak_makes_voices(path)) return NULL;
    const char *who = title && *title ? title : model;
    jv *props = jv_map(a), *req = jv_list(a), *returns = jv_map(a);
    char about[700], what[900];
    snprintf(about, sizeof(about), "Makes a voice from a recording of a person (their own voice, or anyone's they recorded), kept on this device "
             "under the name given, so %s speaks in it from then on. A longer recording is cut at its speaker's last pause before 10 seconds "
             "of speech, OmniVoice's own advice; a clean recording at a normal level makes a clean voice.", who);
    snprintf(what, sizeof(what), "Clone a voice from a recording. %s", about);
    jv *f = param(a, props, "recording", "string", "the person's recording of the voice, 3 to 10 seconds of one voice speaking at its best");
    jv_set(a, f, "x-file", S(a, "audio"));
    jv_push(a, req, S(a, "recording"));
    jv *nm = param(a, props, "name", "string", "the voice's name, letters, digits, - and _ (e.g. vasile, grandma)");
    jv_set(a, nm, "pattern", S(a, "^[A-Za-z0-9_-]{1,60}$"));
    jv_push(a, req, S(a, "name"));
    param(a, props, "words", "string", "what is said in the recording, when known; left out, it is heard");
    jv *params = jv_map(a), *tool = jv_map(a), *o = jv_map(a);
    jv_set(a, params, "type", S(a, "object"));
    jv_set(a, params, "properties", props);
    jv_set(a, params, "required", req);
    jv_set(a, returns, "files", S(a, "voice"));
    jv_set(a, returns, "words", jv_bool(1));
    jv_set(a, tool, "name", S(a, "clone_voice"));
    jv_set(a, tool, "description", S(a, what));
    jv_set(a, tool, "parameters", params);
    jv_set(a, tool, "returns", returns);
    jv_set(a, o, "position", S(a, position));
    jv_set(a, o, "model", S(a, model));
    jv_set(a, o, "title", S(a, who));
    jv_set(a, o, "kind", S(a, "speaks"));
    jv_set(a, o, "capability", S(a, "clone_voice"));
    jv_set(a, o, "own", jv_bool(own));
    jv_set(a, o, "about", S(a, about));
    jv_set(a, o, "tool", tool);
    return o;
}
