#include "cli_help.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "client.h"
#include "jinja.h"
#include "licences.h"
#include "offers.h"

#define AG_CLI_VERSION "0.1.0"
#define AG_SITE "https://ailaboratories.ai"
#define AG_AUTHOR "Vasile Alexandru Alecu"
#define AG_CONTACT "contact@ailaboratories.ai"
#define AG_SOURCE "https://github.com/ai-laboratories/aigearbox"

typedef struct { const char *name, *group, *args, *what, *example; } cli_cmd;

static const char *const GROUPS[] = {"Talk to a model", "Models on this computer", "Positions, tools and Mosaic", "Make things",
                                     "Size a model for this computer (no server needed)", "Run the engine", "About"};

static const cli_cmd CMDS[] = {
    {"run", "Talk to a model", "<model> [prompt] [--ctx N] [--placement card|memory|nvme] [--think on|off] [--verbose]",
     "Ask a model on the server one question, or talk with it in a conversation when no prompt is given (/bye ends it, /? lists its own commands).",
     "aigearbox run hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M \"Write a haiku about rivers\""},
    {"chat", "Talk to a model", "<model.gguf | name --models DIR> [--ctx N] [--placement card|memory|nvme] [--think on|off] [--temp T] "
                                "[--system TEXT] [--max WORDS]",
     "Talk with a model loaded right here in the console, with no server.", "aigearbox chat ./Qwen3.5-9B-Q4_K_M.gguf --ctx 8192"},
    {"agent", "Talk to a model", "[--b64]",
     "The built-in agent: the main position's model leads and every other position's model is one of its tools (/hear <file> says a recording to it).",
     "aigearbox agent"},
    {"requests", "Talk to a model", "", "What each request is doing now: waiting, reading its prompt (how far), or writing (how many words, how fast, "
                                        "its last words), and each model on the card or on its way there.",
     "aigearbox requests"},
    {"list", "Models on this computer", "", "Every model on this computer, its size and when it was changed (ls is the same).", "aigearbox list"},
    {"ps", "Models on this computer", "", "The models loaded now, where (card or memory) and how much of the card each holds.", "aigearbox ps"},
    {"pull", "Models on this computer", "ollama <name[:tag]> | hf <maker>/<repo>[:<quant> | /<file.gguf>]",
     "Fetch a model from Ollama's library or from Hugging Face, with its picture part and its other parts beside it.",
     "aigearbox pull hf unsloth/gemma-4-12b-it-GGUF:Q4_K_M"},
    {"show", "Models on this computer", "<model> [--modelfile | --parameters | --template | --system | --license]",
     "A model's details: its family, size, context, template, settings and licence.", "aigearbox show qwen3.5:9b --license"},
    {"load", "Models on this computer", "<model> [--ctx N] [--slots N] [--placement card|memory|nvme] [--card N] [--cards N,M]",
     "Load a model now with the settings given, so its first answer does not wait.", "aigearbox load qwen3.5:9b --ctx 32768"},
    {"stop", "Models on this computer", "<model>", "Let a model go from the card and the memory (unload is the same).", "aigearbox stop qwen3.5:9b"},
    {"rm", "Models on this computer", "<model>...", "Delete models from this computer.", "aigearbox rm llama3.2:1b"},
    {"cp", "Models on this computer", "<model> <new name>", "Copy a model under a new name (its files are shared, not copied).",
     "aigearbox cp qwen3.5:9b my-assistant"},
    {"create", "Models on this computer", "<new> --from <model> [key=value ...] | <new> -f <Modelfile>",
     "Make a model of your own from another, with its own settings, instructions or template.",
     "aigearbox create helper --from qwen3.5:9b temperature=0.3"},
    {"card", "Models on this computer", "<model> [set key=value ... | unset key ... | reset]",
     "A model's card: the settings it is loaded and answers with (context, cache bits, sampling, instructions).",
     "aigearbox card qwen3.5:9b set context_size=65536"},
    {"test", "Models on this computer", "<model> [load settings] [--own]",
     "Find the largest conversation this computer holds for a model, reading it whole and writing at its end, and keep it as its card.",
     "aigearbox test hf.co/sensenova/SenseNova-Loop-9B-GGUF:Q4_K_M"},
    {"licences", "Models on this computer", "| licence accept|refuse <model>",
     "Every model's licence whole; a model is used only once its licence is accepted on this computer.",
     "aigearbox licence accept qwen3.5:9b"},
    {"limitations", "Models on this computer", "[model]", "What each model on this computer can do, and what it is not good at.",
     "aigearbox limitations"},
    {"positions", "Positions, tools and Mosaic", "| position <position> <model> [--add] | position <p> --clear | position <p> [<model>] --drop",
     "The engine's positions (main, internal, vision, classifier, stt, tts, image, video, music, lipsync, and your own) and the model each holds; "
     "a request may name a position instead of a model.",
     "aigearbox position main hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"},
    {"tools", "Positions, tools and Mosaic", "", "Every tool the engine writes from a position's model, and what each takes.", "aigearbox tools"},
    {"tool", "Positions, tools and Mosaic", "<position> [key=value ...] [--model M] [-o DIR]",
     "Run a position's tool with its arguments; the files it makes are written into DIR.",
     "aigearbox tool image prompt=\"a lighthouse at dawn\""},
    {"mosaic", "Positions, tools and Mosaic", "| mosaic on [--home <model>] | mosaic off | mosaic wait <after jobs s> <after runs s>",
     "Mosaic (experimental): every position on one card, as many models loaded as fit and the rest swapping in when asked; the thinking "
     "model comes back after.",
     "aigearbox mosaic on"},
    {"hear", "Make things", "<model> <recording> [--translate] [--language L] [--format json|text|srt|vtt|verbose_json]",
     "Write a recording as words; --translate writes it in English.", "aigearbox hear whisper-large-v3-turbo meeting.m4a --format srt"},
    {"speak", "Make things", "<model> <words> [--voice V] [--speed S] [--language L] [--format wav|mp3|opus|aac|flac|pcm] [-o FILE]",
     "Say the words aloud as a sound file.", "aigearbox speak kokoro \"Good morning\" --voice af_heart -o hello.wav"},
    {"voices", "Make things", "<model> | <model> make <name> <recording> \"<what it says>\" | <model> rm <name>",
     "A speaking model's own voices, made from your recordings; speak says one with --voice.",
     "aigearbox voices omnivoice make grandpa grandpa.wav \"Hello, it is me.\""},
    {"paint", "Make things", "<model> <words> [--size WxH] [--seed S] [--steps N] [--picture FILE]... [-o FILE]",
     "Make a picture from the words, or from a picture of yours, as a PNG.", "aigearbox paint z-image-turbo \"a red fox in snow\" --size 1024x1024"},
    {"compose", "Make things", "<model> <words> [--seconds N] [--seed S] [--lyrics TEXT] [--audio FILE [--rework | --redo FROM TO | --add PARTS | "
                               "--pull-out PART]] [-o FILE]",
     "Make music from the words as a WAV, or continue, rework, redo or add to a piece of yours.",
     "aigearbox compose acestep \"calm piano, rain\" --seconds 60"},
    {"film", "Make things", "<model> <words> [--picture FILE[@SECOND]]... [--seconds N] [--width W] [--height H] [--seed S] [-o FILE]",
     "Make a short film from the words, or starting from your pictures, as an MP4.", "aigearbox film ltx \"waves at sunset\" --seconds 5"},
    {"separate", "Make things", "<model> <song> [--parts vocals,drums,bass,other,guitar,piano] [--remove] [-o DIR]",
     "Take a song's parts out alone, or give the song without them (--remove), as WAV files.",
     "aigearbox separate demucs song.mp3 --parts vocals --remove"},
    {"lipsync", "Make things", "<model> <film> <voice> [--face left|right] [--steps N] [--seed S] [-o FILE]",
     "Make the speaker in a shot say a new line, their lips moving with it, as an MP4.", "aigearbox lipsync latentsync shot.mp4 line.wav"},
    {"embed", "Make things", "<model> <text> [--json]", "A text's vector for search and comparison: its size and first numbers, or all of it.",
     "aigearbox embed embeddinggemma \"the quick brown fox\""},
    {"decide", "Make things", "<model> \"<what is known>\" \"<a yes or no question>\" | <model> --file <request.json>",
     "Ask the Decision Model: how likely the answer is yes, or a whole request of choices and scores.",
     "aigearbox decide tev1:4b \"The user asked for a picture\" \"Is a picture model needed?\""},
    {"cards", "Size a model for this computer (no server needed)", "[--json]",
     "This computer's graphics cards, their memory, their speed and what is free now.", "aigearbox cards"},
    {"suggest", "Size a model for this computer (no server needed)", "<position> [--json]",
     "The models that fit this computer for a position, the most capable first, with how much of the card each takes and how fast it writes.",
     "aigearbox suggest main"},
    {"check", "Size a model for this computer (no server needed)",
     "<model.gguf | name --models DIR | name --from ollama|hf> [--placement card|memory|nvme] [--ctx N] [--slots N] [--card N] [--json]",
     "Whether a model fits this computer before anything is fetched: its size, where its parts go (card, memory, NVMe drive) and what is left.",
     "aigearbox check hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M --from hf"},
    {"options", "Size a model for this computer (no server needed)", "<model.gguf | name --models DIR> [--ctx N] [--slots N] [--json]",
     "Every way a model can be placed here, and the largest conversation each holds.", "aigearbox options ./model.gguf"},
    {"settings", "Size a model for this computer (no server needed)", "<model.gguf | name --models DIR | name --from ollama|hf> [--json]",
     "The settings the engine would give a model on this computer.", "aigearbox settings qwen3.5:9b --from ollama"},
    {"serve", "Run the engine", "[<model.gguf>] [--models DIR] [--placement card|memory|nvme] [--ctx N] [--slots N] [--threads N] [--card N] "
                                "[--host ADDR] [--port N] [--mosaic on|off] [--mosaic-home <model>] [--outputs DIR]",
     "Start the server: OpenAI's doors (/v1/chat/completions, /v1/embeddings, /v1/audio, /v1/images) and the engine's own (/aigearbox), on port 8080.",
     "aigearbox serve --models ~/models --port 8080"},
    {"version", "Run the engine", "", "The server's version and where it answers.", "aigearbox version"},
    {"help", "About", "[command]", "Every command, or one command's arguments, what it does and an example.", "aigearbox help pull"},
    {"about", "About", "[capabilities | models | use | limitations | licence]",
     "The engine, its author and its licence; or one page: what it can do, the models it offers, how to use it, its limitations, its licence.",
     "aigearbox about models"},
};
#define N_CMDS (sizeof(CMDS) / sizeof(*CMDS))

void ag_cli_help_list(FILE *f) {
    fprintf(f, "AIGearbox %s, the engine for your own models, by AI Laboratories (%s)\n\n"
               "usage: aigearbox <command> [arguments]          aigearbox help <command> says more of one\n",
            AG_CLI_VERSION, AG_SITE);
    for (size_t g = 0; g < sizeof(GROUPS) / sizeof(*GROUPS); g++) {
        fprintf(f, "\n%s\n", GROUPS[g]);
        for (size_t i = 0; i < N_CMDS; i++) {
            if (strcmp(CMDS[i].group, GROUPS[g]) != 0) continue;
            const char *w = CMDS[i].what, *dot = strchr(w, '.');
            const int n = dot ? (int)(dot - w) : (int)strlen(w);
            fprintf(f, "  %-12s %.*s\n", CMDS[i].name, n, w);
        }
    }
    fprintf(f, "\nThe commands that talk to a model ask the server at AIGEARBOX_HOST, else http://127.0.0.1:8080 (start one with: aigearbox serve).\n");
}

int ag_cli_help(int argc, char **argv) {
    if (argc < 3) {
        ag_cli_help_list(stdout);
        return 0;
    }
    const char *want = !strcmp(argv[2], "ls") ? "list" : !strcmp(argv[2], "unload") ? "stop" : !strcmp(argv[2], "licence") ? "licences"
                     : !strcmp(argv[2], "position") ? "positions" : argv[2];
    for (size_t i = 0; i < N_CMDS; i++) {
        if (strcmp(CMDS[i].name, want) != 0) continue;
        printf("aigearbox %s%s%s\n\n  %s\n\n  Example: %s\n", CMDS[i].name, *CMDS[i].args ? " " : "", CMDS[i].args, CMDS[i].what, CMDS[i].example);
        return 0;
    }
    fprintf(stderr, "Error: %s is not a command of AIGearbox (aigearbox help lists them)\n", argv[2]);
    return 2;
}

static int colour_on(void) {
    const char *f = getenv("AG_COLOR");
    if (f && *f) return strcmp(f, "0") != 0;
    if (getenv("NO_COLOR")) return 0;
    const char *t = getenv("TERM");
    return isatty(1) && !(t && !strcmp(t, "dumb"));
}

static void fg(int on, int r, int g, int b) { if (on) printf("\x1b[38;2;%d;%d;%dm", r, g, b); }
static void bg(int on, int r, int g, int b) { if (on) printf("\x1b[48;2;%d;%d;%dm", r, g, b); }
static void reset(int on) { if (on) printf("\x1b[0m"); }

static void mix(const unsigned char s[][3], int n, double t, int out[3]) {
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    const double x = t * (n - 1);
    int i = (int)x;
    if (i > n - 2) i = n - 2;
    const double f = x - i;
    for (int k = 0; k < 3; k++) out[k] = (int)(s[i][k] + (s[i + 1][k] - s[i][k]) * f + 0.5);
}

static void banner(void) {
    static const char *const A[6] = {"  ▄███▄  ", " ███▀███ ", "███   ███",
                                     "█████████", "███   ███", "███   ███"};
    static const unsigned char Ac[6][3] = {{34, 211, 238}, {14, 165, 233}, {2, 132, 199}, {3, 105, 161}, {7, 89, 133}, {12, 74, 110}};
    static const unsigned char Ic[6][3] = {{253, 224, 71}, {251, 191, 36}, {245, 158, 11}, {249, 115, 22}, {234, 88, 12}, {194, 65, 12}};
    static const char LABS[4] = {'L', 'A', 'B', 'S'};
    static const unsigned char Pc[3][3] = {{56, 189, 248}, {59, 130, 246}, {124, 58, 237}};
    static const char *const GB[6][9] = {{" ", " ", "▄", "█", "█", "█", "▄", " ", " "},
                                         {" ", " ", "▀", "█", "█", "█", "▀", " ", " "},
                                         {" ", " ", " ", " ", "█", " ", " ", " ", " "},
                                         {"▗", "▄", "▄", "▄", "▀", "▄", "▄", "▄", "▖"},
                                         {"█", "█", "█", "█", "█", "█", "█", "█", "█"},
                                         {"▝", "▀", "▀", "▀", "▀", "▀", "▀", "▀", "▘"}};
    static const unsigned char Kc[2][3] = {{252, 211, 77}, {234, 88, 12}};
    static const unsigned char Gc[2][3] = {{56, 189, 248}, {37, 99, 235}};
    const int on = colour_on();
    char title[96], who[160];
    snprintf(title, sizeof(title), "AIGearbox %s", AG_CLI_VERSION);
    snprintf(who, sizeof(who), "by %s, AI Laboratories", AG_AUTHOR);
    const char *lines[3] = {"Multimodal inference engine", who, AG_SITE};
    size_t w = strlen(title) + 2;
    for (int i = 0; i < 3; i++) if (strlen(lines[i]) > w) w = strlen(lines[i]);
    w += 4;
    printf("\n");
    for (int r = 0; r < 6; r++) {
        printf("  ");
        fg(on, Ac[r][0], Ac[r][1], Ac[r][2]), printf("%s", A[r]), reset(on);
        printf(" ");
        fg(on, Ic[r][0], Ic[r][1], Ic[r][2]), printf("███"), reset(on);
        printf("  ");
        for (int c = 0; c < 7; c++) {
            int k[3];
            mix(Pc, 3, r / 5.0 * 0.75 + c / 6.0 * 0.25, k);
            if (r == 0 || r == 5) {
                if (on) fg(on, k[0], k[1], k[2]), printf("%s", c == 0 ? (r ? "▝" : "▗") : c == 6 ? (r ? "▘" : "▖") : c == 1 || c == 5 ? (r ? "▀" : "▄") : "█");
                else printf("%s", c == 0 ? (r ? "╰" : "╭") : c == 6 ? (r ? "╯" : "╮") : "─");
            } else if (on) {
                bg(on, k[0], k[1], k[2]), printf("\x1b[1;38;2;255;255;255m%c", c == 3 ? LABS[r - 1] : ' ');
            } else if (c == 0 || c == 6) {
                printf("│");
            } else {
                printf("%c", c == 3 ? LABS[r - 1] : ' ');
            }
            reset(on);
        }
        printf("   ");
        for (int c = 0; c < 9; c++) {
            int k[3];
            if (r <= 1) mix(Kc, 2, r, k);
            else if (r == 2 || (r == 3 && c == 4)) k[0] = 209, k[1] = 213, k[2] = 219;
            else mix(Gc, 2, c / 8.0, k);
            if (*GB[r][c] != ' ') fg(on, k[0], k[1], k[2]);
            if (r == 3 && c == 4) {
                mix(Gc, 2, 0.5, k);
                bg(on, k[0], k[1], k[2]);
            }
            printf("%s", !on && r == 3 && c == 4 ? "█" : GB[r][c]);
            reset(on);
        }
        if (on) printf("\x1b[1;38;2;255;255;255m");
        printf("  %-8s", r == 2 ? "AI" : r == 3 ? "Gearbox" : "");
        reset(on);
        printf("  ");
        if (on) printf("\x1b[38;5;240m");
        if (r == 0 || r == 5) {
            printf(r == 0 ? "╭" : "╰");
            for (size_t k = 0; k < w; k++) printf("─");
            printf(r == 0 ? "╮" : "╯");
        } else {
            printf("│ ");
            reset(on);
            if (r == 1) {
                fg(on, 217, 119, 72), printf("✻"), reset(on);
                if (on) printf("\x1b[1m");
                printf(" %s", title);
                reset(on);
                for (size_t k = strlen(title) + 2; k < w - 1; k++) printf(" ");
            } else {
                if (on) printf("\x1b[38;5;250m");
                printf("  %s", lines[r - 2]);
                reset(on);
                for (size_t k = strlen(lines[r - 2]) + 2; k < w - 1; k++) printf(" ");
            }
            if (on) printf("\x1b[38;5;240m");
            printf("│");
        }
        reset(on);
        printf("\n");
    }
    printf("\n");
}

static void page_capabilities(void) {
    printf("What AIGearbox can do\n\n"
           "  Thinking and writing     a model answers, reasons and calls tools, reading pictures itself where it has a picture part\n"
           "  Reading pictures         a picture, a screenshot or a scanned page read and described\n"
           "  Embeddings               a text's (or a picture's) vector, for search and comparison\n"
           "  Hearing                  a recording written as words, or translated into English\n"
           "  Speaking                 words said aloud, in a voice of its own or one made from your recording\n"
           "  Pictures                 a picture made from words, or from pictures of yours\n"
           "  Music                    music made from words and lyrics, or a piece of yours continued, reworked or added to\n"
           "  Video                    a short film made from words, or from your pictures\n"
           "  Lip sync                 a speaker in a shot made to say a new line\n"
           "  Separating               a song's parts taken out (its voice, its drums) or the song without them\n"
           "  Deciding                 a Decision Model's yes or no, choice or score, in a fraction of a second\n"
           "  Positions                one model for each kind of work (main, internal, vision, classifier, stt, tts, image, video,\n"
           "                           music, lipsync and your own), each a tool your agents can use\n"
           "  Mosaic                   every position on one graphics card, models swapping in as they are asked for\n"
           "  Mixture of experts       a large model's experts kept in memory or read from an NVMe drive, its other layers on the card\n"
           "  MTP guesses              a model's own next-word guesses checked in one pass, for more words a second where it has them\n"
           "  The live view            what each request is doing now: reading, writing, how fast, its last words\n"
           "  Checks before fetching   whether a model fits this computer, where its parts go and how fast it writes, before a byte is fetched\n"
           "  OpenAI's doors, so the programs and libraries made for OpenAI work with AIGearbox as they are; models fetched from\n"
           "  Hugging Face or from Ollama's library by their own names\n");
}

static int on_position(const ag_offer *o, const char *pos) {
    char key[40];
    snprintf(key, sizeof(key), " %s ", pos);
    return strstr(o->positions, key) != NULL;
}

static void page_models(void) {
    static const struct { const char *pos, *title; } P[] = {
        {"main", "Thinking (the main position)"}, {"vision", "Reading pictures"}, {"classifier", "Deciding"}, {"stt", "Hearing"},
        {"tts", "Speaking"}, {"image", "Pictures"}, {"music", "Music"}, {"video", "Video"}, {"lipsync", "Lip sync"}, {"separating", "Separating"}};
    printf("The models AIGearbox offers, the most capable first (aigearbox suggest <position> says which fit this computer)\n");
    for (size_t p = 0; p < sizeof(P) / sizeof(*P); p++) {
        int shown = 0;
        for (size_t i = 0; i < AG_N_OFFERS; i++) {
            const ag_offer *o = &AG_OFFERS[i];
            if (!on_position(o, P[p].pos)) continue;
            if (!shown++) printf("\n%s\n", P[p].title);
            printf("  %-28s %s\n", o->model, o->builds[0].name ? o->builds[0].name : "");
        }
    }
    printf("\nAny other model of a family AIGearbox runs can be fetched by its own name, from Hugging Face (hf.co/<maker>/<repo>:<quant>)\n"
           "or from Ollama (name:tag): aigearbox check <name> --from hf|ollama says first whether it runs and fits.\n");
}

static void page_use(void) {
    printf("How to use AIGearbox\n\n"
           "  1. Start the server, with the folder that keeps your models:\n"
           "       aigearbox serve --models ~/models\n"
           "  2. See which models fit this computer, then fetch one:\n"
           "       aigearbox suggest main\n"
           "       aigearbox pull hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M\n"
           "  3. Accept its licence, then talk with it:\n"
           "       aigearbox licence accept hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M\n"
           "       aigearbox run hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M\n"
           "  4. Give each kind of work its model, and let your programs name the position:\n"
           "       aigearbox position main hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M\n"
           "       aigearbox position image hf.co/leejet/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K.gguf\n"
           "  5. Use it from any program made for OpenAI, at http://127.0.0.1:8080:\n"
           "       curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \\\n"
           "         -d '{\"model\": \"main\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}]}'\n"
           "     OpenAI's doors: /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/audio/transcriptions, /v1/audio/speech,\n"
           "     /v1/images/generations, /v1/models; the engine's own: /aigearbox/pull, /aigearbox/positions, /aigearbox/requests.\n"
           "  6. Watch what it is doing, and let a model go when you are done:\n"
           "       aigearbox requests\n"
           "       aigearbox stop hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M\n\n"
           "  On another computer, set AIGEARBOX_HOST=http://<its address>:8080 and every command asks that server.\n"
           "  aigearbox help lists every command; aigearbox help <command> explains one.\n");
}

static void page_limitations(void) {
    if (ag_cli_server_up()) {
        printf("What each model on this computer can do, and what it is not good at (from the server at %s)\n\n", ag_cli_host());
        char *argv[] = {"aigearbox", "limitations", NULL};
        ag_cli_client(2, argv);
        return;
    }
    printf("What each family of models can do, and what it is not good at (no server answers at %s, so this is the engine's own list;\n"
           "with one running, aigearbox limitations says it of each model on this computer)\n", ag_cli_host());
    jarena *a = jarena_new();
    const jv *all = ag_json_beside(a, "limitations.json", "AIGEARBOX_LIMITATIONS");
    const jv *fams = all ? jv_get(all, "families") : NULL;
    for (size_t i = 0; fams && fams->t == J_MAP && i < fams->u.m.n; i++) {
        const jv *f = fams->u.m.v[i], *name = jv_get(f, "name");
        printf("\n%s\n", name && name->t == J_STR ? name->u.s.s : fams->u.m.k[i]->u.s.s);
        const char *keys[2] = {"can", "limitations"}, *heads[2] = {"  it can:", "  it is not good at:"};
        for (int k = 0; k < 2; k++) {
            const jv *l = jv_get(f, keys[k]);
            if (!l || l->t != J_LIST || !l->u.l.n) continue;
            printf("%s\n", heads[k]);
            for (size_t j = 0; j < l->u.l.n; j++)
                if (l->u.l.a[j]->t == J_STR) printf("    - %s\n", l->u.l.a[j]->u.s.s);
        }
    }
    if (!fams || fams->t != J_MAP) printf("\n  The engine's list of limitations is not beside this program.\n");
    jarena_free(a);
}

static void page_licence(void) {
    printf("Licence\n\n"
           "  AIGearbox is source-available, under the Apache License, Version 2.0, with the AI Laboratories Restriction:\n\n"
           "    You may not use AIGearbox, in whole or in part, in a commercial product or service that copies features of\n"
           "    FlowFoundry or of any other AI Laboratories product, unless AI Laboratories has agreed to it in writing.\n"
           "    To ask for such an agreement, write to %s.\n\n"
           "  Any other use is under the Apache License, Version 2.0. The whole text is in LICENSE, and the work of others AIGearbox\n"
           "  carries is in NOTICE, beside the engine's source (%s).\n\n"
           "  The work of others it carries, each under its own licence: ggml and the code ported from llama.cpp (MIT), NVIDIA\n"
           "  CUTLASS (BSD 3-Clause), stb_image (public domain or MIT), misaki's dictionaries and a graphemes to phonemes model\n"
           "  (Apache 2.0), spaCy's English tokenizer cases (MIT); in its device image PyTorch (BSD 3-Clause), NVIDIA's CUDA\n"
           "  libraries (NVIDIA's licences), Kokoro's programs (Apache 2.0) and FFmpeg (GPL 2 or later, run as its own program).\n\n"
           "  The models it fetches are their makers' own, each under its own licence: aigearbox licences shows each whole, and a\n"
           "  model is used only once its licence is accepted on this computer.\n",
           AG_CONTACT, AG_SOURCE);
}

static void page_about(void) {
    banner();
    printf("  Author        %s\n  Made by       AI Laboratories, %s\n  Contact       %s\n  Source        %s\n"
           "  Licence       Apache License 2.0 with the AI Laboratories Restriction (aigearbox about licence)\n\n"
           "  AIGearbox runs your own models on your own computer: thinking, pictures, hearing, speaking, music, video, lip sync\n"
           "  and more, one model for each kind of work, on its graphics card, in its memory or from its NVMe drive. It runs on its\n"
           "  own, or as the engine of FlowFoundry on a person's compute device.\n",
           AG_AUTHOR, AG_SITE, AG_CONTACT, AG_SOURCE);
}

int ag_cli_about(int argc, char **argv) {
    const char *what = argc > 2 ? argv[2] : "";
    if (!*what) page_about();
    else if (!strcmp(what, "capabilities")) page_capabilities();
    else if (!strcmp(what, "models")) page_models();
    else if (!strcmp(what, "use")) page_use();
    else if (!strcmp(what, "limitations")) page_limitations();
    else if (!strcmp(what, "licence") || !strcmp(what, "license")) page_licence();
    else {
        fprintf(stderr, "usage: aigearbox about [capabilities | models | use | limitations | licence]\n");
        return 2;
    }
    return 0;
}

static int line_in(const char *ask, char *out, size_t n) {
    printf("%s", ask);
    fflush(stdout);
    if (!fgets(out, (int)n, stdin)) return 0;
    out[strcspn(out, "\r\n")] = 0;
    return 1;
}

static int client(int argc, const char *a1, const char *a2, const char *a3) {
    char *argv[5] = {"aigearbox", (char *)a1, (char *)a2, (char *)a3, NULL};
    return ag_cli_client(argc, argv);
}

int ag_cli_menu(void) {
    banner();
    char in[1024];
    for (;;) {
        printf("  1  Models on this computer\n  2  Pull a model\n  3  Chat with a model\n  4  What the engine is doing now\n  5  Positions\n"
               "  6  Capabilities\n  7  Supported models\n  8  How to use the engine\n  9  Limitations\n 10  Licence and about\n  0  Exit\n\n");
        if (!line_in("Choose: ", in, sizeof(in))) { printf("\n"); return 0; }
        const int k = atoi(in);
        printf("\n");
        if (!strcmp(in, "0") || !strcmp(in, "q") || !strcmp(in, "exit")) return 0;
        if (k == 1) client(2, "list", NULL, NULL);
        else if (k == 2) {
            char name[900];
            if (!line_in("The model's name (hf.co/<maker>/<repo>:<quant> from Hugging Face, or name:tag from Ollama): ", name, sizeof(name))) return 0;
            if (!strncmp(name, "hf.co/", 6)) client(4, "pull", "hf", name + 6);
            else if (*name) client(4, "pull", "ollama", name);
        } else if (k == 3) {
            char name[900];
            if (!line_in("The model to talk with (its name, or a position such as main): ", name, sizeof(name))) return 0;
            if (*name) client(3, "run", name, NULL);
        } else if (k == 4) client(2, "requests", NULL, NULL);
        else if (k == 5) client(2, "positions", NULL, NULL);
        else if (k == 6) page_capabilities();
        else if (k == 7) page_models();
        else if (k == 8) page_use();
        else if (k == 9) page_limitations();
        else if (k == 10) page_about(), printf("\n"), page_licence();
        else printf("Choose a number from 0 to 10.\n");
        printf("\n");
    }
}
