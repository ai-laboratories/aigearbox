#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aigearbox/server.h"
#include "chat_console.h"
#include "client.h"
#include "cli_help.h"
#include "card_share.h"
#include "machine.h"
#include "quantize.h"

static int usage(void) {
    ag_cli_help_list(stderr);
    return 2;
}

static int chat_main(int argc, char **argv) {
    if (argc < 3 || !strncmp(argv[2], "--", 2)) return usage();
    ag_console_config c;
    memset(&c, 0, sizeof(c));
    snprintf(c.model, sizeof(c.model), "%s", argv[2]);
    c.placement = AG_PLACE_CARD_MEMORY;
    c.n_ctx = 8192;
    c.think = 1;
    c.temp = -1;
    c.max_words = 4096;
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    c.n_threads = cpus > 1 ? (int)((cpus + 1) / 2) : 1;
    for (int i = 3; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) return usage();
        if (!strcmp(k, "--ctx")) c.n_ctx = atoi(v);
        else if (!strcmp(k, "--threads")) c.n_threads = atoi(v);
        else if (!strcmp(k, "--card")) c.card = atoi(v);
        else if (!strcmp(k, "--placement")) c.placement = !strcmp(v, "card") ? AG_PLACE_CARD : !strcmp(v, "nvme") ? AG_PLACE_CARD_MEMORY_NVME : AG_PLACE_CARD_MEMORY;
        else if (!strcmp(k, "--think")) c.think = strcmp(v, "off") != 0;
        else if (!strcmp(k, "--temp")) c.temp = (float)atof(v);
        else if (!strcmp(k, "--system")) snprintf(c.system, sizeof(c.system), "%s", v);
        else if (!strcmp(k, "--models")) snprintf(c.models, sizeof(c.models), "%s", v);
        else if (!strcmp(k, "--max")) c.max_words = atoi(v);
        else return usage();
        i++;
    }
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { c.keep_split = 1; c.n_layers_experts_in_memory = atoi(ncm); }
    return ag_console_chat(&c);
}

int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--card-extra") != 0) continue;
        ag_check_card_extra = (size_t)strtoull(argv[i + 1], NULL, 10);
        for (int j = i; j + 2 <= argc; j++) argv[j] = argv[j + 2];
        argc -= 2;
        break;
    }
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--memory-extra") != 0) continue;
        ag_check_memory_extra = (size_t)strtoull(argv[i + 1], NULL, 10);
        for (int j = i; j + 2 <= argc; j++) argv[j] = argv[j + 2];
        argc -= 2;
        break;
    }
    if (argc < 2) {
        const char *force = getenv("AG_MENU");
        if ((isatty(0) && isatty(1)) || (force && !strcmp(force, "1"))) return ag_cli_menu();
        return usage();
    }
    if (!strcmp(argv[1], "help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) return ag_cli_help(argc, argv);
    if (!strcmp(argv[1], "about")) return ag_cli_about(argc, argv);
    if (!strcmp(argv[1], "licence-text") || !strcmp(argv[1], "license")) {
        char *page[] = {"aigearbox", "about", "licence", NULL};
        return ag_cli_about(3, page);
    }
    if (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-v")) { printf("AIGearbox 0.1.0, by AI Laboratories (https://ailaboratories.ai)\n"); return 0; }
    if (argc >= 2 && (!strcmp(argv[1], "cards") || !strcmp(argv[1], "check") || !strcmp(argv[1], "options") || !strcmp(argv[1], "suggest") ||
                      !strcmp(argv[1], "settings")) && ag_card_on_wsl()) {
        size_t used = 0;
        if (ag_card_used(0, &used) == 0) ag_card_others = used;
    }
    if (argc == 3 && !strcmp(argv[1], "peak")) {
        size_t total = 0, first = 0, most = 0, u = 0;
        if (ag_card_memory_bus(argv[2], &total, &first) != 0) { printf("0 0 0 0\n"); return 1; }
        most = u = first;
        struct pollfd pf = {0, POLLIN, 0};
        for (;;) {
            if (ag_card_memory_bus(argv[2], &total, &u) == 0 && u > most) most = u;
            const int r = poll(&pf, 1, 100);
            if (r < 0 && errno != EINTR) break;
            if (r > 0) {
                char b[64];
                if (read(0, b, sizeof(b)) <= 0) break;
            }
        }
        (void)ag_card_memory_bus(argv[2], &total, &u);
        printf("%zu %zu %zu %zu\n", first, most, total, u);
        return 0;
    }
    if (!strcmp(argv[1], "quantize")) return ag_cli_quantize(argc, argv);
    const int crc = ag_cli_client(argc, argv);
    if (crc != -1) return crc;
    if (argc >= 2 && !strcmp(argv[1], "chat")) return chat_main(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "cards")) return ag_cli_cards(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "check")) { const int r = ag_cli_check(argc, argv); return r == 2 ? usage() : r; }
    if (argc >= 2 && !strcmp(argv[1], "options")) { const int r = ag_cli_options(argc, argv); return r == 2 ? usage() : r; }
    if (argc >= 2 && !strcmp(argv[1], "suggest")) { const int r = ag_cli_suggest(argc, argv); return r == 2 ? usage() : r; }
    if (argc >= 2 && !strcmp(argv[1], "settings")) { const int r = ag_cli_settings(argc, argv); return r == 2 ? usage() : r; }
    if (argc < 2 || strcmp(argv[1], "serve") != 0) return usage();
    ag_serve_config c;
    memset(&c, 0, sizeof(c));
    int first = 2;
    if (argc > 2 && strncmp(argv[2], "--", 2) != 0) snprintf(c.worker.model, sizeof(c.worker.model), "%s", argv[first++]);
    const char *mp = getenv("AIGEARBOX_MODELS");
    if (mp && *mp) snprintf(c.models, sizeof(c.models), "%s", mp);
    const char *mo = getenv("AIGEARBOX_MOSAIC");
    if (mo && (!strcmp(mo, "1") || !strcmp(mo, "on"))) c.mosaic = 1;
    c.worker.placement = AG_PLACE_CARD_MEMORY;
    c.worker.n_ctx = 4096;
    c.worker.n_slots = 1;
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    c.worker.n_threads = cpus > 1 ? (int)((cpus + 1) / 2) : 1;
    snprintf(c.host, sizeof(c.host), "0.0.0.0");
    c.port = 8080;
    for (int i = first; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) return usage();
        if (!strcmp(k, "--id")) snprintf(c.id, sizeof(c.id), "%s", v);
        else if (!strcmp(k, "--models")) snprintf(c.models, sizeof(c.models), "%s", v);
        else if (!strcmp(k, "--placement")) c.worker.placement = !strcmp(v, "card") ? AG_PLACE_CARD : !strcmp(v, "nvme") ? AG_PLACE_CARD_MEMORY_NVME : AG_PLACE_CARD_MEMORY;
        else if (!strcmp(k, "--ctx")) c.worker.n_ctx = atoi(v);
        else if (!strcmp(k, "--slots")) c.worker.n_slots = atoi(v);
        else if (!strcmp(k, "--threads")) c.worker.n_threads = atoi(v);
        else if (!strcmp(k, "--card")) c.worker.card = atoi(v);
        else if (!strcmp(k, "--host")) snprintf(c.host, sizeof(c.host), "%s", v);
        else if (!strcmp(k, "--port")) c.port = atoi(v);
        else if (!strcmp(k, "--mosaic")) c.mosaic = !strcmp(v, "on");
        else if (!strcmp(k, "--mosaic-home")) snprintf(c.mosaic_home, sizeof(c.mosaic_home), "%s", v);
        else if (!strcmp(k, "--outputs")) snprintf(c.outputs, sizeof(c.outputs), "%s", v);
        else return usage();
        i++;
    }
    if (!c.worker.model[0] && !c.models[0]) return usage();
    const char *ncm = getenv("AG_N_CPU_MOE");
    if (ncm && *ncm) { c.worker.keep_split = 1; c.worker.n_layers_experts_in_memory = atoi(ncm); }
    return ag_serve(&c);
}
