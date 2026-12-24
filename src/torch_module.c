#define _GNU_SOURCE
#include "torch_module.h"

#include "card_ram.h"

#include <dlfcn.h>
#include <libgen.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static void *handle;
static char dir[1024];

void *ag_torch_symbol(const char *symbol, char *home, size_t home_len, char *why, size_t why_len) {
    pthread_mutex_lock(&mu);
    if (!handle) {
        char exe[1024];
        const ssize_t l = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (l <= 0) {
            pthread_mutex_unlock(&mu);
            snprintf(why, why_len, "the engine's own folder is not known");
            return NULL;
        }
        exe[l] = 0;
        snprintf(dir, sizeof(dir), "%s", dirname(exe));
        char so[1100];
        snprintf(so, sizeof(so), "%s/libaigearbox_torch.so", dir);
        handle = dlopen(so, RTLD_NOW | RTLD_GLOBAL);
        if (!handle) {
            pthread_mutex_unlock(&mu);
            snprintf(why, why_len, "this engine has no PyTorch module (%s): it was built without libtorch", dlerror());
            return NULL;
        }
    }
    void *sym = dlsym(handle, symbol);
    pthread_mutex_unlock(&mu);
    if (!sym) { snprintf(why, why_len, "the engine's PyTorch module has no %s: it is not this engine's", symbol); return NULL; }
    if (home && home_len) snprintf(home, home_len, "%s", dir);
    return sym;
}

void ag_torch_ram_ask(void) {
    if (!ag_ram_budget) { unsetenv("AG_RAM_BYTES"); return; }
    char b[32];
    snprintf(b, sizeof(b), "%zu", ag_ram_budget);
    setenv("AG_RAM_BYTES", b, 1);
}

size_t ag_torch_ram_took(void) {
    char why[256];
    size_t (*placed)(void) = (size_t (*)(void))ag_torch_symbol("agt_ram_placed", NULL, 0, why, sizeof(why));
    const size_t n = placed ? placed() : 0;
    unsetenv("AG_RAM_BYTES");
    ag_ram_placed += n;
    ag_ram_budget = n >= ag_ram_budget ? 0 : ag_ram_budget - n;
    return n;
}

int ag_torch_built_for(const char *family, const char *entry, int major, int minor) {
    char exe[1024], path[1400];
    const ssize_t l = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (l <= 0 || major <= 0) return 0;
    exe[l] = 0;
    snprintf(path, sizeof(path), "%s/pytorch/%s/sm_%d%d/%s", dirname(exe), family, major, minor, entry);
    return access(path, R_OK) == 0;
}
