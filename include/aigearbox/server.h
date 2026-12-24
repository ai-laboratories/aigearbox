#ifndef AIGEARBOX_SERVER_H
#define AIGEARBOX_SERVER_H

#include "aigearbox/worker.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ag_serve_config {
    ag_worker_config worker;
    char id[256];
    char models[4096];
    char outputs[4096];
    int mosaic;
    char mosaic_home[256];
    char host[64];
    int port;
} ag_serve_config;

int ag_serve(const ag_serve_config *cfg);

#ifdef __cplusplus
}
#endif

#endif
