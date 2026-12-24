#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <cuda_runtime.h>

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) { fprintf(stderr, "usage: card_hog <MiB to leave free> <seconds to hold it> [file]\n"); return 2; }
    const size_t leave = (size_t)atol(argv[1]) << 20, step = (size_t)64 << 20;
    size_t free_b = 0, total = 0;
    if (cudaFree(0) != cudaSuccess) { fprintf(stderr, "no card\n"); return 1; }
    if (argc == 4) {
        printf("card_hog: ready, waiting for %s\n", argv[3]);
        fflush(stdout);
        while (access(argv[3], F_OK) != 0) usleep(20000);
    }
    if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) { fprintf(stderr, "no card\n"); return 1; }
    size_t take = free_b > leave ? free_b - leave : 0;
    void *p = NULL;
    while (take >= step && cudaMalloc(&p, take) != cudaSuccess) take -= step;
    printf("card_hog: took %zu MiB of the %zu MiB free, holding it %s s\n", take >> 20, free_b >> 20, argv[2]);
    fflush(stdout);
    sleep((unsigned)atoi(argv[2]));
    if (p) cudaFree(p);
    printf("card_hog: let it go\n");
    return 0;
}
