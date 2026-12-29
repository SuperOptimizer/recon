#pragma once
/* Device memory on a card that another process uses too. RECON_GPU_WAIT=SECONDS: an allocation that is refused is asked for again
   every second for that long, before it counts as refused; 0 (the default): refused is refused. For the process that must not fail
   beside one that lives for minutes and falls back by itself (tools/dls/grid.py: a height's volume beside the next height's trial).
   Two processes that both wait and both hold would wait for each other: give it to one of them only. */
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static inline cudaError_t gpu_malloc(void **p, size_t n)
{
    cudaError_t e = cudaMalloc(p, n);
    if (e != cudaErrorMemoryAllocation) return e;
    const char *s = getenv("RECON_GPU_WAIT");
    const int most = s ? atoi(s) : 0;
    int k = 0;
    if (most > 0) fprintf(stderr, "recon: %zu bytes of device memory refused: waiting up to %d s for them\n", n, most);
    for (const struct timespec t = {1, 0}; k < most && e == cudaErrorMemoryAllocation; k++) nanosleep(&t, nullptr), e = cudaMalloc(p, n);
    if (most > 0) fprintf(stderr, "recon: device memory %s after %d s\n", e == cudaSuccess ? "there" : "still refused", k);
    return e;
}
