#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include <stdint.h>
#include <stdio.h>
/* Observability of one reconstruction run (recon roi / vol): every stage's time against its floor, the device's idle gaps, the
   slowest stage and what to change, printed at the end of the run and, machine-readable, one remark per line:

       recon-remark v1 TAB layer TAB tier TAB key TAB est_ms TAB reason TAB fix

   layer: io, cpu, gpu, write, run; tier 1 the stage that bounds the run, 2 a measured stage, 3 advice; key: the stage (io.fetch,
   io.read, cpu.decode, cpu.prep, cpu.phase, cpu.filter, cpu.bp, gpu.upload, gpu.phase, gpu.filter, gpu.sino, gpu.final, gpu.idle,
   write); est_ms: time above the stage's floor (its whole time where no floor is known), ms; reason: the time, the floor and how the
   floor was found (measured bandwidth or peak, bytes or FLOPs of a model); fix: what to change. RECON_REMARKS=FILE appends the lines
   to FILE as well. Floors: disk read bandwidth measured once on the projection cache's largest file (page cache dropped for it),
   the device's DRAM and host-to-device bandwidths measured once by copies, its FP32 peak from SMs x clock x 128 x 2. */
enum { OBS_CPU = 5, OBS_GPU = 5 };
typedef struct {
    double wall;                 /* s of the boxes (reading, preparing, reconstructing) */
    int threads, boxes;
    int64_t frames;
    double cpu_s[OBS_CPU];       /* thread seconds: decode (with the reads and cache fetches), flat + stitch, phase, filter, backprojection */
    double io_hit_b, io_miss_b, io_src_b, fetch_s;   /* container bytes from the cache, fetched into it (and its seconds), read uncached */
    int gpu;
    double g_busy;               /* s inside the device pipeline's calls */
    double g_ms[OBS_GPU], g_floor_ms[OBS_GPU];   /* device ms and their floors: upload, phase, filter, sino (or direct bp), final */
    double g_idle, g_idle_max;   /* s between the device's calls while the box ran; the longest gap */
    int64_t g_gaps;              /* gaps over 5 ms */
    double dram_gbs, h2d_gbs, h2d_pin_gbs, fp32_tflops;
    double write_s, write_b;
} obs;
void obs_add(obs *a, const obs *b);   /* sums (bandwidths and peaks taken from b where a has none) */
double obs_disk_gbs(void);            /* the projection cache's read bandwidth (0: unknown); measured once */
void obs_report(const obs *o, const char *what);
#ifdef __cplusplus
}
#endif
