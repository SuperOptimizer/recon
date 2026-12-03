#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "fbp.h"
#include <stdint.h>
/* GPU backprojection of prepared rows (fbp_slice_row) into a box held on the device.

   The host prepares, per frame, nz rows of Wo + 1 floats (weighted and interpolated in v) and a use flag per slice; the device adds
   each row along its line of the slice with linear interpolation in U, as fbp_bp_slice does on the CPU. Frames are collected in
   batches (pinned host buffers, one per worker); a full batch is uploaded and backprojected under one lock, so the calls are safe from
   any number of threads. The device is the process's (CUDA_VISIBLE_DEVICES picks the card). */
typedef struct bpg bpg;
typedef struct {
    int n, cap;      /* frames held, capacity */
    float *rows;     /* cap x nz x (Wo + 1) */
    uint8_t *use;    /* cap x nz */
    float *ang;      /* cap x 3: U at (ix, iy) = (0, 0), dU per ix, dU per iy */
} bpg_batch;

/* the device box (zeroed) and nbuf batches of cap frames. nullptr (with a message) if there is no device or memory */
bpg *bpg_new(const fbp_geo *G, const fbp_roi *R, int cap, int nbuf);
bpg_batch *bpg_take(bpg *B);              /* a batch from the pool (blocks while all are taken) */
void bpg_give(bpg *B, bpg_batch *b);      /* back to the pool; its frames stay pending */
/* the next frame slot of b (flushing it first when full): rows and use flags to fill, for angle th */
float *bpg_frame(bpg *B, bpg_batch *b, double th, uint8_t **use);
void bpg_flush(bpg *B, bpg_batch *b);     /* backproject b's frames now */
/* flush every batch and copy the box (nz x ny x nx floats) to the host. 0 ok */
int bpg_read(bpg *B, float *vol);
void bpg_free(bpg *B);
int bpg_ok(void);                         /* a device is present */
#ifdef __cplusplus
}
#endif
