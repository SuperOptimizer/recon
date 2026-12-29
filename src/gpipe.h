#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "fbp.h"
#include "obs.h"
#include "prep.h"
#include <stdint.h>
/* The device half of a reconstruction: from stitched transmission rows to the backprojected box, all on the GPU.

   Per call, two frames (packed as the real and imaginary parts of one complex array, as prep_phase does on the CPU): Paganin phase
   retrieval with edge padding (2-D FFT), unsharp mask, -log (prep_phase); half-acquisition weights and the ramp filter
   (fbp_filter_rows); the filtered bands stay on the device in a batch of slots with their per-slice weights and rows (fbp_slice_w),
   and a full batch is backprojected into the device box (linear in v and U, as fbp_backproject). One lock around each call: any
   number of threads may call. The device is the process's (CUDA_VISIBLE_DEVICES). */
typedef struct gpipe gpipe;
/* maxin: the most input rows one call passes; cap: frames per backprojection batch. nullptr (with a message) on failure */
/* mode 0: backproject each batch of frames into the box; 1: collect per-slice sinograms (frames of one angular bin from all turns
   add into one row: their angles agree to the encoder jitter) and backproject each at the end, directly; 2: the same, two-level
   (hbp.h) */
gpipe *gpipe_new(const prep *P, const fbp_geo *G, const fbp_roi *R, const float *S, int maxin, int cap, int mode);
/* stitched transmissions of frames ka and kb (kb < 0: b unused), rows [a0, a1) of P->Wst floats each (host memory); the frames'
   rows [r0, r1) are filtered and queued. 0 ok */
int gpipe_frames(gpipe *g, const float *a, const float *b, int a0, int a1, int r0, int r1, int ka, int kb);
/* mode 5 (the window's first pass): gpipe_frames phase retrieves and filters as usual, but sends each frame's filtered rows
   [r0, r1) (Wo floats each) to fn instead of the sinograms; fn runs under the pipeline's lock, some calls later (rows: pinned, valid
   during the call). gpipe_drain: every call's rows delivered. */
void gpipe_sink(gpipe *g, void (*fn)(void *u, int k, int r0, int nr, const float *rows), void *u);
/* or, with pinned host memory for them: fn gives frame k's destination and the rows [*r0, *r0 + *nr) it takes (nullptr: none); the
   rows go there by DMA, done at gpipe_drain */
void gpipe_dest(gpipe *g, float *(*fn)(void *u, int k, int *r0, int *nr), void *u);
/* on: the filtered rows gpipe_dest delivers and gpipe_feed takes are IEEE half floats (Wo halves a row; the pointers above then point
   at halves), converted on the device. 0 ok */
int gpipe_qhalf(gpipe *g, int on);
int gpipe_drain(gpipe *g);
/* the second pass: frame k's filtered rows [r0, r0 + nr) (host, Wo floats each, as mode 5 delivered them) queued for the sinograms
   (modes 1, 2) as gpipe_frames would have; nr <= maxin. 0 ok */
int gpipe_feed(gpipe *g, const float *rows, int r0, int nr, int k, int pinned);   /* pinned: rows in pinned memory (copied by DMA) */
double gpipe_feed_seconds(const gpipe *g);
/* flat field (prep_flat), the stripes (column factors, nullptr: none), the beam normalisation (prep_norm, norm != 0) and stitching
   (prep_stitch) on the device: 0 ok, 1 not supported here (glare correction, part shear or row offset: keep them on the host), -1
   error. Then gpipe_parts takes each frame's raw parts (np x (a1 - a0) x W floats, pinned, part after part) and its flat-field end
   weight per part (prep_flat's w1) instead of stitched rows */
int gpipe_prep_init(gpipe *g, const prep *P, const float *const *stripe, int norm, int air0, int air1);
/* wa, wb: 3 ACQ_MAXPART each, the weights, then the parts' columns and rows moved (prep_move) */
int gpipe_parts(gpipe *g, const float *a, const float *b, const double *wa, const double *wb, int a0, int a1, int r0, int r1, int ka, int kb);
/* the device stage of prep_phase alone, for tests: oa / ob receive rows [r0, r1) of Wst floats (host) */
int gpipe_phase(gpipe *g, const float *a, const float *b, int a0, int a1, int r0, int r1, float *oa, float *ob);
/* backproject what is queued and copy the box (nz x ny x nx) to the host; u8: as bytes, (m v - l) s rounded and cut to 0 .. 255 (wide.h's f32_u8 of
   m v), and vol is left alone. 0 ok */
int gpipe_read(gpipe *g, float *vol, uint8_t *u8, float m, float l, float s);
void gpipe_free(gpipe *g);
/* pinned host memory for the rows gpipe_frames uploads (nullptr: none) */
float *gpipe_host(size_t floats);
void gpipe_pin_big(int on);   /* 0: blocks of 1 GB and more are refused, for a run too short to be worth locking them */
void gpipe_host_free(float *p);
/* mode 3: the per-slice sinograms of unfiltered -log rows (device, nz x nbin x W; column j of a row is detector column j of the
   stitched detector, every frame of a bin weighted as in mode 1 so the weights of a bin sum to 2 pi / nbin); flushes first. off: device
   offsets (all uoff). The memory stays the pipeline's */
float *gpipe_sinograms(gpipe *g, int *nbin, int *W, const int **off);
/* seconds of device work so far (each call's span, measured on the host) */
double gpipe_seconds(const gpipe *g);
/* the run report's device part (obs.h): stage times, floors (bandwidths measured once), idle gaps */
void gpipe_obs(gpipe *g, obs *o);
#ifdef __cplusplus
}
#endif
