#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "acq.h"
#include "calib.h"
#include "fbp.h"
#include "obs.h"
#include "prep.h"
#include "recon.h"
/* One scroll's acquisition made ready for reconstruction (roi.c): masters, darks / flats, calibration, every projection frame's
   angle and row shift. Options read: --scroll --calib [--cache --delta-beta --usigma --ucoef --axis --tilt --rot --theta --rows-per-mm]. */
typedef struct {
    acq A;
    prep P;
    calib C;
    int nscan;
    int64_t nf, kbase[ACQ_MAXSCAN];   /* frames; each projection scan's first frame */
    double *th, *zeta;                /* per frame: radians, rows */
    double zref, pitch, axis, tilt, rot, theta, rpm, rowtime;
    int vtap;   /* row interpolation along v: 1 linear, 2 / 3 Lanczos-2 / -3 (sinogram device paths) */
    int gpm;                          /* the generalised Paganin method */
    double mtfs, mtfn;                /* --mtf S,N: Paganin with the detector MTF inverted (Wiener), sigma S px, noise / signal N */
    int thetaw;                       /* the angular filter as a Wiener filter */
    double thetan;                    /* its noise power (0: from the data) */
    int interp;                       /* backprojection interpolation: 0 linear, 1 Keys cubic */
    double hbp_err, hbp_os;
    double taper;                     /* helical edge taper rows (0: the turn overlap, H - pitch) */
    int fine;                         /* 1: reconstruct on a half-voxel xy grid, then 2 x 2 means */
    int split, part;                  /* reconstruct from the angular bins b with b mod split = part (Noise2Inverse); 1: all */
    float *stripe[ACQ_MAXPART];       /* exp(fixed-pattern column offset) per part (--destripe), or nullptr */
    int norm, air0, air1;             /* per-frame beam normalisation from the leftmost part's air columns [air0, air1) */   /* z of frame 0 (mm); helix pitch (rows per turn); axis column, its tilt (px per row); rows per mm */
} rctx;
/* decoded frames held in RAM for a range of slices (vol's decode-once window): every container file the range needs, decoded once,
   rows [a0, a1) of the range's band plus the filters' margins. A box inside the range copies its rows from here instead of decoding */
typedef struct fcache fcache;
/* the bytes such a window takes (f32 rows of every part) */
double rctx_fcache_bytes(const rctx *X, const fbp_geo *G, const fbp_roi *R);
/* decode the window for R on all threads; nullptr on a read error. o (optional): the decode's time and bytes added */
fcache *rctx_fcache(const rctx *X, const fbp_geo *G, const fbp_roi *R, obs *o);
/* the same, the rows the previous window's frames (prev, not freed) hold copied from them instead of decoded again */
fcache *rctx_fcache_reuse(const rctx *X, const fbp_geo *G, const fbp_roi *R, obs *o, const fcache *prev);
void rctx_fcache_free(fcache *c);
/* the filtered rows of every frame a range of slices needs (vol's super-slab window): the first pass phase retrieves and filters
   each frame once for the whole range on the device (its rows fbp_rows gives for the range), the second feeds each box of the range
   its rows from here, frames in index order (deterministic sums). Bytes: rows x Wo floats */
typedef struct qwin qwin;
qwin *rctx_qwin_new(void);
/* index the frames of range W (q's previous contents dropped); alloc: size q's memory for them. Returns the bytes */
double rctx_qwin_plan(const rctx *X, const fbp_geo *G, const fbp_roi *W, qwin *q, int alloc);
void rctx_qwin_free(qwin *q);
typedef struct {
    int gpu, batch, bp, verbose;
    const fcache *fc;   /* nullptr: decode the containers */
    qwin *qout;         /* first pass: fill this (planned for R) instead of reconstructing (vol unused) */
    const qwin *qin;    /* second pass: the frames' filtered rows from here (device, bp 1 or 2) */
    /* bp 3 (raw sinograms): called with the device sinograms (nz x nbin x W) before the pipeline is freed */
    void (*sino)(void *u, float *d_sino, int nbin, int W, const fbp_geo *G, const fbp_roi *R);
    void *u;
    uint8_t *u8;        /* the device sends the box here as bytes, (v - u8l) u8s with v per cm, and not to vol (not with --fine) */
    float u8l, u8s;
} rbox_opt;
typedef struct { int64_t frames; double seconds, decode_s; obs o; } rbox_stat;

int rctx_open(rctx *X, const opts *o);
void rctx_free(rctx *X);
int rctx_geo(const rctx *X, double dx, fbp_geo *G);   /* fbp_init for output spacing dx (fbp_free it) */
/* the slices every angle reaches: Z in [*zlo, *zhi]. 0 ok */
int rctx_complete(const rctx *X, const fbp_geo *G, double *zlo, double *zhi);
/* reconstruct box R into vol (nz x ny x nx floats, 1/cm). 0 ok */
int rctx_box(const rctx *X, const fbp_geo *G, const fbp_roi *R, const rbox_opt *bo, float *vol, rbox_stat *st);
#ifdef __cplusplus
}
#endif
