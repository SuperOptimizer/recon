#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "fft.h"
#include <stdint.h>
/* Helical filtered backprojection on a virtual (stitched) detector, parallel beam.

   Detector: H rows (v), W columns (U), rotation axis at column c. A point (x, y) of slice Z (pixel units, x and y relative to the
   axis) is imaged in frame k at column U = c + x cos(th_k) + y sin(th_k) and row v = Z + zeta_k.

   Redundancy: every frame k has an angular bin b_k (nbin bins per turn, centred on the frames). A slice Z takes from frame k the
   weight g(v) / sum_{j: b_j = b_k} g(v_j), where g tapers smoothly to 0 over `taper` rows at the top and bottom detector edges: the
   weights of one angle sum to 1 over all turns and scans that see the slice, and vary continuously with Z. A slice whose sum is 0
   for some bin is incomplete (not reconstructible from these frames).

   Half acquisition: the column weight wh(U) blends a ray with its mirror at 2c - U over the columns that both see (the strip of
   half width min(c, W - 1 - c) around the axis): wh(c + d) + wh(c - d) = 1. It is applied before the ramp filter.

   The filtered rows extend beyond the detector: the ramp filter of a half projection is not zero outside its support, and the part
   beyond the detector edge is the half that the mirror projection's weight leaves out (without it the reconstruction is off by a
   smooth, density-dependent error). Filtered rows hold Wo columns, column j at U = j - uoff, covering [min(0, 2c - W + 1), max(W - 1, 2c)].

   Filter: the Ram-Lak kernel in its spatial form (h0 = 1/4, h_odd = -1/(pi^2 n^2)), linear convolution via FFT. The result is the
   attenuation per pixel; multiply by 1 / (pixel size in cm) for 1/cm. */
typedef struct {
    int H, W;
    double c;
    int nf;
    const double *th;     /* per frame, radians (any number of turns) */
    const double *zeta;   /* per frame, rows */
    int nbin;             /* angular bins per turn */
    double taper;         /* rows */
    int thetaw;           /* the angular filter as a Wiener filter (noise from the data or thetan), instead of the 3-tap */
    double thetan;
    int interp;           /* backprojection interpolation: 0 linear, 1 Keys cubic, 2 Lanczos-3 */
    int split, part;      /* Noise2Inverse halves: only bins b with b mod split = part hold data (split 0 or 1: all) */
    double hbp_err, hbp_os;   /* two-level backprojection: error bound (px) and window samples per column (0: 0.2, 2) */
    int gpm;              /* phase retrieval: the generalised Paganin method (device path) */
    double mtfs, mtfn;    /* > 0: Paganin times (1 + n) M / (M^2 + n), M = exp(-2 pi^2 s^2 |f|^2): the detector blur undone, Wiener-
                             regularised (villa mtf_paganin; s = mtfs px, n = mtfn; device path) */
    double theta;         /* > 0: sinogram rows sharpened across angular bins, (1 + 2 a) s_b - a (s_b-1 + s_b+1), a = w^2 / 24 for an exposure
                             that sweeps w bins (it undoes the box blur of the rotation during each exposure to second order; device path) */
    double rot;           /* the detector rotated in its plane: lab point (U, V) is seen at (U + rot (V - vc), V - rot (U - c)), vc = (H - 1) / 2;
                             the device path resamples each projection back before phase retrieval */
    double tilt;          /* the axis column at detector row v is c + tilt (v - (H - 1) / 2): its tilt in the detector plane (device paths) */
    double rowtime;       /* rolling shutter: detector row v is exposed rowtime (v - (H - 1) / 2) frames after the frame's recorded angle, so it
                             sees angle th_k + rowtime (v - vc) * the angular step (device paths: the sinogram modes put each frame's row
                             between its two nearest bins, the direct mode moves U exactly) */
    int vtap;             /* row interpolation in v: 0 / 1 linear (two rows), a = 2 or 3: Lanczos-a over 2 a rows (the sinogram
                             device paths; bands widen by a - 1 rows each side) */
    double fcut;          /* > 0: Hann apodisation of the ramp to 0 at fcut cycles per pixel (for a coarse output grid; not for one that only takes up a difference in magnification) */
    /* derived by fbp_init */
    int *bin;
    double ph;            /* bin b is centred on angle ph + b 2 pi / nbin */
    float *wh;            /* W column weights */
    int Wo, uoff;         /* filtered row length and the column offset of U = 0 */
    int nfft;
    fft_plan *plan;
    float *hf;            /* nfft: the filter's (real) frequency response */
} fbp_geo;

/* derive bins, column weights and the filter. nbin <= 0: from the median angular step. 0 ok */
int fbp_init(fbp_geo *G);
void fbp_free(fbp_geo *G);
double fbp_g(const fbp_geo *G, double v);   /* the edge taper */
/* S[b * nz + i] = sum over frames of bin b of g(v_k(Z0 + i)): the normalisers of slices Z0 .. Z0 + nz - 1 */
void fbp_norm(const fbp_geo *G, double Z0, int nz, float *S);
/* weight and ramp-filter nrow detector rows of one frame: in rows of W floats, out rows of Wo floats; scratch: 2 nfft complex */
void fbp_filter_rows(const fbp_geo *G, const float *in, int nrow, float *out, cf *scratch);

/* the reconstruction region: slices Z0 + i (i < nz), points x = x0 + ix dx, y = y0 + iy dx (ix < nx, iy < ny) */
typedef struct { double Z0, x0, y0, dx; int nz, ny, nx; } fbp_roi;
/* frames of interest: those that see some slice of the ROI. Returns [k0, k1) as the covering index range per scan is not assumed:
   marks need[k] = 1 (nf bytes) and returns the number marked */
int64_t fbp_frames(const fbp_geo *G, const fbp_roi *R, uint8_t *need);
/* the detector rows frame k needs for the ROI: [r0, r1) (r1 <= r0: none) */
void fbp_rows(const fbp_geo *G, const fbp_roi *R, int k, int *r0, int *r1);
/* accumulate frame k into vol (nz x ny x nx): q holds filtered rows (Wo floats each) of detector rows [qr0, qr0 + nq) of the frame;
   S from fbp_norm. rowbuf: Wo + 2 floats of scratch */
/* the two halves of fbp_backproject: slice iz's row of frame k, weighted and interpolated in v (Wo + 1 floats, the last a copy of
   the one before), 0 if the frame does not reach the slice; and the parallel backprojection of such a row at angle th into one slice
   (ny x nx) */
/* frame k's part in slice iz: weight (redundancy x taper x angular step) and the detector row iv + fv (interpolate rows iv, iv + 1);
   0 = none */
int fbp_slice_w(const fbp_geo *G, const fbp_roi *R, const float *S, int k, int iz, float *wgt, int *iv, float *fv);
int fbp_slice_row(const fbp_geo *G, const fbp_roi *R, const float *S, int k, const float *q, int qr0, int nq, int iz, float *row);
void fbp_bp_slice(const fbp_geo *G, const fbp_roi *R, double th, const float *row, float *sl);
void fbp_backproject(const fbp_geo *G, const fbp_roi *R, const float *S, int k, const float *q, int qr0, int nq, float *vol, float *rowbuf);
#ifdef __cplusplus
}
#endif
