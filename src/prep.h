#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "acq.h"
#include "fft.h"
/* Projection preprocessing, in the order of ESRF's pipeline (nabu): dark and flat field (flats interpolated linearly in time between
   the series before and after the scan), lateral stitching of the parts (HA, TA) into one virtual detector, Paganin phase retrieval
   on the transmission, unsharp mask, -log. */
enum { PREP_MAXKNOT = 64 };
typedef struct {
    int np, H, W, Wst;           /* parts, rows and columns of each part, stitched columns */
    double off[ACQ_MAXPART];     /* column of each part's column 0 on the stitched detector */
    double shear[ACQ_MAXPART];   /* ... on stitched row v it sits at off + shear (v - (H - 1) / 2) (calib: the parts' relative in-plane shear) */
    double roff[ACQ_MAXPART];    /* stitched row v reads the part's row v + roff (calib: the parts' vertical offset) */
    /* the optics' distortion (calib lines warp_u / warp_v NAME c0..c9): the point at ideal (x, v) of part p (x = U - off) is read at
       (x + sum wu E, v + sum wv E), E = 1, a, b, a^2, ab, b^2, a^3, a^2 b, a b^2, b^3, a = (x - (W - 1) / 2) / (W / 2),
       b = (v - (H - 1) / 2) / (W / 2). warp 0: none; wm: the rows of margin it needs. Replaces shear and roff. */
    int warp, wm;
    /* with warp: the object moved against the axis between the parts' scans: part p sees everything c0 + c1 cos + c2 sin (of the frame's
       angle) columns and v rows further. Knots by the recorded (running) angle, linear between, constant beyond (calib lines
       move NAME deg c0 c1 c2 v, ascending; or one move NAME c0 c1 c2) */
    int nmv[ACQ_MAXPART];
    double mv[ACQ_MAXPART][PREP_MAXKNOT][5];
    int only;                    /* p + 1: the overlaps take part p alone (a check of the parts' registration: recon vol --prefer NAME); 0: blend */
    double wu[ACQ_MAXPART][10], wv[ACQ_MAXPART][10];
    float *dark[ACQ_MAXPART], *flat0[ACQ_MAXPART], *flat1[ACQ_MAXPART];   /* H x W; flats with the dark subtracted */
    double tf0[ACQ_MAXPART], tf1[ACQ_MAXPART];                             /* the flat series' mid times */
    double flatw;                                                          /* >= 0: fixed weight of the end flats (check only) */
    /* phase retrieval and unsharp mask (ESRF: delta/beta 1000, sigma 1.2 px, coefficient 4) */
    double delta_beta, alpha;    /* alpha: the Paganin filter 1 / (1 + alpha (fx^2 + fy^2)), f in cycles per pixel */
    double usigma, ucoef;
    int pm, ur;                  /* rows of margin the Paganin filter and the unsharp kernel need on each side */
    float *ukern;                /* 2 ur + 1 */
    /* scintillator light diffusion (glare): the binned model of villa's vc_tomography (MIT; sld.cpp): a frame records
       m = (I + f t * I) / (1 + f), t(r) = exp(-r / l) / r of unit sum, so I / (1 + f) = m - S m with S = f T / (1 + f T) (T: t's
       transform), applied on frames binned bin x bin, beyond the detector its edge values (outside=lit); the glare map is upsampled
       bilinearly. sld_f 0: off */
    double sld_f, sld_l;
    int sld_bin, sld_rows, sld_cols, sld_ph, sld_pw;
    float *sld_S;                /* sld_ph x sld_pw, real */
} prep;

/* where part p records its ideal point (x, v) (warp) */
void prep_warp_at(const prep *P, int p, double x, double v, double *su, double *sv);
/* take the calibration's warp: sets warp and the row margin wm (the largest row shift over the parts, + 2) */
void prep_set_warp(prep *P, const double (*wu)[10], const double (*wv)[10]);
/* darks and flats of every part (means over each series), cached as raw float files under cache_dir if it is not nullptr.
   0 ok */
int prep_open(prep *P, const acq *A, const char *cache_dir);
/* how much two dark-subtracted flats (H x W) differ in shape: the 99.9 % quantile of |-log(f1 / f0)|'s step over 24 px, across and down,
   on 8 x 8 block means. Static flats give about 1e-3; prep_open warns over PREP_FLATSTEP (something in the beam in one of them) */
double prep_flat_step(const float *f0, const float *f1, int H, int W);
#define PREP_FLATSTEP 5e-3
void prep_free(prep *P);
/* set the phase-retrieval parameters (delta_beta <= 0: no phase retrieval; ucoef 0: no unsharp mask) */
void prep_phase_params(prep *P, const acq_part *A0, double delta_beta, double usigma, double ucoef);
/* flat-field rows [a0, a1) of one part's frame taken at time t: raw (a1 - a0) x W in place becomes the transmission */
void prep_flat(const prep *P, int part, double t, int a0, int a1, float *raw);
/* the end flats' weight prep_flat gives a frame of this part taken at time t (the start flats': 1 - it) */
double prep_flat_w(const prep *P, int part, double t);
/* set the glare correction (fraction f, length l detector pixels, binning bin; f 0: off) and correct the flats with it */
void prep_sld(prep *P, double f, double l, int bin);
/* one part's whole raw frame (H x W) in place: the glare of (raw - dark) removed */
void prep_sld_frame(const prep *P, int part, float *raw);
/* the glare map g (H x W) of one part's whole raw frame, to subtract from it and its neighbours (villa: every 10th frame) */
void prep_sld_map(const prep *P, int part, const float *raw, float *g);
/* stitch the transmissions of all parts (detector rows [a0, a0 + nr), W each) into nr rows of Wst, blending linearly over each overlap */
void prep_stitch(const prep *P, const float *const *parts, int a0, int nr, const double *mv, float *out);   /* mv: prep_move's columns per part, then (from ACQ_MAXPART) its rows; or nullptr */
void prep_move(const prep *P, int p, double deg, double *du, double *dv);   /* part p's move at a frame's recorded angle */
/* per-frame beam normalisation of flat-fielded parts (rows [0, nr) of W each, in place), row by row: the leftmost part's air columns
   [air0, air1) to 1, each next part to the one left of it over their overlap (parts at the same angle and z see the same object;
   the parts may be recorded hours apart, so the beam differs). Undoes the storage ring's decay and refills and the drift of the
   beam's vertical profile that flats taken only at the start and end of a scan cannot follow. 0 ok, 1 some rows left as they were */
int prep_norm(const prep *P, float *const *parts, int nr, int air0, int air1);
/* phase retrieval, unsharp mask and -log of up to two stitched frames at once (b may be nullptr): input rows [a0, a1) of the
   detector, output rows [r0, r1) (a0 <= r0 - pm - ur unless a0 = 0, likewise at the bottom). Scratch is allocated inside. */
void prep_phase(const prep *P, const float *a, const float *b, int a0, int a1, int r0, int r1, float *oa, float *ob);
#ifdef __cplusplus
}
#endif
