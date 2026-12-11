#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "acq.h"
#include "fft.h"
/* Projection preprocessing, in the order of ESRF's pipeline (nabu): dark and flat field (flats interpolated linearly in time between
   the series before and after the scan), lateral stitching of the parts (HA, TA) into one virtual detector, Paganin phase retrieval
   on the transmission, unsharp mask, -log. */
typedef struct {
    int np, H, W, Wst;           /* parts, rows and columns of each part, stitched columns */
    double off[ACQ_MAXPART];     /* column of each part's column 0 on the stitched detector */
    double shear[ACQ_MAXPART];   /* ... on stitched row v it sits at off + shear (v - (H - 1) / 2) (calib: the parts' relative in-plane shear) */
    double roff[ACQ_MAXPART];    /* stitched row v reads the part's row v + roff (calib: the parts' vertical offset) */
    float *dark[ACQ_MAXPART], *flat0[ACQ_MAXPART], *flat1[ACQ_MAXPART];   /* H x W; flats with the dark subtracted */
    double tf0[ACQ_MAXPART], tf1[ACQ_MAXPART];                             /* the flat series' mid times */
    double flatw;                                                          /* >= 0: fixed weight of the end flats (check only) */
    /* phase retrieval and unsharp mask (ESRF: delta/beta 1000, sigma 1.2 px, coefficient 4) */
    double delta_beta, alpha;    /* alpha: the Paganin filter 1 / (1 + alpha (fx^2 + fy^2)), f in cycles per pixel */
    double usigma, ucoef;
    int pm, ur;                  /* rows of margin the Paganin filter and the unsharp kernel need on each side */
    float *ukern;                /* 2 ur + 1 */
} prep;

/* darks and flats of every part (means over each series), cached as raw float files under cache_dir if it is not nullptr.
   0 ok */
int prep_open(prep *P, const acq *A, const char *cache_dir);
void prep_free(prep *P);
/* set the phase-retrieval parameters (delta_beta <= 0: no phase retrieval; ucoef 0: no unsharp mask) */
void prep_phase_params(prep *P, const acq_part *A0, double delta_beta, double usigma, double ucoef);
/* flat-field rows [a0, a1) of one part's frame taken at time t: raw (a1 - a0) x W in place becomes the transmission */
void prep_flat(const prep *P, int part, double t, int a0, int a1, float *raw);
/* stitch the transmissions of all parts (detector rows [a0, a0 + nr), W each) into nr rows of Wst, blending linearly over each overlap */
void prep_stitch(const prep *P, const float *const *parts, int a0, int nr, float *out);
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
