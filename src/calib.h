#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include "acq.h"
#include "prep.h"
/* geometry measured from the data (calib.c) */
typedef struct {
    int np;
    double off[ACQ_MAXPART];   /* stitched column of each part's column 0 */
    double shear[ACQ_MAXPART], roff[ACQ_MAXPART];   /* optional lines shear / rowoff NAME: see prep.h */
    int warp;                  /* lines warp_u / warp_v NAME c0 .. c9 were read: see prep.h */
    double wu[ACQ_MAXPART][10], wv[ACQ_MAXPART][10];
    int nmv[ACQ_MAXPART];       /* lines move NAME deg c0 c1 c2 v (or one move NAME c0 c1 c2); need the warp lines: see prep.h */
    double mv[ACQ_MAXPART][PREP_MAXKNOT][5];
    int apply;                 /* calib_write: the shear and row offset as live lines (else comments) */
    double axis;               /* rotation axis column on the stitched detector */
    double rows_per_mm;        /* detector rows per mm of stage z */
    double rowtime;            /* rolling shutter, frames per detector row (optional line row_time; 0: none) */
} calib;
/* measure from `pairs` frame pairs per quantity. 0 ok */
int calib_measure(const acq *A, const prep *P, calib *C, int pairs);
int calib_write(const char *path, const acq *A, const calib *C);
int calib_read(const char *path, const acq *A, calib *C);
/* frame 0 of file j of scan S of part p: flat-fielded, -log, high-passed along rows (a 31-px running mean removed); H x W, caller frees */
float *frame0(const prep *P, const acq *A, int p, const acq_scan *S, int j);
float *framek(const prep *P, const acq *A, int p, const acq_scan *S, int j, int k);   /* frame k of file j */
#ifdef __cplusplus
}
#endif
