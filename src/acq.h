#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include <stdint.h>
/* One BM18 acquisition ("part": HA, TA, ...) of a scroll as ingested: <scroll>/<part>/<name>_0001/<name>_0001.h5.upc (the BLISS master)
   and scanNNNN/<det>_KKKK.h5.upc (det from the master) (frames_per_file frames each). Everything here is read from the master. */
enum { ACQ_PROJ = 0, ACQ_FLAT = 1, ACQ_DARK = 2 };
enum { ACQ_MAXSCAN = 16, ACQ_MAXPART = 4 };
typedef struct {
    int id;          /* BLISS scan number N (group "N.1", directory scanNNNN) */
    int kind;        /* ACQ_PROJ / FLAT / DARK */
    int n;           /* frames */
    double *ang;     /* per frame: rotation angle at mid-exposure, degrees, from the encoder (projections only) */
    double *z;       /* per frame: sample stage z, mm (encoder for a helix, the positioner for a static scan) */
    double *t;       /* per frame: epoch seconds at the trigger (projections); flats / darks: nullptr */
    double tmid;     /* mid time of the scan, epoch seconds */
    int helical;     /* z moves during the scan */
} acq_scan;
typedef struct {
    char name[64];   /* "HA" */
    char dir[1024];  /* .../<name>_0001 */
    int H, W, fpf;   /* detector rows, columns; frames per file */
    char det[8];     /* the detector: "det3" (0306B, 0125), "det4" (the 8.139 um scans); its frame files are scanNNNN/<det>_KKKK */
    double yrot;     /* lateral stage position of the rotation axis, mm */
    double energy_kev, dist_mm, eff_dist_mm, src_mm, pix_um;
    int ns;
    acq_scan sc[ACQ_MAXSCAN];
} acq_part;
typedef struct { int np; acq_part p[ACQ_MAXPART]; } acq;

/* read every part under a scroll directory (sub-directories, sorted by name). 0 ok, -1 with a message on stderr */
int acq_open(const char *scroll_dir, acq *A);
void acq_free(acq *A);
/* the container path of frame file k of scan s */
void acq_file(const acq_part *P, const acq_scan *S, int k, char *out, int cap);
/* upccache.c: the path to read for projection container src (a bounded LRU local copy, or src); hit / miss summary on stdout */
void upc_cached(const char *src, char *out, int cap);
void upc_cache_report(void);
/* bytes of containers read from the cache, fetched into it, read from the source uncached; seconds fetching (process totals) */
void upc_io(double v[4]);
/* the scan of a kind: the first (which = 0) or the last (which = 1) dark / flat series, or the i-th projection scan */
const acq_scan *acq_find(const acq_part *P, int kind, int which);
#ifdef __cplusplus
}
#endif
