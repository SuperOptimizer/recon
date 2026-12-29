/* recon roi: reconstruct a box of slices from the projection containers, CPU reference path.
   Every frame that sees a slice of the box is read once (only the detector rows the box needs plus the filters' margins), flat
   fielded per part, stitched, phase retrieved, filtered and backprojected into the box. Frames are processed file by file on all
   worker threads, each with its own accumulator. */
#include "acq.h"
#include "calib.h"
#include "gpipe.h"
#include "fbp.h"
#include "prep.h"
#include "recon.h"
#include "rctx.h"
#include "upc.h"
#include "wide.h"
#include <math.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const acq *A;
    const prep *P;
    const fbp_geo *G;
    const fbp_roi *R;
    const float *S;
    const uint8_t *need;
    int *jscan, *jfile;   /* jobs: (projection scan index, file) */
    int64_t *kbase;       /* global index of each projection scan's frame 0 */
    int nacc;
    float **acc;
    int *free_acc, nfree;
    pthread_mutex_t mu;
    _Atomic int64_t done_frames, bytes;
    _Atomic int bad;
    int norm, air0, air1;  /* per-frame beam normalisation (prep_norm) */
    const float *stripe[ACQ_MAXPART];   /* per part: exp(column offset), or nullptr */
    gpipe *gpu;           /* phase retrieval, filter and backprojection on the device, else on the CPU into per-thread accumulators */
    _Atomic int64_t ns[5];   /* thread time per stage, ns: decode, flat + stitch, phase, filter, backprojection */
    double t0;
    int64_t total;
    const fcache *fc;          /* decoded frames in RAM (vol's window), or nullptr */
    int gprep;                 /* flat field, stripes, normalisation and stitching on the device (gpipe_parts) */
    _Atomic int64_t fc_copies; /* files taken from it */
} roijob;

/* the frames box R needs (need[k] for every frame k; Noise2Inverse keeps the bins b mod split = part). Returns their number */
static int64_t need_of(const rctx *X, const fbp_geo *G, const fbp_roi *R, uint8_t *need)
{
    int64_t nneed = fbp_frames(G, R, need);
    if (X->split > 1) {   /* Noise2Inverse: only the angular bins b with b mod split = part (all turns of each) */
        nneed = 0;
        for (int64_t k = 0; k < X->nf; k++) need[k] = need[k] && G->bin[k] % X->split == X->part, nneed += need[k];
    }
    return nneed;
}

/* the container files (scan, file) holding a needed frame; *nj of them, the arrays the caller's */
static void jobs_of(const rctx *X, const uint8_t *need, int **js, int **jf, int *nj)
{
    const acq *A = &X->A;
    const int fpf = A->p[0].fpf, cap = (int)(X->nf / fpf + X->nscan);
    *js = xmalloc(sizeof(int) * (size_t)cap), *jf = xmalloc(sizeof(int) * (size_t)cap), *nj = 0;
    for (int s = 0; s < X->nscan; s++) {
        const int n = acq_find(&A->p[0], ACQ_PROJ, s)->n;
        for (int j = 0; j * fpf < n; j++) {
            int any = 0;
            for (int f = j * fpf; f < n && f < (j + 1) * fpf; f++) any |= need[X->kbase[s] + f];
            if (any) (*js)[*nj] = s, (*jf)[(*nj)++] = j;
        }
    }
}

/* the rows [R0, R1) file (si, fj)'s needed frames reach in box R, the band [A0, A1) to decode around them (the filters' margins) and
   the last needed frame. -1: none */
static int file_band(const acq *A, const prep *P, const fbp_geo *G, const fbp_roi *R, const uint8_t *need, int64_t kb, int si, int fj, int *R0,
                     int *R1, int *A0, int *A1, int *last, int sldfull)
{
    const int fpf = A->p[0].fpf, n = acq_find(&A->p[0], ACQ_PROJ, si)->n, f0 = fj * fpf, f1 = f0 + fpf < n ? f0 + fpf : n;
    *R0 = P->H, *R1 = 0, *last = -1;
    for (int f = f0; f < f1; f++) {
        if (!need[kb + f]) continue;
        int r0, r1;
        fbp_rows(G, R, (int)(kb + f), &r0, &r1);
        if (r1 > r0) *R0 = r0 < *R0 ? r0 : *R0, *R1 = r1 > *R1 ? r1 : *R1, *last = f;
    }
    if (*last < 0) return -1;
    const int m = P->pm + P->ur + P->wm;
    *A0 = *R0 - m < 0 ? 0 : *R0 - m, *A1 = *R1 + m > P->H ? P->H : *R1 + m;
    if (sldfull && P->sld_f > 0) *A0 = 0, *A1 = P->H;   /* the glare correction reads whole frames (sldfull 0: the band it leaves) */
    return 0;
}

/* the decode-once window: per file, every part's frames 0 .. n-1 of rows [a0, a1) as upc_read_q returns them: a pband tree's as u16
   cells and their table (half the memory: the next window's frames fit beside this one's filtered rows in a 40 GB budget), any other
   as f32; glare-corrected bands (--sld) as f32 */
typedef struct { upc_frames F[ACQ_MAXPART]; int a0, a1, n; } fc_file;
struct fcache {
    int nscan, nfile;     /* files per scan (the most of any scan) */
    fc_file **f;          /* [scan * nfile + file], nullptr: not held */
    const rctx *X;
    const fbp_geo *G;
    const fbp_roi *R;
    const uint8_t *need;
    int *js, *jf;
    _Atomic int bad;
    _Atomic int64_t ns, frames;
    _Atomic int64_t st_dec, st_need, st_pre;   /* RECON_DEC_STATS: frame-rows decoded, frame-rows the box needs, prefix frames */
    int sldc;             /* the bands are glare-corrected (prep_sld), trimmed to the rows the box needs */
    const fcache *prev;   /* the previous window's frames (rctx_fcache_reuse): rows it holds are copied, not decoded again */
    _Atomic int64_t reused;   /* frame-rows copied from prev */
};

/* file (si, fj)'s entry when the window holds its frames 0 .. n-1, rows [a0, a1) */
static const fc_file *fc_find(const fcache *c, int si, int fj, int n, int a0, int a1)
{
    const fc_file *e = c && si < c->nscan && fj < c->nfile ? c->f[(size_t)si * c->nfile + fj] : nullptr;
    return !e || e->n < n || e->a0 > a0 || e->a1 < a1 ? nullptr : e;
}
/* n cells' values: exactly what an f32 decode gives. Plain 16-bit frames (nx.c) are their own cells */
static void cells_f32(float *d, const upc_frames *s, const uint16_t *q, size_t n)
{
    if (s->plain) u16_f32(d, q, n);
    else for (size_t k = 0; k < n; k++) d[k] = s->cell[q[k]];
}
/* those frames copied from the window into F (the caller frees F[p].f, as upc_read's). 1 when the window holds them */
static int fc_get(const fcache *c, int si, int fj, int n, int a0, int a1, int np, upc_frames *F)
{
    const fc_file *e = fc_find(c, si, fj, n, a0, a1);
    if (!e) return 0;
    const int na = a1 - a0, nc = e->a1 - e->a0;
    for (int p = 0; p < np; p++) {
        const upc_frames *s = &e->F[p];
        const size_t W = (size_t)s->W;
        F[p] = (upc_frames){.f = xmalloc(sizeof(float) * (size_t)n * na * W), .n = n, .H = na, .W = s->W, .Hfull = s->Hfull, .step = s->step};
        if (s->q)
            for (int i = 0; i < n; i++) cells_f32(F[p].f + (size_t)i * na * W, s, s->q + ((size_t)i * nc + (a0 - e->a0)) * W, (size_t)na * W);
        else
            for (int i = 0; i < n; i++) memcpy(F[p].f + (size_t)i * na * W, s->f + ((size_t)i * nc + (a0 - e->a0)) * W, sizeof(float) * na * W);
    }
    return 1;
}


/* file (si, fj) part p's frames 0 .. n-1, rows [A0, A1) as u16 cells: the rows the previous window's entry holds (decoded to as many
   frames or more: a frame's cells do not depend on how far the decode went) copied, only the rest decoded. Windows move along the
   rows, so the held rows are a prefix or a suffix of [A0, A1); otherwise everything is decoded. Per-slab band reuse (decode once) */
static int fc_read_q(fcache *c, int si, int fj, int p, const char *path, upc_frames *F, int n, int A0, int A1)
{
    const fcache *pv = c->prev;
    const fc_file *pe = pv && si < pv->nscan && fj < pv->nfile ? pv->f[(size_t)si * pv->nfile + fj] : nullptr;
    const upc_frames *Q = pe ? &pe->F[p] : nullptr;
    const int o0 = pe && pe->a0 > A0 ? pe->a0 : A0, o1 = pe && pe->a1 < A1 ? pe->a1 : A1;
    if (!Q || !Q->q || pe->n < n || o1 - o0 < 32 || (o0 > A0 && o1 < A1)) return upc_read_q(path, F, n, A0, A1);
    upc_frames D = {0};
    const int d0 = o0 > A0 ? A0 : o1, d1 = o0 > A0 ? o0 : A1;   /* the rows still to decode (none when the held ones cover it all) */
    if (d1 > d0 && upc_read_q(path, &D, n, d0, d1)) return -1;
    if (d1 > d0 && (D.W != Q->W || D.ncell != Q->ncell)) return free(D.q), free(D.cell), upc_read_q(path, F, n, A0, A1);
    const int H = A1 - A0, W = Q->W, nd = d1 - d0, nq = Q->H;
    *F = (upc_frames){.n = n, .H = H, .W = W, .Hfull = Q->Hfull, .step = Q->step, .ncell = Q->ncell, .plain = Q->plain};
    F->q = xmalloc(sizeof(uint16_t) * (size_t)n * H * W);
    F->cell = xmalloc(sizeof(float) * (size_t)Q->ncell);
    memcpy(F->cell, Q->cell, sizeof(float) * (size_t)Q->ncell);
    for (int i = 0; i < n; i++) {
        uint16_t *d = F->q + (size_t)i * H * W;
        memcpy(d + (size_t)(o0 - A0) * W, Q->q + ((size_t)i * nq + (o0 - pe->a0)) * W, sizeof(uint16_t) * (size_t)(o1 - o0) * W);
        if (nd > 0) memcpy(d + (size_t)(d0 - A0) * W, D.q + (size_t)i * nd * W, sizeof(uint16_t) * (size_t)nd * W);
    }
    free(D.q), free(D.cell), free(D.f);
    c->reused += (int64_t)n * (o1 - o0);
    return 0;
}
static void fc_fill(void *u, int64_t ji)
{
    fcache *c = u;
    if (c->bad) return;
    const rctx *X = c->X;
    const acq *A = &X->A;
    const int si = c->js[ji], fj = c->jf[ji];
    int R0, R1, A0, A1, last;
    if (file_band(A, &X->P, c->G, c->R, c->need, X->kbase[si], si, fj, &R0, &R1, &A0, &A1, &last, 1)) return;
    const double t = now_s();
    fc_file *e = xcalloc(1, sizeof *e);
    e->a0 = A0, e->a1 = A1, e->n = last - fj * A->p[0].fpf + 1;
    for (int p = 0; p < A->np; p++) {
        char path[1200];
        acq_file(&A->p[p], acq_find(&A->p[p], ACQ_PROJ, si), fj, path, sizeof path);
        static int f32w = -1;   /* RECON_FC_F32=1: the window as f32 even for a pband tree (A/B only; the sizing still counts u16) */
        if (f32w < 0) f32w = getenv("RECON_FC_F32") && *getenv("RECON_FC_F32") == '1';
        int rr;
        if (!c->sldc && !f32w) rr = fc_read_q(c, si, fj, p, path, &e->F[p], e->n, A0, A1);
        else rr = upc_read(path, &e->F[p], e->n, A0, A1);
        if (rr) {
            fprintf(stderr, "roi: cannot read %s\n", path);
            c->bad = 1;
            for (int q = 0; q < p; q++) free(e->F[q].f), free(e->F[q].q), free(e->F[q].cell);
            free(e);
            return;
        }
        if (c->sldc) {   /* glare removed here, outside the GPU lock (one map per RECON_SLD_STRIDE frames), then the band trimmed */
            const prep *P = &X->P;
            const char *sse = getenv("RECON_SLD_STRIDE");
            const int st = sse && atoi(sse) > 0 ? atoi(sse) : 10, H = P->H, Wd = P->W;
            float *g = xmalloc(sizeof(float) * (size_t)H * Wd);
            for (int i = 0; i < e->n; i++) {
                float *x = e->F[p].f + (size_t)i * H * Wd;
                if (i % st == 0) prep_sld_map(P, p, x, g);
                for (size_t k = 0; k < (size_t)H * Wd; k++) x[k] -= g[k];
            }
            free(g);
            int r0, r1, b0, b1, l2;
            file_band(A, P, c->G, c->R, c->need, X->kbase[si], si, fj, &r0, &r1, &b0, &b1, &l2, 0);
            float *nb = xmalloc(sizeof(float) * (size_t)e->n * (b1 - b0) * Wd);
            for (int i = 0; i < e->n; i++) memcpy(nb + (size_t)i * (b1 - b0) * Wd, e->F[p].f + ((size_t)i * H + b0) * Wd, sizeof(float) * (size_t)(b1 - b0) * Wd);
            free(e->F[p].f), e->F[p].f = nb, e->F[p].H = b1 - b0;
            e->a0 = b0, e->a1 = b1;
        }
    }
    c->f[(size_t)si * c->nfile + fj] = e;
    c->ns += (int64_t)((now_s() - t) * 1e9), c->frames += e->n;
    if (getenv("RECON_DEC_STATS")) {   /* the decode's redundancy: rows decoded per frame vs rows the box needs, and the prefix */
        const int64_t kb = X->kbase[si], f0 = (int64_t)fj * A->p[0].fpf;
        int64_t need = 0, first = -1;
        for (int64_t f = f0; f <= f0 + e->n - 1; f++) {
            if (!c->need[kb + f]) continue;
            int r0, r1;
            fbp_rows(c->G, c->R, (int)(kb + f), &r0, &r1);
            if (r1 > r0) need += r1 - r0, first = first < 0 ? f - f0 : first;
        }
        c->st_dec += (int64_t)e->n * (A1 - A0) * A->np, c->st_need += need * A->np, c->st_pre += first > 0 ? first : 0;
    }
    if (getenv("RECON_DEC_DUMP")) {   /* (file, rows decoded, frames decoded) per window job, for the band-reuse estimate */
        static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        pthread_mutex_lock(&mu);
        FILE *df = fopen(getenv("RECON_DEC_DUMP"), "a");
        if (df) fprintf(df, "%d %d %d %d %d\n", si, fj, A0, A1, e->n), fclose(df);
        pthread_mutex_unlock(&mu);
    }
}

static fcache *fc_plan(const rctx *X, const fbp_geo *G, const fbp_roi *R, int *nj)
{
    fcache *c = xcalloc(1, sizeof *c);
    uint8_t *need = xmalloc((size_t)X->nf);
    need_of(X, G, R, need);
    c->X = X, c->G = G, c->R = R, c->need = need, c->nscan = X->nscan;
    for (int s = 0; s < X->nscan; s++) {
        const int n = acq_find(&X->A.p[0], ACQ_PROJ, s)->n, nfl = (n + X->A.p[0].fpf - 1) / X->A.p[0].fpf;
        c->nfile = nfl > c->nfile ? nfl : c->nfile;
    }
    jobs_of(X, need, &c->js, &c->jf, nj);
    c->f = xcalloc((size_t)c->nscan * c->nfile, sizeof *c->f);
    return c;
}

double rctx_fcache_bytes(const rctx *X, const fbp_geo *G, const fbp_roi *R)
{
    int nj;
    fcache *c = fc_plan(X, G, R, &nj);
    double b = 0, px = 4;
    if (nj > 0 && !(X->P.sld_f > 0)) {   /* a pband tree's window holds u16 cells */
        char path[1200];
        acq_file(&X->A.p[0], acq_find(&X->A.p[0], ACQ_PROJ, c->js[0]), c->jf[0], path, sizeof path);
        if (upc_is_pband(path) == 1) px = 2;
    }
    for (int j = 0; j < nj; j++) {
        int R0, R1, A0, A1, last;
        if (!file_band(&X->A, &X->P, G, R, c->need, X->kbase[c->js[j]], c->js[j], c->jf[j], &R0, &R1, &A0, &A1, &last, 0))
            for (int p = 0; p < X->A.np; p++) b += px * (last - c->jf[j] * X->A.p[0].fpf + 1) * (A1 - A0) * X->P.W;
    }
    rctx_fcache_free(c);
    return b;
}

fcache *rctx_fcache(const rctx *X, const fbp_geo *G, const fbp_roi *R, obs *o) { return rctx_fcache_reuse(X, G, R, o, nullptr); }
fcache *rctx_fcache_reuse(const rctx *X, const fbp_geo *G, const fbp_roi *R, obs *o, const fcache *prev)
{
    int nj;
    fcache *c = fc_plan(X, G, R, &nj);
    c->prev = prev;
    c->sldc = X->P.sld_f > 0;
    double io0[4], io1[4];
    upc_io(io0);
    const double t = now_s();
    par_for(nj, fc_fill, c);
    upc_io(io1);
    if (o) {
        const obs d = {.wall = now_s() - t, .threads = recon_threads(), .frames = c->frames, .cpu_s = {c->ns * 1e-9}, .io_hit_b = io1[0] - io0[0],
                       .io_miss_b = io1[1] - io0[1], .io_src_b = io1[2] - io0[2], .fetch_s = io1[3] - io0[3]};
        obs_add(o, &d);
    }
    if (getenv("RECON_DEC_STATS"))
        printf("decstats: %d files, %lld frames decoded (%lld of them before the first needed), %.3g frame-rows decoded, %.3g needed (%.2fx), %.3g copied from the previous window\n", nj,
               (long long)c->frames, (long long)c->st_pre, (double)c->st_dec, (double)c->st_need, c->st_need ? (double)c->st_dec / (double)c->st_need : 0, (double)c->reused);
    free(c->js), free(c->jf), c->js = c->jf = nullptr;
    free((void *)c->need), c->need = nullptr;
    c->prev = nullptr;
    if (c->bad) rctx_fcache_free(c), c = nullptr;
    return c;
}

void rctx_fcache_free(fcache *c)
{
    if (!c) return;
    for (size_t i = 0; c->f && i < (size_t)c->nscan * c->nfile; i++)
        if (c->f[i]) {
            for (int p = 0; p < ACQ_MAXPART; p++) free(c->f[i]->F[p].f), free(c->f[i]->F[p].q), free(c->f[i]->F[p].cell);
            free(c->f[i]);
        }
    free(c->f), free(c->js), free(c->jf), free((void *)c->need), free(c);
}

static float *take_acc(roijob *J, int *id)
{
    pthread_mutex_lock(&J->mu);
    *id = J->free_acc[--J->nfree];
    pthread_mutex_unlock(&J->mu);
    return J->acc[*id];
}
static void give_acc(roijob *J, int id)
{
    pthread_mutex_lock(&J->mu);
    J->free_acc[J->nfree++] = id;
    pthread_mutex_unlock(&J->mu);
}

/* pinned host rows for the device path, kept for the process (vol's slabs reuse them): npin pairs of pinsz floats, a free list */
static float **pinbuf;
static int npin, *pinfree, npinfree;
static size_t pinsz;
static pthread_mutex_t pinmu = PTHREAD_MUTEX_INITIALIZER;
static void pin_pool(int pairs, size_t floats)
{
    if (pairs <= npin && floats <= pinsz) return;
    for (int i = 0; i < 2 * npin; i++) gpipe_host_free(pinbuf[i]);
    free(pinbuf), free(pinfree);
    pinbuf = xcalloc((size_t)2 * pairs, sizeof *pinbuf), pinfree = xmalloc(sizeof(int) * pairs), npin = pairs, pinsz = floats, npinfree = 0;
    for (int i = 0; i < pairs; i++) {
        if (!(pinbuf[2 * i] = gpipe_host(floats)) || !(pinbuf[2 * i + 1] = gpipe_host(floats))) { npin = i; break; }
        pinfree[npinfree++] = i;
    }
}
static int pin_take(void)
{
    pthread_mutex_lock(&pinmu);
    const int id = npinfree ? pinfree[--npinfree] : -1;
    pthread_mutex_unlock(&pinmu);
    return id;
}
static void pin_give(int id)
{
    pthread_mutex_lock(&pinmu);
    pinfree[npinfree++] = id;
    pthread_mutex_unlock(&pinmu);
}

static void tick(roijob *J, int st, double *t)
{
    const double n = now_s();
    J->ns[st] += (int64_t)((n - *t) * 1e9);
    *t = n;
}

static void do_file(void *u, int64_t ji)
{
    roijob *J = u;
    if (J->bad) return;
    const acq *A = J->A;
    const prep *P = J->P;
    const fbp_geo *G = J->G;
    const int si = J->jscan[ji], fj = J->jfile[ji], fpf = A->p[0].fpf;
    const int f0 = fj * fpf;
    const int64_t kb = J->kbase[si];
    int R0, R1, A0, A1, last;
    const int sldfc = J->fc && J->fc->sldc;   /* the window holds glare-corrected bands */
    if (file_band(A, P, G, J->R, J->need, kb, si, fj, &R0, &R1, &A0, &A1, &last, !sldfc)) return;
    upc_frames F[ACQ_MAXPART] = {0};
    double tm = now_s();
    /* the window's cells go straight into the rows that are uploaded, when the device does the rest */
    const fc_file *direct = J->gprep ? fc_find(J->fc, si, fj, last - f0 + 1, A0, A1) : nullptr;
    for (int p = 0; direct && p < A->np; p++)
        if (!direct->F[p].q) direct = nullptr;
    int from_fc = direct ? 1 : fc_get(J->fc, si, fj, last - f0 + 1, A0, A1, A->np, F);
    if (from_fc) J->fc_copies++;
    else {
        if (sldfc) file_band(A, P, G, J->R, J->need, kb, si, fj, &R0, &R1, &A0, &A1, &last, 1);   /* not in the window: whole frames here */
        for (int p = 0; p < A->np; p++) {
            char path[1200];
            acq_file(&A->p[p], acq_find(&A->p[p], ACQ_PROJ, si), fj, path, sizeof path);
            if (upc_read(path, &F[p], last - f0 + 1, A0, A1)) {
                fprintf(stderr, "roi: cannot read %s\n", path);
                J->bad = 1;
                for (int q = 0; q < p; q++) free(F[q].f);
                return;
            }
        }
    }
    const int na = A1 - A0, nr = R1 - R0;
    tick(J, 0, &tm);
    int aid = -1;
    float *acc = J->gpu ? nullptr : take_acc(J, &aid);
    const int Ws = P->Wst;
    float *st[2], *ph[2], *q = xmalloc(sizeof(float) * (size_t)nr * G->Wo), *row = xmalloc(sizeof(float) * (G->Wo + 2));
    const int pin = J->gpu ? pin_take() : -1;   /* the device path uploads from pinned host rows (a DMA, no staging copy) */
    for (int i = 0; i < 2; i++)
        st[i] = pin >= 0 ? pinbuf[2 * pin + i] : xmalloc(sizeof(float) * (size_t)na * (J->gprep && P->np * P->W > Ws ? P->np * P->W : Ws)), ph[i] = J->gpu ? nullptr : xmalloc(sizeof(float) * (size_t)nr * Ws);
    cf *scr = xmalloc(sizeof(cf) * 2 * G->nfft);
    int pend[2], np_ = 0;
    double wf[2][3 * ACQ_MAXPART] = {{0}};   /* per part the flat-field weight, then (from ACQ_MAXPART) prep_move's columns and rows */
    /* the glare correction: one map per part per RECON_SLD_STRIDE (10) frames of the file, from the group's first needed frame */
    float *gmap[ACQ_MAXPART] = {0};
    int ggrp[ACQ_MAXPART];
    const char *sse = getenv("RECON_SLD_STRIDE");
    const int sstride = sse && atoi(sse) > 0 ? atoi(sse) : 10;
    for (int p = 0; P->sld_f > 0 && !(from_fc && sldfc) && p < A->np; p++) gmap[p] = xmalloc(sizeof(float) * (size_t)P->H * P->W), ggrp[p] = -1;
    for (int f = f0; f <= last + 1; f++) {
        if (f <= last && J->need[kb + f] && J->gprep) {   /* the raw parts into the next free slot; the device does the rest */
            for (int p = 0; p < A->np; p++) {
                float *d = st[np_] + (size_t)p * na * P->W;
                if (direct) cells_f32(d, &direct->F[p], direct->F[p].q + ((size_t)(f - f0) * (direct->a1 - direct->a0) + (A0 - direct->a0)) * P->W, (size_t)na * P->W);
                else memcpy(d, F[p].f + (size_t)(f - f0) * na * P->W, sizeof(float) * (size_t)na * P->W);
                wf[np_][p] = prep_flat_w(P, p, acq_find(&A->p[p], ACQ_PROJ, si)->t[f]);
                prep_move(P, p, acq_find(&A->p[p], ACQ_PROJ, si)->ang[f], &wf[np_][ACQ_MAXPART + p], &wf[np_][2 * ACQ_MAXPART + p]);
            }
            pend[np_++] = f;
            tick(J, 1, &tm);
        } else if (f <= last && J->need[kb + f]) {   /* flat field and stitch into the next free slot */
            const float *parts[ACQ_MAXPART];
            double mv[2 * ACQ_MAXPART] = {0};
            for (int p = 0; p < A->np; p++) {
                const acq_scan *Sp = acq_find(&A->p[p], ACQ_PROJ, si);
                float *x = F[p].f + (size_t)(f - f0) * na * P->W;
                if (gmap[p]) {   /* the band is the whole frame then (file_band) */
                    if ((f - f0) / sstride != ggrp[p]) prep_sld_map(P, p, x, gmap[p]), ggrp[p] = (f - f0) / sstride;
                    for (size_t i = 0; i < (size_t)P->H * P->W; i++) x[i] -= gmap[p][i];
                }
                prep_flat(P, p, Sp->t[f], A0, A1, x), prep_move(P, p, Sp->ang[f], &mv[p], &mv[ACQ_MAXPART + p]);
                if (J->stripe[p])   /* fixed-pattern column offsets (recon stripes) removed in the -log domain: T * exp(offset) */
                    for (int r = 0; r < A1 - A0; r++)
                        for (int u = 0; u < P->W; u++) x[(size_t)r * P->W + u] *= J->stripe[p][u];
                parts[p] = x;
            }
            if (J->norm) prep_norm(P, (float *const *)parts, na, J->air0, J->air1);
            prep_stitch(P, parts, A0, na, mv, st[np_]);
            pend[np_++] = f;
            tick(J, 1, &tm);
        }
        if ((np_ == 2 || (f == last + 1 && np_ > 0)) && J->gpu) {   /* the device: two frames at once, rows [R0, R1) for both */
            if (J->gprep ? gpipe_parts(J->gpu, st[0], np_ > 1 ? st[1] : nullptr, wf[0], wf[1], A0, A1, R0, R1, (int)(kb + pend[0]), np_ > 1 ? (int)(kb + pend[1]) : -1)
                         : gpipe_frames(J->gpu, st[0], np_ > 1 ? st[1] : nullptr, A0, A1, R0, R1, (int)(kb + pend[0]), np_ > 1 ? (int)(kb + pend[1]) : -1))
                J->bad = 1;
            tick(J, 4, &tm);
            J->done_frames += np_;
            np_ = 0;
        }
        if (np_ == 2 || (f == last + 1 && np_ > 0)) {   /* two frames per phase retrieval */
            prep_phase(P, st[0], np_ > 1 ? st[1] : nullptr, A0, A1, R0, R1, ph[0], np_ > 1 ? ph[1] : nullptr);
            tick(J, 2, &tm);
            for (int i = 0; i < np_; i++) {
                const int k = (int)(kb + pend[i]);
                int r0, r1;
                fbp_rows(G, J->R, k, &r0, &r1);
                fbp_filter_rows(G, ph[i] + (size_t)(r0 - R0) * Ws, r1 - r0, q, scr);
                tick(J, 3, &tm);
                fbp_backproject(G, J->R, J->S, k, q, r0, r1 - r0, acc, row);
                tick(J, 4, &tm);
            }
            J->done_frames += np_;
            np_ = 0;
        }
    }
    if (!J->gpu) give_acc(J, aid);
    for (int p = 0; p < A->np; p++) free(F[p].f);
    for (int i = 0; i < 2; i++) {
        if (pin < 0) free(st[i]);
        free(ph[i]);
    }
    if (pin >= 0) pin_give(pin);
    free(q), free(row), free(scr);
    for (int p = 0; p < A->np; p++) free(gmap[p]);
    const int64_t d = J->done_frames;
    static _Atomic int64_t lastp;
    const double t = now_s() - J->t0;
    if (t - lastp > 30) {
        lastp = (int64_t)t;
        fprintf(stderr, "roi: %lld / %lld frames, %.0f s, %.1f frames/s\n", (long long)d, (long long)J->total, t, d / t);
    }
}

void rctx_free(rctx *X)
{
    free(X->th), free(X->zeta);
    for (int p = 0; p < ACQ_MAXPART; p++) free(X->stripe[p]);
    prep_free(&X->P), acq_free(&X->A);
}

int rctx_open(rctx *X, const opts *o)
{
    memset(X, 0, sizeof *X);
    const char *dir = opt_s(o, "scroll", nullptr), *cal = opt_s(o, "calib", nullptr);
    if (!dir || !cal) return fprintf(stderr, "recon: --scroll and --calib are needed\n"), -1;
    acq *A = &X->A;
    prep *P = &X->P;
    calib *C = &X->C;
    if (acq_open(dir, A) || prep_open(P, A, opt_s(o, "cache", nullptr))) return -1;
    if (calib_read(cal, A, C)) return fprintf(stderr, "recon: cannot read the calibration %s\n", cal), -1;
    for (int p = 0; p < A->np; p++) P->off[p] = C->off[p], P->shear[p] = C->shear[p], P->roff[p] = C->roff[p];
    const char *pf = opt_s(o, "prefer", nullptr);
    for (int p = 0; pf && p < A->np; p++)
        if (!strcmp(A->p[p].name, pf)) P->only = p + 1;
    if (pf && !P->only) return fprintf(stderr, "recon: --prefer: no part %s\n", pf), -1;
    if (C->warp) {
        memcpy(P->mv, C->mv, sizeof P->mv), memcpy(P->nmv, C->nmv, sizeof P->nmv), prep_set_warp(P, C->wu, C->wv);
        for (int p = 0; p < A->np; p++)
            for (int i = 0; i < P->nmv[p]; i++)
                printf("recon: part %s moved from %.0f deg: %.3f columns, %.3f px once a turn, %.3f rows\n", A->p[p].name, P->mv[p][i][0], P->mv[p][i][1], hypot(P->mv[p][i][2], P->mv[p][i][3]), P->mv[p][i][4]);
        printf("recon: detector distortion map from the calibration, up to %d rows\n", P->wm - 2);
    }
    X->rpm = opt_f(o, "rows-per-mm", C->rows_per_mm);   /* the scale of stage z on the detector: measured (calib) unless given */
    double omax = 0;
    for (int p = 0; p < A->np; p++) omax = fmax(omax, P->off[p]);
    P->Wst = (int)ceil(omax) + P->W;
    prep_phase_params(P, &A->p[0], opt_f(o, "delta-beta", 125), opt_f(o, "usigma", 1.2), opt_f(o, "ucoef", 0));   /* the default recipe (sharpness 2026-12-14: 125, was 250) */
    P->flatw = -1;
    {
        char fw[1200];
        const char *cdir = opt_s(o, "cache", nullptr);
        if (cdir) {
            snprintf(fw, sizeof fw, "%s/flatw.txt", cdir);
            FILE *f = fopen(fw, "r");
            if (f) {
                if (fscanf(f, "%lf", &P->flatw) != 1) P->flatw = -1;
                fclose(f);
                if (P->flatw >= 0) printf("recon: flat state %.3f (end-flat weight) from %s\n", P->flatw, fw);
            }
        }
    }
    P->flatw = opt_f(o, "flat-w", P->flatw);
    {   /* --sld F,L[,BIN]: the scintillator glare correction (prep.h) */
        const char *sl = opt_s(o, "sld", nullptr);
        double sf = 0, sl_l = 100;
        int sb = 8;
        if (sl && sscanf(sl, "%lf,%lf,%d", &sf, &sl_l, &sb) >= 2 && sf > 0) {
            prep_sld(P, sf, sl_l, sb);
            printf("recon: glare correction fraction %.3g, length %.4g px, bin %d\n", sf, sl_l, sb);
        }
    }
    /* frames: every projection scan of part 0, the other parts paired by scan and index */
    while (acq_find(&A->p[0], ACQ_PROJ, X->nscan)) X->nscan++;
    for (int s = 0; s < X->nscan; s++) {
        X->kbase[s] = X->nf;
        X->nf += acq_find(&A->p[0], ACQ_PROJ, s)->n;
        for (int p = 1; p < A->np; p++) {
            const acq_scan *a = acq_find(&A->p[0], ACQ_PROJ, s), *b = acq_find(&A->p[p], ACQ_PROJ, s);
            if (!b || b->n != a->n) return fprintf(stderr, "recon: part %s does not pair with %s\n", A->p[p].name, A->p[0].name), -1;
        }
    }
    X->th = xmalloc(sizeof *X->th * X->nf), X->zeta = xmalloc(sizeof *X->zeta * X->nf);
    X->zref = acq_find(&A->p[0], ACQ_PROJ, 0)->z[0];
    const double turn = opt_f(o, "turn", 0);   /* degrees added to every angle: a static height put onto its neighbour's grid (tools/dls) */
    double dzmax = 0, damax = 0;
    for (int s = 0; s < X->nscan; s++)
        for (int f = 0; f < acq_find(&A->p[0], ACQ_PROJ, s)->n; f++) {
            double a = 0, z = 0;
            for (int p = 0; p < A->np; p++) {
                const acq_scan *S = acq_find(&A->p[p], ACQ_PROJ, s);
                a += S->ang[f] / A->np, z += S->z[f] / A->np;
                dzmax = fmax(dzmax, fabs(S->z[f] - acq_find(&A->p[0], ACQ_PROJ, s)->z[f]));
                damax = fmax(damax, fabs(S->ang[f] - acq_find(&A->p[0], ACQ_PROJ, s)->ang[f]));
            }
            /* the stage moving down moves features to higher rows */
            X->th[X->kbase[s] + f] = (a + turn) * M_PI / 180, X->zeta[X->kbase[s] + f] = -(z - X->zref) * X->rpm;
        }
    printf("recon: %lld frames in %d scans; parts differ by up to %.2g deg and %.2g mm (%.3f rows)\n", (long long)X->nf, X->nscan, damax, dzmax,
           dzmax * X->rpm);
    /* the taper: rows the helix sees twice per turn (H - pitch); pitch in rows from the helical scan */
    for (int s = 0; s < X->nscan; s++) {
        const acq_scan *S = acq_find(&A->p[0], ACQ_PROJ, s);
        if (S->helical) X->pitch = fabs(S->z[S->n - 1] - S->z[0]) / ((S->ang[S->n - 1] - S->ang[0]) / 360) * X->rpm;
    }
    X->axis = opt_f(o, "axis", C->axis);
    X->tilt = opt_f(o, "tilt", 0);
    X->rowtime = opt_f(o, "row-time", C->rowtime);   /* frames per detector row (calib: row_time) */
    X->vtap = (int)opt_i(o, "vinterp", 3);   /* row interpolation in v: 1 linear, 2 / 3 Lanczos-2 / -3 (default 3 since 2026-12-14) */
    X->vtap = X->vtap < 1 ? 1 : X->vtap > 3 ? 3 : X->vtap;
    X->rot = opt_f(o, "rot", 0);
    X->theta = opt_f(o, "theta", 0);
    X->gpm = (int)opt_i(o, "gpm", 0);
    X->mtfs = X->mtfn = 0;
    if (opt_s(o, "mtf", nullptr)) {
        if (sscanf(opt_s(o, "mtf", nullptr), "%lf,%lf", &X->mtfs, &X->mtfn) != 2 || !(X->mtfs > 0) || !(X->mtfn > 0)) {
            fprintf(stderr, "recon: --mtf SIGMA,NSR (pixels, noise / signal power; both > 0)\n");
            return -1;
        }
    }
    X->thetaw = (int)opt_i(o, "theta-wiener", 0), X->thetan = opt_f(o, "theta-noise", 0);
    X->taper = opt_f(o, "taper", 1);   /* default 1 row: equal weights for every view of a voxel (item 4: noise -1.8 % 0306B, -1.35 % 0125, no seam change); <= 0: the old taper over the turn overlap */
    X->fine = (int)opt_i(o, "fine", 0);
    X->interp = (int)opt_i(o, "interp", 0), X->hbp_err = opt_f(o, "hbp-err", 0.2), X->hbp_os = opt_f(o, "hbp-os", 2);
    X->split = (int)opt_i(o, "split", 1), X->part = (int)opt_i(o, "part", 0);
    {   /* --destripe FILE: lines "PART v0 v1 ... v(W-1)" from recon stripes */
        /* default: <cache>/stripes.txt when it exists (recon stripes --out there); --destripe none turns it off */
        char dflt[1200] = "";
        const char *cache = opt_s(o, "cache", nullptr);
        if (cache) snprintf(dflt, sizeof dflt, "%s/stripes.txt", cache);
        const char *ds = opt_s(o, "destripe", nullptr);
        if (!ds && dflt[0]) {
            FILE *t = fopen(dflt, "r");
            if (t) fclose(t), ds = dflt;
            else fprintf(stderr, "recon: no %s: rings are not removed (make it with recon stripes --out %s)\n", dflt, dflt);
        }
        if (ds && !strcmp(ds, "none")) ds = nullptr;
        FILE *f = ds ? fopen(ds, "r") : nullptr;
        if (ds && !f) return fprintf(stderr, "recon: cannot read %s\n", ds), -1;
        if (f) printf("recon: destripe from %s\n", ds);
        char name[64];
        while (f && fscanf(f, "%63s", name) == 1) {
            int p = -1;
            for (int q = 0; q < A->np; q++)
                if (!strcmp(A->p[q].name, name)) p = q;
            float *s = xmalloc(sizeof(float) * P->W);
            for (int u = 0; u < P->W; u++) {
                double v = 0;
                if (fscanf(f, "%lf", &v) != 1) v = 0;
                s[u] = (float)exp(v);
            }
            if (p >= 0) X->stripe[p] = s;
            else free(s);
        }
        if (f) fclose(f);
    }
    X->norm = (int)opt_i(o, "norm", 1), X->air0 = (int)opt_i(o, "air0", 20), X->air1 = (int)opt_i(o, "air1", 200);
    return 0;
}

int rctx_geo(const rctx *X, double dx, fbp_geo *G)
{
    const int H = X->P.H;
    *G = (fbp_geo){.H = H, .W = X->P.Wst, .c = X->axis, .nf = (int)X->nf, .th = X->th, .zeta = X->zeta,
                   .taper = X->taper > 0 ? X->taper : X->pitch > 0 && X->pitch < H ? H - X->pitch : H / 4.0, .fcut = dx > 1.01 ? 0.5 / dx : 0, .tilt = X->tilt, .rowtime = X->rowtime, .vtap = X->vtap, .rot = X->rot, .theta = X->theta, .gpm = X->gpm, .mtfs = X->mtfs, .mtfn = X->mtfn, .thetaw = X->thetaw, .thetan = X->thetan,
                   .interp = X->interp, .hbp_err = X->hbp_err, .hbp_os = X->hbp_os, .split = X->split, .part = X->part};
    return fbp_init(G);
}

int rctx_complete(const rctx *X, const fbp_geo *G, double *zlo, double *zhi)
{
    /* every slice that some frame reaches, checked in blocks; complete = every angular bin has weight */
    double vmin = 1e300, vmax = -1e300;
    for (int64_t k = 0; k < X->nf; k++) vmin = fmin(vmin, -G->zeta[k]), vmax = fmax(vmax, X->P.H - 1 - G->zeta[k]);
    const int B = 256;
    float *S = xmalloc(sizeof *S * (size_t)G->nbin * B);
    *zlo = 1e300, *zhi = -1e300;
    for (double Z0 = floor(vmin); Z0 <= vmax; Z0 += B) {
        fbp_norm(G, Z0, B, S);
        for (int i = 0; i < B; i++) {
            int ok = 1;
            for (int b = 0; b < G->nbin && ok; b++) ok = S[(size_t)b * B + i] > 0;
            if (ok) *zlo = fmin(*zlo, Z0 + i), *zhi = fmax(*zhi, Z0 + i);
        }
    }
    free(S);
    return *zhi >= *zlo ? 0 : -1;
}

struct qwin {
    int64_t nf;
    int Wo;
    float *mem;
    size_t cap, used;   /* floats */
    size_t *off;        /* per frame: its rows' first float in mem, SIZE_MAX: none */
    int *r0, *nr;
    int pinned;         /* mem from gpipe_host (DMA both ways), else malloc (copies through pinned buffers) */
    int half;           /* rows held as IEEE half floats (2 bytes, not 4: twice the window in the same RAM); RECON_QWIN_F32=1: floats */
    double pz0;         /* the range last planned (Z0, nz): a second plan of it only sizes the memory */
    int pnz;
    _Atomic int64_t frames;
};
qwin *rctx_qwin_new(void)
{
    qwin *q = xcalloc(1, sizeof(qwin));
    q->half = getenv("RECON_QWIN_F32") == nullptr;
    return q;
}
static size_t qwin_es(const qwin *q) { return q->half ? 2 : 4; }
/* float -> IEEE half, round to nearest even (as gpipe's f2h; for rows that come through the sink) */
static uint16_t f2h_host(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u, E = (x >> 23) & 0xffu;
    uint32_t m = x & 0x7fffffu;
    if (E == 0xffu) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    const int e = (int)E - 112;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t h = m >> sh;
        const uint32_t r = m & ((1u << sh) - 1), hf = 1u << (sh - 1);
        if (r > hf || (r == hf && (h & 1))) h++;
        return (uint16_t)(s | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t r = m & 0x1fffu;
    if (r > 0x1000u || (r == 0x1000u && (h & 1))) h++;
    return (uint16_t)(s | h);
}
void rctx_qwin_free(qwin *q)
{
    if (!q) return;
    if (q->pinned) gpipe_host_free(q->mem);
    else free(q->mem);
    free(q->off), free(q->r0), free(q->nr), free(q);
}
double rctx_qwin_plan(const rctx *X, const fbp_geo *G, const fbp_roi *W, qwin *q, int alloc)
{
    if (q->nf != X->nf) {
        free(q->off), free(q->r0), free(q->nr);
        q->nf = X->nf, q->off = xmalloc(sizeof(size_t) * (size_t)X->nf), q->r0 = xmalloc(sizeof(int) * (size_t)X->nf), q->nr = xmalloc(sizeof(int) * (size_t)X->nf);
    }
    q->frames = 0;
    if (q->pnz == W->nz && q->pz0 == W->Z0 && q->Wo == G->Wo) goto sized;
    q->Wo = G->Wo, q->used = 0, q->pz0 = W->Z0, q->pnz = W->nz;
    uint8_t *need = xmalloc((size_t)X->nf);
    need_of(X, G, W, need);
    for (int64_t k = 0; k < X->nf; k++) {
        q->off[k] = SIZE_MAX;
        int r0, r1;
        if (!need[k]) continue;
        fbp_rows(G, W, (int)k, &r0, &r1);
        if (r1 <= r0) continue;
        q->off[k] = q->used, q->r0[k] = r0, q->nr[k] = r1 - r0, q->used += (size_t)(r1 - r0) * G->Wo;
    }
    free(need);
sized:
    if (alloc && q->used > q->cap) {   /* (kept across windows: its pages are touched once) */
        if (q->pinned) gpipe_host_free(q->mem);
        else free(q->mem);
        q->cap = q->used + q->used / 16;
        const size_t fl = (q->cap * qwin_es(q) + 3) / 4;   /* (the allocators count floats) */
        q->pinned = (q->mem = gpipe_host(fl)) != nullptr;
        if (!q->pinned) q->mem = xmalloc(sizeof(float) * fl);
    }
    return (double)qwin_es(q) * (double)q->used;
}
/* gpipe's mode-5 sink: frame k's band of filtered rows [r0, r0 + nr) -> its rows in the window */
static void qwin_sink(void *u, int k, int r0, int nr, const float *rows)
{
    qwin *q = u;
    if (k < 0 || k >= q->nf || q->off[k] == SIZE_MAX) return;
    if (q->r0[k] < r0 || q->r0[k] + q->nr[k] > r0 + nr) {
        fprintf(stderr, "recon: frame %d: filtered rows [%d, %d) lack [%d, %d)\n", k, r0, r0 + nr, q->r0[k], q->r0[k] + q->nr[k]);
        return;
    }
    const float *src = rows + (size_t)(q->r0[k] - r0) * q->Wo;
    const size_t n = (size_t)q->nr[k] * q->Wo;
    if (q->half) {
        uint16_t *d = (uint16_t *)q->mem + q->off[k];
        for (size_t i = 0; i < n; i++) d[i] = f2h_host(src[i]);
    } else
        memcpy(q->mem + q->off[k], src, sizeof(float) * n);
    q->frames++;
}

static float *qwin_dest(void *u, int k, int *r0, int *nr)
{
    qwin *q = u;
    if (k < 0 || k >= q->nf || q->off[k] == SIZE_MAX) return nullptr;
    *r0 = q->r0[k], *nr = q->nr[k];
    q->frames++;
    return (float *)((char *)q->mem + q->off[k] * qwin_es(q));
}

static int rctx_box1(const rctx *X, const fbp_geo *G, const fbp_roi *R, const rbox_opt *bo, float *vol, rbox_stat *st);
static int rctx_box2(const rctx *X, const fbp_geo *G, const fbp_roi *R, const rbox_opt *bo, float *vol, rbox_stat *st)
{
    if (X->fine < 1) return rctx_box1(X, G, R, bo, vol, st);
    if (bo->u8) return fprintf(stderr, "recon: bytes from the device are not made with --fine\n"), 1;
    fbp_roi F = *R;
    F.dx = R->dx / 2, F.nx = 2 * R->nx, F.ny = 2 * R->ny, F.x0 = R->x0 - R->dx / 4, F.y0 = R->y0 - R->dx / 4;
    const size_t ns = (size_t)F.nx * F.ny;
    float *f = xmalloc(sizeof(float) * ns * R->nz);
    const int rc = rctx_box1(X, G, &F, bo, f, st);
    if (!rc)
        for (int z = 0; z < R->nz; z++)
            for (int y = 0; y < R->ny; y++)
                for (int x = 0; x < R->nx; x++) {
                    const float *p = f + (size_t)z * ns + (size_t)(2 * y) * F.nx + 2 * x;
                    vol[((size_t)z * R->ny + y) * R->nx + x] = 0.25f * (p[0] + p[1] + p[F.nx] + p[F.nx + 1]);
                }
    free(f);
    return rc;
}
static int rctx_box1(const rctx *X, const fbp_geo *G, const fbp_roi *R, const rbox_opt *bo, float *vol, rbox_stat *st)
{
    const acq *A = &X->A;
    const prep *P = &X->P;
    const int64_t nf = X->nf;
    float *S = xmalloc(sizeof *S * (size_t)G->nbin * R->nz);
    fbp_norm(G, R->Z0, R->nz, S);
    int64_t incomplete = 0;
    for (int i = 0; i < R->nz; i++) {
        int miss = 0;
        for (int b = 0; b < G->nbin; b++) miss += !(S[(size_t)b * R->nz + i] > 0);
        incomplete += miss > 0;
    }
    if (incomplete) printf("recon: WARNING %lld of %d slices lack some angles (outside the scanned range?)\n", (long long)incomplete, R->nz);
    uint8_t *need = xmalloc((size_t)nf);
    const int64_t nneed = need_of(X, G, R, need);
    if (bo->verbose) {   /* sinogram modes put each frame at its bin's centre angle: how far that moves the box's farthest point */
        double dev = 0, rmax = 0;
        for (int64_t k = 0; k < nf; k++)
            if (need[k]) dev = fmax(dev, fabs(remainder(X->th[k] - (G->ph + G->bin[k] * 2 * M_PI / G->nbin), 2 * M_PI)));
        for (int c = 0; c < 4; c++) rmax = fmax(rmax, hypot(R->x0 + (c & 1) * (R->nx - 1) * R->dx, R->y0 + (c >> 1) * (R->ny - 1) * R->dx));
        printf("recon: frames sit within %.3g rad of their bin centres: up to %.3f px at the box's farthest point (%.0f px from the axis)\n", dev,
               dev * rmax, rmax);
    }
    int njob, *jscan, *jfile;
    jobs_of(X, need, &jscan, &jfile, &njob);
    const int T = recon_threads();
    if (bo->verbose)
        printf("recon: box %d x %d x %d at Z0 %.1f (dx %.2f), %lld frames from %d files per part, %d threads\n", R->nz, R->ny, R->nx, R->Z0, R->dx,
               (long long)nneed, njob, T);
    const size_t nv = (size_t)R->nz * R->ny * R->nx;
    int64_t kbase[ACQ_MAXSCAN];
    memcpy(kbase, X->kbase, sizeof kbase);
    roijob J = {.stripe = {X->stripe[0], X->stripe[1], X->stripe[2], X->stripe[3]}, .norm = X->norm, .air0 = X->air0, .air1 = X->air1, .A = A, .P = P, .G = G, .R = R, .S = S, .need = need, .jscan = jscan, .jfile = jfile, .kbase = kbase, .nacc = T, .fc = bo->fc,
                .mu = PTHREAD_MUTEX_INITIALIZER, .t0 = now_s(), .total = nneed};
    J.acc = xcalloc((size_t)T, sizeof(float *)), J.free_acc = xmalloc(sizeof(int) * T);
    int rc = 0;
    double io0[4];
    upc_io(io0);
    if (bo->gpu) {   /* the device: CUDA_VISIBLE_DEVICES */
        const int e = G->vtap > 1 ? G->vtap - 1 : 0;   /* (fbp_rows: at most nz + 2 + 2 e rows a frame) */
        if (!(J.gpu = gpipe_new(P, G, R, S, bo->qin ? R->nz + 2 + 2 * e : P->H, bo->qout && bo->batch < 8 ? 8 : bo->batch, bo->qout ? 5 : bo->bp))) rc = 1;
        else {
            const char *gp = getenv("RECON_GPU_PREP");
            const int pr = bo->qin || (gp && !strcmp(gp, "0")) ? 1 : gpipe_prep_init(J.gpu, P, J.stripe, J.norm, J.air0, J.air1);
            if (pr < 0) rc = 1;
            J.gprep = pr == 0;
            if (J.gprep) pin_pool(T, (size_t)P->H * (P->np * P->W > P->Wst ? P->np * P->W : P->Wst));
        }
        if (rc) {
        } else if (bo->qout && bo->qout->pinned) {
            gpipe_dest(J.gpu, qwin_dest, bo->qout);
            rc = gpipe_qhalf(J.gpu, bo->qout->half);
        }
        else if (bo->qout) gpipe_sink(J.gpu, qwin_sink, bo->qout);
        else pin_pool(T, (size_t)P->H * P->Wst);
        J.acc[0] = vol;
        J.nacc = 1;
    } else {
        J.acc[0] = vol, memset(vol, 0, sizeof(float) * nv);
        for (int i = 1; i < T; i++) J.acc[i] = xcalloc(nv, sizeof(float));
        for (int i = 0; i < T; i++) J.free_acc[i] = i;
        J.nfree = T;
    }
    const float scale = (float)(1e4 / A->p[0].pix_um * (X->split > 1 ? X->split : 1));   /* per pixel -> per cm, as ESRF's volumes; a split has 1 / split of the angles */
    if (!rc) {
        if (bo->qin) {   /* the second pass: the window's filtered rows, frames in index order */
            const qwin *q = bo->qin;
            rc = gpipe_qhalf(J.gpu, q->half);
            for (int64_t k = 0; k < nf && !rc; k++) {
                if (!need[k]) continue;
                int r0, r1;
                fbp_rows(G, R, (int)k, &r0, &r1);
                if (r1 <= r0) continue;
                if (k >= q->nf || q->off[k] == SIZE_MAX || r0 < q->r0[k] || r1 > q->r0[k] + q->nr[k]) {
                    fprintf(stderr, "recon: frame %lld rows [%d, %d) are not in the window\n", (long long)k, r0, r1);
                    rc = 1;
                    break;
                }
                rc = gpipe_feed(J.gpu, (const float *)((const char *)q->mem + (q->off[k] + (size_t)(r0 - q->r0[k]) * q->Wo) * qwin_es(q)), r0, r1 - r0, (int)k,
                                q->pinned);
                J.done_frames++;
            }
        } else
            par_for(njob, do_file, &J);
        rc |= J.bad;
        if (bo->qout && J.gpu) {
            rc |= gpipe_drain(J.gpu);
            if (!rc && bo->qout->frames != nneed) printf("recon: the window holds %lld of %lld frames\n", (long long)bo->qout->frames, (long long)nneed);
        }
        if (bo->fc && J.fc_copies < njob) printf("recon: %lld of %d files decoded outside the window\n", (long long)(njob - J.fc_copies), njob);
        if (J.gpu && bo->bp == 3 && bo->sino) {
            int nb, W;
            const int *off;
            float *s = gpipe_sinograms(J.gpu, &nb, &W, &off);
            bo->sino(bo->u, s, nb, W, G, R);
        } else if (J.gpu && !bo->qout) rc |= gpipe_read(J.gpu, vol, bo->u8, scale, bo->u8l, bo->u8s);
    }
    const double el = now_s() - J.t0;
    if (bo->verbose) {
        printf("recon: thread seconds: decode %.1f, flat + stitch %.1f, phase %.1f, filter %.1f, backprojection %.1f%s\n", J.ns[0] * 1e-9, J.ns[1] * 1e-9,
               J.ns[2] * 1e-9, J.ns[3] * 1e-9, J.ns[4] * 1e-9, J.gpu ? " (device: phase, filter, backprojection)" : "");
        if (J.gpu) printf("recon: device busy %.1f s of %.1f\n", gpipe_seconds(J.gpu), el);
    }
    if (!rc && vol && !bo->qout && !bo->u8) {
        for (int i = 1; i < J.nacc; i++)
            for (size_t v = 0; v < nv; v++) vol[v] += J.acc[i][v];
        for (size_t v = 0; v < nv; v++) vol[v] *= scale;
    }
    if (st) {
        st->frames = nneed, st->seconds = el, st->decode_s = J.ns[0] * 1e-9;
        obs *o = &st->o;
        double io1[4];
        upc_io(io1);
        *o = (obs){.wall = el, .threads = T, .boxes = 1, .frames = nneed, .io_hit_b = io1[0] - io0[0], .io_miss_b = io1[1] - io0[1],
                   .io_src_b = io1[2] - io0[2], .fetch_s = io1[3] - io0[3]};
        for (int i = 0; i < OBS_CPU; i++) o->cpu_s[i] = J.ns[i] * 1e-9;
        if (J.gpu) gpipe_obs(J.gpu, o);
    }
    for (int i = 1; i < T; i++) free(J.acc[i]);
    gpipe_free(J.gpu);
    free(J.acc), free(J.free_acc), free(need), free(jscan), free(jfile), free(S);
    return rc != 0;
}

static int cmd_roi(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z0", "nz", "x0", "y0", "nx", "ny", "dx", "delta-beta", "usigma",
                                        "ucoef", "axis", "prefer", "gpu", "batch", "bp", "tilt", "rot", "turn", "theta", "norm", "air0", "air1", "split", "part", "gpm", "mtf", "theta-wiener", "theta-noise", "destripe", "rows-per-mm", "interp", "hbp-err", "hbp-os", "taper", "flat-w", "fine", "row-time", "vinterp", "sld", nullptr};
    const opts o = {argc, argv, known};
    const char *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --out VOL.zarr --z0 Z --nz N [--x0 X --y0 Y --nx N --ny N --dx D] [--cache DIR] "
                      "[--delta-beta 125 --usigma 1.2 --ucoef 0] [--axis C] [--tilt px/row] [--rot px/row] [--row-time frames/row] [--theta W bins] [--norm 1 --air0 20 --air1 200] [--split K --part k] [--gpm 1] [--mtf SIGMA,NSR] [--destripe FILE] [--theta-wiener 1 [--theta-noise N]] [--rows-per-mm R] [--interp 0|1 --hbp-err 0.2 --hbp-os 2] [--taper rows] [--flat-w 0..1] [--fine 0|1] [--vinterp 3|2|1] [--sld F,L[,BIN]] [--gpu 1 --batch 16 --bp 0|1|2]") ||
        !out)
        return 2;
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    const double dx = opt_f(&o, "dx", 1);
    fbp_geo G;
    if (rctx_geo(&X, dx, &G)) return fprintf(stderr, "roi: bad geometry\n"), 1;
    printf("roi: %d bins per turn, pitch %.2f rows, taper %.1f rows, axis %.2f, stitched width %d, filtered width %d (FFT %d), Paganin margin %d rows\n",
           G.nbin, X.pitch, G.taper, G.c, X.P.Wst, G.Wo, G.nfft, X.P.pm);
    fbp_roi R = {.Z0 = opt_f(&o, "z0", 0), .nz = (int)opt_i(&o, "nz", 1), .dx = dx, .nx = (int)opt_i(&o, "nx", (int)(2 * X.axis / dx)),
                 .ny = (int)opt_i(&o, "ny", (int)(2 * X.axis / dx))};
    R.x0 = opt_f(&o, "x0", -(R.nx - 1) * dx / 2), R.y0 = opt_f(&o, "y0", -(R.ny - 1) * dx / 2);
    rbox_opt bo = {.gpu = (int)opt_i(&o, "gpu", 0), .batch = (int)opt_i(&o, "batch", 16), .bp = (int)opt_i(&o, "bp", 2), .verbose = 1};
    const size_t nv = (size_t)R.nz * R.ny * R.nx;
    float *vol = xmalloc(sizeof(float) * nv);
    rbox_stat st = {0};
    /* device boxes decode (and glare-correct) every frame first, into memory, when that fits in half the memory left (recon_mem_avail:
       the host's, or a cgroup limit's): the GPU lock
       (RECON_GPU_LOCK) then covers only flat field, stitch and the device's work. RECON_ROI_WINDOW=0: off */
    fcache *fc = nullptr;
    const char *rw = getenv("RECON_ROI_WINDOW");
    if (bo.gpu && X.fine < 1 && !(rw && !strcmp(rw, "0"))) {
        const double kb = recon_mem_avail(nullptr) / 1024;
        const double need_b = rctx_fcache_bytes(&X, &G, &R), t0 = now_s();
        if (need_b <= kb * 1024 * 0.5 && (fc = rctx_fcache(&X, &G, &R, &st.o))) {
            bo.fc = fc;
            printf("roi: decoded%s %.1f GB before the device lock in %.1f s\n", X.P.sld_f > 0 ? " and glare-corrected" : "", need_b / 1e9, now_s() - t0);
        }
    }
    int rc = rctx_box(&X, &G, &R, &bo, vol, &st);
    rctx_fcache_free(fc);
    if (!rc) {
        /* a float32 zarr (zf: blosc-zstd, shuffled, chunks compressed in parallel), the box's geometry in its attributes */
        char hb[2048];
        snprintf(hb, sizeof hb,
                 "{\"recon\": {\"units\": \"1/cm\", \"Z0\": %.17g, \"x0\": %.17g, \"y0\": %.17g, \"dx\": %.17g, \"axis\": %.9g, \"rows_per_mm\": %.9g, "
                 "\"zref_mm\": %.9g, \"delta_beta\": %g, \"unsharp_sigma\": %g, \"unsharp_coef\": %g, \"frames\": %lld, \"seconds\": %.1f}}\n",
                 R.Z0, R.x0, R.y0, dx, G.c, X.rpm, X.zref, X.P.delta_beta, X.P.usigma, X.P.ucoef, (long long)st.frames, st.seconds);
        const double tw = now_s();
        rc = zf_write(out, "<f4", 3, (const int64_t[]){R.nz, R.ny, R.nx}, nullptr, vol, hb) != 0;
        st.o.write_s = now_s() - tw, st.o.write_b = 4.0 * nv;
        upc_cache_report();
        printf("roi: %lld frames in %.1f s (%.1f frames/s, %.3g voxel updates/s); wrote %s\n", (long long)st.frames, st.seconds, st.frames / st.seconds,
               (double)st.frames * nv / st.seconds, out);
        obs_report(&st.o, "roi");
    }
    free(vol), fbp_free(&G), rctx_free(&X);
    return rc != 0;
}
RECON_CMD(roi, cmd_roi, "reconstruct a box of slices (CPU, or --gpu 1): roi --scroll DIR --calib FILE --out VOL.zarr --z0 Z --nz N [--nx --ny --x0 --y0 --dx] [--cache DIR]");

/* a shared GPU: RECON_GPU_LOCK=FILE holds an exclusive flock on FILE for each box (other users of the card take the same lock between
   recon's boxes); RECON_GPU_YIELD=FILE waits before each box while FILE exists and is younger than 10 minutes (a queue waiting for the
   card). Both unset: neither. */
int rctx_box(const rctx *X, const fbp_geo *G, const fbp_roi *R, const rbox_opt *bo, float *vol, rbox_stat *st)
{
    const char *yp = bo->gpu ? getenv("RECON_GPU_YIELD") : nullptr, *lp = bo->gpu ? getenv("RECON_GPU_LOCK") : nullptr;
    struct stat sb;
    for (int said = 0; yp && *yp && !stat(yp, &sb) && time(nullptr) - sb.st_mtime < 600; said = 1) {
        if (!said) printf("recon: %s is fresh: waiting\n", yp), fflush(stdout);
        sleep(30);
    }
    int fd = lp && *lp ? open(lp, O_RDWR | O_CREAT, 0664) : -1;
    if (fd >= 0 && flock(fd, LOCK_EX)) close(fd), fd = -1;
    const int rc = rctx_box2(X, G, R, bo, vol, st);
    if (fd >= 0) flock(fd, LOCK_UN), close(fd);
    return rc;
}

/* recon need: the container files a box of slices reads (projection files of every part), and every dark and flat file, one path
   per line: the list to fetch raw sources for */
static int cmd_need(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "z0", "nz", "split", "part", nullptr};
    const opts o = {argc, argv, known};
    if (opt_check(&o, "--scroll DIR --calib FILE --z0 Z --nz N")) return 2;
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    fbp_geo G;
    if (rctx_geo(&X, 1, &G)) return 1;
    const fbp_roi R = {.Z0 = opt_f(&o, "z0", 0), .nz = (int)opt_i(&o, "nz", 1), .dx = 1, .nx = 1, .ny = 1};
    uint8_t *need = xmalloc((size_t)X.nf);
    need_of(&X, &G, &R, need);
    int nj, *js, *jf;
    jobs_of(&X, need, &js, &jf, &nj);
    char path[1200];
    for (int p = 0; p < X.A.np; p++) {
        const acq_part *A = &X.A.p[p];
        for (int j = 0; j < nj; j++) acq_file(A, acq_find(A, ACQ_PROJ, js[j]), jf[j], path, sizeof path), printf("%s\n", path);
        for (int s = 0; s < A->ns; s++)
            if (A->sc[s].kind != ACQ_PROJ)
                for (int k = 0; k * A->fpf < A->sc[s].n; k++) acq_file(A, &A->sc[s], k, path, sizeof path), printf("%s\n", path);
    }
    free(need), free(js), free(jf), fbp_free(&G), rctx_free(&X);
    return 0;
}
RECON_CMD(need, cmd_need, "the container files a box reads, and every dark and flat file: need --scroll DIR --calib FILE --z0 Z --nz N");
