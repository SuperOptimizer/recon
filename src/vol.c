/* recon vol: a scroll's volume (or a range of its slices) as an 8-bit zarr, slab by slab on the device.

   The array holds slices Z0 .. Z0 + nz - 1 of the reconstruction frame (roi's Z); by default every slice that all angles reach.
   Values: the attenuation in 1/cm mapped linearly from [lo, hi] onto 0..255 (clipped). lo / hi are given, or taken from the first slab:
   the 0.05 and 99.95 percentiles of its voxels inside the scanned disc. Both are recorded in the array's attributes, with everything
   needed to map back. Slabs already written (listed in DIR/recon_slabs.txt) are skipped, so a run can stop after --minutes and a later
   run with the same options continues. */
#include "rctx.h"
#include "zarr.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

/* percentiles of the voxels within radius rad (pixels of the box grid) of the axis, from a subsample */
static void window_of(const float *v, int nz, int ny, int nx, double cx, double cy, double rad, double plo, double phi, double *lo, double *hi)
{
    size_t n = 0, cap = 1 << 22;
    float *s = xmalloc(sizeof(float) * cap);
    const size_t tot = (size_t)nz * ny * nx, step = tot / cap + 1;
    for (size_t i = 0; i < tot && n < cap; i += step) {
        const int ix = (int)(i % nx), iy = (int)(i / nx % ny);
        if (hypot(ix - cx, iy - cy) < rad) s[n++] = v[i];
    }
    qsort(s, n, sizeof *s, cmpf);
    *lo = n ? s[(size_t)(plo * (n - 1))] : 0, *hi = n ? s[(size_t)(phi * (n - 1))] : 1;
    free(s);
}

static int slab_done(const char *list, long z)
{
    FILE *f = fopen(list, "r");
    if (!f) return 0;
    long a;
    int hit = 0;
    while (!hit && fscanf(f, "%ld", &a) == 1) hit = a == z;
    fclose(f);
    return hit;
}

/* write the held slices [*z0, *z1) (u: the chunk block's slices from its first) and list their slabs as done */
static int flush_slices(zarr *Z, const char *list, const uint8_t *u, int ny, int nx, int cz, int slab, long *z0, long *z1, obs *sum)
{
    const size_t plane = (size_t)ny * nx;
    const int64_t lo[3] = {*z0, 0, 0}, n[3] = {*z1 - *z0, 1, 1}, bn[3] = {n[0], ny, nx};
    const double t = now_s();
    if (zarr_write(Z, lo, bn, u + (size_t)(*z0 % cz) * plane)) return 1;
    sum->write_s += now_s() - t, sum->write_b += (double)n[0] * plane;
    FILE *f = fopen(list, "a");
    if (!f) return 1;
    for (long z = *z0; z < *z1; z += slab) fprintf(f, "%ld\n", z);
    fclose(f);
    *z0 = *z1 = -1;
    return 0;
}

/* the writes run on their own thread, one chunk block at a time, while the next block is reconstructed into the other buffer */
typedef struct {
    pthread_t th;
    int on, rc;
    zarr *Z;
    const char *list;
    const uint8_t *u;
    int ny, nx, cz, slab;
    long z0, z1;
    obs o;
} wjob;
static void *wrun(void *p)
{
    wjob *w = p;
    long a = w->z0, b = w->z1;
    w->o = (obs){0};
    w->rc = flush_slices(w->Z, w->list, w->u, w->ny, w->nx, w->cz, w->slab, &a, &b, &w->o);
    return nullptr;
}
static int wjoin(wjob *w, obs *sum)
{
    if (!w->on) return 0;
    pthread_join(w->th, nullptr);
    w->on = 0, sum->write_s += w->o.write_s, sum->write_b += w->o.write_b;
    return w->rc;
}
/* write slices [*z0, *z1) of u in the background (after the previous write); u is the writer's until the next wstart / wjoin */
static int wstart(wjob *w, zarr *Z, const char *list, const uint8_t *u, int ny, int nx, int cz, int slab, long *z0, long *z1, obs *sum)
{
    const int rc = wjoin(w, sum);
    if (rc) return rc;
    *w = (wjob){.Z = Z, .list = list, .u = u, .ny = ny, .nx = nx, .cz = cz, .slab = slab, .z0 = *z0, .z1 = *z1};
    *z0 = *z1 = -1;
    if (pthread_create(&w->th, nullptr, wrun, w)) return 1;
    w->on = 1;
    return 0;
}

/* the super-slab window's most slices: past ~128 the Paganin margins' share is small (58 rows of 186) and the window's memory large */
enum { SUPER_MAX = 128 };
/* the next window's frames decoded on their own thread while this window's slabs run on the device (vol --super's prefetch) */
typedef struct {
    pthread_t th;
    int on;
    const rctx *X;
    const fbp_geo *G;
    fbp_roi W;
    fcache *fc;
    obs o;
    double sec;
} pfjob;
static void *pfrun(void *p)
{
    pfjob *f = p;
    const double t = now_s();
    f->o = (obs){0};
    f->fc = rctx_fcache(f->X, f->G, &f->W, &f->o);
    f->sec = now_s() - t;
    return nullptr;
}
/* the super-slab window at slice z: the most slabs (up to SUPER_MAX slices) whose filtered rows fit in wgb GB; plans qw for it */
static long super_size(const rctx *X, const fbp_geo *G, const fbp_roi *R0, double Z0, long z, long nz, int slab, double wgb, qwin *qw)
{
    fbp_roi W = *R0;
    long most = ((nz - z < SUPER_MAX ? nz - z : SUPER_MAX) + slab - 1) / slab, lo_s = 1, hi_s = most;
    W.Z0 = Z0 + z;
    W.nz = (int)(most * slab < nz - z ? most * slab : nz - z);
    if (rctx_qwin_plan(X, G, &W, qw, 0) <= wgb * 1e9) lo_s = most;   /* (the common case: one plan) */
    while (lo_s < hi_s) {
        const long mid = (lo_s + hi_s + 1) / 2;
        W.nz = (int)(mid * slab < nz - z ? mid * slab : nz - z);
        if (rctx_qwin_plan(X, G, &W, qw, 0) <= wgb * 1e9) lo_s = mid;
        else hi_s = mid - 1;
    }
    return lo_s * slab < nz - z ? lo_s * slab : nz - z;
}

static int cmd_vol(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z0", "nz", "dx", "delta-beta", "usigma", "ucoef", "axis", "slab", "lo", "hi",
                                        "minutes", "batch", "bp", "x0", "y0", "nx", "ny", "blosc", "theta", "norm", "gpm", "mtf", "destripe", "flat-w", "fine", "rows-per-mm", "row-time", "window", "vinterp", "sld", "super", "prefetch", nullptr};
    const opts o = {argc, argv, known};
    const char *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --out DIR.zarr [--z0 Z --nz N] [--dx 1] [--slab 16] [--lo L --hi H (1/cm)] [--minutes M] [--cache DIR] "
                      "[--bp 2] [--window GB (half the available RAM; 0 off)] [--super 1|0] [--prefetch 1|0]") ||
        !out)
        return 2;
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    const double dx = opt_f(&o, "dx", 1);
    fbp_geo G;
    if (rctx_geo(&X, dx, &G)) return fprintf(stderr, "vol: bad geometry\n"), 1;
    double zlo, zhi;
    if (rctx_complete(&X, &G, &zlo, &zhi)) return fprintf(stderr, "vol: no slice is reached by every angle\n"), 1;
    const double Z0 = opt_f(&o, "z0", zlo);
    const long nz = opt_i(&o, "nz", (long)(zhi - Z0) + 1);
    const int n = (int)(2 * X.axis / dx), slab = (int)opt_i(&o, "slab", 16);
    /* a box of the slices instead of the whole slice: --x0 --y0 --nx --ny (pixels from the axis, y up) */
    const int bnx = (int)opt_i(&o, "nx", n), bny = (int)opt_i(&o, "ny", n);
    printf("vol: complete slices Z %.0f .. %.0f (%.0f); writing Z %.0f .. %.0f as %ld x %d x %d, slabs of %d\n", zlo, zhi, zhi - zlo + 1, Z0, Z0 + nz - 1,
           nz, n, n, slab);
    const fbp_roi R0 = {.dx = dx, .nx = bnx, .ny = bny, .x0 = opt_f(&o, "x0", -(n - 1) * dx / 2), .y0 = opt_f(&o, "y0", -(n - 1) * dx / 2)};
    rbox_opt bo = {.gpu = 1, .batch = (int)opt_i(&o, "batch", 16), .bp = (int)opt_i(&o, "bp", 2), .verbose = 0};
    char list[1200];
    snprintf(list, sizeof list, "%s/recon_slabs.txt", out);
    double lo = opt_f(&o, "lo", NAN), hi = opt_f(&o, "hi", NAN);
    zarr *Z = nullptr;
    json *at = zarr_attrs(out);
    if (at) {   /* continuing: the window and geometry come from the array */
        const json *r = json_get(at, "recon");
        if (fabs(json_num(json_get(r, "Z0"), NAN) - Z0) > 1e-6 || fabs(json_num(json_get(r, "dx"), NAN) - dx) > 1e-9)
            return fprintf(stderr, "vol: %s holds another range or spacing\n", out), 1;
        lo = json_num(json_get(r, "lo_per_cm"), NAN), hi = json_num(json_get(r, "hi_per_cm"), NAN);
        json_free(at);
        if (!(Z = zarr_open(out, nullptr, 0))) return 1;
        printf("vol: continuing %s (window %.5g .. %.5g 1/cm)\n", out, lo, hi);
    }
    const size_t ns = (size_t)slab * bny * bnx;
    float *v = xmalloc(sizeof(float) * ns);
    /* u8 slices are written a zarr chunk's depth at a time (128 slices): a slab-sized write would rewrite each chunk of its block once
       per slab (decompress, merge, recompress: 19 MB/s on full slices) */
    const int CZ = 128 % slab == 0 ? 128 : slab;
    const size_t plane = (size_t)bny * bnx;
    uint8_t *ubuf[2] = {xmalloc(plane * CZ), xmalloc(plane * CZ)}, *u = ubuf[0];
    /* touched now, so the memory left (recon_mem_avail) counts them before the window and the prefetch are sized: on full slices they
       are 2 x 10 GB, and in a run longer than one chunk depth the second fills only after the first 128 slices (in a 40 GB budget a
       window sized before then overran it) */
    memset(ubuf[0], 0, plane * CZ);
    if (nz > CZ) memset(ubuf[1], 0, plane * CZ);
    int ucur = 0;
    wjob wj = {0};
    long pz0 = -1, pz1 = -1;   /* slices held in u, not written yet */
    const double t0 = now_s(), lim = opt_f(&o, "minutes", 0) * 60;
    int rc = 0, done = 0;
    obs sum = {0};
    /* --window GB: decoded frames kept in RAM for the slabs of a window of slices (each container decoded once per window, not per
       slab); 0: decode per slab */
    double wgb = opt_f(&o, "window", -1);
    if (wgb < 0) wgb = recon_mem_avail(nullptr) * 0.5 / 1e9;   /* default: half the memory left now (the host's, or a cgroup limit's) */
    long wend = 0;
    fcache *fc = nullptr;
    /* --super 1 (default with a window): the window holds filtered rows, not decoded frames: one first pass phase retrieves and
       filters every frame the window's slices need, once, for all of them (the slab's band and margins once per window instead of
       once per slab); each slab then only accumulates its sinograms from those rows and backprojects. 0: the decoded-frame window */
    const int super = wgb > 0 && opt_i(&o, "super", 1) && bo.bp >= 1 && bo.bp <= 2 && X.fine < 1;
    qwin *qw = super ? rctx_qwin_new() : nullptr;
    /* --prefetch 1 (default with --super): the next window's frames are decoded into RAM while this window's slabs run, when they
       fit in the RAM then available less 16 GB; its first pass then reads them instead of decoding */
    const int prefetch = super && opt_i(&o, "prefetch", 1);
    pfjob pf = {0};
    qwin *qs = prefetch ? rctx_qwin_new() : nullptr;
    for (long z = 0; z < nz && !rc; z += slab) {
        if (slab_done(list, z)) continue;
        if (lim > 0 && done && (now_s() - t0) * (done + 1) / done > lim) {
            printf("vol: stopping before slab %ld (time limit); run again to continue\n", z);
            break;
        }
        if (super && z >= wend) {   /* the next window's filtered rows: as many slabs as fit in --window GB */
            fbp_roi W = R0;
            const double ts = now_s();
            const long m = super_size(&X, &G, &R0, Z0, z, nz, slab, wgb, qw);
            W.Z0 = Z0 + z, W.nz = (int)m;
            const double b = rctx_qwin_plan(&X, &G, &W, qw, 1), tsz = now_s() - ts;
            double tw = 0;
            fcache *pfc = nullptr;
            if (pf.on) {   /* the prefetched frames: used when they are this window's */
                const double tj = now_s();
                pthread_join(pf.th, nullptr);
                pf.on = 0, tw = now_s() - tj;
                obs_add(&sum, &pf.o);
                if (pf.fc && pf.W.Z0 == W.Z0 && pf.W.nz == W.nz) pfc = pf.fc;
                else rctx_fcache_free(pf.fc);
                pf.fc = nullptr;
            }
            const double tf = now_s();
            rbox_opt b1 = bo;
            b1.qout = qw, b1.qin = nullptr, b1.fc = pfc;
            rbox_stat s1;
            rc = rctx_box(&X, &G, &W, &b1, nullptr, &s1);
            rctx_fcache_free(pfc);
            if (rc) break;
            obs_add(&sum, &s1.o);
            bo.qin = qw;
            printf("vol: filtered rows of slices Z %.0f .. %.0f (%ld): %.1f GB, first pass %.1f s (%.1f s in the box; sized in %.1f s)%s", W.Z0, W.Z0 + m - 1, m,
                   b / 1e9, now_s() - tf, s1.seconds, tsz, pfc ? "; frames prefetched" : "\n");
            if (pfc) printf(" (%.1f s, waited %.1f s)\n", pf.sec, tw);
            wend = z + m;
            if (prefetch && wend < nz) {   /* the next window's frames, decoded while this one's slabs run */
                pf.X = &X, pf.G = &G, pf.W = R0;
                pf.W.Z0 = Z0 + wend, pf.W.nz = (int)super_size(&X, &G, &R0, Z0, wend, nz, slab, wgb, qs);   /* (qs: sizing only, not qw's live plan) */
                double cap;   /* a margin of 16 GB, or a tenth of a smaller cgroup limit (systemd-run -p MemoryMax) */
                const double av = recon_mem_avail(&cap), need = rctx_fcache_bytes(&X, &G, &pf.W), have = av - (cap * 0.1 < 16e9 ? cap * 0.1 : 16e9);
                if (need <= have && !pthread_create(&pf.th, nullptr, pfrun, &pf)) pf.on = 1;
                else printf("vol: next window's frames not prefetched (%.1f GB, %.1f GB of RAM free)\n", need / 1e9, have / 1e9);
            }
            fflush(stdout);
        }
        if (!super && wgb > 0 && z >= wend) {   /* decode once for many slabs: the next window of slices, as many as fit in --window GB */
            rctx_fcache_free(fc), bo.fc = fc = nullptr;
            fbp_roi W = R0;
            /* the most slabs (up to the rest, at most 1024 slices) whose window fits: bisection on the slab count */
            const double ts = now_s();
            const long most = ((nz - z < 1024 ? nz - z : 1024) + slab - 1) / slab;
            long lo_s = 1, hi_s = most;
            W.Z0 = Z0 + z;
            while (lo_s < hi_s) {
                const long mid = (lo_s + hi_s + 1) / 2;
                W.nz = (int)(mid * slab < nz - z ? mid * slab : nz - z);
                if (rctx_fcache_bytes(&X, &G, &W) <= wgb * 1e9) lo_s = mid;
                else hi_s = mid - 1;
            }
            long m = lo_s * slab < nz - z ? lo_s * slab : nz - z;
            W.nz = (int)m;
            const double b = rctx_fcache_bytes(&X, &G, &W), tsz = now_s() - ts;
            if (b <= wgb * 1e9) {
                const double tf = now_s();
                if (!(fc = rctx_fcache(&X, &G, &W, &sum))) { rc = 1; break; }
                bo.fc = fc;
                printf("vol: decoded slices Z %.0f .. %.0f (%ld) once: %.1f GB in %.1f s (sized in %.1f s)\n", W.Z0, W.Z0 + m - 1, m, b / 1e9, now_s() - tf, tsz);
            }
            wend = z + m;
        }
        fbp_roi R = R0;
        R.Z0 = Z0 + z, R.nz = (int)(nz - z < slab ? nz - z : slab);
        if (pz0 >= 0 && (z != pz1 || z / CZ != pz0 / CZ)) {
            if ((rc = wstart(&wj, Z, list, u, bny, bnx, CZ, slab, &pz0, &pz1, &sum))) break;
            u = ubuf[ucur ^= 1];
        }
        rbox_stat st;
        if ((rc = rctx_box(&X, &G, &R, &bo, v, &st))) break;
        if (!Z) {   /* the first slab: the window, then the array */
            if (!(lo < hi)) window_of(v, R.nz, bny, bnx, -R0.x0 / dx, -R0.y0 / dx, X.axis / dx, 0.0005, 0.9995, &lo, &hi);
            char a[1024];
            snprintf(a, sizeof a,
                     "{\"recon\": {\"Z0\": %.17g, \"dx\": %.17g, \"x0\": %.17g, \"y0\": %.17g, \"y_up\": true, \"lo_per_cm\": %.9g, \"hi_per_cm\": %.9g, \"axis\": %.9g, \"rows_per_mm\": %.9g, "
                     "\"zref_mm\": %.9g, \"delta_beta\": %g, \"unsharp_sigma\": %g, \"unsharp_coef\": %g, \"bp\": %d, "
                     "\"note\": \"u8 = 255 (mu - lo) / (hi - lo), mu in 1/cm; slice i is Z = Z0 + i of recon's frame\"}}",
                     Z0, dx, R0.x0, R0.y0, lo, hi, X.axis, X.rpm, X.zref, X.P.delta_beta, X.P.usigma, X.P.ucoef, bo.bp);
            const int64_t shape[3] = {nz, bny, bnx};
            const int chunk[3] = {128, 128, 128};
            /* always blosc-zstd: nothing new is written raw (--blosc 0 is refused) */
            if (!opt_i(&o, "blosc", 1)) { fprintf(stderr, "vol: --blosc 0 (raw chunks) is no longer written\n"), rc = 1; break; }
            if (!(Z = zarr_create(out, 0, shape, chunk, 1, X.A.p[0].pix_um * dx, a))) { rc = 1; break; }
            printf("vol: window %.5g .. %.5g 1/cm\n", lo, hi);
        }
        const size_t nv = (size_t)R.nz * plane;
        const float s = (float)(255 / (hi - lo)), l = (float)lo;
        uint8_t *ub = u + (size_t)(z % CZ) * plane;
        for (size_t i = 0; i < nv; i++) {
            const float q = (v[i] - l) * s + 0.5f;
            ub[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
        }
        if (pz0 < 0) pz0 = z;
        pz1 = z + R.nz;
        obs_add(&sum, &st.o);
        if (pz1 % CZ == 0 || pz1 >= nz) {
            if ((rc = wstart(&wj, Z, list, u, bny, bnx, CZ, slab, &pz0, &pz1, &sum))) break;
            u = ubuf[ucur ^= 1];
        }
        done++;
        printf("vol: slab %ld (%d slices) in %.1f s (decode %.0f thread s); %.1f min so far\n", z, R.nz, st.seconds, st.decode_s, (now_s() - t0) / 60);
        fflush(stdout);
    }
    if (pf.on) pthread_join(pf.th, nullptr), rctx_fcache_free(pf.fc);
    rc |= wjoin(&wj, &sum);
    if (Z && pz0 >= 0) rc |= flush_slices(Z, list, u, bny, bnx, CZ, slab, &pz0, &pz1, &sum);
    if (Z) zarr_close(Z);
    rctx_fcache_free(fc);
    rctx_qwin_free(qw), rctx_qwin_free(qs);
    obs_report(&sum, "vol");
    free(v), free(ubuf[0]), free(ubuf[1]), fbp_free(&G), rctx_free(&X);
    return rc != 0;
}
RECON_CMD(vol, cmd_vol, "a volume as an 8-bit zarr, slab by slab on the device: vol --scroll DIR --calib FILE --out DIR.zarr [--z0 --nz --dx --slab --lo --hi --minutes]");

/* recon zdump: a box of a u8 zarr into a compressed u8 zarr (zf) of its own (for checks) */
static int cmd_zdump(int argc, char **argv)
{
    static const char *const known[] = {"zarr", "z", "y", "x", "nz", "ny", "nx", "out", nullptr};
    const opts o = {argc, argv, known};
    const char *p = opt_s(&o, "zarr", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--zarr DIR --z Z --y Y --x X --nz N --ny N --nx N --out BOX.zarr") || !p || !out) return 2;
    zarr *Z = zarr_open(p, nullptr, 0);
    if (!Z) return 1;
    const int64_t lo[3] = {opt_i(&o, "z", 0), opt_i(&o, "y", 0), opt_i(&o, "x", 0)}, n[3] = {opt_i(&o, "nz", 1), opt_i(&o, "ny", 1), opt_i(&o, "nx", 1)};
    uint8_t *b = xmalloc((size_t)(n[0] * n[1] * n[2]));
    int rc = zarr_read(Z, lo, n, b) || zf_write(out, "|u1", 3, n, nullptr, b, nullptr);
    zarr_close(Z), free(b);
    return rc;
}
RECON_CMD(zdump, cmd_zdump, "a box of a u8 zarr into a zarr of its own: zdump --zarr DIR --z --y --x --nz --ny --nx --out BOX.zarr");
