/* recon vol: a scroll's volume (or a range of its slices) as an 8-bit zarr, slab by slab on the device.

   The array holds slices Z0 .. Z0 + nz - 1 of the reconstruction frame (roi's Z); by default every slice that all angles reach.
   Values: the attenuation in 1/cm mapped linearly from [lo, hi] onto 0..255 (clipped). lo / hi are given, or taken from the first slab:
   the 0.05 and 99.95 percentiles of its voxels inside the scanned disc. Both are recorded in the array's attributes, with everything
   needed to map back. Slabs already written (listed in DIR/recon_slabs.txt) are skipped, so a run can stop after --minutes and a later
   run with the same options continues. */
#include "rctx.h"
#include "gpipe.h"
#include "wide.h"
#include "zarr.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include <sys/statvfs.h>
#include <dirent.h>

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

/* The u8 slices go to the array through a staging directory on disk, not through RAM: a zarr chunk is 128 slices deep, so a chunk
   block can only be written once its 128 slices exist, and holding them (twice, to write one block while the next fills) took
   2 x 10 GB of a 40 GB budget on full slices. Instead each slab is staged as it comes: its rows cut into bands of a chunk's height
   (128), each band zstd-1 compressed into a file of its own (DIR/s<z>_y<band>.zst); when the block is complete a second thread
   reads its slabs back band by band (one band of 128 x 128 x nx at a time) and writes the band's chunks, then deletes the files it
   read. RAM: two slab buffers and the bands in flight. Both threads run behind the device; the slab loop waits only for a free slab
   buffer. With --stage ram there are no files: two blocks are held, a band of a block in one piece, as its chunks are written from. */
enum { ST_BAND = 128 };
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t ts, tf;
    int ths, thf, stop, rc;
    char dir[1100];
    zarr *Z;
    const char *list;
    int ny, nx, slab, nband;
    int64_t oy, ox;   /* --frame: the box's place in the whole slice's array (rows, columns) */
    uint8_t *buf[2];
    int pin[2];
    long bz[2];
    int bn[2], full[2], cur;   /* full: posted, not staged yet; cur: the slot the slab loop fills next */
    long posted, staged;   /* slabs posted / staged, in order */
    long fq[64][3];   /* flush queue: block [z0, z1), slabs posted before it */
    int fh, ft;
    obs o;   /* the flush thread's write times (joined at the end) */
    double stage_s, stage_raw, stage_z;   /* the stage thread's: seconds, bytes in and out */
    uint8_t *ram[2];   /* --stage ram: the slices of the runs of slabs that are being filled and flushed, turn about (a run: what one entry of fq holds) */
    int depth, runs;   /* slices of a block; runs begun */
    long rz0, rz1;     /* the last run's slices so far */
    FILE *bin;         /* --bin4 FILE: the slices binned 4 x 4 x 4 on the way, as recon zbin does it afterwards */
    float *binned;
    void (*tally)(void *u, const uint8_t *b, int nz);   /* called with each slab, on the stage thread */
    void *tu;
    uint8_t *region;   /* --region FILE: a byte for each column of chunks (ny / 128 x nx / 128); where it is 0 the chunks stay absent (0). --bin4 has all */
} stager;
typedef struct { const uint8_t *b; float *f; size_t plane; int64_t by, bx, nx; } binjob;
static void bin_slice(void *u, int64_t k);
/* where band b of run k begins: its slices one after the other, each with the band's rows */
static uint8_t *st_ram(const stager *S, int k, int b) { return S->ram[k & 1] + (size_t)b * ST_BAND * S->nx * S->depth; }

static void st_name(const stager *S, long z, int b, char *p, size_t n) { snprintf(p, n, "%s/s%ld_y%d.zst", S->dir, z, b); }

typedef struct { stager *S; const uint8_t *u; long z; int nz, err; double zb; pthread_mutex_t mu; } st_cjob;
static void st_cband(void *a, int64_t b)
{
    st_cjob *J = a;
    const stager *S = J->S;
    const int y0 = (int)b * ST_BAND, yn = S->ny - y0 < ST_BAND ? S->ny - y0 : ST_BAND;
    const size_t row = (size_t)yn * S->nx, raw = row * J->nz, cap = ZSTD_compressBound(raw);
    if (S->ram[0]) {
        uint8_t *t = st_ram(S, S->runs - 1, (int)b) + (size_t)(J->z - S->rz0) * row;
        for (int k = 0; k < J->nz; k++) memcpy(t + k * row, J->u + ((size_t)k * S->ny + y0) * S->nx, row);
        return;
    }
    uint8_t *t = xmalloc(raw), *c = xmalloc(cap);
    for (int k = 0; k < J->nz; k++) memcpy(t + k * row, J->u + ((size_t)k * S->ny + y0) * S->nx, row);
    const size_t cn = ZSTD_compress(c, cap, t, raw, 1);
    char p[1200];
    st_name(S, J->z, (int)b, p, sizeof p);
    FILE *f = ZSTD_isError(cn) ? nullptr : fopen(p, "wb");
    const int ok = f && fwrite(c, 1, cn, f) == cn;
    if (f && fclose(f)) f = nullptr;
    pthread_mutex_lock(&J->mu);
    J->err |= !ok || !f, J->zb += ok ? (double)cn : 0;
    pthread_mutex_unlock(&J->mu);
    free(t), free(c);
}
static void *st_stage(void *a)
{
    stager *S = a;
    pthread_mutex_lock(&S->mu);
    for (int s = 0;; s ^= 1) {
        while (!S->full[s] && !S->stop) pthread_cond_wait(&S->cv, &S->mu);
        if (!S->full[s]) break;
        if (S->ram[0]) {   /* a new run, as the slab loop queues them: its place is free when the run before the last is written */
            if (!S->runs || S->bz[s] != S->rz1 || S->bz[s] / S->depth != S->rz0 / S->depth) {
                S->runs++, S->rz0 = S->bz[s];
                while (S->fh < S->runs - 2) pthread_cond_wait(&S->cv, &S->mu);
            }
            S->rz1 = S->bz[s] + S->bn[s];
        }
        pthread_mutex_unlock(&S->mu);
        const double t = now_s();
        st_cjob J = {.S = S, .u = S->buf[s], .z = S->bz[s], .nz = S->bn[s]};
        pthread_mutex_init(&J.mu, nullptr);
        par_for(S->nband, st_cband, &J);
        pthread_mutex_destroy(&J.mu);
        if (S->tally) S->tally(S->tu, S->buf[s], S->bn[s]);
        if (S->bin) {
            binjob B = {.b = S->buf[s], .f = S->binned, .plane = (size_t)S->ny * S->nx, .by = S->ny / 4, .bx = S->nx / 4, .nx = S->nx};
            const size_t n = (size_t)B.by * B.bx * (S->bn[s] / 4);
            par_for(S->bn[s] / 4, bin_slice, &B);
            J.err |= S->bz[s] % 4 || fseeko(S->bin, (off_t)(S->bz[s] / 4) * B.by * B.bx * 4, SEEK_SET) || fwrite(S->binned, 4, n, S->bin) != n;
        }
        pthread_mutex_lock(&S->mu);
        S->stage_s += now_s() - t, S->stage_raw += (double)S->bn[s] * S->ny * S->nx, S->stage_z += J.zb;
        if (J.err) S->rc = fprintf(stderr, "vol: cannot stage slab %ld in %s\n", S->bz[s], S->dir), 1;
        S->full[s] = 0, S->staged++;
        pthread_cond_broadcast(&S->cv);
    }
    pthread_mutex_unlock(&S->mu);
    return nullptr;
}

typedef struct { const stager *S; uint8_t *t; long z0; int nsl, b, err; } st_djob;
static void st_dslab(void *a, int64_t i)
{
    st_djob *J = a;
    const stager *S = J->S;
    const long z = J->z0 + i * S->slab;
    const int y0 = J->b * ST_BAND, yn = S->ny - y0 < ST_BAND ? S->ny - y0 : ST_BAND;
    const size_t row = (size_t)yn * S->nx;
    char p[1200];
    st_name(S, z, J->b, p, sizeof p);
    FILE *f = fopen(p, "rb");
    long cn = -1;
    if (f && !fseek(f, 0, SEEK_END)) cn = ftell(f), rewind(f);
    uint8_t *c = cn > 0 ? xmalloc((size_t)cn) : nullptr;
    const int ok = c && fread(c, 1, (size_t)cn, f) == (size_t)cn;
    if (f) fclose(f);
    const unsigned long long rn = ok ? ZSTD_getFrameContentSize(c, (size_t)cn) : 0;
    /* the slab's slices go to their place in the band's block: (z - z0) slices in, nz of them (the last slab may be short) */
    const int bad = !ok || rn == ZSTD_CONTENTSIZE_ERROR || rn == ZSTD_CONTENTSIZE_UNKNOWN || rn % row || ZSTD_isError(ZSTD_decompress(J->t + i * S->slab * row, (size_t)rn, c, (size_t)cn));
    if (bad) J->err = 1;
    free(c);
}
/* one band of block [z0, z1): its slabs' files read back (in turn) and the band's chunks written. Bands run in parallel (par_for):
   one thread writing blosc-zstd chunks did 59 MB/s (1756p, 384 slices: write 208 s, 130 s after the last slab); zarr_write takes
   disjoint chunk sets from threads at once, and a band (128 rows) is a row of whole chunks */
typedef struct { const stager *S; long z0, z1; int nsl, err; double ws, wb; pthread_mutex_t mu; } st_fjob;
static void st_fband(void *a, int64_t b)
{
    st_fjob *F = a;
    const stager *S = F->S;
    const int y0 = (int)b * ST_BAND, yn = S->ny - y0 < ST_BAND ? S->ny - y0 : ST_BAND;
    uint8_t *own = S->ram[0] ? nullptr : xmalloc((size_t)(F->z1 - F->z0) * ST_BAND * S->nx), *t = own ? own : st_ram(S, S->fh, (int)b);
    st_djob J = {.S = S, .t = t, .z0 = F->z0, .nsl = F->nsl, .b = (int)b};
    for (int i = 0; i < F->nsl && !J.err && own; i++) st_dslab(&J, i);
    int err = J.err;
    if (err) fprintf(stderr, "vol: cannot read back staged slices %ld .. %ld band %d from %s\n", F->z0, F->z1 - 1, (int)b, S->dir);
    double ws = 0, wb = 0;
    if (!err) {   /* the band's rows are slice-major in t ((z - z0) x yn x nx): the box [z0, z1) x [y0, y0 + yn) x [0, nx) */
        const int64_t lo[3] = {F->z0, S->oy + y0, S->ox}, n[3] = {F->z1 - F->z0, yn, S->nx};
        const double tw = now_s();
        for (int x = 0; S->region && x < S->nx / ST_BAND; x++)
            for (long k = 0; !S->region[b * (S->nx / ST_BAND) + x] && k < n[0] * yn; k++) memset(t + k * S->nx + x * ST_BAND, 0, ST_BAND);
        err = zarr_write(S->Z, lo, n, t) != 0;
        ws = now_s() - tw, wb = (double)n[0] * n[1] * n[2];
    }
    free(own);
    pthread_mutex_lock(&F->mu);
    F->err |= err, F->ws += ws, F->wb += wb;
    pthread_mutex_unlock(&F->mu);
}
/* block [z0, z1): every band read back from its slabs' files and written; then the files deleted and the slabs listed as done */
static int st_flush(stager *S, long z0, long z1, obs *o)
{
    st_fjob F = {.S = S, .z0 = z0, .z1 = z1, .nsl = (int)((z1 - z0 + S->slab - 1) / S->slab)};
    pthread_mutex_init(&F.mu, nullptr);
    const double t0 = now_s();
    par_for(S->nband, st_fband, &F);
    pthread_mutex_destroy(&F.mu);
    /* write_s: the flush's wall time (the bands' summed thread time would overstate it by the threads) */
    o->write_s += now_s() - t0, o->write_b += F.wb;
    if (F.err) return 1;
    for (int b = 0; b < S->nband && !S->ram[0]; b++)
        for (int i = 0; i < F.nsl; i++) {
            char p[1200];
            st_name(S, z0 + (long)i * S->slab, b, p, sizeof p);
            unlink(p);
        }
    FILE *f = fopen(S->list, "a");
    if (!f) return 1;
    for (long z = z0; z < z1; z += S->slab) fprintf(f, "%ld\n", z);
    return fclose(f) != 0;
}
static void *st_flushrun(void *a)
{
    stager *S = a;
    pthread_mutex_lock(&S->mu);
    for (;;) {
        while (S->fh == S->ft && !S->stop) pthread_cond_wait(&S->cv, &S->mu);
        if (S->fh == S->ft) break;
        const long z0 = S->fq[S->fh % 64][0], z1 = S->fq[S->fh % 64][1], need = S->fq[S->fh % 64][2];
        while (S->staged < need) pthread_cond_wait(&S->cv, &S->mu);   /* (the stage thread drains before it stops) */
        const int bad = S->rc;
        pthread_mutex_unlock(&S->mu);
        obs o = {0};
        const int rc = bad ? 1 : st_flush(S, z0, z1, &o);
        pthread_mutex_lock(&S->mu);
        S->o.write_s += o.write_s, S->o.write_b += o.write_b, S->rc |= rc, S->fh++;
        pthread_cond_broadcast(&S->cv);
    }
    pthread_mutex_unlock(&S->mu);
    return nullptr;
}
static int st_open(stager *S, const char *dir, const char *list, int ny, int nx, int slab, int depth)
{
    *S = (stager){.list = list, .ny = ny, .nx = nx, .slab = slab, .nband = (ny + ST_BAND - 1) / ST_BAND};
    snprintf(S->dir, sizeof S->dir, "%s", dir), S->depth = depth;
    for (int k = 0; k < 2 && !strcmp(dir, "ram"); k++) S->ram[k] = xmalloc((size_t)S->nband * ST_BAND * nx * depth);
    if (!S->ram[0] && mkdir(dir, 0755) && errno != EEXIST) return fprintf(stderr, "vol: cannot make the staging directory %s\n", dir), 1;
    pthread_mutex_init(&S->mu, nullptr), pthread_cond_init(&S->cv, nullptr);
    for (int s = 0; s < 2; s++)   /* pinned where there is a device: it writes the bytes here itself */
        if ((S->buf[s] = (uint8_t *)gpipe_host(((size_t)slab * ny * nx + 3) / 4))) S->pin[s] = 1;
        else S->buf[s] = xmalloc((size_t)slab * ny * nx);
    S->ths = !pthread_create(&S->ts, nullptr, st_stage, S);
    S->thf = S->ths && !pthread_create(&S->tf, nullptr, st_flushrun, S);
    return !S->thf;
}
/* the slab buffer to fill next (waits while the stage thread still reads it) */
static uint8_t *st_slot(stager *S)
{
    pthread_mutex_lock(&S->mu);
    while (S->full[S->cur]) pthread_cond_wait(&S->cv, &S->mu);
    uint8_t *u = S->buf[S->cur];
    pthread_mutex_unlock(&S->mu);
    return u;
}
/* the filled slot holds slices [z, z + nz): staged in the background */
static int st_post(stager *S, long z, int nz)
{
    pthread_mutex_lock(&S->mu);
    S->bz[S->cur] = z, S->bn[S->cur] = nz, S->full[S->cur] = 1, S->posted++, S->cur ^= 1;
    pthread_cond_broadcast(&S->cv);
    const int rc = S->rc;
    pthread_mutex_unlock(&S->mu);
    return rc;
}
/* block [z0, z1) (all its slabs posted) to the array in the background */
static int st_block(stager *S, long *z0, long *z1)
{
    pthread_mutex_lock(&S->mu);
    while (S->ft - S->fh == 64) pthread_cond_wait(&S->cv, &S->mu);
    S->fq[S->ft % 64][0] = *z0, S->fq[S->ft % 64][1] = *z1, S->fq[S->ft % 64][2] = S->posted, S->ft++;
    pthread_cond_broadcast(&S->cv);
    const int rc = S->rc;
    pthread_mutex_unlock(&S->mu);
    *z0 = *z1 = -1;
    return rc;
}
/* drain both threads, then remove the (empty) staging directory */
static int st_close(stager *S, obs *sum)
{
    pthread_mutex_lock(&S->mu);
    S->stop = 1;
    pthread_cond_broadcast(&S->cv);
    pthread_mutex_unlock(&S->mu);
    if (S->ths) pthread_join(S->ts, nullptr);
    if (S->thf) pthread_join(S->tf, nullptr);
    if (S->bin && fclose(S->bin)) S->rc = 1;
    free(S->region);
    free(S->binned);
    sum->write_s += S->o.write_s, sum->write_b += S->o.write_b;
    if (S->stage_raw > 0 && S->ram[0]) printf("vol: %.2f GB of slices held in RAM until their block was whole\n", S->stage_raw / 1e9);
    else if (S->stage_raw > 0)
        printf("vol: staged %.2f GB of slices as %.2f GB (zstd-1, %.1fx) in %.1f s of the stage thread (%.0f MB/s)\n", S->stage_raw / 1e9, S->stage_z / 1e9,
               S->stage_raw / (S->stage_z > 0 ? S->stage_z : 1), S->stage_s, S->stage_raw / (S->stage_s > 0 ? S->stage_s : 1) / 1e6);
    if (!strncmp(S->dir, "/dev/shm/", 9)) {   /* in RAM: its slab files go whatever the outcome (a failed run's would hold the memory) */
        DIR *d = opendir(S->dir);
        for (struct dirent *e; d && (e = readdir(d));) {
            long z;
            int b, k = 0;
            if (sscanf(e->d_name, "s%ld_y%d.zst%n", &z, &b, &k) == 2 && k && !e->d_name[k]) {
                char p[1400];
                snprintf(p, sizeof p, "%s/%s", S->dir, e->d_name);
                unlink(p);
            }
        }
        if (d) closedir(d);
        rmdir(S->dir);
    } else if (!S->rc && !S->ram[0]) rmdir(S->dir);   /* only when empty: files of a failed run stay for a look */
    for (int s = 0; s < 2; s++)
        if (S->pin[s]) gpipe_host_free((float *)S->buf[s]);
        else free(S->buf[s]);
    free(S->ram[0]), free(S->ram[1]);
    pthread_mutex_destroy(&S->mu), pthread_cond_destroy(&S->cv);
    return S->rc;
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
    fcache *prev;   /* this window's frames: the rows the next one shares are copied (freed when the fill is done) */
    obs o;
    double sec;
} pfjob;
static void *pfrun(void *p)
{
    pfjob *f = p;
    const double t = now_s();
    f->o = (obs){0};
    f->fc = rctx_fcache_reuse(f->X, f->G, &f->W, &f->o, f->prev);
    rctx_fcache_free(f->prev), f->prev = nullptr;
    f->sec = now_s() - t;
    return nullptr;
}
/* the next window's first pass (phase retrieval + filter into its filtered rows) on its own thread while this window's slabs run:
   the device queues both, so it backprojects while the host decodes (vol --overlap) */
typedef struct {
    pthread_t th;
    int on, rc;
    const rctx *X;
    const fbp_geo *G;
    fbp_roi W;
    rbox_opt bo;
    rbox_stat s;
    double sec, b;
} fpjob;
static void *fprun(void *p)
{
    fpjob *f = p;
    const double t = now_s();
    f->rc = rctx_box(f->X, f->G, &f->W, &f->bo, nullptr, &f->s);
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

/* The run report's image diagnostics, from the u8 output (the split-half S/N and the comparison with the published volume, the
   headline quality numbers, need two halves or another volume: tools/qual). Per run: the u8 range's use (clipped at 0 and 255, the
   0.1-99.9 % levels, entropy); air and papyrus split by Otsu's threshold on each slab's histogram: their means, air's sd, contrast and
   CNR; rings: on each slab's middle slice, the mean of its air pixels per 1-px ring about the axis, less that profile's 15-px running
   mean, rms over rings (u8 levels; papyrus excluded, so the scroll's own wraps do not count as rings). */
typedef struct {
    uint64_t h[256];
    double air_n, air_s, air_s2, pap_n, pap_s, ring2, ringw;
    int nslab;
} vq;
/* the tallies' loops over threads (one thread took 1.2 s of a slab of 16 slices of 6784 x 6912, more than the device): a slice's
   histogram, and the air pixels' sums per ring in a band of rows. Sums of whole numbers: the same whatever the split */
enum { VQ_BAND = 32 };
typedef struct { const uint8_t *u; int ny, nx, nr, thr; double cx, cy, rad; uint64_t (*h)[256]; double *sr, *cr; } vqjob;
static void vq_hist(void *a, int64_t k)
{
    const vqjob *J = a;
    const size_t n = (size_t)J->ny * J->nx;
    const uint8_t *u = J->u + (size_t)k * n;
    u8_count(J->h[k], u, n);
}
static void vq_rings(void *a, int64_t b)
{
    const vqjob *J = a;
    double *sr = J->sr + b * J->nr, *cr = J->cr + b * J->nr;
    for (int iy = (int)(b * J->ny / VQ_BAND); iy < (int)((b + 1) * J->ny / VQ_BAND); iy++)
        for (int ix = 0; ix < J->nx; ix++) {
            const uint8_t v = J->u[(size_t)iy * J->nx + ix];
            if (v == 0 || v > J->thr) continue;
            const double rr = hypot(ix - J->cx, iy - J->cy);
            if (rr >= J->rad) continue;
            sr[(int)rr] += v, cr[(int)rr] += 1;
        }
}
static void vq_slab(vq *q, const uint8_t *u, int nz, int ny, int nx, double cx, double cy, double rad)
{
    uint64_t h[256] = {0};
    uint64_t (*hs)[256] = calloc((size_t)nz, sizeof *hs);
    vqjob J = {.u = u, .ny = ny, .nx = nx, .cx = cx, .cy = cy, .rad = rad, .h = hs};
    par_for(nz, vq_hist, &J);
    for (int z = 0; z < nz; z++)
        for (int k = 0; k < 256; k++) h[k] += hs[z][k];
    free(hs);
    for (int k = 0; k < 256; k++) q->h[k] += h[k];
    /* Otsu on levels 1..254 (clipped voxels left out) */
    double n = 0, m = 0;
    for (int k = 1; k < 255; k++) n += (double)h[k], m += (double)k * h[k];
    if (n < 1) return;
    double n0 = 0, m0 = 0, best = -1;
    int thr = 128;
    for (int k = 1; k < 254; k++) {
        n0 += (double)h[k], m0 += (double)k * h[k];
        const double n1 = n - n0;
        if (n0 < 1 || n1 < 1) continue;
        const double d = m0 / n0 - (m - m0) / n1, b = n0 * n1 * d * d;
        if (b > best) best = b, thr = k;
    }
    for (int k = 1; k < 255; k++)
        if (k <= thr) q->air_n += (double)h[k], q->air_s += (double)k * h[k], q->air_s2 += (double)k * k * h[k];
        else q->pap_n += (double)h[k], q->pap_s += (double)k * h[k];
    /* rings on the middle slice: air pixels' mean per radius about the axis, less its running mean */
    const int nr = (int)rad + 2;
    double *sr = calloc((size_t)nr * VQ_BAND, sizeof(double)), *cr = calloc((size_t)nr * VQ_BAND, sizeof(double));
    J.u = u + (size_t)(nz / 2) * ny * nx, J.nr = nr, J.thr = thr, J.sr = sr, J.cr = cr;
    par_for(VQ_BAND, vq_rings, &J);
    for (int i = 1; i < VQ_BAND; i++)
        for (int k = 0; k < nr; k++) sr[k] += sr[(size_t)i * nr + k], cr[k] += cr[(size_t)i * nr + k];
    enum { HW = 7, MINC = 64 };
    for (int k = HW; k + HW < nr; k++) {
        if (cr[k] < MINC) continue;
        double s = 0, c = 0;
        for (int j = k - HW; j <= k + HW; j++)
            if (cr[j] >= MINC) s += sr[j] / cr[j], c += 1;
        const double d = sr[k] / cr[k] - s / c;
        q->ring2 += d * d, q->ringw += 1;
    }
    free(sr), free(cr);
    q->nslab++;
}
static void vq_report(const vq *q, double lo, double hi)
{
    double n = 0, e = 0;
    for (int k = 0; k < 256; k++) n += (double)q->h[k];
    if (n < 1) return;
    int p0 = 0, p1 = 255;
    double c = 0;
    for (int k = 0; k < 256; k++) {
        const double pk = q->h[k] / n;
        if (pk > 0) e -= pk * log2(pk);
        if (c < 0.001 * n && c + (double)q->h[k] >= 0.001 * n) p0 = k;
        if (c < 0.999 * n && c + (double)q->h[k] >= 0.999 * n) p1 = k;
        c += (double)q->h[k];
    }
    printf("vol: quality: u8 window %.5g .. %.5g 1/cm: %.3f %% of voxels clipped at 0, %.3f %% at 255; 0.1-99.9 %% at levels %d .. %d; entropy %.2f bits\n",
           lo, hi, 100 * q->h[0] / n, 100 * q->h[255] / n, p0, p1, e);
    if (q->air_n > 0 && q->pap_n > 0) {
        const double am = q->air_s / q->air_n, sd = sqrt(fmax(q->air_s2 / q->air_n - am * am, 0)), pm = q->pap_s / q->pap_n;
        printf("vol: quality: air (Otsu per slab) mean %.1f sd %.2f, papyrus mean %.1f: contrast %.1f levels, CNR %.1f (%.1f %% air)\n", am, sd, pm, pm - am,
               (pm - am) / fmax(sd, 1e-9), 100 * q->air_n / (q->air_n + q->pap_n));
    }
    if (q->ringw > 0) printf("vol: quality: rings (air about the axis, middle slice of %d slabs): rms %.3f levels\n", q->nslab, sqrt(q->ring2 / q->ringw));
}

typedef struct { const float *v; uint8_t *u; size_t n; float s, l; } u8job;
static void u8slice(void *a, int64_t k)
{
    const u8job *U = a;
    f32_u8(U->u + (size_t)k * U->n, U->v + (size_t)k * U->n, U->n, U->l, U->s);
}
typedef struct { vq *q; int ny, nx; double cx, cy, rad, *t; } tallyjob;
static void tally(void *a, const uint8_t *b, int nz)
{
    const tallyjob *T = a;
    const double t = now_s();
    vq_slab(T->q, b, nz, T->ny, T->nx, T->cx, T->cy, T->rad), *T->t += now_s() - t;
}
/* --flipy 1: each slice's rows reversed, in place */
typedef struct { float *v; int ny, nx; } flipjob;
static void flip_slice(void *a, int64_t z)
{
    const flipjob *J = a;
    float *p = J->v + (size_t)z * J->ny * J->nx, *t = xmalloc(sizeof(float) * J->nx);
    for (int i = 0, k = J->ny - 1; i < k; i++, k--) {
        float *q = p + (size_t)i * J->nx, *w = p + (size_t)k * J->nx;
        memcpy(t, q, sizeof(float) * J->nx), memcpy(q, w, sizeof(float) * J->nx), memcpy(w, t, sizeof(float) * J->nx);
    }
    free(t);
}

static int cmd_vol(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z0", "nz", "dx", "delta-beta", "usigma", "ucoef", "axis", "slab", "lo", "hi",
                                        "minutes", "batch", "bp", "x0", "y0", "nx", "ny", "blosc", "theta", "norm", "gpm", "mtf", "destripe", "flat-w", "fine", "rows-per-mm", "row-time", "window", "vinterp", "bin4", "region", "sld", "super", "prefetch", "stage", "overlap", "frame",
                                        "prefer", "flipy", "split", "part", "hbp-err", "hbp-os", "tilt", "rot", "turn", "interp", "air0", "air1", "taper", "theta-wiener", "theta-noise", "f32", "codec", "q", nullptr};
    const opts o = {argc, argv, known};
    const char *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --out DIR.zarr [--z0 Z --nz N] [--dx 1] [--slab 16] [--lo L --hi H (1/cm)] [--minutes M] [--cache DIR] "
                      "[--bp 2] [--window GB (half the available RAM; 0 off)] [--super 1|0] [--overlap 1|0] [--flipy 1 (the published orientation)] [--prefetch 1|0] [--stage DIR (OUT.stage) or ram] [--region FILE (a byte for each column of chunks, 0: not written)] [--bin4 FILE.f32 (as recon zbin)] "
                      "[--split 2 --part 0|1 (a split half)] [--f32 FILE (the attenuation too, raw f32 z-major: evaluation)] [--codec volcomp|blosc --q 1]") ||
        !out)
        return 2;
    const double tp = now_s();
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    const double t_open = now_s() - tp;
    const double dx = opt_f(&o, "dx", 1);
    fbp_geo G;
    if (rctx_geo(&X, dx, &G)) return fprintf(stderr, "vol: bad geometry\n"), 1;
    double zlo, zhi;
    if (rctx_complete(&X, &G, &zlo, &zhi)) return fprintf(stderr, "vol: no slice is reached by every angle\n"), 1;
    const double Z0 = opt_f(&o, "z0", zlo);
    const long nz = opt_i(&o, "nz", (long)(zhi - Z0) + 1);
    gpipe_pin_big(nz > 256);   /* a trial of a few slabs beside a whole volume: together they would ask for more page-locked memory than the driver maps */
    const int n = (int)(2 * X.axis / dx), slab = (int)opt_i(&o, "slab", 16);
    /* a box of the slices instead of the whole slice: --x0 --y0 --nx --ny (pixels from the axis, y up) */
    const int bnx = (int)opt_i(&o, "nx", n), bny = (int)opt_i(&o, "ny", n);
    printf("vol: complete slices Z %.0f .. %.0f (%.0f); writing Z %.0f .. %.0f as %ld x %d x %d, slabs of %d\n", zlo, zhi, zhi - zlo + 1, Z0, Z0 + nz - 1,
           nz, n, n, slab);
    fbp_roi R0 = {.dx = dx, .nx = bnx, .ny = bny, .x0 = opt_f(&o, "x0", -(n - 1) * dx / 2), .y0 = opt_f(&o, "y0", -(n - 1) * dx / 2)};
    /* --flipy 1: rows run down (row i at y = -(y0 + i dx)), the published volumes' orientation: slices, rows and columns are then a
       right-handed frame seen from the scroll's true side; without it (y up, Z down) the volume is its mirror image. --y0 and --frame are
       in the written frame either way; the box is reconstructed at its place in recon's own frame and its rows reversed */
    const int flipy = (int)opt_i(&o, "flipy", 0);
    const double wy0 = R0.y0;
    if (flipy) R0.y0 = -(wy0 + (bny - 1) * dx);
    /* --frame 1: the box written in place in an array of the whole slices (n x n; the rest absent, reads 0), for a box around a mask
       (speed item 3: 1756p slab 1, the case mask's rows: 475 -> 255 s). The box's corner must sit on the 128-voxel chunk grid, which
       also keeps the two-level backprojection's 64-pixel tiles where the whole slice has them: the box's voxels are the whole run's,
       bit for bit (a box off that grid differed by rms 0.66 levels, max 13) */
    const int frame = (int)opt_i(&o, "frame", 0);
    const double fo = -(n - 1) * dx / 2, foy = (wy0 - fo) / dx, fox = (R0.x0 - fo) / dx;
    const int64_t oy = frame ? (int64_t)llround(foy) : 0, ox = frame ? (int64_t)llround(fox) : 0;
    if (frame && (fabs(foy - (double)oy) > 1e-6 || fabs(fox - (double)ox) > 1e-6 || oy % 128 || ox % 128 || oy < 0 || ox < 0 || oy + bny > n || ox + bnx > n))
        return fprintf(stderr, "vol: --frame needs the box inside the slice, its corner (%.2f, %.2f) on the 128-voxel grid\n", foy, fox), 1;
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
       per slab (decompress, merge, recompress: 19 MB/s on full slices). The block's slices wait in the staging directory (stager) */
    const int CZ = 128 % slab == 0 ? 128 : slab;
    const size_t plane = (size_t)bny * bnx;
    char sdir[1100];
    snprintf(sdir, sizeof sdir, "%s", opt_s(&o, "stage", ""));
    /* default: RAM (/dev/shm, when it has 16 GB free), else beside the output. The staged slices are written once and read once; on a
       write-saturated /data the stage thread fell to 40 MB/s and the slab loop waited 244 s of a 332 s run for a free slab buffer
       (1756p, 384 slices; in RAM: 0 s, 124 s wall). At most two blocks' compressed slabs live there (~2.5 GB each on full slices) */
    struct statvfs fs;
    if (!*sdir) {
        if (!statvfs("/dev/shm", &fs) && (double)fs.f_bavail * fs.f_frsize > 16e9) snprintf(sdir, sizeof sdir, "/dev/shm/recon-stage.%d", (int)getpid());
        else snprintf(sdir, sizeof sdir, "%s.stage", out);
    }
    stager S;
    if (st_open(&S, sdir, list, bny, bnx, slab, CZ)) return 1;
    if (opt_s(&o, "bin4", nullptr)) {
        if (Z || slab % 4) return fprintf(stderr, "vol: --bin4 wants a whole volume (none begun before) and slabs of a multiple of 4 slices\n"), 1;
        if (!(S.bin = fopen(opt_s(&o, "bin4", nullptr), "wb"))) return fprintf(stderr, "vol: cannot write %s\n", opt_s(&o, "bin4", nullptr)), 1;
        S.binned = xmalloc(sizeof(float) * (size_t)(bny / 4) * (bnx / 4) * (slab / 4));
    }
    if (opt_s(&o, "region", nullptr)) {
        const size_t rn = (size_t)(bny / ST_BAND) * (bnx / ST_BAND);
        S.region = xmalloc(rn + 1);
        FILE *f = fopen(opt_s(&o, "region", nullptr), "rb");
        const size_t got = f ? fread(S.region, 1, rn + 1, f) : 0;
        if (f) fclose(f);
        if (bny % ST_BAND || bnx % ST_BAND || got != rn) return fprintf(stderr, "vol: --region wants a box of whole chunks and a file of a byte for each column of them (%zu)\n", rn), 1;
    }
    S.oy = oy, S.ox = ox;
    S.Z = Z;
    /* the slab buffers touched now, so the memory left (recon_mem_avail) counts them before the window and the prefetch are sized */
    memset(S.buf[0], 0, (size_t)slab * plane), memset(S.buf[1], 0, (size_t)slab * plane);
    for (int k = 0; k < 2 && S.ram[0]; k++) memset(S.ram[k], 0, (size_t)S.nband * ST_BAND * bnx * CZ);
    long pz0 = -1, pz1 = -1;   /* slices posted to the stager, their block not queued yet */
    const double t0 = now_s(), lim = opt_f(&o, "minutes", 0) * 60;
    int rc = 0, done = 0;
    obs sum = {0};
    /* --window GB: decoded frames kept in RAM for the slabs of a window of slices (each container decoded once per window, not per
       slab); 0: decode per slab */
    double wgb = opt_f(&o, "window", -1);
    const int wdef = wgb < 0;
    if (wdef) wgb = recon_mem_avail(nullptr) * 0.5 / 1e9;   /* default: half the memory left now (the host's, or a cgroup limit's) */
    long wend = 0;
    fcache *fc = nullptr;
    /* --super 1 (default with a window): the window holds filtered rows, not decoded frames: one first pass phase retrieves and
       filters every frame the window's slices need, once, for all of them (the slab's band and margins once per window instead of
       once per slab); each slab then only accumulates its sinograms from those rows and backprojects. 0: the decoded-frame window */
    const int super = wgb > 0 && opt_i(&o, "super", 1) && bo.bp >= 1 && bo.bp <= 2 && X.fine < 1;
    qwin *qw = super ? rctx_qwin_new() : nullptr;
    /* --overlap 1: the next window's first pass runs on its own thread while this window's slabs run, into a second window (two
       live: by default each sized to 0.4 of the memory left, not half); the frames' prefetch is then off. Off by default: both passes
       queue on the default stream, so the first pass's calls wait behind the slabs' backprojection (128 full slices under 40 GB:
       172 s with it, its first passes 30-36 s instead of 17, 25 s of its threads blocked in the device's calls) */
    const int overlap = super && opt_i(&o, "overlap", 0);
    if (overlap && wdef) wgb *= 0.8;
    qwin *qn = overlap ? rctx_qwin_new() : nullptr;
    fpjob fp = {0};
    /* --prefetch 1 (default with --super): the next window's frames are decoded into RAM while this window's slabs run, when they
       fit in the RAM then available less 16 GB; its first pass then reads them instead of decoding */
    const int prefetch = super && !overlap && opt_i(&o, "prefetch", 1);
    pfjob pf = {0};
    fcache *held = nullptr;   /* the last window's decoded frames, until the next prefetch takes them */
    /* RECON_FC_REUSE=1: the rows the next window shares copied from this one's frames, not decoded again: 1756p slab 2's box, decode
       2350 -> 2020 thread s, FBP 219 -> 207 s, output identical, but +13 GB of RSS (both windows' frames live in the prefetch): off */
    const int reuse = getenv("RECON_FC_REUSE") && !strcmp(getenv("RECON_FC_REUSE"), "1");
    qwin *qs = prefetch ? rctx_qwin_new() : nullptr;
    const double t_first = now_s();
    /* --f32 FILE: the box's attenuation (1/cm) as raw f32, slice-major, beside the u8 array (evaluation: split halves, metrics) */
    FILE *f32 = opt_s(&o, "f32", nullptr) ? fopen(opt_s(&o, "f32", nullptr), "wb") : nullptr;
    if (opt_s(&o, "f32", nullptr) && !f32) return fprintf(stderr, "vol: cannot write %s\n", opt_s(&o, "f32", nullptr)), 1;
    vq Q = {0};
    double host_vq = 0;
    tallyjob TJ = {.q = &Q, .ny = bny, .nx = bnx, .cx = -R0.x0 / dx, .cy = -wy0 / dx, .rad = X.axis / dx, .t = &host_vq};
    S.tally = tally, S.tu = &TJ;
    double host_slot = 0, host_u8 = 0;   /* the slab loop's host work: waiting for a stager slot, the u8 window, tallies */
    for (long z = 0; z < nz && !rc; z += slab) {
        if (slab_done(list, z)) continue;
        if (lim > 0 && done && (now_s() - t0) * (done + 1) / done > lim) {
            printf("vol: stopping before slab %ld (time limit); run again to continue\n", z);
            break;
        }
        int fresh = 0;   /* a window starts at z */
        if (super && z >= wend && fp.on) {   /* this window's first pass ran in the background */
            const double tj = now_s();
            pthread_join(fp.th, nullptr);
            fp.on = 0;
            if (fp.rc) { rc = 1; break; }
            if (fp.W.Z0 == Z0 + z) {   /* (not when slabs listed as done moved the window) */
                qwin *t = qw;
                qw = qn, qn = t;
                obs_add(&sum, &fp.s.o);
                bo.qin = qw;
                wend = z + fp.W.nz, fresh = 1;
                printf("vol: filtered rows of slices Z %.0f .. %.0f (%d): %.1f GB, first pass %.1f s behind the slabs (waited %.1f s)\n", fp.W.Z0,
                       fp.W.Z0 + fp.W.nz - 1, fp.W.nz, fp.b / 1e9, fp.sec, now_s() - tj);
            }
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
            rctx_fcache_free(held), held = nullptr;
            if (reuse) held = pfc;   /* kept for the next window's prefetch (RECON_FC_REUSE=1) */
            else rctx_fcache_free(pfc);
            if (rc) break;
            obs_add(&sum, &s1.o);
            bo.qin = qw;
            printf("vol: filtered rows of slices Z %.0f .. %.0f (%ld): %.1f GB, first pass %.1f s (%.1f s in the box; sized in %.1f s)%s", W.Z0, W.Z0 + m - 1, m,
                   b / 1e9, now_s() - tf, s1.seconds, tsz, pfc ? "; frames prefetched" : "\n");
            if (pfc) printf(" (%.1f s, waited %.1f s)\n", pf.sec, tw);
            wend = z + m, fresh = 1;
        }
        if (fresh && overlap && wend < nz) {   /* the next window's first pass, now */
            fp = (fpjob){.X = &X, .G = &G, .W = R0, .bo = bo};
            fp.W.Z0 = Z0 + wend, fp.W.nz = (int)super_size(&X, &G, &R0, Z0, wend, nz, slab, wgb, qn);
            fp.b = rctx_qwin_plan(&X, &G, &fp.W, qn, 1);
            fp.bo.qout = qn, fp.bo.qin = nullptr, fp.bo.fc = nullptr;
            if (!pthread_create(&fp.th, nullptr, fprun, &fp)) fp.on = 1;
            else printf("vol: next window's first pass not started (no thread)\n");
        }
        if (fresh) {
            if (prefetch && wend < nz) {   /* the next window's frames, decoded while this one's slabs run */
                pf.X = &X, pf.G = &G, pf.W = R0;
                pf.W.Z0 = Z0 + wend, pf.W.nz = (int)super_size(&X, &G, &R0, Z0, wend, nz, slab, wgb, qs);   /* (qs: sizing only, not qw's live plan) */
                double cap;   /* a margin of 16 GB, or a tenth of a smaller cgroup limit (systemd-run -p MemoryMax) */
                const double av = recon_mem_avail(&cap), need = rctx_fcache_bytes(&X, &G, &pf.W), have = av - (cap * 0.1 < 16e9 ? cap * 0.1 : 16e9);
                pf.prev = held, held = nullptr;
                if (need <= have && !pthread_create(&pf.th, nullptr, pfrun, &pf)) pf.on = 1;
                else rctx_fcache_free(pf.prev), pf.prev = nullptr, printf("vol: next window's frames not prefetched (%.1f GB, %.1f GB of RAM free)\n", need / 1e9, have / 1e9);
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
        if (pz0 >= 0 && (z != pz1 || z / CZ != pz0 / CZ) && (rc = st_block(&S, &pz0, &pz1))) break;
        rbox_stat st;
        const int dev8 = lo < hi && !f32 && !flipy && X.fine < 1;   /* the bytes made on the device */
        if (!Z) printf("vol: the bytes are made %s\n", dev8 ? "on the device" : "by the host");
        const double t8 = now_s();
        if (dev8) bo.u8 = st_slot(&S), bo.u8l = (float)lo, bo.u8s = (float)(255 / (hi - lo)), host_slot += now_s() - t8;
        rc = rctx_box(&X, &G, &R, &bo, v, &st), bo.u8 = nullptr;
        if (rc) break;
        if (flipy) par_for(R.nz, flip_slice, &(flipjob){.v = v, .ny = bny, .nx = bnx});
        if (!Z) {   /* the first slab: the window, then the array */
            if (!(lo < hi)) window_of(v, R.nz, bny, bnx, -R0.x0 / dx, -wy0 / dx, X.axis / dx, 0.0005, 0.9995, &lo, &hi);
            char a[1400];
            snprintf(a, sizeof a,
                     "{\"recon\": {\"Z0\": %.17g, \"dx\": %.17g, \"x0\": %.17g, \"y0\": %.17g, \"y_up\": %s, \"handedness\": \"%s\", \"lo_per_cm\": %.9g, \"hi_per_cm\": %.9g, \"axis\": %.9g, \"rows_per_mm\": %.9g, "
                     "\"zref_mm\": %.9g, \"delta_beta\": %g, \"unsharp_sigma\": %g, \"unsharp_coef\": %g, \"bp\": %d, "
                     "\"note\": \"u8 = 255 (mu - lo) / (hi - lo), mu in 1/cm; slice i is Z = Z0 + i of recon's frame\"}}",
                     Z0, dx, frame ? fo : R0.x0, frame ? fo : wy0, flipy ? "false" : "true",
                     flipy ? "true: (x, y, z) right-handed as in the published volumes" : "mirrored: flip y for the published volumes' orientation", lo, hi, X.axis, X.rpm, X.zref, X.P.delta_beta, X.P.usigma, X.P.ucoef, bo.bp);
            const int64_t shape[3] = {nz, frame ? n : bny, frame ? n : bnx};
            const int chunk[3] = {128, 128, 128};
            /* the final volume: volcomp at q 1 (user, 2026-12-14; --codec blosc: blosc-zstd as before). Nothing new is written raw */
            if (!opt_i(&o, "blosc", 1)) { fprintf(stderr, "vol: --blosc 0 (raw chunks) is no longer written\n"), rc = 1; break; }
            const char *cdc = opt_s(&o, "codec", "volcomp");
            const int vc = !strcmp(cdc, "volcomp");
            if (!vc && strcmp(cdc, "blosc")) { fprintf(stderr, "vol: --codec volcomp or blosc\n"), rc = 1; break; }
            const float vq = (float)opt_f(&o, "q", 1);
            if (!(Z = zarr_create_c(out, 0, shape, chunk, vc ? ZARR_VOLCOMP : ZARR_BLOSC, vq, X.A.p[0].pix_um * dx, a))) { rc = 1; break; }
            printf("vol: writing %s\n", zarr_codec(Z));
            S.Z = Z;
            printf("vol: window %.5g .. %.5g 1/cm\n", lo, hi);
        }
        /* the host's share of a slab, between two of the device's: the u8 window where the device does not make the bytes (par_for over slices:
           one thread took ~0.4 s of a 16-slice slab); the quality tallies are the stage thread's */
        const double th = now_s();
        uint8_t *ub = st_slot(&S);
        const double tslot = now_s();
        u8job U = {.v = v, .u = ub, .n = plane, .s = (float)(255 / (hi - lo)), .l = (float)lo};
        if (!dev8) par_for(R.nz, u8slice, &U);
        host_slot += tslot - th, host_u8 += now_s() - tslot;
        if (f32 && (fseeko(f32, (off_t)z * plane * 4, SEEK_SET) || fwrite(v, sizeof(float), (size_t)R.nz * plane, f32) != (size_t)R.nz * plane)) {
            fprintf(stderr, "vol: cannot write the f32 box\n"), rc = 1;
            break;
        }
        if ((rc = st_post(&S, z, R.nz))) break;
        if (pz0 < 0) pz0 = z;
        pz1 = z + R.nz;
        obs_add(&sum, &st.o);
        if ((pz1 % CZ == 0 || pz1 >= nz) && (rc = st_block(&S, &pz0, &pz1))) break;
        done++;
        printf("vol: slab %ld (%d slices) in %.1f s (decode %.0f thread s); %.1f min so far\n", z, R.nz, st.seconds, st.decode_s, (now_s() - t0) / 60);
        fflush(stdout);
    }
    if (pf.on) pthread_join(pf.th, nullptr), rctx_fcache_free(pf.fc);
    if (fp.on) pthread_join(fp.th, nullptr);
    if (Z && pz0 >= 0) rc |= st_block(&S, &pz0, &pz1);
    const double tl = now_s();
    rc |= st_close(&S, &sum);
    printf("vol: opened in %.1f s, its loop began %.1f s in (start-up); after the last slab: %.1f s (the last block's write)\n", t_open, t_first - tp, now_s() - tl);
    if (Z) zarr_close(Z);
    rctx_fcache_free(fc);
    rctx_qwin_free(qw), rctx_qwin_free(qs), rctx_qwin_free(qn);
    printf("vol: host work between slabs: %.1f s waiting for a stager slot, %.1f s the u8 window; %.1f s quality tallies beside them\n", host_slot, host_u8, host_vq);
    obs_report(&sum, "vol");
    vq_report(&Q, lo, hi);
    if (f32 && fclose(f32)) rc = 1;
    free(v), fbp_free(&G), rctx_free(&X);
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

/* recon zf32: a whole u8 zarr (vol's output, any codec the reader knows) back to attenuation, raw f32 z-major, through the window in
   its attributes (mu = lo + u8 (hi - lo) / 255): for the harness (tools/qual) on a stored volume. Prints the codec */
static int cmd_zf32(int argc, char **argv)
{
    static const char *const known[] = {"zarr", "out", nullptr};
    const opts o = {argc, argv, known};
    const char *p = opt_s(&o, "zarr", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--zarr DIR --out FILE.f32") || !p || !out) return 2;
    zarr *Z = zarr_open(p, nullptr, 0);
    if (!Z) return 1;
    json *a = zarr_attrs(p);
    const double lo = json_num(json_path(a, "recon.lo_per_cm"), NAN), hi = json_num(json_path(a, "recon.hi_per_cm"), NAN);
    json_free(a);
    if (!(hi > lo)) return zarr_close(Z), fprintf(stderr, "zf32: no recon.lo_per_cm / hi_per_cm in %s\n", p), 1;
    const int64_t *sh = zarr_shape(Z), lo0[3] = {0, 0, 0};
    const size_t n = (size_t)(sh[0] * sh[1] * sh[2]);
    uint8_t *b = xmalloc(n);
    float *f = xmalloc(n * sizeof(float));
    int rc = zarr_read(Z, lo0, sh, b);
    for (size_t i = 0; !rc && i < n; i++) f[i] = (float)(lo + b[i] * (hi - lo) / 255);
    if (!rc) rc = write_all(out, f, n * sizeof(float));
    printf("zf32: %lld x %lld x %lld, %s, window %g .. %g 1/cm -> %s\n", (long long)sh[0], (long long)sh[1], (long long)sh[2], zarr_codec(Z), lo, hi, out);
    zarr_close(Z), free(b), free(f);
    return rc != 0;
}
RECON_CMD(zf32, cmd_zf32, "a u8 zarr back to attenuation, raw f32 (the window from its attributes): zf32 --zarr DIR --out FILE.f32");

/* recon zmask: a u8 zarr through a keep mask into a new zarr (volcomp q 1 by default): the mask is vc_tomography's convention, a (z,y,x)
   uint8 .npy at 1/4 resolution, nonzero = keep, each mask voxel deciding its 4x4x4 voxels; voxels it drops become 0 (absent chunks when
   all of a chunk is). --mz Z: the volume slice (recon's frame, the input's recon.Z0 + i) of the mask's first plane; --my / --mx: the
   input's y / x at the mask's first row / column (default 0). Attributes are copied, with a "mask" note. */
static uint8_t *npy_u8(const char *path, int64_t sh[3])
{
    size_t n;
    uint8_t *b = read_all(path, &n);
    if (!b || n < 12 || memcmp(b, "\x93NUMPY", 6)) return free(b), fprintf(stderr, "zmask: %s is not .npy\n", path), nullptr;
    const size_t hl = b[6] == 1 ? (size_t)(b[8] | b[9] << 8) : (size_t)(b[8] | b[9] << 8 | b[10] << 16 | (size_t)b[11] << 24), ho = b[6] == 1 ? 10 : 12;
    char h[4096];
    snprintf(h, sizeof h, "%.*s", (int)(hl < 4095 ? hl : 4095), (const char *)b + ho);
    long long a = 0, c = 0, d = 0;
    const char *s = strstr(h, "'shape': (");
    if (!strstr(h, "'|u1'") && !strstr(h, "'|b1'")) return free(b), fprintf(stderr, "zmask: %s: not uint8 / bool\n", path), nullptr;
    if (strstr(h, "'fortran_order': True") || !s || sscanf(s + 10, "%lld, %lld, %lld", &a, &c, &d) != 3)
        return free(b), fprintf(stderr, "zmask: %s: need a C-order 3-D array\n", path), nullptr;
    sh[0] = a, sh[1] = c, sh[2] = d;
    if (ho + hl + (size_t)(a * c * d) > n) return free(b), fprintf(stderr, "zmask: %s is short\n", path), nullptr;
    uint8_t *m = xmalloc((size_t)(a * c * d));
    memcpy(m, b + ho + hl, (size_t)(a * c * d));
    free(b);
    return m;
}
static int cmd_zmask(int argc, char **argv)
{
    static const char *const known[] = {"zarr", "mask", "mz", "my", "mx", "out", "codec", "q", "z0", "nz", "wrap", nullptr};
    const opts o = {argc, argv, known};
    const char *p = opt_s(&o, "zarr", nullptr), *mp = opt_s(&o, "mask", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--zarr IN --mask M.npy --mz Z [--my Y --mx X] --out OUT.zarr [--z0 I --nz N (input slices)] [--wrap W.bits] [--codec volcomp|blosc --q 1]") || !p || !mp || !out) return 2;
    int64_t ms[3];
    uint8_t *M = npy_u8(mp, ms);
    if (!M) return 1;
    zarr *Z = zarr_open(p, nullptr, 0);
    if (!Z) return free(M), 1;
    json *a = zarr_attrs(p);
    const double Z0 = json_num(json_path(a, "recon.Z0"), NAN);
    if (!(Z0 == Z0)) return fprintf(stderr, "zmask: no recon.Z0 in %s\n", p), 1;
    const int64_t *sh = zarr_shape(Z);
    const int64_t i0 = opt_i(&o, "z0", 0), ni = opt_i(&o, "nz", sh[0] - i0);
    const double mz = opt_f(&o, "mz", NAN);
    const long my = opt_i(&o, "my", 0), mx = opt_i(&o, "mx", 0);
    if (!(mz == mz) || i0 < 0 || ni < 1 || i0 + ni > sh[0]) return fprintf(stderr, "zmask: --mz, or --z0 / --nz outside the input\n"), 1;
    /* the attributes: the input's, its recon.Z0 moved to the first written slice, and a mask note */
    json_free(a);
    char ap[1200];
    snprintf(ap, sizeof ap, "%s/.zattrs", p);
    size_t an;
    char *at = (char *)read_all(ap, &an);
    if (!at) return fprintf(stderr, "zmask: cannot read %s\n", ap), 1;
    at = realloc(at, an + 1), at[an] = 0;
    char attrs[1 << 16];
    {
        char *r = strstr(at, "\"Z0\"");
        int k = 0;
        if (r) {
            char *v = strchr(r, ':') + 1, *e = v + strspn(v, " -+.0123456789eE");
            k = snprintf(attrs, sizeof attrs, "%.*s %.6f%s", (int)(v - at), at, Z0 + i0, e);
        } else k = snprintf(attrs, sizeof attrs, "%s", at);
        char *last = strrchr(attrs, '}');
        if (last && k > 0) snprintf(last, sizeof attrs - (size_t)(last - attrs), ", \"mask\": {\"npy\": \"%s\", \"mz\": %.6f, \"my\": %ld, \"mx\": %ld, \"scale\": 4}}", mp, mz, my, mx);
    }
    free(at);
    const char *cdc = opt_s(&o, "codec", "volcomp");
    const int vc = !strcmp(cdc, "volcomp");
    const int64_t osh[3] = {ni, sh[1], sh[2]};
    const int chunk[3] = {128, 128, 128};
    zarr *W = zarr_create_c(out, 0, osh, chunk, vc ? ZARR_VOLCOMP : ZARR_BLOSC, (float)opt_f(&o, "q", 1), zarr_voxel_um(Z), attrs);
    if (!W) return 1;
    const size_t plane = (size_t)(sh[1] * sh[2]);
    uint8_t *b = xmalloc(plane * 128);
    double kept = 0, tot = 0, wcut = 0;
    /* --wrap: a full-resolution label of the written slices (numpy packbits of a bool (nz, ny, nx), big-endian bits): set = zero */
    FILE *wf = opt_s(&o, "wrap", nullptr) ? fopen(opt_s(&o, "wrap", nullptr), "rb") : nullptr;
    if (opt_s(&o, "wrap", nullptr) && !wf) return fprintf(stderr, "zmask: cannot read %s\n", opt_s(&o, "wrap", nullptr)), 1;
    uint8_t *wb = wf ? xmalloc((plane * 128 + 7) / 8 + 1) : nullptr;
    int rc = 0;
    for (int64_t z = 0; !rc && z < ni; z += 128) {
        const int64_t nz = ni - z < 128 ? ni - z : 128, lo[3] = {i0 + z, 0, 0}, n[3] = {nz, sh[1], sh[2]};
        if ((rc = zarr_read(Z, lo, n, b))) break;
        for (int64_t k = 0; k < nz; k++) {
            const long mzi = (long)floor((Z0 + i0 + z + k - mz) / 4);
            const uint8_t *mrow = mzi >= 0 && mzi < ms[0] ? M + (size_t)mzi * ms[1] * ms[2] : nullptr;
            uint8_t *s = b + (size_t)k * plane;
            for (int64_t y = 0; y < sh[1]; y++) {
                const long yy = (long)((y - my) >> 2);
                for (int64_t x = 0; x < sh[2]; x++) {
                    const long xx = (long)((x - mx) >> 2);
                    const int keep = mrow && y >= my && x >= mx && yy < ms[1] && xx < ms[2] && mrow[(size_t)yy * ms[2] + xx];
                    if (!keep) s[y * sh[2] + x] = 0;
                    else kept++;
                }
            }
            tot += (double)plane;
        }
        if (wf) {   /* the wrap's bits of these nz slices */
            const size_t bit0 = (size_t)z * plane, nb = (size_t)nz * plane, by0 = bit0 / 8, nby = (bit0 + nb + 7) / 8 - by0;
            if (fseeko(wf, (off_t)by0, SEEK_SET) || fread(wb, 1, nby, wf) != nby) { fprintf(stderr, "zmask: the wrap label is short\n"), rc = 1; break; }
            for (size_t i = 0; i < nb; i++) {
                const size_t q = bit0 + i - by0 * 8;
                if (wb[q >> 3] >> (7 - (q & 7)) & 1) { if (b[i]) wcut++; b[i] = 0; }
            }
        }
        const int64_t wl[3] = {z, 0, 0};
        rc = zarr_write(W, wl, n, b);
    }
    printf("zmask: %lld slices, kept %.2f %% of the voxels (mask %lld x %lld x %lld at 1/4) -> %s (%s)\n", (long long)ni, 100 * kept / (tot > 0 ? tot : 1),
           (long long)ms[0], (long long)ms[1], (long long)ms[2], out, zarr_codec(W));
    if (wf) printf("zmask: the wrap label zeroed %.0f nonzero voxels (%.3f %% of the written)\n", wcut, 100 * wcut / (tot > 0 ? tot : 1)), fclose(wf), free(wb);
    zarr_close(W), zarr_close(Z), free(b), free(M);
    return rc != 0;
}
RECON_CMD(zmask, cmd_zmask, "a u8 zarr through a 1/4-resolution keep mask (.npy, vc_tomography's) into a new zarr, volcomp q 1: zmask --zarr IN --mask M.npy --mz Z --out OUT.zarr");

/* recon zbin: a u8 zarr's slices [z0, z0 + nz) binned 4x4x4 (mean) into raw f32 z-major (nz/4 x ny/4 x nx/4), u8 levels: the input of
   the 1/4-resolution papyrus mask (p1756/mask1756.py) without the full attenuation */
static void bin_slice(void *u, int64_t k)
{
    const binjob *J = u;
    float *f = J->f + k * J->by * J->bx;
    for (int64_t y = 0; y < J->by; y++) {
        const uint8_t *r[16];
        for (int i = 0; i < 16; i++) r[i] = J->b + (size_t)(4 * k + i / 4) * J->plane + (size_t)(4 * y + i % 4) * J->nx;
        u8_bin4(f + y * J->bx, r, (size_t)J->bx);
    }
}

static int cmd_zbin(int argc, char **argv)
{
    static const char *const known[] = {"zarr", "z0", "nz", "out", nullptr};
    const opts o = {argc, argv, known};
    const char *p = opt_s(&o, "zarr", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--zarr IN --out FILE.f32 [--z0 I --nz N (a multiple of 4)]") || !p || !out) return 2;
    zarr *Z = zarr_open(p, nullptr, 0);
    if (!Z) return 1;
    const int64_t *sh = zarr_shape(Z), z0 = opt_i(&o, "z0", 0), nz = opt_i(&o, "nz", sh[0] - z0);
    if (z0 < 0 || nz < 4 || z0 + nz > sh[0]) return zarr_close(Z), fprintf(stderr, "zbin: --z0 / --nz outside the input\n"), 1;
    const int64_t by = sh[1] / 4, bx = sh[2] / 4, bz = nz / 4;
    const size_t plane = (size_t)(sh[1] * sh[2]);
    uint8_t *b = xmalloc(plane * 128);
    float *f = xmalloc(sizeof(float) * (size_t)(by * bx) * 32);
    FILE *w = fopen(out, "wb");
    int rc = !w;
    for (int64_t k = 0; !rc && k < bz;) {   /* to the next chunk border, so that no chunk is decoded twice */
        const int64_t z = z0 + 4 * k, room = (128 - z % 128) / 4, left = bz - k, m = room < 1 ? 1 : room < left ? room : left, lo[3] = {z, 0, 0}, n[3] = {4 * m, sh[1], sh[2]};
        if ((rc = zarr_read(Z, lo, n, b))) break;
        binjob J = {.b = b, .f = f, .plane = plane, .by = by, .bx = bx, .nx = sh[2]};
        par_for(m, bin_slice, &J);
        rc = fwrite(f, sizeof(float), (size_t)(by * bx * m), w) != (size_t)(by * bx * m);
        k += m;
    }
    if (w) fclose(w);
    printf("zbin: %lld x %lld x %lld -> %s\n", (long long)bz, (long long)by, (long long)bx, out);
    zarr_close(Z), free(b), free(f);
    return rc != 0;
}
RECON_CMD(zbin, cmd_zbin, "a u8 zarr's slices binned 4x4x4 into raw f32 (the papyrus mask's input): zbin --zarr IN --out F.f32 [--z0 --nz]");

/* recon zraw: a u8 zarr's slices [z0, z0 + nz) as raw u8 z-major (for the CPU wrap label, p1756/wrapvol.py) */
static int cmd_zraw(int argc, char **argv)
{
    static const char *const known[] = {"zarr", "z0", "nz", "y0", "ny", "x0", "nx", "zstep", "out", nullptr};
    const opts o = {argc, argv, known};
    const char *p = opt_s(&o, "zarr", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--zarr IN --out FILE.u8 [--z0 I --nz N] [--y0 --ny --x0 --nx (a box)] [--zstep S (every S-th slice)]") || !p || !out) return 2;
    zarr *Z = zarr_open(p, nullptr, 0);
    if (!Z) return 1;
    const int64_t *sh = zarr_shape(Z), z0 = opt_i(&o, "z0", 0), nz = opt_i(&o, "nz", sh[0] - z0), y0 = opt_i(&o, "y0", 0),
                  ny = opt_i(&o, "ny", sh[1] - y0), x0 = opt_i(&o, "x0", 0), nx = opt_i(&o, "nx", sh[2] - x0), st = opt_i(&o, "zstep", 1);
    if (z0 < 0 || nz < 1 || z0 + nz > sh[0] || y0 < 0 || ny < 1 || y0 + ny > sh[1] || x0 < 0 || nx < 1 || x0 + nx > sh[2] || st < 1)
        return zarr_close(Z), fprintf(stderr, "zraw: the box is outside the input\n"), 1;
    const size_t plane = (size_t)(ny * nx);
    const int64_t B = st > 1 ? 1 : 128;   /* to the next chunk border each time: no chunk decoded twice */
    uint8_t *b = xmalloc(plane * (size_t)B);
    FILE *w = fopen(out, "wb");
    int rc = !w;
    int64_t nw = 0;
    for (int64_t z = 0, k; !rc && z < nz; z += k * st) {
        k = B - (B > 1 ? (z0 + z) % B : 0), k = nz - z < k ? nz - z : k;
        const int64_t lo[3] = {z0 + z, y0, x0}, n[3] = {k, ny, nx};
        rc = zarr_read(Z, lo, n, b) || fwrite(b, 1, plane * (size_t)k, w) != plane * (size_t)k;
        nw += k;
    }
    if (w) fclose(w);
    printf("zraw: %lld x %lld x %lld -> %s\n", (long long)nw, (long long)ny, (long long)nx, out);
    zarr_close(Z), free(b);
    return rc != 0;
}
RECON_CMD(zraw, cmd_zraw, "a u8 zarr's slices (or a box, every S-th slice) as raw u8 z-major: zraw --zarr IN --out F.u8 [--z0 --nz --y0 --ny --x0 --nx --zstep]");
