/* recon zjoin: the heights of a grid scan, each a u8 zarr of its own on one common grid, into one volume. A list file names them, a line each:
     ZARR FIRST [MASK.u8 [FROM TO]]
   FIRST: the slice of the whole that its slice 0 is; MASK: raw u8 at 1/4 resolution over the height's own box (nz/4 x ny/4 x nx/4, rounded up;
   nonzero = keep); FROM, TO: only slices FROM .. TO - 1 of the whole are taken of this height (two parts of a scan between which the scroll was tilted
   are blended over few slices). Where two heights have the slice, they are blended, each by its distance to its own end: no seam in level or in noise. What no
   mask of the slice keeps becomes 0, what is kept at least 1. --z0 / --n write a range of whole chunk layers, so that a height can go as soon as its
   layers are written. --turn 1: the whole turned half round about x: slice and row counted from the other end of each height (FIRST stays the slice
   of the whole that the height's first written one is); two flips, so left stays left. A voxel that is 0 in one height is not there (chunks outside
   its mask are deleted): the other height has it alone. --weak A:B: slices A .. B of each height, counted in its own
   file, count for next to nothing where another height has them (a spot on the detector: a ring there in every height). --half DIR: the whole at half
   the size too, means of 2 x 2 x 2 of the voxels before they are packed, volcomp lossless: a pyramid that starts there holds nothing of level 0's loss.
   Each layer is read back from the disk, past the page cache, and compared with what was joined. --check FILE: a line for each layer is added there,
   FIRST END RMS WORST FAR: levels over what is kept, the worst chunk's (as if it kept 16384 of its 2 M voxels at least: a few at the mask's
   edge are 20 off by the packing alone), and the voxels, kept or not, that are more than 64 levels off. (Packed with
   a loss, a dark voxel may well become 0 and one beyond the mask's edge a few levels.) --again 1: nothing is written, what stands is compared. */
#include "recon.h"
#include "ultra/zarr.h"
#include <pthread.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { JMAX = 64 };
typedef struct { char p[1024], mp[1024]; int64_t from, to; int64_t first, sh[3], ms[3]; zarr *z; uint8_t *mask, *b; double um; } jin;
typedef struct { jin *J; int n, turn; const int64_t *weak; int64_t z, nz, ny, nx, y0, y1, x0, x1; uint8_t *o; int64_t kept[128]; } jjob;   /* [y0, y1) x [x0, x1): what the heights' slices were read of, in their own frame */

static double jweight(const jin *J, int64_t z)   /* 0 outside, else the distance to the nearer end of what is taken of the height */
{
    const int64_t s = J->from > J->first ? J->from : J->first, e = J->to > 0 && J->to < J->first + J->sh[0] ? J->to : J->first + J->sh[0], a = z - s, b = e - 1 - z;
    return a < 0 || b < 0 ? 0 : (double)(a < b ? a : b) + 0.5;
}

static double jweak(const int64_t w[2], int64_t i)   /* own slices w[0] .. w[1] count for 1/100 where another height has them too, with a ramp of 24 slices */
{
    const int64_t d = i < w[0] ? w[0] - i : i > w[1] ? i - w[1] : 0;
    return w[1] < w[0] || d >= 24 ? 1 : 0.01 + 0.99 * (double)d / 24;
}

static void join_slice(void *u, int64_t k)
{
    jjob *Q = u;
    const int64_t z = Q->z + k, N = Q->ny * Q->nx, bx = Q->x1 - Q->x0, B = (Q->y1 - Q->y0) * bx;
    const uint8_t *s[JMAX], *m[JMAX];
    float w[JMAX];
    int n = 0, masked = 0;
    double t = 0;
    for (int j = 0; j < Q->n; j++) {
        const jin *J = &Q->J[j];
        double v = jweight(J, z);
        if (v <= 0) continue;
        const int64_t lo = Q->z > J->first ? Q->z : J->first, hi = Q->z + Q->nz < J->first + J->sh[0] ? Q->z + Q->nz : J->first + J->sh[0];   /* what of the layer this height has */
        const int64_t in = Q->turn ? J->sh[0] - 1 - (z - J->first) : z - J->first;   /* its own slice */
        v *= jweak(Q->weak, in);
        s[n] = J->b + (size_t)(Q->turn ? hi - 1 - z : z - lo) * B, m[n] = J->mask ? J->mask + (size_t)(in / 4) * J->ms[1] * J->ms[2] : nullptr;
        masked += m[n] != nullptr, w[n++] = (float)v, t += v;
    }
    uint8_t *o = Q->o + (size_t)k * N;
    Q->kept[k] = 0;
    memset(o, 0, (size_t)N);
    if (!n) return;
    for (int i = 0; i < n; i++) w[i] = (float)(w[i] / t);
    const int64_t mx = (Q->nx + 3) / 4;
    for (int64_t r = Q->y0; r < Q->y1; r++) {
        uint8_t *d = o + (Q->turn ? Q->ny - 1 - r : r) * Q->nx + Q->x0;
        const int64_t at = (r - Q->y0) * bx;
        for (int64_t x = 0, e; x < bx; x = e) {   /* a run of voxels that are all kept or all not */
            int keep = -1;
            for (e = x; e < bx; e += 4 - (e + Q->x0) % 4) {
                int h = !masked;
                for (int i = 0; i < n && !h; i++) h = m[i] && m[i][(r / 4) * mx + (e + Q->x0) / 4];
                if (keep < 0) keep = h;
                else if (h != keep) break;
            }
            if (e > bx) e = bx;
            if (!keep) continue;
            Q->kept[k] += e - x;
            if (n == 1) for (int64_t i = x; i < e; i++) d[i] = s[0][at + i] ? s[0][at + i] : 1;
            else for (int64_t i = x; i < e; i++) {
                float v = 0.5f, no = 0;
                for (int h = 0; h < n; h++) v += w[h] * s[h][at + i], no += s[h][at + i] ? 0 : w[h];
                if (no > 0 && no < 0.9999f) v = (v - 0.5f) / (1 - no) + 0.5f;
                d[i] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v);
            }
        }
    }
}
/* where any mask keeps something of slices [z, z + k): rows and columns, out to whole chunks; all of it without masks */
static void join_box(const jin *J, int n, int turn, int64_t z, int64_t k, int64_t ny, int64_t nx, int64_t b[4])
{
    int64_t y0 = ny, y1 = 0, x0 = nx, x1 = 0;
    for (int j = 0; j < n; j++) {
        const int64_t a = z > J[j].first ? z : J[j].first, e = z + k < J[j].first + J[j].sh[0] ? z + k : J[j].first + J[j].sh[0];
        if (e <= a) continue;
        if (!J[j].mask) { b[0] = b[2] = 0, b[1] = ny, b[3] = nx; return; }
        const int64_t i0 = (turn ? J[j].first + J[j].sh[0] - e : a - J[j].first) / 4, i1 = (turn ? J[j].first + J[j].sh[0] - 1 - a : e - 1 - J[j].first) / 4;
        for (int64_t i = i0; i <= i1; i++)
            for (int64_t y = 0; y < J[j].ms[1]; y++) {
                const uint8_t *m = J[j].mask + (size_t)(i * J[j].ms[1] + y) * J[j].ms[2];
                int64_t l = 0, h = J[j].ms[2];
                while (l < h && !m[l]) l++;
                if (l == h) continue;
                while (!m[h - 1]) h--;
                y0 = 4 * y < y0 ? 4 * y : y0, y1 = 4 * y + 4 > y1 ? 4 * y + 4 : y1, x0 = 4 * l < x0 ? 4 * l : x0, x1 = 4 * h > x1 ? 4 * h : x1;
            }
    }
    if (y1 <= y0) { b[0] = b[1] = b[2] = b[3] = 0; return; }
    b[0] = y0 / 128 * 128, b[2] = x0 / 128 * 128, b[1] = (y1 + 127) / 128 * 128, b[3] = (x1 + 127) / 128 * 128;
    if (b[1] > ny) b[1] = ny;
    if (b[3] > nx) b[3] = nx;
}

typedef struct { const uint8_t *a, *b; int64_t n; double e[256], m[256]; } ejob;
static void err_part(void *u, int64_t k)
{
    ejob *Q = u;
    uint64_t e = 0, m = 0;
    for (int64_t i = Q->n * k / 256; i < Q->n * (k + 1) / 256; i++) { const int d = Q->a[i] ? Q->a[i] - Q->b[i] : 0; e += (uint64_t)(d * d), m += Q->a[i] != 0; }
    Q->e[k] = (double)e, Q->m[k] = (double)m;
}
double u8_sqerr(const uint8_t *a, const uint8_t *b, int64_t n, double *count)
{
    ejob Q = {.a = a, .b = b, .n = n};
    double e = 0;
    par_for(256, err_part, &Q);
    for (int k = 0; k < 256; k++) e += Q.e[k], *count += Q.m[k];
    return e;
}

typedef struct { const uint8_t *o; uint8_t *h; int64_t nz, ny, nx; } hjob;
static void half_slice(void *u, int64_t k)   /* slice k of the half: rounded means, of fewer voxels at an odd end */
{
    const hjob *Q = u;
    const int64_t hy = (Q->ny + 1) / 2, hx = (Q->nx + 1) / 2, N = Q->ny * Q->nx, dz = 2 * k + 1 < Q->nz ? N : 0;
    for (int64_t y = 0; y < hy; y++) {
        const uint8_t *a = Q->o + 2 * k * N + 2 * y * Q->nx, *b = 2 * y + 1 < Q->ny ? a + Q->nx : a;   /* a voxel that is not there: the one beside it again, which leaves the mean as it is */
        uint8_t *d = Q->h + (k * hy + y) * hx;
        for (int64_t x = 0; x < Q->nx / 2; x++)
            d[x] = (uint8_t)((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + a[dz + 2 * x] + a[dz + 2 * x + 1] + b[dz + 2 * x] + b[dz + 2 * x + 1] + 4) / 8);
        if (Q->nx % 2) d[hx - 1] = (uint8_t)((a[Q->nx - 1] + b[Q->nx - 1] + a[dz + Q->nx - 1] + b[dz + Q->nx - 1] + 2) / 4);
    }
}

/* a layer that was written against what it was written from, chunk by chunk */
typedef struct { const char *out; const uint8_t *a, *b; int64_t z, nz, ny, nx, cx; double *e, *n, *far; _Atomic int bad; } cjob;
static void chunk_out(void *u, int64_t k)   /* its file goes to the disk and out of the page cache */
{
    cjob *Q = u;
    char p[1400];
    snprintf(p, sizeof p, "%s/%lld/%lld/%lld", Q->out, (long long)(Q->z / 128), (long long)(k / Q->cx), (long long)(k % Q->cx));
    const int fd = open(p, O_RDONLY);
    if (fd < 0) { if (errno != ENOENT) Q->bad = 1; return; }   /* (a chunk of nothing has no file) */
    if (fsync(fd)) Q->bad = 1;
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
}
/* chunk_out for all of a layer's chunks, 64 at a time whatever the cores: each only waits for the disk */
typedef struct { cjob *Q; int64_t n; _Atomic int64_t next; } wjob;
static void *out_main(void *a)
{
    wjob *w = a;
    for (int64_t k; (k = w->next++) < w->n;) chunk_out(w->Q, k);
    return nullptr;
}
static void chunks_out(cjob *Q, int64_t n)
{
    wjob w = {Q, n, 0};
    pthread_t th[63];
    int s = 0;
    while (s < 63 && s + 1 < n && !pthread_create(&th[s], nullptr, out_main, &w)) s++;
    out_main(&w);
    while (s) pthread_join(th[--s], nullptr);
}
static void chunk_err(void *u, int64_t k)
{
    cjob *Q = u;
    const int64_t y0 = k / Q->cx * 128, x0 = k % Q->cx * 128, y1 = y0 + 128 < Q->ny ? y0 + 128 : Q->ny, x1 = x0 + 128 < Q->nx ? x0 + 128 : Q->nx;
    uint64_t e = 0, n = 0, f = 0;
    for (int64_t z = 0; z < Q->nz; z++)
        for (int64_t y = y0; y < y1; y++) {
            const uint8_t *a = Q->a + (z * Q->ny + y) * Q->nx, *b = Q->b + (z * Q->ny + y) * Q->nx;
            for (int64_t x = x0; x < x1; x++) {
                const int d = a[x] - b[x], in = a[x] != 0;
                e += (uint64_t)(in * d * d), n += (uint64_t)in, f += d > 64 || d < -64;
            }
        }
    Q->e[k] = (double)e, Q->n[k] = (double)n, Q->far[k] = (double)f;
}

static int zjoin(jin *J, int n, const char *out, const char *check, int again, const char *half, int64_t nz, int64_t z0, int64_t cnt, float q, int turn, const int64_t weak[2], const char *attrs)
{
    int rc = 0;
    for (int j = 0; j < n && !rc; j++) {
        if (!(J[j].z = zarr_open(J[j].p, nullptr, 0))) { rc = 1; break; }
        memcpy(J[j].sh, zarr_shape(J[j].z), sizeof J[j].sh), J[j].um = zarr_voxel_um(J[j].z);
        if (J[j].sh[1] != J[0].sh[1] || J[j].sh[2] != J[0].sh[2]) { fprintf(stderr, "zjoin: %s: another box than %s\n", J[j].p, J[0].p), rc = 1; break; }
        for (int i = 0; i < 3; i++) J[j].ms[i] = (J[j].sh[i] + 3) / 4;
        if (J[j].mp[0]) {
            size_t k;
            J[j].mask = read_all(J[j].mp, &k);
            if (!J[j].mask || k != (size_t)(J[j].ms[0] * J[j].ms[1] * J[j].ms[2])) fprintf(stderr, "zjoin: %s: not %lld x %lld x %lld\n", J[j].mp, (long long)J[j].ms[0], (long long)J[j].ms[1], (long long)J[j].ms[2]), rc = 1;
        }
    }
    const int64_t ny = J[0].sh[1], nx = J[0].sh[2], N = ny * nx;
    zarr *W = rc ? nullptr : again ? zarr_open(out, nullptr, 0) : zarr_create_c(out, 0, (int64_t[]){nz, ny, nx}, (int[]){128, 128, 128}, ZARR_VOLCOMP, q, J[0].um, attrs);
    const int64_t hs[3] = {(nz + 1) / 2, (ny + 1) / 2, (nx + 1) / 2};
    zarr *H = rc || !half || again ? nullptr : zarr_create_c(half, 0, hs, (int[]){128, 128, 128}, ZARR_VOLCOMP, 0, J[0].um * 2, attrs);
    if (!W || (half && !H && !again)) rc = 1;
    uint8_t *o = rc ? nullptr : xmalloc((size_t)N * 128), *h = rc || !half ? nullptr : xmalloc((size_t)(hs[1] * hs[2]) * 128), *back = rc ? nullptr : xmalloc((size_t)N * 128);
    double se = 0, sn = 0, all_worst = 0, all_far = 0;
    int64_t h0 = 0, hn = 0;   /* the half's slices h0 .. h0 + hn wait in h until their chunks are whole: a part of a chunk is written under a lock, one after the other */
    double kept = 0, tot = 0, lim = 0;
    recon_mem_avail(&lim);
    zarr_cache_cap((int64_t)(lim / 12));   /* a height's chunk layer lies across two of the whole's: decoded once where it fits */
    for (int64_t z = z0; z < z0 + cnt && !rc; z += 128) {
        const int64_t k = z0 + cnt - z < 128 ? z0 + cnt - z : 128;
        int64_t c[4];
        join_box(J, n, turn, z, k, ny, nx, c);
        const int64_t by = c[1] - c[0], bx = c[3] - c[2];
        for (int j = 0; j < n && !rc; j++) {
            const int64_t a = z > J[j].first ? z : J[j].first, b = z + k < J[j].first + J[j].sh[0] ? z + k : J[j].first + J[j].sh[0];
            if (b <= a || !by) continue;
            J[j].b = xmalloc((size_t)(by * bx) * (size_t)(b - a));
            if (zarr_read(J[j].z, (int64_t[]){turn ? J[j].first + J[j].sh[0] - b : a - J[j].first, c[0], c[2]}, (int64_t[]){b - a, by, bx}, J[j].b)) fprintf(stderr, "zjoin: cannot read %s\n", J[j].p), rc = 1;
        }
        jjob Q = {.J = J, .n = n, .turn = turn, .weak = weak, .z = z, .nz = k, .ny = ny, .nx = nx, .y0 = c[0], .y1 = c[1], .x0 = c[2], .x1 = c[3], .o = o};
        if (!rc) par_for(k, join_slice, &Q), rc = !again && zarr_write(W, (int64_t[]){z, 0, 0}, (int64_t[]){k, ny, nx}, o);
        const int64_t cx = (nx + 127) / 128, nc = (ny + 127) / 128 * cx;
        double *ce = xcalloc((size_t)(3 * nc), sizeof *ce), le = 0, ln = 0, worst = 0, far = 0;
        cjob C = {.out = out, .a = o, .b = back, .z = z, .nz = k, .ny = ny, .nx = nx, .cx = cx, .e = ce, .n = ce + nc, .far = ce + 2 * nc};
        if (!rc) chunks_out(&C, nc), rc = C.bad || zarr_read(W, (int64_t[]){z, 0, 0}, (int64_t[]){k, ny, nx}, back);
        if (!rc) par_for(nc, chunk_err, &C);
        for (int64_t i = 0; i < nc && !rc; i++) {
            const double r = sqrt(C.e[i] / (C.n[i] > 16384 ? C.n[i] : 16384));
            le += C.e[i], ln += C.n[i], far += C.far[i], worst = r > worst ? r : worst;
        }
        free(ce);
        se += le, sn += ln, all_far += far, all_worst = worst > all_worst ? worst : all_worst;
        FILE *cf = rc || !check ? nullptr : fopen(check, "a");
        if (check && !rc && (!cf || fprintf(cf, "%lld %lld %.4f %.4f %.0f\n", (long long)z, (long long)(z + k), sqrt(le / (ln > 0 ? ln : 1)), worst, far) < 0)) fprintf(stderr, "zjoin: cannot write %s\n", check), rc = 1;
        if (cf && fclose(cf)) rc = 1;
        if (!rc && H) {
            if (!hn) h0 = z / 2;
            par_for((k + 1) / 2, half_slice, &(hjob){o, h + (size_t)(hn * hs[1] * hs[2]), k, ny, nx}), hn += (k + 1) / 2;
            if ((h0 + hn) % 128 == 0 || z + 128 >= z0 + cnt) rc = zarr_write(H, (int64_t[]){h0, 0, 0}, (int64_t[]){hn, hs[1], hs[2]}, h) != 0, hn = 0;
        }
        for (int64_t i = 0; i < k; i++) kept += (double)Q.kept[i], tot += (double)N;
        for (int j = 0; j < n; j++) free(J[j].b), J[j].b = nullptr;
    }
    if (!rc) printf("zjoin: slices %lld .. %lld of %lld, kept %.2f %% of the box -> %s (%s); packing error rms %.3f levels over %.0f voxels, read back from the disk; worst chunk %.3f, %.0f voxels more than 64 off\n", (long long)z0, (long long)(z0 + cnt - 1), (long long)nz, 100 * kept / (tot > 0 ? tot : 1), out, zarr_codec(W), sn > 0 ? sqrt(se / sn) : 0, sn, all_worst, all_far);
    if (W) zarr_close(W);
    if (H) zarr_close(H);
    free(o), free(h), free(back);
    for (int j = 0; j < n; j++) { if (J[j].z) zarr_close(J[j].z); free(J[j].mask), J[j].z = nullptr, J[j].mask = nullptr; }
    return rc;
}

static int cmd_zjoin(int argc, char **argv)
{
    static const char *const known[] = {"list", "out", "nz", "z0", "n", "q", "turn", "weak", "attrs", "half", "check", "again", nullptr};
    const opts o = {argc, argv, known};
    const char *l = opt_s(&o, "list", nullptr), *out = opt_s(&o, "out", nullptr), *ap = opt_s(&o, "attrs", nullptr);
    const int64_t nz = opt_i(&o, "nz", 0), z0 = opt_i(&o, "z0", 0), cnt = opt_i(&o, "n", nz - z0);
    if (opt_check(&o, "--list FILE (lines: ZARR FIRST [MASK.u8 [FROM TO]]) --out OUT.zarr --nz SLICES [--z0 Z --n N (whole layers of 128)] [--q 2] [--turn 1] [--weak A:B] [--attrs FILE.json] [--half HALF.zarr] [--check FILE] [--again 1]") || !l || !out || nz < 1) return 2;
    if (z0 < 0 || z0 % 128 || cnt < 1 || z0 + cnt > nz || (cnt % 128 && z0 + cnt != nz)) return fprintf(stderr, "zjoin: --z0 / --n: whole layers of 128 slices inside the volume\n"), 2;
    long long wa = 0, wb = -1;
    const char *ws = opt_s(&o, "weak", nullptr);
    if (ws && (sscanf(ws, "%lld:%lld", &wa, &wb) != 2 || wa < 0 || wb < wa)) return fprintf(stderr, "zjoin: --weak A:B\n"), 2;
    FILE *f = fopen(l, "r");
    if (!f) return fprintf(stderr, "zjoin: cannot read %s\n", l), 1;
    jin *J = calloc(JMAX, sizeof *J);
    int n = 0;
    char b[2200];
    while (n < JMAX && fgets(b, sizeof b, f)) {
        long long a, from = 0, to = 0;
        const int k = sscanf(b, "%1023s %lld %1023s %lld %lld", J[n].p, &a, J[n].mp, &from, &to);
        if (k < 1 || J[n].p[0] == '#') { memset(&J[n], 0, sizeof J[n]); continue; }
        if (k < 2 || k == 4 || (k == 5 && (from < 0 || to <= from))) { fclose(f), free(J); return fprintf(stderr, "zjoin: %s: a line without FIRST, or with a wrong FROM TO\n", l), 1; }
        J[n].from = from, J[n].to = to, J[n++].first = a;
    }
    fclose(f);
    size_t an = 0;
    char *at = ap ? (char *)read_all(ap, &an) : nullptr;
    if (at) at = realloc(at, an + 1), at[an] = 0;
    const int rc = !n || (ap && !at) ? (fprintf(stderr, "zjoin: nothing to join, or no %s\n", ap ? ap : "list"), 1) : zjoin(J, n, out, opt_s(&o, "check", nullptr), (int)opt_i(&o, "again", 0), opt_s(&o, "half", nullptr), nz, z0, cnt, (float)opt_f(&o, "q", 2), (int)opt_i(&o, "turn", 0), (int64_t[]){wa, wb}, at);
    free(at), free(J);
    return rc;
}
RECON_CMD(zjoin, cmd_zjoin, "the heights of a grid scan, blended where two have the slice, through their masks into one volume: zjoin --list FILE --out OUT.zarr --nz N");

int test_zjoin(void)
{
    char d[] = "/tmp/recon-zjoin-XXXXXX", p[2][64], m[64], out[64], hp[64], chk[64], cmd[96];
    if (!mkdtemp(d)) return 1;
    const int64_t S[3] = {160, 128, 140}, N = S[1] * S[2];   /* the second begins at slice 96: 64 slices in common */
    uint8_t *b = xmalloc((size_t)(S[0] * N)), *k = xmalloc((size_t)(40 * 32 * 35)), *o = xmalloc((size_t)(250 * N)), *hb = xmalloc((size_t)(125 * 64 * 70));
    snprintf(m, sizeof m, "%s/m.u8", d);
    for (int64_t i = 0; i < 40 * 32 * 35; i++) k[i] = i % 35 < 20 && i / (32 * 35) != 3;   /* keeps the columns below 80, not a height's slices 12 .. 15 */
    int rc = write_all(m, k, 40 * 32 * 35);
    jin *J = calloc(2, sizeof *J);
    for (int j = 0; j < 2 && !rc; j++) {   /* level: height, slice and row; the last slice of the first height is 0: kept, it must become 1 */
        snprintf(p[j], sizeof p[j], "%s/%d", d, j);
        for (int64_t i = 0; i < S[0] * N; i++) b[i] = !j && (i / N == 0 || i / N == S[0] - 1) ? 0 : (uint8_t)(20 + 60 * j + i / N / 2 + i / S[2] % S[1] / 2);
        zarr *z = zarr_create_c(p[j], 0, S, (int[]){128, 128, 128}, ZARR_VOLCOMP, 0, 7.91, nullptr);
        rc = !z || zarr_write(z, (int64_t[]){0, 0, 0}, S, b);
        if (z) zarr_close(z);
    }
    for (int round = 0; round < 3 && !rc; round++) {   /* the third: the first height is taken to slice 129, the second from 110 on */
        const int turn = round == 1;
        const int64_t F[2] = {0, round == 2 ? 110 : 90}, T[2] = {round == 2 ? 130 : 160, 250};
        for (int j = 0; j < 2; j++) J[j].from = round == 2 ? F[j] : 0, J[j].to = round == 2 ? T[j] : 0;
        for (int j = 0; j < 2; j++) snprintf(J[j].p, sizeof J[j].p, "%s", p[j]), snprintf(J[j].mp, sizeof J[j].mp, "%s", m), J[j].first = 90 * j;
        snprintf(out, sizeof out, "%s/o%d", d, round);
        snprintf(hp, sizeof hp, "%s/h%d", d, round);
        snprintf(chk, sizeof chk, "%s/c%d", d, round);
        rc = zjoin(J, 2, out, chk, 0, hp, 250, 0, 128, 0, turn, (int64_t[]){118, 125}, "{\"note\": \"t\"}") || zjoin(J, 2, out, chk, 0, hp, 250, 128, 122, 0, turn, (int64_t[]){118, 125}, "{\"note\": \"t\"}");   /* in two goes */
        size_t cn = 0;
        char *ct = rc ? nullptr : (char *)read_all(chk, &cn), c0[80], c1[80];
        static const char want[] = "0 128 0.0000 0.0000 0\n128 250 0.0000 0.0000 0\n";   /* lossless, and every layer looked at */
        if (!ct || cn != sizeof want - 1 || memcmp(ct, want, cn)) fprintf(stderr, "zjoin: --check says something else\n"), rc = 1;
        free(ct);
        rc = rc || zjoin(J, 2, out, chk, 1, hp, 250, 0, 128, 0, turn, (int64_t[]){118, 125}, nullptr);
        snprintf(c0, sizeof c0, "%s/1/0/0", out), snprintf(c1, sizeof c1, "%s/gone", d);
        rc = rc || rename(c0, c1) || zjoin(J, 2, out, chk, 1, hp, 250, 128, 122, 0, turn, (int64_t[]){118, 125}, nullptr) || rename(c1, c0);
        ct = rc ? nullptr : (char *)read_all(chk, &cn);
        double g[5] = {0};
        if (!ct || cn < 2 * sizeof want || memcmp(ct + sizeof want - 1, want, 24)) fprintf(stderr, "zjoin: --again says something else\n"), rc = 1;
        else {
            ct[cn - 1] = 0;
            if (sscanf(strrchr(ct, '\n') + 1, "%lf %lf %lf %lf %lf", g, g + 1, g + 2, g + 3, g + 4) != 5 || g[0] != 128 || g[3] < 60 || g[4] < 1e5) fprintf(stderr, "zjoin: --again: a chunk that is gone is not told: %s\n", strrchr(ct, '\n') + 1), rc = 1;
        }
        free(ct);
        snprintf(c0, sizeof c0, "%s/0/0/0", out);   /* the names under which chunk_out looks for the chunks */
        if (access(c0, R_OK)) fprintf(stderr, "zjoin: no chunk %s\n", c0), rc = 1;
        zarr *z = rc ? nullptr : zarr_open(out, nullptr, 0);
        if (!z || zarr_read(z, (int64_t[]){0, 0, 0}, (int64_t[]){250, S[1], S[2]}, o)) rc = 1;
        double ce[12] = {0};   /* one voxel lost, one there that should not be, one off by 100: told, each in its chunk */
        uint8_t *hurt = xmalloc((size_t)(128 * N));
        memcpy(hurt, o, (size_t)(128 * N));
        hurt[5 * N + 3 * S[2] + 7] = 0, hurt[9 * N + 3 * S[2] + 139] = 90, hurt[9 * N + 3 * S[2] + 138] = 9, hurt[7 * N + 2] = (uint8_t)(o[7 * N + 2] + (o[7 * N + 2] > 120 ? -100 : 100));
        cjob C = {.a = o, .b = hurt, .nz = 128, .ny = S[1], .nx = S[2], .cx = 2, .e = ce, .n = ce + 4, .far = ce + 8};
        for (int i = 0; i < 2 && !rc; i++) chunk_err(&C, i);
        const double v0 = o[5 * N + 3 * S[2] + 7];
        if (!rc && (ce[8] != 1 + (v0 > 64) || ce[9] != 1 || ce[0] != v0 * v0 + 1e4 || ce[1] != 0)) fprintf(stderr, "zjoin: a hurt chunk is not told: %g %g %g %g\n", ce[8], ce[9], ce[0], ce[1]), rc = 1;
        free(hurt);
        for (int64_t i = 0; !rc && i < 250; i++)
            for (int64_t y = 0; !rc && y < S[1]; y += 9) {
                double v = 0, t = 0;
                int keep = 0;
                for (int j = 0; j < 2; j++) {
                    const int64_t q = i - 90 * j, own = turn ? S[0] - 1 - q : q, r = turn ? S[1] - 1 - y : y;
                    if (i < F[j] || i >= T[j]) continue;
                    const int u = !j && (own == 0 || own == S[0] - 1) ? 0 : 20 + 60 * j + (int)(own / 2) + (int)(r / 2);
                    const double w = (fmin((double)(i - F[j]), (double)(T[j] - 1 - i)) + 0.5) * fmin(1, 0.01 + 0.99 * fmax(0, fmax(118 - (double)own, (double)own - 125)) / 24);
                    keep |= own / 4 != 3, t += u ? w : 0, v += w * u;
                }
                const int e = keep ? (int)fmax(v / fmax(t, 1e-9) + 0.5, 1) : 0, g = o[i * N + y * S[2] + 79], x = o[i * N + y * S[2] + 80];
                if (abs(g - e) > 1 || x || (keep && !g)) fprintf(stderr, "zjoin: turn %d slice %lld row %lld: %d, not %d; outside the mask %d\n", turn, (long long)i, (long long)y, g, e, x), rc = 1;
            }
        if (z) zarr_close(z);
        z = rc ? nullptr : zarr_open(hp, nullptr, 0);   /* the half: rounded means of the whole, which is lossless here */
        if (!z || zarr_read(z, (int64_t[]){0, 0, 0}, (int64_t[]){125, 64, 70}, hb)) rc = 1;
        for (int64_t i = 0; !rc && i < 125 * 64 * 70; i++) {
            const int64_t c = i / (64 * 70) * 2 * N + i / 70 % 64 * 2 * S[2] + i % 70 * 2;
            int v = 4;
            for (int k2 = 0; k2 < 8; k2++) v += o[c + (k2 >> 2) * N + (k2 >> 1 & 1) * S[2] + (k2 & 1)];
            if (hb[i] != v / 8) fprintf(stderr, "zjoin: the half at %lld: %d, not %d\n", (long long)i, hb[i], v / 8), rc = 1;
        }
        if (z) zarr_close(z);
    }
    free(hb), free(o), free(b), free(k), free(J);
    snprintf(cmd, sizeof cmd, "rm -r %s", d);
    if (system(cmd)) rc = 1;
    return rc;
}
RECON_TEST(zjoin);
