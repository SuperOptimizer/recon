/* recon zjoin: the heights of a grid scan, each a u8 zarr of its own on one common grid, into one volume. A list file names them, a line each:
     ZARR FIRST [MASK.u8]
   FIRST: the slice of the whole that its slice 0 is; MASK: raw u8 at 1/4 resolution over the height's own box (nz/4 x ny/4 x nx/4, rounded up;
   nonzero = keep). Where two heights have the slice, they are blended, each by its distance to its own end: no seam in level or in noise. What no
   mask of the slice keeps becomes 0, what is kept at least 1. --z0 / --n write a range of whole chunk layers, so that a height can go as soon as its
   layers are written. --turn 1: the whole turned half round about x: slice and row counted from the other end of each height (FIRST stays the slice
   of the whole that the height's first written one is); two flips, so left stays left. */
#include "recon.h"
#include "ultra/zarr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { JMAX = 64 };
typedef struct { char p[1024], mp[1024]; int64_t first, sh[3], ms[3]; zarr *z; uint8_t *mask, *b; double um; } jin;
typedef struct { jin *J; int n, turn; int64_t z, nz, ny, nx; uint8_t *o; int64_t kept[128]; } jjob;

static double jweight(const jin *J, int64_t z)   /* 0 outside, else the distance to the height's nearer end */
{
    const int64_t a = z - J->first, b = J->first + J->sh[0] - 1 - z;
    return a < 0 || b < 0 ? 0 : (double)(a < b ? a : b) + 0.5;
}

static void join_slice(void *u, int64_t k)
{
    jjob *Q = u;
    const int64_t z = Q->z + k, N = Q->ny * Q->nx;
    const uint8_t *s[JMAX], *m[JMAX];
    float w[JMAX];
    int n = 0, masked = 0;
    double t = 0;
    for (int j = 0; j < Q->n; j++) {
        const jin *J = &Q->J[j];
        const double v = jweight(J, z);
        if (v <= 0) continue;
        const int64_t lo = Q->z > J->first ? Q->z : J->first, hi = Q->z + Q->nz < J->first + J->sh[0] ? Q->z + Q->nz : J->first + J->sh[0];   /* what of the layer this height has */
        const int64_t in = Q->turn ? J->sh[0] - 1 - (z - J->first) : z - J->first;   /* its own slice */
        s[n] = J->b + (size_t)(Q->turn ? hi - 1 - z : z - lo) * N, m[n] = J->mask ? J->mask + (size_t)(in / 4) * J->ms[1] * J->ms[2] : nullptr;
        masked += m[n] != nullptr, w[n++] = (float)v, t += v;
    }
    uint8_t *o = Q->o + (size_t)k * N;
    Q->kept[k] = 0;
    if (!n) { memset(o, 0, (size_t)N); return; }
    for (int i = 0; i < n; i++) w[i] = (float)(w[i] / t);
    const int64_t mx = (Q->nx + 3) / 4;
    for (int64_t y = 0; y < Q->ny; y++)
        for (int64_t x = 0, r = Q->turn ? Q->ny - 1 - y : y; x < Q->nx; x++) {
            int keep = !masked;
            for (int i = 0; i < n && !keep; i++) keep = m[i] && m[i][(r / 4) * mx + x / 4];
            float v = 0.5f;
            if (keep) for (int i = 0; i < n; i++) v += w[i] * s[i][r * Q->nx + x];
            o[y * Q->nx + x] = keep ? (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v) : 0;
            Q->kept[k] += keep;
        }
}

static int zjoin(jin *J, int n, const char *out, int64_t nz, int64_t z0, int64_t cnt, float q, int turn, const char *attrs)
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
    zarr *W = rc ? nullptr : zarr_create_c(out, 0, (int64_t[]){nz, ny, nx}, (int[]){128, 128, 128}, ZARR_VOLCOMP, q, J[0].um, attrs);
    if (!W) rc = 1;
    uint8_t *o = rc ? nullptr : xmalloc((size_t)N * 128);
    double kept = 0, tot = 0;
    for (int64_t z = z0; z < z0 + cnt && !rc; z += 128) {
        const int64_t k = z0 + cnt - z < 128 ? z0 + cnt - z : 128;
        for (int j = 0; j < n && !rc; j++) {
            const int64_t a = z > J[j].first ? z : J[j].first, b = z + k < J[j].first + J[j].sh[0] ? z + k : J[j].first + J[j].sh[0];
            if (b <= a) continue;
            J[j].b = xmalloc((size_t)N * (size_t)(b - a));
            if (zarr_read(J[j].z, (int64_t[]){turn ? J[j].first + J[j].sh[0] - b : a - J[j].first, 0, 0}, (int64_t[]){b - a, ny, nx}, J[j].b)) fprintf(stderr, "zjoin: cannot read %s\n", J[j].p), rc = 1;
        }
        jjob Q = {.J = J, .n = n, .turn = turn, .z = z, .nz = k, .ny = ny, .nx = nx, .o = o};
        if (!rc) par_for(k, join_slice, &Q), rc = zarr_write(W, (int64_t[]){z, 0, 0}, (int64_t[]){k, ny, nx}, o) != 0;
        for (int64_t i = 0; i < k; i++) kept += (double)Q.kept[i], tot += (double)N;
        for (int j = 0; j < n; j++) free(J[j].b), J[j].b = nullptr;
    }
    if (!rc) printf("zjoin: slices %lld .. %lld of %lld, kept %.2f %% of the box -> %s (%s)\n", (long long)z0, (long long)(z0 + cnt - 1), (long long)nz, 100 * kept / (tot > 0 ? tot : 1), out, zarr_codec(W));
    if (W) zarr_close(W);
    free(o);
    for (int j = 0; j < n; j++) { if (J[j].z) zarr_close(J[j].z); free(J[j].mask), J[j].z = nullptr, J[j].mask = nullptr; }
    return rc;
}

static int cmd_zjoin(int argc, char **argv)
{
    static const char *const known[] = {"list", "out", "nz", "z0", "n", "q", "turn", "attrs", nullptr};
    const opts o = {argc, argv, known};
    const char *l = opt_s(&o, "list", nullptr), *out = opt_s(&o, "out", nullptr), *ap = opt_s(&o, "attrs", nullptr);
    const int64_t nz = opt_i(&o, "nz", 0), z0 = opt_i(&o, "z0", 0), cnt = opt_i(&o, "n", nz - z0);
    if (opt_check(&o, "--list FILE (lines: ZARR FIRST [MASK.u8]) --out OUT.zarr --nz SLICES [--z0 Z --n N (whole layers of 128)] [--q 2] [--turn 1] [--attrs FILE.json]") || !l || !out || nz < 1) return 2;
    if (z0 < 0 || z0 % 128 || cnt < 1 || z0 + cnt > nz || (cnt % 128 && z0 + cnt != nz)) return fprintf(stderr, "zjoin: --z0 / --n: whole layers of 128 slices inside the volume\n"), 2;
    FILE *f = fopen(l, "r");
    if (!f) return fprintf(stderr, "zjoin: cannot read %s\n", l), 1;
    jin *J = calloc(JMAX, sizeof *J);
    int n = 0;
    char b[2200];
    while (n < JMAX && fgets(b, sizeof b, f)) {
        long long a;
        const int k = sscanf(b, "%1023s %lld %1023s", J[n].p, &a, J[n].mp);
        if (k < 1 || J[n].p[0] == '#') { memset(&J[n], 0, sizeof J[n]); continue; }
        if (k < 2) { fclose(f), free(J); return fprintf(stderr, "zjoin: %s: a line without FIRST\n", l), 1; }
        J[n++].first = a;
    }
    fclose(f);
    size_t an = 0;
    char *at = ap ? (char *)read_all(ap, &an) : nullptr;
    if (at) at = realloc(at, an + 1), at[an] = 0;
    const int rc = !n || (ap && !at) ? (fprintf(stderr, "zjoin: nothing to join, or no %s\n", ap ? ap : "list"), 1) : zjoin(J, n, out, nz, z0, cnt, (float)opt_f(&o, "q", 2), (int)opt_i(&o, "turn", 0), at);
    free(at), free(J);
    return rc;
}
RECON_CMD(zjoin, cmd_zjoin, "the heights of a grid scan, blended where two have the slice, through their masks into one volume: zjoin --list FILE --out OUT.zarr --nz N");

int test_zjoin(void)
{
    char d[] = "/tmp/recon-zjoin-XXXXXX", p[2][64], m[64], out[64], cmd[96];
    if (!mkdtemp(d)) return 1;
    const int64_t S[3] = {160, 128, 140}, N = S[1] * S[2];   /* the second begins at slice 96: 64 slices in common */
    uint8_t *b = xmalloc((size_t)(S[0] * N)), *k = xmalloc((size_t)(40 * 32 * 35)), *o = xmalloc((size_t)(250 * N));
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
    for (int turn = 0; turn < 2 && !rc; turn++) {
        for (int j = 0; j < 2; j++) snprintf(J[j].p, sizeof J[j].p, "%s", p[j]), snprintf(J[j].mp, sizeof J[j].mp, "%s", m), J[j].first = 90 * j;
        snprintf(out, sizeof out, "%s/o%d", d, turn);
        rc = zjoin(J, 2, out, 250, 0, 128, 0, turn, "{\"note\": \"t\"}") || zjoin(J, 2, out, 250, 128, 122, 0, turn, "{\"note\": \"t\"}");   /* in two goes */
        zarr *z = rc ? nullptr : zarr_open(out, nullptr, 0);
        if (!z || zarr_read(z, (int64_t[]){0, 0, 0}, (int64_t[]){250, S[1], S[2]}, o)) rc = 1;
        for (int64_t i = 0; !rc && i < 250; i++)
            for (int64_t y = 0; !rc && y < S[1]; y += 9) {
                double v = 0, t = 0;
                int keep = 0;
                for (int j = 0; j < 2; j++) {
                    const int64_t q = i - 90 * j, own = turn ? S[0] - 1 - q : q, r = turn ? S[1] - 1 - y : y;
                    if (q < 0 || q >= S[0]) continue;
                    const double w = fmin((double)q, (double)(S[0] - 1 - q)) + 0.5;
                    keep |= own / 4 != 3, t += w, v += w * (!j && (own == 0 || own == S[0] - 1) ? 0 : 20 + 60 * j + (int)(own / 2) + (int)(r / 2));
                }
                const int e = keep ? (int)fmax(v / t + 0.5, 1) : 0, g = o[i * N + y * S[2] + 79], x = o[i * N + y * S[2] + 80];
                if (abs(g - e) > 1 || x || (keep && !g)) fprintf(stderr, "zjoin: turn %d slice %lld row %lld: %d, not %d; outside the mask %d\n", turn, (long long)i, (long long)y, g, e, x), rc = 1;
            }
        if (z) zarr_close(z);
    }
    free(o), free(b), free(k), free(J);
    snprintf(cmd, sizeof cmd, "rm -r %s", d);
    if (system(cmd)) rc = 1;
    return rc;
}
RECON_TEST(zjoin);
