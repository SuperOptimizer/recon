/* Analytic phantoms and the reconstruction tests that use them. */
#include "fbp.h"
#include "recon.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double x, y, z, r, rho; } sphere;

/* line integral, parallel beam: the ray at lateral position s, height Z, direction perpendicular to (cos th, sin th) */
static double ray(const sphere *S, int n, double th, double s, double Z)
{
    double sum = 0;
    for (int i = 0; i < n; i++) {
        const double dz = Z - S[i].z, r2 = S[i].r * S[i].r - dz * dz;
        if (r2 <= 0) continue;
        const double d = s - (S[i].x * cos(th) + S[i].y * sin(th));
        if (d * d < r2) sum += S[i].rho * 2 * sqrt(r2 - d * d);
    }
    return sum;
}
static double truth(const sphere *S, int n, double x, double y, double z, double *edge)
{
    double v = 0, e = 1e9;
    for (int i = 0; i < n; i++) {
        const double d = sqrt((x - S[i].x) * (x - S[i].x) + (y - S[i].y) * (y - S[i].y) + (z - S[i].z) * (z - S[i].z));
        if (d < S[i].r) v += S[i].rho;
        e = fmin(e, fabs(d - S[i].r));
    }
    *edge = e;
    return v;
}

static uint64_t rs = 7;
static double urand(void) { rs = rs * 6364136223846793005ull + 1442695040888963407ull; return ((rs >> 11) + 0.5) / 9007199254740992.0; }

/* helical half-acquisition scan with a static turn at each end, reconstructed slab by slab and compared with the phantom */
static int helix_case(int W, double c, int turns, int verbose)
{
    const int H = 48, nbin = 480;
    const double pitch = 36;
    const sphere S[] = {{0, 0, -50, 30, 1.0}, {60, 20, -70, 25, 0.5}, {-90, -40, -20, 20, 0.8}, {100, -60, -100, 18, 1.2},
                        {-30, 85, 10, 22, 0.6}, {0, 0, -60, 128, 0.1}};
    const int ns = sizeof S / sizeof *S;
    const int nf = (turns + 2) * nbin;
    double *th = xmalloc(sizeof *th * nf), *zeta = xmalloc(sizeof *zeta * nf);
    for (int k = 0; k < nf; k++) {
        const int t = k / nbin;   /* turn 0: static cap at zeta 0; 1 .. turns: helix; turns + 1: static cap */
        th[k] = 2 * M_PI * (k + 0.3 + 0.2 * (urand() - 0.5)) / nbin;
        zeta[k] = t == 0 ? 0 : t > turns ? pitch * turns : pitch * (k - nbin) / (double)nbin;
    }
    float *proj = xmalloc(sizeof *proj * (size_t)nf * H * W);
    for (int k = 0; k < nf; k++)
        for (int v = 0; v < H; v++)
            for (int u = 0; u < W; u++) proj[((size_t)k * H + v) * W + u] = (float)ray(S, ns, th[k], u - c, v - zeta[k]);
    fbp_geo G = {.H = H, .W = W, .c = c, .nf = nf, .th = th, .zeta = zeta, .nbin = 0, .taper = H - pitch};
    int bad = fbp_init(&G) || G.nbin != nbin;
    if (bad && verbose) printf("  init failed: nbin %d\n", G.nbin);
    cf *scr = xmalloc(sizeof(cf) * 2 * G.nfft);
    float *row = xmalloc(sizeof(float) * (G.Wo + 2));
    const double Z0all[] = {-140, -104, -72, -54, -24, 6, 36}, Z0cap[] = {0, 20, 38};
    const double *Z0s = turns ? Z0all : Z0cap;
    const size_t nz0 = turns ? 7 : 3;
    double worst = 0, sum = 0;
    long cnt = 0;
    for (size_t zi = 0; zi < nz0 && !bad; zi++) {
        const fbp_roi R = {.Z0 = Z0s[zi], .x0 = -134.5, .y0 = -134.5, .dx = 1, .nz = 8, .ny = 270, .nx = 270};
        float *Sn = xmalloc(sizeof *Sn * (size_t)G.nbin * R.nz), *vol = xcalloc((size_t)R.nz * R.ny * R.nx, sizeof(float));
        fbp_norm(&G, R.Z0, R.nz, Sn);
        for (int i = 0; i < G.nbin * R.nz; i++) bad |= !(Sn[i] > 0);   /* every slice complete */
        if (bad && verbose) printf("  Z0 %g: incomplete slices\n", R.Z0);
        float *q = xmalloc(sizeof *q * (size_t)H * G.Wo);
        double st[5] = {0};
        uint8_t *need = xmalloc((size_t)nf);
        fbp_frames(&G, &R, need);
        for (int k = 0; k < nf; k++) {
            if (!need[k]) continue;
            int r0, r1;
            fbp_rows(&G, &R, k, &r0, &r1);
            fbp_filter_rows(&G, proj + ((size_t)k * H + r0) * W, r1 - r0, q, scr);
            fbp_backproject(&G, &R, Sn, k, q, r0, r1 - r0, vol, row);
        }
        for (int iz = 0; iz < R.nz; iz++)
            for (int iy = 0; iy < R.ny; iy++)
                for (int ix = 0; ix < R.nx; ix++) {
                    const double x = R.x0 + ix * R.dx, y = R.y0 + iy * R.dx, z = R.Z0 + iz;
                    if (x * x + y * y > 132.0 * 132.0) continue;
                    double e;
                    const double t = truth(S, ns, x, y, z, &e);
                    if (e < 3) continue;
                    const double d = vol[((size_t)iz * R.ny + iy) * R.nx + ix] - t;
                    worst = fmax(worst, fabs(d)), sum += fabs(d), cnt++;
                    st[0] += t, st[1] += d + t, st[2] += t * t, st[3] += t * (d + t), st[4] += 1;
                }
        if (verbose) {
            const double a = (st[4] * st[3] - st[0] * st[1]) / (st[4] * st[2] - st[0] * st[0]), b = (st[1] - a * st[0]) / st[4];
            printf("  Z0 %g: recon = %.4f truth + %.4f\n", R.Z0, a, b);
        }
        free(Sn), free(vol), free(q), free(need);
    }
    const double mean = cnt ? sum / cnt : 1;
    printf("fbp_helix: W %d axis %.1f, %d helix turns: %ld voxels >= 3 px from any edge: mean |error| %.4f, max %.4f (densities 0.1 .. 1.3)\n", W, c, turns, cnt, mean, worst);
    /* the largest errors sit near sphere poles, where linear interpolation between detector rows mixes cross-sections of radius
       ~7 and ~16 px one row apart; the static full-detector case has max 0.03 */
    bad |= mean > 0.006 || worst > 0.15;
    free(scr), free(row), free(proj), free(th), free(zeta);
    fbp_free(&G);
    return bad;
}
static int test_fbp_helix(void)
{
    const int v = getenv("RECON_DEBUG") != nullptr;
    return helix_case(281, 140.3, 0, v) | helix_case(160, 140.3, 0, v) | helix_case(160, 140.3, 4, v);
}
RECON_TEST(fbp_helix);
