/* recon flatcal: the flat state measured from the reconstruction, written as <cache>/flatw.txt.

   Flats exist only at the start and the end of a scan. Which mix of them matches the projections is not identifiable from the HA / TA
   overlap in the projections (PHerc0125: profile rms differences 1e-3 for every state), but a wrong state leaves a ring step where
   the parts meet: the reconstruction's radial profile changes level across the radii of the stitched detector's overlap columns
   (PHerc0125: 0.02-0.06 1/cm with time-interpolated flats). flatcal reconstructs full slices (dx 2, a few slices) at several heights
   with the end-flat weight w = 0 and w = 1 and with flats interpolated in time, measures that step s at each overlap (a line plus a
   step fitted to the angle-mean profile on both sides of the overlap), and picks the state with the smallest rms step: a constant w
   (s is close to linear in w: the w minimising sum s(w)^2 from the w = 0 and w = 1 measurements, clamped to [0, 1] and then measured
   too) or time interpolation (written as -1). */
#include "rctx.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAXZ = 8, MAXS = 2 * ACQ_MAXPART };

/* the step s of the angle-mean radial profile across [rin, rout] (pixels from the axis): least squares of a + b r + s [r > rout] over
   the bins within M px outside the overlap on either side (g px gap). prof[i]: mean of the voxels at radius in [i dx, (i + 1) dx) */
static double step_of(const double *prof, int nb, double dx, double rin, double rout, double M, double g)
{
    double A[3][3] = {{0}}, y[3] = {0};
    for (int i = 0; i < nb; i++) {
        const double r = (i + 0.5) * dx;
        const int lo = r >= rin - M && r <= rin - g, hi = r >= rout + g && r <= rout + M;
        if (!lo && !hi) continue;
        const double f[3] = {1, (r - 0.5 * (rin + rout)) / M, hi};
        for (int a = 0; a < 3; a++) {
            y[a] += f[a] * prof[i];
            for (int b = 0; b < 3; b++) A[a][b] += f[a] * f[b];
        }
    }
    /* Gauss elimination, 3 x 3 */
    for (int c = 0; c < 3; c++) {
        if (fabs(A[c][c]) < 1e-12) return NAN;
        for (int r = c + 1; r < 3; r++) {
            const double m = A[r][c] / A[c][c];
            for (int k = c; k < 3; k++) A[r][k] -= m * A[c][k];
            y[r] -= m * y[c];
        }
    }
    double x[3];
    for (int c = 2; c >= 0; c--) {
        double t = y[c];
        for (int k = c + 1; k < 3; k++) t -= A[c][k] * x[k];
        x[c] = t / A[c][c];
    }
    return x[2];
}

/* steps at every overlap for the current flat state, slices Z .. Z + nz - 1 */
static int steps_at(const rctx *X, const fbp_geo *G, double dx, double Z, int nz, int ns, const double (*ov)[2], const rbox_opt *bo, double *s)
{
    const int n = (int)(2 * X->axis / dx);
    const fbp_roi R = {.Z0 = Z, .nz = nz, .dx = dx, .nx = n, .ny = n, .x0 = -(n - 1) * dx / 2, .y0 = -(n - 1) * dx / 2};
    float *v = xmalloc(sizeof(float) * (size_t)nz * n * n);
    rbox_stat st;
    if (rctx_box(X, G, &R, bo, v, &st)) return free(v), -1;
    const int nb = n / 2 + 2;
    double *sum = xcalloc(nb, sizeof(double)), *cnt = xcalloc(nb, sizeof(double));
    for (int z = 0; z < nz; z++)
        for (int iy = 0; iy < n; iy++)
            for (int ix = 0; ix < n; ix++) {
                const int b = (int)(hypot(R.x0 + ix * dx, R.y0 + iy * dx) / dx);
                if (b < nb) sum[b] += v[((size_t)z * n + iy) * n + ix], cnt[b]++;
            }
    for (int b = 0; b < nb; b++) sum[b] = cnt[b] > 0 ? sum[b] / cnt[b] : 0;
    for (int k = 0; k < ns; k++) s[k] = step_of(sum, nb, dx, ov[k][0], ov[k][1], 60, 3);
    printf("flatcal:   Z %.0f (%.0f s, %lld frames):", Z, st.seconds, (long long)st.frames);
    for (int k = 0; k < ns; k++) printf(" step r %.0f..%.0f %+.5f", ov[k][0], ov[k][1], s[k]);
    printf(" 1/cm\n");
    fflush(stdout);
    free(sum), free(cnt), free(v);
    return 0;
}

static double rms(const double *s, int n)
{
    double a = 0;
    for (int i = 0; i < n; i++) a += s[i] * s[i];
    return sqrt(a / n);
}

static int cmd_flatcal(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z", "nz", "dx", "delta-beta", "usigma", "ucoef", "axis", "theta", "norm",
                                        "destripe", "rows-per-mm", "batch", "bp", "row-time", nullptr};
    const opts o = {argc, argv, known};
    const char *cdir = opt_s(&o, "cache", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --cache DIR [--out FILE (<cache>/flatw.txt)] [--z Z1,Z2,.. (3 heights)] [--nz 4] [--dx 2] "
                      "[--delta-beta 250 --ucoef 0 --theta W]") ||
        !cdir)
        return 2;
    char outd[1200];
    snprintf(outd, sizeof outd, "%s/flatw.txt", cdir);
    const char *out = opt_s(&o, "out", outd);
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    int two = 0;
    for (int p = 0; p < X.A.np; p++) two += X.P.flat1[p] != nullptr;
    if (!two) return printf("flatcal: one flat series per part: nothing to choose\n"), rctx_free(&X), 0;
    const double dx = opt_f(&o, "dx", 2);
    const int nz = (int)opt_i(&o, "nz", 4);
    fbp_geo G;
    if (rctx_geo(&X, dx, &G)) return fprintf(stderr, "flatcal: bad geometry\n"), 1;
    double zlo, zhi;
    if (rctx_complete(&X, &G, &zlo, &zhi)) return fprintf(stderr, "flatcal: no slice is reached by every angle\n"), 1;
    double Zs[MAXZ];
    int nzs = 0;
    const char *zl = opt_s(&o, "z", nullptr);
    if (zl)
        for (const char *p = zl; p && *p && nzs < MAXZ; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) Zs[nzs++] = atof(p);
    else
        for (int i = 0; i < 3; i++) Zs[nzs++] = floor(zlo + (zhi - zlo - nz) * (2 * i + 1) / 6.0);
    /* overlaps of the stitched detector, as radii from the axis */
    double ov[MAXS][2];
    int ns = 0;
    for (int p = 0; p < X.A.np; p++)
        for (int q = p + 1; q < X.A.np; q++) {
            const double c0 = fmax(X.P.off[p], X.P.off[q]), c1 = fmin(X.P.off[p], X.P.off[q]) + X.P.W;
            if (c1 <= c0 || ns >= MAXS) continue;
            const double r0 = fabs(c0 - X.axis), r1 = fabs(c1 - X.axis);
            ov[ns][0] = fmin(r0, r1), ov[ns][1] = fmax(r0, r1), ns++;
        }
    if (!ns) return printf("flatcal: the parts do not overlap\n"), 0;
    printf("flatcal: %d heights x %d slices at dx %g; %d overlap(s); states w 0, w 1, time interpolation\n", nzs, nz, dx, ns);
    const rbox_opt bo = {.gpu = 1, .batch = (int)opt_i(&o, "batch", 16), .bp = (int)opt_i(&o, "bp", 2)};
    const int m = nzs * ns;
    double s0[MAXZ * MAXS], s1[MAXZ * MAXS], si[MAXZ * MAXS], sw[MAXZ * MAXS];
    const double ws[3] = {0, 1, -1};
    double *ss[3] = {s0, s1, si};
    for (int k = 0; k < 3; k++) {
        X.P.flatw = ws[k];
        printf("flatcal: %s\n", ws[k] < 0 ? "flats interpolated in time" : ws[k] > 0 ? "end flats (w 1)" : "start flats (w 0)");
        for (int i = 0; i < nzs; i++)
            if (steps_at(&X, &G, dx, Zs[i], nz, ns, ov, &bo, ss[k] + i * ns)) return 1;
    }
    /* s(w) = s0 + w (s1 - s0): least squares w over every height and overlap */
    double a = 0, b = 0;
    for (int i = 0; i < m; i++) a += s0[i] * (s1[i] - s0[i]), b += (s1[i] - s0[i]) * (s1[i] - s0[i]);
    double w = b > 0 ? fmin(fmax(-a / b, 0), 1) : 0;
    w = round(w * 100) / 100;
    double ew = 0;
    if (w == 0) memcpy(sw, s0, sizeof(double) * m), ew = rms(s0, m);
    else if (w == 1) memcpy(sw, s1, sizeof(double) * m), ew = rms(s1, m);
    else {
        X.P.flatw = w;
        printf("flatcal: w %.2f (fitted)\n", w);
        for (int i = 0; i < nzs; i++)
            if (steps_at(&X, &G, dx, Zs[i], nz, ns, ov, &bo, sw + i * ns)) return 1;
        ew = rms(sw, m);
    }
    const double ei = rms(si, m);
    printf("flatcal: rms step: w 0 %.5f, w 1 %.5f, interpolated %.5f, w %.2f %.5f 1/cm\n", rms(s0, m), rms(s1, m), ei, w, ew);
    const double pick = ew <= ei ? w : -1;
    char txt[64];
    const int nt = snprintf(txt, sizeof txt, "%g\n", pick);
    char why[1200];
    snprintf(why, sizeof why, "%s.why.txt", out);
    FILE *f = fopen(why, "w");
    if (f) {
        fprintf(f, "# recon flatcal: rms ring step at the overlap radii over %d heights x %d overlaps: w 0 %.5f, w 1 %.5f, time-interpolated %.5f, "
                   "w %.2f %.5f 1/cm; chosen %s\n",
                nzs, ns, rms(s0, m), rms(s1, m), ei, w, ew, pick < 0 ? "time interpolation (-1)" : txt);
        fclose(f);
    }
    if (write_all(out, txt, (size_t)nt)) return fprintf(stderr, "flatcal: cannot write %s\n", out), 1;
    printf("flatcal: %s -> %s", pick < 0 ? "time interpolation" : "constant end-flat weight", txt);
    printf("flatcal: wrote %s\n", out);
    fbp_free(&G), rctx_free(&X);
    return 0;
}
RECON_CMD(flatcal, cmd_flatcal, "the flat state from the ring step at the parts' overlap radii: flatcal --scroll DIR --calib FILE --cache DIR [--out FILE]");
