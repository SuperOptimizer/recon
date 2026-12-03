/* recon geom: geometry the metadata does not record, measured from the projections.
   1. The rotation axis column per band of detector rows (its tilt in the detector plane), from frames half a turn apart in each
      static scan (no z motion): mirror correlation in the part that holds the axis. Static scans before and after the helix give it at
      the start and the end of the acquisition.
   2. Lateral and vertical drift along the helix: frames one turn apart (same angle) should differ only by the z motion; the column
      shift between them is the axis' lateral drift over that turn, the row shift checks the z scale. */
#include "acq.h"
#include "calib.h"
#include "prep.h"
#include "recon.h"
#include "upc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double sa, sb, saa, sbb, sab, n; } corr;
static void cadd(corr *c, double a, double b) { c->sa += a, c->sb += b, c->saa += a * a, c->sbb += b * b, c->sab += a * b, c->n += 1; }
static double cval(const corr *c)
{
    const double va = c->saa - c->sa * c->sa / c->n, vb = c->sbb - c->sb * c->sb / c->n;
    return c->n > 100 && va > 0 && vb > 0 ? (c->sab - c->sa * c->sb / c->n) / sqrt(va * vb) : 0;
}
static double para(const double *y, int n, int *bi)   /* the sub-sample offset of the peak from index *bi */
{
    int b = 0;
    for (int i = 1; i < n; i++)
        if (y[i] > y[b]) b = i;
    *bi = b;
    if (b == 0 || b == n - 1) return 0;
    const double d = y[b - 1] - 2 * y[b] + y[b + 1];
    return d < 0 ? 0.5 * (y[b - 1] - y[b + 1]) / d : 0;
}

static int cmd_geom(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "pairs", "band", "every", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *cal = opt_s(&o, "calib", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE [--cache DIR] [--pairs 8] [--band 100] [--every 10]") || !dir || !cal) return 2;
    acq A;
    prep P;
    calib C;
    if (acq_open(dir, &A) || prep_open(&P, &A, opt_s(&o, "cache", nullptr)) || calib_read(cal, &A, &C)) return 1;
    for (int p = 0; p < A.np; p++) P.off[p] = C.off[p];
    const int H = P.H, W = P.W, fpf = A.p[0].fpf, pairs = (int)opt_i(&o, "pairs", 8), band = (int)opt_i(&o, "band", 100);
    int pa = 0;   /* the part holding the axis */
    for (int p = 0; p < A.np; p++)
        if (C.axis >= C.off[p] && C.axis < C.off[p] + W) pa = p;
    const double ax = C.axis - C.off[pa];   /* within the part */
    /* 1. axis per row band in each static scan */
    for (int s = 0; acq_find(&A.p[pa], ACQ_PROJ, s); s++) {
        const acq_scan *S = acq_find(&A.p[pa], ACQ_PROJ, s);
        if (S->helical) continue;
        const int half = S->n / 2 / fpf, nb = (H - 100) / band, R = 8;   /* 2c candidates: 2 ax +- R in steps of 1 (half pixels) */
        double *y = xcalloc((size_t)nb * (2 * R + 1), sizeof *y);
        for (int q = 0; q < pairs; q++) {
            const int j = (int)((long)q * half / pairs);
            float *a = frame0(&P, &A, pa, S, j), *b = frame0(&P, &A, pa, S, j + half);
            if (!a || !b) return free(a), free(b), 1;
            for (int bb = 0; bb < nb; bb++)
                for (int k = 0; k <= 2 * R; k++) {
                    const int c2 = (int)lrint(2 * ax) - R + k;
                    corr c = {0};
                    for (int r = 50 + bb * band; r < 50 + (bb + 1) * band; r++)
                        for (int u = c2 - (W - 1); u < W; u++)
                            if (u >= 0 && c2 - u >= 0 && c2 - u < W) cadd(&c, a[(size_t)r * W + u], b[(size_t)r * W + c2 - u]);
                    y[(size_t)bb * (2 * R + 1) + k] += cval(&c) / pairs;
                }
            free(a), free(b);
        }
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        printf("geom: static scan %d (t %.0f s): axis column (stitched) per band of %d rows:", S->id, S->tmid - A.p[pa].sc[0].tmid, band);
        for (int bb = 0; bb < nb; bb++) {
            int bi;
            const double d = para(y + (size_t)bb * (2 * R + 1), 2 * R + 1, &bi);
            const double c = C.off[pa] + ((int)lrint(2 * ax) - R + bi + d) / 2, row = 50 + (bb + 0.5) * band;
            printf(" %.0f:%.3f", row, c);
            sx += row, sy += c, sxx += row * row, sxy += row * c;
        }
        const double sl = (nb * sxy - sx * sy) / (nb * sxx - sx * sx), c0 = (sy - sl * sx) / nb;
        printf("\ngeom: scan %d: axis %.3f at row %.1f, tilt %.3e px per row (%.4f deg; %.3f px over the detector height)\n", S->id, c0 + sl * (H - 1) / 2.0,
               (H - 1) / 2.0, sl, atan(sl) * 180 / M_PI, sl * H);
        free(y);
    }
    /* 2. one turn apart along the helix */
    const acq_scan *S = nullptr;
    int sp = 0;
    for (int s = 0; acq_find(&A.p[0], ACQ_PROJ, s); s++)
        if (acq_find(&A.p[0], ACQ_PROJ, s)->helical) S = acq_find(&A.p[0], ACQ_PROJ, s), sp = s;
    if (S) {
        int turn = 0;
        while (turn + 1 < S->n && S->ang[turn + 1] - S->ang[0] < 360 - 1e-3) turn++;
        turn++;
        const int tf = turn / fpf, nfile = S->n / fpf, every = (int)opt_i(&o, "every", 10);
        (void)sp;
        printf("geom: one turn = %d frames; lateral (column) and vertical (row) shift between frames one turn apart, part %s:\n", turn, A.p[0].name);
        double sdx = 0, sdx2 = 0;
        int n = 0;
        for (int j = 0; j + tf < nfile; j += every) {
            const double dz = S->z[(size_t)j * fpf] - S->z[(size_t)(j + tf) * fpf], pred = fabs(dz) * C.rows_per_mm;
            enum { RY = 4, RX = 3 };
            double y[(2 * RY + 1) * (2 * RX + 1)];
            float *a = frame0(&P, &A, 0, S, j), *b = frame0(&P, &A, 0, S, j + tf);
            if (!a || !b) return free(a), free(b), 1;
            for (int ky = 0; ky <= 2 * RY; ky++)
                for (int kx = 0; kx <= 2 * RX; kx++) {
                    const int sy = (int)lrint(pred) - RY + ky, sx = kx - RX;
                    corr c = {0};
                    for (int r = 0; r + sy < H; r += 2)
                        for (int u = 40; u < W - 40; u += 2) cadd(&c, a[(size_t)r * W + u], b[(size_t)(r + sy) * W + u + sx]);
                    y[ky * (2 * RX + 1) + kx] = cval(&c);
                }
            free(a), free(b);
            int bi = 0;
            for (int i = 1; i < (2 * RY + 1) * (2 * RX + 1); i++)
                if (y[i] > y[bi]) bi = i;
            const int by = bi / (2 * RX + 1), bx = bi % (2 * RX + 1);
            double fy = 0, fx = 0;
            if (by > 0 && by < 2 * RY) {
                const double u = y[(by - 1) * (2 * RX + 1) + bx], m = y[bi], d = y[(by + 1) * (2 * RX + 1) + bx], q = u - 2 * m + d;
                fy = q < 0 ? 0.5 * (u - d) / q : 0;
            }
            if (bx > 0 && bx < 2 * RX) {
                const double l = y[bi - 1], m = y[bi], r = y[bi + 1], q = l - 2 * m + r;
                fx = q < 0 ? 0.5 * (l - r) / q : 0;
            }
            const double dy = (int)lrint(pred) - RY + by + fy, dx = bx - RX + fx;
            printf("geom:   file %4d (t %6.0f s): column shift %+.3f, row shift %.3f (z scale predicts %.3f), correlation %.3f\n", j,
                   S->t[(size_t)j * fpf] - S->t[0], dx, dy, pred, y[bi]);
            sdx += dx, sdx2 += dx * dx, n++;
        }
        if (n) printf("geom: column shift over one turn: mean %+.3f, sd %.3f px (%d pairs)\n", sdx / n, sqrt(fmax(sdx2 / n - sdx * sdx / n / n, 0)), n);
    }
    prep_free(&P), acq_free(&A);
    return 0;
}
RECON_CMD(geom, cmd_geom, "axis tilt (per row band) and drift along the helix from the projections: geom --scroll DIR --calib FILE [--cache DIR]");

/* recon flatchk: how well the static flats (interpolated in time) flat-field the air at the far edge of the stitched detector
   (columns of the leftmost part beyond the scroll): per sampled helix file, frame 0's mean transmission there, the sd of its column
   profile (stripes that become rings), and the sd of its row profile */
static int cmd_flatchk(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "every", "c0", "c1", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *cal = opt_s(&o, "calib", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE [--cache DIR] [--every 20] [--c0 40 --c1 500]") || !dir || !cal) return 2;
    acq A;
    prep P;
    calib C;
    if (acq_open(dir, &A) || prep_open(&P, &A, opt_s(&o, "cache", nullptr)) || calib_read(cal, &A, &C)) return 1;
    int pl = 0;   /* the leftmost part */
    for (int p = 0; p < A.np; p++)
        if (C.off[p] < C.off[pl]) pl = p;
    const int H = P.H, W = P.W, fpf = A.p[pl].fpf, c0 = (int)opt_i(&o, "c0", 40), c1 = (int)opt_i(&o, "c1", 500), every = (int)opt_i(&o, "every", 20);
    const acq_scan *S = nullptr;
    for (int s = 0; acq_find(&A.p[pl], ACQ_PROJ, s); s++)
        if (acq_find(&A.p[pl], ACQ_PROJ, s)->helical) S = acq_find(&A.p[pl], ACQ_PROJ, s);
    if (!S) return fprintf(stderr, "flatchk: no helix\n"), 1;
    printf("flatchk: part %s, columns %d..%d, rows 0..%d; per file: mean T, column-profile sd, row-profile sd (x 1e-3)\n", A.p[pl].name, c0, c1, H);
    double *col = xmalloc(sizeof(double) * W), *row = xmalloc(sizeof(double) * H);
    for (int j = 0; j * fpf < S->n; j += every) {
        char path[1200];
        acq_file(&A.p[pl], S, j, path, sizeof path);
        upc_frames F;
        if (upc_read(path, &F, 1, 0, 0)) return fprintf(stderr, "flatchk: cannot read %s\n", path), 1;
        prep_flat(&P, pl, S->t[(size_t)j * fpf], 0, H, F.f);
        double m = 0;
        for (int u = c0; u < c1; u++) col[u] = 0;
        for (int r = 0; r < H; r++) {
            row[r] = 0;
            for (int u = c0; u < c1; u++) {
                const double v = F.f[(size_t)r * W + u];
                col[u] += v / H, row[r] += v / (c1 - c0), m += v;
            }
        }
        m /= (double)H * (c1 - c0);
        double sc = 0, sr = 0;
        for (int u = c0; u < c1; u++) sc += (col[u] - m) * (col[u] - m);
        for (int r = 0; r < H; r++) sr += (row[r] - m) * (row[r] - m);
        printf("flatchk: file %4d (t %6.0f s): mean %.5f, column sd %.3f, row sd %.3f\n", j, S->t[(size_t)j * fpf] - S->t[0], m, 1e3 * sqrt(sc / (c1 - c0)),
               1e3 * sqrt(sr / H));
        free(F.f);
    }
    free(col), free(row), prep_free(&P), acq_free(&A);
    return 0;
}
RECON_CMD(flatchk, cmd_flatchk, "static flat-field quality in the air at the detector's far edge along the helix: flatchk --scroll DIR --calib FILE [--cache DIR]");
