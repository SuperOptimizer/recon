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
#include "nx.h"
#include "upc.h"
#include "wide.h"
#include <math.h>
#include <unistd.h>
#include <pthread.h>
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
    static const char *const known[] = {"scroll", "cache", "calib", "pairs", "band", "every", "frames", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *cal = opt_s(&o, "calib", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE [--cache DIR] [--pairs 8] [--band 100] [--every 10] [--frames 1]") || !dir || !cal) return 2;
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
            corr cs[(2 * RY + 1) * (2 * RX + 1)];
            memset(cs, 0, sizeof cs);
            const int nk = (int)opt_i(&o, "frames", 1), step = nk > 1 ? fpf / nk : 1;
            for (int fk = 0; fk < nk && fk * step < fpf; fk++) {
                float *a = framek(&P, &A, 0, S, j, fk * step), *b = framek(&P, &A, 0, S, j + tf, fk * step);
                if (!a || !b) return free(a), free(b), 1;
                for (int ky = 0; ky <= 2 * RY; ky++)
                    for (int kx = 0; kx <= 2 * RX; kx++) {
                        const int sy = (int)lrint(pred) - RY + ky, sx = kx - RX;
                        corr *c = &cs[ky * (2 * RX + 1) + kx];
                        for (int r = 0; r + sy < H; r += 2)   /* stage down: a's row r is b's row r + sy; up: b's row r is a's row r + sy */
                            for (int u = 40; u < W - 40; u += 2)
                                if (dz > 0) cadd(c, a[(size_t)r * W + u], b[(size_t)(r + sy) * W + u + sx]);
                                else cadd(c, a[(size_t)(r + sy) * W + u], b[(size_t)r * W + u + sx]);
                    }
                free(a), free(b);
            }
            for (int i = 0; i < (2 * RY + 1) * (2 * RX + 1); i++) y[i] = cval(&cs[i]);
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
        /* 3. the rolling shutter: the same point one turn apart sits ~pitch rows away; if detector rows are exposed at different times,
           the best-matching frame of the second file is off the recorded angle by row_time x pitch frames (villa
           vc_tomography's row time, here from turn pairs; PHerc0306B also from the refill injection dips: -5.35e-4) */
        enum { K = 7 };
        double *rts = xmalloc(sizeof(double) * (size_t)(nfile / (every * 2) + 2));
        int no = 0;
        const double step = (S->ang[S->n - 1] - S->ang[0]) / (S->n - 1);
        for (int j = 0; j + tf < nfile && fpf >= K; j += every * 2) {
            const double dz = S->z[(size_t)j * fpf] - S->z[(size_t)(j + tf) * fpf];
            const int sy = (int)lrint(fabs(dz) * C.rows_per_mm);
            if (sy <= 0 || sy >= H - 50) continue;
            float *a = framek(&P, &A, 0, S, j, K / 2);
            if (!a) return 1;
            double y[K];
            for (int k = 0; k < K; k++) {
                float *b = framek(&P, &A, 0, S, j + tf, k);
                if (!b) return free(a), 1;
                corr c = {0};
                for (int r = 0; r + sy < H; r += 2)
                    for (int u = 40; u < W - 40; u += 2)
                        if (dz > 0) cadd(&c, a[(size_t)r * W + u], b[(size_t)(r + sy) * W + u]);
                        else cadd(&c, a[(size_t)(r + sy) * W + u], b[(size_t)r * W + u]);
                y[k] = cval(&c);
                free(b);
            }
            free(a);
            int bi;
            const double d = para(y, K, &bi);
            /* the frame of the second file at a's recorded angle plus whole turns */
            const double ta = S->ang[(size_t)j * fpf + K / 2], tb = S->ang[(size_t)(j + tf) * fpf];
            const double kexp = (ta + 360.0 * lround((tb - ta) / 360.0) - tb) / step, off = bi + d - kexp;
            if (bi == 0 || bi == K - 1) continue;
            const double rt = -off / sy * (dz > 0 ? 1 : -1);   /* frames per row: positive when later rows are exposed later */
            printf("geom:   file %4d: best frame %.3f, the recorded angle says %.3f: %+.3f frames over %d rows (row time %+.3e frames per row), "
                   "correlation %.3f\n", j, bi + d, kexp, off, sy, rt, y[bi]);
            rts[no++] = rt;
        }
        if (no) {   /* the median (the first ~650 s of a helix hold outliers, as for the drift); se from the MAD */
            for (int i = 1; i < no; i++)
                for (int k = i; k > 0 && rts[k] < rts[k - 1]; k--) { const double t = rts[k]; rts[k] = rts[k - 1], rts[k - 1] = t; }
            const double m = no % 2 ? rts[no / 2] : 0.5 * (rts[no / 2 - 1] + rts[no / 2]);
            for (int i = 0; i < no; i++) rts[i] = fabs(rts[i] - m);
            for (int i = 1; i < no; i++)
                for (int k = i; k > 0 && rts[k] < rts[k - 1]; k--) { const double t = rts[k]; rts[k] = rts[k - 1], rts[k - 1] = t; }
            const double mad = no % 2 ? rts[no / 2] : 0.5 * (rts[no / 2 - 1] + rts[no / 2]);
            printf("geom: row time (median) %+.3e +- %.1e frames per row (%d pairs; %.2f frames over the detector height): calib line row_time %.3e\n", m,
                   1.4826 * mad * 1.2533 / sqrt(no), no, m * H, m);
        }
        free(rts);
    }
    prep_free(&P), acq_free(&A);
    return 0;
}
RECON_CMD(geom, cmd_geom, "axis tilt (per row band), drift along the helix and the rolling shutter's row time from the projections: geom --scroll DIR --calib FILE [--cache DIR]");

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

/* recon stripes: the fixed-pattern column offsets of each part's -log transmission (what becomes rings): over frame 0 of every k-th
   helix file, the per-column mean of -log T over all rows, high-passed along columns (minus a 31-column running mean); the object
   averages out over the many angles, a detector defect does not. Printed: its rms, the correlation between the two halves of the
   frames (a fixed pattern is stable), the largest offsets. --out FILE: one line per part, the stripe (W values) for --destripe. */
static int cmd_stripes(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "every", "out", "files", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *cal = opt_s(&o, "calib", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE [--cache DIR] [--every 4] [--files J0,J1] [--out stripes.txt]") || !dir || !cal) return 2;
    acq A;
    prep P;
    calib C;
    if (acq_open(dir, &A) || prep_open(&P, &A, opt_s(&o, "cache", nullptr)) || calib_read(cal, &A, &C)) return 1;
    const int H = P.H, W = P.W, every = (int)opt_i(&o, "every", 4);
    FILE *fo = out ? fopen(out, "w") : nullptr;
    for (int p = 0; p < A.np; p++) {
        const acq_scan *S = nullptr;
        for (int s = 0; acq_find(&A.p[p], ACQ_PROJ, s); s++)
            if (acq_find(&A.p[p], ACQ_PROJ, s)->helical) S = acq_find(&A.p[p], ACQ_PROJ, s);
        if (!S) continue;
        const int fpf = A.p[p].fpf;
        int j0 = 0, nfile = S->n / fpf;   /* --files: only these helix files (a partial ingest) */
        const char *fl = opt_s(&o, "files", nullptr);
        if (fl && sscanf(fl, "%d,%d", &j0, &nfile) != 2) return 2;
        double *m[2] = {xcalloc(W, sizeof(double)), xcalloc(W, sizeof(double))};
        int cnt[2] = {0, 0};
        for (int j = j0; j < nfile; j += every) {
            char path[1200];
            acq_file(&A.p[p], S, j, path, sizeof path);
            upc_frames F;
            if (upc_read(path, &F, 1, 0, 0)) return fprintf(stderr, "stripes: cannot read %s\n", path), 1;
            prep_flat(&P, p, S->t[(size_t)j * fpf], 0, H, F.f);
            const int half = j * 2 >= j0 + nfile;
            for (int r = 0; r < H; r++)
                for (int u = 0; u < W; u++) m[half][u] += -log(fmax(F.f[(size_t)r * W + u], 1e-6)) / H;
            cnt[half]++;
            free(F.f);
        }
        double *hp[3];
        for (int k = 0; k < 3; k++) hp[k] = xcalloc(W, sizeof(double));
        for (int k = 0; k < 3; k++) {   /* 0, 1: the halves; 2: all frames */
            double *v = xmalloc(sizeof(double) * W);
            for (int u = 0; u < W; u++) v[u] = k < 2 ? m[k][u] / cnt[k] : (m[0][u] + m[1][u]) / (cnt[0] + cnt[1]);
            for (int u = 0; u < W; u++) {
                const int a = u - 15 < 0 ? 0 : u - 15, b = u + 16 > W ? W : u + 16;
                double s = 0;
                for (int i = a; i < b; i++) s += v[i];
                hp[k][u] = v[u] - s / (b - a);
            }
            free(v);
        }
        double s0 = 0, s1 = 0, s01 = 0, s2 = 0, mx = 0;
        int umx = 0;
        for (int u = 16; u < W - 16; u++) {
            s0 += hp[0][u] * hp[0][u], s1 += hp[1][u] * hp[1][u], s01 += hp[0][u] * hp[1][u], s2 += hp[2][u] * hp[2][u];
            if (fabs(hp[2][u]) > mx) mx = fabs(hp[2][u]), umx = u;
        }
        int big = 0;
        for (int u = 16; u < W - 16; u++) big += fabs(hp[2][u]) > 5 * sqrt(s2 / (W - 32));
        printf("stripes: part %s, %d frames: column-offset rms %.3g (-log units), halves correlate %.3f, largest %.3g at column %d, %d columns beyond 5 rms\n",
               A.p[p].name, cnt[0] + cnt[1], sqrt(s2 / (W - 32)), s01 / sqrt(s0 * s1), mx, umx, big);
        if (fo) {
            fprintf(fo, "%s", A.p[p].name);
            for (int u = 0; u < W; u++) fprintf(fo, " %.6g", hp[2][u]);
            fprintf(fo, "\n");
        }
        for (int k = 0; k < 3; k++) free(hp[k]);
        free(m[0]), free(m[1]);
    }
    if (fo) fclose(fo);
    prep_free(&P), acq_free(&A);
    return 0;
}
RECON_CMD(stripes, cmd_stripes, "fixed-pattern column offsets (rings) of each part's -log transmission: stripes --scroll DIR --calib FILE [--cache DIR] [--out FILE]");

/* recon rings: a static scan keeps every detector pixel at one radius of one slice, so a pixel whose response is off draws a ring there. The
   mean of a pixel's -log transmission over the whole turn changes smoothly along the row (what turns is smeared over all columns), so what
   it stands out by from the running median of its row (--width columns) is the pixel's own. Written per part to <cache>/rings_PART.zarr
   (H x W, -log units); prep_open then divides the flats by it, for every command. Close to the axis a small thing of the object turns within
   a few columns and stands out too: there (fading in from 24 to 8 columns) the median over --rows rows of the column is taken, which most of
   the detector's offsets share and the object, that changes from row to row, does not. */
typedef struct { const prep *P; const acq *A; int p; const acq_scan *S; double *sum; int64_t n; pthread_mutex_t mu; int bad; } ringjob;
static void ring_file(void *u, int64_t j)
{
    ringjob *J = u;
    const int H = J->P->H, W = J->P->W;
    char path[1200];
    acq_file(&J->A->p[J->p], J->S, (int)j, path, sizeof path);
    upc_frames F = {0};
    float *s = xcalloc((size_t)H * W, sizeof *s);
    /* plain 16-bit frames: some rows of all the block's frames at a time, which stay in the cache from the reading to the sum */
    enum { BAND = 32 };
    const int raw = nx_is(path);
    for (int r0 = 0; raw && r0 < H; r0 += BAND) {
        const int r1 = r0 + BAND < H ? r0 + BAND : H;
        const size_t o = (size_t)r0 * W, m = (size_t)(r1 - r0) * W;
        const float *d = J->P->dark[J->p] + o, *f0 = J->P->flat0[J->p] + o, *f1 = J->P->flat1[J->p] ? J->P->flat1[J->p] + o : f0;
        if (upc_read_q(path, &F, 0, r0, r1) || !F.q) { J->bad = 1, free(s); return; }
        for (int k = 0; k < F.n; k++) {
            const double w = prep_flat_w(J->P, J->p, J->S->t[(size_t)j * J->A->p[J->p].fpf + k]);
            sub_log_flat(s + o, F.q + (size_t)k * m, d, f0, f1, (float)(1 - w), (float)w, m);
        }
        free(F.q), free(F.cell), F.q = nullptr, F.cell = nullptr;
    }
    if (!raw && upc_read(path, &F, 0, 0, 0)) { J->bad = 1, free(s); return; }
    for (int k = 0; k < F.n && !raw; k++) {
        float *x = F.f + (size_t)k * H * W;
        prep_flat(J->P, J->p, J->S->t[(size_t)j * J->A->p[J->p].fpf + k], 0, H, x);
        for (size_t i = 0; i < (size_t)H * W; i++) s[i] -= logf(x[i] > 1e-4f ? x[i] : 1e-4f);
    }
    pthread_mutex_lock(&J->mu);
    for (size_t i = 0; i < (size_t)H * W; i++) J->sum[i] += s[i];
    J->n += F.n;
    pthread_mutex_unlock(&J->mu);
    free(s), free(F.f);
}
static int cmpfl(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
typedef struct { const double *m; float *o, *e; int H, W, half, rows; double n, axis; } ringrow;
static void ring_row(void *u, int64_t r)
{
    const ringrow *R = u;
    const int W = R->W, h = R->half;
    float *w = xmalloc(sizeof(float) * (size_t)(2 * h + 1)), *o = R->o + (size_t)r * W;
    const double *m = R->m + (size_t)r * W;
    for (int i = 0; i < W; i++) {
        const int k = i < h ? i : W - 1 - i < h ? W - 1 - i : h;   /* (the same number of columns on both sides) */
        for (int j = -k; j <= k; j++) w[j + k] = (float)(m[i + j] / R->n);
        qsort(w, (size_t)(2 * k + 1), sizeof *w, cmpfl);
        o[i] = (float)(m[i] / R->n - w[k]);
    }
    free(w);
}
static void ring_axis(void *u, int64_t r)   /* after ring_row, from its copy R->e */
{
    const ringrow *R = u;
    const int k = r < R->rows ? (int)r : R->H - 1 - r < R->rows ? (int)(R->H - 1 - r) : R->rows, a = (int)ceil(R->axis - 24), b = (int)floor(R->axis + 24);
    float *w = xmalloc(sizeof(float) * (size_t)(2 * R->rows + 1));
    for (int i = a < 0 ? 0 : a; i <= b && i < R->W; i++) {
        const double d = fabs(i - R->axis), f = d < 8 ? 0 : d < 24 ? (d - 8) / 16 : 1;
        for (int j = -k; j <= k; j++) w[j + k] = R->e[(size_t)(r + j) * R->W + i];
        qsort(w, (size_t)(2 * k + 1), sizeof *w, cmpfl);
        R->o[(size_t)r * R->W + i] = (float)(f * R->e[(size_t)r * R->W + i] + (1 - f) * (k < 8 ? 0 : w[k]));
    }
    free(w);
}
static int cmd_rings(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "width", "rows", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *cal = opt_s(&o, "calib", nullptr), *cache = opt_s(&o, "cache", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --cache DIR [--width 61] [--rows 101]") || !dir || !cal || !cache) return 2;
    acq A;
    prep P;
    calib C;
    if (acq_open(dir, &A)) return 1;
    for (int p = 0; p < A.np; p++) {   /* measured from the flats as they are */
        char f[1200];
        snprintf(f, sizeof f, "%s/rings_%s.zarr/.zarray", cache, A.p[p].name);
        if (!access(f, F_OK)) return fprintf(stderr, "rings: %s is there already: remove it to measure anew\n", f), 1;
    }
    if (prep_open(&P, &A, cache) || calib_read(cal, &A, &C)) return 1;
    const int H = P.H, W = P.W, half = (int)opt_i(&o, "width", 61) / 2, rows = (int)opt_i(&o, "rows", 101) / 2;
    int rc = 0;
    for (int p = 0; p < A.np && !rc; p++) {
        const acq_scan *S = acq_find(&A.p[p], ACQ_PROJ, 0);
        if (!S || S->helical) { fprintf(stderr, "rings: part %s: no static scan (a helix: recon stripes)\n", A.p[p].name), rc = 1; break; }
        ringjob J = {&P, &A, p, S, xcalloc((size_t)H * W, sizeof(double)), 0, PTHREAD_MUTEX_INITIALIZER, 0};
        par_for((S->n + A.p[p].fpf - 1) / A.p[p].fpf, ring_file, &J);
        float *g = xmalloc(sizeof(float) * (size_t)H * W), *e = xmalloc(sizeof(float) * (size_t)H * W);
        ringrow R = {J.sum, g, e, H, W, half, rows, (double)J.n, C.axis - C.off[p]};
        if (!J.bad) par_for(H, ring_row, &R), memcpy(e, g, sizeof(float) * (size_t)H * W), par_for(H, ring_axis, &R);
        free(e);
        double s = 0, mx = 0;
        for (size_t i = 0; i < (size_t)H * W && !J.bad; i++) s += (double)g[i] * g[i], mx = fmax(mx, fabs(g[i]));
        char f[1200];
        snprintf(f, sizeof f, "%s/rings_%s.zarr", cache, A.p[p].name);
        rc = J.bad || zf_write(f, "<f4", 2, (const int64_t[]){H, W}, nullptr, g, nullptr);
        printf("rings: part %s, %lld frames: rms %.3g (-log units), largest %.3g -> %s\n", A.p[p].name, (long long)J.n, sqrt(s / ((double)H * W)), mx, f);
        for (size_t i = 0; i < (size_t)H * W && !rc; i++) g[i] = (float)(J.sum[i] / (double)J.n);
        snprintf(f, sizeof f, "%s/mean_%s.zarr", cache, A.p[p].name);   /* the means themselves: to look into rings without the frames */
        rc = rc || zf_write(f, "<f4", 2, (const int64_t[]){H, W}, nullptr, g, nullptr);
        free(g), free(J.sum);
    }
    prep_free(&P), acq_free(&A);
    return rc;
}
RECON_CMD(rings, cmd_rings, "each detector pixel's own offset (rings) of static scans: rings --scroll DIR --calib FILE --cache DIR [--width 61] [--rows 101]");

/* wide.h's loops against plain ones, at lengths with and without a rest */
static int test_wide(void)
{
    enum { N = 1003 };
    static uint16_t x[N], r[N];
    static float y[N], d[N], f0[N], f1[N], s[N];
    static uint8_t u[N];
    uint32_t g = 1;
    for (int i = 0; i < N; i++) {
        g = g * 1664525u + 1013904223u;
        x[i] = i < 3 ? 65535 : (uint16_t)(g >> 16), y[i] = (float)(int32_t)g * 1e-7f, d[i] = 90 + i % 13;
        f0[i] = i % 97 ? 20000 + 31 * (i % 501) : 0, f1[i] = i % 97 ? 21000 + 17 * (i % 303) : 0.5f, s[i] = (float)(i % 5);
    }
    int bad = 0;
    for (int n = N - 40; n <= N; n++) {
        static float z[N], l[N];
        static uint64_t h[256], k[256];
        u16_f32(z, x, (size_t)n), u16_reversed(r, x, (size_t)n), f32_u8(u, y, (size_t)n, -100, 0.9f);
        memcpy(l, s, sizeof l), sub_log_flat(l, x, d, f0, f1, 0.3f, 0.7f, (size_t)n);
        memset(h, 0, sizeof h), memset(k, 0, sizeof k), u8_count(h, u, (size_t)n);
        for (int i = 0; i < n; i++) {
            const double q = floor((y[i] + 100.0) * 0.9 + 0.5), fl = 0.3 * f0[i] + 0.7 * f1[i], t = fl > 1 ? fmax((x[i] - d[i]) / fl, 1e-4) : 1;
            bad += z[i] != (float)x[i], bad += r[i] != x[n - 1 - i], bad += fabs(u[i] - fmin(fmax(q, 0), 255)) > (fabs((y[i] + 100.0) * 0.9 + 0.5 - rint((y[i] + 100.0) * 0.9 + 0.5)) < 1e-3);
            bad += fabs(l[i] - (s[i] - log(t))) > 2e-6, k[u[i]]++;
        }
        bad += memcmp(h, k, sizeof h) != 0;
    }
    return bad;
}
RECON_TEST(wide);

/* recon survey: measurements for the defect survey.
   beam: per sampled helix file (frame 0), TA's air level (columns 20..200) and the HA / TA ratio over their overlap (each row's
         mean, then the median over rows), plus the sd of the per-row ratio across rows (the vertical profile left after a scalar
         normalisation); printed as a table for fitting a decay-and-refill model;
   zingers: per sampled file, frames 1..n-2 of the first 8 frames: pixels of the flat-fielded transmission that differ from the median
         of the same pixel in the previous and next frame by more than 8 noise sd (the noise from the pixel's own counts: the flat
         level over the gain, Poisson) and from their 4 spatial neighbours' median likewise; rate per Mpx per frame;
   afterglow: the flat series right after the last projection scan: the mean of frames 0..9 against frames 100..399, inside the
         object's last shadow (the last projection's transmission < 0.7) and outside it. */
static int cmd_survey(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "every", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *cal = opt_s(&o, "calib", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE [--cache DIR] [--every 20]") || !dir || !cal) return 2;
    acq A;
    prep P;
    calib C;
    if (acq_open(dir, &A) || prep_open(&P, &A, opt_s(&o, "cache", nullptr)) || calib_read(cal, &A, &C)) return 1;
    for (int p = 0; p < A.np; p++) P.off[p] = C.off[p];
    const int H = P.H, W = P.W, every = (int)opt_i(&o, "every", 20);
    int pl = 0, pr = 0;
    for (int p = 0; p < A.np; p++) { if (C.off[p] < C.off[pl]) pl = p; if (C.off[p] > C.off[pr]) pr = p; }
    const int s = (int)lrint(C.off[pr] - C.off[pl]);
    const acq_scan *SL = nullptr, *SR = nullptr;
    for (int k = 0; acq_find(&A.p[pl], ACQ_PROJ, k); k++)
        if (acq_find(&A.p[pl], ACQ_PROJ, k)->helical) SL = acq_find(&A.p[pl], ACQ_PROJ, k), SR = acq_find(&A.p[pr], ACQ_PROJ, k);
    if (!SL || !SR) return fprintf(stderr, "survey: no helix\n"), 1;
    const int fpf = A.p[pl].fpf, nfile = SL->n / fpf;
    printf("survey beam: file t_TA(s) t_HA(s) TA_air HA/TA_overlap rowratio_sd zinger_per_Mpx_frame\n");
    double *rr = xmalloc(sizeof(double) * H);
    for (int j = 0; j < nfile; j += every) {
        char pa[1200], pb[1200];
        acq_file(&A.p[pl], SL, j, pa, sizeof pa), acq_file(&A.p[pr], SR, j, pb, sizeof pb);
        upc_frames FL, FR;
        if (upc_read(pa, &FL, 8, 0, 0) || upc_read(pb, &FR, 8, 0, 0)) return fprintf(stderr, "survey: cannot read %s\n", pa), 1;
        for (int f = 0; f < 8; f++) prep_flat(&P, pl, SL->t[(size_t)j * fpf + f], 0, H, FL.f + (size_t)f * H * W), prep_flat(&P, pr, SR->t[(size_t)j * fpf + f], 0, H, FR.f + (size_t)f * H * W);
        const float *L = FL.f, *Rr = FR.f;
        double air = 0;
        for (int r = 0; r < H; r++)
            for (int u = 20; u < 200; u++) air += L[(size_t)r * W + u];
        air /= (double)H * 180;
        for (int r = 0; r < H; r++) {
            double a = 0, b = 0;
            for (int u = s + 20; u < W - 20; u++) a += L[(size_t)r * W + u], b += Rr[(size_t)r * W + u - s];
            rr[r] = b / a;
        }
        double sm = 0, sm2 = 0;
        for (int r = 0; r < H; r++) sm += rr[r], sm2 += rr[r] * rr[r];
        const double rm = sm / H, rsd = sqrt(fmax(sm2 / H - rm * rm, 0));
        /* zingers in the TA part, frames 1..6 */
        long z = 0;
        for (int f = 1; f < 7; f++) {
            const float *a = L + (size_t)(f - 1) * H * W, *b = L + (size_t)f * H * W, *c = L + (size_t)(f + 1) * H * W;
            for (int r = 1; r < H - 1; r++)
                for (int u = 1; u < W - 1; u++) {
                    const size_t i = (size_t)r * W + u;
                    const float tm = fminf(fmaxf(a[i], c[i]), fmaxf(fminf(a[i], c[i]), b[i]));   /* median of a, b, c */
                    const float n4[4] = {b[i - 1], b[i + 1], b[i - W], b[i + W]};
                    float lo = fminf(fminf(n4[0], n4[1]), fminf(n4[2], n4[3])), hi = fmaxf(fmaxf(n4[0], n4[1]), fmaxf(n4[2], n4[3]));
                    const float sp = (n4[0] + n4[1] + n4[2] + n4[3] - lo - hi) / 2;   /* median of the 4 neighbours */
                    /* noise of a transmission T from Poisson counts: T / sqrt(counts), counts ~ 10,000 x T behind air level 1 */
                    const float sd = sqrtf(fmaxf(b[i], 0.05f) / 10000.0f);
                    z += fabsf(b[i] - tm) > 8 * sd && fabsf(b[i] - sp) > 8 * sd;
                }
        }
        printf("survey beam: %d %.1f %.1f %.5f %.5f %.5f %.3f\n", j, SL->t[(size_t)j * fpf] - SL->t[0], SR->t[(size_t)j * fpf] - SR->t[0], air, rm, rsd,
               z / (6.0 * (H - 2) * (W - 2) / 1e6));
        fflush(stdout);
        free(FL.f), free(FR.f);
    }
    /* afterglow: for each part, the flat series after the last projection scan */
    for (int p = 0; p < A.np; p++) {
        const acq_scan *last = nullptr, *flat = nullptr;
        for (int k = 0; k < A.p[p].ns; k++) {
            const acq_scan *S = &A.p[p].sc[k];
            if (S->kind == ACQ_PROJ) last = S, flat = nullptr;
            else if (S->kind == ACQ_FLAT && last && !flat) flat = S;
        }
        if (!last || !flat) continue;
        char pp[1200];
        acq_file(&A.p[p], last, (last->n - 1) / A.p[p].fpf, pp, sizeof pp);
        upc_frames LP;
        if (upc_read(pp, &LP, 0, 0, 0)) continue;
        float *lp = LP.f + (size_t)(LP.n - 1) * H * W;   /* the last projection frame */
        prep_flat(&P, p, last->t[last->n - 1], 0, H, lp);
        double e[2][2] = {{0, 0}, {0, 0}};
        long cnt[2][2] = {{0, 0}, {0, 0}};
        for (int k = 0; k * A.p[p].fpf < flat->n && k < 4; k++) {   /* flat files 0..3: frames 0..399 */
            acq_file(&A.p[p], flat, k, pp, sizeof pp);
            upc_frames FF;
            if (upc_read(pp, &FF, 0, 0, 0)) break;
            for (int f = 0; f < FF.n; f++) {
                const int idx = k * A.p[p].fpf + f, early = idx < 10, late = idx >= 100;
                if (!early && !late) continue;
                const float *x = FF.f + (size_t)f * H * W, *d = P.dark[p];
                for (size_t i = 0; i < (size_t)H * W; i += 7) {
                    const int in = lp[i] < 0.7f;
                    e[in][late] += x[i] - d[i], cnt[in][late]++;
                }
            }
            free(FF.f);
        }
        const double si = e[1][0] / cnt[1][0] / (e[1][1] / cnt[1][1]), so = e[0][0] / cnt[0][0] / (e[0][1] / cnt[0][1]);
        printf("survey afterglow: part %s: flats 0..9 / flats 100..399 inside the last projection's shadow %.5f, outside %.5f; difference %.2g\n", A.p[p].name, si,
               so, si - so);
        free(LP.f);
    }
    free(rr), prep_free(&P), acq_free(&A);
    return 0;
}
RECON_CMD(survey, cmd_survey, "defect survey measurements: beam (HA / TA overlap vs TA air), zingers, afterglow: survey --scroll DIR --calib FILE [--cache DIR]");

/* recon frame: flat-fielded -log frames (from frame 0 of file J of projection scan S of part P) as a float32 zarr (zf) frames x H x W,
   for checks */
static int cmd_frame(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "part", "scan", "file", "out", "frames", "kind", "raw", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *out = opt_s(&o, "out", nullptr), *pn = opt_s(&o, "part", nullptr);
    if (opt_check(&o, "--scroll DIR --part NAME --scan K --file J --out F.zarr [--cache DIR]") || !dir || !out || !pn) return 2;
    acq A;
    prep P;
    if (acq_open(dir, &A) || prep_open(&P, &A, opt_s(&o, "cache", nullptr))) return 1;
    int p = -1;
    for (int q = 0; q < A.np; q++)
        if (!strcmp(A.p[q].name, pn)) p = q;
    if (p < 0) return fprintf(stderr, "frame: no part %s\n", pn), 1;
    const char *kn = opt_s(&o, "kind", "proj");
    const int kind = !strcmp(kn, "flat") ? ACQ_FLAT : !strcmp(kn, "dark") ? ACQ_DARK : ACQ_PROJ, raw = (int)opt_i(&o, "raw", 0);
    const acq_scan *S = acq_find(&A.p[p], kind, (int)opt_i(&o, "scan", 0));
    if (!S) return fprintf(stderr, "frame: no such scan\n"), 1;
    const int j = (int)opt_i(&o, "file", 0);
    char path[1200];
    acq_file(&A.p[p], S, j, path, sizeof path);
    upc_frames F;
    const int nfr = (int)opt_i(&o, "frames", 1);
    if (upc_read(path, &F, nfr, 0, 0)) return 1;
    for (int f = 0; f < F.n; f++) {
        float *x = F.f + (size_t)f * P.H * P.W;
        if (raw) {
            for (size_t i = 0; i < (size_t)P.H * P.W; i++) x[i] -= P.dark[p][i];
            continue;
        }
        /* flats and darks carry no per-frame times (S->t is nullptr): the scan's mid time */
        prep_flat(&P, p, S->t ? S->t[(size_t)j * A.p[p].fpf + f] : S->tmid, 0, P.H, x);
        for (size_t i = 0; i < (size_t)P.H * P.W; i++) x[i] = -logf(fmaxf(x[i], 1e-6f));
    }
    const int rc = zf_write(out, "<f4", 3, (const int64_t[]){F.n, P.H, P.W}, (const int64_t[]){1, P.H, P.W}, F.f, nullptr) != 0;
    printf("frame: %s scan %d file %d: %d x %d, angle %.3f deg, z %.4f mm -> %s\n", pn, S->id, j, P.W, P.H, kind == ACQ_PROJ ? S->ang[(size_t)j * A.p[p].fpf] : 0.0, kind == ACQ_PROJ ? S->z[(size_t)j * A.p[p].fpf] : 0.0, out);
    free(F.f), prep_free(&P), acq_free(&A);
    return rc;
}
RECON_CMD(frame, cmd_frame, "flat-fielded -log frames as a float32 zarr: frame --scroll DIR --part NAME --scan K --file J --out F.zarr [--frames N] [--cache DIR]");
