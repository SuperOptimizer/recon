/* Geometry measured from the projections: lateral offsets of the parts on the stitched detector, the rotation axis column, and the
   vertical scale (detector rows per mm of stage z). Each is the peak of a normalised cross-correlation of high-passed -log
   transmissions, refined by a parabola through the peak and its neighbours. */
#include "calib.h"
#include "prep.h"
#include "recon.h"
#include "upc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* frame 0 of file j of scan S of part p: flat-fielded, -log, high-passed along rows (minus a 31-px running mean) */
float *framek(const prep *P, const acq *A, int p, const acq_scan *S, int j, int k)
{
    const acq_part *Q = &A->p[p];
    char path[1200];
    acq_file(Q, S, j, path, sizeof path);
    upc_frames F;
    if (upc_read(path, &F, k + 1, 0, 0) || F.n <= k) return fprintf(stderr, "calib: cannot read %s\n", path), nullptr;
    const int H = P->H, W = P->W;
    if (k) memmove(F.f, F.f + (size_t)k * H * W, sizeof(float) * H * W);
    prep_flat(P, p, S->t[(size_t)j * Q->fpf + k], 0, H, F.f);
    float *cs = xmalloc(sizeof(float) * (W + 1));
    for (int r = 0; r < H; r++) {
        float *x = F.f + (size_t)r * W;
        for (int u = 0; u < W; u++) x[u] = -logf(fmaxf(x[u], 1e-6f));
        cs[0] = 0;
        for (int u = 0; u < W; u++) cs[u + 1] = cs[u] + x[u];
        for (int u = 0; u < W; u++) {
            const int a = u - 15 < 0 ? 0 : u - 15, b = u + 16 > W ? W : u + 16;
            x[u] -= (cs[b] - cs[a]) / (b - a);
        }
    }
    free(cs);
    return F.f;
}
float *frame0(const prep *P, const acq *A, int p, const acq_scan *S, int j) { return framek(P, A, p, S, j, 0); }

typedef struct { double sa, sb, saa, sbb, sab, n; } corr;
static void cadd(corr *c, double a, double b) { c->sa += a, c->sb += b, c->saa += a * a, c->sbb += b * b, c->sab += a * b, c->n += 1; }
static double cval(const corr *c)
{
    const double va = c->saa - c->sa * c->sa / c->n, vb = c->sbb - c->sb * c->sb / c->n;
    return va > 0 && vb > 0 ? (c->sab - c->sa * c->sb / c->n) / sqrt(va * vb) : 0;
}
/* the peak of y over x[i] = x0 + i dx, refined by a parabola; *peak gets the correlation there */
static double refine(const double *y, int n, double x0, double dx, double *peak)
{
    int b = 0;
    for (int i = 1; i < n; i++)
        if (y[i] > y[b]) b = i;
    *peak = y[b];
    if (b == 0 || b == n - 1) return x0 + b * dx;
    const double d = y[b - 1] - 2 * y[b] + y[b + 1];
    return x0 + (b + (d < 0 ? 0.5 * (y[b - 1] - y[b + 1]) / d : 0)) * dx;
}

static int cal_j0 = -1, cal_j1;   /* calib --files J0,J1: only these helix files (a partial ingest) */

int calib_measure(const acq *A, const prep *P, calib *C, int pairs)
{
    const int H = P->H, W = P->W;
    memset(C, 0, sizeof *C);
    C->np = A->np;
    for (int p = 0; p < A->np; p++) C->off[p] = P->off[p];
    const acq_scan *s0 = acq_find(&A->p[0], ACQ_PROJ, 0);
    if (!s0) return -1;
    const int fpf = A->p[0].fpf, files = s0->n / fpf;
    /* the scan for the offsets: the helix (its middle sees the object's full height, where the static scans at its ends may see only an
       edge or air, as in PHerc0125), else the first projection scan */
    int sidx = 0;
    for (int k = 0; acq_find(&A->p[0], ACQ_PROJ, k); k++)
        if (acq_find(&A->p[0], ACQ_PROJ, k)->helical) sidx = k;
    const int hfiles = acq_find(&A->p[0], ACQ_PROJ, sidx)->n / fpf;
    /* 1. offsets: 10 frames each of evenly spaced files in the middle half of that scan, each part against the part left of it, the
       correlation pooled over all of them (single frames of a photon-poor scan are noise-dominated in a narrow overlap) */
    int order[ACQ_MAXPART];
    for (int p = 0; p < A->np; p++) order[p] = p;
    for (int i = 0; i < A->np; i++)
        for (int j = i + 1; j < A->np; j++)
            if (P->off[order[j]] < P->off[order[i]]) { const int t = order[i]; order[i] = order[j], order[j] = t; }
    for (int i = 1; i < A->np; i++) {
        const int pl = order[i - 1], pr = order[i];
        const double pred = P->off[pr] - P->off[pl];
        enum { R = 12, DY = 2, NB = 6 };   /* NB row bands, row shifts -DY..DY: the right part's shear and row offset */
        double y[2 * R + 1] = {0};
        corr cs[2 * R + 1];
        memset(cs, 0, sizeof cs);
        corr *c2 = xcalloc((size_t)NB * (2 * DY + 1) * (2 * R + 1), sizeof *c2);
        const int bh = (H - 100 - 2 * DY) / NB;
        int used = 0;
        for (int q = 0; q < pairs; q++) {
            const int j = cal_j0 >= 0 ? cal_j0 + (int)((long)q * (cal_j1 - cal_j0) / pairs) : hfiles / 4 + (int)((long)q * (hfiles / 2) / pairs);
            for (int fk = 0; fk < fpf; fk += fpf / 10 > 0 ? fpf / 10 : 1) {
                float *a = framek(P, A, pl, acq_find(&A->p[pl], ACQ_PROJ, sidx), j, fk), *b = framek(P, A, pr, acq_find(&A->p[pr], ACQ_PROJ, sidx), j, fk);
                if (!a || !b) { free(a), free(b); return -1; }
                for (int k = 0; k <= 2 * R; k++) {   /* b's column u sits at a's column u + s */
                    const int s = (int)lrint(pred) - R + k;
                    for (int r = 50; r < H - 50; r += 2)
                        for (int u = 20; u + s < W - 20; u++)
                            if (u + s >= 20) cadd(&cs[k], a[(size_t)r * W + u + s], b[(size_t)r * W + u]);
                    for (int bb = 0; bb < NB; bb++)   /* a's row r, column u + s against b's row r + dy, column u */
                        for (int dy = -DY; dy <= DY; dy++) {
                            corr *c = &c2[((size_t)bb * (2 * DY + 1) + dy + DY) * (2 * R + 1) + k];
                            for (int r = 50 + DY + bb * bh; r < 50 + DY + (bb + 1) * bh; r += 2)
                                for (int u = 20; u + s < W - 20; u++)
                                    if (u + s >= 20) cadd(c, a[(size_t)r * W + u + s], b[(size_t)(r + dy) * W + u]);
                        }
                }
                free(a), free(b), used++;
            }
        }
        for (int k = 0; k <= 2 * R; k++) y[k] = cval(&cs[k]);
        double pk;
        const double s = refine(y, 2 * R + 1, lrint(pred) - R, 1, &pk);
        C->off[pr] = C->off[pl] + s;
        printf("calib: %s at %.2f columns right of %s (stage positions say %.2f), correlation %.3f over %d frames\n", A->p[pr].name, s, A->p[pl].name,
               pred, pk, used);
        /* per row band: the peak over (row shift, column shift), each refined by a parabola; then column = s0 + shear (v - vc) and the
           mean row shift, weighted by the peak correlation */
        double sw = 0, sv = 0, svv = 0, ss = 0, svs = 0, sdy = 0;
        printf("calib: %s per band of %d rows (row: column shift, row shift, correlation):", A->p[pr].name, bh);
        for (int bb = 0; bb < NB; bb++) {
            double z[(2 * DY + 1) * (2 * R + 1)];
            int bi = 0;
            for (int i = 0; i < (2 * DY + 1) * (2 * R + 1); i++)
                if ((z[i] = cval(&c2[(size_t)bb * (2 * DY + 1) * (2 * R + 1) + i])) > z[bi]) bi = i;
            const int iy = bi / (2 * R + 1), ix = bi % (2 * R + 1);
            double col[2 * R + 1], row[2 * DY + 1], p1, p2;
            for (int i = 0; i <= 2 * R; i++) col[i] = z[iy * (2 * R + 1) + i];
            for (int i = 0; i <= 2 * DY; i++) row[i] = z[i * (2 * R + 1) + ix];
            const double sb = refine(col, 2 * R + 1, lrint(pred) - R, 1, &p1), db = refine(row, 2 * DY + 1, -DY, 1, &p2);
            const double v = 50 + DY + (bb + 0.5) * bh - 0.5 * (H - 1), w = p1 > 0 ? p1 * p1 : 0;
            printf(" %.0f: %.3f %+.3f %.3f", v + 0.5 * (H - 1), sb, db, p1);
            sw += w, sv += w * v, svv += w * v * v, ss += w * sb, svs += w * v * sb, sdy += w * db;
        }
        free(c2);
        const double den = sw * svv - sv * sv;
        if (sw > 0 && den > 0) {
            const double sh = (sw * svs - sv * ss) / den, s0 = (ss - sh * sv) / sw;
            C->off[pr] = C->off[pl] + s0, C->shear[pr] = C->shear[pl] + sh, C->roff[pr] = C->roff[pl] + sdy / sw;
            printf("\ncalib: %s at %.3f columns right of %s at the middle row, shear %.3e columns per row (%.2f over the height), row offset %+.3f\n",
                   A->p[pr].name, s0, A->p[pl].name, sh, sh * H, sdy / sw);
        } else printf("\n");
    }
    /* 2. axis: frames half a turn apart in the part with the axis (the rightmost part: half acquisition with the axis near its right edge) */
    {
        const int pa = order[A->np - 1];
        const acq_scan *S = acq_find(&A->p[pa], ACQ_PROJ, cal_j0 >= 0 ? sidx : 0);
        int turn = 0;   /* frames per turn (a helix may have many turns: half a turn, not half the scan) */
        while (turn + 1 < S->n && S->ang[turn + 1] - S->ang[0] < 360 - 1e-3) turn++;
        turn++;
        const int half = (S->helical ? turn : S->n) / 2 / fpf;   /* files half a turn apart, frame 0 of each */
        /* candidate axis columns within the part (step 0.5: integer mirror indices): the right half where parts are stitched (the axis
           near the right edge), anywhere but the edges for a single part (PHerc1756p's det4: axis ~300 px off centre) */
        const double lo = A->np > 1 ? W / 2.0 : 16, hi = W - 1 - 16;
        const int rstep = A->np > 1 ? 2 : 8, ustep = A->np > 1 ? 1 : 4;   /* a single 5040-wide part: subsampled (still ~10^5 pairs) */
        const int nc = (int)((hi - lo) * 2) + 1;
        double *y = xcalloc((size_t)nc, sizeof *y);
        for (int q = 0; q < pairs; q++) {
            const int j = (cal_j0 >= 0 ? cal_j0 : 0) + (int)((long)q * half / pairs);
            float *a = frame0(P, A, pa, S, j), *b = frame0(P, A, pa, S, j + half);
            if (!a || !b) { free(a), free(b), free(y); return -1; }
            /* a helix moves the stage between the two: a's row r is b's row r + sh (calib step 3's convention, the pixel size's scale) */
            const double dz = S->helical ? S->z[(size_t)j * fpf] - S->z[(size_t)(j + half) * fpf] : 0;
            const int sh = (int)lrint(dz * 1000.0 / A->p[pa].pix_um);
            for (int k = 0; k < nc; k++) {
                const int c2 = (int)lrint(2 * lo) + k;   /* 2c */
                corr c = {0};
                for (int r = 50; r < H - 50; r += rstep)
                    if (r + sh >= 0 && r + sh < H)
                        for (int u = c2 - (W - 1); u < W; u += ustep)
                            if (u >= 0 && c2 - u < W && c2 - u >= 0) cadd(&c, a[(size_t)r * W + u], b[(size_t)(r + sh) * W + c2 - u]);
                y[k] += c.n > 1000 ? cval(&c) / pairs : 0;
            }
            free(a), free(b);
        }
        double pk;
        const double c2 = refine(y, nc, lrint(2 * lo), 1, &pk);
        C->axis = C->off[pa] + c2 / 2;
        printf("calib: axis at column %.2f of %s, %.2f on the stitched detector, correlation %.3f\n", c2 / 2, A->p[pa].name, C->axis, pk);
        /* the part with the axis is the reference: shearing it would tilt the axis on the stitched detector (PHerc0306B outer box,
           tangential split-half S/N at 0.08-0.13 cyc/px: 30.3 -> 24.5 with HA sheared) */
        const double sh0 = C->shear[pa], ro0 = C->roff[pa];
        for (int p = 0; p < A->np; p++) C->shear[p] -= sh0, C->roff[p] -= ro0;
        free(y);
    }
    /* 3. rows per mm: helix frames one turn apart */
    {
        const acq_scan *S = nullptr;
        for (int s = 0; s < A->p[0].ns; s++)
            if (A->p[0].sc[s].kind == ACQ_PROJ && A->p[0].sc[s].helical) S = &A->p[0].sc[s];
        C->rows_per_mm = 1000.0 / A->p[0].pix_um;
        if (S) {
            double num = 0, den = 0, pkmin = 1;
            const int nfile = S->n / fpf;
            int turn = 0;   /* frames per turn: the angle advances by 360 degrees */
            while (turn + 1 < S->n && S->ang[turn + 1] - S->ang[0] < 360 - 1e-3) turn++;
            turn++;
            const int tf = turn / fpf;
            for (int q = 0; q < pairs && tf > 0; q++) {
                const int j = cal_j0 >= 0 ? cal_j0 + (int)((long)q * (cal_j1 - cal_j0 - tf > 1 ? cal_j1 - cal_j0 - tf : 1) / pairs)
                                          : nfile / 4 + (int)((long)q * (nfile / 2 - tf > 1 ? nfile / 2 - tf : 1) / pairs);   /* the middle of the helix */
                const double dz = S->z[(size_t)j * fpf] - S->z[(size_t)(j + tf) * fpf];   /* stage moves: rows move by dz * rows/mm */
                const double pred = fabs(dz) * C->rows_per_mm;   /* dz > 0: features move down the detector, dz < 0: up */
                enum { R = 15 };
                double y[2 * R + 1];
                float *a = frame0(P, A, 0, S, j), *b = frame0(P, A, 0, S, j + tf);
                if (!a || !b) { free(a), free(b); return -1; }
                for (int k = 0; k <= 2 * R; k++) {
                    const int s = (int)lrint(pred) - R + k;
                    corr c = {0};
                    for (int r = 0; r + s < H; r++)   /* stage down: a's row r is b's row r + s; up: b's row r is a's row r + s */
                        for (int u = 40; u < W - 40; u += 2)
                            cadd(&c, dz > 0 ? a[(size_t)r * W + u] : a[(size_t)(r + s) * W + u], dz > 0 ? b[(size_t)(r + s) * W + u] : b[(size_t)r * W + u]);
                    y[k] = cval(&c);
                }
                free(a), free(b);
                double pk;
                const double s = refine(y, 2 * R + 1, lrint(pred) - R, 1, &pk);
                num += s * fabs(dz), den += dz * dz, pkmin = fmin(pkmin, pk);
            }
            if (den > 0) C->rows_per_mm = num / den;
            printf("calib: %.4f rows per mm of stage z (the pixel size says %.4f), lowest correlation %.3f\n", C->rows_per_mm, 1000.0 / A->p[0].pix_um, pkmin);
        }
    }
    return 0;
}

int calib_write(const char *path, const acq *A, const calib *C)
{
    char b[4096];
    int n = 0;
    for (int p = 0; p < A->np; p++) n += snprintf(b + n, sizeof b - n, "offset %s %.4f\n", A->p[p].name, C->off[p]);
    for (int p = 0; p < A->np; p++)
        if (C->shear[p] != 0 || C->roff[p] != 0)   /* measured, kept as a comment: applying them gave no gain (RESULTS, villa idea 1) */
            n += snprintf(b + n, sizeof b - n, "%sshear %s %.4e\n%srowoff %s %.4f\n", C->apply ? "" : "# ", A->p[p].name, C->shear[p], C->apply ? "" : "# ",
                          A->p[p].name, C->roff[p]);
    n += snprintf(b + n, sizeof b - n, "axis %.4f\nrows_per_mm %.6f\n", C->axis, C->rows_per_mm);
    if (C->rowtime != 0) n += snprintf(b + n, sizeof b - n, "row_time %.4e\n", C->rowtime);
    return write_all(path, b, (size_t)n);
}

int calib_read(const char *path, const acq *A, calib *C)
{
    size_t n;
    char *b = (char *)read_all(path, &n);
    if (!b) return -1;
    memset(C, 0, sizeof *C);
    C->np = A->np;
    int got = 0, moved = 0;
    for (char *l = strtok(b, "\n"); l; l = strtok(nullptr, "\n")) {
        char k[64], nm[64];
        double v;
        if (sscanf(l, "offset %63s %lf", nm, &v) == 2) {
            for (int p = 0; p < A->np; p++)
                if (!strcmp(A->p[p].name, nm)) C->off[p] = v, got |= 1 << p;
        } else if (sscanf(l, "shear %63s %lf", nm, &v) == 2 || sscanf(l, "rowoff %63s %lf", nm, &v) == 2) {
            for (int p = 0; p < A->np; p++)
                if (!strcmp(A->p[p].name, nm)) *(l[0] == 's' ? &C->shear[p] : &C->roff[p]) = v;
        } else if (!strncmp(l, "warp_", 5)) {
            double c[10];
            char ax;
            if (sscanf(l, "warp_%c %63s %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf", &ax, nm, c, c + 1, c + 2, c + 3, c + 4, c + 5, c + 6, c + 7, c + 8, c + 9) != 12 ||
                (ax != 'u' && ax != 'v')) return fprintf(stderr, "calib: bad line %s\n", l), free(b), -1;
            for (int p = 0; p < A->np; p++)
                if (!strcmp(A->p[p].name, nm)) memcpy(ax == 'u' ? C->wu[p] : C->wv[p], c, sizeof c), C->warp = 1;
        } else if (!strncmp(l, "move ", 5)) {
            double c[5] = {0};
            const int m = sscanf(l, "move %63s %lf %lf %lf %lf %lf", nm, c, c + 1, c + 2, c + 3, c + 4);
            if (m == 4) c[3] = c[2], c[2] = c[1], c[1] = c[0], c[0] = 0;
            for (int p = 0; p < A->np; p++)
                if (!strcmp(A->p[p].name, nm)) {
                    const int n1 = C->nmv[p];
                    if ((m != 4 && m != 6) || n1 == PREP_MAXKNOT || (n1 && c[0] <= C->mv[p][n1 - 1][0])) return fprintf(stderr, "calib: bad line %s\n", l), free(b), -1;
                    memcpy(C->mv[p][C->nmv[p]++], c, sizeof c), moved = 1;
                }
        } else if (sscanf(l, "%63s %lf", k, &v) == 2) {
            if (!strcmp(k, "axis")) C->axis = v, got |= 1 << 8;
            if (!strcmp(k, "rows_per_mm")) C->rows_per_mm = v, got |= 1 << 9;
            if (!strcmp(k, "row_time")) C->rowtime = v;
        }
    }
    free(b);
    if (moved && !C->warp) return fprintf(stderr, "calib: move lines need the warp lines\n"), -1;
    return got == ((1 << A->np) - 1 | 3 << 8) ? 0 : -1;
}

static int cmd_calib(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "out", "pairs", "shear", "files", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR [--cache DIR] [--out calib.txt] [--pairs 16] [--shear 0|1] [--files J0,J1]") || !dir) return 2;
    acq A;
    prep P;
    calib C;
    if (acq_open(dir, &A) || prep_open(&P, &A, opt_s(&o, "cache", nullptr))) return 1;
    const char *fl = opt_s(&o, "files", nullptr);
    if (fl && sscanf(fl, "%d,%d", &cal_j0, &cal_j1) != 2) return 2;
    const double t0 = now_s();
    int rc = calib_measure(&A, &P, &C, (int)opt_i(&o, "pairs", 16));
    printf("calib: %.1f s\n", now_s() - t0);
    C.apply = (int)opt_i(&o, "shear", 0);
    if (!rc && out) rc = calib_write(out, &A, &C);
    prep_free(&P), acq_free(&A);
    return rc != 0;
}
RECON_CMD(calib, cmd_calib, "measure part offsets, the axis and rows per mm from the projections: calib --scroll DIR [--cache DIR] [--out FILE] [--pairs N]");
