#include "prep.h"
#include "recon.h"
#include "upc.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---------------- darks and flats ---------------- */
typedef struct { const acq_part *A; const acq_scan *S; int nfile; double *sum; pthread_mutex_t mu; int bad; } meanjob;
static void mean_file(void *u, int64_t k)
{
    meanjob *J = u;
    char p[1200];
    acq_file(J->A, J->S, (int)k, p, sizeof p);
    upc_frames F;
    if (upc_read(p, &F, 0, 0, 0)) {
        fprintf(stderr, "prep: cannot read %s\n", p);
        J->bad = 1;
        return;
    }
    const size_t N = (size_t)F.H * F.W;
    double *s = xcalloc(N, sizeof *s);
    for (int f = 0; f < F.n; f++)
        for (size_t i = 0; i < N; i++) s[i] += F.f[(size_t)f * N + i];
    pthread_mutex_lock(&J->mu);
    for (size_t i = 0; i < N; i++) J->sum[i] += s[i];
    pthread_mutex_unlock(&J->mu);
    free(s), free(F.f);
}
/* mean frame of a series */
static float *series_mean(const acq_part *A, const acq_scan *S, const char *cache, const char *tag)
{
    const size_t N = (size_t)A->H * A->W;
    char cp[1200] = "";
    if (cache) {   /* a compressed array (zf); caches written before as raw float32 (.f32) are still read */
        snprintf(cp, sizeof cp, "%s/%s_scan%d_%s.f32", cache, A->name, S->id, tag);
        size_t n;
        uint8_t *b = read_all(cp, &n);
        if (b && n == N * 4) return (float *)b;
        free(b);
        snprintf(cp, sizeof cp, "%s/%s_scan%d_%s.zarr", cache, A->name, S->id, tag);
        int64_t s[2];
        float *m = access(cp, F_OK) ? nullptr : zf_read(cp, "<f4", 2, s);
        if (m && s[0] == A->H && s[1] == A->W) return m;
        free(m);
    }
    meanjob J = {A, S, (S->n + A->fpf - 1) / A->fpf, xcalloc(N, sizeof(double)), PTHREAD_MUTEX_INITIALIZER, 0};
    par_for(J.nfile, mean_file, &J);
    float *m = nullptr;
    if (!J.bad) {
        m = xmalloc(N * 4);
        for (size_t i = 0; i < N; i++) m[i] = (float)(J.sum[i] / S->n);
        if (cache && zf_write(cp, "<f4", 2, (const int64_t[]){A->H, A->W}, nullptr, m, nullptr)) fprintf(stderr, "prep: cannot write the cache %s\n", cp);
    }
    free(J.sum);
    return m;
}

static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

double prep_flat_step(const float *f0, const float *f1, int H, int W)
{
    enum { B = 8, D = 3, E = 5 };   /* block, step in blocks (24 px), blocks left out at the detector's edges */
    const int h = H / B, w = W / B;
    if (h < 2 * E + D + 2 || w < 2 * E + D + 2) return 0;
    const size_t N = (size_t)h * w;
    double *a = xcalloc(N, sizeof *a), *b = xcalloc(N, sizeof *b), *s = xmalloc(sizeof(double) * 2 * N), m = 0;
    for (int r = 0; r < h * B; r++)
        for (int c = 0; c < w * B; c++) a[(size_t)(r / B) * w + c / B] += f0[(size_t)r * W + c], b[(size_t)(r / B) * w + c / B] += f1[(size_t)r * W + c];
    for (size_t i = 0; i < N; i++) m += a[i] / (double)N;
    for (size_t i = 0; i < N; i++) b[i] = a[i] > 0.1 * m && b[i] > 0.01 * m ? -log(b[i] / a[i]) : 1e9;   /* 1e9: hardly lit, left out */
    size_t n = 0;
    for (int r = E; r < h - E; r++)
        for (int c = E; c < w - E; c++) {
            const double v = b[(size_t)r * w + c];
            if (v > 1e8) continue;
            if (c + D < w - E && b[(size_t)r * w + c + D] < 1e8) s[n++] = fabs(b[(size_t)r * w + c + D] - v);
            if (r + D < h - E && b[(size_t)(r + D) * w + c] < 1e8) s[n++] = fabs(b[(size_t)(r + D) * w + c] - v);
        }
    double q = 0;
    if (n) qsort(s, n, sizeof *s, cmpd), q = s[(size_t)(0.999 * (double)(n - 1))];
    free(a), free(b), free(s);
    return q;
}

int test_flat_step(void)
{
    enum { H = 400, W = 600 };
    float *a = xmalloc(sizeof(float) * H * W), *b = xmalloc(sizeof(float) * H * W);
    unsigned s = 1;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            const double g = 3000 * (1 - 0.3 * hypot(r - 200, c - 300) / 360);   /* a beam profile, 0.3 % noise, the end flat 4 % weaker overall */
            s = s * 1103515245u + 12345u, a[r * W + c] = (float)(g * (1 + 0.003 * ((s >> 16 & 1023) / 511.5 - 1)));
            s = s * 1103515245u + 12345u, b[r * W + c] = (float)(0.96 * g * (1 + 0.003 * ((s >> 16 & 1023) / 511.5 - 1)));
        }
    const double q0 = prep_flat_step(a, b, H, W);
    for (int r = 0; r < H; r++)
        for (int c = 250 - r / 3; c < 300 - r / 3; c++) b[r * W + c] *= 0.97f;   /* a slanted strip 3 % darker in the end flat */
    const double q1 = prep_flat_step(a, b, H, W);
    free(a), free(b);
    if (!(q0 < 2e-3) || !(q1 > 0.02 && q1 < 0.045)) return printf("flat step %.2e clean, %.2e with a strip\n", q0, q1), 1;
    return 0;
}
RECON_TEST(flat_step);

int prep_open(prep *P, const acq *A, const char *cache)
{
    memset(P, 0, sizeof *P);
    P->np = A->np, P->H = A->p[0].H, P->W = A->p[0].W, P->flatw = -1;
    double ymax = -1e30;
    for (int p = 0; p < A->np; p++) {
        if (A->p[p].H != P->H || A->p[p].W != P->W) return fprintf(stderr, "prep: parts of different detector sizes\n"), -1;
        ymax = fmax(ymax, A->p[p].yrot);
    }
    /* stitched columns from the lateral stage positions (larger yrot = further left on the detector, as measured on PHerc0306B);
       prep_measure_offsets refines them from the data */
    double omax = 0;
    for (int p = 0; p < A->np; p++) P->off[p] = (ymax - A->p[p].yrot) * 1000.0 / A->p[p].pix_um, omax = fmax(omax, P->off[p]);
    P->Wst = (int)ceil(omax) + P->W;
    for (int p = 0; p < A->np; p++) {
        const acq_part *Q = &A->p[p];
        const acq_scan *d = acq_find(Q, ACQ_DARK, 0), *f0 = acq_find(Q, ACQ_FLAT, 0), *f1 = acq_find(Q, ACQ_FLAT, 1);
        if (!d || !f0) return fprintf(stderr, "prep: %s has no darks or no flats\n", Q->name), -1;
        P->dark[p] = series_mean(Q, d, cache, "dark");
        P->flat0[p] = series_mean(Q, f0, cache, "flat");
        P->flat1[p] = f1 != f0 ? series_mean(Q, f1, cache, "flat") : nullptr;
        if (!P->dark[p] || !P->flat0[p] || (f1 != f0 && !P->flat1[p])) return -1;
        const size_t N = (size_t)P->H * P->W;
        for (size_t i = 0; i < N; i++) P->flat0[p][i] -= P->dark[p][i];
        if (P->flat1[p])
            for (size_t i = 0; i < N; i++) P->flat1[p][i] -= P->dark[p][i];
        P->tf0[p] = f0->tmid, P->tf1[p] = f1->tmid;
        if (cache) {   /* the pixels' own offsets (recon rings): the flats take them up */
            char rp[1200];
            snprintf(rp, sizeof rp, "%s/rings_%s.zarr", cache, Q->name);
            int64_t s[2];
            float *g = access(rp, F_OK) ? nullptr : zf_read(rp, "<f4", 2, s);
            if (g && (s[0] != P->H || s[1] != P->W)) return free(g), fprintf(stderr, "prep: %s is of another detector\n", rp), -1;
            for (size_t i = 0; g && i < N; i++) {
                const float e = expf(-g[i]);
                P->flat0[p][i] *= e;
                if (P->flat1[p]) P->flat1[p][i] *= e;
            }
            if (g) printf("prep: part %s: rings from %s\n", Q->name, rp);
            free(g);
        }
    }
    if (cache) {   /* the flat state of this scan (0 .. 1, or -1: in time), for every command: calib, geom and stripes as well as the volumes */
        char fw[1200];
        snprintf(fw, sizeof fw, "%s/flatw.txt", cache);
        FILE *f = fopen(fw, "r");
        if (f) {
            if (fscanf(f, "%lf", &P->flatw) != 1) P->flatw = -1;
            fclose(f);
        }
    }
    for (int p = 0; p < A->np; p++) {
        if (!P->flat1[p]) continue;
        const double q = prep_flat_step(P->flat0[p], P->flat1[p], P->H, P->W);
        if (q > PREP_FLATSTEP)
            fprintf(stderr, "WARNING: flats of part %s: the ones before and after the scan differ by steps of %.1f %% (good pairs: 0.1 to 0.3 %%). Something stood in the beam in one of them, or the beam changed: "
                    "blending them leaves broad ring bands. Look at both; use the good one alone (0 = before, 1 = after, in <cache>/flatw.txt, before calib and stripes).%s\n",
                    A->p[p].name, 100 * q, P->flatw >= 0 ? " flatw.txt is set." : "");
        else printf("prep: flats of part %s before and after the scan agree (steps %.2f %%)\n", A->p[p].name, 100 * q);
    }
    prep_phase_params(P, &A->p[0], 0, 0, 0);
    return 0;
}

void prep_free(prep *P)
{
    for (int p = 0; p < P->np; p++) free(P->dark[p]), free(P->flat0[p]), free(P->flat1[p]);
    free(P->ukern), free(P->sld_S);
    memset(P, 0, sizeof *P);
}

void prep_phase_params(prep *P, const acq_part *A0, double delta_beta, double usigma, double ucoef)
{
    P->delta_beta = delta_beta, P->usigma = usigma, P->ucoef = ucoef;
    const double lambda_um = 1.23984199e-3 / A0->energy_kev;
    P->alpha = delta_beta > 0 ? delta_beta * lambda_um * A0->eff_dist_mm * 1000.0 * M_PI / (A0->pix_um * A0->pix_um) : 0;
    /* the filter's real-space kernel decays as exp(-r / l), l = sqrt(alpha) / (2 pi): 12 l leaves e^-12 */
    P->pm = P->alpha > 0 ? (int)ceil(12 * sqrt(P->alpha) / (2 * M_PI)) + 1 : 0;
    free(P->ukern), P->ukern = nullptr, P->ur = 0;
    if (ucoef != 0 && usigma > 0) {   /* the Gaussian of silx / nabu: radius ceil(4 sigma), normalised */
        P->ur = (int)ceil(4 * usigma);
        P->ukern = xmalloc(sizeof(float) * (2 * P->ur + 1));
        double s = 0;
        for (int i = -P->ur; i <= P->ur; i++) s += exp(-0.5 * i * i / (usigma * usigma));
        for (int i = -P->ur; i <= P->ur; i++) P->ukern[i + P->ur] = (float)(exp(-0.5 * i * i / (usigma * usigma)) / s);
    }
}

double prep_flat_w(const prep *P, int p, double t)
{
    double w1 = P->flat1[p] && P->tf1[p] > P->tf0[p] ? (t - P->tf0[p]) / (P->tf1[p] - P->tf0[p]) : 0;
    w1 = fmin(fmax(w1, 0), 1);
    if (P->flatw >= 0 && P->flat1[p]) w1 = P->flatw;
    return w1;
}

void prep_flat(const prep *P, int p, double t, int a0, int a1, float *raw)
{
    const int W = P->W;
    const double w1 = prep_flat_w(P, p, t);
    const float a = (float)(1 - w1), b = (float)w1;
    for (int r = a0; r < a1; r++) {
        const float *d = P->dark[p] + (size_t)r * W, *f0 = P->flat0[p] + (size_t)r * W, *f1 = P->flat1[p] ? P->flat1[p] + (size_t)r * W : f0;
        float *x = raw + (size_t)(r - a0) * W;
        for (int u = 0; u < W; u++) {
            const float fl = a * f0[u] + b * f1[u];
            x[u] = fl > 1 ? (x[u] - d[u]) / fl : 1.0f;
        }
    }
}

static void fft2(fft_plan *px, fft_plan *py, cf *x, int ny, int nx, cf *w, cf *col, int inv);

/* the glare of a dark-subtracted frame m (H x W) into g (H x W) */
static void sld_glare(const prep *P, const float *m, float *g)
{
    const int H = P->H, W = P->W, b = P->sld_bin, rows = P->sld_rows, cols = P->sld_cols, ph = P->sld_ph, pw = P->sld_pw;
    const int ty = (ph - rows) / 2, tx = (pw - cols) / 2;
    float *cell = xcalloc((size_t)rows * cols, sizeof(float));
    for (int i = 0; i < rows; i++) {
        const int r0 = i * b, r1 = r0 + b < H ? r0 + b : H;
        for (int j = 0; j < cols; j++) {
            const int c0 = j * b, c1 = c0 + b < W ? c0 + b : W;
            double s = 0;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1; c++) s += m[(size_t)r * W + c];
            cell[(size_t)i * cols + j] = (float)(s / ((r1 - r0) * (c1 - c0)));
        }
    }
    cf *x = xmalloc(sizeof(cf) * (size_t)ph * pw), *w = xmalloc(sizeof(cf) * (size_t)(ph > pw ? ph : pw)), *col = xmalloc(sizeof(cf) * (size_t)ph);
    for (int r = 0; r < ph; r++) {   /* beyond the detector: its edge values */
        int sr = r - ty;
        sr = sr < 0 ? 0 : sr >= rows ? rows - 1 : sr;
        for (int c = 0; c < pw; c++) {
            int sc = c - tx;
            sc = sc < 0 ? 0 : sc >= cols ? cols - 1 : sc;
            x[(size_t)r * pw + c] = cell[(size_t)sr * cols + sc];
        }
    }
    fft_plan *px = fft_plan_new(pw), *py = fft_plan_new(ph);
    fft2(px, py, x, ph, pw, w, col, 0);
    const float sc = 1.0f / ((float)ph * pw);
    for (size_t i = 0; i < (size_t)ph * pw; i++) x[i] *= P->sld_S[i] * sc;
    fft2(px, py, x, ph, pw, w, col, 1);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) cell[(size_t)i * cols + j] = crealf(x[(size_t)(i + ty) * pw + j + tx]);
    fft_plan_free(px), fft_plan_free(py), free(x), free(w), free(col);
    const float ib = 1.0f / b;
    for (int r = 0; r < H; r++) {   /* bilinear, cell (i, j) centred on detector row (i + 1/2) b - 1/2 */
        float y = (r + 0.5f) * ib - 0.5f;
        y = y < 0 ? 0 : y > rows - 1 ? (float)(rows - 1) : y;
        const int i0 = (int)y, i1 = i0 + 1 < rows ? i0 + 1 : i0;
        const float fy = y - i0;
        for (int c = 0; c < W; c++) {
            float xx = (c + 0.5f) * ib - 0.5f;
            xx = xx < 0 ? 0 : xx > cols - 1 ? (float)(cols - 1) : xx;
            const int j0 = (int)xx, j1 = j0 + 1 < cols ? j0 + 1 : j0;
            const float fx = xx - j0;
            const float *a = cell + (size_t)i0 * cols, *bb = cell + (size_t)i1 * cols;
            g[(size_t)r * W + c] = (1 - fy) * ((1 - fx) * a[j0] + fx * a[j1]) + fy * ((1 - fx) * bb[j0] + fx * bb[j1]);
        }
    }
    free(cell);
}

void prep_sld(prep *P, double f, double l, int bin)
{
    free(P->sld_S), P->sld_S = nullptr, P->sld_f = 0;
    if (!(f > 0) || !(l >= 1) || bin < 1) return;
    P->sld_f = f, P->sld_l = l, P->sld_bin = bin;
    P->sld_rows = (P->H + bin - 1) / bin, P->sld_cols = (P->W + bin - 1) / bin;
    const int pad = (int)ceil(3.0 * l / bin), ph = fft_good(P->sld_rows + 2 * pad), pw = fft_good(P->sld_cols + 2 * pad);
    P->sld_ph = ph, P->sld_pw = pw;
    /* the detector-pixel tail coupled between two bin x bin cells (the triangle (b - |u|)(b - |v|) / b^2), then unit sum */
    double *t = xmalloc(sizeof(double) * (size_t)ph * pw), sum = 0;
    for (int i = 0; i < ph; i++) {
        const int dy = i <= ph / 2 ? i : i - ph;
        for (int j = 0; j < pw; j++) {
            const int dx = j <= pw / 2 ? j : j - pw;
            double s = 0;
            for (int u = -(bin - 1); u < bin; u++)
                for (int v = -(bin - 1); v < bin; v++) {
                    const double r = hypot((double)dy * bin + u, (double)dx * bin + v);
                    if (r > 0) s += (bin - abs(u)) * (bin - abs(v)) * exp(-r / l) / r;
                }
            t[(size_t)i * pw + j] = s, sum += s;
        }
    }
    cf *x = xmalloc(sizeof(cf) * (size_t)ph * pw), *w = xmalloc(sizeof(cf) * (size_t)(ph > pw ? ph : pw)), *col = xmalloc(sizeof(cf) * (size_t)ph);
    for (size_t i = 0; i < (size_t)ph * pw; i++) x[i] = (float)(t[i] / sum);
    fft_plan *px = fft_plan_new(pw), *py = fft_plan_new(ph);
    fft2(px, py, x, ph, pw, w, col, 0);
    P->sld_S = xmalloc(sizeof(float) * (size_t)ph * pw);
    for (size_t i = 0; i < (size_t)ph * pw; i++) {   /* t is even: its transform is real */
        const double T = crealf(x[i]);
        P->sld_S[i] = (float)(f * T / (1 + f * T));
    }
    fft_plan_free(px), fft_plan_free(py), free(x), free(w), free(col), free(t);
    /* the flats (dark subtracted already) */
    float *g = xmalloc(sizeof(float) * (size_t)P->H * P->W);
    for (int p = 0; p < P->np; p++)
        for (int k = 0; k < 2; k++) {
            float *fl = k ? P->flat1[p] : P->flat0[p];
            if (!fl) continue;
            sld_glare(P, fl, g);
            for (size_t i = 0; i < (size_t)P->H * P->W; i++) fl[i] -= g[i];
        }
    free(g);
}

void prep_sld_map(const prep *P, int p, const float *raw, float *g)
{
    const size_t N = (size_t)P->H * P->W;
    float *m = xmalloc(sizeof(float) * N);
    for (size_t i = 0; i < N; i++) m[i] = raw[i] - P->dark[p][i];
    sld_glare(P, m, g);
    free(m);
}

void prep_sld_frame(const prep *P, int p, float *raw)
{
    if (!(P->sld_f > 0)) return;
    const size_t N = (size_t)P->H * P->W;
    float *m = xmalloc(sizeof(float) * N), *g = xmalloc(sizeof(float) * N);
    for (size_t i = 0; i < N; i++) m[i] = raw[i] - P->dark[p][i];
    sld_glare(P, m, g);
    for (size_t i = 0; i < N; i++) raw[i] -= g[i];
    free(m), free(g);
}

/* Catmull-Rom cubic at fractional position x of a row (clamped at the ends) */
static inline float cubic(const float *r, int n, double x)
{
    int i = (int)floor(x);
    const float t = (float)(x - i);
    float p[4];
    for (int k = 0; k < 4; k++) {   /* beyond the ends: linear extrapolation from the two end samples */
        const int j = i - 1 + k;
        p[k] = j < 0 ? r[0] + j * (r[1] - r[0]) : j >= n ? r[n - 1] + (j - n + 1) * (r[n - 1] - r[n - 2]) : r[j];
    }
    return p[1] + 0.5f * t * (p[2] - p[0] + t * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])));
}

void prep_warp_at(const prep *P, int p, double x, double v, double *su, double *sv)
{
    const double a = (x - 0.5 * (P->W - 1)) / (0.5 * P->W), b = (v - 0.5 * (P->H - 1)) / (0.5 * P->W);
    const double E[10] = {1, a, b, a * a, a * b, b * b, a * a * a, a * a * b, a * b * b, b * b * b};
    double du = 0, dv = 0;
    for (int i = 0; i < 10; i++) du += P->wu[p][i] * E[i], dv += P->wv[p][i] * E[i];
    *su = x + du, *sv = v + dv;
}

void prep_move(const prep *P, int p, double deg, double *du, double *dv)
{
    const int n = P->nmv[p];
    *du = *dv = 0;
    if (!n) return;
    const double (*K)[5] = P->mv[p];
    int i = 0;
    while (i < n - 1 && deg >= K[i + 1][0]) i++;
    const int j = i < n - 1 ? i + 1 : i;
    double t = j > i ? (deg - K[i][0]) / (K[j][0] - K[i][0]) : 0, c[5];
    t = fmax(fmin(t, 1), 0);
    for (int k = 1; k < 5; k++) c[k] = K[i][k] + t * (K[j][k] - K[i][k]);
    *du = c[1] + c[2] * cos(deg * M_PI / 180) + c[3] * sin(deg * M_PI / 180), *dv = c[4];
}

void prep_set_warp(prep *P, const double (*wu)[10], const double (*wv)[10])
{
    double m = 0;
    memcpy(P->wu, wu, sizeof P->wu), memcpy(P->wv, wv, sizeof P->wv);
    for (int p = 0; p < P->np; p++)
        for (int i = 0; i <= 16; i++)
            for (int j = 0; j <= 16; j++) {
                double su, sv;
                const double v = (P->H - 1) * j / 16.0;
                prep_warp_at(P, p, (P->W - 1) * i / 16.0, v, &su, &sv);
                m = fmax(m, fabs(sv - v));
            }
    double mr = 0;
    for (int p = 0; p < P->np; p++)
        for (int i = 0; i < P->nmv[p]; i++) mr = fmax(mr, fabs(P->mv[p][i][4]));
    P->warp = 1, P->wm = (int)ceil(m + mr) + 2;
}

/* the warp undone while stitching: bicubic (Keys) from each part, clamped at its edges and the band's ends */
static void stitch_warp(const prep *P, const float *const *parts, int a0, int nr, const double *mv, float *out)
{
    const int W = P->W, Ws = P->Wst;
    for (int r = 0; r < nr; r++)
        for (int U = 0; U < Ws; U++) {
            double wsum = 0, s = 0;
            for (int p = 0; p < P->np; p++) {
                const double x = U - P->off[p];
                if (x < -1e-6 || x > W - 1 + 1e-6) continue;
                double su, sv, y = 0;
                prep_warp_at(P, p, x, a0 + r, &su, &sv);
                if (mv) su += mv[p], sv += mv[ACQ_MAXPART + p];
                su = fmax(fmin(su, W - 1), 0), sv = fmax(fmin(sv - a0, nr - 1), 0);
                const int iu = (int)floor(su), iv = (int)floor(sv);
                const double fu = su - iu, fv = sv - iv;
                const double ku[4] = {0.5 * fu * (fu * (2 - fu) - 1), 1 + 0.5 * fu * fu * (3 * fu - 5), 0.5 * fu * (fu * (4 - 3 * fu) + 1), 0.5 * fu * fu * (fu - 1)};
                const double kv[4] = {0.5 * fv * (fv * (2 - fv) - 1), 1 + 0.5 * fv * fv * (3 * fv - 5), 0.5 * fv * (fv * (4 - 3 * fv) + 1), 0.5 * fv * fv * (fv - 1)};
                for (int j = 0; j < 4; j++) {
                    const int jj = iv - 1 + j < 0 ? 0 : iv - 1 + j >= nr ? nr - 1 : iv - 1 + j;
                    const float *q = parts[p] + (size_t)jj * W;
                    for (int i = 0; i < 4; i++) y += kv[j] * ku[i] * q[iu - 1 + i < 0 ? 0 : iu - 1 + i >= W ? W - 1 : iu - 1 + i];
                }
                const double w = (fmax(fmin(x, W - 1 - x), 0) + 0.5) * (P->only && P->only != p + 1 ? 1e-6 : 1);
                s += w * y, wsum += w;
            }
            out[(size_t)r * Ws + U] = wsum > 0 ? (float)(s / wsum) : 1.0f;
        }
}

/* part p's rows moved by roff[p] (Catmull-Rom in v, clamped at the band's ends) and its columns by shear[p] per row */
static void stitch_general(const prep *P, const float *const *parts, int a0, int nr, float *out)
{
    const int W = P->W, Ws = P->Wst;
    const double vc = 0.5 * (P->H - 1);
    const float *src[ACQ_MAXPART];
    float *tmp[ACQ_MAXPART] = {0};
    for (int p = 0; p < P->np; p++) {
        src[p] = parts[p];
        if (P->roff[p] == 0) continue;
        tmp[p] = xmalloc(sizeof(float) * (size_t)nr * W);
        for (int r = 0; r < nr; r++) {
            const double x = r + P->roff[p];
            const int i = (int)floor(x);
            const float t = (float)(x - i);
            const float *q[4];
            for (int k = 0; k < 4; k++) {
                const int j = i - 1 + k;
                q[k] = parts[p] + (size_t)(j < 0 ? 0 : j >= nr ? nr - 1 : j) * W;
            }
            float *o = tmp[p] + (size_t)r * W;
            for (int u = 0; u < W; u++) {
                const float p0 = q[0][u], p1 = q[1][u], p2 = q[2][u], p3 = q[3][u];
                o[u] = p1 + 0.5f * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
            }
        }
        src[p] = tmp[p];
    }
    for (int r = 0; r < nr; r++) {
        const double dv = a0 + r - vc;
        for (int U = 0; U < Ws; U++) {
            double wsum = 0, s = 0;
            for (int p = 0; p < P->np; p++) {
                const double u = U - P->off[p] - P->shear[p] * dv;
                if (u < -1e-6 || u > W - 1 + 1e-6) continue;
                const double w = (fmax(fmin(u, W - 1 - u), 0) + 0.5) * (P->only && P->only != p + 1 ? 1e-6 : 1);
                const float *row = src[p] + (size_t)r * W;
                s += w * (fabs(u - rint(u)) < 1e-6 ? row[(int)rint(u) < 0 ? 0 : (int)rint(u) >= W ? W - 1 : (int)rint(u)] : cubic(row, W, u));
                wsum += w;
            }
            out[(size_t)r * Ws + U] = wsum > 0 ? (float)(s / wsum) : 1.0f;
        }
    }
    for (int p = 0; p < P->np; p++) free(tmp[p]);
}

void prep_stitch(const prep *P, const float *const *parts, int a0, int nr, const double *mv, float *out)
{
    const int W = P->W, Ws = P->Wst;
    if (P->warp) return stitch_warp(P, parts, a0, nr, mv, out);
    for (int p = 0; p < P->np; p++)
        if (P->shear[p] != 0 || P->roff[p] != 0) return stitch_general(P, parts, a0, nr, out);
    for (int U = 0; U < Ws; U++) {
        double wsum = 0, wp[ACQ_MAXPART] = {0}, up[ACQ_MAXPART];
        for (int p = 0; p < P->np; p++) {
            const double u = U - P->off[p];
            up[p] = u;
            if (u < -1e-6 || u > W - 1 + 1e-6) continue;
            wp[p] = (fmax(fmin(u, W - 1 - u), 0) + 0.5) * (P->only && P->only != p + 1 ? 1e-6 : 1);   /* distance to the part's own edge: linear blend over every overlap */
            wsum += wp[p];
        }
        for (int r = 0; r < nr; r++) {
            float v = 1;   /* no part: air */
            if (wsum > 0) {
                double s = 0;
                for (int p = 0; p < P->np; p++)
                    if (wp[p] > 0) {
                        const float *row = parts[p] + (size_t)r * W;
                        const double u = up[p];
                        const float x = fabs(u - rint(u)) < 1e-6 ? row[(int)rint(u) < 0 ? 0 : (int)rint(u) >= W ? W - 1 : (int)rint(u)] : cubic(row, W, u);
                        s += wp[p] * x;
                    }
                v = (float)(s / wsum);
            }
            out[(size_t)r * Ws + U] = v;
        }
    }
}

/* 2-D FFT of a ny x nx complex array in place (rows then columns) */
static void fft2(fft_plan *px, fft_plan *py, cf *x, int ny, int nx, cf *w, cf *col, int inv)
{
    for (int r = 0; r < ny; r++) fft_exec(px, x + (size_t)r * nx, w, inv);
    for (int c = 0; c < nx; c++) {
        for (int r = 0; r < ny; r++) col[r] = x[(size_t)r * nx + c];
        fft_exec(py, col, w, inv);
        for (int r = 0; r < ny; r++) x[(size_t)r * nx + c] = col[r];
    }
}

void prep_phase(const prep *P, const float *a, const float *b, int a0, int a1, int r0, int r1, float *oa, float *ob)
{
    const int Ws = P->Wst, nin = a1 - a0;
    float *pa = xmalloc(sizeof(float) * (size_t)nin * Ws), *pb = b ? xmalloc(sizeof(float) * (size_t)nin * Ws) : nullptr;
    if (P->alpha > 0) {
        const int ny = fft_good(nin + 2 * P->pm), nx = fft_good(Ws + 2 * P->pm), ty = (ny - nin) / 2, tx = (nx - Ws) / 2;
        fft_plan *px = fft_plan_new(nx), *py = fft_plan_new(ny);
        cf *x = xmalloc(sizeof(cf) * (size_t)ny * nx), *w = xmalloc(sizeof(cf) * (size_t)(nx > ny ? nx : ny)), *col = xmalloc(sizeof(cf) * (size_t)ny);
        for (int r = 0; r < ny; r++) {   /* edge padding */
            int sr = r - ty;
            sr = sr < 0 ? 0 : sr >= nin ? nin - 1 : sr;
            const float *ra = a + (size_t)sr * Ws, *rb = b ? b + (size_t)sr * Ws : nullptr;
            cf *xr = x + (size_t)r * nx;
            for (int c = 0; c < nx; c++) {
                int sc = c - tx;
                sc = sc < 0 ? 0 : sc >= Ws ? Ws - 1 : sc;
                xr[c] = ra[sc] + (rb ? rb[sc] : 0.0f) * I;
            }
        }
        fft2(px, py, x, ny, nx, w, col, 0);
        const float sc = 1.0f / ((float)nx * ny);
        for (int r = 0; r < ny; r++) {
            const double fy = (r <= ny / 2 ? r : r - ny) / (double)ny;
            for (int c = 0; c < nx; c++) {
                const double fx = (c <= nx / 2 ? c : c - nx) / (double)nx;
                x[(size_t)r * nx + c] *= (float)(1.0 / (1.0 + P->alpha * (fx * fx + fy * fy))) * sc;
            }
        }
        fft2(px, py, x, ny, nx, w, col, 1);
        for (int r = 0; r < nin; r++)
            for (int c = 0; c < Ws; c++) {
                const cf v = x[(size_t)(r + ty) * nx + c + tx];
                pa[(size_t)r * Ws + c] = crealf(v);
                if (pb) pb[(size_t)r * Ws + c] = cimagf(v);
            }
        free(x), free(w), free(col), fft_plan_free(px), fft_plan_free(py);
    } else {
        memcpy(pa, a, sizeof(float) * (size_t)nin * Ws);
        if (pb) memcpy(pb, b, sizeof(float) * (size_t)nin * Ws);
    }
    /* unsharp mask (1 + c) x - c G * x, separable, reflected at the held rows' and the detector's edges; then -log */
    const int ur = P->ur;
    float *tmp = xmalloc(sizeof(float) * (size_t)nin * Ws);
    for (int s = 0; s < 2; s++) {
        float *src = s ? pb : pa, *dst = s ? ob : oa;
        if (!src) continue;
        if (ur > 0) {
            for (int r = 0; r < nin; r++)   /* horizontal pass */
                for (int c = 0; c < Ws; c++) {
                    float acc = 0;
                    for (int k = -ur; k <= ur; k++) {
                        int cc = c + k;
                        cc = cc < 0 ? -cc - 1 : cc >= Ws ? 2 * Ws - cc - 1 : cc;
                        acc += P->ukern[k + ur] * src[(size_t)r * Ws + cc];
                    }
                    tmp[(size_t)r * Ws + c] = acc;
                }
        }
        for (int r = r0; r < r1; r++) {
            const int lr = r - a0;
            float *o = dst + (size_t)(r - r0) * Ws;
            for (int c = 0; c < Ws; c++) {
                float v = src[(size_t)lr * Ws + c];
                if (ur > 0) {
                    float acc = 0;
                    for (int k = -ur; k <= ur; k++) {
                        int rr = lr + k;
                        rr = rr < 0 ? -rr - 1 : rr >= nin ? 2 * nin - rr - 1 : rr;
                        acc += P->ukern[k + ur] * tmp[(size_t)rr * Ws + c];
                    }
                    v = (1 + (float)P->ucoef) * v - (float)P->ucoef * acc;
                }
                o[c] = -logf(fmaxf(v, 1e-6f));
            }
        }
    }
    free(tmp), free(pa), free(pb);
}

/* ---------------- tests ---------------- */
/* a cosine transmission through phase retrieval and unsharp mask: the gain must be the filters' at its frequency */
static int test_prep_phase(void)
{
    prep P = {.np = 1, .H = 160, .W = 600, .Wst = 600};
    const acq_part A = {.energy_kev = 116, .eff_dist_mm = 1191.99, .pix_um = 8.64};
    int bad = 0;
    for (int mode = 0; mode < 3; mode++) {   /* 0: nothing, 1: Paganin, 2: Paganin + unsharp */
        prep_phase_params(&P, &A, mode ? 1000 : 0, 1.2, mode == 2 ? 4 : 0);
        const int H = P.H, W = P.Wst;
        const double fx = 0.03, fy = 0.011, eps = 0.01;   /* cycles per pixel */
        float *t = xmalloc(sizeof(float) * H * W), *t2 = xmalloc(sizeof(float) * H * W), *o = xmalloc(sizeof(float) * H * W), *o2 = xmalloc(sizeof(float) * H * W);
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++) {
                t[r * W + c] = (float)(0.8 * (1 + eps * cos(2 * M_PI * (fx * c + fy * r))));
                t2[r * W + c] = (float)(0.6 * (1 + eps * sin(2 * M_PI * (fx * c - fy * r))));
            }
        const int r0 = P.pm + P.ur + 5, r1 = H - r0;
        prep_phase(&P, t, t2, 0, H, r0, r1, o, o2);
        double g = 1;
        if (mode) g /= 1 + P.alpha * (fx * fx + fy * fy);
        if (mode == 2) {   /* the discrete Gaussian's response, separable */
            double gx = 0, gy = 0;
            for (int i = -P.ur; i <= P.ur; i++) gx += P.ukern[i + P.ur] * cos(2 * M_PI * fx * i), gy += P.ukern[i + P.ur] * cos(2 * M_PI * fy * i);
            g *= 1 + 4 - 4 * gx * gy;
        }
        double err = 0;
        for (int r = r0; r < r1; r++)
            for (int c = 60; c < W - 60; c++) {
                const double e1 = -log(0.8 * (1 + eps * g * cos(2 * M_PI * (fx * c + fy * r)))), e2 = -log(0.6 * (1 + eps * g * sin(2 * M_PI * (fx * c - fy * r))));
                err = fmax(err, fmax(fabs(o[(r - r0) * W + c] - e1), fabs(o2[(r - r0) * W + c] - e2)));
            }
        if (err > 2e-5 * (1 + 10 * (mode > 0))) printf("prep_phase mode %d: gain %.4f, max error %.3g\n", mode, g, err), bad = 1;
        free(t), free(t2), free(o), free(o2);
    }
    free(P.ukern);
    return bad;
}
RECON_TEST(prep_phase);

/* two parts at a fractional offset stitch back into the smooth function they sample */
static int test_prep_stitch(void)
{
    prep P = {.np = 2, .H = 3, .W = 100, .off = {0, 63.4}};
    P.Wst = (int)ceil(P.off[1]) + P.W;
    float *a = xmalloc(sizeof(float) * 300), *b = xmalloc(sizeof(float) * 300), *o = xmalloc(sizeof(float) * 3 * P.Wst);
    for (int r = 0; r < 3; r++)
        for (int u = 0; u < 100; u++) a[r * 100 + u] = (float)sin(0.05 * u + r), b[r * 100 + u] = (float)sin(0.05 * (u + 63.4) + r);
    const float *parts[2] = {a, b};
    prep_stitch(&P, parts, 0, 3, nullptr, o);
    double err = 0;
    for (int r = 0; r < 3; r++)
        for (int U = 0; U < 163; U++) err = fmax(err, fabs(o[r * P.Wst + U] - sin(0.05 * U + r)));
    /* the general path: part 1 sheared (its column 0 at 63.4 + 0.3 (v - vc)) and moved 0.4 rows, on a field smooth in both u and v */
    enum { H2 = 40 };
    P.H = H2, P.shear[1] = 0.3, P.roff[1] = 0.4;
    float *a2 = xmalloc(sizeof(float) * H2 * 100), *b2 = xmalloc(sizeof(float) * H2 * 100), *o2 = xmalloc(sizeof(float) * H2 * (P.Wst + 8));
    P.Wst += 8;
    const double vc = 0.5 * (H2 - 1);
    for (int r = 0; r < H2; r++)
        for (int u = 0; u < 100; u++)
            a2[r * 100 + u] = (float)sin(0.05 * u + 0.11 * r), b2[r * 100 + u] = (float)sin(0.05 * (u + 63.4 + 0.3 * (r - 0.4 - vc)) + 0.11 * (r - 0.4));
    const float *parts2[2] = {a2, b2};
    prep_stitch(&P, parts2, 0, H2, nullptr, o2);
    for (int r = 3; r < H2 - 3; r++)
        for (int U = 0; U < 155; U++) err = fmax(err, fabs(o2[r * P.Wst + U] - sin(0.05 * U + 0.11 * r)));   /* part 1 ends at 157.6 on the top rows */
    free(a2), free(b2), free(o2);
    free(a), free(b), free(o);
    if (err > 2e-4) printf("prep_stitch: max error %.3g\n", err);
    return err > 2e-4;
}
RECON_TEST(prep_stitch);

static int test_prep_warp(void)
{
    /* a smooth field seen by two parts through different cubic maps comes back undistorted, whole or in a band with the margin */
    enum { H = 60, W = 120 };
    prep P = {.np = 2, .H = H, .W = W, .off = {0, 80.4}};
    P.Wst = 81 + W;
    const double wu[ACQ_MAXPART][10] = {{0.2, 0.3, -0.4, 0.5, -0.8, 0.3, 0.2, 0.1, -0.2, 0.1}, {-0.3, 0.1, 0.6, 0.5, -0.8, 0.3, 0.2, 0.1, -0.2, 0.1}};
    const double wv[ACQ_MAXPART][10] = {{0, -0.6, 0.1, 0.9, 0.3, -0.2, 0.1}, {0.4, -0.6, 0.1, 0.9, 0.3, -0.2, 0.1}};
    prep_set_warp(&P, wu, wv);
    float *a[2], *o = xmalloc(sizeof(float) * H * P.Wst), *o2 = xmalloc(sizeof(float) * H * P.Wst);
    for (int p = 0; p < 2; p++) {
        a[p] = xmalloc(sizeof(float) * H * W);
        for (int r = 0; r < H; r++)
            for (int u = 0; u < W; u++) {   /* the ideal point recorded at (u, r), by iteration */
                double x = u, v = r, su, sv;
                for (int k = 0; k < 30; k++) prep_warp_at(&P, p, x, v, &su, &sv), x += u - su, v += r - sv;
                a[p][r * W + u] = (float)sin(0.05 * (x + P.off[p]) + 0.09 * v);
            }
    }
    const float *q[2] = {a[0], a[1]}, *qb[2] = {a[0] + 20 * W, a[1] + 20 * W};
    prep_stitch(&P, q, 0, H, nullptr, o), prep_stitch(&P, qb, 20, 25, nullptr, o2);
    double err = 0, eb = 0;
    for (int r = P.wm; r < H - P.wm; r++)
        for (int U = 4; U < 194; U++) err = fmax(err, fabs(o[r * P.Wst + U] - sin(0.05 * U + 0.09 * r)));
    for (int r = P.wm; r < 25 - P.wm; r++)
        for (int U = 0; U < P.Wst; U++) eb = fmax(eb, fabs(o2[r * P.Wst + U] - o[(20 + r) * P.Wst + U]));
    for (int p = 0; p < 2; p++) free(a[p]);
    free(o), free(o2);
    if (err > 2e-3 || eb > 1e-6) printf("prep_warp: max error %.3g, band against whole %.3g\n", err, eb);
    return err > 2e-3 || eb > 1e-6;
}
RECON_TEST(prep_warp);

/* the move's knots (linear between, constant beyond), and the stitch reading the moved part back in place */
static int test_prep_move(void)
{
    enum { W = 64, H = 40 };
    static prep P;
    memset(&P, 0, sizeof P);
    P.np = 1, P.W = W, P.H = H, P.Wst = W, P.warp = 1, P.nmv[0] = 2;
    memcpy(P.mv[0], (const double[2][5]){{0, 1, 0, 2, 0.5}, {720, 2, 0, 4, 1.5}}, sizeof(double) * 10);
    double u, v, mv[2 * ACQ_MAXPART] = {0}, e = 0;
    prep_move(&P, 0, 450, &u, &v), e = fmax(e, fabs(u - (1.625 + 3.25)) + fabs(v - 1.125));
    prep_move(&P, 0, -90, &u, &v), e = fmax(e, fabs(u + 1) + fabs(v - 0.5));
    prep_move(&P, 0, 720, &u, &v), e = fmax(e, fabs(u - 2) + fabs(v - 1.5));
    float *a = xmalloc(sizeof(float) * W * H), *o = xmalloc(sizeof(float) * W * H);
    mv[0] = 1.3, mv[ACQ_MAXPART] = -0.6;
    for (int r = 0; r < H; r++)
        for (int x = 0; x < W; x++) a[r * W + x] = (float)(sin((x - 1.3) * 0.2) + cos((r + 0.6) * 0.15));
    prep_stitch(&P, (const float *const[]){a}, 0, H, mv, o);
    double es = 0;
    for (int r = 4; r < H - 4; r++)
        for (int x = 4; x < W - 4; x++) es = fmax(es, fabs(o[r * W + x] - (sin(x * 0.2) + cos(r * 0.15))));
    free(a), free(o);
    if (e > 1e-9 || es > 2e-3) printf("prep_move: knots %.3g, stitch %.3g\n", e, es);
    return e > 1e-9 || es > 2e-3;
}
RECON_TEST(prep_move);

int prep_norm(const prep *P, float *const *parts, int nr, int air0, int air1)
{
    int order[ACQ_MAXPART];
    for (int p = 0; p < P->np; p++) order[p] = p;
    for (int i = 0; i < P->np; i++)
        for (int j = i + 1; j < P->np; j++)
            if (P->off[order[j]] < P->off[order[i]]) { const int t = order[i]; order[i] = order[j], order[j] = t; }
    const int W = P->W, pl = order[0];
    if (air0 < 0 || air1 > W || air1 - air0 < 16) return -1;
    int bad = 0;
    for (int r = 0; r < nr; r++) {   /* the leftmost part: its air columns set each row's beam to 1 */
        float *x = parts[pl] + (size_t)r * W;
        double s = 0;
        for (int u = air0; u < air1; u++) s += x[u];
        const float k = (float)(s / (air1 - air0));
        if (!(k > 0.2f)) { bad = 1; continue; }
        for (int u = 0; u < W; u++) x[u] /= k;
    }
    for (int i = 1; i < P->np; i++) {   /* each next part: matched to the one left of it over their overlap, row by row */
        const int a = order[i - 1], b = order[i];
        const int s = (int)lrint(P->off[b] - P->off[a]), u0 = s + 20, u1 = W - 20;   /* a's columns of the overlap, 20 px in from both edges */
        if (u1 - u0 < 32) return -1;
        for (int r = 0; r < nr; r++) {
            const float *xa = parts[a] + (size_t)r * W;
            float *xb = parts[b] + (size_t)r * W;
            double sa = 0, sb = 0;
            for (int u = u0; u < u1; u++) sa += xa[u], sb += xb[u - s];
            if (!(sa > 0 && sb > 0)) { bad = 1; continue; }
            const float k = (float)(sb / sa);
            for (int u = 0; u < W; u++) xb[u] /= k;
        }
    }
    return bad;
}
