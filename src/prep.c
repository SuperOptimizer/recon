#include "prep.h"
#include "recon.h"
#include "upc.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (cache) {
        snprintf(cp, sizeof cp, "%s/%s_scan%d_%s.f32", cache, A->name, S->id, tag);
        size_t n;
        uint8_t *b = read_all(cp, &n);
        if (b && n == N * 4) return (float *)b;
        free(b);
    }
    meanjob J = {A, S, (S->n + A->fpf - 1) / A->fpf, xcalloc(N, sizeof(double)), PTHREAD_MUTEX_INITIALIZER, 0};
    par_for(J.nfile, mean_file, &J);
    float *m = nullptr;
    if (!J.bad) {
        m = xmalloc(N * 4);
        for (size_t i = 0; i < N; i++) m[i] = (float)(J.sum[i] / S->n);
        if (cache && write_all(cp, m, N * 4)) fprintf(stderr, "prep: cannot write the cache %s\n", cp);
    }
    free(J.sum);
    return m;
}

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
    }
    prep_phase_params(P, &A->p[0], 0, 0, 0);
    return 0;
}

void prep_free(prep *P)
{
    for (int p = 0; p < P->np; p++) free(P->dark[p]), free(P->flat0[p]), free(P->flat1[p]);
    free(P->ukern);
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

void prep_flat(const prep *P, int p, double t, int a0, int a1, float *raw)
{
    const int W = P->W;
    double w1 = P->flat1[p] && P->tf1[p] > P->tf0[p] ? (t - P->tf0[p]) / (P->tf1[p] - P->tf0[p]) : 0;
    w1 = fmin(fmax(w1, 0), 1);
    if (P->flatw >= 0 && P->flat1[p]) w1 = P->flatw;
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

void prep_stitch(const prep *P, const float *const *parts, int nr, float *out)
{
    const int W = P->W, Ws = P->Wst;
    for (int U = 0; U < Ws; U++) {
        double wsum = 0, wp[ACQ_MAXPART] = {0}, up[ACQ_MAXPART];
        for (int p = 0; p < P->np; p++) {
            const double u = U - P->off[p];
            up[p] = u;
            if (u < -1e-6 || u > W - 1 + 1e-6) continue;
            wp[p] = fmax(fmin(u, W - 1 - u), 0) + 0.5;   /* distance to the part's own edge: linear blend over every overlap */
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
    prep_stitch(&P, parts, 3, o);
    double err = 0;
    for (int r = 0; r < 3; r++)
        for (int U = 0; U < 163; U++) err = fmax(err, fabs(o[r * P.Wst + U] - sin(0.05 * U + r)));
    free(a), free(b), free(o);
    if (err > 2e-4) printf("prep_stitch: max error %.3g\n", err);
    return err > 2e-4;
}
RECON_TEST(prep_stitch);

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
