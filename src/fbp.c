#include "fbp.h"
#include "recon.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int fbp_init(fbp_geo *G)
{
    if (G->nf < 2 || G->H < 2 || G->W < 2) return -1;
    if (G->nbin <= 0) {   /* bins per turn from the median step */
        double *d = xmalloc(sizeof *d * (size_t)(G->nf - 1));
        for (int k = 1; k < G->nf; k++) d[k - 1] = fabs(G->th[k] - G->th[k - 1]);
        qsort(d, (size_t)G->nf - 1, sizeof *d, cmpd);
        const double med = d[(G->nf - 1) / 2];
        double sum = 0;   /* the mean of the ordinary steps (within half the median of it): the jitter averages out, jumps between scans do not count */
        long cnt = 0;
        for (int k = 0; k < G->nf - 1; k++)
            if (fabs(d[k] - med) < 0.5 * med) sum += d[k], cnt++;
        free(d);
        if (!(med > 0) || !cnt) return -1;
        G->nbin = (int)lround(2 * M_PI / (sum / cnt));
    }
    const double step = 2 * M_PI / G->nbin;
    double sc = 0, ss = 0;   /* the frames' phase on the bin grid (circular mean of th mod step) */
    for (int k = 0; k < G->nf; k++) {
        const double a = fmod(G->th[k], step) / step * 2 * M_PI;
        sc += cos(a), ss += sin(a);
    }
    const double ph = G->ph = atan2(ss, sc) / (2 * M_PI) * step;
    G->bin = xmalloc(sizeof *G->bin * (size_t)G->nf);
    for (int k = 0; k < G->nf; k++) {
        long b = lround((G->th[k] - ph) / step) % G->nbin;
        G->bin[k] = (int)(b < 0 ? b + G->nbin : b);
    }
    if (G->taper > G->H / 2.0) G->taper = G->H / 2.0;
    if (G->taper < 1) G->taper = 1;
    /* half-acquisition column weights */
    G->wh = xmalloc(sizeof *G->wh * (size_t)G->W);
    const double c = G->c, ov = fmin(c, G->W - 1 - c);
    const int right = c > (G->W - 1) / 2.0;   /* the axis is nearer the right edge: the columns beyond it are the overlap */
    for (int u = 0; u < G->W; u++) {
        const double d = right ? u - c : c - u;
        G->wh[u] = ov <= 0 ? 1.0f : d <= -ov ? 1.0f : d >= ov ? 0.0f : (float)(0.5 - 0.5 * sin(M_PI / 2 * d / ov));
    }
    /* filtered rows: U from min(0, 2c - W + 1) - 1 to max(W - 1, 2c) + 1 */
    const int ulo = (int)floor(fmin(0, 2 * c - (G->W - 1))) - 1, uhi = (int)ceil(fmax(G->W - 1, 2 * c)) + 1;
    G->uoff = -ulo, G->Wo = uhi - ulo + 1;
    /* Ram-Lak filter, spatial form, circularly arranged on nfft >= W + Wo: the linear convolution over the output columns */
    G->nfft = fft_good(G->W + G->Wo);
    G->plan = fft_plan_new(G->nfft);
    const int N = G->nfft;
    cf *h = xmalloc(sizeof(cf) * N), *w = xmalloc(sizeof(cf) * N);
    for (int i = 0; i < N; i++) {
        const int n = i <= N / 2 ? i : i - N;
        h[i] = n == 0 ? 0.25f : (n & 1) ? (float)(-1.0 / (M_PI * M_PI * (double)n * n)) : 0.0f;
    }
    fft_exec(G->plan, h, w, 0);
    G->hf = xmalloc(sizeof *G->hf * N);
    for (int i = 0; i < N; i++) {   /* the 1/N of the inverse transform folded in */
        const double f = fabs((i <= N / 2 ? i : i - N) / (double)N);
        const double win = G->fcut > 0 ? (f < G->fcut ? 0.5 * (1 + cos(M_PI * f / G->fcut)) : 0) : 1;
        G->hf[i] = (float)(crealf(h[i]) * win / N);
    }
    free(h), free(w);
    return 0;
}

void fbp_free(fbp_geo *G)
{
    free(G->bin), free(G->wh), free(G->hf), fft_plan_free(G->plan);
    G->bin = nullptr, G->wh = nullptr, G->hf = nullptr, G->plan = nullptr;
}

double fbp_g(const fbp_geo *G, double v)
{
    if (v < 0 || v > G->H - 1) return 0;
    const double a = fmin((v + 0.5) / G->taper, 1), b = fmin((G->H - 0.5 - v) / G->taper, 1);
    const double sa = sin(M_PI / 2 * a), sb = sin(M_PI / 2 * b);
    return sa * sa * sb * sb;
}

void fbp_norm(const fbp_geo *G, double Z0, int nz, float *S)
{
    memset(S, 0, sizeof *S * (size_t)G->nbin * nz);
    for (int k = 0; k < G->nf; k++) {
        const double v0 = Z0 + G->zeta[k];
        if (v0 + nz - 1 < 0 || v0 > G->H - 1) continue;
        float *s = S + (size_t)G->bin[k] * nz;
        for (int i = 0; i < nz; i++) s[i] += (float)fbp_g(G, v0 + i);
    }
}

void fbp_filter_rows(const fbp_geo *G, const float *in, int nrow, float *out, cf *x)
{
    const int N = G->nfft, W = G->W, Wo = G->Wo, o = G->uoff;
    cf *w = x + N;
    for (int r = 0; r < nrow; r += 2) {   /* two real rows per complex transform: the filter is real and even */
        const float *a = in + (size_t)r * W, *b = r + 1 < nrow ? a + W : nullptr;
        for (int j = 0; j < N; j++) x[j] = 0;
        for (int j = 0; j < W; j++) x[j + o] = G->wh[j] * (a[j] + (b ? b[j] : 0.0f) * I);
        fft_exec(G->plan, x, w, 0);
        for (int j = 0; j < N; j++) x[j] *= G->hf[j];
        fft_exec(G->plan, x, w, 1);
        float *oa = out + (size_t)r * Wo, *ob = oa + Wo;
        for (int j = 0; j < Wo; j++) oa[j] = crealf(x[j]);
        if (b)
            for (int j = 0; j < Wo; j++) ob[j] = cimagf(x[j]);
    }
}

int64_t fbp_frames(const fbp_geo *G, const fbp_roi *R, uint8_t *need)
{
    int64_t n = 0;
    for (int k = 0; k < G->nf; k++) {
        const double v0 = R->Z0 + G->zeta[k], v1 = v0 + R->nz - 1;
        need[k] = v1 >= 0 && v0 <= G->H - 1;
        n += need[k];
    }
    return n;
}

void fbp_rows(const fbp_geo *G, const fbp_roi *R, int k, int *r0, int *r1)
{
    const double v0 = fmax(R->Z0 + G->zeta[k], 0), v1 = fmin(R->Z0 + G->zeta[k] + R->nz - 1, G->H - 1);
    if (v1 < v0) {
        *r0 = *r1 = 0;
        return;
    }
    const int e = G->vtap > 1 ? G->vtap - 1 : 0;   /* the interpolation's extra rows each side */
    *r0 = (int)floor(v0) - e;
    *r1 = (int)floor(v1) + 2 + e;
    if (*r0 < 0) *r0 = 0;
    if (*r1 > G->H) *r1 = G->H;
}

int fbp_slice_w(const fbp_geo *G, const fbp_roi *R, const float *S, int k, int iz, float *wgt, int *iv, float *fv)
{
    const double v = R->Z0 + iz + G->zeta[k], g = fbp_g(G, v), s = S[(size_t)G->bin[k] * R->nz + iz];
    if (g <= 0 || s <= 0) return 0;
    *wgt = (float)(g / s * (2 * M_PI / G->nbin));
    *iv = (int)floor(v);
    *fv = (float)(v - *iv);
    if (*iv >= G->H - 1) *iv = G->H - 2, *fv = 1;
    return 1;
}

int fbp_slice_row(const fbp_geo *G, const fbp_roi *R, const float *S, int k, const float *q, int qr0, int nq, int iz, float *row)
{
    const int W = G->Wo;
    float wgt, fv;
    int iv;
    if (!fbp_slice_w(G, R, S, k, iz, &wgt, &iv, &fv)) return 0;
    const int a = iv - qr0;
    if (a < 0 || a + 1 >= nq) return 0;   /* the caller's band must hold rows iv and iv + 1 */
    const float *q0 = q + (size_t)a * W, *q1 = q0 + W;
    for (int j = 0; j < W; j++) row[j] = wgt * (q0[j] + fv * (q1[j] - q0[j]));
    row[W] = row[W - 1];
    return 1;
}

void fbp_bp_slice(const fbp_geo *G, const fbp_roi *R, double th, const float *row, float *sl)
{
    const int W = G->Wo;   /* filtered row columns; U + uoff indexes them */
    const double cs = cos(th), sn = sin(th), du = R->dx * cs;
    for (int iy = 0; iy < R->ny; iy++) {
        const double y = R->y0 + iy * R->dx;
        const double U0 = G->c + G->uoff + R->x0 * cs + y * sn;   /* row index of U(ix) = U0 + ix du; keep 0 <= U < W - 1 */
        int lo = 0, hi = R->nx;
        if (fabs(du) < 1e-12) {
            if (U0 < 0 || U0 >= W - 1) continue;
        } else {
            const double ta = (0 - U0) / du, tb = (W - 1 - U0) / du;
            const double t0 = fmin(ta, tb), t1 = fmax(ta, tb);
            lo = t0 > 0 ? (int)ceil(t0) : 0;
            hi = t1 < R->nx ? (int)ceil(t1) : R->nx;
            while (lo < hi && (U0 + lo * du < 0 || U0 + lo * du >= W - 1)) lo++;
            while (hi > lo && (U0 + (hi - 1) * du < 0 || U0 + (hi - 1) * du >= W - 1)) hi--;
        }
        float *out = sl + (size_t)iy * R->nx;
        const float fu0 = (float)U0, fdu = (float)du;
        for (int ix = lo; ix < hi; ix++) {
            const float U = fu0 + ix * fdu;
            const int i = (int)U;
            const float f = U - i;
            out[ix] += row[i] + f * (row[i + 1] - row[i]);
        }
    }
}

void fbp_backproject(const fbp_geo *G, const fbp_roi *R, const float *S, int k, const float *q, int qr0, int nq, float *vol, float *row)
{
    for (int iz = 0; iz < R->nz; iz++)
        if (fbp_slice_row(G, R, S, k, q, qr0, nq, iz, row)) fbp_bp_slice(G, R, G->th[k], row, vol + (size_t)iz * R->ny * R->nx);
}
