#include "fft.h"
#include "recon.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FFT_MAXST = 40 };
struct fft_plan {
    int n, ns;
    int rad[FFT_MAXST];
    cf *tw[FFT_MAXST];   /* stage s: for p in [0, m), u in [1, r): e^{-2 pi i p u / len}, len = the stage's sub-transform length */
    cf *root[FFT_MAXST]; /* stage s (generic radix only): e^{-2 pi i k / r}, k in [0, r) */
};

int fft_len(const fft_plan *P) { return P->n; }

int fft_good(int n)
{
    for (int m = n < 1 ? 1 : n;; m++) {
        int k = m;
        while (k % 2 == 0) k /= 2;
        while (k % 3 == 0) k /= 3;
        while (k % 5 == 0) k /= 5;
        if (k == 1) return m;
    }
}

fft_plan *fft_plan_new(int n)
{
    fft_plan *P = xcalloc(1, sizeof *P);
    P->n = n;
    int k = n;
    while (k > 1) {   /* radix 4 first (fewest passes), then 2, 3, 5, then any other prime */
        int r = k % 4 == 0 ? 4 : k % 2 == 0 ? 2 : k % 3 == 0 ? 3 : k % 5 == 0 ? 5 : 0;
        if (!r)
            for (r = 7; k % r; r += 2) {}
        P->rad[P->ns++] = r;
        k /= r;
    }
    int len = n;
    for (int s = 0; s < P->ns; s++) {
        const int r = P->rad[s], m = len / r;
        P->tw[s] = xmalloc(sizeof(cf) * (size_t)m * (size_t)(r - 1) + sizeof(cf));
        for (int p = 0; p < m; p++)
            for (int u = 1; u < r; u++) {
                const double a = -2 * M_PI * (double)p * u / len;
                P->tw[s][(size_t)p * (r - 1) + u - 1] = (float)cos(a) + (float)sin(a) * I;
            }
        if (r > 5) {
            P->root[s] = xmalloc(sizeof(cf) * (size_t)r);
            for (int q = 0; q < r; q++) P->root[s][q] = (float)cos(-2 * M_PI * q / r) + (float)sin(-2 * M_PI * q / r) * I;
        }
        len = m;
    }
    return P;
}

void fft_plan_free(fft_plan *P)
{
    if (!P) return;
    for (int s = 0; s < P->ns; s++) free(P->tw[s]), free(P->root[s]);
    free(P);
}

static inline cf mul_mi(cf a) { return cimagf(a) - crealf(a) * I; }   /* a * (-i) */

/* one stage: len = r m, stride st; y[q + st (r p + u)] = (sum_t x[q + st (p + t m)] w_r^{t u}) w_len^{p u} */
static void stage(int r, int m, int st, const cf *tw, const cf *root, const cf *x, cf *y)
{
    const float c3 = -0.5f, s3 = -0.86602540378443864676f;            /* e^{-2 pi i / 3} */
    const float c51 = 0.30901699437494742410f, c52 = -0.80901699437494742410f, s51 = -0.95105651629515357212f, s52 = -0.58778525229247312917f;
    for (int p = 0; p < m; p++) {
        const cf *w = tw + (size_t)p * (r - 1);
        for (int q = 0; q < st; q++) {
            const cf *a = x + q + (size_t)st * p;
            cf *b = y + q + (size_t)st * r * p;
            const size_t sm = (size_t)st * m;
            if (r == 4) {
                const cf a0 = a[0], a1 = a[sm], a2 = a[2 * sm], a3 = a[3 * sm];
                const cf t0 = a0 + a2, t1 = a0 - a2, t2 = a1 + a3, t3 = mul_mi(a1 - a3);
                b[0] = t0 + t2;
                b[st] = (t1 + t3) * w[0];
                b[2 * st] = (t0 - t2) * w[1];
                b[3 * st] = (t1 - t3) * w[2];
            } else if (r == 2) {
                const cf a0 = a[0], a1 = a[sm];
                b[0] = a0 + a1;
                b[st] = (a0 - a1) * w[0];
            } else if (r == 3) {
                const cf a0 = a[0], a1 = a[sm], a2 = a[2 * sm];
                const cf s = a1 + a2, d = a1 - a2;
                const cf m1 = a0 + c3 * s, m2 = (s3 * I) * d;
                b[0] = a0 + s;
                b[st] = (m1 + m2) * w[0];
                b[2 * st] = (m1 - m2) * w[1];
            } else if (r == 5) {
                const cf a0 = a[0], a1 = a[sm], a2 = a[2 * sm], a3 = a[3 * sm], a4 = a[4 * sm];
                const cf s1 = a1 + a4, d1 = a1 - a4, s2 = a2 + a3, d2 = a2 - a3;
                const cf m1 = a0 + c51 * s1 + c52 * s2, m2 = a0 + c52 * s1 + c51 * s2;
                const cf n1 = (s51 * d1 + s52 * d2) * I, n2 = (s52 * d1 - s51 * d2) * I;
                b[0] = a0 + s1 + s2;
                b[st] = (m1 + n1) * w[0];
                b[2 * st] = (m2 + n2) * w[1];
                b[3 * st] = (m2 - n2) * w[2];
                b[4 * st] = (m1 - n1) * w[3];
            } else {
                for (int u = 0; u < r; u++) {
                    cf acc = 0;
                    for (int t = 0; t < r; t++) acc += a[(size_t)t * sm] * root[(size_t)t * u % r];
                    b[(size_t)u * st] = u ? acc * w[u - 1] : acc;
                }
            }
        }
    }
}

void fft_exec(const fft_plan *P, cf *x, cf *w, int inv)
{
    const int n = P->n;
    if (inv)
        for (int i = 0; i < n; i++) x[i] = conjf(x[i]);
    cf *a = x, *b = w;
    int len = n, st = 1;
    for (int s = 0; s < P->ns; s++) {
        const int r = P->rad[s], m = len / r;
        stage(r, m, st, P->tw[s], P->root[s], a, b);
        cf *t = a;
        a = b, b = t;
        len = m, st *= r;
    }
    if (a != x) memcpy(x, a, sizeof(cf) * (size_t)n);
    if (inv)
        for (int i = 0; i < n; i++) x[i] = conjf(x[i]);
}

/* ---------------- tests ---------------- */
static int test_fft(void)
{
    const int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 30, 49, 60, 64, 77, 100, 128, 210, 243, 256, 625, 1000, 1024, 4800};
    int bad = 0;
    for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++) {
        const int n = sizes[si];
        fft_plan *P = fft_plan_new(n);
        cf *x = xmalloc(sizeof(cf) * n), *y = xmalloc(sizeof(cf) * n), *w = xmalloc(sizeof(cf) * n);
        uint64_t s = 12345 + n;
        for (int i = 0; i < n; i++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            const float re = (float)((s >> 40) & 0xffff) / 65536.0f - 0.5f;
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            x[i] = re + ((float)((s >> 40) & 0xffff) / 65536.0f - 0.5f) * I;
        }
        memcpy(y, x, sizeof(cf) * n);
        fft_exec(P, y, w, 0);
        double err = 0, ref = 0;
        if (n <= 1024)   /* against the direct DFT in double precision */
            for (int k = 0; k < n; k++) {
                double re = 0, im = 0;
                for (int j = 0; j < n; j++) {
                    const double a = -2 * M_PI * fmod((double)j * k, n) / n;
                    re += crealf(x[j]) * cos(a) - cimagf(x[j]) * sin(a);
                    im += crealf(x[j]) * sin(a) + cimagf(x[j]) * cos(a);
                }
                err = fmax(err, hypot(re - crealf(y[k]), im - cimagf(y[k])));
                ref = fmax(ref, hypot(re, im));
            }
        fft_exec(P, y, w, 1);   /* round trip */
        double rt = 0;
        for (int i = 0; i < n; i++) rt = fmax(rt, cabsf(y[i] / n - x[i]));
        const double tol = 2e-6 * log2(n + 1.0) + 1e-6;
        if ((ref > 0 && err / ref > tol) || rt > tol) {
            printf("fft: n %d: max error %.3g (relative %.3g), round trip %.3g\n", n, err, ref > 0 ? err / ref : 0, rt);
            bad = 1;
        }
        free(x), free(y), free(w);
        fft_plan_free(P);
    }
    if (fft_good(4634) != 4800 || fft_good(1) != 1 || fft_good(7) != 8) printf("fft_good wrong: %d\n", fft_good(4634)), bad = 1;
    return bad;
}
RECON_TEST(fft);
