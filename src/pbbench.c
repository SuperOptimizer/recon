/* recon pbbench: the projection band codec's design numbers on one pcodec container (no coder yet): the stored cells recovered
   exactly, then the context-conditional entropy (bits per pixel) of band-local predictors, rows split into independent bands of B */
#include "recon.h"
#include "upc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NCTX = 16, NTOK = 56 };

/* pcodec's token map: zigzag below 32 directly, then exponent + next bit (the rest raw); returns the token, *raw the raw bit count */
static int tok_of(uint32_t z, int *raw)
{
    if (z < 32) return *raw = 0, (int)z;
    const int e = 31 - __builtin_clz(z);   /* >= 5 */
    *raw = e - 1;
    return 32 + 2 * (e - 5) + (int)(z >> (e - 1) & 1);
}
static uint32_t zz(int32_t r) { return r >= 0 ? (uint32_t)r << 1 : ((uint32_t)-r << 1) - 1; }
static int ctx_of(int s)
{
    int c = 0;
    while (s) c++, s >>= 1;
    return c < NCTX ? c : NCTX - 1;
}

typedef struct { double cnt[NCTX][NTOK]; double raw; double n; } hist;
static void hadd(hist *h, int c, int32_t r)
{
    int raw;
    const int t = tok_of(zz(r), &raw);
    h->cnt[c][t] += 1, h->raw += raw, h->n += 1;
}
static double hbits(const hist *h)
{
    double b = h->raw;
    for (int c = 0; c < NCTX; c++) {
        double s = 0;
        for (int t = 0; t < NTOK; t++) s += h->cnt[c][t];
        for (int t = 0; t < NTOK; t++)
            if (h->cnt[c][t] > 0) b -= h->cnt[c][t] * log2(h->cnt[c][t] / s);
    }
    return b;
}

static int32_t med(int32_t a, int32_t b, int32_t c)
{
    const int32_t mx = a > b ? a : b, mn = a < b ? a : b;
    return c >= mx ? mn : c <= mn ? mx : a + b - c;
}

/* least squares weights for taps X (n x k) -> y, by normal equations (Gauss-Jordan) */
static void lsq(const double *A, const double *bv, int k, double *w)
{
    double M[24][25];
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) M[i][j] = A[i * k + j] + (i == j ? 1e-6 : 0);
        M[i][k] = bv[i];
    }
    for (int i = 0; i < k; i++) {
        int p = i;
        for (int r = i + 1; r < k; r++)
            if (fabs(M[r][i]) > fabs(M[p][i])) p = r;
        for (int j = 0; j <= k; j++) { const double t = M[i][j]; M[i][j] = M[p][j], M[p][j] = t; }
        for (int r = 0; r < k; r++)
            if (r != i) {
                const double f = M[r][i] / M[i][i];
                for (int j = i; j <= k; j++) M[r][j] -= f * M[i][j];
            }
    }
    for (int i = 0; i < k; i++) w[i] = M[i][k] / M[i][i];
}

/* the 20 taps at pixel i of frame Q (frames - 1 and - 2 before it), interior pixels; t[20] = the pixel */
static void taps(const uint16_t *Q, size_t P, size_t i, int W, double *t)
{
    const uint16_t *Q1 = Q - P, *Q2 = Q1 - P;
    const double v[21] = {Q[i - 1], Q[i - W], Q[i - W - 1], Q[i - W + 1], Q[i - 2], Q[i - 2 * W], Q1[i], Q1[i - 1], Q1[i + 1], Q1[i - W], Q1[i + W],
                          Q2[i], 1, Q1[i + W - 1], Q1[i + W + 1], Q1[i - W + 1], Q2[i - 1], Q2[i + 1], Q2[i - W], Q2[i + W], Q[i]};
    memcpy(t, v, sizeof v);
}

static int cmd_pbbench(int argc, char **argv)
{
    static const char *const known[] = {"file", "band", "frames", "ctx", nullptr};
    const opts o = {argc, argv, known};
    const char *fn = opt_s(&o, "file", nullptr);
    if (opt_check(&o, "--file X.h5.upc [--band 32] [--frames 100] [--ctx 0|1]") || !fn) return 2;
    const int cup = (int)opt_i(&o, "ctx", 0);   /* 1: the context from the row above only (|r_NW| + 2 |r_N| + |r_NE| + |r_NN|) / 2 */
    size_t n;
    uint8_t *c = read_all(fn, &n);
    if (!c) return fprintf(stderr, "pbbench: cannot read %s\n", fn), 1;
    upc_frames F = {0};
    if (upc_decode(c, n, &F, (int)opt_i(&o, "frames", 0), 0, 0)) return fprintf(stderr, "pbbench: corrupt\n"), 1;
    /* the pcodec stream's header: "UPC1" ver mode u16 | H W n | step gain offset rvar | w[3][13] | ncell | cell[ncell] */
    const uint8_t *s = nullptr;
    for (size_t i = 0; i + 8 < n && !s; i++)
        if (!memcmp(c + i, "UPC1\x01\x01", 6)) s = c + i;
    if (!s) return fprintf(stderr, "pbbench: no lossy pcodec stream\n"), 1;
    uint32_t ncell;
    memcpy(&ncell, s + 8 + 12 + 16 + 156, 4);
    const float *cell = (const float *)(s + 8 + 12 + 16 + 156 + 4);
    const int H = F.H, W = F.W, N = F.n;
    const size_t P = (size_t)H * W;
    uint16_t *q = xmalloc(sizeof(uint16_t) * P * N);
    int64_t miss = 0;
    for (size_t i = 0; i < P * N; i++) {   /* the cell of each value: binary search, exact */
        const float v = F.f[i];
        uint32_t lo = 0, hi = ncell - 1;
        while (lo < hi) {
            const uint32_t m = (lo + hi) / 2;
            if (cell[m] < v) lo = m + 1;
            else hi = m;
        }
        q[i] = (uint16_t)lo, miss += cell[lo] != v;
    }
    printf("pbbench: %d frames of %d x %d, %u cells, %lld values not on a cell; container %.4f bpp\n", N, H, W, ncell, (long long)miss, 8.0 * n / (double)(P * N));
    if (miss) return 1;
    const int B = (int)opt_i(&o, "band", 32);
    /* predictors, band-local (rows above the band are not used; the previous frames' rows of the band are):
       0 previous frame; 1 MED spatial; 2 previous frame + MED of the differences (cur - prev) of W, N, NW;
       3 least squares over W N NW NE WW NN | C W E N S of frame - 1 | C of frame - 2 | 1, fitted per band on every 7th pixel;
       4 the same without W and WW (a whole row predicts at once: SIMD); 5 the 12 taps + SW SE NE of frame - 1, W E N S of frame - 2 */
    enum { NP = 6 };
    hist *h = xcalloc(NP, sizeof(hist));
    int32_t *res = xmalloc(sizeof(int32_t) * (size_t)(W + 4) * 3 * NP);
    for (int b0 = 0; b0 < H; b0 += B) {
        const int b1 = b0 + B < H ? b0 + B : H;
        /* least squares fit for this band */
        enum { K = 20 };
        int32_t wi[3][K] = {{0}};
        for (int set = 0; set < 3; set++) {
            double A[K * K] = {0}, bv[K] = {0}, w[K] = {0};
            int k = 0;
            for (int f = 2; f < N; f++)
                for (int y = b0 + 2; y < b1 - 1; y++)
                    for (int x = 2 + (y + f) % 7; x < W - 2; x += 7) {
                        const size_t i = (size_t)y * W + x;
                        double t[K + 1];
                        taps(q + (size_t)f * P, P, i, W, t);
                        const int use[3] = {13, 13, 20};
                        k = use[set];
                        if (set == 1) t[0] = t[4] = 0;
                        for (int a = 0; a < k; a++) {
                            for (int d = 0; d < k; d++) A[a * k + d] += t[a] * t[d];
                            bv[a] += t[a] * t[K];
                        }
                    }
            if (set == 1) A[0] = A[4 * k + 4] = 1, bv[0] = bv[4] = 0;
            lsq(A, bv, k, w);
            for (int j = 0; j < k; j++) wi[set][j] = (int32_t)lrint(w[j] * 4096);
        }
        for (int f = 0; f < N; f++) {
            const uint16_t *Q = q + (size_t)f * P, *Q1 = f ? Q - P : nullptr, *Q2 = f > 1 ? Q - 2 * P : nullptr;
            memset(res, 0, sizeof(int32_t) * (size_t)(W + 4) * 3 * NP);
            for (int y = b0; y < b1; y++) {
                const int yy = y - b0;
                for (int x = 0; x < W; x++) {
                    const size_t i = (size_t)y * W + x;
                    /* causal neighbours inside the band; edges replicate */
                    const int32_t cW = x ? Q[i - 1] : (yy ? Q[i - W] : (Q1 ? Q1[i] : 0)), cN = yy ? Q[i - W] : cW,
                                  cNW = x && yy ? Q[i - W - 1] : cN, cNE = x + 1 < W && yy ? Q[i - W + 1] : cN, cWW = x > 1 ? Q[i - 2] : cW,
                                  cNN = yy > 1 ? Q[i - 2 * W] : cN;
                    int32_t pr[NP];
                    if (Q1) {
                        const int32_t pC = Q1[i], pW = x ? Q1[i - 1] : pC, pE = x + 1 < W ? Q1[i + 1] : pC, pN = yy ? Q1[i - W] : pC,
                                      pS = y + 1 < b1 ? Q1[i + W] : pC, pNW = x && yy ? Q1[i - W - 1] : pN, p2 = Q2 ? Q2[i] : pC;
                        pr[0] = pC;
                        pr[1] = med(cW, cN, cNW);
                        pr[2] = pC + med(cW - pW, cN - pN, cNW - pNW);
                        const int32_t pSW = x && y + 1 < b1 ? Q1[i + W - 1] : pS, pSE = x + 1 < W && y + 1 < b1 ? Q1[i + W + 1] : pS,
                                      pNE = x + 1 < W && yy ? Q1[i - W + 1] : pN, qW = Q2 && x ? Q2[i - 1] : p2, qE = Q2 && x + 1 < W ? Q2[i + 1] : p2,
                                      qN = Q2 && yy ? Q2[i - W] : p2, qS = Q2 && y + 1 < b1 ? Q2[i + W] : p2;
                        const int32_t t[K] = {cW, cN, cNW, cNE, cWW, cNN, pC, pW, pE, pN, pS, p2, 1, pSW, pSE, pNE, qW, qE, qN, qS};
                        for (int set = 0; set < 3; set++) {
                            int64_t a = 0;
                            for (int j = 0; j < K; j++) a += (int64_t)wi[set][j] * t[j];
                            pr[3 + set] = (int32_t)((a + 2048) >> 12);
                        }
                    } else pr[0] = pr[2] = pr[3] = pr[4] = pr[5] = pr[1] = med(cW, cN, cNW);
                    for (int p = 0; p < NP; p++) {
                        int32_t *ra = res + (size_t)p * 3 * (W + 4) + 2, *rc = ra + (yy % 3) * (W + 4), *ru = ra + ((yy + 2) % 3) * (W + 4),
                                *ruu = ra + ((yy + 1) % 3) * (W + 4);
                        const int32_t r = (int32_t)Q[i] - pr[p];
                        const int ctx = cup ? ctx_of((abs(yy ? ru[x - 1] : 0) + 2 * abs(yy ? ru[x] : 0) + abs(yy ? ru[x + 1] : 0) + abs(yy > 1 ? ruu[x] : 0)) >> 1)
                                            : ctx_of(abs(x ? rc[x - 1] : 0) + abs(yy ? ru[x] : 0) + ((abs(yy ? ru[x - 1] : 0) + abs(yy ? ru[x + 1] : 0)) >> 1));
                        hadd(&h[p], ctx, r);
                        rc[x] = r;
                    }
                }
            }
        }
    }
    static const char *const name[NP] = {"previous frame", "MED spatial", "prev + MED of differences", "least squares 12 taps", "least squares, no W / WW", "least squares 19 taps"};
    for (int p = 0; p < NP; p++) printf("pbbench: band %d rows, %-28s %.4f bpp (entropy, tables excluded)\n", B, name[p], hbits(&h[p]) / h[p].n);
    free(h), free(res), free(q), free(F.f), free(c);
    return 0;
}
RECON_CMD(pbbench, cmd_pbbench, "the band codec's design numbers on one container: pbbench --file X.h5.upc [--band 32] [--frames 100]");

#include "pband.h"
/* recon pbtest: a pcodec container through pband: cells exact, values equal, ratio, speeds (whole and row bands) */
static int cmd_pbtest(int argc, char **argv)
{
    static const char *const known[] = {"file", "band", "frames", nullptr};
    const opts o = {argc, argv, known};
    const char *fn = opt_s(&o, "file", nullptr);
    if (opt_check(&o, "--file X.h5.upc [--band 32] [--frames 100]") || !fn) return 2;
    size_t n;
    uint8_t *c = read_all(fn, &n);
    if (!c) return fprintf(stderr, "pbtest: cannot read %s\n", fn), 1;
    upc_frames F = {0};
    double t = now_s();
    if (upc_decode(c, n, &F, (int)opt_i(&o, "frames", 0), 0, 0)) return fprintf(stderr, "pbtest: corrupt\n"), 1;
    const double tu = now_s() - t;
    const uint8_t *s = nullptr;
    for (size_t i = 0; i + 8 < n && !s; i++)
        if (!memcmp(c + i, "UPC1\x01\x01", 6)) s = c + i;
    if (!s) return fprintf(stderr, "pbtest: no lossy pcodec stream\n"), 1;
    uint32_t ncell;
    memcpy(&ncell, s + 8 + 12 + 16 + 156, 4);
    const float *cell = (const float *)(s + 8 + 12 + 16 + 156 + 4);
    pb_model m;
    memcpy(&m, s + 20, sizeof m);
    const int H = F.H, W = F.W, N = F.n;
    const size_t P = (size_t)H * W, np = P * N;
    uint16_t *q = xmalloc(sizeof(uint16_t) * np);
    for (size_t i = 0; i < np; i++) {
        uint32_t lo = 0, hi = ncell - 1;
        while (lo < hi) {
            const uint32_t mm = (lo + hi) / 2;
            if (cell[mm] < F.f[i]) lo = mm + 1;
            else hi = mm;
        }
        if (cell[lo] != F.f[i]) return fprintf(stderr, "pbtest: value off the cell table\n"), 1;
        q[i] = (uint16_t)lo;
    }
    const int B = (int)opt_i(&o, "band", 32);
    size_t len;
    t = now_s();
    uint8_t *e = pb_encode(q, N, H, W, B, cell, (int)ncell, &m, &len);
    const double te = now_s() - t;
    if (!e) return fprintf(stderr, "pbtest: encode failed\n"), 1;
    uint16_t *d = xmalloc(sizeof(uint16_t) * np);
    float *df = xmalloc(sizeof(float) * np);
    int rc = 0;
    double td = 1e30, tu2 = 1e30;
    for (int r = 0; r < 3; r++) {   /* best of 3, the two decoders alternating */
        t = now_s();
        rc |= pb_decode(e, len, 0, 0, 0, df, nullptr);
        td = fmin(td, now_s() - t);
        upc_frames G = {0};
        t = now_s();
        rc |= upc_decode(c, n, &G, (int)opt_i(&o, "frames", 0), 0, 0);
        tu2 = fmin(tu2, now_s() - t);
        free(G.f);
    }
    rc |= pb_decode(e, len, 0, 0, 0, nullptr, d);
    size_t dq = 0, dv = 0;
    for (size_t i = 0; i < np; i++) dq += d[i] != q[i], dv += df[i] != F.f[i];
    printf("pbtest: %d frames of %d x %d, band %d: %.4f bpp (pcodec container %.4f); cells differing %zu, values differing %zu%s\n", N, H, W, B,
           8.0 * len / np, 8.0 * n / np, dq, dv, rc ? " DECODE ERROR" : "");
    printf("pbtest: encode %.2f s (%.1f ns/px, one thread); decode %.3f s (%.2f ns/px; pcodec %.2f ns/px)\n", te, te / np * 1e9, td, td / np * 1e9, fmin(tu, tu2) / np * 1e9);
    const int r0s[3] = {0, H / 2 - 32, H - 64};
    for (int k = 0; k < 3; k++) {
        t = now_s();
        rc |= pb_decode(e, len, 0, r0s[k], r0s[k] + 64, df, nullptr);
        const double tb = now_s() - t;
        size_t bd = 0;
        for (int f = 0; f < N; f++)
            for (size_t i = 0; i < (size_t)64 * W; i++) bd += df[(size_t)f * 64 * W + i] != F.f[(size_t)f * P + (size_t)r0s[k] * W + i];
        printf("pbtest: rows %d..%d: %.3f s (%.2f ns per pixel of full frames), values differing %zu\n", r0s[k], r0s[k] + 64, tb, tb / np * 1e9, bd);
    }
    free(e), free(d), free(df), free(q), free(F.f), free(c);
    return rc != 0;
}
RECON_CMD(pbtest, cmd_pbtest, "a pcodec container through the pband codec (identity, ratio, speed): pbtest --file X.h5.upc [--band 32] [--frames 100]");
