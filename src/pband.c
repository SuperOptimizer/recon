/* pband: recon's projection codec (pband.h) */
#include "pband.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

enum { NCTX = 16, NTOK = 56, NW = 13, PROB = 12, TOT = 1 << PROB, NLANE = 4 };
#define RANS_L (1u << 23)

static uint32_t get32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t get64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float getf(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

static inline int32_t med3(int32_t a, int32_t b, int32_t c)
{
    const int32_t mx = a > b ? a : b, mn = a < b ? a : b;
    return c >= mx ? mn : c <= mn ? mx : a + b - c;
}
static inline int ctx_of(uint32_t s) { const int c = s ? 32 - __builtin_clz(s) : 0; return c < NCTX ? c : NCTX - 1; }
/* the context of pixel x from the residuals of the two rows above (ru, ruu: zero above the band): a row's contexts are known before
   it decodes (measured: the same size as a context with the left neighbour, 2.3533 vs 2.3531 bpp) */
static inline int ctx_up(const int32_t *ru, const int32_t *ruu, int x)
{
    return ctx_of(((uint32_t)abs(ru[x - 1]) + 2 * (uint32_t)abs(ru[x]) + (uint32_t)abs(ru[x + 1]) + (uint32_t)abs(ruu[x])) >> 1);
}
static inline uint32_t zz(int32_t r) { return r >= 0 ? (uint32_t)r << 1 : ((uint32_t)-r << 1) - 1; }
static inline int32_t unzz(uint32_t z) { return z & 1 ? -(int32_t)((z + 1) >> 1) : (int32_t)(z >> 1); }

/* the prediction of pixel (yy, x) of a band of nb rows (C: this frame's band, P1 / P2: frames - 1 / - 2 or nullptr), stride W */
static inline int32_t predict(const uint16_t *C, const uint16_t *P1, const uint16_t *P2, int yy, int x, int nb, int W, const int32_t *w, int32_t qmax)
{
    const size_t i = (size_t)yy * W + x;
    const int32_t cW = x ? C[i - 1] : yy ? C[i - W] : P1 ? P1[i] : 0, cN = yy ? C[i - W] : cW, cNW = x && yy ? C[i - W - 1] : cN,
                  cNE = x + 1 < W && yy ? C[i - W + 1] : cN;
    if (!P1) return med3(cW, cN, cNW);
    const int32_t cWW = x > 1 ? C[i - 2] : cW, cNN = yy > 1 ? C[i - 2 * W] : cN, pC = P1[i], pW = x ? P1[i - 1] : pC, pE = x + 1 < W ? P1[i + 1] : pC,
                  pN = yy ? P1[i - W] : pC, pS = yy + 1 < nb ? P1[i + W] : pC, p2 = P2 ? P2[i] : pC;
    const int64_t a = (int64_t)w[0] * cW + (int64_t)w[1] * cN + (int64_t)w[2] * cNW + (int64_t)w[3] * cNE + (int64_t)w[4] * cWW + (int64_t)w[5] * cNN +
                      (int64_t)w[6] * pC + (int64_t)w[7] * pW + (int64_t)w[8] * pE + (int64_t)w[9] * pN + (int64_t)w[10] * pS + (int64_t)w[11] * p2 +
                      w[12];
    const int64_t p = (a + 2048) >> 12;
    return (int32_t)(p < 0 ? 0 : p > qmax ? qmax : p);
}

/* least squares by normal equations (Gauss-Jordan with partial pivoting) */
static void lsq(double *M, int k, double *w)
{
    for (int i = 0; i < k; i++) {
        int p = i;
        for (int r = i + 1; r < k; r++)
            if (fabs(M[r * (k + 1) + i]) > fabs(M[p * (k + 1) + i])) p = r;
        for (int j = 0; j <= k; j++) { const double t = M[i * (k + 1) + j]; M[i * (k + 1) + j] = M[p * (k + 1) + j], M[p * (k + 1) + j] = t; }
        if (fabs(M[i * (k + 1) + i]) < 1e-12) { w[i] = 0; continue; }
        for (int r = 0; r < k; r++)
            if (r != i) {
                const double f = M[r * (k + 1) + i] / M[i * (k + 1) + i];
                for (int j = i; j <= k; j++) M[r * (k + 1) + j] -= f * M[i * (k + 1) + j];
            }
    }
    for (int i = 0; i < k; i++) w[i] = fabs(M[i * (k + 1) + i]) < 1e-12 ? 0 : M[i * (k + 1) + k] / M[i * (k + 1) + i];
}

/* weights for frames >= 1 of a band (rows b0 .. b0 + nb of q's frames): interior pixels of frames >= 2, every 7th */
static void fit(const uint16_t *q, int n, int H, int W, int b0, int nb, int32_t *wi)
{
    const size_t P = (size_t)H * W;
    double M[NW * (NW + 1)] = {0}, w[NW];
    long cnt = 0;
    for (int f = 2; f < n; f++)
        for (int yy = 2; yy < nb - 1; yy++)
            for (int x = 2 + (yy + f) % 7; x < W - 2; x += 7) {
                const uint16_t *Q = q + (size_t)f * P + (size_t)b0 * W, *Q1 = Q - P, *Q2 = Q1 - P;
                const size_t i = (size_t)yy * W + x;
                const double t[NW] = {Q[i - 1], Q[i - W], Q[i - W - 1], Q[i - W + 1], Q[i - 2], Q[i - 2 * W], Q1[i], Q1[i - 1], Q1[i + 1], Q1[i - W], Q1[i + W], Q2[i], 1};
                for (int a = 0; a < NW; a++) {
                    for (int d = 0; d < NW; d++) M[a * (NW + 1) + d] += t[a] * t[d];
                    M[a * (NW + 1) + NW] += t[a] * Q[i];
                }
                cnt++;
            }
    memset(wi, 0, sizeof(int32_t) * NW);
    if (cnt < 4 * NW) { wi[6] = 4096; return; }   /* too few pixels: frame - 1 */
    for (int a = 0; a < NW; a++) M[a * (NW + 1) + a] += 1e-6 * cnt;
    lsq(M, NW, w);
    for (int a = 0; a < NW; a++) wi[a] = (int32_t)lrint(w[a] * 4096);
}

/* counts to 12-bit frequencies summing to TOT, every used token >= 1 */
static void normalize(const uint32_t *cnt, uint16_t *f)
{
    uint64_t s = 0;
    for (int t = 0; t < NTOK; t++) s += cnt[t];
    memset(f, 0, sizeof(uint16_t) * NTOK);
    if (!s) return;
    int sum = 0, big = 0;
    for (int t = 0; t < NTOK; t++) {
        if (!cnt[t]) continue;
        int v = (int)((double)cnt[t] * TOT / s);
        f[t] = (uint16_t)(v < 1 ? 1 : v), sum += f[t];
        if (cnt[t] > cnt[big] || !cnt[big]) big = t;
    }
    while (sum != TOT) {   /* fix the sum on the largest, then on any above 1 */
        const int d = TOT - sum;
        if (d > 0 || f[big] + d >= 1) { f[big] = (uint16_t)(f[big] + d), sum = TOT; break; }
        for (int t = 0; t < NTOK && sum > TOT; t++)
            if (f[t] > 1) f[t]--, sum--;
    }
}

typedef struct { uint8_t *b; size_t n, cap; uint64_t acc; int na; } bitw;
static void bw_put(bitw *w, uint32_t v, int k)
{
    if (!k) return;
    w->acc |= (uint64_t)v << w->na, w->na += k;
    while (w->na >= 8) {
        if (w->n == w->cap) w->cap = w->cap ? 2 * w->cap : 4096, w->b = realloc(w->b, w->cap);
        w->b[w->n++] = (uint8_t)w->acc, w->acc >>= 8, w->na -= 8;
    }
}
static void bw_flush(bitw *w)
{
    if (w->na) bw_put(w, 0, 8 - w->na);
}


/* decoder row passes, small so their state stays in registers */
#define PB_TOK(XS, x)                                                                                                       \
    do {                                                                                                                    \
        const uint32_t slot = (XS) & (TOT - 1);                                                                             \
        const int c = cx[x], t = sym[(size_t)c * TOT + slot];                                                               \
        const uint32_t v = fc[c][t];                                                                                        \
        (XS) = (v & 0xffff) * ((XS) >> PROB) + slot - (v >> 16);                                                            \
        if ((XS) < RANS_L && p < pe) {                                                                                      \
            (XS) = (XS) << 8 | *p++;                                                                                        \
            if ((XS) < RANS_L && p < pe) (XS) = (XS) << 8 | *p++;                                                           \
        }                                                                                                                   \
        uint32_t z;                                                                                                         \
        if (t < 32) z = (uint32_t)t;                                                                                        \
        else {                                                                                                              \
            const int ex = 5 + ((t - 32) >> 1), nbits = ex - 1;                                                             \
            while (rna < nbits && rp < end) racc |= (uint64_t)*rp++ << rna, rna += 8;                                       \
            const uint32_t lo = (uint32_t)(racc & ((1ull << nbits) - 1));                                                   \
            racc >>= nbits, rna -= nbits;                                                                                   \
            z = 1u << ex | (uint32_t)((t - 32) & 1) << (ex - 1) | lo;                                                       \
        }                                                                                                                   \
        rc[x] = unzz(z), rc[(x) + mo] = (int32_t)((z + 1) >> 1);                                                             \
    } while (0)
typedef struct { uint32_t X[NLANE]; const uint8_t *p, *pe, *rp, *end; uint64_t racc; int rna; } rstate;
/* from the two rows' residual magnitudes (mu, muu: what PB_TOK stores mo past the residuals): ctx_up without its four abs */
__attribute__((noinline)) static void row_ctx(const int32_t *restrict mu, const int32_t *restrict muu, int W, uint8_t *restrict cx)
{
    for (int x = 0; x < W; x++) {
        const uint32_t s = ((uint32_t)mu[x - 1] + 2 * (uint32_t)mu[x] + (uint32_t)mu[x + 1] + (uint32_t)muu[x]) >> 1, c = 31 - (uint32_t)__builtin_clz(2 * s + 1);
        cx[x] = (uint8_t)(c < NCTX ? c : NCTX - 1);
    }
}
__attribute__((noinline)) static void row_tokens(rstate *restrict S, size_t k, const uint8_t *restrict cx, int W, const uint8_t *restrict sym,
                                                 const uint32_t (*restrict fc)[NTOK], int32_t *restrict rc, ptrdiff_t mo)
{
    uint32_t X[NLANE] = {S->X[0], S->X[1], S->X[2], S->X[3]};
    const uint8_t *p = S->p, *const pe = S->pe, *rp = S->rp, *const end = S->end;
    uint64_t racc = S->racc;
    int rna = S->rna;
    int x = 0;
    for (; x < W && (k & (NLANE - 1)); x++, k++) PB_TOK(X[k & (NLANE - 1)], x);
    uint32_t X0 = X[0], X1 = X[1], X2 = X[2], X3 = X[3];   /* lanes 0..3 in order: four symbols a step, the lanes in registers */
    for (; x + 3 < W; x += 4, k += 4) {
        PB_TOK(X0, x);
        PB_TOK(X1, x + 1);
        PB_TOK(X2, x + 2);
        PB_TOK(X3, x + 3);
    }
    X[0] = X0, X[1] = X1, X[2] = X2, X[3] = X3;
    for (; x < W; x++, k++) PB_TOK(X[k & (NLANE - 1)], x);
    S->X[0] = X[0], S->X[1] = X[1], S->X[2] = X[2], S->X[3] = X[3], S->p = p, S->rp = rp, S->racc = racc, S->rna = rna;
}
/* the serial part of an interior row: pixels 2 .. W-2 from the row's partial sums, W and WW; -1 when a cell leaves [0, qmax] */
__attribute__((noinline)) static int row_chain(uint16_t *restrict crow, const int64_t *restrict part, const int32_t *restrict rc, int W, int64_t w0, int64_t w4,
                                              int64_t qmax)
{
    int64_t a = crow[1], b = crow[0];
    for (int x = 2; x + 1 < W; x++) {
        int64_t pp = (part[x] + w0 * a + w4 * b) >> 12;
        pp = pp < 0 ? 0 : pp > qmax ? qmax : pp;
        const int64_t v = pp + rc[x];
        if ((uint64_t)v > (uint64_t)qmax) return -1;
        crow[x] = (uint16_t)v, b = a, a = v;
    }
    return 0;
}

/* row y + 1's tokens (into rc) and row y's serial chain (from rcc) in one loop: the rANS lanes and the prediction chain are
   independent, so their latencies overlap. k: a multiple of NLANE. 0, or -1 when a cell leaves [0, qmax] */
__attribute__((noinline)) static int row_fused(rstate *restrict S, const uint8_t *restrict cx, int W, const uint8_t *restrict sym,
                                               const uint32_t (*restrict fc)[NTOK], int32_t *restrict rc, ptrdiff_t mo, uint16_t *restrict crow,
                                               const int64_t *restrict part, const int32_t *restrict rcc, int64_t w0, int64_t w4, int64_t qmax)
{
    uint32_t X0 = S->X[0], X1 = S->X[1], X2 = S->X[2], X3 = S->X[3];
    const uint8_t *p = S->p, *const pe = S->pe, *rp = S->rp, *const end = S->end;
    uint64_t racc = S->racc;
    int rna = S->rna, bad = 0;
    int64_t a = crow[1], b = crow[0];
#define PB_CH(xx)                                                                                                           \
    do {                                                                                                                    \
        int64_t pp_ = (part[xx] + w0 * a + w4 * b) >> 12;                                                                   \
        pp_ = pp_ < 0 ? 0 : pp_ > qmax ? qmax : pp_;                                                                        \
        const int64_t v_ = pp_ + rcc[xx];                                                                                   \
        bad |= (uint64_t)v_ > (uint64_t)qmax;                                                                               \
        crow[xx] = (uint16_t)v_, b = a, a = v_;                                                                             \
    } while (0)
    int x = 0, xc = 2;
    for (; x + 3 < W && xc + 4 < W; x += 4, xc += 4) {
        PB_TOK(X0, x);
        PB_CH(xc);
        PB_TOK(X1, x + 1);
        PB_CH(xc + 1);
        PB_TOK(X2, x + 2);
        PB_CH(xc + 2);
        PB_TOK(X3, x + 3);
        PB_CH(xc + 3);
    }
    for (; xc + 1 < W; xc++) PB_CH(xc);
#undef PB_CH
    uint32_t X[NLANE] = {X0, X1, X2, X3};
    for (; x < W; x++) PB_TOK(X[x & (NLANE - 1)], x);
    S->X[0] = X[0], S->X[1] = X[1], S->X[2] = X[2], S->X[3] = X[3], S->p = p, S->rp = rp, S->racc = racc, S->rna = rna;
    return bad ? -1 : 0;
}

/* an interior row's taps that do not depend on its own pixels, columns 1 .. W-2, in three passes of few live registers (one pass of
   ten taps spilled its weights: 32 % of the decode in it) */
__attribute__((noinline)) static void row_part(const uint16_t *restrict cn, const uint16_t *restrict cnn, const uint16_t *restrict a1, const uint16_t *restrict a1n,
                                               const uint16_t *restrict a1s, const uint16_t *restrict a2, int W, const int32_t *restrict w, int64_t *restrict part)
{
    {
        const int64_t w1 = w[1], w2 = w[2], w3 = w[3], w5 = w[5], c0 = (int64_t)w[12] + 2048;
        for (int x = 1; x < W - 1; x++) part[x] = c0 + w1 * cn[x] + w2 * cn[x - 1] + w3 * cn[x + 1] + w5 * cnn[x];
    }
    {
        const int64_t w6 = w[6], w7 = w[7], w8 = w[8];
        for (int x = 1; x < W - 1; x++) part[x] += w6 * a1[x] + w7 * a1[x - 1] + w8 * a1[x + 1];
    }
    {
        const int64_t w9 = w[9], w10 = w[10], w11 = w[11];
        for (int x = 1; x < W - 1; x++) part[x] += w9 * a1n[x] + w10 * a1s[x] + w11 * a2[x];
    }
}

/* one band: payload into a malloc'd buffer */
static uint8_t *enc_band(const uint16_t *q, int n, int H, int W, int b0, int nb, int32_t qmax, size_t *len)
{
    const size_t P = (size_t)H * W, N = (size_t)n * nb * W;
    int32_t w[NW];
    fit(q, n, H, W, b0, nb, w);
    uint8_t *tok = malloc(N), *ctx = malloc(N);
    int32_t *ra = calloc((size_t)3 * (W + 2), sizeof(int32_t));
    uint32_t cnt[NCTX][NTOK] = {{0}};
    bitw raw = {0};
    size_t k = 0;
    for (int f = 0; f < n; f++) {
        const uint16_t *C = q + (size_t)f * P + (size_t)b0 * W, *P1 = f ? C - P : nullptr, *P2 = f > 1 ? C - 2 * P : nullptr;
        memset(ra, 0, sizeof(int32_t) * 3 * (W + 2));
        for (int yy = 0; yy < nb; yy++) {
            int32_t *rc = ra + 1 + (size_t)(yy % 3) * (W + 2), *ru = ra + 1 + (size_t)((yy + 2) % 3) * (W + 2), *ruu = ra + 1 + (size_t)((yy + 1) % 3) * (W + 2);
            for (int x = 0; x < W; x++, k++) {
                const int32_t r = (int32_t)C[(size_t)yy * W + x] - predict(C, P1, P2, yy, x, nb, W, w, qmax);
                const int c = ctx_up(ru, ruu, x);
                const uint32_t z = zz(r);
                int t;
                if (z < 32) t = (int)z;
                else {
                    const int e = 31 - __builtin_clz(z);
                    t = 32 + 2 * (e - 5) + (int)(z >> (e - 1) & 1);
                    bw_put(&raw, z & ((1u << (e - 1)) - 1), e - 1);
                }
                tok[k] = (uint8_t)t, ctx[k] = (uint8_t)c, cnt[c][t]++;
                rc[x] = r;
            }
        }
    }
    bw_flush(&raw);
    uint16_t fr[NCTX][NTOK], cum[NCTX][NTOK];
    for (int c = 0; c < NCTX; c++) {
        normalize(cnt[c], fr[c]);
        int s = 0;
        for (int t = 0; t < NTOK; t++) cum[c][t] = (uint16_t)s, s += fr[c][t];
    }
    /* rANS, backwards from the end of a buffer */
    const size_t cap = N * 2 + 64;
    uint8_t *rb = malloc(cap), *p = rb + cap;
    uint32_t X[NLANE];
    for (int l = 0; l < NLANE; l++) X[l] = RANS_L;
    for (size_t j = N; j-- > 0;) {
        uint32_t *x = &X[j & (NLANE - 1)];
        const uint32_t f = fr[ctx[j]][tok[j]], c = cum[ctx[j]][tok[j]], xmax = ((RANS_L >> PROB) << 8) * f;
        while (*x >= xmax) *--p = (uint8_t)*x, *x >>= 8;
        *x = (*x / f << PROB) + *x % f + c;
    }
    for (int l = NLANE; l-- > 0;) p -= 4, memcpy(p, &X[l], 4);
    const uint32_t rl = (uint32_t)(rb + cap - p);
    *len = sizeof w + sizeof fr + 4 + rl + raw.n;
    uint8_t *o = malloc(*len), *d = o;
    memcpy(d, w, sizeof w), d += sizeof w;
    memcpy(d, fr, sizeof fr), d += sizeof fr;
    memcpy(d, &rl, 4), d += 4;
    memcpy(d, p, rl), d += rl;
    if (raw.n) memcpy(d, raw.b, raw.n);
    free(tok), free(ctx), free(ra), free(rb), free(raw.b);
    return o;
}

uint8_t *pb_encode(const uint16_t *q, int n, int H, int W, int B, const float *cell, int ncell, const pb_model *m, size_t *len)
{
    if (n < 1 || H < 1 || W < 1 || B < 1 || ncell < 1 || ncell > 65536) return nullptr;
    const int nband = (H + B - 1) / B;
    uint8_t **pay = calloc((size_t)nband, sizeof *pay);
    size_t *pl = calloc((size_t)nband, sizeof *pl), tot = 0;
    for (int b = 0; b < nband; b++) pay[b] = enc_band(q, n, H, W, b * B, (b + 1) * B < H ? B : H - b * B, ncell - 1, &pl[b]);
    for (int b = 0; b < nband; b++) tot += pl[b];
    const size_t hl = 4 + 5 * 4 + 4 * 4 + (size_t)ncell * 4 + (size_t)(nband + 1) * 8 + (size_t)nband * 4 + 4;
    uint8_t *s = malloc(hl + tot), *p = s;
    memcpy(p, "PBD2", 4), p += 4;
    const uint32_t hd[5] = {(uint32_t)H, (uint32_t)W, (uint32_t)n, (uint32_t)B, (uint32_t)ncell};
    memcpy(p, hd, sizeof hd), p += sizeof hd;
    const float mf[4] = {m ? m->step : 0, m ? m->gain : 0, m ? m->offset : 0, m ? m->rvar : 0};
    memcpy(p, mf, sizeof mf), p += sizeof mf;
    memcpy(p, cell, (size_t)ncell * 4), p += (size_t)ncell * 4;
    uint64_t o = 0;
    for (int b = 0; b <= nband; b++) memcpy(p, &o, 8), p += 8, o += b < nband ? pl[b] : 0;
    for (int b = 0; b < nband; b++) {
        const uint32_t c = (uint32_t)crc32(0, pay[b], (uInt)pl[b]);
        memcpy(p, &c, 4), p += 4;
    }
    const uint32_t hc = (uint32_t)crc32(0, s, (uInt)(p - s));
    memcpy(p, &hc, 4), p += 4;
    for (int b = 0; b < nband; b++) memcpy(p, pay[b], pl[b]), p += pl[b], free(pay[b]);
    free(pay), free(pl);
    *len = hl + tot;
    return s;
}

typedef struct { int H, W, n, B, ncell, nband; const float *cell; const uint8_t *off, *crc, *pay; } hdr;
static int parse(const uint8_t *s, size_t len, hdr *h)
{
    if (len < 44 || memcmp(s, "PBD2", 4)) return -1;
    h->H = (int)get32(s + 4), h->W = (int)get32(s + 8), h->n = (int)get32(s + 12), h->B = (int)get32(s + 16), h->ncell = (int)get32(s + 20);
    if (h->H < 1 || h->W < 1 || h->n < 1 || h->B < 1 || h->ncell < 1 || h->ncell > 65536) return -1;
    h->nband = (h->H + h->B - 1) / h->B;
    const size_t c0 = 40, o0 = c0 + (size_t)h->ncell * 4, k0 = o0 + (size_t)(h->nband + 1) * 8, e = k0 + (size_t)h->nband * 4;
    if (len < e + 4 || get32(s + e) != (uint32_t)crc32(0, s, (uInt)e)) return -1;
    h->cell = (const float *)(s + c0), h->off = s + o0, h->crc = s + k0, h->pay = s + e + 4;
    if (get64(h->off + (size_t)h->nband * 8) > len - (size_t)(h->pay - s)) return -1;
    (void)getf;
    return 0;
}

int pb_info(const uint8_t *s, size_t len, int *H, int *W, int *n, int *B)
{
    hdr h;
    if (parse(s, len, &h)) return -1;
    *H = h.H, *W = h.W, *n = h.n, *B = h.B;
    return 0;
}


/* bands whose payload CRC matched, by (CRC, band, length): windows decode a band again (their rows overlap), and the CRC was 6 % of a
   decode. An open-addressed set of 2^20 keys; when full, bands are simply checked again */
#include <stdatomic.h>
enum { CRCSET = 1 << 20 };
static _Atomic uint64_t crcset[CRCSET];
static uint64_t crc_key(uint32_t c, int b, uint64_t n) { return ((uint64_t)c << 32 ^ (uint64_t)b << 20 ^ n * 0x9E3779B97F4A7C15ull) | 1; }
static int crc_seen(uint32_t c, int b, uint64_t n)
{
    static int always = -1;
    if (always < 0) always = getenv("RECON_PB_RECRC") != nullptr;
    if (always) return 0;
    const uint64_t k = crc_key(c, b, n);
    for (uint64_t i = k >> 1, j = 0; j < 64; j++, i++) {
        const uint64_t v = atomic_load_explicit(&crcset[i & (CRCSET - 1)], memory_order_relaxed);
        if (v == k) return 1;
        if (!v) return 0;
    }
    return 0;
}
static void crc_mark(uint32_t c, int b, uint64_t n)
{
    const uint64_t k = crc_key(c, b, n);
    for (uint64_t i = k >> 1, j = 0; j < 64; j++, i++) {
        uint64_t z = 0;
        _Atomic uint64_t *s = &crcset[i & (CRCSET - 1)];
        if (atomic_load_explicit(s, memory_order_relaxed) == k || atomic_compare_exchange_strong(s, &z, k) || z == k) return;
    }
}
/* a decode's scratch, kept per thread and grown as needed (a band's ring of three frames is 1 MB: fresh pages for every band were
   ~8 % of a decode in page clearing) */
static void *tl_buf(int i, size_t n)
{
    static _Thread_local void *b[5];
    static _Thread_local size_t sz[5];
    if (n > sz[i]) free(b[i]), b[i] = malloc(n), sz[i] = b[i] ? n : 0;
    return b[i];
}
/* band b's frames 0 .. upto-1; rows [r0, r1) of it into the outputs */
static int dec_band(const hdr *h, int b, int upto, int r0, int r1, float *f32, uint16_t *qo)
{
    const int W = h->W, b0 = b * h->B, nb = b0 + h->B < h->H ? h->B : h->H - b0, nr = r1 - r0;
    const uint64_t a = get64(h->off + (size_t)b * 8), e = get64(h->off + (size_t)(b + 1) * 8);
    if (e < a) return -1;
    const uint8_t *s = h->pay + a, *end = h->pay + e;
    const uint32_t want = get32(h->crc + (size_t)b * 4);
    if (!crc_seen(want, b, e - a)) {   /* a band verified once in this process is not checked again (RECON_PB_RECRC=1: always) */
        if (want != (uint32_t)crc32(0, s, (uInt)(e - a))) return -1;
        crc_mark(want, b, e - a);
    }
    const size_t hdrb = NW * 4 + NCTX * NTOK * 2 + 4;
    if (e - a < hdrb + 4 * NLANE) return -1;
    int32_t w[NW];
    uint16_t fr[NCTX][NTOK];
    memcpy(w, s, sizeof w), memcpy(fr, s + sizeof w, sizeof fr);
    const uint32_t rl = get32(s + sizeof w + sizeof fr);
    const uint8_t *p = s + hdrb, *pe = p + rl;
    if (rl < 4 * NLANE || pe > end) return -1;
    /* decode tables: per context the token of each slot, its frequency and cumulative start */
    uint8_t *sym = tl_buf(0, (size_t)NCTX * TOT);
    uint32_t fc[NCTX][NTOK];
    for (int c = 0; c < NCTX; c++) {
        int sum = 0;
        for (int t = 0; t < NTOK; t++) {
            fc[c][t] = (uint32_t)fr[c][t] | (uint32_t)sum << 16;
            if (fr[c][t]) memset(sym + (size_t)c * TOT + sum, t, fr[c][t]);
            sum += fr[c][t];
        }
        if (sum && sum != TOT) return -1;
        if (!sum) memset(sym + (size_t)c * TOT, 0, TOT);
    }
    rstate S = {.pe = pe, .rp = pe, .end = end};
    for (int l = 0; l < NLANE; l++) S.X[l] = get32(p), p += 4;
    S.p = p;
    const size_t N = (size_t)nb * W;
    uint16_t *ring = tl_buf(1, sizeof(uint16_t) * N * 3);
    const ptrdiff_t mo = (ptrdiff_t)3 * (W + 2);   /* rows of residuals, then of their magnitudes */
    int32_t *ra = tl_buf(2, sizeof(int32_t) * (size_t)6 * (W + 2));   /* (cleared each frame) */
    const int32_t qmax = h->ncell - 1;
    int64_t *part = tl_buf(3, sizeof(int64_t) * (size_t)W);
    uint8_t *cx = tl_buf(4, (size_t)W);
    size_t k = 0;
    int bad = 0;
    for (int f = 0; f < upto && !bad; f++) {
        uint16_t *C = ring + (size_t)(f % 3) * N, *P1 = f ? ring + (size_t)((f + 2) % 3) * N : nullptr, *P2 = f > 1 ? ring + (size_t)((f + 1) % 3) * N : nullptr;
        memset(ra, 0, sizeof(int32_t) * 6 * (W + 2));
        static int nofuse = -1;   /* RECON_PB_NOFUSE=1: each row's tokens before its chain (A/B) */
        if (nofuse < 0) nofuse = getenv("RECON_PB_NOFUSE") != nullptr;
        /* row 0's tokens; then in row yy's pass row yy + 1's contexts and tokens (fused with row yy's chain when that is fast) */
        row_ctx(ra + 1 + 2 * (W + 2) + mo, ra + 1 + (W + 2) + mo, W, cx);
        row_tokens(&S, k, cx, W, sym, (const uint32_t (*)[NTOK])fc, ra + 1, mo);
        k += (size_t)W;
        for (int yy = 0; yy < nb; yy++) {
            int32_t *rc = ra + 1 + (size_t)(yy % 3) * (W + 2), *rn = ra + 1 + (size_t)((yy + 1) % 3) * (W + 2),
                    *rcm = ra + 1 + (size_t)((yy + 2) % 3) * (W + 2);   /* rows yy, yy + 1 and yy - 1 */
            const int next = yy + 1 < nb;
            if (next) row_ctx(rc + mo, rcm + mo, W, cx);   /* row yy + 1's: from rows yy and yy - 1 */
            const int fastrow = P2 && yy >= 2 && yy + 1 < nb && W > 4;
            uint16_t *crow = C + (size_t)yy * W;
            int tok = next;   /* row yy + 1's tokens still to decode */
            if (fastrow) {   /* the taps that do not depend on this row's pixels, for the whole row at once */
                const uint16_t *cn = C + (size_t)(yy - 1) * W, *cnn = cn - W, *a1 = P1 + (size_t)yy * W, *a1n = a1 - W, *a1s = a1 + W, *a2 = P2 + (size_t)yy * W;
                row_part(cn, cnn, a1, a1n, a1s, a2, W, w, part);
                for (int x = 0; x < 2 && !bad; x++) {
                    const int32_t v2 = predict(C, P1, P2, yy, x, nb, W, w, qmax) + rc[x];
                    if (v2 < 0 || v2 > qmax) bad = 1;
                    else crow[x] = (uint16_t)v2;
                }
                if (!bad) {
                    if (next && !nofuse && !(k & (NLANE - 1))) {
                        if (row_fused(&S, cx, W, sym, (const uint32_t (*)[NTOK])fc, rn, mo, crow, part, rc, w[0], w[4], qmax)) bad = 1;
                        k += (size_t)W, tok = 0;
                    } else if (row_chain(crow, part, rc, W, w[0], w[4], qmax)) bad = 1;
                }
                if (!bad) {
                    const int32_t v2 = predict(C, P1, P2, yy, W - 1, nb, W, w, qmax) + rc[W - 1];
                    if (v2 < 0 || v2 > qmax) bad = 1;
                    else crow[W - 1] = (uint16_t)v2;
                }
            } else
                for (int x = 0; x < W && !bad; x++) {
                    const int32_t v2 = predict(C, P1, P2, yy, x, nb, W, w, qmax) + rc[x];
                    if (v2 < 0 || v2 > qmax) bad = 1;
                    else crow[x] = (uint16_t)v2;
                }
            if (!bad && tok) {
                row_tokens(&S, k, cx, W, sym, (const uint32_t (*)[NTOK])fc, rn, mo);
                k += (size_t)W;
            }
            if (bad) break;
            const int y = b0 + yy;
            if (y >= r0 && y < r1) {
                const size_t o = ((size_t)f * nr + (y - r0)) * W;
                const uint16_t *cr = C + (size_t)yy * W;
                if (qo) memcpy(qo + o, cr, sizeof(uint16_t) * W);
                if (f32)
                    for (int x = 0; x < W; x++) f32[o + x] = h->cell[cr[x]];
            }
        }
    }
    return bad ? -1 : 0;
}

int pb_decode(const uint8_t *s, size_t len, int upto, int r0, int r1, float *f32, uint16_t *q)
{
    hdr h;
    if (parse(s, len, &h)) return -1;
    if (upto <= 0 || upto > h.n) upto = h.n;
    if (r1 <= r0) r0 = 0, r1 = h.H;
    if (r0 < 0 || r1 > h.H) return -1;
    for (int b = r0 / h.B; b * h.B < r1; b++)
        if (dec_band(&h, b, upto, r0, r1, f32, q)) return -1;
    return 0;
}
