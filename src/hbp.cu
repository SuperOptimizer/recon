#include "hbp.h"
#include "fbp.h"
#include "fft.h"
#include "recon.h"
#include "gmem.h"
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct hbp {
    hbp_geo g;
    int T, D, PG, L, ntx, nty, chunk;
    int ref;    /* 1: decim_k (the reference for decim2_k) */
    int pairs;  /* decim3_k (os 2; RECON_HBP_PAIRS=0: decim2_k) */
    int fast;   /* floors on the FP32 pipe (ffloor); RECON_HBP_F2I=1: the conversion instructions (A/B) */
    int span;   /* decim2_k: shared columns per row of a group over a super-tile (HB_ST x HB_ST tiles); 0: decim_k */
    float os;   /* window samples per detector column */   /* chunk: tiles per pass (the group rows of a pass fit the buffer) */
    float *d_cs, *d_gcs, *d_dec;   /* per row (cos, sin, u0, 0); per group (cos, sin); group rows: tiles x PG x L */
    float *d_dec2;   /* hbp_run2's second slice's group rows (allocated on first use) */
    size_t ndec;
};

/* Keys cubic (a = -0.5) through p0..p3 at t in [0, 1) between p1 and p2 */
__device__ __forceinline__ float keys(float p0, float p1, float p2, float p3, float t)
{
    return p1 + 0.5f * t * (p2 - p0 + t * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3 + t * (3.0f * (p1 - p2) + p3 - p0)));
}
/* Lanczos-3 through r[i-2] .. r[i+3] at i + t, the weights normalised to sum 1 (--interp 2) */
__device__ __forceinline__ float lz3(const float *r, int i, float t)
{
    float s = 0, w = 0;
#pragma unroll
    for (int k = -2; k <= 3; k++) {
        const float x = (float)k - t, px = 3.14159265f * x;
        const float c = fabsf(x) < 1e-6f ? 1.0f : 3.0f * __sinf(px) * __sinf(px / 3.0f) / (px * px);
        s += c * r[i + k], w += c;
    }
    return s / w;
}
/* sample i + t of r (length L): linear, Keys (interp 1) or Lanczos-3 (2) where its taps fit */
__device__ __forceinline__ float samp(const float *r, int L, int i, float t, int interp)
{
    if (interp == 2 && i >= 2 && i + 3 < L) return lz3(r, i, t);
    if (interp && i >= 1 && i + 2 < L) return keys(r[i - 1], r[i], r[i + 1], r[i + 2], t);
    return r[i] + t * (r[i + 1] - r[i]);
}
__device__ __forceinline__ float rowat(const float *__restrict__ r, int Wo, float U, int interp)
{
    if (!(U >= 0.0f && U < (float)(Wo - 1))) return 0.0f;
    const int i = (int)U;
    const float t = U - i, a = __ldg(r + i), b = __ldg(r + i + 1);
    if (interp == 2 && i >= 2 && i + 3 < Wo) return lz3(r, i, t);
    if (interp && i >= 1 && i + 2 < Wo) return keys(__ldg(r + i - 1), a, b, __ldg(r + i + 2), t);
    return a + t * (b - a);
}

/* floor of u (|u| < 2^22) on the FP32 pipe: u + 1.5 2^23 rounds u to an integer in the mantissa's low bits; one step down where that
   rounded up. The same i and t = u - i as (int)u, u - i for u >= 0 (truncation), without the conversion unit's quarter-rate F2I / I2F.
   __fadd_rn keeps fast math from folding (u + C) - C into u */
/* the same for 0 <= u < 2^23 in four instructions: u + 2^23 rounded down is floor(u) + 2^23 exactly */
__device__ __forceinline__ int ffloor0(float u, float *t)
{
    const float m = __fadd_rd(u, 8388608.0f);
    *t = u - __fadd_rn(m, -8388608.0f);
    return __float_as_int(m) - 0x4B000000;
}
__device__ __forceinline__ int ffloor(float u, float *t)
{
    const float m = __fadd_rn(u, 12582912.0f);
    float f = __fadd_rn(m, -12582912.0f);
    int i = __float_as_int(m) - 0x4B400000;
    if (f > u) f -= 1.0f, i -= 1;
    *t = u - f;
    return i;
}

__global__ void direct_k(hbp_geo g, const float *__restrict__ sino, const float4 *__restrict__ cs, float *__restrict__ out)
{
    const int ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= g.nx || iy >= g.ny) return;
    const float x = g.x0 + ix * g.dx, y = g.y0 + iy * g.dx;
    float acc = 0;
    for (int i = 0; i < g.P; i++) {
        const float4 c = cs[i];
        acc += rowat(sino + (size_t)i * g.Wo, g.Wo, c.z + x * c.x + y * c.y, g.interp);
    }
    out[(size_t)iy * g.nx + ix] += acc;
}

void hbp_direct(const hbp *h, const float *sino, float *out)
{
    const hbp_geo *g = &h->g;
    const dim3 blk = {32, 8, 1}, grd = {(unsigned)((g->nx + 31) / 32), (unsigned)((g->ny + 7) / 8), 1};
    direct_k<<<grd, blk>>>(*g, sino, (const float4 *)h->d_cs, out);
}

/* group rows: thread per (window column j, group a, tile); the tile centre on window column (L - 1) / 2 */
__global__ void decim_k(hbp_geo g, int T, int D, int PG, int L, float os, int ntx, int t0, const float *__restrict__ sino, const float4 *__restrict__ cs,
                        float *__restrict__ dec)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, a = blockIdx.y, lt = blockIdx.z, tile = t0 + lt;
    if (j >= L) return;
    const int tx = tile % ntx, ty = tile / ntx;
    const float cx = g.x0 + (tx * T + 0.5f * (T - 1)) * g.dx, cy = g.y0 + (ty * T + 0.5f * (T - 1)) * g.dx, o = (j - 0.5f * (L - 1)) / os;
    const int i0 = a * D, i1 = min(i0 + D, g.P);
    float acc = 0;
    for (int i = i0; i < i1; i++) {
        const float4 c = cs[i];
        acc += rowat(sino + (size_t)i * g.Wo, g.Wo, c.z + cx * c.x + cy * c.y + o, g.interp);
    }
    dec[((size_t)lt * PG + a) * L + j] = acc;
}

/* the same sums, a block per (group, super-tile of HB_ST x HB_ST tiles): the group's rows over the columns the super-tile's windows
   reach are staged in shared memory once (coalesced) and every window of its tiles is summed from there; the arithmetic is decim_k's
   (same U, same linear interpolation, same order), so the group rows agree bit for bit. Linear interpolation only */
enum { HB_ST = 4, HB_J = 4 };
__global__ void decim2_k(hbp_geo g, int T, int D, int PG, int L, float os, int ntx, int nty, int t0, int span, const float *__restrict__ sino,
                         const float4 *__restrict__ cs, float *__restrict__ dec, int fast)
{
    extern __shared__ float4 sm4[];   /* D float4 (the rows' cos, sin, u0), D ints (first staged column), D x span floats */
    const int a = blockIdx.y, nsx = (ntx + HB_ST - 1) / HB_ST, st = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int stx = st % nsx, sty = t0 / ntx / HB_ST + st / nsx;   /* t0: the first tile of a row of super-tiles */
    const int tx0 = stx * HB_ST, ty0 = sty * HB_ST, tx1 = min(tx0 + HB_ST, ntx) - 1, ty1 = min(ty0 + HB_ST, nty) - 1;
    if (ty0 >= nty) return;
    float4 *c4 = sm4;
    int *s0 = (int *)(c4 + D);
    float *sm = (float *)(s0 + D);
    const int i0 = a * D, nd = min(D, g.P - i0);
    const float h = 0.5f * (L - 1) / os;
    const float cx0 = g.x0 + (tx0 * T + 0.5f * (T - 1)) * g.dx, cx1 = g.x0 + (tx1 * T + 0.5f * (T - 1)) * g.dx;
    const float cy0 = g.y0 + (ty0 * T + 0.5f * (T - 1)) * g.dx, cy1 = g.y0 + (ty1 * T + 0.5f * (T - 1)) * g.dx;
    for (int r = tid; r < nd; r += nt) {
        const float4 c = cs[i0 + r];
        c4[r] = c;
        s0[r] = (int)floorf(c.z + fminf(cx0 * c.x, cx1 * c.x) + fminf(cy0 * c.y, cy1 * c.y) - h) - 2;
    }
    __syncthreads();
    for (int k = tid; k < nd * span; k += nt) {
        const int r = k / span, col = s0[r] + k % span;
        sm[k] = col >= 0 && col < g.Wo ? __ldg(sino + (size_t)(i0 + r) * g.Wo + col) : 0.0f;
    }
    __syncthreads();
    /* each thread: HB_J window columns j, j + LQ, ... of one tile (LQ = ceil(L / HB_J)); a row's tile-centre term once for them all */
    const int ntl = (tx1 - tx0 + 1) * (ty1 - ty0 + 1), LQ = (L + HB_J - 1) / HB_J, nout = ntl * LQ;
    const float wmax = (float)(g.Wo - 1), omin = (0 - 0.5f * (L - 1)) / os, omax = (L - 1 - 0.5f * (L - 1)) / os;
    for (int k = tid; k < nout; k += nt) {
        const int lt = k / LQ, j0 = k % LQ, tx = tx0 + lt % (tx1 - tx0 + 1), ty = ty0 + lt / (tx1 - tx0 + 1);
        const float cx = g.x0 + (tx * T + 0.5f * (T - 1)) * g.dx, cy = g.y0 + (ty * T + 0.5f * (T - 1)) * g.dx;
        float o[HB_J], acc[HB_J];
#pragma unroll
        for (int m = 0; m < HB_J; m++) o[m] = (j0 + m * LQ - 0.5f * (L - 1)) / os, acc[m] = 0;
        for (int r = 0; r < nd; r++) {
            const float4 c = c4[r];
            const float b = c.z + cx * c.x + cy * c.y;   /* as decim_k's U before + o: the same roundings */
            const float *row = sm + r * span - s0[r];
            if (b + omin >= 0.0f && b + omax < wmax) {   /* the whole window on the detector */
#pragma unroll
                for (int m = 0; m < HB_J; m++) {
                    const float U = b + o[m];
                    float t;
                    const int i = fast ? ffloor(U, &t) : (int)U;
                    if (!fast) t = U - i;
                    const float va = row[i], vb = row[i + 1];
                    acc[m] += va + t * (vb - va);
                }
            } else {
#pragma unroll
                for (int m = 0; m < HB_J; m++) {
                    const float U = b + o[m];
                    if (!(U >= 0.0f && U < wmax)) continue;
                    const int i = (int)U;
                    const float t = U - i, va = row[i], vb = row[i + 1];
                    acc[m] += va + t * (vb - va);
                }
            }
        }
        float *d = dec + ((size_t)(ty * ntx + tx - t0) * PG + a) * L;
#pragma unroll
        for (int m = 0; m < HB_J; m++)
            if (j0 + m * LQ < L) d[j0 + m * LQ] = acc[m];
    }
}

/* decim2_k at os 2 with window columns taken in pairs: columns 2p and 2p + 1 lie half a detector column apart, so one floor per row
   serves a thread's pairs and the pair's samples share their staged values (two or three reads for two samples, not four). Each
   thread HB_J2 pairs p, p + PQ, ...; neighbouring threads take neighbouring pairs (neighbouring staged columns: no bank conflicts).
   The samples' positions are b + o (j) rounded once per row instead of per column: the group rows agree with decim2_k's to float
   rounding (not bit for bit) */
template <int HB_J2, int BL>
__global__ void decim3_k(hbp_geo g, int T, int D, int PG, int L, int ntx, int nty, int t0, int span, const float *__restrict__ sino,
                         const float4 *__restrict__ cs, float *__restrict__ dec, int dbg)
{
    extern __shared__ float4 sm4[];
    const int a = blockIdx.y, nsx = (ntx + HB_ST - 1) / HB_ST, st = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int stx = st % nsx, sty = t0 / ntx / HB_ST + st / nsx;
    const int tx0 = stx * HB_ST, ty0 = sty * HB_ST, tx1 = min(tx0 + HB_ST, ntx) - 1, ty1 = min(ty0 + HB_ST, nty) - 1;
    if (ty0 >= nty) return;
    float4 *c4 = sm4;
    int *s0 = (int *)(c4 + D);
    float *sm = (float *)(s0 + D);
    const int i0 = a * D, nd = min(D, g.P - i0);
    const float h = 0.25f * (L - 1);   /* os 2 */
    const float cx0 = g.x0 + (tx0 * T + 0.5f * (T - 1)) * g.dx, cx1 = g.x0 + (tx1 * T + 0.5f * (T - 1)) * g.dx;
    const float cy0 = g.y0 + (ty0 * T + 0.5f * (T - 1)) * g.dx, cy1 = g.y0 + (ty1 * T + 0.5f * (T - 1)) * g.dx;
    for (int r = tid; r < nd; r += nt) {
        const float4 c = cs[i0 + r];
        c4[r] = c;
        s0[r] = (int)floorf(c.z + fminf(cx0 * c.x, cx1 * c.x) + fminf(cy0 * c.y, cy1 * c.y) - h) - 2;
    }
    __syncthreads();
    if (dbg & 8) {   /* (the previous staging: an element per thread, a division per element) */
        for (int k = tid; k < nd * span; k += nt) {
            const int r = k / span, col = s0[r] + k % span;
            sm[k] = col >= 0 && col < g.Wo ? __ldg(sino + (size_t)(i0 + r) * g.Wo + col) : 0.0f;
        }
    } else if (!(dbg & 1)) {   /* a warp per row, its lanes along the row: no division, coalesced */
        const int lane = tid & 31, nw = nt >> 5;
        for (int r = tid >> 5; r < nd; r += nw) {
            const int c0 = s0[r];
            const float *src = sino + (size_t)(i0 + r) * g.Wo;
            float *dst = sm + r * span;
            if (c0 >= 0 && c0 + span <= g.Wo)
                for (int c = lane; c < span; c += 32) dst[c] = __ldg(src + c0 + c);
            else
                for (int c = lane; c < span; c += 32) {
                    const int col = c0 + c;
                    dst[c] = col >= 0 && col < g.Wo ? __ldg(src + col) : 0.0f;
                }
        }
    }
    __syncthreads();
    const int ntl = (tx1 - tx0 + 1) * (ty1 - ty0 + 1), NP = (L + 1) / 2, PQ = (NP + HB_J2 - 1) / HB_J2, nout = ntl * PQ;
    const float wmax = (float)(g.Wo - 1);
    for (int k = tid; k < nout; k += nt) {
        const int lt = k / PQ, p0 = k % PQ, tx = tx0 + lt % (tx1 - tx0 + 1), ty = ty0 + lt / (tx1 - tx0 + 1);
        const float cx = g.x0 + (tx * T + 0.5f * (T - 1)) * g.dx, cy = g.y0 + (ty * T + 0.5f * (T - 1)) * g.dx;
        float ae[HB_J2], ao[HB_J2];
#pragma unroll
        for (int m = 0; m < HB_J2; m++) ae[m] = ao[m] = 0;

        for (int r = 0; r < ((dbg & 2) ? 0 : nd); r++) {
            const float4 c = c4[r];
            const float b = c.z + cx * c.x + cy * c.y;
            const float *row = sm + r * span - s0[r];
            if (b - h >= 0.0f && b + h + 1.0f < wmax) {   /* every sample (and the extra column a pair may read) on the detector */
                float t;
                const int i = ffloor(b - h + (float)p0, &t);   /* sample 2 p0; sample 2 p0 + 1 is half a column on */
                const float *q = row + i;
                if (BL == 2) {   /* branch-free with per-row weights: the even sample (1 - t, t) on (va, vb), the odd one (wa, wb, wc)
                                    on (va, vb, vc); fused multiply-adds, no selects per sample (float rounding differs from BL 1) */
                    const int lo = t < 0.5f;
                    const float t2 = lo ? t + 0.5f : t - 0.5f, e0 = 1.0f - t, wa = lo ? 1.0f - t2 : 0.0f, wb = lo ? t2 : 1.0f - t2, wc = lo ? 0.0f : t2;
#pragma unroll
                    for (int m = 0; m < HB_J2; m++) {
                        const float va = q[m * PQ], vb = q[m * PQ + 1], vc = q[m * PQ + 2];
                        ae[m] = fmaf(t, vb, fmaf(e0, va, ae[m]));
                        ao[m] = fmaf(wc, vc, fmaf(wb, vb, fmaf(wa, va, ao[m])));
                    }
                } else if (BL) {   /* branch-free: three reads, the odd sample's pair selected */
                    const int lo = t < 0.5f;
                    const float t2 = lo ? t + 0.5f : t - 0.5f;
#pragma unroll
                    for (int m = 0; m < HB_J2; m++) {
                        const float va = q[m * PQ], vb = q[m * PQ + 1], vc = q[m * PQ + 2], x = lo ? va : vb, y = lo ? vb : vc;
                        ae[m] += va + t * (vb - va), ao[m] += x + t2 * (y - x);
                    }
                } else if (t < 0.5f) {
                    const float t2 = t + 0.5f;
#pragma unroll
                    for (int m = 0; m < HB_J2; m++) {
                        const float va = q[m * PQ], d = q[m * PQ + 1] - va;
                        ae[m] += va + t * d, ao[m] += va + t2 * d;
                    }
                } else {
                    const float t2 = t - 0.5f;
#pragma unroll
                    for (int m = 0; m < HB_J2; m++) {
                        const float va = q[m * PQ], vb = q[m * PQ + 1], vc = q[m * PQ + 2];
                        ae[m] += va + t * (vb - va), ao[m] += vb + t2 * (vc - vb);
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < HB_J2; m++)
                    for (int e = 0; e < 2; e++) {
                        const float U = b + (2 * (p0 + m * PQ) + e - 0.5f * (L - 1)) * 0.5f;
                        if (!(U >= 0.0f && U < wmax)) continue;
                        const int i = (int)U;
                        const float t = U - i, va = row[i], vb = row[i + 1];
                        (e ? ao : ae)[m] += va + t * (vb - va);
                    }
            }
        }
        float *d = dec + ((size_t)(ty * ntx + tx - t0) * PG + a) * L;
        if ((dbg & 4) && ae[0] != 12345.0f) continue;
        if (!(L & 1) && !(dbg & 32))   /* an even row (tile 64: L 186): each pair one 8-byte store (j even: aligned) */
#pragma unroll
            for (int m = 0; m < HB_J2; m++) {
                const int j = 2 * (p0 + m * PQ);
                if (j < L) *(float2 *)(d + j) = make_float2(ae[m], ao[m]);
            }
        else
#pragma unroll
            for (int m = 0; m < HB_J2; m++) {
                const int j = 2 * (p0 + m * PQ);
                if (j < L) d[j] = ae[m];
                if (j + 1 < L) d[j + 1] = ao[m];
            }
    }
}

enum { HB_A = 16, HB_LMAX = 384 };   /* groups per shared-memory chunk; the longest window */
/* tile backprojection: block per tile, 32 x 8 threads, each thread T / 8 rows of the tile; group rows staged in shared memory */
__global__ void tile_k(hbp_geo g, int T, int PG, int L, float os, int ntx, int t0, const float *__restrict__ dec, const float2 *__restrict__ gcs, float *__restrict__ out, int fast)
{
    __shared__ float sh[HB_A * HB_LMAX];
    __shared__ float2 sc[HB_A];
    const int lt = blockIdx.x, tile = t0 + lt, tx = tile % ntx, ty = tile / ntx;
    const int lx = threadIdx.x, ly = threadIdx.y, nt = blockDim.x * blockDim.y, tid = ly * blockDim.x + lx;
    const int rows = (T + 7) / 8;
    float acc[16];
    for (int k = 0; k < 16; k++) acc[k] = 0;
    const float h = 0.5f * (L - 1);
    for (int a0 = 0; a0 < PG; a0 += HB_A) {
        const int na = min(HB_A, PG - a0);
        __syncthreads();
        for (int i = tid; i < na * L; i += nt) sh[i] = dec[((size_t)lt * PG + a0) * L + i];
        if (tid < na) sc[tid] = gcs[a0 + tid];
        __syncthreads();
        for (int cxi = lx; cxi < T; cxi += 32) {
            const float ox = (cxi - 0.5f * (T - 1)) * g.dx * os;
            for (int k = 0; k < rows; k++) {
                const int cyi = ly + 8 * k;
                if (cyi >= T) break;
                const float oy = (cyi - 0.5f * (T - 1)) * g.dx * os;
                float s = 0;
                if (fast)   /* linear: the same u, i, t and sum, the floor on the FP32 pipe */
                    for (int a = 0; a < na; a++) {
                        const float u = h + ox * sc[a].x + oy * sc[a].y;
                        float t;
                        const int i = ffloor0(u, &t);   /* (u >= 0: the window's half-width exceeds the tile's reach) */
                        const float *r = sh + a * L;
                        s += r[i] + t * (r[i + 1] - r[i]);
                    }
                else
                    for (int a = 0; a < na; a++) {
                        const float u = h + ox * sc[a].x + oy * sc[a].y;
                        const int i = (int)u;
                        const float t = u - i, *r = sh + a * L;
                        s += samp(r, L, i, t, g.interp);
                    }
                acc[(cxi / 32) * rows + k] += s;
            }
        }
    }
    for (int cxi = lx; cxi < T; cxi += 32)
        for (int k = 0; k < rows; k++) {
            const int cyi = ly + 8 * k, ix = tx * T + cxi, iy = ty * T + cyi;
            if (cyi < T && ix < g.nx && iy < g.ny) out[(size_t)iy * g.nx + ix] += acc[(cxi / 32) * rows + k];
        }
}

/* tile_k with the tile size a template constant: its accumulators then stay in registers (tile_k indexes them at run time, so they
   lived in local memory: ncu at 8847^2, P 13000, tile 32: 54 % of its L1 sectors). The same operations in the same order: the
   output is bit-identical */
template <int T>
__global__ void tile_t(hbp_geo g, int PG, int L, float os, int ntx, int t0, const float *__restrict__ dec, const float2 *__restrict__ gcs, float *__restrict__ out, int fast)
{
    constexpr int NCX = (T + 31) / 32, ROWS = (T + 7) / 8;
    __shared__ float sh[HB_A * HB_LMAX];
    __shared__ float2 sc[HB_A];
    const int lt = blockIdx.x, tile = t0 + lt, tx = tile % ntx, ty = tile / ntx;
    const int lx = threadIdx.x, ly = threadIdx.y, nt = blockDim.x * blockDim.y, tid = ly * blockDim.x + lx;
    float acc[NCX * ROWS];
#pragma unroll
    for (int k = 0; k < NCX * ROWS; k++) acc[k] = 0;
    const float h = 0.5f * (L - 1);
    for (int a0 = 0; a0 < PG; a0 += HB_A) {
        const int na = min(HB_A, PG - a0);
        __syncthreads();
        for (int i = tid; i < na * L; i += nt) sh[i] = dec[((size_t)lt * PG + a0) * L + i];
        if (tid < na) sc[tid] = gcs[a0 + tid];
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NCX; c++) {
            const int cxi = lx + 32 * c;
            if (cxi >= T) break;
            const float ox = (cxi - 0.5f * (T - 1)) * g.dx * os;
#pragma unroll
            for (int k = 0; k < ROWS; k++) {
                const int cyi = ly + 8 * k;
                if (cyi >= T) break;
                const float oy = (cyi - 0.5f * (T - 1)) * g.dx * os;
                float s = 0;
                if (fast)
                    for (int a = 0; a < na; a++) {
                        const float u = h + ox * sc[a].x + oy * sc[a].y;
                        float tt;
                        const int i = ffloor0(u, &tt);
                        const float *r = sh + a * L;
                        s += r[i] + tt * (r[i + 1] - r[i]);
                    }
                else
                    for (int a = 0; a < na; a++) {
                        const float u = h + ox * sc[a].x + oy * sc[a].y;
                        const int i = (int)u;
                        const float tt = u - i, *r = sh + a * L;
                        s += samp(r, L, i, tt, g.interp);
                    }
                acc[c * ROWS + k] += s;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NCX; c++) {
        const int cxi = lx + 32 * c;
        if (cxi >= T) break;
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
            const int cyi = ly + 8 * k, ix = tx * T + cxi, iy = ty * T + cyi;
            if (cyi < T && ix < g.nx && iy < g.ny) out[(size_t)iy * g.nx + ix] += acc[c * ROWS + k];
        }
    }
}

/* tile_t2 with the slice pair packed as half2 (the default for pairs; RECON_HBP_HALF=0: tile_t2): the two slices' group rows staged as one half2 a sample (one shared
   read for both), interpolated and summed over a chunk of HB_A groups with packed half arithmetic (HFMA2), each chunk's sum added to
   float accumulators. Linear interpolation only (no --interp). Rounding: a half per staged sample and per chunk sum */
/* each chunk's staged samples are scaled by a power of two (exact) that puts its largest at 2^11, so a chunk's sum of HB_A stays below
   half's range and its small samples stay normal (a group row's samples are ~1e-4 on PHerc0306B: unscaled, half's subnormals and its
   6e-5 normal minimum cost a 6 % bias; a fixed 4096 overflowed on the test phantom's larger values) */
template <int T>
__global__ void tile_th2(hbp_geo g, int PG, int L, float os, int ntx, int t0, const float *__restrict__ dec0, const float *__restrict__ dec1,
                         const float2 *__restrict__ gcs, float *__restrict__ out0, float *__restrict__ out1)
{
    constexpr int NCX = (T + 31) / 32, ROWS = (T + 7) / 8;
    extern __shared__ __half2 shh[];
    __shared__ float2 sc[HB_A];
    const int lt = blockIdx.x, tile = t0 + lt, tx = tile % ntx, ty = tile / ntx;
    const int lx = threadIdx.x, ly = threadIdx.y, nt = blockDim.x * blockDim.y, tid = ly * blockDim.x + lx;
    float acc0[NCX * ROWS], acc1[NCX * ROWS];
#pragma unroll
    for (int k = 0; k < NCX * ROWS; k++) acc0[k] = acc1[k] = 0;
    const float h = 0.5f * (L - 1);
    __shared__ int smax;
    for (int a0 = 0; a0 < PG; a0 += HB_A) {
        const int na = min(HB_A, PG - a0);
        __syncthreads();
        if (tid == 0) smax = 0;
        __syncthreads();
        float m = 0;
        for (int i = tid; i < na * L; i += nt) {
            const size_t o = ((size_t)lt * PG + a0) * L + i;
            m = fmaxf(m, fmaxf(fabsf(dec0[o]), fabsf(dec1[o])));
        }
        for (int s = 16; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        if ((tid & 31) == 0) atomicMax(&smax, __float_as_int(m));
        __syncthreads();
        const float mx = __int_as_float(smax), sc2 = mx > 0.0f ? exp2f(floorf(log2f(2048.0f / mx))) : 1.0f, inv = 1.0f / sc2;
        for (int i = tid; i < na * L; i += nt) {
            const size_t o = ((size_t)lt * PG + a0) * L + i;
            shh[i] = __floats2half2_rn(sc2 * dec0[o], sc2 * dec1[o]);
        }
        if (tid < na) sc[tid] = gcs[a0 + tid];
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NCX; c++) {
            const int cxi = lx + 32 * c;
            if (cxi >= T) break;
            const float ox = (cxi - 0.5f * (T - 1)) * g.dx * os;
#pragma unroll
            for (int k = 0; k < ROWS; k++) {
                const int cyi = ly + 8 * k;
                if (cyi >= T) break;
                const float oy = (cyi - 0.5f * (T - 1)) * g.dx * os;
                __half2 s = __float2half2_rn(0.0f);
                for (int a = 0; a < na; a++) {
                    const float u = h + ox * sc[a].x + oy * sc[a].y;
                    float tt;
                    const int i = ffloor0(u, &tt);
                    const __half2 *rr = shh + a * L, va = rr[i], vb = rr[i + 1];
                    s = __hadd2(s, __hfma2(__float2half2_rn(tt), __hsub2(vb, va), va));
                }
                const float2 f = __half22float2(s);
                acc0[c * ROWS + k] += f.x * inv, acc1[c * ROWS + k] += f.y * inv;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NCX; c++) {
        const int cxi = lx + 32 * c;
        if (cxi >= T) break;
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
            const int cyi = ly + 8 * k, ix = tx * T + cxi, iy = ty * T + cyi;
            if (cyi < T && ix < g.nx && iy < g.ny) {
                const size_t o = (size_t)iy * g.nx + ix;
                out0[o] += acc0[c * ROWS + k], out1[o] += acc1[c * ROWS + k];
            }
        }
    }
}

/* tile_t on two slices at once: each (voxel, group)'s position, floor and weight serve both slices' group rows (dec0, dec1); the
   same sums in the same order per slice, so each slice is bit-identical to tile_t's. Shared: both slices' rows (2 HB_A L floats) */
template <int T>
__global__ void tile_t2(hbp_geo g, int PG, int L, float os, int ntx, int t0, const float *__restrict__ dec0, const float *__restrict__ dec1,
                        const float2 *__restrict__ gcs, float *__restrict__ out0, float *__restrict__ out1, int fast)
{
    constexpr int NCX = (T + 31) / 32, ROWS = (T + 7) / 8;
    extern __shared__ float sh2[];
    float *sh0 = sh2, *sh1 = sh2 + HB_A * L;
    __shared__ float2 sc[HB_A];
    const int lt = blockIdx.x, tile = t0 + lt, tx = tile % ntx, ty = tile / ntx;
    const int lx = threadIdx.x, ly = threadIdx.y, nt = blockDim.x * blockDim.y, tid = ly * blockDim.x + lx;
    float acc0[NCX * ROWS], acc1[NCX * ROWS];
#pragma unroll
    for (int k = 0; k < NCX * ROWS; k++) acc0[k] = acc1[k] = 0;
    const float h = 0.5f * (L - 1);
    for (int a0 = 0; a0 < PG; a0 += HB_A) {
        const int na = min(HB_A, PG - a0);
        __syncthreads();
        for (int i = tid; i < na * L; i += nt) {
            const size_t o = ((size_t)lt * PG + a0) * L + i;
            sh0[i] = dec0[o], sh1[i] = dec1[o];
        }
        if (tid < na) sc[tid] = gcs[a0 + tid];
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NCX; c++) {
            const int cxi = lx + 32 * c;
            if (cxi >= T) break;
            const float ox = (cxi - 0.5f * (T - 1)) * g.dx * os;
#pragma unroll
            for (int k = 0; k < ROWS; k++) {
                const int cyi = ly + 8 * k;
                if (cyi >= T) break;
                const float oy = (cyi - 0.5f * (T - 1)) * g.dx * os;
                float s0 = 0, s1 = 0;
                if (fast)
                    for (int a = 0; a < na; a++) {
                        const float u = h + ox * sc[a].x + oy * sc[a].y;
                        float tt;
                        const int i = ffloor0(u, &tt);
                        const float *r = sh0 + a * L, *q = sh1 + a * L;
                        s0 += r[i] + tt * (r[i + 1] - r[i]);
                        s1 += q[i] + tt * (q[i + 1] - q[i]);
                    }
                else
                    for (int a = 0; a < na; a++) {
                        const float u = h + ox * sc[a].x + oy * sc[a].y;
                        const int i = (int)u;
                        const float tt = u - i, *r = sh0 + a * L, *q = sh1 + a * L;
                        s0 += samp(r, L, i, tt, g.interp), s1 += samp(q, L, i, tt, g.interp);
                    }
                acc0[c * ROWS + k] += s0, acc1[c * ROWS + k] += s1;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NCX; c++) {
        const int cxi = lx + 32 * c;
        if (cxi >= T) break;
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
            const int cyi = ly + 8 * k, ix = tx * T + cxi, iy = ty * T + cyi;
            if (cyi < T && ix < g.nx && iy < g.ny) {
                const size_t o = (size_t)iy * g.nx + ix;
                out0[o] += acc0[c * ROWS + k], out1[o] += acc1[c * ROWS + k];
            }
        }
    }
}

hbp *hbp_new(const hbp_geo *g, const double *th, const double *u0, int T, double err, double os)
{
    if (T < 8 || T > 64 || (T > 32 && T % 32) || g->P < 2) return fprintf(stderr, "hbp: tile %d unsupported (8..32, or 64)\n", T), nullptr;
    hbp *h = (hbp *)xcalloc(1, sizeof *h);
    h->g = *g, h->T = T;
    h->os = (float)(os > 0 ? os : 1);
    h->fast = getenv("RECON_HBP_F2I") == nullptr;
    h->L = (int)ceil(T * g->dx * sqrt(2.0) * h->os) + 4;
    if (h->L > HB_LMAX) return fprintf(stderr, "hbp: window %d > %d\n", h->L, HB_LMAX), free(h), nullptr;
    double step = 0;   /* the largest step between neighbouring rows */
    for (int i = 1; i < g->P; i++) step = fmax(step, fabs(th[i] - th[i - 1]));
    const double r = (T - 1) * g->dx / sqrt(2.0);   /* tile centre to corner */
    h->D = 1 + (int)floor(2 * err / (r * step));
    h->PG = (g->P + h->D - 1) / h->D;
    h->ntx = (g->nx + T - 1) / T, h->nty = (g->ny + T - 1) / T;
    float *cs = (float *)xmalloc(sizeof(float) * 4 * g->P), *gcs = (float *)xmalloc(sizeof(float) * 2 * h->PG);
    for (int i = 0; i < g->P; i++) cs[4 * i] = (float)cos(th[i]), cs[4 * i + 1] = (float)sin(th[i]), cs[4 * i + 2] = u0 ? (float)u0[i] : g->u0, cs[4 * i + 3] = 0;
    for (int a = 0; a < h->PG; a++) {
        const int i0 = a * h->D, i1 = i0 + h->D < g->P ? i0 + h->D : g->P;
        double m = 0;
        for (int i = i0; i < i1; i++) m += th[i];
        m /= i1 - i0;
        gcs[2 * a] = (float)cos(m), gcs[2 * a + 1] = (float)sin(m);
    }
    const size_t per = (size_t)h->PG * h->L, budget = (size_t)256 << 20;   /* floats of group rows per pass: 1 GB */
    h->chunk = (int)(budget / per < 1 ? 1 : budget / per);
    if (h->chunk > h->ntx * h->nty) h->chunk = h->ntx * h->nty;
    if (h->chunk > 65535) h->chunk = 65535;   /* grid z */
    /* decim2_k: the columns a row's windows over a super-tile reach (its tile centres' extent along the row's direction, at most the
       diagonal, plus the window and margins), when D rows of them fit the shared memory; passes of whole rows of super-tiles */
    const int sr = h->ntx * HB_ST;
    h->span = !g->interp && getenv("RECON_HBP_DECIM1") == nullptr ? (int)ceil((HB_ST - 1) * T * g->dx * sqrt(2.0) + (h->L - 1) / h->os) + 6 : 0;
    if (h->span && (size_t)h->D * h->span * 4 + (size_t)h->D * 20 > 99 * 1024) h->span = 0;
    h->pairs = h->span && h->os == 2.0f ? (getenv("RECON_HBP_PAIRS") ? atoi(getenv("RECON_HBP_PAIRS")) : 5) : 0;   /* 5: x4 branch-free with per-row weights, the fastest (4: selects) */
    if (h->pairs) h->span += 2;   /* (a pair may read one column past the last sample) */
    if (h->span && (size_t)h->D * h->span * 4 + (size_t)h->D * 20 > 99 * 1024) h->span = 0, h->pairs = 0;
    if (h->span) {
        if (h->chunk < sr) h->chunk = sr;
        h->chunk = h->chunk / sr * sr;
        cudaFuncSetAttribute(decim2_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((size_t)h->D * h->span * 4 + (size_t)h->D * 20));
        const int shm = (int)((size_t)h->D * h->span * 4 + (size_t)h->D * 20);
        cudaFuncSetAttribute(decim3_k<2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm);
        cudaFuncSetAttribute(decim3_k<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm);
        cudaFuncSetAttribute(decim3_k<4, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm);
        cudaFuncSetAttribute(decim3_k<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm);
        cudaFuncSetAttribute(decim3_k<4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, shm);
    }
    const size_t nd = per * h->chunk;
    h->ndec = nd;
    if (gpu_malloc((void **)&h->d_cs, sizeof(float) * 4 * g->P) || gpu_malloc((void **)&h->d_gcs, sizeof(float) * 2 * h->PG) ||
        gpu_malloc((void **)&h->d_dec, sizeof(float) * nd)) {
        fprintf(stderr, "hbp: device memory (%zu MB of group rows)\n", nd * 4 >> 20);
        free(cs), free(gcs), hbp_free(h);
        return nullptr;
    }
    cudaMemcpy(h->d_cs, cs, sizeof(float) * 4 * g->P, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_gcs, gcs, sizeof(float) * 2 * h->PG, cudaMemcpyHostToDevice);
    free(cs), free(gcs);
    return h;
}

void hbp_free(hbp *h)
{
    if (!h) return;
    cudaFree(h->d_cs), cudaFree(h->d_gcs), cudaFree(h->d_dec), cudaFree(h->d_dec2);
    free(h);
}

int hbp_groups(const hbp *h) { return h->D; }
double hbp_smem_bytes(const hbp *h)
{
    /* the window samples (P rows x tiles x L, a pair of samples from three staged reads) and the tile samples (voxels x groups, two
       reads each), 4 bytes a read */
    return 4.0 * (1.5 * (double)h->g.P * h->ntx * h->nty * h->L + 2.0 * (double)h->g.nx * h->g.ny * h->PG);
}

double hbp_ms[2];   /* with hbp_timing set: ms of the decimation and tile kernels (hbpcmp) */
static int hb_dbg = -1, hb_nt = 256;   /* diagnostics: RECON_HBP_DBG bits (1 no staging, 2 no sums, 4 no writes), RECON_HBP_NT threads */
int hbp_timing;
/* one chunk's decimation (tiles t0 .. t0 + n - 1) of sino into dec */
static void decim(const hbp *h, int t0, int n, const float *sino, float *dec)
{
    const dim3 b1 = {128, 1, 1}, g1 = {(unsigned)((h->L + 127) / 128), (unsigned)h->PG, (unsigned)n};
    if (h->span && !h->ref) {
        const int nsx = (h->ntx + HB_ST - 1) / HB_ST, nsy = (n / h->ntx + HB_ST - 1) / HB_ST;
        const dim3 g3 = {(unsigned)(nsx * nsy), (unsigned)h->PG, 1};
        const size_t shm = (size_t)h->D * h->span * 4 + (size_t)h->D * 20;
        if (h->pairs == 1) decim3_k<2, 0><<<g3, hb_nt, shm>>>(h->g, h->T, h->D, h->PG, h->L, h->ntx, h->nty, t0, h->span, sino, (const float4 *)h->d_cs, dec, hb_dbg);
        else if (h->pairs == 2) decim3_k<2, 1><<<g3, hb_nt, shm>>>(h->g, h->T, h->D, h->PG, h->L, h->ntx, h->nty, t0, h->span, sino, (const float4 *)h->d_cs, dec, hb_dbg);
        else if (h->pairs == 3) decim3_k<4, 0><<<g3, hb_nt, shm>>>(h->g, h->T, h->D, h->PG, h->L, h->ntx, h->nty, t0, h->span, sino, (const float4 *)h->d_cs, dec, hb_dbg);
        else if (h->pairs == 4) decim3_k<4, 1><<<g3, hb_nt, shm>>>(h->g, h->T, h->D, h->PG, h->L, h->ntx, h->nty, t0, h->span, sino, (const float4 *)h->d_cs, dec, hb_dbg);
        else if (h->pairs == 5) decim3_k<4, 2><<<g3, hb_nt, shm>>>(h->g, h->T, h->D, h->PG, h->L, h->ntx, h->nty, t0, h->span, sino, (const float4 *)h->d_cs, dec, hb_dbg);
        else
        decim2_k<<<g3, 256, (size_t)h->D * h->span * 4 + (size_t)h->D * 20>>>(h->g, h->T, h->D, h->PG, h->L, h->os, h->ntx, h->nty, t0, h->span, sino,
                                                                            (const float4 *)h->d_cs, dec, 0);   /* (ffloor is slower here) */
    } else
        decim_k<<<g1, b1>>>(h->g, h->T, h->D, h->PG, h->L, h->os, h->ntx, t0, sino, (const float4 *)h->d_cs, dec);
}

void hbp_run(hbp *h, const float *sino, float *out)
{
    if (hb_dbg < 0) hb_dbg = getenv("RECON_HBP_DBG") ? atoi(getenv("RECON_HBP_DBG")) : 0, hb_nt = getenv("RECON_HBP_NT") ? atoi(getenv("RECON_HBP_NT")) : 256;
    const int nt = h->ntx * h->nty;
    cudaEvent_t e[3];
    if (hbp_timing)
        for (int i = 0; i < 3; i++) cudaEventCreate(&e[i]);
    for (int t0 = 0; t0 < nt; t0 += h->chunk) {
        const int n = nt - t0 < h->chunk ? nt - t0 : h->chunk;
        if (hbp_timing) cudaEventRecord(e[0]);
        decim(h, t0, n, sino, h->d_dec);
        if (hbp_timing) cudaEventRecord(e[1]);
        const dim3 b2 = {32, 8, 1}, g2 = {(unsigned)n, 1, 1};
        const int fst = h->fast && !h->g.interp;
        static int tk = -1;   /* RECON_HBP_TILEK=1: the run-time-indexed tile_k (A/B) */
        if (tk < 0) tk = getenv("RECON_HBP_TILEK") != nullptr;
        if (!tk && h->T == 32) tile_t<32><<<g2, b2>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, (const float2 *)h->d_gcs, out, fst);
        else if (!tk && h->T == 16) tile_t<16><<<g2, b2>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, (const float2 *)h->d_gcs, out, fst);
        else if (!tk && h->T == 64) tile_t<64><<<g2, b2>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, (const float2 *)h->d_gcs, out, fst);
        else tile_k<<<g2, b2>>>(h->g, h->T, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, (const float2 *)h->d_gcs, out, fst);
        if (hbp_timing) {
            float a, b;
            cudaEventRecord(e[2]), cudaEventSynchronize(e[2]);
            cudaEventElapsedTime(&a, e[0], e[1]), cudaEventElapsedTime(&b, e[1], e[2]);
            hbp_ms[0] += a, hbp_ms[1] += b;
        }
    }
    if (hbp_timing)
        for (int i = 0; i < 3; i++) cudaEventDestroy(e[i]);
}

void hbp_run2(hbp *h, const float *sino0, const float *sino1, float *out0, float *out1)
{
    static int tk = -1;
    if (tk < 0) tk = getenv("RECON_HBP_TILEK") != nullptr;
    const size_t shm = sizeof(float) * 2 * HB_A * h->L;
    if (tk || h->g.interp || !(h->T == 32 || h->T == 64) || shm > 99 * 1024 ||
        (!h->d_dec2 && cudaMalloc((void **)&h->d_dec2, sizeof(float) * h->ndec) != cudaSuccess && (h->d_dec2 = nullptr, cudaGetLastError(), 1))) {
        hbp_run(h, sino0, out0), hbp_run(h, sino1, out1);
        return;
    }
    if (hb_dbg < 0) hb_dbg = getenv("RECON_HBP_DBG") ? atoi(getenv("RECON_HBP_DBG")) : 0, hb_nt = getenv("RECON_HBP_NT") ? atoi(getenv("RECON_HBP_NT")) : 256;
    if ((h->T == 32 ? cudaFuncSetAttribute(tile_t2<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm)
                    : cudaFuncSetAttribute(tile_t2<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm)) != cudaSuccess) {
        cudaGetLastError();
        hbp_run(h, sino0, out0), hbp_run(h, sino1, out1);
        return;
    }
    const int nt = h->ntx * h->nty, fst = h->fast && !h->g.interp;
    for (int t0 = 0; t0 < nt; t0 += h->chunk) {
        const int n = nt - t0 < h->chunk ? nt - t0 : h->chunk;
        decim(h, t0, n, sino0, h->d_dec), decim(h, t0, n, sino1, h->d_dec2);
        const dim3 b2 = {32, 8, 1}, g2 = {(unsigned)n, 1, 1};
        static int hh = -1;
        if (hh < 0) {
            hh = !getenv("RECON_HBP_HALF") || atoi(getenv("RECON_HBP_HALF")) > 0;   /* the default; RECON_HBP_HALF=0: float pairs, bit-identical to two hbp_run */
        }
        if (hh && sizeof(__half2) * HB_A * h->L <= 48 * 1024) {   /* (HB_A L half2 samples: 12 KB at tile 64, within the default limit; asking
                                                                     for 99 KB beside the static group angles was refused and left a sticky error) */
            const size_t shh = sizeof(__half2) * HB_A * h->L;
            if (h->T == 32) tile_th2<32><<<g2, b2, shh>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, h->d_dec2, (const float2 *)h->d_gcs, out0, out1);
            else tile_th2<64><<<g2, b2, shh>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, h->d_dec2, (const float2 *)h->d_gcs, out0, out1);
            continue;
        }
        if (h->T == 32) tile_t2<32><<<g2, b2, shm>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, h->d_dec2, (const float2 *)h->d_gcs, out0, out1, fst);
        else tile_t2<64><<<g2, b2, shm>>>(h->g, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, h->d_dec2, (const float2 *)h->d_gcs, out0, out1, fst);
    }
}

/* the phantom: discs (centre x, y, radius, density) */
static const double dc[][4] = {{0, 0, 480, 0.01}, {120.5, -60.25, 90, 0.5}, {-200.3, 150.7, 40, 1}, {300.2, 250.1, 12.5, -0.7}, {-310, -280.4, 3.2, 2},
                            {10.1, 330.6, 1.4, 3}, {-50, -50, 150, 0.2}};

/* a ramp-filtered sinogram of discs (P angles over 2 pi, Wo columns): rows on the host */
static float *disc_sino(int P, int Wo, float u0, const double *th)
{
    const int N = fft_good(2 * Wo);
    fft_plan *F = fft_plan_new(N);
    cf *h = (cf *)xmalloc(sizeof(cf) * N), *w = (cf *)xmalloc(sizeof(cf) * N), *x = (cf *)xmalloc(sizeof(cf) * N);
    for (int i = 0; i < N; i++) {
        const int n = i <= N / 2 ? i : i - N;
        h[i] = n == 0 ? 0.25f : (n & 1) ? (float)(-1.0 / (M_PI * M_PI * (double)n * n)) : 0.0f;
    }
    fft_exec(F, h, w, 0);
    float *s = (float *)xmalloc(sizeof(float) * (size_t)P * Wo);
    for (int i = 0; i < P; i++) {
        const double c = cos(th[i]), sn = sin(th[i]);
        for (int j = 0; j < N; j++) x[j] = 0;
        for (int j = 0; j < Wo; j++) {
            double v = 0;
            for (size_t d = 0; d < sizeof dc / sizeof *dc; d++) {
                const double t = j - (u0 + dc[d][0] * c + dc[d][1] * sn), R = dc[d][2];
                if (fabs(t) < R) v += dc[d][3] * 2 * sqrt(R * R - t * t);
            }
            x[j] = (float)v;
        }
        fft_exec(F, x, w, 0);
        for (int j = 0; j < N; j++) x[j] *= h[j] / N;
        fft_exec(F, x, w, 1);
        for (int j = 0; j < Wo; j++) s[(size_t)i * Wo + j] = crealf(x[j]) * (float)(M_PI / P);
    }
    free(h), free(w), free(x), fft_plan_free(F);
    return s;
}

static int hbp_compare(int P, int n, double dx, int T, double err, double os, int verbose)
{
    const int Wo = (int)ceil(n * dx * 1.5) + 8;
    hbp_geo g = {.P = P, .Wo = Wo, .u0 = 0.5f * Wo + 0.3f, .x0 = (float)(-(n - 1) * dx / 2 + 0.17), .y0 = (float)(-(n - 1) * dx / 2 - 0.29), .dx = (float)dx, .nx = n, .ny = n};
    double *th = (double *)xmalloc(sizeof(double) * P);
    for (int i = 0; i < P; i++) th[i] = 2 * M_PI * (i + 0.5) / P;
    float *s = disc_sino(P, Wo, g.u0, th);
    float *d_s, *d_a, *d_b;
    const size_t np = (size_t)n * n;
    cudaMalloc((void **)&d_s, sizeof(float) * (size_t)P * Wo);
    cudaMalloc((void **)&d_a, sizeof(float) * np), cudaMalloc((void **)&d_b, sizeof(float) * np);
    cudaMemcpy(d_s, s, sizeof(float) * (size_t)P * Wo, cudaMemcpyHostToDevice);
    cudaMemset(d_a, 0, sizeof(float) * np), cudaMemset(d_b, 0, sizeof(float) * np);
    hbp *h = hbp_new(&g, th, nullptr, T, err, os);
    int bad = !h;
    double t0 = now_s(), td = 0, th2 = 0;
    if (!bad) {
        hbp_direct(h, d_s, d_a);
        cudaDeviceSynchronize();
        td = now_s() - t0, t0 = now_s();
        hbp_run(h, d_s, d_b);
        cudaDeviceSynchronize();
        th2 = now_s() - t0;
        if (verbose) {   /* per kernel, on a zeroed copy */
            float *d_c;
            cudaMalloc((void **)&d_c, sizeof(float) * np), cudaMemset(d_c, 0, sizeof(float) * np);
            hbp_timing = 1, hbp_ms[0] = hbp_ms[1] = 0;
            hbp_run(h, d_s, d_c);
            hbp_timing = 0;
            printf("hbp: decimation %.1f ms (%.3g interpolations/s), tiles %.1f ms (%.3g/s); window %d, %d groups, %d tiles\n", hbp_ms[0],
                   (double)h->ntx * h->nty * h->PG * h->L * h->D / (hbp_ms[0] * 1e-3), hbp_ms[1], (double)n * n * h->PG / (hbp_ms[1] * 1e-3), h->L, h->PG,
                   h->ntx * h->nty);
            if (h->span) {   /* the staged decimation against decim_k: the same plan with span 0 */
                hbp h1 = *h;
                h1.ref = 1;
                cudaMemset(d_c, 0, sizeof(float) * np);
                hbp_timing = 1, hbp_ms[0] = hbp_ms[1] = 0;
                hbp_run(&h1, d_s, d_c);
                hbp_timing = 0;
                float *c = (float *)xmalloc(sizeof(float) * np), *bb = (float *)xmalloc(sizeof(float) * np);
                cudaMemcpy(c, d_c, sizeof(float) * np, cudaMemcpyDeviceToHost), cudaMemcpy(bb, d_b, sizeof(float) * np, cudaMemcpyDeviceToHost);
                size_t ndiff = 0;
                double dm = 0, r2 = 0;
                for (size_t i = 0; i < np; i++) ndiff += c[i] != bb[i], dm = fmax(dm, fabs((double)c[i] - bb[i])), r2 += (double)bb[i] * bb[i];
                const double rel = dm / sqrt(r2 / np + 1e-30);
                printf("hbp: first forms: decimation %.1f ms, tiles %.1f ms; voxels differing from them: %zu of %zu, max |diff| %.2e of the rms voxel\n",
                       hbp_ms[0], hbp_ms[1], ndiff, np, rel);
                bad |= h->pairs ? rel > 1e-5 : ndiff != 0;   /* pairs: float rounding of the sample positions, not bit for bit */
                free(c), free(bb);
            }
            {   /* the conversion-unit floors (fast 0) against the FP32-pipe ones: bit for bit */
                hbp h0 = *h;
                h0.fast = !h->fast;
                cudaMemset(d_c, 0, sizeof(float) * np);
                hbp_timing = 1, hbp_ms[0] = hbp_ms[1] = 0;
                hbp_run(&h0, d_s, d_c);
                hbp_timing = 0;
                float *c = (float *)xmalloc(sizeof(float) * np), *bb = (float *)xmalloc(sizeof(float) * np);
                cudaMemcpy(c, d_c, sizeof(float) * np, cudaMemcpyDeviceToHost), cudaMemcpy(bb, d_b, sizeof(float) * np, cudaMemcpyDeviceToHost);
                size_t ndiff = 0;
                for (size_t i = 0; i < np; i++) ndiff += c[i] != bb[i];
                printf("hbp: floors %s: decimation %.1f ms, tiles %.1f ms; voxels differing: %zu of %zu\n", h0.fast ? "on the FP32 pipe" : "by conversion",
                       hbp_ms[0], hbp_ms[1], ndiff, np);
                bad |= ndiff != 0;
                free(c), free(bb);
            }
            {   /* two slices at once (hbp_run2) against one at a time: bit for bit; the second slice is the sinogram scaled by 0.7 */
                float *d_s2, *d_e, *d_f, *s2 = (float *)xmalloc(sizeof(float) * (size_t)P * Wo);
                for (size_t i = 0; i < (size_t)P * Wo; i++) s2[i] = 0.7f * s[i];   /* (a scaled copy: a constant offset is no filtered sinogram) */
                cudaMalloc((void **)&d_s2, sizeof(float) * (size_t)P * Wo), cudaMalloc((void **)&d_e, sizeof(float) * np), cudaMalloc((void **)&d_f, sizeof(float) * np);
                cudaMemcpy(d_s2, s2, sizeof(float) * (size_t)P * Wo, cudaMemcpyHostToDevice);
                cudaMemset(d_c, 0, sizeof(float) * np), cudaMemset(d_e, 0, sizeof(float) * np), cudaMemset(d_f, 0, sizeof(float) * np);
                hbp_run(h, d_s2, d_f);   /* the second slice one at a time */
                hbp_run2(h, d_s, d_s2, d_c, d_e);   /* (warm-up: allocates the second slice's rows) */
                cudaMemset(d_c, 0, sizeof(float) * np), cudaMemset(d_e, 0, sizeof(float) * np);
                cudaDeviceSynchronize();
                double t1 = now_s();
                hbp_run2(h, d_s, d_s2, d_c, d_e);
                cudaDeviceSynchronize();
                t1 = now_s() - t1;
                double t2 = now_s();
                hbp_run(h, d_s, d_b), hbp_run(h, d_s2, d_b);   /* (timing only: d_b is restored below) */
                cudaDeviceSynchronize();
                t2 = now_s() - t2;
                float *c = (float *)xmalloc(sizeof(float) * np), *f = (float *)xmalloc(sizeof(float) * np), *bb = (float *)xmalloc(sizeof(float) * np),
                      *ff = (float *)xmalloc(sizeof(float) * np);
                cudaMemcpy(c, d_c, sizeof(float) * np, cudaMemcpyDeviceToHost), cudaMemcpy(f, d_e, sizeof(float) * np, cudaMemcpyDeviceToHost);
                cudaMemcpy(ff, d_f, sizeof(float) * np, cudaMemcpyDeviceToHost);
                size_t nd = 0;
                cudaMemset(d_c, 0, sizeof(float) * np);
                hbp_run(h, d_s, d_c);
                cudaMemcpy(bb, d_c, sizeof(float) * np, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < np; i++) nd += (c[i] != bb[i]) + (f[i] != ff[i]);
                double dm = 0, d2 = 0, r2 = 0;
                for (size_t i = 0; i < np; i++) {
                    const double e0 = (double)c[i] - bb[i], e1 = (double)f[i] - ff[i];
                    dm = fmax(dm, fmax(fabs(e0), fabs(e1))), d2 += e0 * e0 + e1 * e1, r2 += (double)bb[i] * bb[i];
                }
                const double rv = sqrt(r2 / np + 1e-30), rel = sqrt(d2 / (2.0 * np)) / rv;
                const int half = !getenv("RECON_HBP_HALF") || atoi(getenv("RECON_HBP_HALF")) > 0;
                printf("hbp: two slices at once %.1f ms, one at a time %.1f ms (%.2fx); voxels differing: %zu of %zu, |diff| rms %.2e, max %.2e of the rms voxel%s\n",
                       t1 * 1e3, t2 * 1e3, t2 / t1, nd, 2 * np, rel, dm / rv, half ? " (half2 pairs)" : "");
                /* half2: each staged sample and chunk sum rounded to half (phantom: rms 3-4e-4, max 5e-3..3e-2 of the rms voxel; PHerc0306B
                   boxes: at most 0.28 u8 levels, rms 0.7-0.9 % of the voxel noise) */
                bad |= half ? !(rel < 2e-3) : nd != 0;
                cudaMemcpy(d_b, bb, sizeof(float) * np, cudaMemcpyHostToDevice);   /* d_b back to one hbp_run */
                free(c), free(f), free(bb), free(ff), free(s2), cudaFree(d_s2), cudaFree(d_e), cudaFree(d_f);
            }
            cudaFree(d_c);
        }
    }
    float *a = (float *)xmalloc(sizeof(float) * np), *b = (float *)xmalloc(sizeof(float) * np);
    cudaMemcpy(a, d_a, sizeof(float) * np, cudaMemcpyDeviceToHost), cudaMemcpy(b, d_b, sizeof(float) * np, cudaMemcpyDeviceToHost);
    double e2 = 0, s2 = 0, em = 0;
    for (size_t i = 0; i < np; i++) {
        const double d = (double)a[i] - b[i];
        e2 += d * d, s2 += (double)a[i] * a[i], em = fmax(em, fabs(d));
    }
    const double rel = sqrt(e2 / (s2 > 0 ? s2 : 1));
    /* against the phantom, away from its edges */
    double ta = 0, tb = 0, ea = 0, eb = 0;
    long nt = 0, ne = 0;
    for (int iy = 0; iy < n; iy++)
        for (int ix = 0; ix < n; ix++) {
            const double x = g.x0 + ix * dx, y = g.y0 + iy * dx;
            double v = 0;
            int near = 0;
            for (size_t d = 0; d < sizeof dc / sizeof *dc; d++) {
                const double r = hypot(x - dc[d][0], y - dc[d][1]);
                near |= fabs(r - dc[d][2]) < 3 * fmax(dx, 1);
                if (r < dc[d][2]) v += dc[d][3];
            }
            const size_t k = (size_t)iy * n + ix;
            int edge = 0;   /* within 2 px of a large disc's rim, away from the others: the edge spread (sharpness) */
            for (size_t d = 1; d < 4; d++) edge |= fabs(hypot(x - dc[d][0], y - dc[d][1]) - dc[d][2]) < 2;
            if (edge && hypot(x, y) < 470) ea += (a[k] - v) * (a[k] - v), eb += (b[k] - v) * (b[k] - v), ne++;
            if (near || hypot(x, y) > 470) continue;
            ta += (a[k] - v) * (a[k] - v), tb += (b[k] - v) * (b[k] - v), nt++;
        }
    if (verbose) printf("hbp: against the phantom away from edges (%ld px): rms error direct %.4g, two-level %.4g; on disc rims (%ld px) direct %.4g, two-level %.4g\n", nt, sqrt(ta / nt),
                       sqrt(tb / nt), ne, sqrt(ea / (ne ? ne : 1)), sqrt(eb / (ne ? ne : 1)));
    if (verbose || bad)
        printf("hbp: P %d, %d^2 at dx %.2f, tile %d, err %.2f px, window x%.0f: groups of %d; rms |two-level - direct| / rms %.2e, max %.3g (rms voxel %.3g); "
               "direct %.3f s, two-level %.3f s (%.1fx)\n",
               P, n, dx, T, err, os, h ? h->D : 0, rel, em, sqrt(s2 / np), td, th2, th2 > 0 ? td / th2 : 0);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) printf("hbp: %s\n", cudaGetErrorString(ce)), bad = 1;
    hbp_free(h), cudaFree(d_s), cudaFree(d_a), cudaFree(d_b), free(th), free(s), free(a), free(b);
    /* pass: as close to the phantom as the direct sum, within 10 % on the rims and 60 % (of a small number) elsewhere */
    return bad ? -1 : !(eb <= 1.1 * ea && tb <= 1.6 * ta);
}

static int test_hbp(void)
{
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || !nd) return printf("hbp: no CUDA device\n"), RECON_SKIP;
    int bad = 0;
    bad |= hbp_compare(13000, 1024, 1, 32, 0.2, 2, 1) != 0;
    bad |= hbp_compare(13000, 512, 2.5, 16, 0.2, 2, 1) != 0;
    return bad;
}
RECON_TEST(hbp);

/* recon hbpcmp: two-level against direct on a disc phantom */
static int cmd_hbpcmp(int argc, char **argv)
{
    static const char *const known[] = {"P", "n", "dx", "T", "err", "os", nullptr};
    const opts o = {argc, argv, known};
    if (opt_check(&o, "[--P 13000 --n 1024 --dx 1 --T 32 --err 0.1 --os 2]")) return 2;
    const int r = hbp_compare((int)opt_i(&o, "P", 13000), (int)opt_i(&o, "n", 1024), opt_f(&o, "dx", 1), (int)opt_i(&o, "T", 32), opt_f(&o, "err", 0.1),
                              opt_f(&o, "os", 2), 1);
    return r < 0;
}
RECON_CMD(hbpcmp, cmd_hbpcmp, "two-level against direct backprojection on a disc phantom: hbpcmp [--P --n --dx --T --err --os]");
