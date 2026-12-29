#include "gfft.h"
#include "fft.h"
#include "recon.h"
#include "gmem.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Shared-memory passes (the default): the stages split at s0 into two groups, each run in one kernel out of shared memory, so a
   transform is two reads and two writes of DRAM, not one per stage. With R the product of the radices of stages [0, s0) and L = n / R:
   - pass A (stages [0, s0)): unit c < L holds elements c + L k (k < R); stage s's butterfly (p, q) with p = c + L pi works on the unit's
     slots q + st (pi + t m / L) -> q + st (r pi + u), a Stockham transform of length R whose twiddles are the global ones at p; the
     unit's result is elements R c + k.
   - pass B (stages [s0, ns)): unit c < R holds elements c + R k (k < L): with st = R st', the stage is the Stockham stage of length L
     at st' (the same p, m and twiddles).
   Every butterfly is the per-stage kernel's (gf_bfly), on the same inputs: the output is bit-identical to one kernel per stage
   (test gfft). One pass when n fits a block (columns: 8 transforms a block); else two, split where R and L are closest, each at most
   GF_SLOTS / 8; else (or RECON_GFFT_STAGES=1) one kernel per stage. */
enum { GF_MAXST = 40, GF_SLOTS = 2048, GF_GMAX = 32 };
struct gfft {
    int n, ns, rad[GF_MAXST];
    long toff[GF_MAXST];   /* stage s's twiddles in tw: m (r - 1) of them, e^{-2 pi i p u / len} */
    float2 *tw;
    int s0;   /* -1: one kernel per stage (RECON_GFFT_STAGES=1) */
    int2 *stg;   /* device: per stage (radix, twiddle offset) for the passes (a struct argument indexed by stage lived in local memory:
                    ncu, 59-82 % of the pass's L1 sectors) */
};


gfft *gfft_new(int n)
{
    gfft *F = (gfft *)xcalloc(1, sizeof *F);
    F->n = n;
    int k = n;
    while (k > 1) {
        const int r = k % 4 == 0 ? 4 : k % 2 == 0 ? 2 : k % 3 == 0 ? 3 : k % 5 == 0 ? 5 : 0;
        if (!r) return free(F), nullptr;
        F->rad[F->ns++] = r;
        k /= r;
    }
    long tot = 0;
    int len = n;
    for (int s = 0; s < F->ns; s++) F->toff[s] = tot, tot += (long)(len / F->rad[s]) * (F->rad[s] - 1), len /= F->rad[s];
    float2 *h = (float2 *)xmalloc(sizeof(float2) * (size_t)(tot + 1));
    len = n;
    for (int s = 0; s < F->ns; s++) {
        const int r = F->rad[s], m = len / r;
        for (int p = 0; p < m; p++)
            for (int u = 1; u < r; u++) {
                const double a = -2 * M_PI * (double)p * u / len;
                h[F->toff[s] + (long)p * (r - 1) + u - 1] = make_float2((float)cos(a), (float)sin(a));
            }
        len = m;
    }
    const char *ev = getenv("RECON_GFFT_STAGES");
    F->s0 = ev && *ev == '1' ? -1 : 0;
    int2 hs[GF_MAXST];
    for (int s = 0; s < F->ns; s++) hs[s] = make_int2(F->rad[s], (int)F->toff[s]);
    if (gpu_malloc((void **)&F->stg, sizeof(int2) * GF_MAXST) != cudaSuccess) return free(h), free(F), nullptr;
    cudaMemcpy(F->stg, hs, sizeof(int2) * GF_MAXST, cudaMemcpyHostToDevice);
    if (gpu_malloc((void **)&F->tw, sizeof(float2) * (size_t)(tot + 1)) != cudaSuccess) return free(h), free(F), nullptr;
    cudaMemcpy(F->tw, h, sizeof(float2) * (size_t)(tot + 1), cudaMemcpyHostToDevice);
    free(h);
    return F;
}

void gfft_free(gfft *F)
{
    if (!F) return;
    cudaFree(F->tw), cudaFree(F->stg);
    free(F);
}

/* (every operation rounded as written, fused only where written: fast math may otherwise contract or reassociate a butterfly
   differently in each kernel it is inlined into, and the kernels are to agree bit for bit) */
__device__ __forceinline__ float2 cadd(float2 a, float2 b) { return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)); }
__device__ __forceinline__ float2 csub(float2 a, float2 b) { return make_float2(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y)); }
__device__ __forceinline__ float2 cmul(float2 a, float2 b) { return make_float2(__fmaf_rn(a.x, b.x, -__fmul_rn(a.y, b.y)), __fmaf_rn(a.x, b.y, __fmul_rn(a.y, b.x))); }
__device__ __forceinline__ float2 cscl(float s, float2 a) { return make_float2(__fmul_rn(s, a.x), __fmul_rn(s, a.y)); }
__device__ __forceinline__ float2 cmi(float2 a) { return make_float2(a.y, -a.x); }   /* a * (-i) */
__device__ __forceinline__ float2 cpi(float s, float2 a) { return make_float2(-__fmul_rn(s, a.y), __fmul_rn(s, a.x)); }   /* a * (s i) */

/* the radix-r butterfly of v with twiddles w into z (fft.c stage()) */
__device__ __forceinline__ void gf_bfly(int r, const float2 *v, const float2 *__restrict__ w, float2 *z)
{
    if (r == 4) {
        const float2 t0 = cadd(v[0], v[2]), t1 = csub(v[0], v[2]), t2 = cadd(v[1], v[3]), t3 = cmi(csub(v[1], v[3]));
        z[0] = cadd(t0, t2), z[1] = cmul(cadd(t1, t3), w[0]), z[2] = cmul(csub(t0, t2), w[1]), z[3] = cmul(csub(t1, t3), w[2]);
    } else if (r == 2) {
        z[0] = cadd(v[0], v[1]), z[1] = cmul(csub(v[0], v[1]), w[0]);
    } else if (r == 3) {
        const float c3 = -0.5f, s3 = -0.86602540378443864676f;
        const float2 s = cadd(v[1], v[2]), d = csub(v[1], v[2]), m1 = cadd(v[0], cscl(c3, s)), m2 = cpi(s3, d);
        z[0] = cadd(v[0], s), z[1] = cmul(cadd(m1, m2), w[0]), z[2] = cmul(csub(m1, m2), w[1]);
    } else {
        const float c51 = 0.30901699437494742410f, c52 = -0.80901699437494742410f, s51 = -0.95105651629515357212f, s52 = -0.58778525229247312917f;
        const float2 s1 = cadd(v[1], v[4]), d1 = csub(v[1], v[4]), s2 = cadd(v[2], v[3]), d2 = csub(v[2], v[3]);
        const float2 m1 = cadd(v[0], cadd(cscl(c51, s1), cscl(c52, s2))), m2 = cadd(v[0], cadd(cscl(c52, s1), cscl(c51, s2)));
        const float2 e1 = cadd(cscl(s51, d1), cscl(s52, d2)), e2 = csub(cscl(s52, d1), cscl(s51, d2));
        const float2 n1 = make_float2(-e1.y, e1.x), n2 = make_float2(-e2.y, e2.x);
        z[0] = cadd(v[0], cadd(s1, s2)), z[1] = cmul(cadd(m1, n1), w[0]), z[2] = cmul(cadd(m2, n2), w[1]), z[3] = cmul(csub(m2, n2), w[2]),
        z[4] = cmul(csub(m1, n1), w[3]);
    }
}

/* one stage (fft.c stage()): butterfly (b, p, q) reads x[q + st (p + t m)], writes y[q + st (r p + u)]. cin / cout conjugate the
   input / output (the inverse transform). rows: q varies fastest across threads, else b (columns: neighbouring transforms) */
__global__ void gfft_stage_k(int r, int m, int st, const float2 *__restrict__ tw, const float2 *__restrict__ x, float2 *__restrict__ y,
                             int B, long es, long bs, int cin, int cout, int rows)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x, tot = (long)B * m * st;
    if (t >= tot) return;
    int b, p, q;
    if (rows) q = (int)(t % st), p = (int)(t / st % m), b = (int)(t / ((long)st * m));
    else b = (int)(t % B), q = (int)(t / B % st), p = (int)(t / ((long)B * st));
    const float2 *a = x + b * bs + (long)(q + (long)st * p) * es;
    float2 *o = y + b * bs + (long)(q + (long)st * r * p) * es;
    const long sm = (long)st * m * es, so = (long)st * es;
    const float2 *w = tw + (long)p * (r - 1);
    float2 v[5], z[5];
#pragma unroll
    for (int i = 0; i < 5; i++)   /* (constant indices: v, z stay in registers) */
        if (i < r) {
            v[i] = a[i * sm];
            if (cin) v[i].y = -v[i].y;
        }
    gf_bfly(r, v, w, z);
#pragma unroll
    for (int u = 0; u < 5; u++)
        if (u < r) {
            if (cout) z[u].y = -z[u].y;
            o[u * so] = z[u];
        }
}

/* one pass out of shared memory (see struct gfft): a block holds G units of len elements, slot (k, g) at k G + g. Unit g's element k
   is c + L k of transform b; it is written back to element len c + k (early: pass A) or c + L k (pass B). Rows (es == 1): the block's
   units are consecutive c of transform blockIdx.y; columns: consecutive transforms b of unit c = blockIdx.y (coalesced either way) */
__global__ void gfft_pass_k(const int2 *__restrict__ stg, int ns, const float2 *__restrict__ tw, const float2 *x, float2 *y, int len, int L, int nunit, int G,
                            int early, int B, long es, long bs, int cin, int cout, int rows)
{
    extern __shared__ float2 gsm[];
    float2 *a = gsm, *o = gsm + (size_t)G * len;
    const int T = blockDim.x, nt = G * len;
    const long u0 = (long)blockIdx.x * G;
    for (int i = threadIdx.x; i < nt; i += T) {
        const int g = i % G, k = i / G;
        const long c = rows ? u0 + g : blockIdx.y, b = rows ? blockIdx.y : u0 + g;
        if (rows ? c >= nunit : b >= B) continue;
        float2 v = x[b * bs + (c + (long)L * k) * es];
        if (cin) v.y = -v.y;
        a[i] = v;
    }
    __syncthreads();
    int st = 1, ln = len;
    for (int s = 0; s < ns; s++) {
        const int2 sr = __ldg(stg + s);
        const int r = sr.x, m = ln / r, nb = G * m * st;
        for (int i = threadIdx.x; i < nb; i += T) {
            const int g = i % G, q = i / G % st, p = i / (G * st);
            const long c = rows ? u0 + g : blockIdx.y;
            if (c >= nunit) continue;   /* (a row's units past its last) */
            const long pg = early ? c + (long)L * p : p;   /* the global butterfly's p: its twiddles */
            const float2 *w = tw + sr.y + pg * (r - 1);
            float2 v[5], z[5];
#pragma unroll
            for (int t = 0; t < 5; t++)   /* (constant indices: v, z stay in registers) */
                if (t < r) v[t] = a[(q + st * (p + t * m)) * G + g];
            gf_bfly(r, v, w, z);
#pragma unroll
            for (int u = 0; u < 5; u++)
                if (u < r) o[(q + st * (r * p + u)) * G + g] = z[u];
        }
        __syncthreads();
        float2 *t = a;
        a = o, o = t;
        st *= r, ln = m;
    }
    for (int i = threadIdx.x; i < nt; i += T) {
        int g, k;
        if (early && rows) g = i / len, k = i % len;   /* the unit's elements are contiguous: k across threads */
        else g = i % G, k = i / G;
        const long c = rows ? u0 + g : blockIdx.y, b = rows ? blockIdx.y : u0 + g;
        if (rows ? c >= nunit : b >= B) continue;
        float2 v = a[k * G + g];
        if (cout) v.y = -v.y;
        y[b * bs + (early ? (long)len * c + k : c + (long)L * k) * es] = v;
    }
}

/* Rows in one kernel from registers: a block per row, the row in shared memory (in place), its stages in steps of one or two
   stages. A two-stage step's unit (q < st, p' < m / rb) holds the ra rb elements q + st (p' + tb m / rb + ta m): stage s's rb butterflies
   p = p' + tb m / rb, then stage s + 1's ra butterflies (q + st u, p') on their outputs, so the element passes through shared memory once
   per step, not once per stage, and every index is a compile-time constant. The butterflies and twiddles are the per-stage kernel's,
   in the same order: bit-identical (test gfft). Plans: GF_ROWPLANS (the stage list split into 4 steps); RECON_GFFT_ROW=0: the passes */
template <int RA, int RB, int ST, int N, int NT, int G = 1>
__device__ __forceinline__ void gf_step(const float2 *src, float2 *dst, const float2 *__restrict__ twa, const float2 *__restrict__ twb, int cin, int cout, int inplace)
{
    enum { M = N / (ST * RA), MB = M / RB, NU = ST * MB * G, UPT = (NU + NT - 1) / NT, E = RA * RB };   /* (G transforms interleaved: element k of g at k G + g) */
    float2 v[UPT][E];
#pragma unroll
    for (int k = 0; k < UPT; k++) {
        const int unit = threadIdx.x + k * NT;
        if (unit < NU) {
            const int g = unit % G, q = unit / G % ST, pp = unit / G / ST;
#pragma unroll
            for (int tb = 0; tb < RB; tb++)
#pragma unroll
                for (int ta = 0; ta < RA; ta++) {
                    float2 a = src[(q + ST * (pp + tb * MB + ta * M)) * G + g];
                    if (cin) a.y = -a.y;
                    v[k][tb * RA + ta] = a;
                }
        }
    }
    if (inplace) __syncthreads();
#pragma unroll
    for (int k = 0; k < UPT; k++) {
        const int unit = threadIdx.x + k * NT;
        if (unit >= NU) continue;
        const int g = unit % G, q = unit / G % ST, pp = unit / G / ST;
        float2 z[E];
#pragma unroll
        for (int tb = 0; tb < RB; tb++) gf_bfly(RA, &v[k][tb * RA], twa + (long)(pp + tb * MB) * (RA - 1), &z[tb * RA]);
        if (RB == 1) {
#pragma unroll
            for (int u = 0; u < RA; u++) {
                float2 a = z[u];
                if (cout) a.y = -a.y;
                dst[(q + ST * (RA * pp + u)) * G + g] = a;
            }
        } else {
#pragma unroll
            for (int u = 0; u < RA; u++) {
                float2 w[RB > 1 ? RB : 1], o[RB > 1 ? RB : 1];
#pragma unroll
                for (int tb = 0; tb < RB; tb++) w[tb] = z[tb * RA + u];
                gf_bfly(RB, w, twb + (long)pp * (RB - 1), o);
#pragma unroll
                for (int ub = 0; ub < RB; ub++) {
                    float2 a = o[ub];
                    if (cout) a.y = -a.y;
                    dst[(q + ST * u + ST * RA * (RB * pp + ub)) * G + g] = a;
                }
            }
        }
    }
}
template <int N, int NT, int A0, int B0, int A1, int B1, int A2, int B2, int A3, int B3, int A4, int B4>
__global__ void __launch_bounds__(NT) gf_row_k(const float2 *__restrict__ tw, int4 ta, int4 tb, int ta4, int tb4, float2 *x, long bs, int cin, int cout)
{
    extern __shared__ float2 grs[];
    enum { S1 = A0 * B0, S2 = S1 * A1 * B1, S3 = S2 * A2 * B2, S4 = S3 * A3 * B3 };
    float2 *row = x + blockIdx.x * bs;
    gf_step<A0, B0, 1, N, NT>(row, grs, tw + ta.x, tw + tb.x, cin, 0, 0);
    __syncthreads();
    if (A1 * B1 > 1) {   /* (the middle steps a plan has) */
        gf_step<A1, B1, S1, N, NT>(grs, grs, tw + ta.y, tw + tb.y, 0, 0, 1);
        __syncthreads();
    }
    if (A2 * B2 > 1) {
        gf_step<A2, B2, S2, N, NT>(grs, grs, tw + ta.z, tw + tb.z, 0, 0, 1);
        __syncthreads();
    }
    if (A3 * B3 > 1) {
        gf_step<A3, B3, S3, N, NT>(grs, grs, tw + ta.w, tw + tb.w, 0, 0, 1);
        __syncthreads();
    }
    gf_step<A4, B4, S4, N, NT>(grs, row, tw + ta4, tw + tb4, 0, cout, 0);
}
/* the plans: every 2-, 3-, 5-smooth length 2048..6144 (a row in 48 KB of shared memory), gfft_new's stages in steps of two where the
   pair has at most 16 elements (25 where five steps would not do), the first and last steps from and to DRAM (generated) */
static int gf_row(const gfft *F, float2 *x, int batch, long bs, int inv, cudaStream_t cs)
{
    static int on = -1;
    if (on < 0) on = !getenv("RECON_GFFT_ROW") || atoi(getenv("RECON_GFFT_ROW")) > 0;
    if (!on || F->s0 < 0) return 0;
    const int *R = F->rad;
#define GF_ROW(n, a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, s0, s1, s2, s3, s4, u0, u1, u2, u3, u4)                                               \
    (gf_row_k<n, 512, a0, b0, a1, b1, a2, b2, a3, b3, a4, b4><<<(unsigned)batch, 512, sizeof(float2) * n, cs>>>(                                \
         F->tw, make_int4((int)F->toff[s0], (int)F->toff[s1], (int)F->toff[s2], (int)F->toff[s3]),                                            \
         make_int4((int)F->toff[u0], (int)F->toff[u1], (int)F->toff[u2], (int)F->toff[u3]), (int)F->toff[s4], (int)F->toff[u4], x, bs, inv, inv), \
     1)
    switch (F->n) {
    case 2048: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 4 && R[5] == 2) return GF_ROW(2048, 4, 4, 4, 4, 1, 1, 1, 1, 4, 2, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 2160: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 5) return GF_ROW(2160, 4, 4, 3, 3, 1, 1, 1, 1, 3, 5, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 2187: if (F->ns == 7 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3) return GF_ROW(2187, 3, 3, 3, 3, 3, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 2250: if (F->ns == 6 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(2250, 2, 3, 3, 5, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 2304: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 3 && R[5] == 3) return GF_ROW(2304, 4, 4, 4, 4, 1, 1, 1, 1, 3, 3, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 2400: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 2 && R[3] == 3 && R[4] == 5 && R[5] == 5) return GF_ROW(2400, 4, 4, 2, 3, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 2430: if (F->ns == 7 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 5) return GF_ROW(2430, 2, 3, 3, 3, 3, 3, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 2500: if (F->ns == 5 && R[0] == 4 && R[1] == 5 && R[2] == 5 && R[3] == 5 && R[4] == 5) return GF_ROW(2500, 4, 1, 5, 1, 5, 1, 5, 1, 5, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4); break;
    case 2560: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 2 && R[5] == 5) return GF_ROW(2560, 4, 4, 4, 4, 1, 1, 1, 1, 2, 5, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 2592: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 2 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3) return GF_ROW(2592, 4, 4, 2, 3, 3, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 2700: if (F->ns == 6 && R[0] == 4 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 5 && R[5] == 5) return GF_ROW(2700, 4, 3, 3, 3, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 2880: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 3 && R[4] == 3 && R[5] == 5) return GF_ROW(2880, 4, 4, 4, 3, 1, 1, 1, 1, 3, 5, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 2916: if (F->ns == 7 && R[0] == 4 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3) return GF_ROW(2916, 4, 3, 3, 3, 3, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 3000: if (F->ns == 6 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(3000, 4, 2, 3, 5, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 3072: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 4 && R[5] == 3) return GF_ROW(3072, 4, 4, 4, 4, 1, 1, 1, 1, 4, 3, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 3125: if (F->ns == 5 && R[0] == 5 && R[1] == 5 && R[2] == 5 && R[3] == 5 && R[4] == 5) return GF_ROW(3125, 5, 1, 5, 1, 5, 1, 5, 1, 5, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4); break;
    case 3200: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 2 && R[4] == 5 && R[5] == 5) return GF_ROW(3200, 4, 4, 4, 2, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 3240: if (F->ns == 7 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 5) return GF_ROW(3240, 4, 2, 3, 3, 3, 3, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 3375: if (F->ns == 6 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(3375, 3, 3, 3, 5, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 3456: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 2 && R[4] == 3 && R[5] == 3 && R[6] == 3) return GF_ROW(3456, 4, 4, 4, 2, 3, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 3600: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 3 && R[3] == 3 && R[4] == 5 && R[5] == 5) return GF_ROW(3600, 4, 4, 3, 3, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 3645: if (F->ns == 7 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 5) return GF_ROW(3645, 3, 3, 3, 3, 3, 3, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 3750: if (F->ns == 6 && R[0] == 2 && R[1] == 3 && R[2] == 5 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(3750, 2, 3, 5, 1, 5, 1, 5, 1, 5, 1, 0, 2, 3, 4, 5, 1, 2, 3, 4, 5); break;
    case 3840: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 3 && R[5] == 5) return GF_ROW(3840, 4, 4, 4, 4, 1, 1, 1, 1, 3, 5, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 3888: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3) return GF_ROW(3888, 4, 4, 3, 3, 3, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 4000: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 2 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(4000, 4, 4, 2, 5, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 4050: if (F->ns == 7 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 5 && R[6] == 5) return GF_ROW(4050, 2, 3, 3, 3, 3, 5, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 4096: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 4 && R[5] == 4) return GF_ROW(4096, 4, 4, 4, 4, 1, 1, 1, 1, 4, 4, 0, 2, 0, 0, 4, 1, 3, 0, 0, 5); break;
    case 4320: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 2 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 5) return GF_ROW(4320, 4, 4, 2, 3, 3, 3, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 4374: if (F->ns == 8 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3 && R[7] == 3) return GF_ROW(4374, 2, 3, 3, 3, 3, 3, 1, 1, 3, 3, 0, 2, 4, 0, 6, 1, 3, 5, 0, 7); break;
    case 4500: if (F->ns == 6 && R[0] == 4 && R[1] == 3 && R[2] == 3 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(4500, 4, 3, 3, 5, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 4608: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 2 && R[5] == 3 && R[6] == 3) return GF_ROW(4608, 4, 4, 4, 4, 2, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 4800: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 3 && R[4] == 5 && R[5] == 5) return GF_ROW(4800, 4, 4, 4, 3, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 4860: if (F->ns == 7 && R[0] == 4 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 5) return GF_ROW(4860, 4, 3, 3, 3, 3, 3, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 5000: if (F->ns == 6 && R[0] == 4 && R[1] == 2 && R[2] == 5 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(5000, 4, 2, 5, 1, 5, 1, 5, 1, 5, 1, 0, 2, 3, 4, 5, 1, 2, 3, 4, 5); break;
    case 5120: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 4 && R[5] == 5) return GF_ROW(5120, 4, 4, 4, 4, 4, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 5184: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3) return GF_ROW(5184, 4, 4, 4, 3, 3, 3, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 5400: if (F->ns == 7 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 5 && R[6] == 5) return GF_ROW(5400, 4, 2, 3, 3, 3, 5, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 5625: if (F->ns == 6 && R[0] == 3 && R[1] == 3 && R[2] == 5 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(5625, 3, 3, 5, 1, 5, 1, 5, 1, 5, 1, 0, 2, 3, 4, 5, 1, 2, 3, 4, 5); break;
    case 5760: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 2 && R[4] == 3 && R[5] == 3 && R[6] == 5) return GF_ROW(5760, 4, 4, 4, 2, 3, 3, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 5832: if (F->ns == 8 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 3 && R[6] == 3 && R[7] == 3) return GF_ROW(5832, 4, 2, 3, 3, 3, 3, 1, 1, 3, 3, 0, 2, 4, 0, 6, 1, 3, 5, 0, 7); break;
    case 6000: if (F->ns == 6 && R[0] == 4 && R[1] == 4 && R[2] == 3 && R[3] == 5 && R[4] == 5 && R[5] == 5) return GF_ROW(6000, 4, 4, 3, 5, 5, 1, 1, 1, 5, 1, 0, 2, 4, 0, 5, 1, 3, 4, 0, 5); break;
    case 6075: if (F->ns == 7 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3 && R[5] == 5 && R[6] == 5) return GF_ROW(6075, 3, 3, 3, 3, 3, 5, 1, 1, 5, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    case 6144: if (F->ns == 7 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4 && R[4] == 4 && R[5] == 2 && R[6] == 3) return GF_ROW(6144, 4, 4, 4, 4, 4, 2, 1, 1, 3, 1, 0, 2, 4, 0, 6, 1, 3, 5, 0, 6); break;
    }
#undef GF_ROW
    return 0;
}

template <int N, int NT, int G, int A0, int B0, int A1, int B1, int A2, int B2>
__global__ void __launch_bounds__(NT) gf_col_k(const float2 *__restrict__ tw, int4 ta, int4 tb, float2 *x, int B, long es, int cin, int cout)
{
    __shared__ float2 gcs[N * G];
    const long c0 = (long)blockIdx.x * G;
    for (int i = threadIdx.x; i < N * G; i += NT) {
        const int g = i % G, k = i / G;
        float2 a = make_float2(0.0f, 0.0f);
        if (c0 + g < B) a = x[c0 + g + k * es];
        if (cin) a.y = -a.y;
        gcs[i] = a;
    }
    __syncthreads();
    gf_step<A0, B0, 1, N, NT, G>(gcs, gcs, tw + ta.x, tw + tb.x, 0, 0, 1);
    __syncthreads();
    gf_step<A1, B1, A0 * B0, N, NT, G>(gcs, gcs, tw + ta.y, tw + tb.y, 0, 0, 1);
    __syncthreads();
    if (A2 * B2 > 1) {   /* (a third step) */
        gf_step<A2, B2, A0 * B0 * A1 * B1, N, NT, G>(gcs, gcs, tw + ta.z, tw + tb.z, 0, 0, 1);
        __syncthreads();
    }
    for (int i = threadIdx.x; i < N * G; i += NT) {
        const int g = i % G, k = i / G;
        float2 a = gcs[i];
        if (cout) a.y = -a.y;
        if (c0 + g < B) x[c0 + g + k * es] = a;
    }
}
/* the plans: every 2-, 3-, 5-smooth length 16..256, its stages (gfft_new's) in steps of two (generated; at most three steps) */
static int gf_col(const gfft *F, float2 *x, int batch, long es, int inv, cudaStream_t cs)
{
    static int on = -1;
    if (on < 0) on = !getenv("RECON_GFFT_ROW") || atoi(getenv("RECON_GFFT_ROW")) > 0;
    if (!on || F->s0 < 0) return 0;
    const int *R = F->rad;
#define GF_COL(n, a0, b0, a1, b1, a2, b2, s0, s1, s2, u0, u1, u2)                                                                            \
    (gf_col_k<n, 256, 16, a0, b0, a1, b1, a2, b2><<<(unsigned)((batch + 15) / 16), 256, 0, cs>>>(                                            \
         F->tw, make_int4((int)F->toff[s0], (int)F->toff[s1], (int)F->toff[s2], 0), make_int4((int)F->toff[u0], (int)F->toff[u1], (int)F->toff[u2], 0), x, \
         batch, es, inv, inv),                                                                                                               \
     1)
    switch (F->n) {
    case 16: if (F->ns == 2 && R[0] == 4 && R[1] == 4) return GF_COL(16, 4, 4, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0); break;
    case 18: if (F->ns == 3 && R[0] == 2 && R[1] == 3 && R[2] == 3) return GF_COL(18, 2, 3, 3, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 20: if (F->ns == 2 && R[0] == 4 && R[1] == 5) return GF_COL(20, 4, 5, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0); break;
    case 24: if (F->ns == 3 && R[0] == 4 && R[1] == 2 && R[2] == 3) return GF_COL(24, 4, 2, 3, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 25: if (F->ns == 2 && R[0] == 5 && R[1] == 5) return GF_COL(25, 5, 5, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0); break;
    case 27: if (F->ns == 3 && R[0] == 3 && R[1] == 3 && R[2] == 3) return GF_COL(27, 3, 3, 3, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 30: if (F->ns == 3 && R[0] == 2 && R[1] == 3 && R[2] == 5) return GF_COL(30, 2, 3, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 32: if (F->ns == 3 && R[0] == 4 && R[1] == 4 && R[2] == 2) return GF_COL(32, 4, 4, 2, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 36: if (F->ns == 3 && R[0] == 4 && R[1] == 3 && R[2] == 3) return GF_COL(36, 4, 3, 3, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 40: if (F->ns == 3 && R[0] == 4 && R[1] == 2 && R[2] == 5) return GF_COL(40, 4, 2, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 45: if (F->ns == 3 && R[0] == 3 && R[1] == 3 && R[2] == 5) return GF_COL(45, 3, 3, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 48: if (F->ns == 3 && R[0] == 4 && R[1] == 4 && R[2] == 3) return GF_COL(48, 4, 4, 3, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 50: if (F->ns == 3 && R[0] == 2 && R[1] == 5 && R[2] == 5) return GF_COL(50, 2, 5, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 54: if (F->ns == 4 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 3) return GF_COL(54, 2, 3, 3, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 60: if (F->ns == 3 && R[0] == 4 && R[1] == 3 && R[2] == 5) return GF_COL(60, 4, 3, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 64: if (F->ns == 3 && R[0] == 4 && R[1] == 4 && R[2] == 4) return GF_COL(64, 4, 4, 4, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 72: if (F->ns == 4 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 3) return GF_COL(72, 4, 2, 3, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 75: if (F->ns == 3 && R[0] == 3 && R[1] == 5 && R[2] == 5) return GF_COL(75, 3, 5, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 80: if (F->ns == 3 && R[0] == 4 && R[1] == 4 && R[2] == 5) return GF_COL(80, 4, 4, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 81: if (F->ns == 4 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 3) return GF_COL(81, 3, 3, 3, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 90: if (F->ns == 4 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 5) return GF_COL(90, 2, 3, 3, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 96: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 2 && R[3] == 3) return GF_COL(96, 4, 4, 2, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 100: if (F->ns == 3 && R[0] == 4 && R[1] == 5 && R[2] == 5) return GF_COL(100, 4, 5, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 108: if (F->ns == 4 && R[0] == 4 && R[1] == 3 && R[2] == 3 && R[3] == 3) return GF_COL(108, 4, 3, 3, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 120: if (F->ns == 4 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 5) return GF_COL(120, 4, 2, 3, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 125: if (F->ns == 3 && R[0] == 5 && R[1] == 5 && R[2] == 5) return GF_COL(125, 5, 5, 5, 1, 1, 1, 0, 2, 0, 1, 2, 0); break;
    case 128: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 2) return GF_COL(128, 4, 4, 4, 2, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 135: if (F->ns == 4 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 5) return GF_COL(135, 3, 3, 3, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 144: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 3 && R[3] == 3) return GF_COL(144, 4, 4, 3, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 150: if (F->ns == 4 && R[0] == 2 && R[1] == 3 && R[2] == 5 && R[3] == 5) return GF_COL(150, 2, 3, 5, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 160: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 2 && R[3] == 5) return GF_COL(160, 4, 4, 2, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 162: if (F->ns == 5 && R[0] == 2 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3) return GF_COL(162, 2, 3, 3, 3, 3, 1, 0, 2, 4, 1, 3, 4); break;
    case 180: if (F->ns == 4 && R[0] == 4 && R[1] == 3 && R[2] == 3 && R[3] == 5) return GF_COL(180, 4, 3, 3, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 192: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 3) return GF_COL(192, 4, 4, 4, 3, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 200: if (F->ns == 4 && R[0] == 4 && R[1] == 2 && R[2] == 5 && R[3] == 5) return GF_COL(200, 4, 2, 5, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 216: if (F->ns == 5 && R[0] == 4 && R[1] == 2 && R[2] == 3 && R[3] == 3 && R[4] == 3) return GF_COL(216, 4, 2, 3, 3, 3, 1, 0, 2, 4, 1, 3, 4); break;
    case 225: if (F->ns == 4 && R[0] == 3 && R[1] == 3 && R[2] == 5 && R[3] == 5) return GF_COL(225, 3, 3, 5, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 240: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 3 && R[3] == 5) return GF_COL(240, 4, 4, 3, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 243: if (F->ns == 5 && R[0] == 3 && R[1] == 3 && R[2] == 3 && R[3] == 3 && R[4] == 3) return GF_COL(243, 3, 3, 3, 3, 3, 1, 0, 2, 4, 1, 3, 4); break;
    case 250: if (F->ns == 4 && R[0] == 2 && R[1] == 5 && R[2] == 5 && R[3] == 5) return GF_COL(250, 2, 5, 5, 5, 1, 1, 0, 2, 0, 1, 3, 0); break;
    case 256: if (F->ns == 4 && R[0] == 4 && R[1] == 4 && R[2] == 4 && R[3] == 4) return GF_COL(256, 4, 4, 4, 4, 1, 1, 0, 2, 0, 1, 3, 0); break;
    }
#undef GF_COL
    return 0;
}

static void gf_pass(const gfft *F, int sa, int sb, const float2 *x, float2 *y, int batch, long es, long bs, int inv, cudaStream_t cs)
{
    long len = 1;
    for (int s = sa; s < sb; s++) len *= F->rad[s];
    const int early = sa == 0, rows = es == 1;
    const long L = F->n / len;   /* pass A: L units (c + L k); pass B: R = L units (c + R k) */
    int G = (int)(GF_SLOTS / len);
    if (G > GF_GMAX) G = GF_GMAX;
    const int nunit = (int)L, span = rows ? nunit : batch;
    if (G > span) G = span;
    const size_t shm = sizeof(float2) * 2 * (size_t)G * len;
    static int attr;
    if (!attr) attr = 1, cudaFuncSetAttribute(gfft_pass_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(sizeof(float2) * 2 * GF_SLOTS));
    const dim3 grid((unsigned)((span + G - 1) / G), (unsigned)(rows ? batch : nunit));
    gfft_pass_k<<<grid, 256, shm, cs>>>(F->stg + sa, sb - sa, F->tw, x, y, (int)len, (int)L, nunit, G, early, batch, es, bs, inv && sa == 0, inv && sb == F->ns, rows);
}

__global__ void gfft_copy_k(const float2 *__restrict__ w, float2 *__restrict__ x, int n, int B, long es, long bs, int cj)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)n * B) return;
    const int b = (int)(t % B), j = (int)(t / B);
    float2 v = w[b * bs + j * es];
    if (cj) v.y = -v.y;
    x[b * bs + j * es] = v;
}

void gfft_exec(const gfft *F, void *xv, void *wv, int batch, long es, long bs, int inv) { gfft_exec_s(F, xv, wv, batch, es, bs, inv, nullptr); }

void gfft_exec_s(const gfft *F, void *xv, void *wv, int batch, long es, long bs, int inv, void *csv)
{
    float2 *a = (float2 *)xv, *b = (float2 *)wv;
    const cudaStream_t cs = (cudaStream_t)csv;
    if (F->ns == 0) return;
    if (F->s0 >= 0) {   /* shared-memory passes: one in place, or two (x -> w -> x) */
        const int rows = es == 1;
        if (rows && gf_row(F, a, batch, bs, inv, cs)) return;
        if (!rows && bs == 1 && gf_col(F, a, batch, es, inv, cs)) return;
        if (F->n <= (rows ? GF_SLOTS : GF_SLOTS / 8)) return gf_pass(F, 0, F->ns, a, a, batch, es, bs, inv, cs);
        int s0 = -1;
        long R = 1, best = 0;
        for (int s = 0; s < F->ns; s++) {
            if (s > 0) {
                const long L = F->n / R, lo = R < L ? R : L, hi = R < L ? L : R;
                if (hi <= GF_SLOTS / 8 && lo > best) s0 = s, best = lo;
            }
            R *= F->rad[s];
        }
        if (s0 > 0) {
            gf_pass(F, 0, s0, a, b, batch, es, bs, inv, cs), gf_pass(F, s0, F->ns, b, a, batch, es, bs, inv, cs);
            return;
        }
    }
    int len = F->n, st = 1;
    const int rows = es == 1;
    for (int s = 0; s < F->ns; s++) {
        const int r = F->rad[s], m = len / r;
        const long tot = (long)batch * m * st;
        gfft_stage_k<<<(unsigned)((tot + 255) / 256), 256, 0, cs>>>(r, m, st, F->tw + F->toff[s], a, b, batch, es, bs, inv && s == 0, inv && s == F->ns - 1, rows);
        float2 *t = a;
        a = b, b = t;
        len = m, st *= r;
    }
    if (a != (float2 *)xv) {
        const long tot = (long)F->n * batch;
        gfft_copy_k<<<(unsigned)((tot + 255) / 256), 256, 0, cs>>>(a, (float2 *)xv, F->n, batch, es, bs, 0);
    }
}

/* rows and columns of a random matrix against the CPU transform (fft.c), forward and inverse; the shared-memory passes bit-identical
   to one kernel per stage */
static int test_gfft(void)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || !ndev) return printf("gfft: no CUDA device\n"), RECON_SKIP;
    const int ns[][2] = {{4800, 6}, {1296, 5}, {13500, 3}, {60, 7}, {2, 3}, {1, 2}, {125, 9}, {16384, 5}, {10240, 3}, {8640, 4}, {2000, 37}, {300, 41}, {256, 9}, {180, 50}, {80, 33}, {2048, 3}, {3125, 2}, {6144, 2}, {2187, 3}, {5000, 2}, {243, 17}, {125, 20}, {128, 16}, {162, 40}};
    int bad = 0;
    for (size_t t = 0; t < sizeof ns / sizeof *ns; t++) {
        const int n = ns[t][0], B = ns[t][1];
        gfft *F = gfft_new(n);
        fft_plan *P = fft_plan_new(n);
        cf *h = (cf *)xmalloc(sizeof(cf) * (size_t)n * B), *ref = (cf *)xmalloc(sizeof(cf) * (size_t)n * B), *got = (cf *)xmalloc(sizeof(cf) * (size_t)n * B),
           *col = (cf *)xmalloc(sizeof(cf) * n), *w = (cf *)xmalloc(sizeof(cf) * n);
        uint64_t s = 99 + n;
        for (int i = 0; i < n * B; i++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            const float re = (float)((s >> 40) & 0xffff) / 65536.0f - 0.5f;
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            h[i] = re + ((float)((s >> 40) & 0xffff) / 65536.0f - 0.5f) * I;
        }
        void *dx, *dw;
        cudaMalloc(&dx, sizeof(cf) * (size_t)n * B), cudaMalloc(&dw, sizeof(cf) * (size_t)n * B);
        for (int layout = 0; layout < 2; layout++)
            for (int inv = 0; inv < 2; inv++) {
                const long es = layout ? B : 1, bs = layout ? 1 : n;   /* layout 1: the transforms are the columns of an n x B matrix */
                for (int b = 0; b < B; b++) {
                    for (int j = 0; j < n; j++) col[j] = h[b * bs + j * es];
                    fft_exec(P, col, w, inv);
                    for (int j = 0; j < n; j++) ref[b * bs + j * es] = col[j];
                }
                cudaMemcpy(dx, h, sizeof(cf) * (size_t)n * B, cudaMemcpyHostToDevice);
                gfft_exec(F, dx, dw, B, es, bs, inv);
                cudaMemcpy(got, dx, sizeof(cf) * (size_t)n * B, cudaMemcpyDeviceToHost);
                const int s0 = F->s0;
                F->s0 = -1;
                cudaMemcpy(dx, h, sizeof(cf) * (size_t)n * B, cudaMemcpyHostToDevice);
                gfft_exec(F, dx, dw, B, es, bs, inv);
                F->s0 = s0;
                cf *st1 = (cf *)xmalloc(sizeof(cf) * (size_t)n * B);
                cudaMemcpy(st1, dx, sizeof(cf) * (size_t)n * B, cudaMemcpyDeviceToHost);
                if (memcmp(st1, got, sizeof(cf) * (size_t)n * B)) {
                    long k = 0;
                    for (long i = 0; i < (long)n * B; i++) k += memcmp(st1 + i, got + i, sizeof(cf)) != 0;
                    printf("gfft: n %d batch %d %s %s: %ld of %ld elements differ between the passes and the per-stage kernels\n", n, B, layout ? "columns" : "rows", inv ? "inverse" : "forward", k, (long)n * B), bad = 1;
                }
                free(st1);
                double e = 0, mag = 0;
                for (int i = 0; i < n * B; i++) e = fmax(e, cabsf(got[i] - ref[i])), mag = fmax(mag, cabsf(ref[i]));
                if (!(e <= 1e-5 * mag + 1e-6)) printf("gfft: n %d batch %d %s %s: max |gpu - cpu| %.3g of %.3g\n", n, B, layout ? "columns" : "rows", inv ? "inverse" : "forward", e, mag), bad = 1;
            }
        cudaFree(dx), cudaFree(dw), gfft_free(F), fft_plan_free(P), free(h), free(ref), free(got), free(col), free(w);
    }
    return bad || cudaGetLastError() != cudaSuccess;
}
RECON_TEST(gfft);

/* recon gfftbench: phase()'s transforms timed on a random ny x nx complex matrix (rows, columns, each forward and inverse), against a
   copy of the same bytes (read + write: the bandwidth a pass could reach); a crc of the result after a fixed sequence (identity across
   variants) */
__global__ void gfb_copy_k(const float2 *__restrict__ x, float2 *__restrict__ y, long n)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) y[t] = x[t];
}
static int cmd_gfftbench(int argc, char **argv)
{
    static const char *const known[] = {"nx", "ny", "reps", nullptr};
    const opts o = {argc, argv, known};
    if (opt_check(&o, "[--nx 4800 --ny 180 --reps 300]")) return 2;
    const int nx = (int)opt_i(&o, "nx", 4800), ny = (int)opt_i(&o, "ny", 180), reps = (int)opt_i(&o, "reps", 300);
    const long n = (long)nx * ny;
    gfft *px = gfft_new(nx), *py = gfft_new(ny);
    if (!px || !py) return fprintf(stderr, "gfftbench: sizes must factor into 2, 3, 5\n"), 1;
    float2 *h = (float2 *)xmalloc(sizeof(float2) * n), *x, *w, *c;
    uint64_t s = 7;
    for (long i = 0; i < n; i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        h[i].x = (float)((s >> 40) & 0xffff) / 65536.0f - 0.5f;
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        h[i].y = (float)((s >> 40) & 0xffff) / 65536.0f - 0.5f;
    }
    cudaMalloc((void **)&x, sizeof(float2) * n), cudaMalloc((void **)&w, sizeof(float2) * n), cudaMalloc((void **)&c, sizeof(float2) * n);
    cudaMemcpy(x, h, sizeof(float2) * n, cudaMemcpyHostToDevice);
    gfft_exec(px, x, w, ny, 1, nx, 0), gfft_exec(py, x, w, nx, nx, 1, 0), gfft_exec(py, x, w, nx, nx, 1, 1), gfft_exec(px, x, w, ny, 1, nx, 1);
    cudaMemcpy(h, x, sizeof(float2) * n, cudaMemcpyDeviceToHost);
    unsigned long crc = 0;
    for (long i = 0; i < 2 * n; i++) {
        unsigned u;
        memcpy(&u, (float *)h + i, 4);
        crc = (crc * 1000003ul) ^ u;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    const char *nm[5] = {"copy", "rows fwd", "columns fwd", "columns inv", "rows inv"};
    double us[5];
    for (int k = 0; k < 5; k++) {
        float best = 1e30f;
        for (int rr = 0; rr < 3; rr++) {
            cudaEventRecord(e0);
            for (int i = 0; i < reps; i++) {
                if (k == 0) gfb_copy_k<<<(unsigned)((n + 255) / 256), 256>>>(x, c, n);
                else if (k == 1) gfft_exec(px, x, w, ny, 1, nx, 0);
                else if (k == 2) gfft_exec(py, x, w, nx, nx, 1, 0);
                else if (k == 3) gfft_exec(py, x, w, nx, nx, 1, 1);
                else gfft_exec(px, x, w, ny, 1, nx, 1);
            }
            cudaEventRecord(e1), cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best) best = ms;
        }
        us[k] = 1e3 * best / reps;
    }
    printf("gfftbench: %d x %d complex (%.1f MB); crc %016lx; per call:", ny, nx, n * 8e-6, crc);
    for (int k = 0; k < 5; k++) printf(" %s %.1f us%s", nm[k], us[k], k ? "" : ",");
    printf(" (%.2f / %.2f / %.2f / %.2f copies)\n", us[1] / us[0], us[2] / us[0], us[3] / us[0], us[4] / us[0]);
    cudaFree(x), cudaFree(w), cudaFree(c), gfft_free(px), gfft_free(py), free(h);
    return cudaGetLastError() != cudaSuccess;
}
RECON_CMD(gfftbench, cmd_gfftbench, "phase retrieval's FFTs timed: gfftbench [--nx 4800 --ny 180 --reps 300]");
