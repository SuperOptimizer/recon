#include "gfft.h"
#include "fft.h"
#include "recon.h"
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
    if (cudaMalloc((void **)&F->stg, sizeof(int2) * GF_MAXST) != cudaSuccess) return free(h), free(F), nullptr;
    cudaMemcpy(F->stg, hs, sizeof(int2) * GF_MAXST, cudaMemcpyHostToDevice);
    if (cudaMalloc((void **)&F->tw, sizeof(float2) * (size_t)(tot + 1)) != cudaSuccess) return free(h), free(F), nullptr;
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

__device__ __forceinline__ float2 cadd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 csub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 cmul(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__device__ __forceinline__ float2 cscl(float s, float2 a) { return make_float2(s * a.x, s * a.y); }
__device__ __forceinline__ float2 cmi(float2 a) { return make_float2(a.y, -a.x); }   /* a * (-i) */
__device__ __forceinline__ float2 cpi(float s, float2 a) { return make_float2(-s * a.y, s * a.x); }   /* a * (s i) */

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
    const int ns[][2] = {{4800, 6}, {1296, 5}, {13500, 3}, {60, 7}, {2, 3}, {1, 2}, {125, 9}, {16384, 5}, {10240, 3}, {8640, 4}, {2000, 37}, {300, 41}, {256, 9}};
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
