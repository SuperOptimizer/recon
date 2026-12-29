#include "gpipe.h"
#include "obs.h"
#include "fft.h"
#include "gfft.h"
#include "hbp.h"
#include "recon.h"
#include "gmem.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/mman.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GP_PLANS = 16 };
enum { GP_RING = 4 };
struct gpipe {
    const fbp_geo *G;
    const fbp_roi *R;
    const float *S;
    int Ws, pm, ur, nx, maxin, cap, nyp[GP_PLANS], nplan;
    float alpha, ucoef;
    gfft *px, *pyp[GP_PLANS], *pf;   /* Paganin rows, Paganin columns per height, the ramp filter */
    float *d_in, *d_rin, *d_ukern, *d_wh, *d_hf, *d_q, *d_ang, *d_vol;
    float2 *d_x, *d_w, *d_p, *d_t, *d_ph, *d_z;
    float4 *d_par, *h_par;
    float *h_ang;
    size_t slot;     /* floats per slot of d_q: maxin x Wo */
    int n;           /* frames in the batch */
    /* mode 1, 2: per-slice sinograms (nz x nbin rows of Wsn columns; row b holds filtered-row columns off[b] .. off[b] + Wsn - 1),
       backprojected at the end, directly (1) or two-level (2) */
    int mode, Wsn, *h_fb, *d_fb, *d_off;
    float *h_fe, *d_fe;   /* rolling shutter: per frame, the bin shift of its row r0 (in steps of the split's bin grid) */
    float *d_tmp;    /* one slice of sinogram rows (the angular filter) */
    float *d_tmp2;   /* a second, for two-level backprojection two slices at once (allocated on first use) */
    float *d_taps;   /* the Wiener angular filter's taps */
    float *d_sino;
    hbp *hb;
    pthread_mutex_t mu;
    double sec;
    /* the run report (obs.h): per stage device ms (upload, phase, filter, sino or direct bp, final) and its floor's bytes, idle gaps */
    /* overlap: uploads on their own stream into two input buffers (inb), each call's compute on the default stream after its upload;
       the call returns once its upload is done (the caller's host rows are free), not its compute. A ring of GP_RING calls' events:
       per call c0..c3 (compute start, after phase, after filter, end) and u0, u1 (upload), harvested GP_RING calls later; that also
       bounds how far the device lags. Per-frame parameters go up once per batch from two pinned host sets (hset) */
    cudaStream_t sup;
    cudaStream_t cs;   /* compute: mode 5 a non-blocking stream of its own, else the default stream */
    float *inb[2];
    cudaEvent_t ev[GP_RING][6], evfree[2], evh[2];
    int freed[2], hset, hused[2];
    int64_t ncall, nharv;
    double ms[5], fbytes[5], fflops[5], fsmem[5], idle, idle_max, final_s;   /* fsmem: shared-memory bytes (the two-level sums) */
    int64_t gaps, qpairs;
    int err;
    /* mode 5 (filtered rows to the host): each call's filtered rows go to slots 2 s, 2 s + 1 of ring slot s and down to h_stage[s];
       the sink gets them when the slot is harvested (GP_RING calls later, or gpipe_drain) */
    void (*sink)(void *u, int k, int r0, int nr, const float *rows);
    void *sinku;
    float *(*dest)(void *u, int k, int *r0, int *nr);   /* or: frame k's rows [*r0, *r0 + *nr) go straight to this pinned memory */
    float *h_stage[GP_RING];
    int pend_n[GP_RING], pend_k[GP_RING][2], pend_r0[GP_RING], pend_nr[GP_RING];
    /* gpipe_feed: filtered rows from the host, staged in two pinned sets (h_qs, as h_par) */
    float *h_qs[2];
    /* gpipe_qhalf: the filtered rows cross to and from the host as IEEE half floats (d_qh: their device side, slot by slot as d_q) */
    int qhalf;
    unsigned short *d_qh;
    double feed_s;
    /* flat field, stripes, beam normalisation and stitching on the device (gpipe_prep_init; gpipe_parts) */
    const prep *P;
    int gprep, norm, air0, air1, order[ACQ_MAXPART];
    float *d_dark[ACQ_MAXPART], *d_f0[ACQ_MAXPART], *d_f1[ACQ_MAXPART], *d_stripe[ACQ_MAXPART];
    float *d_sw, *d_warp;   /* d_warp: the parts' distortion maps, 20 coefficients each */     /* stitch table: per part and stitched column, the normalised weight, the source column and fraction */
    int *d_si;
    float *rawb[2];  /* raw parts of the call's frames: frame i, part p at (i np + p) maxin W */
};

static int ck(cudaError_t e, const char *what)
{
    if (e == cudaSuccess) return 0;
    fprintf(stderr, "gpipe: %s: %s\n", what, cudaGetErrorString(e));
    return -1;
}

/* Page-locked blocks that every window of slices takes anew are kept when they are given back, and handed out again; and a block that the driver refuses is
   asked for again for some 20 s: on a loaded host one of 238 MB was refused in a height's tenth window, after nine in which the same block had been given */
typedef struct { void *p; size_t n; int used; } hblock;
static hblock hblocks[64];
static int nhblock;
static pthread_mutex_t hblock_mu = PTHREAD_MUTEX_INITIALIZER;
static int host_refuse;   /* (a test: so many answers of the driver count as refusals) */
static void host_drop(void)   /* what nobody uses goes back to the driver; under the lock */
{
    for (int i = 0; i < nhblock;)
        if (hblocks[i].used) i++;
        else cudaFreeHost(hblocks[i].p), hblocks[i] = hblocks[--nhblock];
}
static int host_take(void **p, size_t n, const char *what)
{
    int bad = 1;
    *p = nullptr;
    pthread_mutex_lock(&hblock_mu);
    for (int i = 0; i < nhblock && bad; i++)
        if (!hblocks[i].used && hblocks[i].n >= n && hblocks[i].n <= n + n / 4) hblocks[i].used = 1, *p = hblocks[i].p, bad = 0;
    for (int t = 0; t < 8 && bad; t++) {
        if (t) {
            const struct timespec w = {.tv_sec = t < 4 ? 0 : 5, .tv_nsec = t < 4 ? 300000000L : 0};
            fprintf(stderr, "gpipe: %s: %zu bytes of page-locked memory refused, asked for again\n", what, n), host_drop();
            pthread_mutex_unlock(&hblock_mu), nanosleep(&w, nullptr), pthread_mutex_lock(&hblock_mu);   /* (others may give theirs back) */
        }
        bad = host_refuse > 0 ? host_refuse-- : cudaMallocHost(p, n) != cudaSuccess;
        if (!bad && nhblock < 64) hblocks[nhblock++] = (hblock){.p = *p, .n = n, .used = 1};
    }
    pthread_mutex_unlock(&hblock_mu);
    if (bad) *p = nullptr, fprintf(stderr, "gpipe: %s: out of page-locked memory\n", what);
    return bad;
}
static void host_give(void *p)   /* (nothing is copying to it or from it any more) */
{
    if (!p) return;
    pthread_mutex_lock(&hblock_mu);
    size_t idle = 0;
    int at = -1;
    for (int i = 0; i < nhblock; i++) at = hblocks[i].p == p ? i : at, idle += hblocks[i].used ? 0 : hblocks[i].n;
    if (at < 0) cudaFreeHost(p);
    else if (idle + hblocks[at].n > (size_t)3 << 30) cudaFreeHost(p), hblocks[at] = hblocks[--nhblock];
    else hblocks[at].used = 0;
    pthread_mutex_unlock(&hblock_mu);
}
static unsigned nb(long n) { return (unsigned)((n + 255) / 256); }

/* complex ny x nx from two real nin x Ws arrays, edge padded: (ty, tx) the offset of the data */
__global__ void pad_k(const float *__restrict__ a, const float *__restrict__ b, int nin, int Ws, int ny, int nx, int ty, int tx, float2 *__restrict__ x)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)ny * nx) return;
    const int r = (int)(t / nx), c = (int)(t % nx);
    int sr = r - ty, sc = c - tx;
    sr = sr < 0 ? 0 : sr >= nin ? nin - 1 : sr;
    sc = sc < 0 ? 0 : sc >= Ws ? Ws - 1 : sc;
    const long i = (long)sr * Ws + sc;
    x[t] = make_float2(a[i], b ? b[i] : 0.0f);
}
/* the Paganin filter with the 1 / (nx ny) of the inverse transform */
/* gpm: the generalised Paganin method (Paganin & Pelliccia 2020): |f|^2 replaced by (2 - cos 2 pi fx - cos 2 pi fy) / (2 pi^2), the same
   at low frequencies, milder near the sampling limit (the discrete Laplacian's symbol instead of the continuous one) */
/* ms > 0 (--mtf): times (1 + mn) M / (M^2 + mn), M = exp(-ms |f|^2), ms = 2 pi^2 sigma^2: the detector MTF inverted where M^2 >> mn,
   at most (1 + mn) / (2 sqrt mn), falling to 0 beyond (villa vc_tomography mtf_paganin, the Wiener form) */
__global__ void paganin_k(float2 *__restrict__ x, int ny, int nx, float alpha, int gpm, float ms, float mn)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)ny * nx) return;
    const int r = (int)(t / nx), c = (int)(t % nx);
    const float fy = (float)(r <= ny / 2 ? r : r - ny) / ny, fx = (float)(c <= nx / 2 ? c : c - nx) / nx;
    const float q = gpm ? (2.0f - __cosf(6.2831853f * fx) - __cosf(6.2831853f * fy)) * 0.050660592f : fx * fx + fy * fy;   /* 1 / (2 pi^2) */
    float g = 1.0f / ((1.0f + alpha * q) * ((float)nx * ny));
    if (ms > 0) {
        const float m = __expf(-ms * (fx * fx + fy * fy));
        g *= (1.0f + mn) * m / (m * m + mn);
    }
    x[t] = make_float2(x[t].x * g, x[t].y * g);
}
__global__ void crop_k(const float2 *__restrict__ x, int nin, int Ws, int nx, int ty, int tx, float2 *__restrict__ p)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nin * Ws) return;
    const int r = (int)(t / Ws), c = (int)(t % Ws);
    p[t] = x[(long)(r + ty) * nx + c + tx];
}
__global__ void pack_k(const float *__restrict__ a, const float *__restrict__ b, long n, float2 *__restrict__ p)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) p[t] = make_float2(a[t], b ? b[t] : 0.0f);
}
/* unsharp mask, horizontal Gaussian pass, reflected at the row ends */
__global__ void hpass_k(const float2 *__restrict__ p, int nin, int Ws, const float *__restrict__ kern, int ur, float2 *__restrict__ o)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nin * Ws) return;
    const int r = (int)(t / Ws), c = (int)(t % Ws);
    float2 acc = make_float2(0, 0);
    for (int k = -ur; k <= ur; k++) {
        int cc = c + k;
        cc = cc < 0 ? -cc - 1 : cc >= Ws ? 2 * Ws - cc - 1 : cc;
        const float2 v = p[(long)r * Ws + cc];
        const float w = kern[k + ur];
        acc.x += w * v.x, acc.y += w * v.y;
    }
    o[t] = acc;
}
/* vertical pass, (1 + c) x - c G * x, then -log; output rows [r0, r1) of the held rows [a0, a0 + nin) */
__global__ void vlog_k(const float2 *__restrict__ p, const float2 *__restrict__ h, int nin, int Ws, int a0, int r0, int nr,
                       const float *__restrict__ kern, int ur, float coef, float2 *__restrict__ o)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nr * Ws) return;
    const int r = (int)(t / Ws), c = (int)(t % Ws), lr = r + r0 - a0;
    float2 v = p[(long)lr * Ws + c];
    if (ur > 0) {
        float2 acc = make_float2(0, 0);
        for (int k = -ur; k <= ur; k++) {
            int rr = lr + k;
            rr = rr < 0 ? -rr - 1 : rr >= nin ? 2 * nin - rr - 1 : rr;
            const float2 u = h[(long)rr * Ws + c];
            const float w = kern[k + ur];
            acc.x += w * u.x, acc.y += w * u.y;
        }
        v.x = (1 + coef) * v.x - coef * acc.x, v.y = (1 + coef) * v.y - coef * acc.y;
    }
    o[t] = make_float2(-__logf(fmaxf(v.x, 1e-6f)), -__logf(fmaxf(v.y, 1e-6f)));
}
/* rows of the ramp filter's input: half-acquisition weights, zero padding, the data at column j + uoff */
__global__ void zpad_k(const float2 *__restrict__ ph, int nr, int W, const float *__restrict__ wh, int uoff, int N, float2 *__restrict__ z)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nr * N) return;
    const int r = (int)(t / N), j = (int)(t % N) - uoff;
    float2 v = make_float2(0, 0);
    if (j >= 0 && j < W) {
        const float2 u = ph[(long)r * W + j];
        v = make_float2(wh[j] * u.x, wh[j] * u.y);
    }
    z[t] = v;
}
__global__ void hf_k(float2 *__restrict__ z, int nr, int N, const float *__restrict__ hf)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nr * N) return;
    const float h = hf[t % N];
    z[t] = make_float2(z[t].x * h, z[t].y * h);
}
/* the ramp filter and, per row, the axis tilt's shift (--tilt: row r0 + r sits w = tilt (r0 + r - hc) columns off; out[j] = in[j + w]) as
   a phase ramp: a band-limited sub-pixel shift, no interpolation blur. Its impulse response is real (H(-f) = conj H(f), the Nyquist bin
   real), so the two frames packed as real and imaginary parts stay apart */
__global__ void hft_k(float2 *__restrict__ z, int nr, int N, const float *__restrict__ hf, float tilt, int r0, float hc)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nr * N) return;
    const int k = (int)(t % N), r = (int)(t / N);
    const float h = hf[k], w = tilt * ((float)(r0 + r) - hc);
    float c, s;
    if (2 * k == N) c = cospif(w), s = 0;
    else sincospif(2.0f * (float)(2 * k < N ? k : k - N) / (float)N * w, &s, &c);
    const float2 v = z[t];
    z[t] = make_float2(h * (v.x * c - v.y * s), h * (v.x * s + v.y * c));
}
__global__ void split_k(const float2 *__restrict__ z, int nr, int N, int Wo, float *__restrict__ qa, float *__restrict__ qb)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nr * Wo) return;
    const int r = (int)(t / Wo), j = (int)(t % Wo);
    const float2 v = z[(long)r * N + j];
    qa[t] = v.x;
    if (qb) qb[t] = v.y;
}
/* IEEE half <-> float, round to nearest even (subnormals kept; no cuda_fp16.h) */
__device__ __forceinline__ unsigned short f2h(float f)
{
    const unsigned x = __float_as_uint(f), s = (x >> 16) & 0x8000u, E = (x >> 23) & 0xffu;
    unsigned m = x & 0x7fffffu;
    if (E == 0xffu) return (unsigned short)(s | 0x7c00u | (m ? 0x200u : 0));
    const int e = (int)E - 112;   /* the half's biased exponent */
    if (e >= 31) return (unsigned short)(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (unsigned short)s;
        m |= 0x800000u;
        const int sh = 14 - e;
        unsigned h = m >> sh;
        const unsigned r = m & ((1u << sh) - 1), hf = 1u << (sh - 1);
        if (r > hf || (r == hf && (h & 1))) h++;
        return (unsigned short)(s | h);
    }
    unsigned h = ((unsigned)e << 10) | (m >> 13);
    const unsigned r = m & 0x1fffu;
    if (r > 0x1000u || (r == 0x1000u && (h & 1))) h++;   /* (a carry rounds up into the exponent, to infinity at the top) */
    return (unsigned short)(s | h);
}
__device__ __forceinline__ float h2f(unsigned short h)
{
    const unsigned s = (unsigned)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (!e) return (s ? -1.0f : 1.0f) * (float)m * 5.9604644775390625e-8f;
    if (e == 31) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112) << 23) | (m << 13));
}
__global__ void f2h_k(const float *__restrict__ a, unsigned short *__restrict__ b, long n)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) b[t] = f2h(a[t]);
}
__global__ void h2f_k(const unsigned short *__restrict__ a, float *__restrict__ b, long n)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) b[t] = h2f(a[t]);
}
/* thread per voxel: the batch's frames, each a band of filtered rows; par (per frame and slice): weight, first row in the band, the
   fraction toward the next; ang: U at (0, 0) and per ix, per iy */
__global__ void bpq_k(const float *__restrict__ q, size_t slot, const float4 *__restrict__ par, const float *__restrict__ ang, const float *__restrict__ fe,
                      float rt, int n, int nz, int ny, int nx, int Wo, float *__restrict__ vol)
{
    const int ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y * blockDim.y + threadIdx.y, iz = blockIdx.z;
    if (ix >= nx || iy >= ny) return;
    float acc = 0;
    for (int f = 0; f < n; f++) {
        const float4 p = par[(size_t)f * nz + iz];
        if (p.x == 0.0f) continue;
        const float cx = __ldg(ang + 4 * f + 1), cy = __ldg(ang + 4 * f + 2);
        float U = __ldg(ang + 4 * f) + ix * cx + iy * cy + p.w;
        if (fe) U += (__ldg(fe + f) + rt * (p.y + p.z)) * (__ldg(ang + 4 * f + 3) - ix * cy + iy * cx);   /* dU/dth = -x sin + y cos */
        if (!(U >= 0.0f && U < (float)(Wo - 1))) continue;
        const int i = (int)U;
        const float t = U - i;
        const float *q0 = q + f * slot + (size_t)(int)p.y * Wo + i, *q1 = q0 + Wo;
        const float a0 = __ldg(q0), a1 = __ldg(q0 + 1), b0 = __ldg(q1), b1 = __ldg(q1 + 1);
        const float r0 = a0 + t * (a1 - a0), r1 = b0 + t * (b1 - b0);
        acc += p.x * (r0 + p.z * (r1 - r0));
    }
    vol[((size_t)iz * ny + iy) * nx + ix] += acc;
}

/* one row of frame f's band at the sinogram row's columns: column j of bin b is detector column off[b] + j (+ the tilt shift w) */
__device__ static inline int sino_at(const float *qr, int Wo, int U0, float w, float *a0, float *a1)
{
    if (w == 0.0f) {   /* no tilt: whole columns */
        if (U0 < 0 || U0 >= Wo) return 0;
        *a0 = __ldg(qr + U0), *a1 = __ldg(qr + Wo + U0);
        return 1;
    }
    const float U = U0 + w;   /* the axis at this row sits w columns off: this row's column for the nominal axis, linear in U */
    if (!(U >= 0.0f && U < (float)(Wo - 1))) return 0;
    const int i = (int)U;
    const float t = U - i;
    *a0 = __ldg(qr + i) + t * (__ldg(qr + i + 1) - __ldg(qr + i)), *a1 = __ldg(qr + Wo + i) + t * (__ldg(qr + Wo + i + 1) - __ldg(qr + Wo + i));
    return 1;
}
/* Lanczos-a weights of the 2 a rows iv - a + 1 .. iv + a at fraction t (normalised to sum 1) */
__device__ static inline void lanczos_w(int a, float t, float *w)
{
    float s = 0;
    for (int m = 0; m < 2 * a; m++) {
        const float x = (float)(m - a + 1) - t, ax = fabsf(x);
        float v = 1.0f;
        if (ax > 1e-6f) v = ax < a ? a * sinf(3.14159265f * x) * sinf(3.14159265f * x / a) / (3.14159265f * 3.14159265f * x * x) : 0.0f;
        w[m] = v, s += v;
    }
    for (int m = 0; m < 2 * a; m++) w[m] /= s;
}
/* the row value at column U0 (+ tilt w) of frame row band qr (row iv at qr), Lanczos-a in v (a >= 2) */
__device__ static inline int sino_at_l(const float *qr, int Wo, int U0, float w, int a, const float *lw, float *val)
{
    float acc = 0;
    for (int m = 0; m < 2 * a; m++) {
        float a0, a1;
        if (!sino_at(qr + (ptrdiff_t)(m - a + 1) * Wo, Wo, U0, w, &a0, &a1)) return 0;
        acc += lw[m] * a0;
    }
    *val = acc;
    return 1;
}
/* thread per (sinogram column j, slice iz): the batch's frames added into their bins' rows, interpolated in v. With a rolling shutter
   (fe) the row a slice takes sees the angle of bin b plus e = fe[f] + rt (row - r0) steps of the split's bin grid (st bins): it goes
   to bins b + s st and b + (s + 1) st, s = floor(e), linearly */
__global__ void sino_k(const float *__restrict__ q, size_t slot, const float4 *__restrict__ par, const int *__restrict__ fb, const int *__restrict__ off,
                       const float *__restrict__ fe, float rt, int st, int n, int nz, int nbin, int Wsn, int Wo, int va, float *__restrict__ sino)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, iz = blockIdx.y;
    if (j >= Wsn) return;
    for (int f = 0; f < n; f++) {
        const float4 p = par[(size_t)f * nz + iz];
        if (p.x == 0.0f) continue;
        const int b = fb[f];
        const float *qr = q + f * slot + (size_t)(int)p.y * Wo;
        /* va >= 2: Lanczos-va in v where the band holds all 2 va rows (queue stores the fraction + 2 where it does not: linear) */
        const int lz = va >= 2 && p.z < 2.0f;
        const float fz = p.z < 2.0f ? p.z : p.z - 2.0f;
        float lw[6];
        if (lz) lanczos_w(va, fz, lw);
        float a0, a1, v;
        if (!fe) {
            const int ok = lz ? sino_at_l(qr, Wo, off[b] + j, p.w, va, lw, &v) : (sino_at(qr, Wo, off[b] + j, p.w, &a0, &a1) ? (v = a0 + fz * (a1 - a0), 1) : 0);
            if (ok) sino[((size_t)iz * nbin + b) * Wsn + j] += p.x * v;
            continue;
        }
        const float e = __ldg(fe + f) + rt * (p.y + fz), fl = floorf(e), t = e - fl;
        for (int h = 0; h < 2; h++) {
            const float w = h ? t : 1.0f - t;
            if (w == 0.0f) continue;
            int bt = (b + ((int)fl + h) * st) % nbin;
            if (bt < 0) bt += nbin;
            const int ok = lz ? sino_at_l(qr, Wo, off[bt] + j, p.w, va, lw, &v) : (sino_at(qr, Wo, off[bt] + j, p.w, &a0, &a1) ? (v = a0 + fz * (a1 - a0), 1) : 0);
            if (ok) sino[((size_t)iz * nbin + bt) * Wsn + j] += w * p.x * v;
        }
    }
}

/* the angular filter of one slice's sinogram rows (nbin x Wsn, circular in b): row b's column j is detector column off[b] + j, so the
   neighbours' columns are offset by off[b] - off[b +- 1] */
__global__ void theta_k(const float *__restrict__ s, const int *__restrict__ off, int nbin, int Wsn, float a, int st, int part, float *__restrict__ o)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (j >= Wsn) return;
    if (st > 1 && b % st != part) { o[(size_t)b * Wsn + j] = 0.0f; return; }   /* the other half's bins stay empty */
    const int bm = (b - st + nbin) % nbin, bp = (b + st) % nbin;   /* this half's neighbours */
    const int jm = j + off[b] - off[bm], jp = j + off[b] - off[bp];
    const float c = s[(size_t)b * Wsn + j], m = jm >= 0 && jm < Wsn ? s[(size_t)bm * Wsn + jm] : c, p = jp >= 0 && jp < Wsn ? s[(size_t)bp * Wsn + jp] : c;
    o[(size_t)b * Wsn + j] = (1 + 2 * a) * c - a * (m + p);
}

/* the angular filter as an FIR of 2 K + 1 taps h[0..2K] (symmetric) across bins, columns aligned as in theta_k */
__global__ void thetaf_k(const float *__restrict__ s, const int *__restrict__ off, int nbin, int Wsn, const float *__restrict__ h, int K, float *__restrict__ o)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (j >= Wsn) return;
    const float c = s[(size_t)b * Wsn + j];
    float acc = 0;
    for (int k = -K; k <= K; k++) {
        int bb = b + k;
        bb = bb < 0 ? bb + nbin : bb >= nbin ? bb - nbin : bb;
        const int jj = j + off[b] - off[bb];
        acc += h[k + K] * (jj >= 0 && jj < Wsn ? s[(size_t)bb * Wsn + jj] : c);
    }
    o[(size_t)b * Wsn + j] = acc;
}

/* the Wiener filter across bins for an exposure that sweeps w bins (box blur B(nu) = sinc(w nu), nu in cycles per bin): from one slice's
   sinogram (host copy, nbin x Wsn), the angular power spectrum P(nu) averaged over columns; the noise N (white in nu): given (> 0), or
   the mean of P over nu in [0.45, 0.5] (valid when the box's frame of reference holds no signal there); signal S = (P - N) / B^2;
   W = B / (B^2 + N / S), fitted by least squares as a symmetric FIR of 2 K + 1 taps into h. Prints the estimate */
static void wiener_taps(const float *sino, int nbin, int Wsn, double w, double noise, int K, float *h)
{
    fft_plan *F = fft_plan_new(nbin);
    cf *x = (cf *)xmalloc(sizeof(cf) * nbin), *t = (cf *)xmalloc(sizeof(cf) * nbin);
    double *P = (double *)xcalloc((size_t)nbin / 2 + 1, sizeof(double));
    int nc = 0;
    for (int j = 0; j < Wsn; j += 4, nc++) {
        double m = 0;
        for (int b = 0; b < nbin; b++) m += sino[(size_t)b * Wsn + j];
        m /= nbin;
        for (int b = 0; b < nbin; b++) x[b] = (float)(sino[(size_t)b * Wsn + j] - m);
        fft_exec(F, x, t, 0);
        for (int i = 0; i <= nbin / 2; i++) P[i] += (double)crealf(x[i]) * crealf(x[i]) + (double)cimagf(x[i]) * cimagf(x[i]);
    }
    for (int i = 0; i <= nbin / 2; i++) P[i] /= nc;
    double N = noise;
    if (!(N > 0)) {
        double s = 0;
        int c = 0;
        for (int i = (int)(0.45 * nbin); i <= nbin / 2; i++) s += P[i], c++;
        N = s / c;
    }
    enum { G = 512 };
    double Wt[G + 1];
    for (int gi = 0; gi <= G; gi++) {
        const double nu = 0.5 * gi / G, a = M_PI * w * nu, B = a > 1e-9 ? sin(a) / a : 1;
        const int i = (int)lrint(nu * nbin);
        const double S = fmax(P[i] - N, 0.01 * N) / (B * B);
        Wt[gi] = B / (B * B + N / S);
    }
    double A[16][17] = {{0}};   /* normal equations for h_0 .. h_K (h_k = h_-k), K <= 15 */
    for (int gi = 0; gi <= G; gi++) {
        const double nu = 0.5 * gi / G;
        double c[16];
        for (int k = 0; k <= K; k++) c[k] = k ? 2 * cos(2 * M_PI * nu * k) : 1;
        for (int p = 0; p <= K; p++) {
            for (int q = 0; q <= K; q++) A[p][q] += c[p] * c[q];
            A[p][K + 1] += c[p] * Wt[gi];
        }
    }
    for (int p = 0; p <= K; p++) {   /* Gauss-Jordan */
        const double d = A[p][p];
        for (int q = p; q <= K + 1; q++) A[p][q] /= d;
        for (int r = 0; r <= K; r++)
            if (r != p) {
                const double f = A[r][p];
                for (int q = p; q <= K + 1; q++) A[r][q] -= f * A[p][q];
            }
    }
    for (int k = 0; k <= K; k++) h[K + k] = h[K - k] = (float)A[k][K + 1];
    printf("gpipe: theta Wiener: noise %.4g (%s), P(nu)/N at nu 0.1 / 0.25 / 0.4 / 0.5: %.1f / %.1f / %.1f / %.1f; gain at nu 0.25 / 0.4 / 0.5: %.3f / %.3f / %.3f "
           "(3-tap: %.3f / %.3f / %.3f); taps h0 %.4f h1 %.4f h2 %.4f h3 %.4f\n",
           N, noise > 0 ? "given" : "from nu 0.45-0.5", P[(int)(0.1 * nbin)] / N, P[(int)(0.25 * nbin)] / N, P[(int)(0.4 * nbin)] / N, P[nbin / 2] / N,
           Wt[G / 2], Wt[(int)(0.8 * G)], Wt[G], 1 + w * w / 12 * (1 - cos(M_PI)) * 0 + w * w / 12 * (1 - cos(2 * M_PI * 0.25)), 1 + w * w / 12 * (1 - cos(2 * M_PI * 0.4)),
           1 + w * w / 12 * 2, h[K], h[K + 1], h[K + 2], h[K + 3]);
    free(x), free(t), free(P), fft_plan_free(F);
}

/* device prep (prep_flat, the stripes, prep_norm, prep_stitch without shear or row offset), per call's frames */
typedef struct { const float *dark[ACQ_MAXPART], *f0[ACQ_MAXPART], *f1[ACQ_MAXPART], *stripe[ACQ_MAXPART]; float fa[2][ACQ_MAXPART], fb[2][ACQ_MAXPART]; } gp_flat;
__global__ void flat_k(float *__restrict__ raw, int np, int nin, int W, int a0, gp_flat t)
{
    const long n = (long)nin * W, idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y, i = blockIdx.z;
    if (idx >= n) return;
    const int r = (int)(idx / W), u = (int)(idx % W);
    const size_t o = (size_t)(a0 + r) * W + u;
    const float a = t.fa[i][p], b = t.fb[i][p], fl = a * t.f0[p][o] + b * (t.f1[p] ? t.f1[p][o] : t.f0[p][o]);
    float *x = raw + ((size_t)(i * np + p) * nin) * W + idx;
    float v = fl > 1 ? (*x - t.dark[p][o]) / fl : 1.0f;
    if (t.stripe[p]) v *= t.stripe[p][u];
    *x = v;
}
/* block per (row, frame): the leftmost part's air columns to 1, each next part to the one left of it over their overlap (prep_norm) */
typedef struct { int order[ACQ_MAXPART], sh[ACQ_MAXPART]; } gp_norm;
__device__ double blocksum(double v, double *sh)
{
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const double r = sh[0];
    __syncthreads();
    return r;
}
__global__ void norm_k(float *__restrict__ raw, int np, int nin, int W, int air0, int air1, gp_norm o)
{
    __shared__ double sh[256];
    const int r = blockIdx.x, i = blockIdx.y, t = threadIdx.x;
    float *x = raw + ((size_t)(i * np + o.order[0]) * nin + r) * W;
    double s = 0;
    for (int u = air0 + t; u < air1; u += blockDim.x) s += x[u];
    s = blocksum(s, sh);
    const float k = (float)(s / (air1 - air0));
    if (k > 0.2f)
        for (int u = t; u < W; u += blockDim.x) x[u] /= k;
    __syncthreads();
    for (int j = 1; j < np; j++) {
        const float *xa = raw + ((size_t)(i * np + o.order[j - 1]) * nin + r) * W;
        float *xb = raw + ((size_t)(i * np + o.order[j]) * nin + r) * W;
        const int sft = o.sh[j], u0 = sft + 20, u1 = W - 20;
        double sa = 0, sb = 0;
        for (int u = u0 + t; u < u1; u += blockDim.x) sa += xa[u], sb += xb[u - sft];
        sa = blocksum(sa, sh), sb = blocksum(sb, sh);
        if (sa > 0 && sb > 0) {
            const float kk = (float)(sb / sa);
            for (int u = t; u < W; u += blockDim.x) xb[u] /= kk;
        }
        __syncthreads();
    }
}
/* stitched rows: per column U, sum over parts of weight x (the part's sample at column si + sf: exact, or Keys cubic with linear
   extrapolation beyond its ends, as prep_stitch's cubic); sf < 0: the exact sample at si; weights 0 everywhere: 1 (air) */
__device__ __forceinline__ float cubic_ex(const float *r, int n, int i, float t)
{
    float p[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int j = i - 1 + k;
        p[k] = j < 0 ? r[0] + j * (r[1] - r[0]) : j >= n ? r[n - 1] + (j - n + 1) * (r[n - 1] - r[n - 2]) : r[j];
    }
    return p[1] + 0.5f * t * (p[2] - p[0] + t * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])));
}
__global__ void stitch_k(const float *__restrict__ raw, int np, int nin, int W, int Ws, const float *__restrict__ sw, const int *__restrict__ si,
                         float *__restrict__ out, size_t ostride)
{
    const long n = (long)nin * Ws, idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (idx >= n) return;
    const int r = (int)(idx / Ws), U = (int)(idx % Ws);
    float v = 0, wsum = 0;
    for (int p = 0; p < np; p++) {
        const float w = sw[(size_t)(2 * p) * Ws + U];
        if (!(w > 0)) continue;
        const float f = sw[(size_t)(2 * p + 1) * Ws + U];
        const int c = si[(size_t)p * Ws + U];
        const float *row = raw + ((size_t)(i * np + p) * nin + r) * W;
        v += w * (f < 0 ? row[c] : cubic_ex(row, W, c, f)), wsum += w;
    }
    out[(size_t)i * ostride + idx] = wsum > 0 ? v : 1.0f;
}

/* stitch_k with each part's distortion map undone (prep.h warp; prep.c stitch_warp): bicubic, clamped to the part and the band */
__device__ __forceinline__ void keys4(float t, float *k)
{
    k[0] = 0.5f * t * (t * (2 - t) - 1), k[1] = 1 + 0.5f * t * t * (3 * t - 5), k[2] = 0.5f * t * (t * (4 - 3 * t) + 1), k[3] = 0.5f * t * t * (t - 1);
}
typedef struct { float d[2][ACQ_MAXPART], v[2][ACQ_MAXPART]; } gp_move;   /* per frame and part: prep_move */
__global__ void stitch_warp_k(const float *__restrict__ raw, int np, int nin, int W, int H, int a0, int Ws, const float *__restrict__ sw, const int *__restrict__ si,
                              const float *__restrict__ co, gp_move mv, float *__restrict__ out, size_t ostride)
{
    const long n = (long)nin * Ws, idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (idx >= n) return;
    const int r = (int)(idx / Ws), U = (int)(idx % Ws);
    const float hw = 0.5f * W, b = ((float)(a0 + r) - 0.5f * (H - 1)) / hw;
    float s = 0, wsum = 0;
    for (int p = 0; p < np; p++) {
        const float w = sw[(size_t)(2 * p) * Ws + U];
        if (!(w > 0)) continue;
        const float f = sw[(size_t)(2 * p + 1) * Ws + U];
        const int c = si[(size_t)p * Ws + U];
        const float x0 = f < 0 ? 0.0f : f, a = ((float)c + x0 - 0.5f * (W - 1)) / hw;
        const float *k = co + 20 * p, *l = k + 10;
        const float du = k[0] + a * (k[1] + a * (k[3] + a * k[6] + b * k[7]) + b * (k[4] + b * k[8])) + b * (k[2] + b * (k[5] + b * k[9]));
        const float dv = l[0] + a * (l[1] + a * (l[3] + a * l[6] + b * l[7]) + b * (l[4] + b * l[8])) + b * (l[2] + b * (l[5] + b * l[9]));
        /* whole and fractional parts apart: c + x0 + du loses nothing at column 2500 */
        float gu = x0 + du + mv.d[i][p], gv = dv + mv.v[i][p];
        int iu = c + (int)floorf(gu), iv = r + (int)floorf(gv);
        gu -= floorf(gu), gv -= floorf(gv);
        if (iu < 0) iu = 0, gu = 0;
        if (iu >= W - 1) iu = W - 1, gu = 0;
        if (iv < 0) iv = 0, gv = 0;
        if (iv >= nin - 1) iv = nin - 1, gv = 0;
        float ku[4], kv[4], y = 0;
        keys4(gu, ku), keys4(gv, kv);
        const float *img = raw + (size_t)(i * np + p) * nin * W;
        for (int j = 0; j < 4; j++) {
            const int jj = min(max(iv - 1 + j, 0), nin - 1);
            const float *q = img + (size_t)jj * W;
            float z = 0;
            for (int m = 0; m < 4; m++) z += ku[m] * q[min(max(iu - 1 + m, 0), W - 1)];
            y += kv[j] * z;
        }
        s += w * y, wsum += w;
    }
    out[(size_t)i * ostride + idx] = wsum > 0 ? s : 1.0f;
}

static gfft *plan_y(gpipe *g, int ny)
{
    for (int i = 0; i < g->nplan; i++)
        if (g->nyp[i] == ny) return g->pyp[i];
    if (g->nplan == GP_PLANS) gfft_free(g->pyp[0]), memmove(g->pyp, g->pyp + 1, sizeof(gfft *) * (GP_PLANS - 1)), memmove(g->nyp, g->nyp + 1, sizeof(int) * (GP_PLANS - 1)), g->nplan--;
    g->nyp[g->nplan] = ny, g->pyp[g->nplan] = gfft_new(ny);
    return g->pyp[g->nplan++];
}

gpipe *gpipe_new(const prep *P, const fbp_geo *G, const fbp_roi *R, const float *S, int maxin, int cap, int mode)
{
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || !nd) return fprintf(stderr, "gpipe: no CUDA device\n"), nullptr;
    gpipe *g = (gpipe *)xcalloc(1, sizeof *g);
    g->G = G, g->R = R, g->S = S, g->Ws = P->Wst, g->pm = P->pm, g->ur = P->ur, g->alpha = (float)P->alpha, g->ucoef = (float)P->ucoef;
    g->maxin = maxin, g->cap = cap;
    pthread_mutex_init(&g->mu, nullptr);
    for (int r = 0; r < GP_RING; r++)
        for (int i = 0; i < 6; i++) cudaEventCreate(&g->ev[r][i]);
    for (int i = 0; i < 2; i++) cudaEventCreate(&g->evfree[i]), cudaEventCreate(&g->evh[i]);
    cudaStreamCreateWithFlags(&g->sup, cudaStreamNonBlocking);
    if (mode == 5) cudaStreamCreateWithFlags(&g->cs, cudaStreamNonBlocking);
    g->nx = fft_good(g->Ws + 2 * g->pm);
    const int nymax = fft_good(maxin + 2 * g->pm), N = G->nfft;
    g->px = gfft_new(g->nx), g->pf = gfft_new(N);
    g->slot = (size_t)maxin * G->Wo;
    const size_t nxy = (size_t)nymax * g->nx, nw = (size_t)maxin * g->Ws, vox = mode == 5 ? 1 : (size_t)R->nz * R->ny * R->nx;
    int bad = !g->px || !g->pf || (G->W != g->Ws && fprintf(stderr, "gpipe: filter width %d is not the stitched width %d\n", G->W, g->Ws));
    bad = bad || ck(gpu_malloc((void **)&g->inb[0], sizeof(float) * 2 * nw), "input") || ck(gpu_malloc((void **)&g->inb[1], sizeof(float) * 2 * nw), "input") || ck(gpu_malloc((void **)&g->d_x, sizeof(float2) * nxy), "Paganin") ||
          ck(gpu_malloc((void **)&g->d_w, sizeof(float2) * (nxy > (size_t)maxin * N ? nxy : (size_t)maxin * N)), "FFT scratch") ||
          ck(gpu_malloc((void **)&g->d_p, sizeof(float2) * nw), "phase") || ck(gpu_malloc((void **)&g->d_t, sizeof(float2) * nw), "unsharp") ||
          ck(gpu_malloc((void **)&g->d_ph, sizeof(float2) * nw), "-log rows") || ck(gpu_malloc((void **)&g->d_z, sizeof(float2) * (size_t)maxin * N), "filter") ||
          ck(gpu_malloc((void **)&g->d_q, sizeof(float) * g->slot * cap), "filtered bands") ||
          ck(gpu_malloc((void **)&g->d_par, sizeof(float4) * (size_t)cap * R->nz), "slice weights") ||
          ck(gpu_malloc((void **)&g->d_ang, sizeof(float) * 4 * cap), "angles") || ck(gpu_malloc((void **)&g->d_vol, sizeof(float) * vox), "box") ||
          ck(cudaMemset(g->d_vol, 0, sizeof(float) * vox), "zero box") || ck(gpu_malloc((void **)&g->d_ukern, sizeof(float) * (2 * g->ur + 1)), "kernel") ||
          ck(gpu_malloc((void **)&g->d_wh, sizeof(float) * G->W), "weights") || ck(gpu_malloc((void **)&g->d_hf, sizeof(float) * N), "ramp");
    if (bad) return gpipe_free(g), nullptr;
    if (g->ur) cudaMemcpy(g->d_ukern, P->ukern, sizeof(float) * (2 * g->ur + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(g->d_wh, G->wh, sizeof(float) * G->W, cudaMemcpyHostToDevice);
    cudaMemcpy(g->d_hf, G->hf, sizeof(float) * N, cudaMemcpyHostToDevice);
    g->d_in = g->inb[0], g->d_rin = g->inb[1];
    bad = bad || host_take((void **)&g->h_par, sizeof(float4) * 2 * (size_t)cap * R->nz, "pinned weights") ||
          host_take((void **)&g->h_ang, sizeof(float) * 2 * 4 * cap, "pinned angles");
    if (G->rowtime != 0) {
        bad = bad || host_take((void **)&g->h_fe, sizeof(float) * 2 * cap, "pinned row times");
        bad = bad || ck(gpu_malloc((void **)&g->d_fe, sizeof(float) * cap), "row times");
    }
    g->mode = mode;
    if (mode == 5) {
        for (int r = 0; r < GP_RING && !bad; r++) bad = host_take((void **)&g->h_stage[r], sizeof(float) * 2 * g->slot, "pinned filtered rows");
        if (cap < 2 * GP_RING) fprintf(stderr, "gpipe: mode 5 needs a batch of at least %d\n", 2 * GP_RING), bad = 1;
        if (bad) return gpipe_free(g), nullptr;
    } else if (mode) {
        /* each bin's row: the columns the box can reach at that angle (its diagonal around the centre's column), or all */
        const int nbin = G->nbin;
        g->Wsn = (int)ceil(R->dx * hypot(R->nx, R->ny)) + 6;
        if (g->Wsn > G->Wo) g->Wsn = G->Wo;
        if (mode == 3) g->Wsn = G->W;   /* raw sinograms: the stitched detector's columns, U = j + uoff */
        int *off = (int *)xmalloc(sizeof(int) * nbin);
        double *th = (double *)xmalloc(sizeof(double) * nbin), *u0 = (double *)xmalloc(sizeof(double) * nbin);
        const double xc = R->x0 + 0.5 * (R->nx - 1) * R->dx, yc = R->y0 + 0.5 * (R->ny - 1) * R->dx;
        for (int b = 0; b < nbin; b++) {
            th[b] = G->ph + b * 2 * M_PI / nbin;
            const double uc = G->c + G->uoff + xc * cos(th[b]) + yc * sin(th[b]);
            off[b] = mode == 3 ? G->uoff : g->Wsn == G->Wo ? 0 : (int)floor(uc) - g->Wsn / 2;
            u0[b] = G->c + G->uoff - off[b];
        }
        const size_t ns = (size_t)R->nz * nbin * g->Wsn;
        /* (tile 64 when its window fits hbp's longest, 384 samples; else 32: a coarse grid's window is longer) */
        const double hbos = G->hbp_os > 0 ? G->hbp_os : 2;
        const int hbtile = getenv("RECON_HBP_T") ? atoi(getenv("RECON_HBP_T")) : ceil(64 * R->dx * sqrt(2.0) * hbos) + 4 <= 384 ? 64 : 32;
        const hbp_geo hg = {.P = nbin, .Wo = g->Wsn, .u0 = 0, .x0 = (float)R->x0, .y0 = (float)R->y0, .dx = (float)R->dx, .nx = R->nx, .ny = R->ny, .interp = G->interp};
        /* tile 64 (RECON_HBP_T=32: the more accurate tile), error 0.2 px, windows sampled twice per column. Tile 32 on the disc phantom
           (P 13000) gave the direct sum's error in flat regions and +4 % on rims at 6.7x its speed (2026-12-02); tile 64 is 14 % faster
           again at u8 rms error 0.94 against the direct sum instead of 0.89 (speed first; the quality pass revisits it) */
        bad = ck(gpu_malloc((void **)&g->d_sino, sizeof(float) * ns), "sinograms") || ck(cudaMemset(g->d_sino, 0, sizeof(float) * ns), "zero sinograms") ||
              ck(gpu_malloc((void **)&g->d_off, sizeof(int) * nbin), "offsets") ||
              ck(gpu_malloc((void **)&g->d_tmp, sizeof(float) * (size_t)nbin * g->Wsn), "angular filter") || ck(gpu_malloc((void **)&g->d_fb, sizeof(int) * cap), "bins") ||
              (mode != 3 && !(g->hb = hbp_new(&hg, th, u0, hbtile, G->hbp_err > 0 ? G->hbp_err : 0.2, hbos)));
        if (mode == 3 && !bad) {   /* unit weights in place of the half-acquisition ones: rows go to the sinograms unfiltered */
            float *one = (float *)xmalloc(sizeof(float) * G->W);
            for (int u = 0; u < G->W; u++) one[u] = 1;
            cudaMemcpy(g->d_wh, one, sizeof(float) * G->W, cudaMemcpyHostToDevice);
            free(one);
        }
        if (!bad) cudaMemcpy(g->d_off, off, sizeof(int) * nbin, cudaMemcpyHostToDevice);
        if (!bad && host_take((void **)&g->h_fb, sizeof(int) * 2 * cap, "pinned bins")) bad = 1;
        if (!bad) printf("gpipe: %d slices of %d x %d sinogram rows (%.2f GB), %s backprojection%s\n", R->nz, nbin, g->Wsn, ns * 4e-9,
                         mode == 2 ? "two-level" : "direct", mode == 2 ? "" : " from the sinograms");
        if (mode == 2 && !bad) printf("gpipe: two-level: tiles %d, groups of %d angles%s\n", hbtile, hbp_groups(g->hb), getenv("RECON_HBP_ONE") ? "" : ", slices in pairs");
        if (mode == 3 && !bad) printf("gpipe: raw (unfiltered) sinograms over the stitched detector for iterative reconstruction\n");
        free(off), free(th), free(u0);
        if (bad) return gpipe_free(g), nullptr;
    }
    return g;
}

/* phase retrieval, unsharp mask and -log of the held input: rows [r0, r1) into d_ph (complex: frame a real, b imaginary) */
/* RECON_PHASE_TIMING=1: each step of phase() timed with events on its stream, summed, printed at exit (diagnosis: it serialises);
   also the host's wall time of each phase() (the stream synchronised before it, its last event waited for after): device time near
   the wall time puts a slow phase in the kernels, a wall time well above it in submission or synchronisation (the driver) */
static double pt_ms[8], pt_wall, pt_n;
static double pt_t0;
static double pt_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static int pt_on = -1;
static cudaEvent_t pt_ev[9];
static void pt_print(void)
{
    static const char *nm[8] = {"pad", "fft rows", "fft columns", "paganin", "ifft columns", "ifft rows", "crop", "vlog"};
    double s = 0;
    for (int i = 0; i < 8; i++) s += pt_ms[i];
    fprintf(stderr, "phase timing:");
    for (int i = 0; i < 8; i++) fprintf(stderr, " %s %.0f ms (%.0f %%)%s", nm[i], pt_ms[i], 100 * pt_ms[i] / (s > 0 ? s : 1), i < 7 ? "," : "\n");
    fprintf(stderr, "phase timing: %.0f calls, device %.0f ms, host wall %.0f ms (%.2fx)\n", pt_n, s, pt_wall, pt_wall / (s > 0 ? s : 1));
}
static void pt_mark(int i, void *cs)
{
    if (pt_on < 0) {
        pt_on = getenv("RECON_PHASE_TIMING") != nullptr;
        if (pt_on) {
            for (int k = 0; k < 9; k++) cudaEventCreate(&pt_ev[k]);
            atexit(pt_print);
        }
    }
    if (pt_on && i == 0) cudaStreamSynchronize((cudaStream_t)cs), pt_t0 = pt_now();
    if (pt_on) cudaEventRecord(pt_ev[i], (cudaStream_t)cs);
}
static void pt_sum(int n, void *cs)
{
    if (!pt_on) return;
    cudaEventSynchronize(pt_ev[n]);
    pt_wall += pt_now() - pt_t0, pt_n += 1;
    for (int i = 0; i < n; i++) {
        float ms;
        cudaEventElapsedTime(&ms, pt_ev[i], pt_ev[i + 1]);
        pt_ms[i] += ms;
    }
    (void)cs;
}
static void phase(gpipe *g, int twob, int a0, int a1, int r0, int r1)
{
    const int Ws = g->Ws, nin = a1 - a0, nr = r1 - r0;
    const float *da = g->d_in, *db = twob ? g->d_in + (size_t)g->maxin * Ws : nullptr;
    if (g->alpha > 0) {
        const int ny = fft_good(nin + 2 * g->pm), nx = g->nx, ty = (ny - nin) / 2, tx = (nx - Ws) / 2;
        gfft *py = plan_y(g, ny);
        pt_mark(0, g->cs);
        pad_k<<<nb((long)ny * nx), 256, 0, g->cs>>>(da, db, nin, Ws, ny, nx, ty, tx, g->d_x);
        pt_mark(1, g->cs);
        gfft_exec_s(g->px, g->d_x, g->d_w, ny, 1, nx, 0, g->cs);
        pt_mark(2, g->cs);
        gfft_exec_s(py, g->d_x, g->d_w, nx, nx, 1, 0, g->cs);
        pt_mark(3, g->cs);
        paganin_k<<<nb((long)ny * nx), 256, 0, g->cs>>>(g->d_x, ny, nx, g->alpha, g->G->gpm, (float)(2 * M_PI * M_PI * g->G->mtfs * g->G->mtfs), (float)g->G->mtfn);
        pt_mark(4, g->cs);
        gfft_exec_s(py, g->d_x, g->d_w, nx, nx, 1, 1, g->cs);
        pt_mark(5, g->cs);
        gfft_exec_s(g->px, g->d_x, g->d_w, ny, 1, nx, 1, g->cs);
        pt_mark(6, g->cs);
        crop_k<<<nb((long)nin * Ws), 256, 0, g->cs>>>(g->d_x, nin, Ws, nx, ty, tx, g->d_p);
        pt_mark(7, g->cs);
    } else
        pack_k<<<nb((long)nin * Ws), 256, 0, g->cs>>>(da, db, (long)nin * Ws, g->d_p);
    if (g->ur > 0) hpass_k<<<nb((long)nin * Ws), 256, 0, g->cs>>>(g->d_p, nin, Ws, g->d_ukern, g->ur, g->d_t);
    vlog_k<<<nb((long)nr * Ws), 256, 0, g->cs>>>(g->d_p, g->d_t, nin, Ws, a0, r0, nr, g->d_ukern, g->ur, g->ucoef, g->d_ph);
    if (g->alpha > 0) pt_mark(8, g->cs), pt_sum(8, g->cs);
    if (pt_on > 0 && g->alpha > 0) {   /* (the sizes, once) */
        static int said;
        if (!said++) fprintf(stderr, "phase timing: %d rows (%d input) x %d columns padded, frames %s\n", fft_good(nin + 2 * g->pm), nin, g->nx, twob ? "in pairs" : "single");
    }
}

/* the detector's in-plane rotation undone: output (row a0 + r, column u) samples the input band at (u + rot (v - vc), v - rot (u - uc)),
   bilinear, clamped to the band */
__global__ void unrot_k(const float *__restrict__ in, int nin, int Ws, int a0, float rot, float uc, float vc, float *__restrict__ out)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)nin * Ws) return;
    const int r = (int)(t / Ws), u = (int)(t % Ws);
    const float v = (float)(a0 + r), su = u + rot * (v - vc), sv = v - rot * (u - uc) - a0;
    const float cu = fminf(fmaxf(su, 0.0f), (float)(Ws - 1)), cv = fminf(fmaxf(sv, 0.0f), (float)(nin - 1));
    const int iu = min((int)cu, Ws - 2), iv = min((int)cv, nin - 2);
    const float fu = cu - iu, fv = cv - iv;
    const float *p = in + (size_t)iv * Ws + iu;
    const float top = p[0] + fu * (p[1] - p[0]), bot = p[Ws] + fu * (p[Ws + 1] - p[Ws]);
    out[t] = top + fv * (bot - top);
}

static int upload(gpipe *g, const float *a, const float *b, int nin)
{
    const size_t n = (size_t)nin * g->Ws;
    return ck(cudaStreamSynchronize(g->cs), "upload") || ck(cudaMemcpy(g->d_in, a, sizeof(float) * n, cudaMemcpyHostToDevice), "upload") ||
           (b && ck(cudaMemcpy(g->d_in + (size_t)g->maxin * g->Ws, b, sizeof(float) * n, cudaMemcpyHostToDevice), "upload"));
}

static void flush(gpipe *g)
{
    if (!g->n) return;
    const fbp_roi *R = g->R;
    const dim3 blk = {32, 8, 1}, grd = {(unsigned)((R->nx + 31) / 32), (unsigned)((R->ny + 7) / 8), (unsigned)R->nz};
    /* floor of this batch, from its (frame, slice) pairs: per sinogram column a row's read-modify-write (8 B) and its two filtered rows'
       reads (8 B); direct: 8 FLOP per voxel update */
    if (g->mode) g->fbytes[3] += 16.0 * g->qpairs * g->Wsn;
    else g->fflops[3] += 8.0 * g->qpairs * R->ny * R->nx;
    g->qpairs = 0;
    const int hs = g->hset, cap = g->cap;
    cudaMemcpyAsync(g->d_par, g->h_par + (size_t)hs * cap * R->nz, sizeof(float4) * g->n * R->nz, cudaMemcpyHostToDevice, g->cs);
    if (g->d_fe) cudaMemcpyAsync(g->d_fe, g->h_fe + (size_t)hs * cap, sizeof(float) * g->n, cudaMemcpyHostToDevice, g->cs);
    if (g->mode) {
        cudaMemcpyAsync(g->d_fb, g->h_fb + (size_t)hs * cap, sizeof(int) * g->n, cudaMemcpyHostToDevice, g->cs);
        const dim3 g3 = {(unsigned)((g->Wsn + 255) / 256), (unsigned)R->nz, 1};
        const int st = g->G->split > 1 ? g->G->split : 1;
        sino_k<<<g3, 256, 0, g->cs>>>(g->d_q, g->slot, g->d_par, g->d_fb, g->d_off, g->d_fe, (float)(g->G->rowtime / st), st, g->n, R->nz, g->G->nbin, g->Wsn, g->G->Wo, g->G->vtap, g->d_sino);
    } else {
        cudaMemcpyAsync(g->d_ang, g->h_ang + (size_t)hs * 4 * cap, sizeof(float) * 4 * g->n, cudaMemcpyHostToDevice, g->cs);
        bpq_k<<<grd, blk, 0, g->cs>>>(g->d_q, g->slot, g->d_par, g->d_ang, g->d_fe, (float)(g->G->rowtime * 2 * M_PI / g->G->nbin), g->n, R->nz, R->ny, R->nx, g->G->Wo, g->d_vol);
    }
    g->n = 0;
    /* the other host set is next: wait for its last copy (two batches back) before writing it */
    cudaEventRecord(g->evh[hs], g->cs);
    g->hused[hs] = 1, g->hset ^= 1;
    if (g->hused[g->hset]) cudaEventSynchronize(g->evh[g->hset]);
}

/* --tilt applied in the ramp filter (hft_k: a phase ramp per row) instead of by linear interpolation along the filtered rows (sino_at):
   that interpolation low-passed the rows (PHerc0306B, tilt 7e-4: noise -11 %, edge width +0.04 px). RECON_TILT_LIN=1: the old way */
static int tilt_f(const fbp_geo *G)
{
    static int lin = -1;
    if (lin < 0) lin = getenv("RECON_TILT_LIN") != nullptr;
    return G->tilt != 0 && !lin;
}
/* queue frame k, whose filtered rows [r0, r0 + nr) are in slot f */
static void queue(gpipe *g, int f, int k, int r0, int nr)
{
    const fbp_geo *G = g->G;
    const fbp_roi *R = g->R;
    const int cap = g->cap;
    float4 *hp = g->h_par + ((size_t)g->hset * cap + f) * R->nz;
    float *ha = g->h_ang + (size_t)g->hset * 4 * cap;
    for (int iz = 0; iz < R->nz; iz++) {
        float wgt, fv;
        int iv;
        hp[iz] = make_float4(0, 0, 0, 0);
        if (fbp_slice_w(G, R, g->S, k, iz, &wgt, &iv, &fv) && iv - r0 >= 0 && iv - r0 + 1 < nr) {   /* w: the axis shift at this row */
            const int a = G->vtap, lz = a < 2 || (iv - r0 - (a - 1) >= 0 && iv - r0 + a < nr);   /* Lanczos taps all in the band */
            hp[iz] = make_float4(wgt, (float)(iv - r0), lz ? fv : fv + 2.0f, tilt_f(G) && g->mode != 3 ? 0.0f : (float)(G->tilt * (iv + fv - 0.5 * (G->H - 1)))), g->qpairs++;
        }
    }
    if (g->h_fb) g->h_fb[(size_t)g->hset * cap + f] = G->bin[k];
    const double th = G->th[k], cs = cos(th), sn = sin(th), u0 = G->c + G->uoff;
    ha[4 * f] = (float)(u0 + R->x0 * cs + R->y0 * sn), ha[4 * f + 1] = (float)(R->dx * cs), ha[4 * f + 2] = (float)(R->dx * sn);
    ha[4 * f + 3] = (float)(-R->x0 * sn + R->y0 * cs);
    if (g->h_fe) {   /* the rolling shutter at row r0: in bins of the split's grid (sinogram modes) or radians (direct) */
        const double e = G->rowtime * (r0 - 0.5 * (G->H - 1));
        g->h_fe[(size_t)g->hset * cap + f] = (float)(g->mode ? e / (G->split > 1 ? G->split : 1) : e * 2 * M_PI / G->nbin);
    }
}

/* the stage times of the call in ring slot s, and the device's idle gap before the next call's compute (next: it exists) */
static void harvest(gpipe *g, int s, int next)
{
    float e;
    cudaEventSynchronize(g->ev[s][3]);
    if (g->sink && g->pend_n[s]) {
        for (int i = 0; i < g->pend_n[s]; i++) g->sink(g->sinku, g->pend_k[s][i], g->pend_r0[s], g->pend_nr[s], g->h_stage[s] + (size_t)i * g->pend_nr[s] * g->G->Wo);
        g->pend_n[s] = 0;
    }
    if (cudaEventElapsedTime(&e, g->ev[s][4], g->ev[s][5]) == cudaSuccess) g->ms[0] += e;
    for (int i = 0; i < 3; i++)
        if (cudaEventElapsedTime(&e, g->ev[s][i], g->ev[s][i + 1]) == cudaSuccess) g->ms[i + 1] += e;
    const int t = (s + 1) % GP_RING;
    if (next && cudaEventSynchronize(g->ev[t][0]) == cudaSuccess && cudaEventElapsedTime(&e, g->ev[s][3], g->ev[t][0]) == cudaSuccess && e > 0) {
        g->idle += e * 1e-3, g->gaps += e > 5, g->idle_max = e * 1e-3 > g->idle_max ? e * 1e-3 : g->idle_max;
    }
}

static int frames(gpipe *g, const float *a, const float *b, const double *wa, const double *wb, int a0, int a1, int r0, int r1, int ka, int kb);
int gpipe_frames(gpipe *g, const float *a, const float *b, int a0, int a1, int r0, int r1, int ka, int kb)
{
    return frames(g, a, b, nullptr, nullptr, a0, a1, r0, r1, ka, kb);
}
int gpipe_parts(gpipe *g, const float *a, const float *b, const double *wa, const double *wb, int a0, int a1, int r0, int r1, int ka, int kb)
{
    if (!g->gprep || !wa) return fprintf(stderr, "gpipe: no device prep\n"), -1;
    return frames(g, a, b, wa, wb, a0, a1, r0, r1, ka, kb);
}
/* wa != nullptr: a and b are raw parts (np x nin x W each) and wa / wb their flat-field weights per part (gpipe_parts) */
static int frames(gpipe *g, const float *a, const float *b, const double *wa, const double *wb, int a0, int a1, int r0, int r1, int ka, int kb)
{
    const int nin = a1 - a0, nr = r1 - r0;
    if (nin > g->maxin || nr < 1 || r0 < a0 || r1 > a1) return fprintf(stderr, "gpipe: rows [%d, %d) of [%d, %d) exceed %d\n", r0, r1, a0, a1, g->maxin), -1;
    pthread_mutex_lock(&g->mu);
    const double t0 = now_s();
    const fbp_geo *G = g->G;
    const int two = b && kb >= 0, s = (int)(g->ncall % GP_RING), rot = G->rot != 0 && nin > 1;
    int k = (int)(g->ncall & 1);
    if (g->ncall >= GP_RING) harvest(g, s, 1), g->nharv++;
    if (rot) cudaStreamSynchronize(g->cs), k = 0;   /* the rotation resamples into the other buffer: no overlap */
    float *din = g->inb[k];
    const int raw = wa != nullptr, np = g->P ? g->P->np : 1, Wp = g->P ? g->P->W : 0;
    const size_t n = raw ? (size_t)np * nin * Wp : (size_t)nin * g->Ws;
    float *dup = raw ? g->rawb[k] : din;
    if (g->freed[k]) cudaStreamWaitEvent(g->sup, g->evfree[k], 0);   /* the compute that read this buffer last */
    cudaEventRecord(g->ev[s][4], g->sup);
    int bad = ck(cudaMemcpyAsync(dup, a, sizeof(float) * n, cudaMemcpyHostToDevice, g->sup), "upload") ||
              (two && ck(cudaMemcpyAsync(dup + (raw ? n : (size_t)g->maxin * g->Ws), b, sizeof(float) * n, cudaMemcpyHostToDevice, g->sup), "upload"));
    cudaEventRecord(g->ev[s][5], g->sup);
    cudaStreamWaitEvent(g->cs, g->ev[s][5], 0);
    cudaEventRecord(g->ev[s][0], g->cs);
    if (!bad && raw) {   /* flat field (+ stripes), beam normalisation, stitching: into din as gpipe_frames' rows */
        const prep *P = g->P;
        gp_flat t;
        memset(&t, 0, sizeof t);
        for (int p = 0; p < np; p++) {
            t.dark[p] = g->d_dark[p], t.f0[p] = g->d_f0[p], t.f1[p] = g->d_f1[p], t.stripe[p] = g->d_stripe[p];
            t.fa[0][p] = (float)(1 - wa[p]), t.fb[0][p] = (float)wa[p];   /* (prep_flat's float weights) */
            t.fa[1][p] = two ? (float)(1 - wb[p]) : 0, t.fb[1][p] = two ? (float)wb[p] : 0;
        }
        const int nfr = two ? 2 : 1;
        flat_k<<<dim3(nb((long)nin * Wp), np, nfr), 256, 0, g->cs>>>(dup, np, nin, Wp, a0, t);
        if (g->norm) {
            gp_norm o;
            for (int p = 0; p < np; p++) o.order[p] = g->order[p], o.sh[p] = p ? (int)lrint(P->off[g->order[p]] - P->off[g->order[p - 1]]) : 0;
            norm_k<<<dim3(nin, nfr), 256, 0, g->cs>>>(dup, np, nin, Wp, g->air0, g->air1, o);
        }
        gp_move mv;
        memset(&mv, 0, sizeof mv);
        for (int p = 0; p < np; p++) mv.d[0][p] = (float)wa[ACQ_MAXPART + p], mv.d[1][p] = two ? (float)wb[ACQ_MAXPART + p] : 0,
                                         mv.v[0][p] = (float)wa[2 * ACQ_MAXPART + p], mv.v[1][p] = two ? (float)wb[2 * ACQ_MAXPART + p] : 0;
        if (P->warp) stitch_warp_k<<<dim3(nb((long)nin * g->Ws), nfr), 256, 0, g->cs>>>(dup, np, nin, Wp, P->H, a0, g->Ws, g->d_sw, g->d_si, g->d_warp, mv, din, (size_t)g->maxin * g->Ws);
        else stitch_k<<<dim3(nb((long)nin * g->Ws), nfr), 256, 0, g->cs>>>(dup, np, nin, Wp, g->Ws, g->d_sw, g->d_si, din, (size_t)g->maxin * g->Ws);
        g->fbytes[0] += 4.0 * (two ? 2 : 1) * nin * ((double)np * Wp - g->Ws);   /* (the upload's floor: the parts' bytes) */
    }
    if (!bad) {
        const int N = G->nfft;
        g->d_in = din, g->d_rin = g->inb[1 - k];
        if (rot) {   /* both frames, then the input buffers swap */
            for (int i = 0; i < (two ? 2 : 1); i++)
                unrot_k<<<nb((long)nin * g->Ws), 256, 0, g->cs>>>(g->d_in + (size_t)i * g->maxin * g->Ws, nin, g->Ws, a0, (float)G->rot, (float)G->c,
                                                     0.5f * (G->H - 1), g->d_rin + (size_t)i * g->maxin * g->Ws);
            float *t = g->d_in;
            g->d_in = g->d_rin, g->d_rin = t;
        }
        phase(g, two, a0, a1, r0, r1);
        cudaEventRecord(g->ev[s][1], g->cs);
        zpad_k<<<nb((long)nr * N), 256, 0, g->cs>>>(g->d_ph, nr, G->W, g->d_wh, G->uoff, N, g->d_z);
        if (g->mode != 3) {   /* mode 3 keeps the -log rows unfiltered */
            gfft_exec_s(g->pf, g->d_z, g->d_w, nr, 1, N, 0, g->cs);
            if (tilt_f(G)) hft_k<<<nb((long)nr * N), 256, 0, g->cs>>>(g->d_z, nr, N, g->d_hf, (float)G->tilt, r0, 0.5f * (G->H - 1));
            else hf_k<<<nb((long)nr * N), 256, 0, g->cs>>>(g->d_z, nr, N, g->d_hf);
            gfft_exec_s(g->pf, g->d_z, g->d_w, nr, 1, N, 1, g->cs);
        }
        cudaEventRecord(g->ev[s][2], g->cs);
        if (g->mode == 5) {   /* the filtered rows down to the host (ring slot s's stage), handed to the sink at its harvest */
            const int fa = 2 * s, fb = two ? 2 * s + 1 : -1;
            const size_t rb = sizeof(float) * (size_t)nr * G->Wo;
            split_k<<<nb((long)nr * G->Wo), 256, 0, g->cs>>>(g->d_z, nr, N, G->Wo, g->d_q + (size_t)fa * g->slot, fb >= 0 ? g->d_q + (size_t)fb * g->slot : nullptr);
            static int nod2h = -1;   /* RECON_QWIN_NOD2H=1: no copies down (timing diagnosis only: the window stays empty) */
            if (nod2h < 0) nod2h = getenv("RECON_QWIN_NOD2H") != nullptr;
            if (nod2h) {
            } else if (g->dest) {   /* each frame's own rows, device to pinned destination: no host copy */
                if (g->qhalf) {   /* (halves: converted on the device, half the bytes down) */
                    f2h_k<<<nb((long)nr * G->Wo), 256, 0, g->cs>>>(g->d_q + (size_t)fa * g->slot, g->d_qh + (size_t)fa * g->slot, (long)nr * G->Wo);
                    if (fb >= 0) f2h_k<<<nb((long)nr * G->Wo), 256, 0, g->cs>>>(g->d_q + (size_t)fb * g->slot, g->d_qh + (size_t)fb * g->slot, (long)nr * G->Wo);
                }
                for (int i = 0; i < (fb >= 0 ? 2 : 1); i++) {
                    int q0, qn;
                    float *d = g->dest(g->sinku, i ? kb : ka, &q0, &qn);
                    if (!d) continue;
                    if (q0 < r0 || q0 + qn > r0 + nr) {
                        fprintf(stderr, "gpipe: frame %d: rows [%d, %d) not in the band [%d, %d)\n", i ? kb : ka, q0, q0 + qn, r0, r1);
                        bad = 1;
                        continue;
                    }
                    const size_t o = (size_t)(i ? fb : fa) * g->slot + (size_t)(q0 - r0) * G->Wo;
                    if (g->qhalf) cudaMemcpyAsync(d, g->d_qh + o, sizeof(unsigned short) * (size_t)qn * G->Wo, cudaMemcpyDeviceToHost, g->cs);
                    else cudaMemcpyAsync(d, g->d_q + o, sizeof(float) * (size_t)qn * G->Wo, cudaMemcpyDeviceToHost, g->cs);
                }
            } else {
                cudaMemcpyAsync(g->h_stage[s], g->d_q + (size_t)fa * g->slot, rb, cudaMemcpyDeviceToHost, g->cs);
                if (fb >= 0) cudaMemcpyAsync(g->h_stage[s] + (size_t)nr * G->Wo, g->d_q + (size_t)fb * g->slot, rb, cudaMemcpyDeviceToHost, g->cs);
                g->pend_n[s] = fb >= 0 ? 2 : 1, g->pend_k[s][0] = ka, g->pend_k[s][1] = kb, g->pend_r0[s] = r0, g->pend_nr[s] = nr;
            }
        } else {
        if (g->n + 2 > g->cap) flush(g);
        const int fa = g->n, fb = two ? g->n + 1 : -1;
        split_k<<<nb((long)nr * G->Wo), 256, 0, g->cs>>>(g->d_z, nr, N, G->Wo, g->d_q + (size_t)fa * g->slot, fb >= 0 ? g->d_q + (size_t)fb * g->slot : nullptr);
        queue(g, fa, ka, r0, nr);
        if (fb >= 0) queue(g, fb, kb, r0, nr);
        g->n += fb >= 0 ? 2 : 1;
        if (g->n + 2 > g->cap) flush(g);
        }
        /* the floors' bytes (obs.h): the upload; the Paganin 2-D FFT pair, complex, >= 2 passes each plus the elementwise filter and -log
           (6 x 8 B a padded pixel); the ramp FFT pair likewise per padded row sample, and split_k's complex read and two float writes */
        const int ny = fft_good(nin + 2 * g->pm);
        g->fbytes[0] += 4.0 * (two ? 2 : 1) * nin * g->Ws, g->fbytes[1] += 48.0 * ny * g->nx;
        g->fbytes[2] += (g->mode != 3 ? 48.0 : 16.0) * nr * N, g->fbytes[3] += 16.0 * nr * G->Wo;
    }
    cudaEventRecord(g->evfree[k], g->cs), g->freed[k] = 1;
    cudaEventRecord(g->ev[s][3], g->cs);
    bad = bad || ck(cudaEventSynchronize(g->ev[s][5]), "upload") || ck(cudaGetLastError(), "frames");   /* the caller's rows are free again */
    if (rot) bad = bad || ck(cudaStreamSynchronize(g->cs), "frames");
    g->ncall++;
    g->sec += now_s() - t0;
    g->err |= bad;
    pthread_mutex_unlock(&g->mu);
    return bad;
}

int gpipe_prep_init(gpipe *g, const prep *P, const float *const *stripe, int norm, int air0, int air1)
{
    if (P->sld_f > 0) return 1;   /* (the glare correction stays on the host) */
    for (int p = 0; p < P->np; p++)
        if (!P->warp && (P->shear[p] != 0 || P->roff[p] != 0)) return 1;
    if (norm && (air0 < 0 || air1 > P->W || air1 - air0 < 16)) return 1;
    const int np = P->np, W = P->W, H = P->H, Ws = g->Ws;
    for (int p = 0; p < np; p++) g->order[p] = p;
    for (int i = 0; i < np; i++)
        for (int j = i + 1; j < np; j++)
            if (P->off[g->order[j]] < P->off[g->order[i]]) { const int t = g->order[i]; g->order[i] = g->order[j], g->order[j] = t; }
    for (int i = 1; norm && i < np; i++)
        if (W - 20 - ((int)lrint(P->off[g->order[i]] - P->off[g->order[i - 1]]) + 20) < 32) return 1;
    int bad = ck(gpu_malloc((void **)&g->rawb[0], sizeof(float) * 2 * np * g->maxin * W), "raw parts") ||
              ck(gpu_malloc((void **)&g->rawb[1], sizeof(float) * 2 * np * g->maxin * W), "raw parts") ||
              ck(gpu_malloc((void **)&g->d_sw, sizeof(float) * 2 * np * Ws), "stitch") || ck(gpu_malloc((void **)&g->d_si, sizeof(int) * np * Ws), "stitch");
    const size_t hw = (size_t)H * W;
    for (int p = 0; p < np && !bad; p++) {
        bad = ck(gpu_malloc((void **)&g->d_dark[p], sizeof(float) * hw), "dark") || ck(gpu_malloc((void **)&g->d_f0[p], sizeof(float) * hw), "flat");
        bad = bad || cudaMemcpy(g->d_dark[p], P->dark[p], sizeof(float) * hw, cudaMemcpyHostToDevice) || cudaMemcpy(g->d_f0[p], P->flat0[p], sizeof(float) * hw, cudaMemcpyHostToDevice);
        if (!bad && P->flat1[p])
            bad = ck(gpu_malloc((void **)&g->d_f1[p], sizeof(float) * hw), "flat") || cudaMemcpy(g->d_f1[p], P->flat1[p], sizeof(float) * hw, cudaMemcpyHostToDevice);
        if (!bad && stripe && stripe[p])
            bad = ck(gpu_malloc((void **)&g->d_stripe[p], sizeof(float) * W), "stripes") || cudaMemcpy(g->d_stripe[p], stripe[p], sizeof(float) * W, cudaMemcpyHostToDevice);
    }
    if (!bad) {   /* the stitch table, as prep_stitch: weight = distance to the part's own edge + 0.5, normalised over the parts */
        float *sw = (float *)xmalloc(sizeof(float) * 2 * np * Ws);
        int *si = (int *)xmalloc(sizeof(int) * np * Ws);
        for (int U = 0; U < Ws; U++) {
            double wsum = 0, wp[ACQ_MAXPART] = {0};
            for (int p = 0; p < np; p++) {
                const double u = U - P->off[p];
                if (u < -1e-6 || u > W - 1 + 1e-6) continue;
                wp[p] = (fmax(fmin(u, W - 1 - u), 0) + 0.5) * (P->only && P->only != p + 1 ? 1e-6 : 1), wsum += wp[p];
            }
            for (int p = 0; p < np; p++) {
                const double u = U - P->off[p];
                const int ex = fabs(u - rint(u)) < 1e-6, i = (int)floor(u);
                sw[(size_t)(2 * p) * Ws + U] = wsum > 0 ? (float)(wp[p] / wsum) : 0;
                sw[(size_t)(2 * p + 1) * Ws + U] = ex ? -1.0f : (float)(u - i);
                si[(size_t)p * Ws + U] = ex ? ((int)rint(u) < 0 ? 0 : (int)rint(u) >= W ? W - 1 : (int)rint(u)) : i;
            }
        }
        bad = cudaMemcpy(g->d_sw, sw, sizeof(float) * 2 * np * Ws, cudaMemcpyHostToDevice) || cudaMemcpy(g->d_si, si, sizeof(int) * np * Ws, cudaMemcpyHostToDevice);
        free(sw), free(si);
    }
    if (!bad && P->warp) {
        float co[20 * ACQ_MAXPART];
        for (int p = 0; p < np; p++)
            for (int i = 0; i < 10; i++) co[20 * p + i] = (float)P->wu[p][i], co[20 * p + 10 + i] = (float)P->wv[p][i];
        bad = ck(gpu_malloc((void **)&g->d_warp, sizeof(float) * 20 * np), "warp") || cudaMemcpy(g->d_warp, co, sizeof(float) * 20 * np, cudaMemcpyHostToDevice);
    }
    if (bad) return -1;
    g->P = P, g->norm = norm, g->air0 = air0, g->air1 = air1, g->gprep = 1;
    return 0;
}

void gpipe_sink(gpipe *g, void (*fn)(void *u, int k, int r0, int nr, const float *rows), void *u) { g->sink = fn, g->sinku = u; }
void gpipe_dest(gpipe *g, float *(*fn)(void *u, int k, int *r0, int *nr), void *u) { g->dest = fn, g->sinku = u; }
int gpipe_qhalf(gpipe *g, int on)
{
    g->qhalf = on;
    return on && !g->d_qh && ck(gpu_malloc((void **)&g->d_qh, sizeof(unsigned short) * g->slot * g->cap), "half rows");
}

int gpipe_drain(gpipe *g)
{
    pthread_mutex_lock(&g->mu);
    for (; g->nharv < g->ncall; g->nharv++) harvest(g, (int)(g->nharv % GP_RING), g->nharv + 1 < g->ncall);
    const int bad = ck(cudaStreamSynchronize(g->cs), "drain") || g->err;
    pthread_mutex_unlock(&g->mu);
    return bad;
}

int gpipe_feed(gpipe *g, const float *rows, int r0, int nr, int k, int pinned)
{
    if (nr > g->maxin || nr < 2) return fprintf(stderr, "gpipe: %d filtered rows (1 .. %d)\n", nr, g->maxin), -1;
    pthread_mutex_lock(&g->mu);
    const double t0 = now_s();
    int bad = 0;
    if (!g->h_qs[0] && !pinned)
        bad = host_take((void **)&g->h_qs[0], sizeof(float) * g->slot * g->cap, "pinned rows") ||
              host_take((void **)&g->h_qs[1], sizeof(float) * g->slot * g->cap, "pinned rows");
    if (!bad) {
        if (g->n + 1 > g->cap) flush(g);   /* (the other set's copies are done: flush waits for them) */
        const size_t n = (size_t)nr * g->G->Wo;
        const float *src = rows;
        if (!pinned) {   /* through a pinned set */
            float *hs = g->h_qs[g->hset] + (size_t)g->n * g->slot;
            memcpy(hs, rows, (g->qhalf ? sizeof(unsigned short) : sizeof(float)) * n);
            src = hs;
        }
        if (g->qhalf) {   /* halves up, floats on the device */
            bad = ck(cudaMemcpyAsync(g->d_qh + (size_t)g->n * g->slot, src, sizeof(unsigned short) * n, cudaMemcpyHostToDevice, g->cs), "feed");
            h2f_k<<<nb((long)n), 256, 0, g->cs>>>(g->d_qh + (size_t)g->n * g->slot, g->d_q + (size_t)g->n * g->slot, (long)n);
        } else
            bad = ck(cudaMemcpyAsync(g->d_q + (size_t)g->n * g->slot, src, sizeof(float) * n, cudaMemcpyHostToDevice, g->cs), "feed");
        queue(g, g->n, k, r0, nr);
        g->n++;
    }
    g->feed_s += now_s() - t0;
    g->err |= bad;
    pthread_mutex_unlock(&g->mu);
    return bad;
}

double gpipe_feed_seconds(const gpipe *g) { return g->feed_s; }

int gpipe_phase(gpipe *g, const float *a, const float *b, int a0, int a1, int r0, int r1, float *oa, float *ob)
{
    const int nin = a1 - a0, nr = r1 - r0;
    if (nin > g->maxin) return -1;
    pthread_mutex_lock(&g->mu);
    int bad = upload(g, a, b, nin);
    if (!bad) {
        phase(g, b != nullptr, a0, a1, r0, r1);
        float2 *h = (float2 *)xmalloc(sizeof(float2) * (size_t)nr * g->Ws);
        bad = ck(cudaStreamSynchronize(g->cs), "phase") || ck(cudaMemcpy(h, g->d_ph, sizeof(float2) * (size_t)nr * g->Ws, cudaMemcpyDeviceToHost), "phase download");
        for (size_t i = 0; i < (size_t)nr * g->Ws; i++) {
            oa[i] = h[i].x;
            if (ob) ob[i] = h[i].y;
        }
        free(h);
    }
    pthread_mutex_unlock(&g->mu);
    return bad;
}

/* four voxels a word */
__global__ void u8_k(const float *__restrict__ v, unsigned n, float m, float l, float s, unsigned *__restrict__ u)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i >= n) return;
    unsigned w = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) if (4 * i + k < n) w |= (unsigned)(int)fminf(fmaxf(fmaf(__fmul_rn(v[4 * i + k], m) - l, s, 0.5f), 0.0f), 255.0f) << 8 * k;
    u[i] = w;
}
/* the box as bytes, slice after slice through one slice of device memory: a 16-slice slab of 9600^2 as floats was 5.9 GB and 1 s on the way */
static int read_u8(gpipe *g, uint8_t *u8, float m, float l, float s)
{
    const fbp_roi *R = g->R;
    const size_t n = (size_t)R->ny * R->nx;
    unsigned *d = nullptr;
    int bad = ck(gpu_malloc((void **)&d, n + 4), "bytes");
    for (int z = 0; z < R->nz && !bad; z++) {
        const dim3 gr = {(unsigned)((n + 3) / 4 + 255) / 256, 1, 1};
        u8_k<<<gr, 256, 0, g->cs>>>(g->d_vol + z * n, (unsigned)n, m, l, s, d);
        bad = ck(cudaStreamSynchronize(g->cs), "bytes") || ck(cudaMemcpy(u8 + z * n, d, n, cudaMemcpyDeviceToHost), "download bytes");
    }
    if (d) cudaFree(d);
    return bad;
}
int gpipe_read(gpipe *g, float *vol, uint8_t *u8, float m, float l, float s)
{
    pthread_mutex_lock(&g->mu);
    flush(g);
    for (; g->nharv < g->ncall; g->nharv++) harvest(g, (int)(g->nharv % GP_RING), g->nharv + 1 < g->ncall);
    const fbp_roi *R = g->R;
    const double t0 = now_s();
    /* two-level: slices in pairs (hbp_run2: each voxel's positions serve both; bit-identical; 8847^2 tile 64: 1.16x), when a second
       angular-filter buffer fits; RECON_HBP_ONE=1: one at a time */
    static int one = -1;
    if (one < 0) one = getenv("RECON_HBP_ONE") != nullptr;
    const int filt = g->G->theta > 0;
    int two = g->mode == 2 && !one && R->nz > 1;
    if (two && filt && !g->d_tmp2 && cudaMalloc((void **)&g->d_tmp2, sizeof(float) * (size_t)g->G->nbin * g->Wsn) != cudaSuccess)
        g->d_tmp2 = nullptr, cudaGetLastError(), two = 0;
    const float *psn = nullptr;   /* a slice waiting for its pair */
    float *po = nullptr;
    for (int iz = 0; g->mode && g->mode != 3 && iz < R->nz; iz++) {
        const float *sn = g->d_sino + (size_t)iz * g->G->nbin * g->Wsn;
        float *const tmp = psn == g->d_tmp ? g->d_tmp2 : g->d_tmp;
        if (g->G->theta > 0 && g->G->thetaw) {
            if (!g->d_taps) {   /* design once, from the middle slice */
                const int mid = R->nz / 2, K = 7;
                float *hs = (float *)xmalloc(sizeof(float) * g->G->nbin * g->Wsn), h[15];
                cudaMemcpy(hs, g->d_sino + (size_t)mid * g->G->nbin * g->Wsn, sizeof(float) * g->G->nbin * g->Wsn, cudaMemcpyDeviceToHost);
                wiener_taps(hs, g->G->nbin, g->Wsn, g->G->theta, g->G->thetan, K, h);
                free(hs);
                cudaMalloc((void **)&g->d_taps, sizeof h);
                cudaMemcpy(g->d_taps, h, sizeof h, cudaMemcpyHostToDevice);
            }
            const dim3 gr = {(unsigned)((g->Wsn + 255) / 256), (unsigned)g->G->nbin, 1};
            thetaf_k<<<gr, 256, 0, g->cs>>>(sn, g->d_off, g->G->nbin, g->Wsn, g->d_taps, 7, tmp);
            sn = tmp;
        } else if (g->G->theta > 0) {
            const int st = g->G->split > 1 ? g->G->split : 1;
            /* the rolling shutter's linear split between bins is one more blur, of variance 1/6 bin^2 on average: the box of width W
               becomes sqrt(W^2 + 2) bins (PHerc0306B outer box: tangential signal 0.87 -> 0.96 of no row time at 0.08-0.13 cyc/px, the
               split-half S/N gain kept; split halves use the full volume's filter, as sqrt(W^2 + 2 st^2) there over-sharpened them) */
            const double w2 = g->G->theta * g->G->theta + (g->G->rowtime != 0 ? 2.0 : 0.0);
            const float a = (float)(w2 / 24 / ((double)st * st));
            const dim3 gr = {(unsigned)((g->Wsn + 255) / 256), (unsigned)g->G->nbin, 1};
            theta_k<<<gr, 256, 0, g->cs>>>(sn, g->d_off, g->G->nbin, g->Wsn, a, st, st > 1 ? g->G->part : 0, tmp);
            sn = tmp;
        }
        float *o = g->d_vol + (size_t)iz * R->ny * R->nx;
        if (g->mode == 2 && two && !psn && iz + 1 < R->nz) psn = sn, po = o;
        else if (g->mode == 2 && psn) hbp_run2(g->hb, psn, sn, po, o), psn = nullptr, g->fsmem[4] += 2 * hbp_smem_bytes(g->hb);
        else if (g->mode == 2) hbp_run(g->hb, sn, o), g->fsmem[4] += hbp_smem_bytes(g->hb);
        else hbp_direct(g->hb, sn, o);
    }
    cudaDeviceSynchronize();
    g->final_s += now_s() - t0;
    /* floor: the sinograms read (twice with the angular filter: it writes a copy) and the box written */
    g->fbytes[4] += g->mode ? (g->G->theta > 0 ? 3.0 : 1.0) * 4.0 * R->nz * g->G->nbin * g->Wsn + 4.0 * R->nz * R->ny * R->nx : 0;
    if (g->mode) printf("gpipe: sinogram backprojection %.2f s for %d slices%s", now_s() - t0, R->nz, g->feed_s > 0 ? "" : "\n");
    if (g->mode && g->feed_s > 0) printf(" (rows fed in %.2f s)\n", g->feed_s);
    int bad = ck(cudaStreamSynchronize(g->cs), "backprojection") ||
              (u8 ? read_u8(g, u8, m, l, s) : ck(cudaMemcpy(vol, g->d_vol, sizeof(float) * R->nz * R->ny * R->nx, cudaMemcpyDeviceToHost), "download box"));
    pthread_mutex_unlock(&g->mu);
    return bad || g->err;
}

double gpipe_seconds(const gpipe *g) { return g->sec; }

/* the device's floors (obs.h), measured once: DRAM by a device-to-device copy (read + write), host-to-device from pageable and pinned
   memory; FP32 peak from SMs x clock x 128 lanes x 2 */
static void dev_floors(double *dram, double *h2d, double *pin, double *tflops)
{
    static double v[4] = {-1, 0, 0, 0};
    if (v[0] < 0) {
        v[0] = 0;
        const size_t n = 256u << 20;
        void *d0 = nullptr, *d1 = nullptr, *hp = nullptr, *hm = malloc(n);
        cudaEvent_t a, b;
        cudaEventCreate(&a), cudaEventCreate(&b);
        float ms;
        if (hm && cudaMalloc(&d0, n) == cudaSuccess && cudaMalloc(&d1, n) == cudaSuccess) {
            memset(hm, 1, n);
            cudaMemcpy(d1, d0, n, cudaMemcpyDeviceToDevice);
            cudaEventRecord(a, 0), cudaMemcpy(d1, d0, n, cudaMemcpyDeviceToDevice), cudaEventRecord(b, 0), cudaEventSynchronize(b);
            if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess && ms > 0) v[0] = 2.0 * n / ms * 1e-6;
            double t = now_s();
            cudaMemcpy(d0, hm, n, cudaMemcpyHostToDevice);
            v[1] = n / (now_s() - t) * 1e-9;
            if (cudaMallocHost(&hp, n) == cudaSuccess) {
                memset(hp, 1, n);
                t = now_s();
                cudaMemcpy(d0, hp, n, cudaMemcpyHostToDevice);
                v[2] = n / (now_s() - t) * 1e-9;
                cudaFreeHost(hp);
            }
        }
        cudaFree(d0), cudaFree(d1), free(hm);
        cudaEventDestroy(a), cudaEventDestroy(b);
        int sm = 0, khz = 0;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
        v[3] = sm * (khz * 1e3) * 128 * 2 * 1e-12;
    }
    *dram = v[0], *h2d = v[1], *pin = v[2], *tflops = v[3];
}

void gpipe_obs(gpipe *g, obs *o)
{
    o->gpu = 1;
    dev_floors(&o->dram_gbs, &o->h2d_gbs, &o->h2d_pin_gbs, &o->fp32_tflops);
    o->g_busy = g->sec, o->g_idle = g->idle, o->g_idle_max = g->idle_max, o->g_gaps = g->gaps;
    for (int i = 0; i < 4; i++) o->g_ms[i] = g->ms[i];
    o->g_ms[4] = g->final_s * 1e3;
    int sm = 0, khz = 0;   /* shared memory: 32 banks of 4 bytes a clock per multiprocessor */
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
    const double smb = (double)sm * khz * 1e3 * 128;
    for (int i = 0; i < 5; i++) {
        const double bt = i == 0 ? o->h2d_pin_gbs : o->dram_gbs, fb = bt > 0 ? g->fbytes[i] / (bt * 1e9) : 0, ff = o->fp32_tflops > 0 ? g->fflops[i] / (o->fp32_tflops * 1e12) : 0,
                     fs = smb > 0 ? g->fsmem[i] / smb : 0, f = fb > ff ? fb : ff;
        o->g_floor_ms[i] = (f > fs ? f : fs) * 1e3;
    }
}

float *gpipe_sinograms(gpipe *g, int *nbin, int *W, const int **off)
{
    pthread_mutex_lock(&g->mu);
    flush(g);
    cudaDeviceSynchronize();
    pthread_mutex_unlock(&g->mu);
    *nbin = g->G->nbin, *W = g->Wsn, *off = g->d_off;
    return g->d_sino;
}

/* The runtime zeroes and locks a block's pages in one thread, under 1 GB/s when the memory has to be won back from the page cache. A large block's are
   touched by all threads and then registered: 4 GB took 2.5 to 5.4 s, and .8 to 2. (Large pages: 30 s, the kernel moves everything to make them.) */
typedef struct bigpin { struct bigpin *next; void *p; size_t n; } bigpin;
static bigpin *bigpins;
static pthread_mutex_t bigpin_mu = PTHREAD_MUTEX_INITIALIZER;
static int pin_big = 1;
void gpipe_pin_big(int on) { pin_big = on; }
enum { TOUCH = 1 << 24 };
static void touch(void *u, int64_t k)
{
    const bigpin *b = u;
    for (size_t i = (size_t)k * TOUCH, e = i + TOUCH < b->n ? i + TOUCH : b->n; i < e; i += 4096) ((volatile char *)b->p)[i] = 0;
}
float *gpipe_host(size_t floats)
{
    void *p = nullptr;
    const size_t n = sizeof(float) * floats;
    bigpin *b = n < (size_t)1 << 30 ? nullptr : malloc(sizeof *b);
    if (b) {   /* (refused: the caller does without. The driver maps some 30 GB for all processes on a card together, measured on an RTX 4090 D: the runtime would only take what is left) */
        if (!pin_big) { free(b); return nullptr; }
        *b = (bigpin){.p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), .n = n};
        if (b->p != MAP_FAILED) {
            par_for((int64_t)((n + TOUCH - 1) / TOUCH), touch, b);
            if (cudaHostRegister(b->p, n, cudaHostRegisterDefault) == cudaSuccess) {
                pthread_mutex_lock(&bigpin_mu), b->next = bigpins, bigpins = b, pthread_mutex_unlock(&bigpin_mu);
                return b->p;
            }
            munmap(b->p, n);
        }
        free(b);
        return nullptr;
    }
    return cudaMallocHost(&p, n) == cudaSuccess ? (float *)p : nullptr;
}
void gpipe_host_free(float *p)
{
    pthread_mutex_lock(&bigpin_mu);
    bigpin **b = &bigpins;
    while (*b && (*b)->p != p) b = &(*b)->next;
    bigpin *f = p ? *b : nullptr;
    if (f) *b = f->next;
    pthread_mutex_unlock(&bigpin_mu);
    if (!f) { cudaFreeHost(p); return; }
    cudaHostUnregister(f->p), munmap(f->p, f->n), free(f);
}

void gpipe_free(gpipe *g)
{
    if (!g) return;
    gfft_free(g->px), gfft_free(g->pf);
    for (int i = 0; i < g->nplan; i++) gfft_free(g->pyp[i]);
    float *f[] = {g->inb[0], g->inb[1], g->d_ukern, g->d_wh, g->d_hf, g->d_q, g->d_ang, g->d_vol, g->d_fe};
    for (size_t i = 0; i < sizeof f / sizeof *f; i++) cudaFree(f[i]);
    float2 *c[] = {g->d_x, g->d_w, g->d_p, g->d_t, g->d_ph, g->d_z};
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) cudaFree(c[i]);
    cudaFree(g->d_par), cudaFree(g->d_sino), cudaFree(g->d_tmp), cudaFree(g->d_tmp2), cudaFree(g->d_taps), cudaFree(g->d_off), cudaFree(g->d_fb), hbp_free(g->hb);
    cudaStreamSynchronize(0);   /* the page-locked blocks live on: nothing may still be copying */
    if (g->sup) cudaStreamSynchronize(g->sup);
    if (g->cs) cudaStreamSynchronize(g->cs);
    host_give(g->h_fb), host_give(g->h_par), host_give(g->h_ang), host_give(g->h_fe);
    for (int r = 0; r < GP_RING; r++) host_give(g->h_stage[r]);
    for (int p = 0; p < ACQ_MAXPART; p++) cudaFree(g->d_dark[p]), cudaFree(g->d_f0[p]), cudaFree(g->d_f1[p]), cudaFree(g->d_stripe[p]);
    cudaFree(g->rawb[0]), cudaFree(g->rawb[1]), cudaFree(g->d_sw), cudaFree(g->d_si), cudaFree(g->d_warp);
    host_give(g->h_qs[0]), host_give(g->h_qs[1]), cudaFree(g->d_qh);
    for (int r = 0; r < GP_RING; r++)
        for (int i = 0; i < 6; i++) cudaEventDestroy(g->ev[r][i]);
    for (int i = 0; i < 2; i++) cudaEventDestroy(g->evfree[i]), cudaEventDestroy(g->evh[i]);
    if (g->sup) cudaStreamDestroy(g->sup);
    if (g->cs) cudaStreamDestroy(g->cs);
    free(g);
}

/* against the CPU path: prep_phase alone, then phase + filter + backprojection of a small static scan into a box */
static int test_gpipe(void)
{
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || !nd) return printf("gpipe: no CUDA device\n"), RECON_SKIP;
    const int H = 72, W = 600, nf = 48;
    prep P = {.np = 1, .H = H, .W = W, .Wst = W};
    const acq_part A = {.energy_kev = 116, .eff_dist_mm = 1191.99, .pix_um = 8.64};
    prep_phase_params(&P, &A, 1000, 1.2, 4);
    double *th = (double *)xmalloc(sizeof(double) * nf), *zeta = (double *)xcalloc(nf, sizeof(double));
    for (int k = 0; k < nf; k++) th[k] = 2 * M_PI * (k + 0.25) / nf;
    fbp_geo G = {.H = H, .W = W, .c = 371.4, .nf = nf, .th = th, .zeta = zeta, .taper = 8};
    const fbp_roi R = {.Z0 = 30, .x0 = -150.5, .y0 = -120.25, .dx = 2.5, .nz = 5, .ny = 90, .nx = 110};
    int bad = fbp_init(&G);
    float *S = (float *)xmalloc(sizeof(float) * G.nbin * R.nz);
    fbp_norm(&G, R.Z0, R.nz, S);
    /* frames: smooth transmissions with a few sharp-edged discs, rows [a0, a1) held */
    const int a0 = 4, a1 = H - 3, nin = a1 - a0, r0 = 29, r1 = 37;
    float *fr = (float *)xmalloc(sizeof(float) * (size_t)nf * nin * W);
    for (int k = 0; k < nf; k++)
        for (int r = 0; r < nin; r++)
            for (int u = 0; u < W; u++) {
                double v = 0.85 + 0.05 * sin(0.013 * u + 0.4 * k) * cos(0.07 * r);
                for (int d = 0; d < 3; d++) {
                    const double cu = 371.4 + (60 + 40 * d) * cos(th[k] + d), dr = r + a0 - 33.0, du = u - cu;
                    if (du * du + dr * dr < 100 + 60 * d) v *= 0.8;
                }
                fr[((size_t)k * nin + r) * W + u] = (float)v;
            }
    gpipe *g = gpipe_new(&P, &G, &R, S, nin, 6, 0);
    if (!g) return 1;
    /* 1: phase retrieval alone */
    float *ca = (float *)xmalloc(sizeof(float) * nin * W), *cb = (float *)xmalloc(sizeof(float) * nin * W), *ga = (float *)xmalloc(sizeof(float) * nin * W),
          *gb = (float *)xmalloc(sizeof(float) * nin * W);
    prep_phase(&P, fr, fr + (size_t)nin * W, a0, a1, r0, r1, ca, cb);
    bad |= gpipe_phase(g, fr, fr + (size_t)nin * W, a0, a1, r0, r1, ga, gb);
    double e = 0, m = 0;
    for (int i = 0; i < (r1 - r0) * W; i++) e = fmax(e, fmax(fabs(ca[i] - ga[i]), fabs(cb[i] - gb[i]))), m = fmax(m, fabs(ca[i]));
    printf("gpipe: phase rows: max |gpu - cpu| %.3g (values up to %.3g)\n", e, m);
    bad |= !(e < 2e-5 + 1e-4 * m);
    /* 2: the whole device path against prep_phase + fbp_filter_rows + fbp_backproject */
    const size_t vox = (size_t)R.nz * R.ny * R.nx;
    float *cv = (float *)xcalloc(vox, sizeof(float)), *gv = (float *)xmalloc(sizeof(float) * vox), *q = (float *)xmalloc(sizeof(float) * (r1 - r0) * G.Wo),
          *row = (float *)xmalloc(sizeof(float) * (G.Wo + 2));
    cf *scr = (cf *)xmalloc(sizeof(cf) * 2 * G.nfft);
    for (int k = 0; k < nf; k += 2) {
        const float *fa = fr + (size_t)k * nin * W, *fb = k + 1 < nf ? fa + (size_t)nin * W : nullptr;
        prep_phase(&P, fa, fb, a0, a1, r0, r1, ca, cb);
        for (int i = 0; i < 2 && k + i < nf; i++) {
            fbp_filter_rows(&G, i ? cb : ca, r1 - r0, q, scr);
            fbp_backproject(&G, &R, S, k + i, q, r0, r1 - r0, cv, row);
        }
    }
    gpipe_free(g);
    for (int mode = 0; mode < 2; mode++) {   /* per batch into the box; per-slice sinograms, then the direct sum */
        if (!(g = gpipe_new(&P, &G, &R, S, nin, 6, mode))) return 1;
        for (int k = 0; k < nf; k += 2) {
            const float *fa = fr + (size_t)k * nin * W, *fb = k + 1 < nf ? fa + (size_t)nin * W : nullptr;
            bad |= gpipe_frames(g, fa, fb, a0, a1, r0, r1, k, fb ? k + 1 : -1);
        }
        bad |= gpipe_read(g, gv, nullptr, 1, 0, 0);
        uint8_t *gu = (uint8_t *)xmalloc(vox);   /* and as bytes: the same as made of the floats here */
        float lo = gv[0], hi = gv[0];
        for (size_t v = 0; v < vox; v++) lo = fminf(lo, gv[v]), hi = fmaxf(hi, gv[v]);
        lo += 0.2f * (hi - lo), hi -= 0.2f * (hi - lo);   /* some of it cut off at either end */
        bad |= read_u8(g, gu, 1.7f, 1.7f * lo, 255 / (1.7f * hi - 1.7f * lo));
        size_t off = 0, cut = 0;
        for (size_t v = 0; v < vox; v++) {
            const float y = 1.7f * gv[v], x = fmaf(y - 1.7f * lo, 255 / (1.7f * hi - 1.7f * lo), 0.5f);
            off += gu[v] != (uint8_t)(x > 0 ? x > 255 ? 255 : x : 0), cut += gu[v] == 0 || gu[v] == 255;
        }
        printf("gpipe: mode %d: %zu of %zu voxels differ as bytes, %zu cut off\n", mode, off, vox, cut);
        bad |= off > 0 || !cut || cut == vox;
        free(gu), gpipe_free(g);
        double ev = 0, sv = 0;
        for (size_t v = 0; v < vox; v++) ev = fmax(ev, fabs(cv[v] - gv[v])), sv += (double)cv[v] * cv[v];
        sv = sqrt(sv / vox);
        printf("gpipe: mode %d: box %d x %d x %d from %d frames: max |gpu - cpu| %.3g (rms voxel %.3g)\n", mode, R.nz, R.ny, R.nx, nf, ev, sv);
        bad |= !(ev < 1e-3 * sv) || !(sv > 0);
    }
    fbp_free(&G);
    free(th), free(zeta), free(S), free(fr), free(ca), free(cb), free(ga), free(gb), free(cv), free(gv), free(q), free(row), free(scr), free(P.ukern);
    return bad;
}
RECON_TEST(gpipe);

/* a block large enough to be touched here and registered: what goes to the device from anywhere in it, and what comes back into it, is what was sent */
int test_hostpin(void)
{
    const size_t F = ((size_t)11 << 26) / 4 + 1000, M = (size_t)16 << 20;   /* 704 MB is allocated by the runtime, 1.4 GB is registered */
    int bad = 0;
    for (int big = 0; big < 2; big++) {
        const size_t n = big ? 2 * F : F;
        uint32_t *h = (uint32_t *)gpipe_host(n), *o = (uint32_t *)xmalloc(4 * M);
        void *d = nullptr;
        if (!h || cudaMalloc(&d, 4 * M) != cudaSuccess) { gpipe_host_free((float *)h), free(o); return 1; }
        for (size_t i = 0; i < n; i++) h[i] = (uint32_t)(i * 2654435761u ^ i >> 9);
        size_t off = 0;
        for (int k = 0; k < 12; k++) {   /* the first and the last words, and places that lie on no page's border between them */
            const size_t a = k == 11 ? n - M : (n - M) / 11 * (size_t)k + (size_t)k * 37;
            bad |= cudaMemcpy(d, h + a, 4 * M, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(o, d, 4 * M, cudaMemcpyDeviceToHost) != cudaSuccess;
            for (size_t i = 0; i < M; i++) off += o[i] != (uint32_t)((a + i) * 2654435761u ^ (a + i) >> 9);
            for (size_t i = 0; i < M; i++) h[a + i] = 0;
            bad |= cudaMemcpy(h + a, d, 4 * M, cudaMemcpyDeviceToHost) != cudaSuccess;
        }
        for (size_t i = 0; i < n; i++) off += h[i] != (uint32_t)(i * 2654435761u ^ i >> 9);
        const int reg = bigpins != nullptr;
        gpipe_host_free((float *)h);
        printf("hostpin: %zu MB, %s: %zu words wrong\n", 4 * n >> 20, reg ? "registered" : "from the runtime", off);
        bad |= off > 0 || reg != big || bigpins;
        cudaFree(d), free(o);
    }
    gpipe_pin_big(0);
    float *none = gpipe_host(2 * F), *small = gpipe_host(F / 8);
    gpipe_pin_big(1);
    bad |= none || !small;
    gpipe_host_free(small);
    /* a block refused twice is given all the same; given back, it is handed out again to who asks for as much, not to who asks for more */
    void *a = nullptr, *b = nullptr, *c = nullptr;
    host_refuse = 2;
    bad |= host_take(&a, 8 << 20, "test") || host_refuse || !a;
    if (!bad) memset(a, 1, 8 << 20);
    host_give(a);
    bad |= host_take(&b, 7 << 20, "test") || b != a || host_take(&c, 8 << 20, "test") || c == a;
    host_give(b), host_give(c);
    bad |= host_take(&a, 9 << 20, "test") || a == b || a == c;
    host_give(a);
    pthread_mutex_lock(&hblock_mu), host_drop();
    const int left = nhblock;
    pthread_mutex_unlock(&hblock_mu);
    printf("hostpin: %d blocks still handed out\n", left);
    return bad || left;
}
RECON_TEST(hostpin);
