/* recon mbir: iterative reconstruction of a box from the per-slice raw sinograms (stage A measurement).

   Per slice (the helix's frames merged into one 2-D parallel-beam sinogram per slice, gpipe mode 3):
   1. the whole slice by FBP (ramp filter with the half-acquisition weights, two-level backprojection), the box cut out of it, and its
      forward projection subtracted from the sinogram: what remains is the box's own projection (plus noise) on every ray;
   2. SIRT on the box, with non-negativity and a smoothed total-variation step, 30 iterations, ray-driven projector (unit steps,
      bilinear) and its exact adjoint (the same samples scattered); optionally the forward model averages each ray over the exposure's
      sweep (three angles across w bins: the rotation during each exposure).
   The TV weight is chosen per run by the discrepancy principle: of a few weights, the one whose final residual is nearest the
   expected noise residual (the sinogram's own noise, from its second differences across angular bins).
   Output: the box (float32, 1/cm, as roi), plus the FBP of the same box for comparison, and timings. */
#include "fbp.h"
#include "fft.h"
#include "gfft.h"
#include "hbp.h"
#include "rctx.h"
#include "recon.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float *cs;      /* device: per bin, per sub-angle k (0..ns-1): cos, sin */
    int nbin, ns, W;   /* bins, sub-angles per bin, detector columns */
    float c;        /* axis column on the detector */
} geo2;

/* the image rectangle: pixel (iy, ix) at x = x0 + ix, y = y0 + iy */
typedef struct { int nx, ny; float x0, y0; } img2;

/* ray (b, j) through the image: unit steps along the ray, bilinear; fwd: out[b W + j] (+)= sum; adj: img += val * weights */
__device__ __forceinline__ void ray(const geo2 g, const img2 m, int b, int j, int k, float *pt0, float *pt1, float *ux, float *uy, float *sx, float *sy)
{
    const float cs = g.cs[2 * (b * g.ns + k)], sn = g.cs[2 * (b * g.ns + k) + 1], s = j - g.c;
    *sx = s * cs, *sy = s * sn, *ux = -sn, *uy = cs;
    /* t range where the point is inside [x0, x0 + nx - 1] x [y0, y0 + ny - 1] */
    float t0 = -1e30f, t1 = 1e30f;
    const float lo[2] = {m.x0, m.y0}, hi[2] = {m.x0 + m.nx - 1, m.y0 + m.ny - 1}, p[2] = {*sx, *sy}, d[2] = {*ux, *uy};
    for (int a = 0; a < 2; a++) {
        if (fabsf(d[a]) < 1e-9f) {
            if (p[a] < lo[a] || p[a] > hi[a]) t0 = 1, t1 = 0;
        } else {
            float ta = (lo[a] - p[a]) / d[a], tb = (hi[a] - p[a]) / d[a];
            if (ta > tb) { const float t = ta; ta = tb, tb = t; }
            t0 = fmaxf(t0, ta), t1 = fminf(t1, tb);
        }
    }
    *pt0 = ceilf(t0), *pt1 = t1;
}

__global__ void fp_k(geo2 g, img2 m, const float *__restrict__ im, float *__restrict__ out, float scale, int add)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (j >= g.W) return;
    float acc = 0;
    for (int k = 0; k < g.ns; k++) {
        float t0, t1, ux, uy, sx, sy;
        ray(g, m, b, j, k, &t0, &t1, &ux, &uy, &sx, &sy);
        for (float t = t0; t <= t1; t += 1) {
            const float x = sx + t * ux - m.x0, y = sy + t * uy - m.y0;
            int ix = (int)x, iy = (int)y;
            ix = min(ix, m.nx - 2), iy = min(iy, m.ny - 2);
            const float fx = x - ix, fy = y - iy;
            const float *p = im + (size_t)iy * m.nx + ix;
            acc += (1 - fy) * ((1 - fx) * p[0] + fx * p[1]) + fy * ((1 - fx) * p[m.nx] + fx * p[m.nx + 1]);
        }
    }
    acc *= scale / g.ns;
    if (add) out[(size_t)b * g.W + j] += acc;
    else out[(size_t)b * g.W + j] = acc;
}

__global__ void bp_k(geo2 g, img2 m, const float *__restrict__ in, float *__restrict__ im, float scale)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (j >= g.W) return;
    const float v = in[(size_t)b * g.W + j] * scale / g.ns;
    if (v == 0.0f) return;
    for (int k = 0; k < g.ns; k++) {
        float t0, t1, ux, uy, sx, sy;
        ray(g, m, b, j, k, &t0, &t1, &ux, &uy, &sx, &sy);
        for (float t = t0; t <= t1; t += 1) {
            const float x = sx + t * ux - m.x0, y = sy + t * uy - m.y0;
            int ix = (int)x, iy = (int)y;
            ix = min(ix, m.nx - 2), iy = min(iy, m.ny - 2);
            const float fx = x - ix, fy = y - iy;
            float *p = im + (size_t)iy * m.nx + ix;
            atomicAdd(p, v * (1 - fy) * (1 - fx)), atomicAdd(p + 1, v * (1 - fy) * fx);
            atomicAdd(p + m.nx, v * fy * (1 - fx)), atomicAdd(p + m.nx + 1, v * fy * fx);
        }
    }
}

/* elementwise helpers */
__global__ void sub_k(float *a, const float *b, long n) { const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] -= b[i]; }
__global__ void resid_k(const float *y, const float *ax, const float *R, float *r, long n)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = (y[i] - ax[i]) * R[i];
}
__global__ void inv_k(float *a, long n) { const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = a[i] > 1e-6f ? 1.0f / a[i] : 0.0f; }
/* x += C * g, then a smoothed-TV gradient step of weight beta, then x >= 0 */
__global__ void upd_k(float *x, const float *gsum, const float *C, int nx, int ny, float beta, float eps, float *xo)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx * ny) return;
    const int ix = i % nx, iy = i / nx;
    float v = x[i] + C[i] * gsum[i];
    if (beta > 0) {   /* divergence of grad / |grad|_eps, forward differences */
        auto at = [&](int a, int b2) { a = a < 0 ? 0 : a >= nx ? nx - 1 : a; b2 = b2 < 0 ? 0 : b2 >= ny ? ny - 1 : b2; return x[b2 * nx + a]; };
        auto nrm = [&](int a, int b2, float *gx, float *gy) {
            *gx = at(a + 1, b2) - at(a, b2), *gy = at(a, b2 + 1) - at(a, b2);
            return sqrtf(*gx * *gx + *gy * *gy + eps * eps);
        };
        float gx0, gy0, gx1, gy1, gx2, gy2;
        const float n0 = nrm(ix, iy, &gx0, &gy0), n1 = nrm(ix - 1, iy, &gx1, &gy1), n2 = nrm(ix, iy - 1, &gx2, &gy2);
        const float div = (gx0 / n0 - gx1 / n1) + (gy0 / n0 - gy2 / n2);
        v += beta * div;
    }
    xo[i] = v;   /* no non-negativity: Paganin-filtered attenuation is legitimately negative beside edges (the FBP start has values down to -0.11 1/cm) */
}

static unsigned nb(long n) { return (unsigned)((n + 255) / 256); }

typedef struct {
    int iters, ns_blur;
    float w;            /* exposure sweep in bins, for the blur model */
    int nbeta;
    double betas[8];
    float *box_mbir, *box_fbp;   /* host, nz x ny x nx (y up, as roi) */
    double t_outside, t_iter;
    double resid[8][64], target[64], resid0[64];
    double eps;         /* TV smoothing: a tenth of the voxel noise (per pixel); larger makes TV a quadratic (Laplacian) smoother */
    int chosen[64];
} mbir_job;

/* the slice's outside contribution: full-slice FBP of the raw sinogram s (nbin x W, device), box zeroed, forward projected and
   subtracted from s in place; also returns the FBP of the box itself (host). */
static void outside(const fbp_geo *G, const fbp_roi *R, float *s, int nbin, int W, const geo2 *g1, float *fbp_box)
{
    const int N = G->nfft, Wo = G->Wo, n = (int)(2 * G->c) + 1;
    gfft *F = gfft_new(N);
    float *d_wh, *d_hf, *d_f, *d_img;
    float2 *d_z, *d_w;
    const int RB = 512;   /* rows per filter batch */
    cudaMalloc((void **)&d_wh, sizeof(float) * W), cudaMalloc((void **)&d_hf, sizeof(float) * N);
    cudaMalloc((void **)&d_f, sizeof(float) * (size_t)nbin * Wo);
    cudaMalloc((void **)&d_z, sizeof(float2) * (size_t)RB * N), cudaMalloc((void **)&d_w, sizeof(float2) * (size_t)RB * N);
    cudaMalloc((void **)&d_img, sizeof(float) * (size_t)n * n);
    cudaMemcpy(d_wh, G->wh, sizeof(float) * W, cudaMemcpyHostToDevice), cudaMemcpy(d_hf, G->hf, sizeof(float) * N, cudaMemcpyHostToDevice);
    /* filter: rows of W -> rows of Wo (the CPU path's fbp_filter_rows), batches of RB rows, two rows per complex transform */
    float2 *hz = nullptr;
    (void)hz;
    float *hrow = (float *)xmalloc(sizeof(float) * (size_t)RB * W), *hout = (float *)xmalloc(sizeof(float) * (size_t)RB * Wo);
    cf *scr = (cf *)xmalloc(sizeof(cf) * 2 * N);
    for (int b0 = 0; b0 < nbin; b0 += RB) {   /* CPU filtering keeps this simple; it is a measurement path */
        const int nr = nbin - b0 < RB ? nbin - b0 : RB;
        cudaMemcpy(hrow, s + (size_t)b0 * W, sizeof(float) * (size_t)nr * W, cudaMemcpyDeviceToHost);
        fbp_filter_rows(G, hrow, nr, hout, scr);
        cudaMemcpy(d_f + (size_t)b0 * Wo, hout, sizeof(float) * (size_t)nr * Wo, cudaMemcpyHostToDevice);
    }
    free(hrow), free(hout), free(scr);
    /* full-slice FBP, two-level */
    double *th = (double *)xmalloc(sizeof(double) * nbin);
    for (int b = 0; b < nbin; b++) th[b] = G->ph + b * 2 * M_PI / nbin;
    const hbp_geo hg = {.P = nbin, .Wo = Wo, .u0 = (float)(G->c + G->uoff), .x0 = (float)(-(n - 1) / 2.0), .y0 = (float)(-(n - 1) / 2.0), .dx = 1, .nx = n, .ny = n};
    hbp *h = hbp_new(&hg, th, nullptr, 32, 0.2, 2);
    cudaMemset(d_img, 0, sizeof(float) * (size_t)n * n);
    hbp_run(h, d_f, d_img);
    /* the slice's values are per pixel x (2 pi / nbin) weights already in the filtered rows: the FBP is in per-pixel units */
    /* the box's own FBP, then the box cut out (a 2-px margin stays with the box) */
    const int bx0 = (int)lrint(R->x0 - hg.x0), by0 = (int)lrint(R->y0 - hg.y0);
    float *full = (float *)xmalloc(sizeof(float) * (size_t)n * n);
    cudaMemcpy(full, d_img, sizeof(float) * (size_t)n * n, cudaMemcpyDeviceToHost);
    for (int iy = 0; iy < R->ny; iy++)
        for (int ix = 0; ix < R->nx; ix++) fbp_box[(size_t)iy * R->nx + ix] = full[(size_t)(by0 + iy) * n + bx0 + ix];
    /* the whole slice, box included, is projected: s becomes the full FBP's residual; its smooth part (low-frequency FBP errors
       along long rays) is removed per bin outside, and the box's own FBP projection added back (run) */
    free(full);
    /* its forward projection (the measured model: no blur) subtracted: s holds line integrals in per-pixel units times 2 pi / nbin
       (each bin's weights sum to 2 pi / nbin), so project with that scale */
    float *d_o;
    cudaMalloc((void **)&d_o, sizeof(float) * (size_t)nbin * W);
    const img2 mi = {n, n, hg.x0, hg.y0};
    fp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*g1, mi, d_img, d_o, (float)(2 * M_PI / nbin), 0);
    sub_k<<<nb((long)nbin * W), 256>>>(s, d_o, (long)nbin * W);
    cudaDeviceSynchronize();
    cudaFree(d_o), cudaFree(d_wh), cudaFree(d_hf), cudaFree(d_f), cudaFree(d_z), cudaFree(d_w), cudaFree(d_img);
    hbp_free(h), gfft_free(F), free(th);
}

static void run(void *u, float *d_sino, int nbin, int W, const fbp_geo *G, const fbp_roi *R)
{
    mbir_job *J = (mbir_job *)u;
    const int nx = R->nx, ny = R->ny;
    const long nimg = (long)nx * ny, nray = (long)nbin * W;
    /* projector geometry: plain, and the exposure-sweep model (ns sub-angles across w bins) */
    geo2 g1 = {nullptr, nbin, 1, W, (float)G->c}, gb = {nullptr, nbin, J->ns_blur, W, (float)G->c};
    float *h = (float *)xmalloc(sizeof(float) * 2 * nbin * J->ns_blur);
    for (int b = 0; b < nbin; b++) {
        const double t = G->ph + b * 2 * M_PI / nbin;
        h[2 * b] = (float)cos(t), h[2 * b + 1] = (float)sin(t);
    }
    cudaMalloc((void **)&g1.cs, sizeof(float) * 2 * nbin), cudaMemcpy(g1.cs, h, sizeof(float) * 2 * nbin, cudaMemcpyHostToDevice);
    for (int b = 0; b < nbin; b++)
        for (int k = 0; k < J->ns_blur; k++) {
            const double t = G->ph + (b + J->w * ((k + 0.5) / J->ns_blur - 0.5)) * 2 * M_PI / nbin;
            h[2 * (b * J->ns_blur + k)] = (float)cos(t), h[2 * (b * J->ns_blur + k) + 1] = (float)sin(t);
        }
    cudaMalloc((void **)&gb.cs, sizeof(float) * 2 * nbin * J->ns_blur), cudaMemcpy(gb.cs, h, sizeof(float) * 2 * nbin * J->ns_blur, cudaMemcpyHostToDevice);
    free(h);
    const geo2 *gm = J->ns_blur > 1 ? &gb : &g1;
    const img2 mb = {nx, ny, (float)R->x0, (float)R->y0};
    float *d_x, *d_x2, *d_g, *d_R, *d_C, *d_ax, *d_r, *d_one;
    cudaMalloc((void **)&d_x, sizeof(float) * nimg), cudaMalloc((void **)&d_x2, sizeof(float) * nimg), cudaMalloc((void **)&d_g, sizeof(float) * nimg);
    cudaMalloc((void **)&d_C, sizeof(float) * nimg), cudaMalloc((void **)&d_one, sizeof(float) * (nimg > nray ? nimg : nray));
    cudaMalloc((void **)&d_R, sizeof(float) * nray), cudaMalloc((void **)&d_ax, sizeof(float) * nray), cudaMalloc((void **)&d_r, sizeof(float) * nray);
    float *ones = (float *)xmalloc(sizeof(float) * (nimg > nray ? nimg : nray));
    for (long i = 0; i < (nimg > nray ? nimg : nray); i++) ones[i] = 1;
    cudaMemcpy(d_one, ones, sizeof(float) * (nimg > nray ? nimg : nray), cudaMemcpyHostToDevice);
    free(ones);
    const float sc = (float)(2 * M_PI / nbin);
    /* SIRT weights: R = 1 / (A 1), C = 1 / (A^T 1) */
    fp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, d_one, d_R, 1, 0);
    inv_k<<<nb(nray), 256>>>(d_R, nray);
    cudaMemset(d_C, 0, sizeof(float) * nimg);
    bp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, d_one, d_C, 1);
    inv_k<<<nb(nimg), 256>>>(d_C, nimg);
    float *fbpb = (float *)xmalloc(sizeof(float) * nimg), *hs = (float *)xmalloc(sizeof(float) * nray);
    for (int iz = 0; iz < R->nz; iz++) {
        float *s = d_sino + (size_t)iz * nbin * W;
        double t0 = now_s();
        outside(G, R, s, nbin, W, &g1, fbpb);
        cudaDeviceSynchronize();
        {   /* per bin: the residual's baseline across the box's shadow, linear through the 48 columns on each side, removed */
            float *hr = (float *)xmalloc(sizeof(float) * nray), *hm = (float *)xmalloc(sizeof(float) * nray);
            cudaMemcpy(hr, s, sizeof(float) * nray, cudaMemcpyDeviceToHost), cudaMemcpy(hm, d_R, sizeof(float) * nray, cudaMemcpyDeviceToHost);
            double bl = 0;
            long nbl = 0;
            for (int b = 0; b < nbin; b++) {
                float *r = hr + (size_t)b * W;
                const float *m = hm + (size_t)b * W;
                int j0 = -1, j1 = -1;
                for (int j = 0; j < W; j++)
                    if (m[j] > 0) { if (j0 < 0) j0 = j; j1 = j; }
                if (j0 < 0) continue;
                double a0 = 0, a1 = 0;
                int n0 = 0, n1 = 0;
                for (int j = j0 - 48; j < j0; j++) if (j >= 0) a0 += r[j], n0++;
                for (int j = j1 + 1; j <= j1 + 48; j++) if (j < W) a1 += r[j], n1++;
                const double v0 = n0 ? a0 / n0 : (n1 ? a1 / n1 : 0), v1 = n1 ? a1 / n1 : v0, c0 = j0 - 24.5, c1 = j1 + 24.5;
                for (int j = 0; j < W; j++) {
                    const double t = fmin(fmax((j - c0) / (c1 - c0), 0), 1);
                    r[j] -= (float)(v0 + t * (v1 - v0));
                }
                bl += fabs(v0) + fabs(v1), nbl += 2;
            }
            cudaMemcpy(s, hr, sizeof(float) * nray, cudaMemcpyHostToDevice);
            free(hr), free(hm);
            printf("mbir: slice %d: the full FBP's residual baseline beside the box: mean |.| %.3g (line-integral units x d theta)\n", iz, bl / (nbl ? nbl : 1));
        }
        {   /* the box's own FBP projection added back: s = (residual - baseline) + A fbp_box */
            float *d_fb;
            cudaMalloc((void **)&d_fb, sizeof(float) * nimg);
            cudaMemcpy(d_fb, fbpb, sizeof(float) * nimg, cudaMemcpyHostToDevice);
            fp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, d_fb, s, sc, 1);
            cudaDeviceSynchronize();
            cudaFree(d_fb);
        }
        J->t_outside += now_s() - t0;
        /* the data in plain line-integral units: s / (2 pi / nbin) */
        /* expected noise residual: per ray, var from second differences across bins (white noise: 6 sigma^2), over rays the box meets */
        cudaMemcpy(hs, s, sizeof(float) * nray, cudaMemcpyDeviceToHost);
        float *hR = (float *)xmalloc(sizeof(float) * nray);
        cudaMemcpy(hR, d_R, sizeof(float) * nray, cudaMemcpyDeviceToHost);
        double v2 = 0;
        long nv = 0, nin = 0;
        for (int b = 1; b + 1 < nbin; b++)
            for (int j = 0; j < W; j++) {
                const long i = (long)b * W + j;
                if (hR[i] <= 0) continue;
                const double d = (hs[i - W] - 2 * hs[i] + hs[i + W]) / sc;
                v2 += d * d, nv++;
            }
        for (long i = 0; i < nray; i++) nin += hR[i] > 0;
        free(hR);
        const double sig2 = v2 / (6.0 * (nv ? nv : 1));
        J->target[iz] = sig2 * nin;   /* || y - A x ||^2 at the noise level, over the rays the box meets */
        double best = 1e300;
        t0 = now_s();
        /* the FBP of the box as the start (warm start: SIRT alone moves the low frequencies too slowly), and its residual */
        float *d_f0;
        cudaMalloc((void **)&d_f0, sizeof(float) * nimg);
        cudaMemcpy(d_f0, fbpb, sizeof(float) * nimg, cudaMemcpyHostToDevice);
        {
            fp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, d_f0, d_ax, sc, 0);
            float *hax = (float *)xmalloc(sizeof(float) * nray), *hRR = (float *)xmalloc(sizeof(float) * nray);
            cudaMemcpy(hax, d_ax, sizeof(float) * nray, cudaMemcpyDeviceToHost), cudaMemcpy(hRR, d_R, sizeof(float) * nray, cudaMemcpyDeviceToHost);
            double rr = 0, sy = 0, sa = 0, syy = 0, sya = 0, saa = 0;
            long cnt = 0;
            for (long i = 0; i < nray; i++)
                if (hRR[i] > 0) {
                    const double y = hs[i] / sc, ax = hax[i] / sc;
                    rr += (y - ax) * (y - ax), sy += y, sa += ax, syy += y * y, sya += y * ax, saa += ax * ax, cnt++;
                }
            free(hax), free(hRR);
            J->resid0[iz] = rr;
            printf("mbir: slice %d data vs projection of the box FBP over %ld rays: mean %.4g vs %.4g, rms %.4g vs %.4g, correlation %.4f, "
                   "least-squares scale %.4f\n", iz, cnt, sy / cnt, sa / cnt, sqrt(syy / cnt), sqrt(saa / cnt),
                   (sya / cnt - sy * sa / cnt / cnt) / sqrt((syy / cnt - sy * sy / cnt / cnt) * (saa / cnt - sa * sa / cnt / cnt)), sya / saa);
        }
        /* the TV weight by cross-validation over angles: fit on the even bins only, measure the error on the odd bins' rays (independent
           noise, and unseen); then the chosen weight on all bins */
        float *d_Re;
        cudaMalloc((void **)&d_Re, sizeof(float) * nray);
        {
            float *hRe = (float *)xmalloc(sizeof(float) * nray);
            cudaMemcpy(hRe, d_R, sizeof(float) * nray, cudaMemcpyDeviceToHost);
            for (int b = 1; b < nbin; b += 2) memset(hRe + (size_t)b * W, 0, sizeof(float) * W);
            cudaMemcpy(d_Re, hRe, sizeof(float) * nray, cudaMemcpyHostToDevice);
            free(hRe);
        }
        auto iterate = [&](const float *Rw, double beta) {
            cudaMemcpy(d_x, d_f0, sizeof(float) * nimg, cudaMemcpyDeviceToDevice);
            for (int it = 0; it < J->iters; it++) {
                fp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, d_x, d_ax, sc, 0);
                resid_k<<<nb(nray), 256>>>(s, d_ax, Rw, d_r, nray);
                cudaMemset(d_g, 0, sizeof(float) * nimg);
                bp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, d_r, d_g, 1.0f / sc);
                upd_k<<<nb(nimg), 256>>>(d_x, d_g, d_C, nx, ny, (float)beta, (float)J->eps, d_x2);
                float *t = d_x;
                d_x = d_x2, d_x2 = t;
            }
        };
        auto odd_error = [&](const float *dx) {   /* squared error on the odd bins' box rays, line-integral units */
            fp_k<<<dim3((W + 127) / 128, nbin), 128>>>(*gm, mb, dx, d_ax, sc, 0);
            float *hax = (float *)xmalloc(sizeof(float) * nray), *hRR = (float *)xmalloc(sizeof(float) * nray);
            cudaMemcpy(hax, d_ax, sizeof(float) * nray, cudaMemcpyDeviceToHost), cudaMemcpy(hRR, d_R, sizeof(float) * nray, cudaMemcpyDeviceToHost);
            double rr = 0;
            for (int b = 1; b < nbin; b += 2)
                for (int jj = 0; jj < W; jj++) {
                    const long q = (long)b * W + jj;
                    if (hRR[q] > 0) rr += ((double)hs[q] - hax[q]) * ((double)hs[q] - hax[q]) / ((double)sc * sc);
                }
            free(hax), free(hRR);
            return rr;
        };
        const double e0 = odd_error(d_f0);
        J->resid0[iz] = e0;
        for (int bi = 0; bi < J->nbeta; bi++) {
            iterate(d_Re, J->betas[bi]);
            J->resid[bi][iz] = odd_error(d_x);
            if (J->resid[bi][iz] < best) best = J->resid[bi][iz], J->chosen[iz] = bi;
        }
        iterate(d_R, J->betas[J->chosen[iz]]);
        cudaMemcpy(J->box_mbir + (size_t)iz * nimg, d_x, sizeof(float) * nimg, cudaMemcpyDeviceToHost);
        cudaFree(d_Re);
        cudaFree(d_f0);
        cudaDeviceSynchronize();
        J->t_iter += now_s() - t0;
        memcpy(J->box_fbp + (size_t)iz * nimg, fbpb, sizeof(float) * nimg);
        printf("mbir: slice %d: outside %.1f s, iterations %.1f s; odd-bin error relative to the FBP's:", iz, J->t_outside, J->t_iter);
        for (int bi = 0; bi < J->nbeta; bi++) printf(" beta %.3g: %.4f", J->betas[bi], J->resid[bi][iz] / J->resid0[iz]);
        printf(" -> beta %.3g\n", J->betas[J->chosen[iz]]);
        fflush(stdout);
    }
    free(fbpb), free(hs);
    cudaFree(d_x), cudaFree(d_x2), cudaFree(d_g), cudaFree(d_C), cudaFree(d_one), cudaFree(d_R), cudaFree(d_ax), cudaFree(d_r), cudaFree(g1.cs), cudaFree(gb.cs);
}

static int cmd_mbir(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z0", "nz", "x0", "y0", "nx", "ny", "delta-beta", "usigma", "ucoef", "axis",
                                        "theta", "norm", "iters", "blur", "betas", "noise", "batch", "rows-per-mm", "split", "part", nullptr};
    const opts o = {argc, argv, known};
    const char *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --out PREFIX --z0 Z --nz N --x0 X --y0 Y --nx N --ny N [--iters 30] [--blur W bins] [--betas b1,b2,..]") || !out)
        return 2;
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    fbp_geo G;
    if (rctx_geo(&X, 1, &G)) return 1;
    fbp_roi R = {.Z0 = opt_f(&o, "z0", 0), .nz = (int)opt_i(&o, "nz", 1), .dx = 1, .nx = (int)opt_i(&o, "nx", 256), .ny = (int)opt_i(&o, "ny", 256)};
    R.x0 = opt_f(&o, "x0", 0), R.y0 = opt_f(&o, "y0", 0);
    mbir_job J = {.iters = (int)opt_i(&o, "iters", 30), .w = (float)opt_f(&o, "blur", 0)};
    J.ns_blur = J.w > 0 ? 3 : 1;
    /* TV weights in units of the voxel noise (the even / odd split noise of this pipeline, 0.00655 1/cm, per pixel) */
    const double sx = opt_f(&o, "noise", 0.00655) * X.A.p[0].pix_um * 1e-4;
    J.eps = 0.1 * sx;
    const char *bs = opt_s(&o, "betas", "0,0.3,1,3");
    for (const char *p = bs; *p && J.nbeta < 8;) {
        J.betas[J.nbeta++] = atof(p) * sx;
        const char *c = strchr(p, ',');
        if (!c) break;
        p = c + 1;
    }
    const size_t nv = (size_t)R.nz * R.ny * R.nx;
    J.box_mbir = (float *)xcalloc(nv, sizeof(float)), J.box_fbp = (float *)xcalloc(nv, sizeof(float));
    float *vol = (float *)xmalloc(sizeof(float) * nv);
    const rbox_opt bo = {.gpu = 1, .batch = (int)opt_i(&o, "batch", 16), .bp = 3, .verbose = 1, .sino = run, .u = &J};
    rbox_stat st = {0};
    const double t0 = now_s();
    int rc = rctx_box(&X, &G, &R, &bo, vol, &st);
    const double el = now_s() - t0;
    if (!rc) {
        const float scale = (float)(1e4 / X.A.p[0].pix_um);
        for (size_t i = 0; i < nv; i++) J.box_mbir[i] *= scale, J.box_fbp[i] *= scale;
        char p[1200];
        snprintf(p, sizeof p, "%s_mbir.f32", out), rc |= write_all(p, J.box_mbir, nv * 4);
        snprintf(p, sizeof p, "%s_fbp.f32", out), rc |= write_all(p, J.box_fbp, nv * 4);
        printf("mbir: %d x %d x %d: sinograms (decode + device pipeline) %.1f s, outside FBP + projection %.1f s, iterations (%d weights x %d) %.1f s; total %.1f s\n",
               R.nz, R.ny, R.nx, el - st.seconds + st.seconds - J.t_outside - J.t_iter, J.t_outside, J.nbeta, J.iters, J.t_iter, el);
    }
    free(vol), free(J.box_mbir), free(J.box_fbp), fbp_free(&G), rctx_free(&X);
    return rc != 0;
}
RECON_CMD(mbir, cmd_mbir, "iterative reconstruction of a box (SIRT + TV, discrepancy-chosen weight; stage A): mbir --scroll --calib --out PREFIX --z0 --nz --x0 --y0 --nx --ny [--blur W]");

/* recon reproj: the held-out-view reprojection metric (after nanorecon's withheld-ray term, github giorgioangel/nanorecon, MIT).
   1. --dump PREFIX: the stage-A sinograms (gpipe mode 3: every turn's frames merged into one parallel-beam row per angular bin) of
      the box's slices, every bin: PREFIX.f32 (nz x nbin x W, line integrals per pixel x 2 pi / nbin) and PREFIX.txt (nbin W c ph nz);
      with --delta-beta 0 they are the measured line integrals, no phase retrieval: the common reference of every variant.
      Dump it with --split 2 --part 1 (the held-out half): with split 1 the rolling shutter shares each frame's rows between
      adjacent bins, so the held-out rows carried noise of the frames the part-0 reconstruction used (1756p: top band -0.096 -> -0.057).
   2. --img F.f32 --ref PREFIX --x0 --y0 --nx --ny --nz: a full-slice reconstruction of the same slices made from the bins
      b mod split = part only (vol --split 2 --part 0 --f32), forward projected at the other bins (every --every K-th of them), each
      ray averaged over the exposure's sweep (--theta bins, three sub-angles) inside the circle of radius c - 4: --out OUT.f32 (nz x nsel x
      W) and OUT.txt (the bins). tools/qual/reproj.py correlates them with the reference's rows in frequency bands. */
typedef struct { float *h; long n; int nb, W; } dump_job;
static void dump_run(void *u, float *d_sino, int nbin, int W, const fbp_geo *G, const fbp_roi *R)
{
    dump_job *J = (dump_job *)u;
    J->n = (long)R->nz * nbin * W, J->nb = nbin, J->W = W;
    J->h = (float *)xmalloc(sizeof(float) * J->n);
    cudaMemcpy(J->h, d_sino, sizeof(float) * J->n, cudaMemcpyDeviceToHost);
    (void)G;
}
__global__ void circ_k(float *im, int nx, int ny, float x0, float y0, float r2)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)nx * ny) return;
    const float x = x0 + (float)(i % nx), y = y0 + (float)(i / nx);
    if (x * x + y * y > r2) im[i] = 0;
}
static int cmd_reproj(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z0", "nz", "x0", "y0", "nx", "ny", "delta-beta", "usigma", "ucoef", "axis",
                                        "theta", "norm", "batch", "rows-per-mm", "dump", "img", "ref", "split", "part", "every", "flipy", "row-time", "vinterp", "mtf", nullptr};
    const opts o = {argc, argv, known};
    const char *dump = opt_s(&o, "dump", nullptr), *img = opt_s(&o, "img", nullptr), *ref = opt_s(&o, "ref", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--dump PREFIX --scroll DIR --calib FILE --z0 Z --nz N [--delta-beta 0] | --img F.f32 --ref PREFIX --out OUT --x0 --y0 --nx --ny --nz [--split 2 --part 0] [--every 4] [--theta 0.909]"))
        return 2;
    if (dump) {
        rctx X;
        if (rctx_open(&X, &o)) return 1;
        fbp_geo G;
        if (rctx_geo(&X, 1, &G)) return 1;
        fbp_roi R = {.Z0 = opt_f(&o, "z0", 0), .nz = (int)opt_i(&o, "nz", 1), .dx = 1, .nx = 64, .ny = 64};
        R.x0 = -32, R.y0 = -32;
        dump_job J = {0};
        float *vol = (float *)xmalloc(sizeof(float) * (size_t)R.nz * 64 * 64);
        const rbox_opt bo = {.gpu = 1, .batch = (int)opt_i(&o, "batch", 16), .bp = 3, .verbose = 1, .sino = dump_run, .u = &J};
        rbox_stat st = {0};
        int rc = rctx_box(&X, &G, &R, &bo, vol, &st);
        if (!rc && J.h) {
            char p[1200];
            snprintf(p, sizeof p, "%s.f32", dump), rc |= write_all(p, J.h, (size_t)J.n * 4);
            snprintf(p, sizeof p, "%s.txt", dump);
            FILE *f = fopen(p, "w");
            if (f) fprintf(f, "%d %d %.9g %.9g %d %.9g\n", J.nb, J.W, G.c, G.ph, R.nz, X.A.p[0].pix_um), fclose(f);
            printf("reproj: dumped %d slices x %d bins x %d columns (geometry: %d bins)\n", R.nz, J.nb, J.W, G.nbin);
        }
        free(vol), free(J.h), fbp_free(&G), rctx_free(&X);
        return rc != 0;
    }
    if (!img || !ref || !out) return 2;
    char p[1200];
    snprintf(p, sizeof p, "%s.txt", ref);
    FILE *f = fopen(p, "r");
    int nbin = 0, nzr = 0;
    long W = 0;
    double c = 0, ph = 0, pix = 0;
    if (!f || fscanf(f, "%d %ld %lf %lf %d %lf", &nbin, &W, &c, &ph, &nzr, &pix) != 6) return fprintf(stderr, "reproj: cannot read %s\n", p), 1;
    fclose(f);
    const int nx = (int)opt_i(&o, "nx", 0), ny = (int)opt_i(&o, "ny", 0), nz = (int)opt_i(&o, "nz", 1), split = (int)opt_i(&o, "split", 2),
              part = (int)opt_i(&o, "part", 0), every = (int)opt_i(&o, "every", 4), flipy = (int)opt_i(&o, "flipy", 0);
    const float x0 = (float)opt_f(&o, "x0", 0), y0 = (float)opt_f(&o, "y0", 0), w = (float)opt_f(&o, "theta", 0.909);
    int nsel = 0;
    int *sel = (int *)xmalloc(sizeof(int) * nbin);
    for (int b = 0, k = 0; b < nbin; b++)
        if (b % split != part && k++ % every == 0) sel[nsel++] = b;
    const int ns = w > 0 ? 3 : 1;
    float *h = (float *)xmalloc(sizeof(float) * 2 * nsel * ns);
    for (int i = 0; i < nsel; i++)
        for (int k = 0; k < ns; k++) {
            const double t = ph + (sel[i] + (ns > 1 ? w * ((k + 0.5) / ns - 0.5) : 0)) * 2 * M_PI / nbin;
            h[2 * (i * ns + k)] = (float)cos(t), h[2 * (i * ns + k) + 1] = (float)sin(t);
        }
    geo2 g = {nullptr, nsel, ns, (int)W, (float)c};
    cudaMalloc((void **)&g.cs, sizeof(float) * 2 * nsel * ns), cudaMemcpy(g.cs, h, sizeof(float) * 2 * nsel * ns, cudaMemcpyHostToDevice);
    free(h);
    const long npx = (long)nx * ny, nr = (long)nsel * W;
    float *him = (float *)xmalloc(sizeof(float) * npx), *hp = (float *)xmalloc(sizeof(float) * nr), *d_im, *d_o;
    cudaMalloc((void **)&d_im, sizeof(float) * npx), cudaMalloc((void **)&d_o, sizeof(float) * nr);
    FILE *fi = fopen(img, "rb");
    snprintf(p, sizeof p, "%s.f32", out);
    FILE *fo = fopen(p, "wb");
    if (!fi || !fo) return fprintf(stderr, "reproj: cannot open %s or %s\n", img, p), 1;
    const float back = (float)(pix * 1e-4 / split);   /* 1/cm (vol's split output: x split) -> per pixel */
    int rc = 0;
    const img2 m = {nx, ny, x0, y0};
    for (int iz = 0; iz < nz && !rc; iz++) {
        if (fread(him, sizeof(float), npx, fi) != (size_t)npx) { rc = 1; break; }
        if (flipy)
            for (int iy = 0; iy < ny / 2; iy++)
                for (int ix = 0; ix < nx; ix++) {
                    const float t = him[(long)iy * nx + ix];
                    him[(long)iy * nx + ix] = him[(long)(ny - 1 - iy) * nx + ix], him[(long)(ny - 1 - iy) * nx + ix] = t;
                }
        for (long i = 0; i < npx; i++) him[i] *= back;
        cudaMemcpy(d_im, him, sizeof(float) * npx, cudaMemcpyHostToDevice);
        circ_k<<<nb(npx), 256>>>(d_im, nx, ny, x0, y0, (float)((c - 4) * (c - 4)));
        fp_k<<<dim3((unsigned)((W + 127) / 128), nsel), 128>>>(g, m, d_im, d_o, (float)(2 * M_PI / nbin), 0);
        cudaMemcpy(hp, d_o, sizeof(float) * nr, cudaMemcpyDeviceToHost);
        rc |= fwrite(hp, sizeof(float), nr, fo) != (size_t)nr;
    }
    fclose(fi), rc |= fclose(fo) != 0;
    snprintf(p, sizeof p, "%s.txt", out);
    f = fopen(p, "w");
    if (f) {
        fprintf(f, "%d %ld %d\n", nsel, W, nz);
        for (int i = 0; i < nsel; i++) fprintf(f, "%d\n", sel[i]);
        fclose(f);
    }
    printf("reproj: %d slices, %d held-out bins (b mod %d != %d, every %d), %ld columns: %s\n", nz, nsel, split, part, every, W, rc ? "failed" : "written");
    cudaFree(d_im), cudaFree(d_o), cudaFree(g.cs), free(him), free(hp), free(sel);
    return rc != 0;
}
RECON_CMD(reproj, cmd_reproj, "held-out-view reprojection metric: reproj --dump PREFIX (stage-A sinograms) | --img F.f32 --ref PREFIX --out OUT (projections at the held-out bins)");
