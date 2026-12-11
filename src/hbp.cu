#include "hbp.h"
#include "fbp.h"
#include "fft.h"
#include "recon.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct hbp {
    hbp_geo g;
    int T, D, PG, L, ntx, nty, chunk;
    float os;   /* window samples per detector column */   /* chunk: tiles per pass (the group rows of a pass fit the buffer) */
    float *d_cs, *d_gcs, *d_dec;   /* per row (cos, sin, u0, 0); per group (cos, sin); group rows: tiles x PG x L */
};

/* Keys cubic (a = -0.5) through p0..p3 at t in [0, 1) between p1 and p2 */
__device__ __forceinline__ float keys(float p0, float p1, float p2, float p3, float t)
{
    return p1 + 0.5f * t * (p2 - p0 + t * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3 + t * (3.0f * (p1 - p2) + p3 - p0)));
}
__device__ __forceinline__ float rowat(const float *__restrict__ r, int Wo, float U, int interp)
{
    if (!(U >= 0.0f && U < (float)(Wo - 1))) return 0.0f;
    const int i = (int)U;
    const float t = U - i, a = __ldg(r + i), b = __ldg(r + i + 1);
    if (interp && i >= 1 && i + 2 < Wo) return keys(__ldg(r + i - 1), a, b, __ldg(r + i + 2), t);
    return a + t * (b - a);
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

enum { HB_A = 16, HB_LMAX = 384 };   /* groups per shared-memory chunk; the longest window */
/* tile backprojection: block per tile, 32 x 8 threads, each thread T / 8 rows of the tile; group rows staged in shared memory */
__global__ void tile_k(hbp_geo g, int T, int PG, int L, float os, int ntx, int t0, const float *__restrict__ dec, const float2 *__restrict__ gcs, float *__restrict__ out)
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
                for (int a = 0; a < na; a++) {
                    const float u = h + ox * sc[a].x + oy * sc[a].y;
                    const int i = (int)u;
                    const float t = u - i, *r = sh + a * L;
                    if (g.interp && i >= 1 && i + 2 < L) s += keys(r[i - 1], r[i], r[i + 1], r[i + 2], t);
                    else s += r[i] + t * (r[i + 1] - r[i]);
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

hbp *hbp_new(const hbp_geo *g, const double *th, const double *u0, int T, double err, double os)
{
    if (T < 8 || T > 64 || (T > 32 && T % 32) || g->P < 2) return fprintf(stderr, "hbp: tile %d unsupported (8..32, or 64)\n", T), nullptr;
    hbp *h = (hbp *)xcalloc(1, sizeof *h);
    h->g = *g, h->T = T;
    h->os = (float)(os > 0 ? os : 1);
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
    const size_t nd = per * h->chunk;
    if (cudaMalloc((void **)&h->d_cs, sizeof(float) * 4 * g->P) || cudaMalloc((void **)&h->d_gcs, sizeof(float) * 2 * h->PG) ||
        cudaMalloc((void **)&h->d_dec, sizeof(float) * nd)) {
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
    cudaFree(h->d_cs), cudaFree(h->d_gcs), cudaFree(h->d_dec);
    free(h);
}

int hbp_groups(const hbp *h) { return h->D; }

void hbp_run(hbp *h, const float *sino, float *out)
{
    const int nt = h->ntx * h->nty;
    for (int t0 = 0; t0 < nt; t0 += h->chunk) {
        const int n = nt - t0 < h->chunk ? nt - t0 : h->chunk;
        const dim3 b1 = {128, 1, 1}, g1 = {(unsigned)((h->L + 127) / 128), (unsigned)h->PG, (unsigned)n};
        decim_k<<<g1, b1>>>(h->g, h->T, h->D, h->PG, h->L, h->os, h->ntx, t0, sino, (const float4 *)h->d_cs, h->d_dec);
        const dim3 b2 = {32, 8, 1}, g2 = {(unsigned)n, 1, 1};
        tile_k<<<g2, b2>>>(h->g, h->T, h->PG, h->L, h->os, h->ntx, t0, h->d_dec, (const float2 *)h->d_gcs, out);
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
    bad |= cudaGetLastError() != cudaSuccess;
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
