#include "bp.h"
#include "recon.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct bpg {
    int nz, ny, nx, Wo, cap, nbuf;
    double u0, x0, y0, dx;          /* c + uoff, the box origin and step */
    pthread_mutex_t mu, dev;        /* the pool; the device */
    pthread_cond_t cv;
    bpg_batch *b;
    int *freeb, nfree;
    float *d_rows, *d_ang, *d_vol;
    uint8_t *d_use;
    int err;
};

static int ck(cudaError_t e, const char *what)
{
    if (e == cudaSuccess) return 0;
    fprintf(stderr, "bp: %s: %s\n", what, cudaGetErrorString(e));
    return -1;
}

int bpg_ok(void)
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* thread per voxel (ix, iy) of slice iz: the sum over the batch's frames of the row at U(ix, iy), linear in U (fbp_bp_slice) */
__global__ void bp_k(const float *__restrict__ rows, const uint8_t *__restrict__ use, const float *__restrict__ ang, int n, int nz,
                     int ny, int nx, int Wo, float *__restrict__ vol)
{
    const int ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y * blockDim.y + threadIdx.y, iz = blockIdx.z;
    if (ix >= nx || iy >= ny) return;
    const size_t rl = (size_t)Wo + 1;
    float acc = 0;
    for (int f = 0; f < n; f++) {
        if (!__ldg(use + (size_t)f * nz + iz)) continue;
        const float U = __ldg(ang + 3 * f) + ix * __ldg(ang + 3 * f + 1) + iy * __ldg(ang + 3 * f + 2);
        if (!(U >= 0.0f && U < (float)(Wo - 1))) continue;
        const int i = (int)U;
        const float t = U - i;
        const float *r = rows + ((size_t)f * nz + iz) * rl;
        const float a = __ldg(r + i), b = __ldg(r + i + 1);
        acc += a + t * (b - a);
    }
    vol[((size_t)iz * ny + iy) * nx + ix] += acc;
}

bpg *bpg_new(const fbp_geo *G, const fbp_roi *R, int cap, int nbuf)
{
    if (!bpg_ok()) return fprintf(stderr, "bp: no CUDA device\n"), nullptr;
    bpg *B = xcalloc(1, sizeof *B);
    B->nz = R->nz, B->ny = R->ny, B->nx = R->nx, B->Wo = G->Wo, B->cap = cap, B->nbuf = nbuf;
    B->u0 = G->c + G->uoff, B->x0 = R->x0, B->y0 = R->y0, B->dx = R->dx;
    pthread_mutex_init(&B->mu, nullptr), pthread_mutex_init(&B->dev, nullptr), pthread_cond_init(&B->cv, nullptr);
    const size_t rl = (size_t)B->Wo + 1, nrow = (size_t)cap * B->nz, vox = (size_t)B->nz * B->ny * B->nx;
    int bad = ck(cudaMalloc((void **)&B->d_rows, sizeof(float) * nrow * rl), "device rows") ||
              ck(cudaMalloc((void **)&B->d_use, nrow), "device flags") || ck(cudaMalloc((void **)&B->d_ang, sizeof(float) * 3 * cap), "device angles") ||
              ck(cudaMalloc((void **)&B->d_vol, sizeof(float) * vox), "device box") || ck(cudaMemset(B->d_vol, 0, sizeof(float) * vox), "zero box");
    B->b = xcalloc((size_t)nbuf, sizeof *B->b), B->freeb = xmalloc(sizeof(int) * (size_t)nbuf);
    for (int i = 0; i < nbuf && !bad; i++) {
        bpg_batch *b = &B->b[i];
        b->cap = cap;
        bad = ck(cudaMallocHost((void **)&b->rows, sizeof(float) * nrow * rl), "pinned rows") ||
              ck(cudaMallocHost((void **)&b->use, nrow), "pinned flags") || ck(cudaMallocHost((void **)&b->ang, sizeof(float) * 3 * cap), "pinned angles");
        B->freeb[B->nfree++] = i;
    }
    if (bad) return bpg_free(B), nullptr;
    return B;
}

bpg_batch *bpg_take(bpg *B)
{
    pthread_mutex_lock(&B->mu);
    while (!B->nfree) pthread_cond_wait(&B->cv, &B->mu);
    bpg_batch *b = &B->b[B->freeb[--B->nfree]];
    pthread_mutex_unlock(&B->mu);
    return b;
}

void bpg_give(bpg *B, bpg_batch *b)
{
    pthread_mutex_lock(&B->mu);
    B->freeb[B->nfree++] = (int)(b - B->b);
    pthread_cond_signal(&B->cv);
    pthread_mutex_unlock(&B->mu);
}

void bpg_flush(bpg *B, bpg_batch *b)
{
    if (!b->n) return;
    const size_t rl = (size_t)B->Wo + 1, nrow = (size_t)b->n * B->nz;
    pthread_mutex_lock(&B->dev);
    int bad = ck(cudaMemcpy(B->d_rows, b->rows, sizeof(float) * nrow * rl, cudaMemcpyHostToDevice), "upload rows") ||
              ck(cudaMemcpy(B->d_use, b->use, nrow, cudaMemcpyHostToDevice), "upload flags") ||
              ck(cudaMemcpy(B->d_ang, b->ang, sizeof(float) * 3 * b->n, cudaMemcpyHostToDevice), "upload angles");
    if (!bad) {
        const dim3 blk = {32, 8, 1}, grd = {(unsigned)((B->nx + 31) / 32), (unsigned)((B->ny + 7) / 8), (unsigned)B->nz};
        bp_k<<<grd, blk>>>(B->d_rows, B->d_use, B->d_ang, b->n, B->nz, B->ny, B->nx, B->Wo, B->d_vol);
        bad = ck(cudaGetLastError(), "backprojection kernel");
    }
    B->err |= bad;
    pthread_mutex_unlock(&B->dev);
    b->n = 0;
}

float *bpg_frame(bpg *B, bpg_batch *b, double th, uint8_t **use)
{
    if (b->n == b->cap) bpg_flush(B, b);
    const int f = b->n++;
    const double cs = cos(th), sn = sin(th);
    b->ang[3 * f] = (float)(B->u0 + B->x0 * cs + B->y0 * sn), b->ang[3 * f + 1] = (float)(B->dx * cs), b->ang[3 * f + 2] = (float)(B->dx * sn);
    *use = b->use + (size_t)f * B->nz;
    memset(*use, 0, (size_t)B->nz);
    return b->rows + (size_t)f * B->nz * (B->Wo + 1);
}

int bpg_read(bpg *B, float *vol)
{
    for (int i = 0; i < B->nbuf; i++) bpg_flush(B, &B->b[i]);
    pthread_mutex_lock(&B->dev);
    int bad = ck(cudaDeviceSynchronize(), "backprojection") ||
              ck(cudaMemcpy(vol, B->d_vol, sizeof(float) * B->nz * B->ny * B->nx, cudaMemcpyDeviceToHost), "download box");
    pthread_mutex_unlock(&B->dev);
    return bad || B->err;
}

void bpg_free(bpg *B)
{
    if (!B) return;
    for (int i = 0; i < B->nbuf && B->b; i++) cudaFreeHost(B->b[i].rows), cudaFreeHost(B->b[i].use), cudaFreeHost(B->b[i].ang);
    cudaFree(B->d_rows), cudaFree(B->d_use), cudaFree(B->d_ang), cudaFree(B->d_vol);
    free(B->b), free(B->freeb), free(B);
}

/* the device's sum over frames against fbp_bp_slice's, on random rows, angles and use flags (a box that some lines miss) */
static int test_bp_gpu(void)
{
    if (!bpg_ok()) return printf("bp_gpu: no CUDA device\n"), RECON_SKIP;
    fbp_geo G = {.c = 151.3, .Wo = 301, .uoff = 2};
    const fbp_roi R = {.Z0 = 0, .x0 = -70.2, .y0 = -40.7, .dx = 1.3, .nz = 3, .ny = 70, .nx = 130};
    const int nf = 77, rl = G.Wo + 1;
    const size_t vox = (size_t)R.nz * R.ny * R.nx;
    float *cpu = xcalloc(vox, sizeof(float)), *gpu = xmalloc(sizeof(float) * vox), *row = xmalloc(sizeof(float) * rl);
    bpg *B = bpg_new(&G, &R, 8, 2);
    if (!B) return 1;
    uint64_t s = 7;
    double mag = 0;
    for (int f = 0; f < nf; f++) {
        bpg_batch *b = bpg_take(B);
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double th = (s >> 11) * (2 * M_PI / 9007199254740992.0);
        uint8_t *use;
        float *r = bpg_frame(B, b, th, &use);
        for (int iz = 0; iz < R.nz; iz++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            use[iz] = (s >> 60) != 0;
            for (int j = 0; j < G.Wo; j++) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                row[j] = (float)((s >> 40) / 16777216.0 - 0.5);
            }
            row[G.Wo] = row[G.Wo - 1];
            memcpy(r + (size_t)iz * rl, row, sizeof(float) * rl);
            if (use[iz]) fbp_bp_slice(&G, &R, th, row, cpu + (size_t)iz * R.ny * R.nx);
        }
        bpg_give(B, b);
    }
    int bad = bpg_read(B, gpu);
    double worst = 0, sum = 0;
    for (size_t v = 0; v < vox; v++) worst = fmax(worst, fabs(cpu[v] - gpu[v])), sum += fabs(cpu[v] - gpu[v]), mag = fmax(mag, fabs(cpu[v]));
    printf("bp_gpu: %d frames into %d x %d x %d: max |gpu - cpu| %.3g, mean %.3g (largest voxel %.3g)\n", nf, R.nz, R.ny, R.nx, worst, sum / vox, mag);
    bad |= !(worst < 1e-3 * mag);   /* float U (vs a double origin per line on the CPU) moves the interpolation by ~1e-4 px */
    bpg_free(B), free(cpu), free(gpu), free(row);
    return bad;
}
RECON_TEST(bp_gpu);

/* recon bpbench: device backprojection rate on random rows (a box of --nz x --n x --n, --frames frames, batches of --batch) */
static int cmd_bpbench(int argc, char **argv)
{
    static const char *const known[] = {"nz", "n", "frames", "batch", "wo", nullptr};
    const opts o = {argc, argv, known};
    if (opt_check(&o, "[--nz 128 --n 512 --frames 512 --batch 16 --wo 8851]")) return 2;
    const int n = (int)opt_i(&o, "n", 512), nfr = (int)opt_i(&o, "frames", 512);
    fbp_geo G = {.c = 4423.5, .Wo = (int)opt_i(&o, "wo", 8851), .uoff = 4};
    const fbp_roi R = {.x0 = -584, .y0 = -311, .dx = 1, .nz = (int)opt_i(&o, "nz", 128), .ny = n, .nx = n};
    bpg *B = bpg_new(&G, &R, (int)opt_i(&o, "batch", 16), 1);
    if (!B) return 1;
    bpg_batch *b = bpg_take(B);
    for (int i = 0; i < b->cap; i++) {   /* fill every slot once; later frames reuse the contents */
        uint8_t *use;
        float *r = bpg_frame(B, b, 0, &use);
        for (size_t j = 0; j < (size_t)R.nz * (G.Wo + 1); j++) r[j] = (float)(j % 977) * 1e-3f;
        memset(use, 1, (size_t)R.nz);
    }
    b->n = 0;
    float *vol = xmalloc(sizeof(float) * R.nz * n * n);
    double t0 = now_s(), tu = 0;
    for (int f = 0; f < nfr; f++) {
        uint8_t *use;
        if (b->n == b->cap) {
            const double a = now_s();
            bpg_flush(B, b);
            tu += now_s() - a;
        }
        bpg_frame(B, b, 0.0123 * f, &use);
        memset(use, 1, (size_t)R.nz);
    }
    bpg_give(B, b);
    const int rc = bpg_read(B, vol);
    const double el = now_s() - t0;
    printf("bpbench: %d frames into %d x %d x %d in %.3f s: %.3g voxel updates/s, %.1f frames/s (flush calls %.3f s)\n", nfr, R.nz, n, n, el,
           (double)nfr * R.nz * n * n / el, nfr / el, tu);
    bpg_free(B), free(vol);
    return rc;
}
RECON_CMD(bpbench, cmd_bpbench, "device backprojection rate: bpbench [--nz 128 --n 512 --frames 512 --batch 16]");
