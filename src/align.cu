/* recon aligncheck: per-angle consistency of the raw sinograms (gpipe mode 3, the helix merged into angular bins per slice), the
   Helgason-Ludwig moments of a parallel-beam sinogram: each bin's mass (sum over the stitched detector: constant over angle for a
   consistent scan) and centre of mass (a sinusoid in the angle, c + a cos t + b sin t). The residuals from the fit are what a
   per-angle correction (shift, beam level) could remove: their rms in pixels, and how much of them two slices far apart share (motion
   and beam errors are common to the frames both see; noise is not). Writes PREFIX_com.f32 (nz x nbin residuals, px) and
   PREFIX_mass.f32 (nz x nbin, relative), and slice 0's raw sinogram and the half-acquisition weights (PREFIX_sino.f32, nbin x W;
   PREFIX_wh.f32) for tools/qual/hl.py and ov.py. Caveat: with half acquisition a single bin sees only part of the object, so the
   per-bin mass and COM printed here are not the HL moments; hl.py pairs bins t and t + pi, and ov.py measures the pair's relative
   shift in the overlap about the axis, free of level errors (the COM of an offset detector moves ~1 px per 1e-3 level). Evaluation only. */
#include "fbp.h"
#include "rctx.h"
#include "recon.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float *com, *mass, *sino, *wh; int nz, nbin, W; double ph, c; } al_job;

static void al_run(void *u, float *d_sino, int nbin, int W, const fbp_geo *G, const fbp_roi *R)
{
    al_job *J = (al_job *)u;
    J->nz = R->nz, J->nbin = nbin, J->ph = G->ph, J->W = W, J->c = G->c;
    J->sino = (float *)xmalloc(sizeof(float) * (size_t)nbin * W), J->wh = (float *)xmalloc(sizeof(float) * W);
    memcpy(J->wh, G->wh, sizeof(float) * W);
    J->com = (float *)xmalloc(sizeof(float) * (size_t)R->nz * nbin), J->mass = (float *)xmalloc(sizeof(float) * (size_t)R->nz * nbin);
    float *h = (float *)xmalloc(sizeof(float) * (size_t)nbin * W);
    double *cm = (double *)xmalloc(sizeof(double) * nbin), *ms = (double *)xmalloc(sizeof(double) * nbin);
    for (int iz = 0; iz < R->nz; iz++) {
        cudaMemcpy(h, d_sino + (size_t)iz * nbin * W, sizeof(float) * (size_t)nbin * W, cudaMemcpyDeviceToHost);
        if (iz == 0) memcpy(J->sino, h, sizeof(float) * (size_t)nbin * W);
        double mm = 0;
        for (int b = 0; b < nbin; b++) {
            double s = 0, su = 0;
            for (int j = 0; j < W; j++) s += h[(size_t)b * W + j], su += (double)j * h[(size_t)b * W + j];
            ms[b] = s, cm[b] = s != 0 ? su / s : 0, mm += s / nbin;
        }
        /* least squares c + a cos t + b sin t */
        double A[3][4] = {{0}};
        for (int b = 0; b < nbin; b++) {
            const double t = G->ph + b * 2 * M_PI / nbin, f[3] = {1, cos(t), sin(t)};
            for (int i = 0; i < 3; i++) {
                for (int k = 0; k < 3; k++) A[i][k] += f[i] * f[k];
                A[i][3] += f[i] * cm[b];
            }
        }
        for (int i = 0; i < 3; i++)
            for (int r = 0; r < 3; r++)
                if (r != i) {
                    const double q = A[r][i] / A[i][i];
                    for (int k = 0; k < 4; k++) A[r][k] -= q * A[i][k];
                }
        const double c0 = A[0][3] / A[0][0], ca = A[1][3] / A[1][1], cb = A[2][3] / A[2][2];
        double rr = 0, rm = 0;
        for (int b = 0; b < nbin; b++) {
            const double t = G->ph + b * 2 * M_PI / nbin, r = cm[b] - (c0 + ca * cos(t) + cb * sin(t)), m = ms[b] / mm - 1;
            J->com[(size_t)iz * nbin + b] = (float)r, J->mass[(size_t)iz * nbin + b] = (float)m;
            rr += r * r, rm += m * m;
        }
        printf("aligncheck: slice %d: centre of mass %.2f + %.2f cos + %.2f sin px; residual rms %.4f px; mass rms %.5f\n", iz, c0, ca, cb,
               sqrt(rr / nbin), sqrt(rm / nbin));
    }
    free(h), free(cm), free(ms);
}

static int cmd_aligncheck(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "cache", "calib", "out", "z0", "nz", "delta-beta", "usigma", "ucoef", "axis", "theta", "norm", "air0", "air1",
                                        "batch", "rows-per-mm", "split", "part", nullptr};
    const opts o = {argc, argv, known};
    const char *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--scroll DIR --calib FILE --out PREFIX --z0 Z --nz N") || !out) return 2;
    rctx X;
    if (rctx_open(&X, &o)) return 1;
    fbp_geo G;
    if (rctx_geo(&X, 1, &G)) return 1;
    /* a small box: only the sinograms matter (bp 3 hands them over before any backprojection) */
    fbp_roi R = {.Z0 = opt_f(&o, "z0", 0), .nz = (int)opt_i(&o, "nz", 8), .dx = 1, .nx = 16, .ny = 16};
    al_job J = {0};
    float *vol = (float *)xmalloc(sizeof(float) * (size_t)R.nz * 16 * 16);
    const rbox_opt bo = {.gpu = 1, .batch = (int)opt_i(&o, "batch", 16), .bp = 3, .verbose = 1, .sino = al_run, .u = &J};
    rbox_stat st = {0};
    int rc = rctx_box(&X, &G, &R, &bo, vol, &st);
    if (!rc && J.com) {
        char p[1200];
        snprintf(p, sizeof p, "%s_com.f32", out), rc |= write_all(p, J.com, sizeof(float) * (size_t)J.nz * J.nbin);
        snprintf(p, sizeof p, "%s_mass.f32", out), rc |= write_all(p, J.mass, sizeof(float) * (size_t)J.nz * J.nbin);
        /* slice 0's raw sinogram (nbin x W) and the half-acquisition weights, for offline moment fits (beam hardening) */
        snprintf(p, sizeof p, "%s_sino.f32", out), rc |= write_all(p, J.sino, sizeof(float) * (size_t)J.nbin * J.W);
        snprintf(p, sizeof p, "%s_wh.f32", out), rc |= write_all(p, J.wh, sizeof(float) * J.W);
        printf("aligncheck: sinogram %d bins x %d columns, axis c %.3f, ph %.6f\n", J.nbin, J.W, J.c, J.ph);
        if (J.nz > 1) {   /* what the first and last slice share */
            const float *a = J.com, *b = J.com + (size_t)(J.nz - 1) * J.nbin, *ma = J.mass, *mb = J.mass + (size_t)(J.nz - 1) * J.nbin;
            double sab = 0, saa = 0, sbb = 0, tab = 0, taa = 0, tbb = 0;
            for (int i = 0; i < J.nbin; i++)
                sab += a[i] * b[i], saa += a[i] * a[i], sbb += b[i] * b[i], tab += ma[i] * mb[i], taa += ma[i] * ma[i], tbb += mb[i] * mb[i];
            printf("aligncheck: %d bins; slices 0 and %d share: centre-of-mass residual corr %.3f, mass corr %.3f\n", J.nbin, J.nz - 1,
                   sab / sqrt(saa * sbb + 1e-30), tab / sqrt(taa * tbb + 1e-30));
        }
    }
    free(vol), free(J.com), free(J.mass), free(J.sino), free(J.wh), fbp_free(&G), rctx_free(&X);
    return rc != 0;
}
RECON_CMD(aligncheck, cmd_aligncheck, "per-angle sinogram consistency (mass, centre of mass vs a sinusoid): aligncheck --scroll --calib --out PREFIX --z0 Z --nz N");
