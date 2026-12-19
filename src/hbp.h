#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
/* Backprojection of one slice from a regular sinogram on the device, direct or two-level (tiled, angle groups).

   Sinogram: P rows of Wo floats (filtered and weighted), row i at angle th_i; a point (x, y) of the slice is seen at column
   U = u0 + x cos th_i + y sin th_i, linear interpolation, 0 outside [0, Wo - 1). The slice: x = x0 + ix dx, y = y0 + iy dx.

   Two-level: the slice is cut into T x T tiles. For each tile and each group of D consecutive angles, the rows are shifted so the
   tile centre falls on one column and summed over a window of L columns (L covers the tile's diagonal); the tile is then
   backprojected from those P / D group rows at the groups' mean angles. A point at distance r from its tile centre lands within
   r |th_i - th_group| of where the direct sum puts it: D is the largest group that keeps this under err pixels at the tile corner.
   Work per slice: ~ N^2 P (sqrt(2) dx / T + 1 / D) against N^2 P direct. */
typedef struct {
    int P, Wo;
    float u0, x0, y0, dx;
    int nx, ny;
    int interp;   /* 0 linear, 1 Keys cubic, 2 Lanczos-3 */
} hbp_geo;
typedef struct hbp hbp;
/* u0 (host, P values) overrides g->u0 per row when not nullptr (rows that store a window of the detector).
   plan the two-level form for angles th (host, P values, sorted by angle within each group's span), tile T, error err pixels, os
   window samples per detector column (the window is interpolated twice: os 2 keeps the second interpolation's blur small) */
hbp *hbp_new(const hbp_geo *g, const double *th, const double *u0, int T, double err, double os);
void hbp_free(hbp *h);
int hbp_groups(const hbp *h);   /* D */
/* the two-level form's shared-memory bytes read per slice (its floor at the card's shared-memory bandwidth) */
double hbp_smem_bytes(const hbp *h);
/* out (device, ny x nx) += the two-level backprojection of sino (device, P x Wo) */
void hbp_run(hbp *h, const float *sino, float *out);
/* two slices at once (the tile stage shares each voxel's positions between them; bit-identical to two hbp_run) */
void hbp_run2(hbp *h, const float *sino0, const float *sino1, float *out0, float *out1);
/* the direct sum over all rows instead (the reference) */
void hbp_direct(const hbp *h, const float *sino, float *out);
#ifdef __cplusplus
}
#endif
