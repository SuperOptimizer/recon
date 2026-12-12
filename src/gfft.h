#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
/* Batched complex single-precision FFT on the device: the CPU's Stockham stages (fft.c, radices 4, 2, 3, 5; lengths whose prime
   factors are 2, 3, 5), one kernel per stage. Element j of transform b lives at b * bs + j * es (complex elements): rows of a
   matrix are es = 1, bs = row length; its columns es = row length, bs = 1 (then neighbouring threads take neighbouring columns,
   so the accesses coalesce). Forward: X_k = sum_j x_j e^{-2 pi i j k / n}; inverse unnormalised. */
typedef struct gfft gfft;
gfft *gfft_new(int n);   /* nullptr if n has a prime factor > 5 */
void gfft_free(gfft *);
/* x: device data in place; w: device scratch of the same extent. Asynchronous on the default stream */
void gfft_exec(const gfft *F, void *x, void *w, int batch, long es, long bs, int inv);
/* the same on stream cs */
void gfft_exec_s(const gfft *F, void *x, void *w, int batch, long es, long bs, int inv, void *cs);   /* cs: a cudaStream_t */
#ifdef __cplusplus
}
#endif
