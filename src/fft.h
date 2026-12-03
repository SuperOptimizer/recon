#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
#include <complex.h>
/* Complex single-precision FFT of any length, self-sorting Stockham (decimation in frequency), radices 4, 2, 3, 5 and a generic odd
   radix for other primes. Twiddles in double precision. Forward: X_k = sum_j x_j e^{-2 pi i j k / n}; inverse without the 1/n. */
typedef float _Complex cf;
typedef struct fft_plan fft_plan;
fft_plan *fft_plan_new(int n);
void fft_plan_free(fft_plan *);
int fft_len(const fft_plan *);
/* x in place; w: n elements of scratch. inv = 1: the inverse transform (unnormalised) */
void fft_exec(const fft_plan *, cf *x, cf *w, int inv);
/* the smallest n' >= n whose prime factors are all 2, 3 or 5 */
int fft_good(int n);
#ifdef __cplusplus
}
#endif
