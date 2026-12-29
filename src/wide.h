#pragma once
/* loops over whole frames and slices that mcc does not vectorise by itself (a widening, a reversal or a logarithm in them), eight at a
   time; without AVX2 the plain loops */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define WIDE 1
#else
#define WIDE 0
#endif
/* y[i] = x[i] */
static inline void u16_f32(float *y, const uint16_t *x, size_t n)
{
    size_t i = 0;
#if WIDE
    for (; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        _mm256_storeu_ps(y + i, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v))));
        _mm256_storeu_ps(y + i + 8, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1))));
    }
#endif
    for (; i < n; i++) y[i] = x[i];
}
/* y[i] = x[n - 1 - i] */
static inline void u16_reversed(uint16_t *y, const uint16_t *x, size_t n)
{
    size_t i = 0;
#if WIDE
    const __m256i m = _mm256_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    for (; i + 16 <= n; i += 16)
        _mm256_storeu_si256((__m256i *)(y + i), _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(x + n - 16 - i)), m), 0x4e));
#endif
    for (; i < n; i++) y[i] = x[n - 1 - i];
}
/* u[i] = (v[i] - l) * s, rounded, 0 .. 255 */
static inline void f32_u8(uint8_t *u, const float *v, size_t n, float l, float s)
{
    size_t i = 0;
#if WIDE
    const __m256 L = _mm256_set1_ps(l), S = _mm256_set1_ps(s), h = _mm256_set1_ps(0.5f), lo = _mm256_setzero_ps(), hi = _mm256_set1_ps(255);
    const __m256i o = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (; i + 32 <= n; i += 32) {
        __m256i q[4];
        for (int k = 0; k < 4; k++)
            q[k] = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(v + i + 8 * k), L), S, h), lo), hi));
        _mm256_storeu_si256((__m256i *)(u + i), _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3])), o));
    }
#endif
    for (; i < n; i++) {
        const float q = (v[i] - l) * s + 0.5f;
        u[i] = (uint8_t)(q > 0 ? q > 255 ? 255 : q : 0);
    }
}
/* h[k] += how many of u are k; four tables in turn, or runs of one value wait for their own count */
static inline void u8_count(uint64_t h[256], const uint8_t *u, size_t n)
{
    uint32_t t[4][256] = {0};
    while (n) {
        const size_t m = n < (size_t)1 << 31 ? n : (size_t)1 << 31;
        size_t i = 0;
        for (; i + 8 <= m; i += 8) {
            uint64_t v;
            memcpy(&v, u + i, 8);
            t[0][v & 255]++, t[1][v >> 8 & 255]++, t[2][v >> 16 & 255]++, t[3][v >> 24 & 255]++;
            t[0][v >> 32 & 255]++, t[1][v >> 40 & 255]++, t[2][v >> 48 & 255]++, t[3][v >> 56]++;
        }
        for (; i < m; i++) t[0][u[i]]++;
        for (int k = 0; k < 256; k++) h[k] += (uint64_t)t[0][k] + t[1][k] + t[2][k] + t[3][k], t[0][k] = t[1][k] = t[2][k] = t[3][k] = 0;
        u += m, n -= m;
    }
}
/* f[x] = the mean of 4 x 4 x 4 voxels, n of them along a row; r: the 16 rows of 4 n bytes */
static inline void u8_bin4(float *f, const uint8_t *const r[16], size_t n)
{
    size_t x = 0;
#if WIDE
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    for (; x + 8 <= n; x += 8) {
        __m256i s = _mm256_setzero_si256();   /* pairs of voxels: 16 x 510 at most */
        for (int k = 0; k < 16; k++) s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(r[k] + 4 * x)), one8));
        _mm256_storeu_ps(f + x, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(s, one16)), _mm256_set1_ps(1 / 64.0f)));
    }
#endif
    for (; x < n; x++) {
        unsigned s = 0;
        for (int k = 0; k < 16; k++) s += r[k][4 * x] + r[k][4 * x + 1] + r[k][4 * x + 2] + r[k][4 * x + 3];
        f[x] = (float)s / 64.0f;
    }
}
/* s[i] -= log of a 16-bit frame's transmission ((x - d) / the flat a f0 + b f1, at least 1e-4; 1 where the flat is no more than 1).
   The logarithm to 2e-7 */
static inline void sub_log_flat(float *s, const uint16_t *x, const float *d, const float *f0, const float *f1, float a, float b, size_t n)
{
    size_t i = 0;
#if WIDE
    const __m256 A = _mm256_set1_ps(a), B = _mm256_set1_ps(b), one = _mm256_set1_ps(1), lo = _mm256_set1_ps(1e-4f);
    for (; i + 8 <= n; i += 8) {
        const __m256 fl = _mm256_fmadd_ps(A, _mm256_loadu_ps(f0 + i), _mm256_mul_ps(B, _mm256_loadu_ps(f1 + i)));
        const __m256 X = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(x + i))));
        __m256 v = _mm256_div_ps(_mm256_sub_ps(X, _mm256_loadu_ps(d + i)), fl);
        v = _mm256_max_ps(_mm256_blendv_ps(one, v, _mm256_cmp_ps(fl, one, _CMP_GT_OQ)), lo);
        const __m256i w = _mm256_castps_si256(v), e = _mm256_srai_epi32(_mm256_sub_epi32(w, _mm256_set1_epi32(0x3f3504f3)), 23);
        const __m256 m = _mm256_castsi256_ps(_mm256_sub_epi32(w, _mm256_slli_epi32(e, 23)));   /* sqrt(1/2) .. sqrt(2) */
        const __m256 t = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one)), z = _mm256_mul_ps(t, t);
        __m256 p = _mm256_fmadd_ps(z, _mm256_set1_ps(2 / 9.0f), _mm256_set1_ps(2 / 7.0f));
        p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(2 / 5.0f)), p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(2 / 3.0f)), p = _mm256_fmadd_ps(z, p, _mm256_set1_ps(2));
        p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(e), _mm256_set1_ps(0.69314718f), _mm256_mul_ps(t, p));
        _mm256_storeu_ps(s + i, _mm256_sub_ps(_mm256_loadu_ps(s + i), p));
    }
#endif
    for (; i < n; i++) {
        const float fl = a * f0[i] + b * f1[i], v = fl > 1 ? ((float)x[i] - d[i]) / fl : 1.0f;
        s[i] -= logf(v > 1e-4f ? v : 1e-4f);
    }
}
