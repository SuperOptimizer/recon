/* recon half2test: packed half arithmetic on the device against the expected values (a check of the toolchain's half2 lowering) */
#include "recon.h"
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <stdio.h>

__global__ void h2t_k(const float *in, float *out)
{
    const __half2 a = __floats2half2_rn(in[0], in[1]), b = __floats2half2_rn(in[2], in[3]), t = __float2half2_rn(in[4]);
    const float2 s = __half22float2(__hadd2(a, b)), d = __half22float2(__hsub2(b, a)), f = __half22float2(__hfma2(t, __hsub2(b, a), a)),
                 m = __half22float2(__hmul2(a, b)), p = __half22float2(a);
    out[0] = p.x, out[1] = p.y, out[2] = s.x, out[3] = s.y, out[4] = d.x, out[5] = d.y, out[6] = f.x, out[7] = f.y, out[8] = m.x, out[9] = m.y;
}
static int cmd_half2test(int argc, char **argv)
{
    (void)argc, (void)argv;
    const float h[5] = {1.5f, -2.25f, 3.0f, 0.5f, 0.25f};
    float *d, o[10];
    cudaMalloc((void **)&d, sizeof(float) * 16);
    cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
    h2t_k<<<1, 1>>>(d, d + 5);
    cudaMemcpy(o, d + 5, sizeof o, cudaMemcpyDeviceToHost);
    const float e[10] = {1.5f, -2.25f, 4.5f, -1.75f, 1.5f, 2.75f, 1.5f + 0.25f * 1.5f, -2.25f + 0.25f * 2.75f, 4.5f, -1.125f};
    static const char *nm[10] = {"pack.lo", "pack.hi", "add.lo", "add.hi", "sub.lo", "sub.hi", "fma.lo", "fma.hi", "mul.lo", "mul.hi"};
    int bad = 0;
    for (int i = 0; i < 10; i++) {
        const int ok = fabsf(o[i] - e[i]) <= 1e-3f * (1 + fabsf(e[i]));
        bad |= !ok;
        printf("half2test: %-8s %9.5f expected %9.5f%s\n", nm[i], o[i], e[i], ok ? "" : "  WRONG");
    }
    cudaFree(d);
    return bad;
}
RECON_CMD(half2test, cmd_half2test, "packed half arithmetic on the device against expected values: half2test");
