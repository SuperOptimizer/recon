/* recon decbench: pcodec decode speed of one container (whole frames or a row band), for profiling */
#include "recon.h"
#include "upc.h"
#include <stdio.h>
#include <stdlib.h>
#include <zlib.h>

static int cmd_decbench(int argc, char **argv)
{
    static const char *const known[] = {"file", "r0", "r1", "reps", nullptr};
    const opts o = {argc, argv, known};
    const char *f = opt_s(&o, "file", nullptr);
    if (opt_check(&o, "--file X.h5.upc [--r0 R --r1 R] [--reps 3]") || !f) return 2;
    size_t n;
    uint8_t *c = read_all(f, &n);
    if (!c) return fprintf(stderr, "decbench: cannot read %s\n", f), 1;
    const int reps = (int)opt_i(&o, "reps", 3), r0 = (int)opt_i(&o, "r0", 0), r1 = (int)opt_i(&o, "r1", 0);
    double best = 1e30;
    upc_frames F = {0};
    for (int i = 0; i < reps; i++) {
        const double t = now_s();
        if (upc_decode(c, n, &F, 0, r0, r1)) return fprintf(stderr, "decbench: corrupt\n"), 1;
        const double e = now_s() - t;
        best = e < best ? e : best;
        if (i < reps - 1) free(F.f);
    }
    const double px = (double)F.n * F.Hfull * F.W;
    const uLong crc = crc32(0, (const Bytef *)F.f, (uInt)((size_t)F.n * F.H * F.W * 4 > 0xffffffffu ? 0xffffffffu : (size_t)F.n * F.H * F.W * 4));
    printf("decbench: crc %08lx; %d frames of %d x %d (rows %d held): best %.3f s, %.1f Mpx/s of full frames, %.1f ns per pixel\n", crc, F.n, F.Hfull, F.W, F.H, best,
           px / best * 1e-6, best / px * 1e9);
    free(F.f), free(c);
    return 0;
}
RECON_CMD(decbench, cmd_decbench, "pcodec decode speed of one container: decbench --file X.h5.upc [--r0 --r1 --reps]");
