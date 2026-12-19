/* recon ingest helpers: a scan's raw BM18 HDF5 files (the public open-data bucket's projections/<ts>/ tree) into recon's own containers,
   one file at a time, so a fetch -> convert -> delete pipeline (tools/ingest.sh) never holds more than a few raw files:
     recon pbraw --in X.h5 --out X.h5.pbd --noise noise.txt [--step 0.5] [--band 32] [--lossless 1] [--source KEY] [--etag E] [--size N]
       a raw BM18 detector container (detN, from the file) into a PBC1 container (src/ultra/upc.c): projections quantised at --step sigma of the noise model (pcodec's
       variance-stabilised quantiser, pc_quantise), darks and flats (--lossless 1) kept value for value (one cell per distinct value);
       decoded back and compared before it is written (as .part, then renamed)
     recon pbnoise --dark D.h5 --flat F.h5 --out noise.txt
       the part's noise model (gain, dark offset, read variance: pc_measure) from a dark and a flat container, as ultra proj's noise.txt
   The master files (metadata) go through zstd (X.h5.zst), which acq reads when X.h5.upc is absent. */
#include "h5.h"
#include "pband.h"
#include "pcodec.h"
#include "recon.h"
#include "upc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int raw_frames(const char *path, uint16_t **z, int *n, int *H, int *W)
{
    size_t rn;
    uint8_t *rb = read_all(path, &rn);
    h5ds D;
    if (!rb || h5_det_frames(rb, rn, &D) || D.ndim != 3 || D.esize != 2)
        return free(rb), fprintf(stderr, "pbraw: %s: no u16 detector frames\n", path), -1;
    *n = (int)D.dim[0], *H = (int)D.dim[1], *W = (int)D.dim[2];
    *z = xmalloc((size_t)D.fbytes * *n);
    for (int i = 0; i < *n; i++) memcpy((uint8_t *)*z + D.fbytes * i, rb + D.frame[i], D.fbytes);
    free(rb);
    return 0;
}

static int write_part(const char *path, const void *a, size_t na)
{
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.part", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int bad = fwrite(a, 1, na, f) != na;
    bad |= fclose(f) != 0;
    return bad || rename(tmp, path) ? (remove(tmp), -1) : 0;
}

static int cmd_pbraw(int argc, char **argv)
{
    static const char *const known[] = {"in", "out", "noise", "step", "band", "lossless", "source", "etag", "size", nullptr};
    const opts o = {argc, argv, known};
    const char *in = opt_s(&o, "in", nullptr), *out = opt_s(&o, "out", nullptr), *nf = opt_s(&o, "noise", nullptr);
    const int lossless = (int)opt_i(&o, "lossless", 0), B = (int)opt_i(&o, "band", 32);
    const float step = (float)opt_f(&o, "step", 0.5);
    if (opt_check(&o, "--in X.h5 --out X.h5.pbd --noise noise.txt [--step 0.5] [--band 32] [--lossless 1] [--source KEY --etag E --size N]") || !in || !out ||
        (!lossless && !nf))
        return 2;
    const double t0 = now_s();
    pc_noise m = {1, 0, 0};
    if (nf) {
        FILE *f = fopen(nf, "r");
        if (!f || fscanf(f, "gain %f offset %f rvar %f", &m.gain, &m.offset, &m.rvar) != 3) return fprintf(stderr, "pbraw: cannot read %s\n", nf), 1;
        fclose(f);
    }
    uint16_t *z;
    int n, H, W;
    if (raw_frames(in, &z, &n, &H, &W)) return 1;
    const size_t np = (size_t)n * H * W;
    uint16_t *q = xmalloc(sizeof(uint16_t) * np);
    float *cell = xmalloc(sizeof(float) * 65536);
    int ncell;
    if (lossless) {   /* one cell per distinct value, in order */
        static uint8_t seen[65536];
        static int idx[65536];
        memset(seen, 0, sizeof seen);
        for (size_t i = 0; i < np; i++) seen[z[i]] = 1;
        ncell = 0;
        for (int v = 0; v < 65536; v++)
            if (seen[v]) idx[v] = ncell, cell[ncell++] = (float)v;
        for (size_t i = 0; i < np; i++) q[i] = (uint16_t)idx[z[i]];
    } else if (!(ncell = pc_quantise(z, np, step, &m, q, cell, 65536))) return fprintf(stderr, "pbraw: step %g too fine for %s\n", step, in), 1;
    pb_model pm = {.step = lossless ? 0 : step, .gain = m.gain, .offset = m.offset, .rvar = m.rvar};
    size_t sl = 0;
    uint8_t *s = pb_encode(q, n, H, W, B, cell, ncell, &pm, &sl);
    if (!s) return fprintf(stderr, "pbraw: %s: encoding failed\n", in), 1;
    char text[4096];
    size_t t = (size_t)snprintf(text, sizeof text, "source %s\nsize %s\netag %s\nkind %s\nstep %g\ncodec pband %d\nraw step %g\n",
                                opt_s(&o, "source", in), opt_s(&o, "size", "0"), opt_s(&o, "etag", "-"), lossless ? "dark" : "proj", lossless ? 0.0 : (double)step, B,
                                lossless ? 0.0 : (double)step);
    uint8_t *box = xmalloc(8 + t + sl);
    memcpy(box, "PBC1", 4);
    const uint32_t t32 = (uint32_t)t;
    memcpy(box + 4, &t32, 4), memcpy(box + 8, text, t), memcpy(box + 8 + t, s, sl);
    upc_frames G = {0};
    int ok = !upc_decode(box, 8 + t + sl, &G, 0, 0, 0) && G.n == n && G.H == H && G.W == W;
    for (size_t i = 0; ok && i < np; i++) ok = G.f[i] == cell[q[i]];
    if (!ok) return fprintf(stderr, "pbraw: %s does not decode back to its cells: not written\n", in), 1;
    if (write_part(out, box, 8 + t + sl)) return fprintf(stderr, "pbraw: cannot write %s\n", out), 1;
    printf("pbraw: %s: %d frames %dx%d, %d cells, %.1f MB -> %.1f MB (%.2f bpp) in %.1f s\n", out, n, H, W, ncell, np * 2 / 1e6, (8 + t + sl) / 1e6,
           8.0 * (double)(8 + t + sl) / (double)np, now_s() - t0);
    free(z), free(q), free(cell), free(s), free(box), free(G.f);
    return 0;
}
RECON_CMD(pbraw, cmd_pbraw, "a raw BM18 detector container into a pband container (0.5 sigma, or lossless for darks / flats): pbraw --in X.h5 --out X.h5.pbd --noise F");

static int cmd_pbnoise(int argc, char **argv)
{
    static const char *const known[] = {"dark", "flat", "out", nullptr};
    const opts o = {argc, argv, known};
    const char *dk = opt_s(&o, "dark", nullptr), *fl = opt_s(&o, "flat", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--dark D.h5 --flat F.h5 --out noise.txt") || !dk || !fl || !out) return 2;
    uint16_t *d, *f;
    int nd, nfl, H, W, H2, W2;
    if (raw_frames(dk, &d, &nd, &H, &W) || raw_frames(fl, &f, &nfl, &H2, &W2)) return 1;
    if (H != H2 || W != W2 || nd < 2 || nfl < 2) return fprintf(stderr, "pbnoise: %s and %s do not match\n", dk, fl), 1;
    const pc_noise m = pc_measure(d, nd, f, nfl, H, W);
    FILE *o2 = fopen(out, "w");
    if (!o2 || fprintf(o2, "gain %.6f offset %.4f rvar %.5f\n", m.gain, m.offset, m.rvar) < 0 || fclose(o2)) return fprintf(stderr, "pbnoise: cannot write %s\n", out), 1;
    printf("pbnoise: gain %.6f offset %.4f rvar %.5f (%d dark, %d flat frames)\n", m.gain, m.offset, m.rvar, nd, nfl);
    free(d), free(f);
    return 0;
}
RECON_CMD(pbnoise, cmd_pbnoise, "a detector part's noise model from a raw dark and a raw flat container: pbnoise --dark D.h5 --flat F.h5 --out noise.txt");
