/* recon pbconv: a scroll's projection tree (ultra proj's .upc containers) into recon's pband containers (PBC1, src/ultra/upc.c), the
   same tree under another root: every lossy projection container becomes X.h5.pbd (the same cells, lossless on them, cut into row
   bands); everything else (masters, darks, flats, lossless or raw containers, other files) is copied. Each converted file is decoded
   again and checked value for value against the .upc before it is written (as X.h5.pbd.part, then renamed), so a stopped run
   continues where it was. upc_read reads X.h5.pbd when X.h5.upc is absent: point --scroll at the new tree. */
#include "pband.h"
#include "recon.h"
#include "upc.h"
#include "h5.h"
#include "pcodec.h"
#include <ftw.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static char **files;
static size_t nfiles, capf;
static size_t srclen;
static int add(const char *p, const struct stat *sb, int type, struct FTW *f)
{
    (void)sb, (void)f;
    if (type != FTW_F) return 0;
    if (nfiles == capf) capf = capf ? 2 * capf : 1024, files = realloc(files, capf * sizeof *files);
    files[nfiles++] = strdup(p);
    return 0;
}

typedef struct {
    const char *dst;
    int B, k;   /* band rows; re-quantisation: k stored cells into one (1: lossless on the stored cells) */
    const char *raw;   /* --raw ROOT: the source frames (u16 HDF5, the same tree without .upc / .pbd), quantised at step sigmas */
    float step;
    _Atomic int64_t same1, diff1;   /* raw at the stored step: values equal / unequal to the stored cells */
    _Atomic int64_t in_b, out_b, copied_b, nconv, ncopy, bad;
    _Atomic int64_t done;
    double t0;
} job;

static int mkdirs(char *p)
{
    for (char *q = p + 1; *q; q++)
        if (*q == '/') {
            *q = 0;
            mkdir(p, 0775);
            *q = '/';
        }
    return 0;
}

static int write_file(const char *path, const void *a, size_t na, const void *b, size_t nb)
{
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.part", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int bad = fwrite(a, 1, na, f) != na || (nb && fwrite(b, 1, nb, f) != nb);
    bad |= fclose(f) != 0;
    return bad || rename(tmp, path) ? -1 : 0;
}

/* the lossy pcodec stream inside a container: its cell table and model, or -1 */
static int stream_of(const uint8_t *c, size_t n, const float **cell, int *ncell, pb_model *m)
{
    for (size_t i = 0; i + 200 < n; i++)
        if (!memcmp(c + i, "UPC1\x01\x01", 6)) {
            uint32_t nc;
            memcpy(&nc, c + i + 8 + 12 + 16 + 156, 4);
            if (nc < 1 || nc > 65536 || i + 200 + (size_t)nc * 4 > n) return -1;
            *cell = (const float *)(c + i + 8 + 12 + 16 + 156 + 4), *ncell = (int)nc;
            memcpy(m, c + i + 20, sizeof *m);
            return 0;
        }
    return -1;
}

/* the same from a PBC1 container (pband.h's header: "PBD2" | u32 H, W, n, B, ncell | f32 step, gain, offset, rvar | f32 cell[ncell]) */
static int pbc_stream(const uint8_t *c, size_t n, const float **cell, int *ncell, pb_model *m)
{
    uint32_t tl, nc;
    if (n < 8 || memcmp(c, "PBC1", 4)) return -1;
    memcpy(&tl, c + 4, 4);
    const uint8_t *s = c + 8 + tl;
    if ((size_t)tl + 8 + 40 > n || memcmp(s, "PBD2", 4)) return -1;
    memcpy(&nc, s + 20, 4);
    if (nc < 1 || nc > 65536 || (size_t)(s - c) + 40 + (size_t)nc * 4 > n) return -1;
    memcpy(m, s + 24, sizeof *m);
    *cell = (const float *)(s + 40), *ncell = (int)nc;
    return 0;
}

static void one(void *u, int64_t k)
{
    job *J = u;
    const char *src = files[k];
    char out[4200];
    snprintf(out, sizeof out, "%s%s", J->dst, src + srclen);
    const size_t ol = strlen(out);
    const int is_pbd = ol > 7 && !strcmp(out + ol - 7, ".h5.pbd");   /* an already converted tree: re-quantisation (--requant) */
    const int is_upc = is_pbd || (ol > 7 && !strcmp(out + ol - 7, ".h5.upc"));
    char pbd[4200];
    snprintf(pbd, sizeof pbd, "%.*s.pbd", (int)(ol - 4), out);
    struct stat sb;
    if (!stat(out, &sb) || (is_upc && !stat(pbd, &sb))) { J->done++; return; }   /* done before */
    mkdirs(out);
    size_t n;
    uint8_t *c = read_all(src, &n);
    if (!c) { fprintf(stderr, "pbconv: cannot read %s\n", src); J->bad++; return; }
    char kind[64] = "";
    const float *cell;
    int ncell;
    pb_model m;
    upc_frames F = {0};
    int conv = is_upc && !upc_field(c, n, "kind", kind, sizeof kind) && !strcmp(kind, "proj") &&
               !(is_pbd ? pbc_stream(c, n, &cell, &ncell, &m) : stream_of(c, n, &cell, &ncell, &m)) && !upc_decode(c, n, &F, 0, 0, 0);
    uint16_t *rawz = nullptr;
    if (conv && J->raw) {   /* the raw frames of this container */
        char rp[4200];
        snprintf(rp, sizeof rp, "%s%.*s", J->raw, (int)(strlen(src + srclen) - 4), src + srclen);
        size_t rn;
        uint8_t *rb = read_all(rp, &rn);
        static _Thread_local h5ds D;
        if (!rb || h5_dataset(rb, rn, "/entry_0000/instrument/det3/data", &D) || D.ndim != 3 || D.esize != 2 || (int)D.dim[0] < F.n ||
            (int)D.dim[1] != F.H || (int)D.dim[2] != F.W) {
            fprintf(stderr, "pbconv: no raw frames matching %s in %s: skipped\n", src, rp);
            free(rb), free(F.f), free(c), J->done++;
            return;
        }
        rawz = xmalloc((size_t)D.fbytes * F.n);
        for (int i = 0; i < F.n; i++) memcpy((uint8_t *)rawz + D.fbytes * i, rb + D.frame[i], D.fbytes);
        free(rb);
    }
    if (conv) {
        const size_t np = (size_t)F.n * F.H * F.W;
        uint16_t *q = xmalloc(sizeof(uint16_t) * np);
        float *cell2 = nullptr;
        int ncell2 = ncell;
        if (rawz) {   /* pcodec's quantiser at --step on the raw frames; at the stored step the values must be the stored cells */
            cell2 = xmalloc(sizeof(float) * 65536);
            const pc_noise nm = {m.gain, m.offset, m.rvar};
            ncell2 = pc_quantise(rawz, np, J->step, &nm, q, cell2, 65536);
            if (!ncell2) { fprintf(stderr, "pbconv: step %g too fine for %s\n", J->step, src); conv = 0; }
            if (conv && fabsf(J->step - m.step) < 1e-6f * m.step) {
                int64_t d = 0;
                for (size_t i = 0; i < np; i++) d += cell2[q[i]] != F.f[i];
                J->diff1 += d, J->same1 += (int64_t)np - d;
            }
            for (size_t i = 0; conv && i < np; i++) F.f[i] = cell2[q[i]];
            m.step = J->step;
        }
        for (size_t i = 0; !rawz && i < np && conv; i++) {
            uint32_t lo = 0, hi = (uint32_t)ncell - 1;
            while (lo < hi) {
                const uint32_t mm = (lo + hi) / 2;
                if (cell[mm] < F.f[i]) lo = mm + 1;
                else hi = mm;
            }
            conv = cell[lo] == F.f[i];
            q[i] = (uint16_t)lo;
        }
        /* --requant k: cells j k .. j k + k - 1 become cell j, decoded as pcodec decodes a cell: the midpoint of the source values it
           holds (each stored cell's value + g step^2 / 12, its own correction undone) less g (k step)^2 / 12 */
        if (conv && !rawz && J->k > 1) {
            ncell2 = (ncell + J->k - 1) / J->k;
            cell2 = xmalloc(sizeof(float) * (size_t)ncell2);
            const double c1 = m.gain * m.step * m.step / 12.0;
            for (int j = 0; j < ncell2; j++) {
                const int a = j * J->k, b = a + J->k - 1 < ncell - 1 ? a + J->k - 1 : ncell - 1, kk = b - a + 1;
                cell2[j] = (float)(0.5 * ((double)cell[a] + cell[b]) + c1 - c1 * kk * kk);
            }
            for (size_t i = 0; i < np; i++) q[i] = (uint16_t)(q[i] / J->k), F.f[i] = cell2[q[i]];
            m.step *= (float)J->k;
        }
        size_t sl = 0;
        uint8_t *s = conv ? pb_encode(q, F.n, F.H, F.W, J->B, cell2 ? cell2 : cell, ncell2, &m, &sl) : nullptr;
        free(q), free(cell2);
        /* the text header without its hcrc line, plus the codec */
        uint32_t tl;
        memcpy(&tl, c + 4, 4);
        char *text = xmalloc((size_t)tl + 64);
        size_t t = 0;
        for (const char *l = (const char *)c + 8, *e = l + tl; l < e;) {
            const char *nl = memchr(l, '\n', (size_t)(e - l));
            const size_t ll = nl ? (size_t)(nl - l) + 1 : (size_t)(e - l);
            if ((ll < 5 || memcmp(l, "hcrc ", 5)) && (ll < 6 || memcmp(l, "codec ", 6))) memcpy(text + t, l, ll), t += ll;
            l += ll;
        }
        t += (size_t)sprintf(text + t, "codec pband %d\n", J->B);
        if (J->k > 1) t += (size_t)sprintf(text + t, "requant %d\n", J->k);
        if (rawz) t += (size_t)sprintf(text + t, "raw step %g\n", J->step);
        upc_frames G = {0};
        uint8_t *box = nullptr;
        if (s) {   /* the new container, decoded back and compared before it is written */
            box = xmalloc(8 + t + sl);
            memcpy(box, "PBC1", 4);
            const uint32_t t32 = (uint32_t)t;
            memcpy(box + 4, &t32, 4), memcpy(box + 8, text, t), memcpy(box + 8 + t, s, sl);
            conv = !upc_decode(box, 8 + t + sl, &G, 0, 0, 0) && G.n == F.n && G.H == F.H && G.W == F.W && !memcmp(G.f, F.f, sizeof(float) * np);
            if (!conv) fprintf(stderr, "pbconv: %s does not decode back to the same values: left as .upc\n", src);
        } else conv = 0;
        if (conv) {
            if (write_file(pbd, box, 8 + t + sl, nullptr, 0)) J->bad++, fprintf(stderr, "pbconv: cannot write %s\n", pbd);
            J->in_b += (int64_t)n, J->out_b += (int64_t)(8 + t + sl), J->nconv++;
        }
        free(s), free(text), free(box), free(G.f);
    }
    free(F.f), free(rawz);
    if (!conv && J->raw && is_upc && !strcmp(kind, "proj")) { free(c), J->bad++, J->done++; return; }   /* never the stored cells in a raw tree */
    if (!conv) {
        if (write_file(out, c, n, nullptr, 0)) J->bad++, fprintf(stderr, "pbconv: cannot write %s\n", out);
        J->copied_b += (int64_t)n, J->ncopy++;
    }
    free(c);
    const int64_t d = ++J->done;
    if (d % 50 == 0)
        fprintf(stderr, "pbconv: %lld / %zu files, %.0f s; converted %.2f -> %.2f GB (%.2f%%)\n", (long long)d, nfiles, now_s() - J->t0, J->in_b / 1e9,
                J->out_b / 1e9, J->in_b ? 100.0 * J->out_b / J->in_b : 0);
}

static int cmd_pbconv(int argc, char **argv)
{
    static const char *const known[] = {"scroll", "out", "band", "only", "list", "requant", "raw", "step", nullptr};
    const opts o = {argc, argv, known};
    const char *src = opt_s(&o, "scroll", nullptr), *dst = opt_s(&o, "out", nullptr), *only = opt_s(&o, "only", nullptr);
    if (opt_check(&o, "--scroll DIR --out DIR [--band 32] [--only SUBSTRING] [--list FILE] [--requant K | --raw ROOT [--step 0.5]]") || !src || !dst) return 2;
    const char *lf = opt_s(&o, "list", nullptr);
    srclen = strlen(src);
    while (srclen > 1 && src[srclen - 1] == '/') srclen--;
    if (nftw(src, add, 64, FTW_PHYS)) return fprintf(stderr, "pbconv: cannot walk %s\n", src), 1;
    if (only) {   /* masters and every non-projection file always; projection containers only when they match */
        size_t k = 0;
        for (size_t i = 0; i < nfiles; i++) {
            const char *b = strrchr(files[i], '/');
            if (!strstr(b ? b : files[i], "det3_") || strstr(files[i], only)) files[k++] = files[i];
            else free(files[i]);
        }
        nfiles = k;
    }
    if (lf) {   /* masters and every non-projection file always; projection containers only when the list (one path a line, recon need) has them */
        size_t nl;
        char *L = (char *)read_all(lf, &nl);
        if (!L) return fprintf(stderr, "pbconv: cannot read %s\n", lf), 1;
        size_t k = 0;
        for (size_t i = 0; i < nfiles; i++) {
            const char *b = strrchr(files[i], '/');
            char key[4200];
            snprintf(key, sizeof key, "%s\n", files[i]);
            if (!strstr(b ? b : files[i], "det3_") || strstr(L, key)) files[k++] = files[i];
            else free(files[i]);
        }
        nfiles = k, free(L);
    }
    job J = {.dst = dst, .B = (int)opt_i(&o, "band", 32), .k = (int)opt_i(&o, "requant", 1), .t0 = now_s()};
    J.raw = opt_s(&o, "raw", nullptr), J.step = (float)opt_f(&o, "step", 0.5);   /* new ingests at 0.5 sigma (README: -1 % S/N against near-lossless, the stored 1 sigma -3..-7 %) */
    if (J.raw && (J.k > 1 || !(J.step > 0))) return fprintf(stderr, "pbconv: --raw takes --step S > 0 and no --requant\n"), 2;
    if (J.k < 1) return fprintf(stderr, "pbconv: --requant K needs K >= 1\n"), 2;
    printf("pbconv: %zu files from %s into %s, bands of %d rows\n", nfiles, src, dst, J.B);
    par_for((int64_t)nfiles, one, &J);
    printf("pbconv: %lld converted (%.2f GB -> %.2f GB, %.2f%%), %lld copied (%.2f GB), %lld failed, %.0f s\n", (long long)J.nconv, J.in_b / 1e9,
           J.out_b / 1e9, J.in_b ? 100.0 * J.out_b / J.in_b : 0, (long long)J.ncopy, J.copied_b / 1e9, (long long)J.bad, now_s() - J.t0);
    if (J.raw && J.same1 + J.diff1)
        printf("pbconv: at the stored step the raw frames give the stored cells: %lld of %lld values differ\n", (long long)J.diff1,
               (long long)(J.same1 + J.diff1));
    for (size_t i = 0; i < nfiles; i++) free(files[i]);
    free(files);
    return J.bad != 0;
}
RECON_CMD(pbconv, cmd_pbconv, "projection containers into pband containers, the same tree elsewhere: pbconv --scroll DIR --out DIR [--band 32] [--only SUBSTR] [--list FILE]");

/* recon h5frames: the u16 frames of a raw detector file (HDF5, /entry_0000/instrument/det3/data) as one u16 zarr (zf), a chunk a frame,
   for evaluation tools (the frames are not contiguous in the HDF5 file) */
static int cmd_h5frames(int argc, char **argv)
{
    static const char *const known[] = {"file", "out", nullptr};
    const opts o = {argc, argv, known};
    const char *fn = opt_s(&o, "file", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--file X.h5 --out FRAMES.zarr") || !fn || !out) return 2;
    size_t n;
    uint8_t *b = read_all(fn, &n);
    static h5ds D;
    if (!b || h5_dataset(b, n, "/entry_0000/instrument/det3/data", &D) || D.ndim != 3 || D.esize != 2) return fprintf(stderr, "h5frames: no frames in %s\n", fn), free(b), 1;
    uint8_t *c = xmalloc(D.dim[0] * D.fbytes);
    int bad = 0;
    for (uint64_t i = 0; !bad && i < D.dim[0]; i++)
        if (!(bad = !D.ok[i])) memcpy(c + i * D.fbytes, b + D.frame[i], D.fbytes);
    const int64_t s[3] = {(int64_t)D.dim[0], (int64_t)D.dim[1], (int64_t)D.dim[2]}, ch[3] = {1, s[1], s[2]};
    bad = bad || zf_write(out, "<u2", 3, s, ch, c, nullptr);
    free(c);
    printf("h5frames: %llu frames of %llu x %llu%s\n", (unsigned long long)D.dim[0], (unsigned long long)D.dim[1], (unsigned long long)D.dim[2], bad ? " (failed)" : "");
    free(b);
    return bad;
}
RECON_CMD(h5frames, cmd_h5frames, "a raw detector file's u16 frames as a zarr: h5frames --file X.h5 --out FRAMES.zarr");
