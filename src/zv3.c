/* recon zpyr / zv3: a v2 volcomp volume to the volcomp archive's layout (zarr v3 + OME-NGFF 0.5): levels 0..L-1, each a v3 array of
   1024^3 sharding_indexed shards holding the v2 array's 128^3 volcomp chunks byte for byte (no re-encoding), index: 512 x (offset u64,
   nbytes u64) little-endian + CRC-32C, at the end; absent chunks 2^64-1 / 2^64-1; all-absent shards not written. */
#include "recon.h"
#include "ultra/zarr.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static uint32_t c32c(const uint8_t *b, size_t n)
{
    static uint32_t t[256];
    if (!t[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0x82F63B78u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; i++) c = t[(c ^ b[i]) & 0xff] ^ (c >> 8);
    return ~c;
}
static int mkdirs(const char *p)
{
    char b[4096];
    snprintf(b, sizeof b, "%s", p);
    for (char *q = b + 1; *q; q++)
        if (*q == '/') { *q = 0; if (mkdir(b, 0775) && errno != EEXIST) return -1; *q = '/'; }
    return mkdir(b, 0775) && errno != EEXIST ? -1 : 0;
}
static uint8_t *slurp_b(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long s = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = s >= 0 ? malloc((size_t)s + 1) : nullptr;
    if (b && fread(b, 1, (size_t)s, f) != (size_t)s) free(b), b = nullptr;
    fclose(f);
    *n = (size_t)s;
    return b;
}
static void put_u64(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }

/* one level: v2 dir IN (128^3 chunks at IN/z/y/x) of shape sh -> OUT (v3 array dir) */
static int level(const char *in, const char *out, const int64_t sh[3], float q, uint64_t *files, uint64_t *bytes)
{
    char p[4096];
    snprintf(p, sizeof p, "%s/zarr.json", out);
    if (mkdirs(out)) return -1;
    FILE *f = fopen(p, "w");
    if (!f) return -1;
    fprintf(f, "{\n  \"zarr_format\": 3,\n  \"node_type\": \"array\",\n  \"shape\": [%lld, %lld, %lld],\n  \"data_type\": \"uint8\",\n"
               "  \"chunk_grid\": {\"name\": \"regular\", \"configuration\": {\"chunk_shape\": [1024, 1024, 1024]}},\n"
               "  \"chunk_key_encoding\": {\"name\": \"default\", \"configuration\": {\"separator\": \"/\"}},\n  \"fill_value\": 0,\n"
               "  \"codecs\": [{\"name\": \"sharding_indexed\", \"configuration\": {\"chunk_shape\": [128, 128, 128], "
               "\"codecs\": [{\"name\": \"volcomp\", \"configuration\": {\"q\": %.1f}}], "
               "\"index_codecs\": [{\"name\": \"bytes\", \"configuration\": {\"endian\": \"little\"}}, {\"name\": \"crc32c\"}], \"index_location\": \"end\"}}],\n"
               "  \"attributes\": {},\n  \"dimension_names\": [\"z\", \"y\", \"x\"]\n}\n",
            (long long)sh[0], (long long)sh[1], (long long)sh[2], (double)q);
    fclose(f);
    (*files)++;
    int64_t gs[3];
    for (int d = 0; d < 3; d++) gs[d] = (sh[d] + 1023) / 1024;
    uint8_t ix[512 * 16 + 4];
    for (int64_t a = 0; a < gs[0]; a++)
        for (int64_t b = 0; b < gs[1]; b++)
            for (int64_t c = 0; c < gs[2]; c++) {
                FILE *o = nullptr;
                uint64_t off = 0;
                char sp[4096];
                snprintf(sp, sizeof sp, "%s/c/%lld/%lld/%lld", out, (long long)a, (long long)b, (long long)c);
                for (int i = 0; i < 512; i++) {
                    const int iz = i / 64, iy = i / 8 % 8, ixx = i % 8;
                    snprintf(p, sizeof p, "%s/%lld/%lld/%lld", in, (long long)(a * 8 + iz), (long long)(b * 8 + iy), (long long)(c * 8 + ixx));
                    size_t n = 0;
                    uint8_t *e = slurp_b(p, &n);
                    if (!e) { put_u64(ix + 16 * i, ~0ull), put_u64(ix + 16 * i + 8, ~0ull); continue; }
                    if (!o) {
                        char d[4096];
                        snprintf(d, sizeof d, "%s/c/%lld/%lld", out, (long long)a, (long long)b);
                        if (mkdirs(d) || !(o = fopen(sp, "wb"))) return free(e), -1;
                    }
                    if (fwrite(e, 1, n, o) != n) return free(e), fclose(o), -1;
                    put_u64(ix + 16 * i, off), put_u64(ix + 16 * i + 8, n);
                    off += n, free(e);
                }
                if (!o) continue;
                const uint32_t cr = c32c(ix, 512 * 16);
                for (int k = 0; k < 4; k++) ix[512 * 16 + k] = (uint8_t)(cr >> (8 * k));
                if (fwrite(ix, 1, sizeof ix, o) != sizeof ix || fclose(o)) return -1;
                (*files)++, *bytes += off + sizeof ix;
            }
    return 0;
}

static int cmd_zv3(int argc, char **argv)
{
    static const char *const known[] = {"group", "out", "levels", "name", "source", nullptr};
    const opts o = {argc, argv, known};
    const char *g = opt_s(&o, "group", nullptr), *out = opt_s(&o, "out", nullptr), *name = opt_s(&o, "name", nullptr), *src = opt_s(&o, "source", "");
    const int nl = (int)opt_i(&o, "levels", 6);
    if (opt_check(&o, "--group G (a v2 pyramid: G/0 .. G/L-1, volcomp 128^3) --out OUT.zarr --name NAME [--levels 6] [--source URL]") || !g || !out || !name) return 2;
    if (mkdirs(out)) return fprintf(stderr, "zv3: cannot create %s\n", out), 1;
    uint64_t files = 0, bytes = 0;
    char p[4096], q[4096];
    for (int l = 0; l < nl; l++) {
        snprintf(p, sizeof p, "%s/%d", g, l);
        zarr *z = zarr_open(p, nullptr, 0);
        if (!z) return fprintf(stderr, "zv3: cannot open %s\n", p), 1;
        const int64_t *s = zarr_shape(z);
        const int64_t sh[3] = {s[0], s[1], s[2]};
        const char *cd = zarr_codec(z);
        const char *qs = strstr(cd, "q=");
        const float qq = qs ? (float)atof(qs + 2) : 0;
        if (!strstr(cd, "volcomp") || zarr_chunks(z)[0] != 128) return zarr_close(z), fprintf(stderr, "zv3: %s is not 128^3 volcomp (%s)\n", p, cd), 1;
        zarr_close(z);
        snprintf(q, sizeof q, "%s/%d", out, l);
        if (level(p, q, sh, qq, &files, &bytes)) return fprintf(stderr, "zv3: level %d failed\n", l), 1;
        printf("zv3: level %d: %lld x %lld x %lld, volcomp q %g\n", l, (long long)sh[0], (long long)sh[1], (long long)sh[2], (double)qq);
    }
    snprintf(p, sizeof p, "%s/zarr.json", out);
    FILE *f = fopen(p, "w");
    if (!f) return 1;
    fprintf(f, "{\n  \"zarr_format\": 3,\n  \"node_type\": \"group\",\n  \"attributes\": {\n    \"ome\": {\n      \"version\": \"0.5\",\n      \"multiscales\": [\n        {\n"
               "          \"version\": \"0.5\",\n          \"name\": \"%s\",\n          \"axes\": [{\"name\": \"z\", \"type\": \"space\"}, {\"name\": \"y\", \"type\": \"space\"}, {\"name\": \"x\", \"type\": \"space\"}],\n"
               "          \"datasets\": [", name);
    for (int l = 0; l < nl; l++) {
        const double s = (double)(1 << l);
        fprintf(f, "%s\n            {\"path\": \"%d\", \"coordinateTransformations\": [{\"scale\": [%.1f, %.1f, %.1f], \"type\": \"scale\"}]}", l ? "," : "", l, s, s, s);
    }
    fprintf(f, "\n          ],\n          \"type\": \"downscale\",\n          \"metadata\": {\"source\": \"%s\", \"codec\": \"volcomp\"}\n        }\n      ]\n    }\n  },\n"
               "  \"consolidated_metadata\": null\n}\n", src);
    fclose(f);
    files++;
    printf("zv3: %s: %d levels, %llu files, %llu shard bytes\n", out, nl, (unsigned long long)files, (unsigned long long)bytes);
    return 0;
}
RECON_CMD(zv3, cmd_zv3, "a v2 volcomp pyramid to the archive's zarr v3 sharded layout (chunks copied, not re-encoded): zv3 --group G --out OUT.zarr --name N");

static int cmd_zpyr(int argc, char **argv)
{
    static const char *const known[] = {"group", "levels", nullptr};
    const opts o = {argc, argv, known};
    const char *g = opt_s(&o, "group", nullptr);
    if (opt_check(&o, "--group G (G/0: a local v2 array) [--levels 6]  (env RECON_PYR_Q: the levels' volcomp q)") || !g) return 2;
    return zarr_pyramid(g, (int)opt_i(&o, "levels", 6)) != 0;
}
RECON_CMD(zpyr, cmd_zpyr, "levels 1.. of a v2 pyramid by 2x mean (volcomp keeps its codec): zpyr --group G [--levels 6]");

/* recon zpack: a u8 zarr's voxels into a v2 volcomp array at another q, layer by layer (a lossless level into the one that is kept) */
static int cmd_zpack(int argc, char **argv)
{
    static const char *const known[] = {"zarr", "out", "q", nullptr};
    const opts o = {argc, argv, known};
    const char *p = opt_s(&o, "zarr", nullptr), *out = opt_s(&o, "out", nullptr);
    if (opt_check(&o, "--zarr IN --out OUT.zarr [--q 1]") || !p || !out) return 2;
    zarr *Z = zarr_open(p, nullptr, 0);
    if (!Z) return 1;
    const int64_t *s = zarr_shape(Z), n[3] = {s[0], s[1], s[2]};
    zarr *W = zarr_create_c(out, 0, n, (int[]){128, 128, 128}, ZARR_VOLCOMP, (float)opt_f(&o, "q", 1), zarr_voxel_um(Z), nullptr);
    uint8_t *b = xmalloc((size_t)(n[1] * n[2]) * 128);
    int rc = !W;
    double e = 0, m = 0;
    uint8_t *c = xmalloc((size_t)(n[1] * n[2]) * 128);
    for (int64_t z = 0; z < n[0] && !rc; z += 128) {
        const int64_t k[3] = {n[0] - z < 128 ? n[0] - z : 128, n[1], n[2]}, at[3] = {z, 0, 0};
        rc = zarr_read(Z, at, k, b) || zarr_write(W, at, k, b) || zarr_read(W, at, k, c);
        if (!rc) e += u8_sqerr(b, c, k[0] * k[1] * k[2], &m);
    }
    if (!rc) printf("zpack: %lld x %lld x %lld -> %s (%s); error over the voxels that are not 0: rms %.3f levels over %.0f voxels\n", (long long)n[0], (long long)n[1], (long long)n[2], out, zarr_codec(W), m > 0 ? sqrt(e / m) : 0, m);
    if (W) zarr_close(W);
    zarr_close(Z), free(b), free(c);
    return rc;
}
RECON_CMD(zpack, cmd_zpack, "a u8 zarr into a v2 volcomp array at another q, with the error it makes: zpack --zarr IN --out OUT.zarr [--q 1]");
