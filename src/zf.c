/* zf: compressed array files. Every array recon writes to disk (roi boxes, frames, cached mean flats and darks, dumps) is a zarr v2
   array, blosc-zstd with a byte shuffle at the element size, its chunks compressed in parallel (a reconstructed f32 box: 82 % of raw;
   plain zstd 92 %). numpy reads one with zarr: zarr.open(path)[:]. Nothing new is written raw; the raw files written before stay
   readable (tools/rvol.py reads both). The volume itself (vol) is a u8 zarr written by zarr.c, compressed on a writer thread. */
#include "recon.h"
#include "json.h"
#include <blosc.h>
#include <dirent.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { ZF_LEVEL = 3, ZF_MAXD = 4 };

typedef struct {
    const char *dir;
    int esize, nd;
    int64_t shape[ZF_MAXD], chunk[ZF_MAXD], grid[ZF_MAXD];
    const uint8_t *src;   /* zf_write */
    uint8_t *dst;         /* zf_read */
    _Atomic int fail;
} zfjob;

static size_t chunk_bytes(const zfjob *J)
{
    size_t cv = (size_t)J->esize;
    for (int d = 0; d < J->nd; d++) cv *= (size_t)J->chunk[d];
    return cv;
}
/* chunk i: its box in the array (lo, n) and its file (dimension separator ".") */
static void chunk_box(const zfjob *J, int64_t i, int64_t lo[], int64_t n[], char *key, size_t kn)
{
    int64_t c[ZF_MAXD];
    for (int d = J->nd - 1; d >= 0; d--) c[d] = i % J->grid[d], i /= J->grid[d];
    int k = snprintf(key, kn, "%s/", J->dir);
    for (int d = 0; d < J->nd; d++) {
        lo[d] = c[d] * J->chunk[d], n[d] = lo[d] + J->chunk[d] <= J->shape[d] ? J->chunk[d] : J->shape[d] - lo[d];
        k += snprintf(key + k, kn - (size_t)k, d ? ".%lld" : "%lld", (long long)c[d]);
    }
}
/* rows between the chunk-shaped buffer t and the array a over the box (lo, n): into t (to_chunk) or out of it */
static void chunk_copy(const zfjob *J, uint8_t *t, uint8_t *a, const int64_t lo[], const int64_t n[], int to_chunk)
{
    const int nd = J->nd;
    const size_t es = (size_t)J->esize, row = (size_t)n[nd - 1] * es;
    int64_t idx[ZF_MAXD] = {0};
    for (;;) {
        int64_t ta = 0, aa = 0;
        for (int d = 0; d < nd - 1; d++) ta = ta * J->chunk[d] + idx[d], aa = aa * J->shape[d] + lo[d] + idx[d];
        ta *= J->chunk[nd - 1], aa = aa * J->shape[nd - 1] + lo[nd - 1];
        if (to_chunk) memcpy(t + (size_t)ta * es, a + (size_t)aa * es, row);
        else memcpy(a + (size_t)aa * es, t + (size_t)ta * es, row);
        int d = nd - 2;
        while (d >= 0 && ++idx[d] == n[d]) idx[d--] = 0;
        if (d < 0) break;
    }
}
static void put_chunk(void *u, int64_t i)
{
    zfjob *J = u;
    if (J->fail) return;
    int64_t lo[ZF_MAXD], n[ZF_MAXD];
    char key[4200];
    chunk_box(J, i, lo, n, key, sizeof key);
    const size_t cv = chunk_bytes(J);
    uint8_t *t = xcalloc(cv, 1), *e = xmalloc(cv + BLOSC_MAX_OVERHEAD);
    chunk_copy(J, t, (uint8_t *)J->src, lo, n, 1);
    size_t z = 0;
    while (z < cv && !t[z]) z++;
    if (z < cv) {   /* an all-zero chunk is not written: zarr reads it as the fill value */
        const int m = blosc_compress_ctx(ZF_LEVEL, BLOSC_SHUFFLE, (size_t)J->esize, cv, t, e, cv + BLOSC_MAX_OVERHEAD, "zstd", 0, 1);
        if (m <= 0 || write_all(key, e, (size_t)m)) J->fail = 1;
    }
    free(t), free(e);
}
static void get_chunk(void *u, int64_t i)
{
    zfjob *J = u;
    if (J->fail) return;
    int64_t lo[ZF_MAXD], n[ZF_MAXD];
    char key[4200];
    chunk_box(J, i, lo, n, key, sizeof key);
    if (access(key, F_OK)) return;   /* absent: fill value 0 (dst is zeroed) */
    const size_t cv = chunk_bytes(J);
    size_t en;
    uint8_t *e = read_all(key, &en), *t = xmalloc(cv);
    if (!e || blosc_decompress_ctx(e, t, cv, 1) != (int)cv) J->fail = 1;
    else chunk_copy(J, t, J->dst, lo, n, 0);
    free(e), free(t);
}

static int is_dir(const char *p)
{
    struct stat s;
    return !stat(p, &s) && S_ISDIR(s.st_mode);
}
/* a directory holding a zarr array of flat chunk files (what zf_write makes): its files, then itself. Anything else is left alone */
static int rm_array(const char *dir)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/.zarray", dir);
    if (access(p, F_OK)) return -1;
    DIR *D = opendir(dir);
    if (!D) return -1;
    int bad = 0;
    for (struct dirent *de; (de = readdir(D));) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        if (is_dir(p) || unlink(p)) bad = 1;
    }
    closedir(D);
    return bad || rmdir(dir) ? -1 : 0;
}

int zf_write(const char *path, const char *dtype, int nd, const int64_t *shape, const int64_t *chunk, const void *data, const char *attrs)
{
    const int es = (int)strtol(dtype + 2, nullptr, 10);
    if (nd < 1 || nd > ZF_MAXD || strlen(dtype) < 3 || es < 1 || es > 8) return fprintf(stderr, "zf: bad array %s\n", path), -1;
    struct stat st;
    if (!stat(path, &st) && !S_ISDIR(st.st_mode)) return fprintf(stderr, "zf: %s exists and is not a zarr array (not overwritten)\n", path), -1;
    char tmp[4200], old[4200], m[1024];
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)getpid());
    snprintf(old, sizeof old, "%s.old%d", path, (int)getpid());
    zfjob J = {.dir = tmp, .esize = es, .nd = nd, .src = data};
    int64_t nc = 1;
    for (int d = 0; d < nd; d++) {
        J.shape[d] = shape[d];
        const int64_t cap = d + 2 < nd ? 64 : 256;   /* default chunks: 64 along leading axes, 256 along the last two */
        J.chunk[d] = chunk && chunk[d] > 0 ? chunk[d] : shape[d] < cap ? shape[d] : cap;
        if (J.shape[d] < 1) return fprintf(stderr, "zf: empty array %s\n", path), -1;
        J.grid[d] = (J.shape[d] + J.chunk[d] - 1) / J.chunk[d], nc *= J.grid[d];
    }
    if (chunk_bytes(&J) > (size_t)1 << 30) return fprintf(stderr, "zf: chunks of %s over 1 GB\n", path), -1;
    int k = snprintf(m, sizeof m, "{\"chunks\": [");
    for (int d = 0; d < nd; d++) k += snprintf(m + k, sizeof m - (size_t)k, d ? ", %lld" : "%lld", (long long)J.chunk[d]);
    k += snprintf(m + k, sizeof m - (size_t)k,
                  "], \"compressor\": {\"blocksize\": 0, \"clevel\": %d, \"cname\": \"zstd\", \"id\": \"blosc\", \"shuffle\": 1}, "
                  "\"dimension_separator\": \".\", \"dtype\": \"%s\", \"fill_value\": 0, \"filters\": null, \"order\": \"C\", \"shape\": [",
                  ZF_LEVEL, dtype);
    for (int d = 0; d < nd; d++) k += snprintf(m + k, sizeof m - (size_t)k, d ? ", %lld" : "%lld", (long long)J.shape[d]);
    snprintf(m + k, sizeof m - (size_t)k, "], \"zarr_format\": 2}\n");
    char p[4300];
    int bad = mkdir(tmp, 0775) != 0;
    snprintf(p, sizeof p, "%s/.zarray", tmp);
    bad = bad || write_all(p, m, strlen(m));
    snprintf(p, sizeof p, "%s/.zattrs", tmp);
    bad = bad || (attrs && write_all(p, attrs, strlen(attrs)));
    if (!bad) par_for(nc, put_chunk, &J), bad = J.fail;
    const int had = is_dir(path);
    if (!bad && had && rename(path, old)) bad = 1;
    if (!bad && rename(tmp, path)) {
        bad = 1;
        if (had) rename(old, path);
    }
    if (bad) {
        rm_array(tmp);
        return fprintf(stderr, "zf: cannot write %s\n", path), -1;
    }
    if (had && rm_array(old)) fprintf(stderr, "zf: the previous %s is left at %s (not an array of flat chunk files)\n", path, old);
    return 0;
}

void *zf_read(const char *path, const char *dtype, int nd, int64_t *shape)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/.zarray", path);
    size_t n;
    uint8_t *b = read_all(p, &n);
    json *j = b ? json_parse((const char *)b, n) : nullptr;
    free(b);
    if (!j) return nullptr;
    zfjob J = {.dir = path, .esize = (int)strtol(dtype + 2, nullptr, 10), .nd = nd};
    const json *sh = json_get(j, "shape"), *ch = json_get(j, "chunks");
    int ok = nd >= 1 && nd <= ZF_MAXD && !strcmp(json_str(json_get(j, "dtype"), ""), dtype) &&
             !strcmp(json_str(json_path(j, "compressor.id"), ""), "blosc") && !strcmp(json_str(json_get(j, "order"), "C"), "C") &&
             !strcmp(json_str(json_get(j, "dimension_separator"), "."), ".") && json_num(json_get(j, "fill_value"), 0) == 0 &&
             sh && ch && !json_at(sh, (size_t)nd) && !json_at(ch, (size_t)nd);
    int64_t nv = 1, nc = 1;
    for (int d = 0; ok && d < nd; d++) {
        J.shape[d] = (int64_t)json_num(json_at(sh, (size_t)d), 0), J.chunk[d] = (int64_t)json_num(json_at(ch, (size_t)d), 0);
        ok = J.shape[d] > 0 && J.chunk[d] > 0;
        if (ok) J.grid[d] = (J.shape[d] + J.chunk[d] - 1) / J.chunk[d], nc *= J.grid[d], nv *= J.shape[d];
    }
    json_free(j);
    if (!ok || chunk_bytes(&J) > (size_t)1 << 30) return fprintf(stderr, "zf: %s is not a %dD %s array zf reads\n", path, nd, dtype), nullptr;
    J.dst = xcalloc((size_t)nv, (size_t)J.esize);
    par_for(nc, get_chunk, &J);
    if (J.fail) return fprintf(stderr, "zf: cannot read %s\n", path), free(J.dst), nullptr;
    for (int d = 0; d < nd; d++) shape[d] = J.shape[d];
    return J.dst;
}

/* round trips: f32 3D with edge chunks and an all-zero chunk, u16 2D, overwrite of an existing array */
int test_zf_rt(void)
{
    char dir[] = "/tmp/recon-zf-XXXXXX", p[256];
    if (!mkdtemp(dir)) return 1;
    snprintf(p, sizeof p, "%s/a.zarr", dir);
    const int64_t s[3] = {5, 37, 70}, c[3] = {2, 16, 32};
    float *a = xmalloc(sizeof(float) * 5 * 37 * 70);
    for (int i = 0; i < 5 * 37 * 70; i++) a[i] = i / (37 * 70) == 1 ? 0.0f : (float)i * 0.37f - 100;
    int bad = zf_write(p, "<f4", 3, s, c, a, "{\"t\": 1}") || zf_write(p, "<f4", 3, s, c, a, nullptr);
    int64_t g[3] = {0};
    float *b = bad ? nullptr : zf_read(p, "<f4", 3, g);
    bad = bad || !b || g[0] != 5 || g[1] != 37 || g[2] != 70 || memcmp(a, b, sizeof(float) * 5 * 37 * 70);
    free(b);
    snprintf(p, sizeof p, "%s/b.zarr", dir);
    const int64_t s2[2] = {300, 9};
    uint16_t *u = xmalloc(2 * 300 * 9);
    for (int i = 0; i < 300 * 9; i++) u[i] = (uint16_t)(i * 7919);
    bad = bad || zf_write(p, "<u2", 2, s2, nullptr, u, nullptr);
    uint16_t *v = bad ? nullptr : zf_read(p, "<u2", 2, g);
    bad = bad || !v || g[0] != 300 || g[1] != 9 || memcmp(u, v, 2 * 300 * 9) || zf_read(p, "<f4", 2, g);
    free(u), free(v), free(a);
    snprintf(p, sizeof p, "%s/a.zarr", dir);
    rm_array(p);
    snprintf(p, sizeof p, "%s/b.zarr", dir);
    rm_array(p);
    rmdir(dir);
    if (bad) fprintf(stderr, "zf: round trip failed\n");
    return bad;
}
RECON_TEST(zf_rt);
