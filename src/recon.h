#pragma once
#ifdef __cplusplus   /* the CUDA C sources (.cu) compile as C++ */
extern "C" {
#endif
/* recon: tomographic reconstruction of the ESRF BM18 scroll scans, C23 host code, CUDA C kernels built by microc.
   Registries: entries are collected by the linker into sections, no central table.
   RECON_TEST(name) after "int test_name(void)" (0 = pass, RECON_SKIP = what it needs is absent; it prints why first);
   RECON_CMD(name, fn, "help") with "int fn(int argc, char **argv)": argv[0] is the subcommand, the rest "--key value" pairs. */
#include <stddef.h>
#include <stdint.h>

#define RECON_SKIP 77
typedef struct { const char *name; int (*fn)(void); } recon_test;
typedef struct { const char *name; int (*fn)(int, char **); const char *help; } recon_cmd;
#define RECON_TEST(n) \
    __attribute__((used, section("recon_tests"))) static const recon_test recon_test_##n = {#n, test_##n}
#define RECON_CMD(n, f, h) \
    __attribute__((used, section("recon_cmds"))) static const recon_cmd recon_cmd_##n = {#n, f, h}

/* worker threads: affinity mask and cgroup CPU quota, capped by RECON_THREADS if set (threads.c) */
int recon_threads(void);
/* run fn(u, i) for i in [0, n) on recon_threads() threads, dynamic schedule; returns when all are done */
void par_for(int64_t n, void (*fn)(void *, int64_t), void *u);
double u8_sqerr(const uint8_t *a, const uint8_t *b, int64_t n, double *count);   /* sum of (a - b)^2 where a is not 0, *count += how many: join.c */
double now_s(void);   /* monotonic seconds */
void *xmalloc(size_t n);   /* aborts on failure */
void *xcalloc(size_t n, size_t k);
/* whole file into memory (+1 zero byte); nullptr on failure */
uint8_t *read_all(const char *path, size_t *n);
int write_all(const char *path, const void *b, size_t n);   /* via a temporary file and rename; 0 ok */
/* memory this process may still take, bytes: the host's MemAvailable, or less under a cgroup v2 limit (systemd-run -p MemoryMax=...:
   the least memory.max - memory.current of its cgroup and their parents). cap: the smallest limit (else MemTotal), may be nullptr */
double recon_mem_avail(double *cap);
/* compressed arrays (zf.c): every intermediate array recon writes is a zarr v2 array, blosc-zstd with a byte shuffle (final u8 volumes:
   volcomp q 1, vol / zarr_create_c); dtype "<f4", "<u2", "|u1"...
   chunk: nullptr for 64 along leading axes, 256 along the last two; attrs: a JSON object text or nullptr. Replaces an array at path
   (never a file). 0 ok */
int zf_write(const char *path, const char *dtype, int nd, const int64_t *shape, const int64_t *chunk, const void *data, const char *attrs);
void *zf_read(const char *path, const char *dtype, int nd, int64_t *shape);   /* the whole array (absent chunks 0); nullptr if not one */

/* command-line options: "--key value" pairs. opt_* return the value of --key or the default; opt_check reports unknown keys. */
typedef struct { int argc; char **argv; const char *const *known; } opts;
int opt_check(const opts *o, const char *usage);
const char *opt_s(const opts *o, const char *key, const char *def);
double opt_f(const opts *o, const char *key, double def);
long opt_i(const opts *o, const char *key, long def);

static inline void fp_flush_denormals(void)
{
#ifdef __x86_64__
    unsigned csr;
    __asm__ volatile("stmxcsr %0" : "=m"(csr));
    csr |= 0x8040u;
    __asm__ volatile("ldmxcsr %0" : : "m"(csr));
#endif
}
#ifdef __cplusplus
}
#endif
