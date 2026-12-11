#include "recon.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* worker threads: ultra's count (affinity mask and cgroup quotas, src/threads.c there), capped by RECON_THREADS if set */
int ultra_threads(void);
int recon_threads(void)
{
    static _Atomic int memo;
    int n = memo;
    if (n) return n;
    n = ultra_threads();
    const char *env = getenv("RECON_THREADS");
    if (env && atoi(env) > 0 && atoi(env) < n) n = atoi(env);
    if (n < 1) n = 1;
    memo = n;
    return n;
}

typedef struct { void (*fn)(void *, int64_t); void *u; int64_t n; _Atomic int64_t next; } pjob;
static void *pworker(void *a)
{
    pjob *J = a;
    for (int64_t i; (i = atomic_fetch_add(&J->next, 1)) < J->n;) J->fn(J->u, i);
    return nullptr;
}
void par_for(int64_t n, void (*fn)(void *, int64_t), void *u)
{
    pjob J = {fn, u, n, 0};
    int T = recon_threads();
    if (T > n) T = (int)n;
    if (T <= 1) {
        for (int64_t i = 0; i < n; i++) fn(u, i);
        return;
    }
    pthread_t th[256];
    if (T > 256) T = 256;
    for (int t = 1; t < T; t++) pthread_create(&th[t], nullptr, pworker, &J);
    pworker(&J);
    for (int t = 1; t < T; t++) pthread_join(th[t], nullptr);
}
double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) fprintf(stderr, "recon: out of memory (%zu bytes)\n", n), abort();
    return p;
}
void *xcalloc(size_t n, size_t k)
{
    void *p = calloc(n ? n : 1, k ? k : 1);
    if (!p) fprintf(stderr, "recon: out of memory (%zu x %zu bytes)\n", n, k), abort();
    return p;
}
uint8_t *read_all(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = sz >= 0 ? malloc((size_t)sz + 1) : nullptr;
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) {
        free(b), fclose(f);
        return nullptr;
    }
    fclose(f);
    b[sz] = 0;
    *n = (size_t)sz;
    return b;
}
static double meminfo(const char *key)   /* bytes */
{
    FILE *f = fopen("/proc/meminfo", "r");
    char ln[256];
    double kb = 0;
    const size_t kn = strlen(key);
    while (f && fgets(ln, sizeof ln, f))
        if (!strncmp(ln, key, kn) && ln[kn] == ':') {
            kb = strtod(ln + kn + 1, nullptr);
            break;
        }
    if (f) fclose(f);
    return kb * 1024;
}
static double cg_num(const char *dir, const char *name)   /* a cgroup file's number; -1 for "max" or absent */
{
    char p[4400], b[64] = "";
    snprintf(p, sizeof p, "/sys/fs/cgroup%s/%s", dir, name);
    FILE *f = fopen(p, "r");
    const int ok = f && fgets(b, sizeof b, f);
    if (f) fclose(f);
    return ok && b[0] >= '0' && b[0] <= '9' ? strtod(b, nullptr) : -1;
}
double recon_mem_avail(double *cap)
{
    double av = meminfo("MemAvailable"), lim = meminfo("MemTotal");
    char cg[4096] = "";
    FILE *f = fopen("/proc/self/cgroup", "r");
    char ln[4200];
    while (f && fgets(ln, sizeof ln, f))
        if (!strncmp(ln, "0::", 3)) {
            snprintf(cg, sizeof cg, "%s", ln + 3);
            cg[strcspn(cg, "\n")] = 0;
        }
    if (f) fclose(f);
    for (size_t n = strlen(cg); n > 1;) {   /* the cgroup, then each parent */
        const double mx = cg_num(cg, "memory.max"), cur = cg_num(cg, "memory.current");
        if (mx >= 0 && cur >= 0) {
            if (mx - cur < av) av = mx - cur;
            if (mx < lim) lim = mx;
        }
        char *s = strrchr(cg, '/');
        if (!s || s == cg) break;
        *s = 0, n = strlen(cg);
    }
    if (cap) *cap = lim;
    return av > 0 ? av : 0;
}

int write_all(const char *path, const void *b, size_t n)
{
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    const int bad = fwrite(b, 1, n, f) != n;
    if (fclose(f) || bad || rename(tmp, path)) {
        remove(tmp);
        return -1;
    }
    return 0;
}
static int opt_find(const opts *o, const char *key)
{
    for (int i = 1; i + 1 < o->argc; i += 2)
        if (o->argv[i][0] == '-' && o->argv[i][1] == '-' && !strcmp(o->argv[i] + 2, key)) return i + 1;
    return 0;
}
int opt_check(const opts *o, const char *usage)
{
    int bad = !(o->argc & 1);
    for (int i = 1; i < o->argc && !bad; i += 2) {
        int ok = 0;
        for (const char *const *k = o->known; k && *k; k++) ok |= o->argv[i][0] == '-' && o->argv[i][1] == '-' && !strcmp(o->argv[i] + 2, *k);
        if (!ok) fprintf(stderr, "%s: unknown option %s\n", o->argv[0], o->argv[i]), bad = 1;
    }
    if (bad) fprintf(stderr, "usage: recon %s %s\n", o->argv[0], usage);
    return bad;
}
const char *opt_s(const opts *o, const char *key, const char *def) { const int i = opt_find(o, key); return i ? o->argv[i] : def; }
double opt_f(const opts *o, const char *key, double def) { const int i = opt_find(o, key); return i ? atof(o->argv[i]) : def; }
long opt_i(const opts *o, const char *key, long def) { const int i = opt_find(o, key); return i ? atol(o->argv[i]) : def; }

static int threads_cmd(int argc, char **argv)
{
    (void)argv;
    if (argc != 1) { fprintf(stderr, "usage: recon threads\n"); return 2; }
    printf("%d worker threads (sysconf says %ld online CPUs)\n", recon_threads(), sysconf(_SC_NPROCESSORS_ONLN));
    return 0;
}
RECON_CMD(threads, threads_cmd, "worker threads this process uses (affinity, cgroup quota, RECON_THREADS)");

/* recon_mem_avail: positive, within its cap (under systemd-run -p MemoryMax=8G: cap 8 GB) */
static int test_mem_avail(void)
{
    double cap;
    const double av = recon_mem_avail(&cap);
    printf("mem_avail: %.2f GB available, cap %.2f GB\n", av / 1e9, cap / 1e9);
    return !(av > 0 && av <= cap);
}
RECON_TEST(mem_avail);
