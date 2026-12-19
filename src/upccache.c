/* A bounded LRU disk cache of the compressed projection containers (.h5.upc), so repeat runs over the same region read a local disk
   instead of a network share (measured over SFTP: 23-35 MB/s aggregate, against ~125-170 frames/s of local decode on 8-24 threads, 2026-12-04).
   One flat directory, RECON_UPC_CACHE (unset, empty or "off": no cache), one byte budget RECON_UPC_CACHE_GB (default 120):
   a hit refreshes the file's mtime; a miss copies the source in (temporary name, then rename, so concurrent readers never see a partial
   file); when the directory's total passes the budget the oldest files (mtime) are deleted until it is at 90 %, as ultra's zarr cache does
   (7642e3e). Files another process has open stay readable after deletion. Any failure falls back to the source path. */
#include "recon.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int state;                /* 0 unknown, 1 on, -1 off */
static char dir[1024];
static long long budget, total;  /* bytes */
static long long hits, misses;
static double hit_b, miss_b, src_b, fetch_s;   /* the run report (obs.h): container bytes and fetch seconds */

typedef struct { char name[512]; long long size; struct timespec t; } ent;
static int cmpent(const void *a, const void *b)
{
    const ent *x = a, *y = b;
    return x->t.tv_sec != y->t.tv_sec ? (x->t.tv_sec < y->t.tv_sec ? -1 : 1) : (x->t.tv_nsec < y->t.tv_nsec ? -1 : x->t.tv_nsec > y->t.tv_nsec);
}

/* the directory's files; their total in *sum */
static ent *scan(int *n, long long *sum)
{
    DIR *d = opendir(dir);
    *n = 0, *sum = 0;
    if (!d) return nullptr;
    int cap = 256;
    ent *e = xmalloc(sizeof *e * (size_t)cap);
    struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.' || strlen(de->d_name) >= sizeof e->name) continue;
        char p[1600];
        struct stat st;
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        if (stat(p, &st) || !S_ISREG(st.st_mode)) continue;
        if (*n == cap) e = realloc(e, sizeof *e * (size_t)(cap *= 2));
        snprintf(e[*n].name, sizeof e->name, "%s", de->d_name);
        e[*n].size = st.st_size, e[*n].t = st.st_mtim, *sum += st.st_size, (*n)++;
    }
    closedir(d);
    return e;
}

static void evict(void)   /* caller holds mu */
{
    int n;
    long long sum;
    ent *e = scan(&n, &sum);
    if (!e) return;
    total = sum;
    if (total > budget) {
        qsort(e, (size_t)n, sizeof *e, cmpent);
        for (int i = 0; i < n && total > budget / 10 * 9; i++) {
            if (strstr(e[i].name, ".part.")) continue;   /* another process's copy in progress */
            char p[1600];
            snprintf(p, sizeof p, "%s/%s", dir, e[i].name);
            if (!unlink(p)) total -= e[i].size;
        }
    }
    free(e);
}

static int init(void)   /* caller holds mu */
{
    if (state) return state > 0;
    const char *d = getenv("RECON_UPC_CACHE");
    if (!d || !*d || !strcmp(d, "off")) return state = -1, 0;
    snprintf(dir, sizeof dir, "%s", d);
    const char *g = getenv("RECON_UPC_CACHE_GB");
    budget = (long long)((g && *g ? atof(g) : 120.0) * 1e9);
    if (mkdir(dir, 0775) && errno != EEXIST) return state = -1, 0;
    if (access(dir, W_OK)) return state = -1, 0;
    int n;
    ent *e = scan(&n, &total);
    free(e);
    state = 1;
    return 1;
}

static int copyfile(const char *src, const char *dst)
{
    const int a = open(src, O_RDONLY);
    if (a < 0) return -1;
    const int b = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (b < 0) return close(a), -1;
    enum { BS = 1 << 22 };
    char *buf = xmalloc(BS);
    int rc = 0;
    for (;;) {
        const ssize_t r = read(a, buf, BS);
        if (r < 0) { rc = -1; break; }
        if (!r) break;
        for (ssize_t o = 0; o < r;) {
            const ssize_t w = write(b, buf + o, (size_t)(r - o));
            if (w <= 0) { rc = -1; break; }
            o += w;
        }
        if (rc) break;
    }
    free(buf), close(a);
    if (close(b)) rc = -1;
    return rc;
}

void upc_cached(const char *src, char *out, int cap)
{
    snprintf(out, (size_t)cap, "%s", src);
    pthread_mutex_lock(&mu);
    const int on = init();
    pthread_mutex_unlock(&mu);
    struct stat st;
    if (!on) {
        if (!stat(src, &st)) pthread_mutex_lock(&mu), src_b += (double)st.st_size, pthread_mutex_unlock(&mu);
        return;
    }
    /* a converted tree holds X.h5.pbd for X.h5.upc (upc_read's load_tree): cache that file (the decoder reads either by content);
       before, every .pbd tree (the NAS ingests) bypassed the cache and was read over the share each time */
    char alt[1200];
    const size_t sl = strlen(src);
    if (sl > 4 && sl < sizeof alt && !strcmp(src + sl - 4, ".upc") && stat(src, &st)) {
        memcpy(alt, src, sl - 4), memcpy(alt + sl - 4, ".pbd", 5);
        if (!stat(alt, &st)) src = alt;
    }
    /* key: the source path with '/' -> '~' (unique, readable) */
    char key[512];
    const char *s = src;
    if (strlen(s) > 400) s += strlen(s) - 400;
    snprintf(key, sizeof key, "%s", s);
    for (char *c = key; *c; c++)
        if (*c == '/') *c = '~';
    char p[1600];
    snprintf(p, sizeof p, "%s/%s", dir, key);
    if (!stat(p, &st) && st.st_size > 0) {
        utimensat(AT_FDCWD, p, nullptr, 0);   /* most recently used */
        pthread_mutex_lock(&mu), hits++, hit_b += (double)st.st_size, pthread_mutex_unlock(&mu);
        snprintf(out, (size_t)cap, "%s", p);
        return;
    }
    char tmp[1700];
    snprintf(tmp, sizeof tmp, "%s/.part.%d.%lx.%s", dir, (int)getpid(), (unsigned long)pthread_self(), key);
    const double t0 = now_s();
    if (copyfile(src, tmp) || stat(tmp, &st) || rename(tmp, p)) {
        unlink(tmp);
        if (!stat(src, &st)) pthread_mutex_lock(&mu), src_b += (double)st.st_size, pthread_mutex_unlock(&mu);
        return;
    }
    pthread_mutex_lock(&mu);
    misses++, total += st.st_size, miss_b += (double)st.st_size, fetch_s += now_s() - t0;
    if (total > budget) evict();
    pthread_mutex_unlock(&mu);
    snprintf(out, (size_t)cap, "%s", p);
}

void upc_io(double v[4])
{
    pthread_mutex_lock(&mu);
    v[0] = hit_b, v[1] = miss_b, v[2] = src_b, v[3] = fetch_s;
    pthread_mutex_unlock(&mu);
}

void upc_cache_report(void)
{
    pthread_mutex_lock(&mu);
    if (state > 0 && hits + misses)
        printf("recon: projection cache %s: %lld hits, %lld misses (%.0f %% hit), %.1f of %.0f GB\n", dir, hits, misses, 100.0 * hits / (hits + misses),
               total / 1e9, budget / 1e9);
    pthread_mutex_unlock(&mu);
}
