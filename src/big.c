/* malloc's large blocks, kept for reuse. The threads here take and give back buffers of 0.2 to 100 MB for every chunk, frame and band;
   the C library keeps 256 MB of them, the rest goes back to the kernel and is faulted in again page by page, all threads waiting on one
   lock of the address space (reading 128 slices of 6784 x 6912 on 16 threads: 9.1 M faults, 107 s of system time beside 54 s of work).
   From BIG up, blocks come from one reserved range, by size classes a quarter of a power of two apart, and freed ones stay in memory up
   to a sixteenth of the memory there is; past that their pages are given back, not their place. Smaller ones are the C library's
   (a static program's own malloc takes the place of microc's, whose functions stay under __mcc_real_*). */
#include "recon.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#if defined(__linux__)
void *__mcc_real_malloc(size_t), *__mcc_real_calloc(size_t, size_t), *__mcc_real_realloc(void *, size_t), *__mcc_real_memalign(size_t, size_t);
void __mcc_real_free(void *);
#define BIG ((size_t)1 << 17)
#define TOP ((size_t)1 << 30)
#define VA ((size_t)1 << 40)
enum { GR = 15, NCLS = 4 * 13 + 1 };
typedef struct blk { struct blk *next; size_t resident; } blk;
static uint8_t *base;
static uint8_t cls[VA >> GR];   /* a block's class, by its first granule */
static size_t used, kept, cap;
static blk *head[NCLS];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static void begin(void)
{
    void *p = mmap(nullptr, VA, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    double lim = 0;   /* (not what is free: files in the page cache count as used there) */
    recon_mem_avail(&lim);
    const double c = lim / 16;
    cap = c > 256e6 ? (size_t)c : (size_t)256e6;
    base = p == MAP_FAILED ? nullptr : p;
}
static size_t size_of(int c) { const size_t b = BIG << (c > 0 ? (c - 1) / 4 : 0); return c > 0 ? b + b / 4 * (size_t)((c - 1) % 4 + 1) : BIG; }
static int class_of(size_t n)
{
    int c = 0;
    while (size_of(c) < n) c++;
    return c;
}
static void *take(size_t n, int zero)   /* nullptr: not from here */
{
    pthread_once(&once, begin);
    if (!base || n > TOP) return nullptr;
    const int c = class_of(n);
    const size_t sz = size_of(c);
    pthread_mutex_lock(&mu);
    blk *b = head[c];
    if (b) {
        head[c] = b->next;
        const size_t res = b->resident;
        kept -= res;
        pthread_mutex_unlock(&mu);
        if (zero && res) memset(b, 0, n);
        else if (zero) memset(b, 0, sizeof *b);
        return b;
    }
    const size_t at = used;
    if (at + sz <= VA) used += sz;
    pthread_mutex_unlock(&mu);
    if (at + sz > VA) return nullptr;
    cls[at >> GR] = (uint8_t)c;
    return base + at;
}
static int mine(const void *p) { return base && (const uint8_t *)p >= base && (const uint8_t *)p < base + VA; }
static size_t mine_size(const void *p) { return size_of(cls[(size_t)((const uint8_t *)p - base) >> GR]); }
static void give(void *p)
{
    const int c = cls[(size_t)((uint8_t *)p - base) >> GR];
    const size_t sz = size_of(c);
    blk *b = p;
    pthread_mutex_lock(&mu);
    const int keep = kept + sz <= cap;
    if (keep) kept += sz;
    pthread_mutex_unlock(&mu);
    if (!keep) madvise(p, sz, MADV_DONTNEED);
    b->resident = keep ? sz : 0;
    pthread_mutex_lock(&mu);
    b->next = head[c], head[c] = b;
    pthread_mutex_unlock(&mu);
}
void *malloc(size_t n)
{
    void *p = n >= BIG ? take(n, 0) : nullptr;
    return p ? p : __mcc_real_malloc(n);
}
void *calloc(size_t k, size_t n)
{
    void *p = k && n && n <= SIZE_MAX / k && k * n >= BIG ? take(k * n, 1) : nullptr;
    return p ? p : __mcc_real_calloc(k, n);
}
void free(void *p)
{
    if (!p) return;
    if (mine(p)) give(p);
    else __mcc_real_free(p);
}
void *realloc(void *p, size_t n)
{
    if (!p) return malloc(n);
    if (!mine(p)) return __mcc_real_realloc(p, n);
    const size_t have = mine_size(p);
    if (n <= have && n >= have / 2) return p;
    void *q = malloc(n);
    if (!q) return nullptr;
    memcpy(q, p, n < have ? n : have);
    free(p);
    return q;
}
int posix_memalign(void **p, size_t al, size_t n)
{
    void *q = n >= BIG && al <= 4096 ? take(n, 0) : nullptr;
    if (!q && !(q = __mcc_real_memalign(al, n))) return ENOMEM;
    *p = q;
    return 0;
}
void *aligned_alloc(size_t al, size_t n)
{
    void *q = n >= BIG && al <= 4096 ? take(n, 0) : nullptr;
    return q ? q : __mcc_real_memalign(al, n);
}

/* threads that take, fill, grow, check and give back blocks of 1 byte to 40 MB: every block keeps its bytes, calloc's are zero, and a
   second round takes hardly a new page */
static _Atomic int bad;
static void big_thread(void *u, int64_t t)
{
    uint64_t r = 88172645463325252ull + (uint64_t)t * 977;
    uint8_t *p[8] = {nullptr};
    size_t n[8] = {0};
    for (int i = 0; i < 200; i++) {
        r ^= r << 13, r ^= r >> 7, r ^= r << 17;
        const int k = (int)(r >> 8 & 7);
        if (p[k]) {
            for (size_t j = 0; j < n[k]; j += 4093) bad |= p[k][j] != (uint8_t)(j + (size_t)k + (size_t)t);
            if (r >> 12 & 1) {
                const size_t m = n[k] / 2 + (r >> 20) % (n[k] + 1) + 1;
                p[k] = realloc(p[k], m);
                for (size_t j = 0; j < (m < n[k] ? m : n[k]); j += 4093) bad |= p[k][j] != (uint8_t)(j + (size_t)k + (size_t)t);
            }
            free(p[k]), p[k] = nullptr;
            continue;
        }
        n[k] = (size_t)1 << (r >> 16) % 25, n[k] += (r >> 24) % n[k];
        if (r >> 13 & 1) {
            p[k] = calloc(n[k], 1);
            for (size_t j = 0; j < n[k]; j++) bad |= p[k][j];
        } else if (posix_memalign((void **)&p[k], 64, n[k]) || (uintptr_t)p[k] % 64) bad |= 1;
        for (size_t j = 0; j < n[k]; j += 4093) p[k][j] = (uint8_t)(j + (size_t)k + (size_t)t);
    }
    for (int k = 0; k < 8; k++) free(p[k]);
    (void)u;
}
static int test_big(void)
{
    struct rusage a, b;
    par_for(16, big_thread, nullptr);
    getrusage(RUSAGE_SELF, &a);
    for (int i = 0; i < 100; i++) {
        uint8_t *q[4];
        for (int k = 0; k < 4; k++) q[k] = malloc((size_t)(k + 1) << 21), memset(q[k], i, (size_t)(k + 1) << 21);
        for (int k = 0; k < 4; k++) free(q[k]);
    }
    getrusage(RUSAGE_SELF, &b);
    const long f = b.ru_minflt - a.ru_minflt;
    printf("big: %ld page faults in 100 rounds of 20 MB (5000 is each page once)\n", f);
    return bad || f > 12000;
}
RECON_TEST(big);
#endif
