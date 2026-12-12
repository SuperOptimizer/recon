/* recon's run report (obs.h): stage times against their floors, the device's idle gaps, the bound and its fix */
#include "obs.h"
#include "recon.h"
#include <dirent.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void obs_add(obs *a, const obs *b)
{
    a->wall += b->wall, a->boxes += b->boxes, a->frames += b->frames;
    a->threads = a->threads > b->threads ? a->threads : b->threads;
    for (int i = 0; i < OBS_CPU; i++) a->cpu_s[i] += b->cpu_s[i];
    a->io_hit_b += b->io_hit_b, a->io_miss_b += b->io_miss_b, a->io_src_b += b->io_src_b, a->fetch_s += b->fetch_s;
    a->gpu |= b->gpu, a->g_busy += b->g_busy;
    for (int i = 0; i < OBS_GPU; i++) a->g_ms[i] += b->g_ms[i], a->g_floor_ms[i] += b->g_floor_ms[i];
    a->g_idle += b->g_idle, a->g_gaps += b->g_gaps, a->g_idle_max = a->g_idle_max > b->g_idle_max ? a->g_idle_max : b->g_idle_max;
    if (!(a->dram_gbs > 0)) a->dram_gbs = b->dram_gbs, a->h2d_gbs = b->h2d_gbs, a->h2d_pin_gbs = b->h2d_pin_gbs, a->fp32_tflops = b->fp32_tflops;
    a->write_s += b->write_s, a->write_b += b->write_b;
}

double obs_disk_gbs(void)
{
    static double gbs = -1;
    if (gbs >= 0) return gbs;
    gbs = 0;
    const char *d = getenv("RECON_UPC_CACHE");
    DIR *D = d && *d && strcmp(d, "off") ? opendir(d) : nullptr;
    if (!D) return gbs;
    char best[1400] = "";
    long long bs = 0;
    for (struct dirent *e; (e = readdir(D));) {
        char p[1400];
        struct stat st;
        snprintf(p, sizeof p, "%s/%s", d, e->d_name);
        if (e->d_name[0] != '.' && !stat(p, &st) && S_ISREG(st.st_mode) && st.st_size > bs) bs = st.st_size, snprintf(best, sizeof best, "%s", p);
    }
    closedir(D);
    const int fd = best[0] ? open(best, O_RDONLY) : -1;
    if (fd < 0) return gbs;
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   /* from the disk, not the page cache */
    enum { BS = 1 << 22 };
    char *buf = xmalloc(BS);
    const double t0 = now_s();
    long long n = 0;
    for (ssize_t r; n < (256LL << 20) && (r = read(fd, buf, BS)) > 0;) n += r;
    const double t = now_s() - t0;
    free(buf), close(fd);
    if (n > (16LL << 20) && t > 0) gbs = n / t / 1e9;
    return gbs;
}

typedef struct { const char *layer, *key; double t, floor, est; char reason[256], fix[256]; } stage;

static void rem(FILE *f, const stage *s, int tier)
{
    if (s->est >= 0) fprintf(f, "recon-remark v1\t%s\t%d\t%s\t%.1f\t%s\t%s\n", s->layer, tier, s->key, s->est * 1e3, s->reason, s->fix);
    else fprintf(f, "recon-remark v1\t%s\t%d\t%s\t-\t%s\t%s\n", s->layer, tier, s->key, s->reason, s->fix);
}

static stage *add(stage *v, int *n, const char *layer, const char *key, double t, double floor, const char *fix, const char *fmt, ...)
{
    stage *s = &v[(*n)++];
    *s = (stage){.layer = layer, .key = key, .t = t, .floor = floor, .est = floor >= 0 ? (t > floor ? t - floor : 0) : t};
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s->reason, sizeof s->reason, fmt, ap);
    va_end(ap);
    snprintf(s->fix, sizeof s->fix, "%s", fix);
    return s;
}

void obs_report(const obs *o, const char *what)
{
    if (!(o->wall > 0)) return;
    const int T = o->threads > 0 ? o->threads : 1;
    stage v[24];
    int n = 0;
    char fx[256];
    /* io: the cache's fetches (from the source share), then the local reads (inside the decode threads) */
    if (o->io_miss_b > 0) {
        const double r = o->io_miss_b / (o->fetch_s > 0 ? o->fetch_s : 1e-9) / 1e6;
        add(v, &n, "io", "io.fetch", o->fetch_s / T, -1,
            "warm the cache first (a run over the same region) or raise RECON_UPC_CACHE_GB; the source share is the floor here",
            "%.2f GB fetched into the projection cache at %.0f MB/s (%.1f thread s, %.1f s of wall across %d threads)", o->io_miss_b / 1e9, r, o->fetch_s,
            o->fetch_s / T, T);
    }
    const double dk = obs_disk_gbs(), rb = o->io_hit_b + o->io_miss_b;
    if (rb > 0 && dk > 0)
        add(v, &n, "io", "io.read", rb / (dk * 1e9), rb / (dk * 1e9), "-",
            "%.2f GB of containers read from the cache: %.1f s at the disk's %.2f GB/s (measured; part of cpu.decode's time)", rb / 1e9, rb / (dk * 1e9), dk);
    if (o->io_src_b > 0) {
        snprintf(fx, sizeof fx, "set RECON_UPC_CACHE=DIR on a local disk: repeat runs then read it instead of the source");
        add(v, &n, "io", "io.read", 0, -1, fx, "%.2f GB of containers read straight from the source (no projection cache; inside cpu.decode)",
            o->io_src_b / 1e9);
        v[n - 1].est = -1;
    }
    /* cpu stages, as wall shares of the run's threads */
    static const char *const ck[OBS_CPU] = {"cpu.decode", "cpu.prep", "cpu.phase", "cpu.filter", "cpu.bp"},
                             *const cn[OBS_CPU] = {"decode (read + decompress)", "flat field + stitch", "phase retrieval", "ramp filter", "backprojection"};
    for (int i = 0; i < OBS_CPU; i++) {
        double t = o->cpu_s[i];
        if (i == 0) t -= o->fetch_s;
        if (!(t > 0)) continue;
        const int feed = o->gpu && i == 4;   /* with the device: the threads' time inside its calls, waiting on its lock included */
        const char *fix = i == 0   ? "decode-bound: more RECON_THREADS, or fewer rows per frame (a box nearer the detector's middle rows)"
                          : i == 1 ? "flat field + stitch on the CPU: more RECON_THREADS, or move them to the device pipeline"
                          : feed   ? "-"
                                   : "the CPU path: --gpu 1";
        add(v, &n, "cpu", feed ? "cpu.feed" : ck[i], t / T, -1, fix, "%s: %.1f thread s, %.1f s of wall across %d threads, %.2f ms a frame",
            feed ? "in the device's calls (waiting on its lock included)" : cn[i], t, t / T, T, o->frames ? t * 1e3 / o->frames : 0.0);
    }
    if (o->gpu) {
        static const char *const gk[OBS_GPU] = {"gpu.upload", "gpu.phase", "gpu.filter", "gpu.sino", "gpu.final"},
                                 *const gm[OBS_GPU] = {"bytes at the pinned host-to-device bandwidth", "Paganin FFTs' bytes at DRAM bandwidth",
                                                       "ramp-filter FFTs' bytes at DRAM bandwidth", "sinogram accumulation's bytes at DRAM bandwidth",
                                                       "the two-level sums' shared-memory reads at its bandwidth, or sinograms read and box written at DRAM bandwidth"};
        for (int i = 0; i < OBS_GPU; i++) {
            if (!(o->g_ms[i] > 0)) continue;
            const double t = o->g_ms[i] * 1e-3, fl = o->g_floor_ms[i] * 1e-3, x = fl > 0 ? t / fl : 0;
            const char *fix = i == 0   ? (o->h2d_pin_gbs > 1.3 * o->h2d_gbs ? "pageable uploads: stage the frames in pinned memory" : "-")
                              : i == 4 ? "two-level backprojection: a larger --hbp-err (0.2 px) trades accuracy for time"
                              : x <= 4 ? "-"
                              : i == 3 ? "sino_k walks a batch's frames serially per thread: one thread per (frame, slice, column) or a larger --batch"
                                       : "far above its memory floor: batch more frames per FFT or fuse the elementwise passes into it";
            add(v, &n, "gpu", gk[i], t, fl, fix, "%.2f s on the device, floor %.2f s (%s; %.1fx)", t, fl, gm[i], x);
        }
        if (o->g_idle > 0)
            add(v, &n, "gpu", "gpu.idle", o->g_idle, 0,
                o->g_idle > 0.3 * o->wall ? "the device waits on the CPU stages: more RECON_THREADS, or flat field + stitch on the device" : "-",
                "%.1f s idle between calls (%.0f %% of the run), %lld gaps over 5 ms, the longest %.0f ms", o->g_idle, 100 * o->g_idle / o->wall,
                (long long)o->g_gaps, o->g_idle_max * 1e3);
    }
    if (o->write_s > 0)
        add(v, &n, "write", "write", o->write_s, dk > 0 ? o->write_b / (dk * 1e9) : -1, "-", "%.2f GB written in %.2f s (%.0f MB/s)%s", o->write_b / 1e9,
            o->write_s, o->write_b / o->write_s / 1e6, dk > 0 ? "; floor at the disk's read bandwidth" : "");
    /* the bound: the largest wall share (cpu stages run in parallel with the device; gpu.idle is a symptom, not a stage) */
    int b = -1;
    for (int i = 0; i < n; i++)
        if (strcmp(v[i].key, "gpu.idle") && strcmp(v[i].key, "io.read") && strcmp(v[i].key, "cpu.feed") && (b < 0 || v[i].t > v[b].t)) b = i;
    printf("%s: run report: %.1f s for %lld frames in %d box%s, %d threads%s\n", what, o->wall, (long long)o->frames, o->boxes, o->boxes == 1 ? "" : "es", T,
           o->gpu ? "" : " (CPU path)");
    if (o->gpu)
        printf("%s: device floors: DRAM %.0f GB/s, host-to-device %.1f GB/s pageable / %.1f pinned, FP32 %.1f TFLOP/s\n", what, o->dram_gbs, o->h2d_gbs,
               o->h2d_pin_gbs, o->fp32_tflops);
    for (int i = 0; i < n; i++) printf("%s:   %-10s %7.2f s  %s\n", what, v[i].key, v[i].t, v[i].reason);
    if (b >= 0) printf("%s: slowest stage %s, %.1f s (%.0f %% of the run): %s\n", what, v[b].key, v[b].t, 100 * v[b].t / o->wall, v[b].fix);
    const char *rp = getenv("RECON_REMARKS");
    FILE *f = rp && *rp ? fopen(rp, "a") : nullptr;
    for (int i = 0; i < n; i++) rem(stdout, &v[i], i == b ? 1 : 2);
    for (int i = 0; f && i < n; i++) rem(f, &v[i], i == b ? 1 : 2);
    if (f) fclose(f);
    fflush(stdout);
}
