/* The acquisition model of a BM18 scroll scan, read from the BLISS master files (see acq.h), or of a DLS I12 height (nx.h). */
#include "acq.h"
#include "h5.h"
#include "nx.h"
#include "recon.h"
#include "upc.h"
#include <zstd.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int cmpstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* least-squares slope and intercept of y on x over k points */
static void fit(const double *x, const double *y, int64_t k, double *a, double *b)
{
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int64_t i = 0; i < k; i++) sx += x[i], sy += y[i];
    const double mx = sx / k, my = sy / k;
    for (int64_t i = 0; i < k; i++) sxx += (x[i] - mx) * (x[i] - mx), sxy += (x[i] - mx) * (y[i] - my);
    *a = sxx > 0 ? sxy / sxx : 0, *b = my - *a * mx;
}

/* per-frame values of an encoder axis from its raw (gate start, gate end) count pairs, mapped to physical units by the fit of the
   recorded per-frame values (N.1/instrument/<ax>/value, which may miss frames) on the raw mid counts; nullptr if absent */
static double *encoder(const uint8_t *m, size_t mn, int id, const char *ax, int n)
{
    char p[256];
    uint64_t kr = 0, kv = 0;
    snprintf(p, sizeof p, "%d.1/instrument/%s_raw/data", id, ax);
    double *raw = h5_read(m, mn, p, &kr);
    snprintf(p, sizeof p, "%d.1/instrument/%s/value", id, ax);
    double *val = h5_read(m, mn, p, &kv);
    double *out = nullptr;
    if (raw && val && kr >= 2 * (uint64_t)n && kv >= 2) {
        double *mid = xmalloc(sizeof *mid * (size_t)n);
        for (int i = 0; i < n; i++) mid[i] = 0.5 * (raw[2 * i] + raw[2 * i + 1]);
        const int64_t k = (int64_t)kv < n ? (int64_t)kv : n;
        if (!strcmp(ax, "mrsrot"))   /* the recorded angles of a multi-turn scan are wrapped to one turn: unwrap them */
            for (int64_t i = 1; i < k; i++) {   /* val[i - 1] is already unwrapped */
                while (val[i] - val[i - 1] < -180) val[i] += 360;
                while (val[i] - val[i - 1] > 180) val[i] -= 360;
            }
        double a, b;
        fit(mid, val, k, &a, &b);
        double worst = 0;   /* the fit must reproduce the recorded values: a missing frame in the middle would not */
        for (int64_t i = 0; i < k; i++) worst = fmax(worst, fabs(a * mid[i] + b - val[i]));
        const double span = fabs(val[k - 1] - val[0]);
        if (worst <= 1e-4 * (span > 1 ? span : 1)) {
            out = mid;
            for (int i = 0; i < n; i++) out[i] = a * mid[i] + b;
        } else {
            fprintf(stderr, "acq: scan %d %s: raw counts do not match the recorded values (worst %.3g)\n", id, ax, worst);
            free(mid);
        }
    }
    free(raw), free(val);
    return out;
}

// a part directory holds a *_0001 acquisition; other subdirectories (a scan's vol/ beside HA/ TA/ on the NAS) are not parts
static int has_acq(const char *pdir)
{
    DIR *d = opendir(pdir);
    if (!d) return 0;
    struct dirent *e;
    int ok = 0;
    while (!ok && (e = readdir(d)))
        ok = e->d_name[0] != '.' && strlen(e->d_name) > 5 && !strcmp(e->d_name + strlen(e->d_name) - 5, "_0001");
    closedir(d);
    return ok;
}

static int read_part(const char *pdir, const char *pname, acq_part *P)
{
    memset(P, 0, sizeof *P);
    snprintf(P->name, sizeof P->name, "%s", pname);
    DIR *d = opendir(pdir);
    if (!d) return -1;
    struct dirent *e;
    while ((e = readdir(d)))
        if (strlen(e->d_name) > 5 && !strcmp(e->d_name + strlen(e->d_name) - 5, "_0001") && e->d_name[0] != '.')
            snprintf(P->dir, sizeof P->dir, "%s/%s", pdir, e->d_name);
    closedir(d);
    if (!P->dir[0]) return fprintf(stderr, "acq: no *_0001 acquisition in %s\n", pdir), -1;
    char mp[1200];
    snprintf(mp, sizeof mp, "%s/%s.h5.upc", P->dir, strrchr(P->dir, '/') + 1);
    size_t cn, mn;
    uint8_t *c = read_all(mp, &cn), *m = c ? upc_skeleton(c, cn, &mn) : nullptr;
    free(c);
    if (!c) {   /* a tree made by tools/ingest.sh from the raw files: the master as X.h5.zst (zstd of the HDF5 file) */
        snprintf(mp, sizeof mp, "%s/%s.h5.zst", P->dir, strrchr(P->dir, '/') + 1);
        if ((c = read_all(mp, &cn))) {
            const unsigned long long sl = ZSTD_getFrameContentSize(c, cn);
            if (sl != ZSTD_CONTENTSIZE_ERROR && sl != ZSTD_CONTENTSIZE_UNKNOWN && sl < (1ull << 34) && (m = malloc(sl + 1)) && ZSTD_decompress(m, sl, c, cn) == sl)
                m[sl] = 0, mn = sl;
            else free(m), m = nullptr;
            free(c);
        }
    }
    if (!m) return fprintf(stderr, "acq: cannot read the master %s\n", mp), -1;
    int64_t iv;
    double v;
    int rc = -1;
    if (h5_int(m, mn, "1.1/technique/saving/frames_per_file", &iv)) goto out;
    P->fpf = (int)iv;
    uint64_t k;
    double *sz = nullptr;
    for (int d = 0; d < 10 && !sz; d++) {   /* the detector the scan used: the one technique/detector describes */
        char p[96];
        snprintf(p, sizeof p, "1.1/technique/detector/det%d/size", d);
        if ((sz = h5_read(m, mn, p, &k)) && k == 2) snprintf(P->det, sizeof P->det, "det%d", d);
        else free(sz), sz = nullptr;
    }
    if (!sz) goto out;
    P->W = (int)sz[0], P->H = (int)sz[1];
    free(sz);
    if (h5_double(m, mn, "1.1/technique/scan/energy", &P->energy_kev) || h5_double(m, mn, "1.1/technique/scan/sample_detector_distance", &P->dist_mm) ||
        h5_double(m, mn, "1.1/technique/scan/source_sample_distance", &P->src_mm) || h5_double(m, mn, "1.1/technique/scan/sample_pixel_size", &P->pix_um) ||
        h5_double(m, mn, "1.1/instrument/positioners/yrot", &P->yrot))
        goto out;
    if (h5_double(m, mn, "1.1/technique/scan/effective_propagation_distance", &P->eff_dist_mm))
        P->eff_dist_mm = P->dist_mm * P->src_mm / (P->src_mm + P->dist_mm);
    for (int id = 2; id < 64 && P->ns < ACQ_MAXSCAN; id++) {
        char p[256];
        snprintf(p, sizeof p, "%d.1/instrument/%s/acq_parameters/acq_nb_frames", id, P->det);
        if (h5_int(m, mn, p, &iv)) continue;
        acq_scan *S = &P->sc[P->ns];
        S->id = id, S->n = (int)iv;
        int64_t key = -1;
        snprintf(p, sizeof p, "%d.1/technique/image_key", id);
        const int haskey = !h5_int(m, mn, p, &key);
        S->ang = encoder(m, mn, id, "mrsrot", S->n);
        if (haskey) S->kind = key == 2 ? ACQ_DARK : key == 1 ? ACQ_FLAT : ACQ_PROJ;
        else if (S->ang) S->kind = ACQ_PROJ;
        else continue;
        if (S->kind == ACQ_PROJ) {
            if (!S->ang) { fprintf(stderr, "acq: scan %d: projections without angles\n", id); goto out; }
            S->z = encoder(m, mn, id, "mrsz", S->n);
            S->helical = S->z != nullptr;
            if (!S->z) {
                snprintf(p, sizeof p, "%d.1/instrument/positioners/sz", id);
                if (h5_double(m, mn, p, &v)) goto out;
                S->z = xmalloc(sizeof *S->z * (size_t)S->n);
                for (int i = 0; i < S->n; i++) S->z[i] = v;
            }
            snprintf(p, sizeof p, "%d.1/instrument/epoch_trig/data", id);
            S->t = h5_read(m, mn, p, &k);
            if (!S->t || k != (uint64_t)S->n) { fprintf(stderr, "acq: scan %d: no per-frame trigger times\n", id); goto out; }
            S->tmid = 0.5 * (S->t[0] + S->t[S->n - 1]);
        } else {
            free(S->ang), S->ang = nullptr;
            snprintf(p, sizeof p, "%d.1/instrument/epoch/value", id);
            double *t = h5_read(m, mn, p, &k);
            if (!t || !k) { free(t); fprintf(stderr, "acq: scan %d: no times\n", id); goto out; }
            S->tmid = 0.5 * (t[0] + t[k - 1]);
            free(t);
        }
        P->ns++;
    }
    rc = P->ns ? 0 : -1;
out:
    if (rc) fprintf(stderr, "acq: %s: incomplete master metadata\n", mp);
    free(m);
    return rc;
}

int acq_open(const char *dir, acq *A)
{
    if (nx_has(dir)) return nx_open(dir, A);   /* a DLS I12 height (nx.h) */
    memset(A, 0, sizeof *A);
    DIR *d = opendir(dir);
    if (!d) return fprintf(stderr, "acq: cannot open %s\n", dir), -1;
    char *names[64];
    int nn = 0;
    struct dirent *e;
    while ((e = readdir(d)) && nn < 64) {
        if (e->d_name[0] == '.') continue;
        char p[1200];
        struct stat st;
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        if (!stat(p, &st) && S_ISDIR(st.st_mode) && has_acq(p)) names[nn++] = strdup(e->d_name);
    }
    closedir(d);
    qsort(names, (size_t)nn, sizeof *names, cmpstr);
    int rc = 0;
    for (int i = 0; i < nn; i++) {
        char p[1200];
        snprintf(p, sizeof p, "%s/%s", dir, names[i]);
        if (A->np < ACQ_MAXPART && !rc) rc = read_part(p, names[i], &A->p[A->np++]);
        free(names[i]);
    }
    if (!A->np) return fprintf(stderr, "acq: no acquisitions under %s\n", dir), -1;
    return rc;
}

void acq_free(acq *A)
{
    for (int i = 0; i < A->np; i++)
        for (int s = 0; s < A->p[i].ns; s++) free(A->p[i].sc[s].ang), free(A->p[i].sc[s].z), free(A->p[i].sc[s].t);
    memset(A, 0, sizeof *A);
}

void acq_file(const acq_part *P, const acq_scan *S, int k, char *out, int cap)
{
    char src[1200];
    if (!strcmp(P->det, "nx")) {   /* frames of a DLS detector file (nx.h) */
        const int f0 = k * P->fpf, n = S->n - f0 < P->fpf ? S->n - f0 : P->fpf;
        snprintf(out, (size_t)cap, "%s@%d+%d", P->dir, S->id + f0, n);
        return;
    }
    snprintf(src, sizeof src, "%s/scan%04d/%s_%04d.h5.upc", P->dir, S->id, P->det, k);
    upc_cached(src, out, cap);   /* the local LRU copy (upccache.c), or src itself */
}

const acq_scan *acq_find(const acq_part *P, int kind, int which)
{
    const acq_scan *f = nullptr;
    int seen = 0;
    for (int s = 0; s < P->ns; s++) {
        if (P->sc[s].kind != kind) continue;
        if (kind == ACQ_PROJ) {
            if (seen++ == which) return &P->sc[s];
            continue;
        }
        if (!f || which == 1) f = &P->sc[s];
    }
    return f;
}

static int cmd_info(int argc, char **argv)
{
    static const char *const known[] = {"scroll", nullptr};
    const opts o = {argc, argv, known};
    const char *dir = opt_s(&o, "scroll", nullptr);
    if (opt_check(&o, "--scroll DIR") || !dir) return 2;
    acq A;
    if (acq_open(dir, &A)) return 1;
    for (int i = 0; i < A.np; i++) {
        const acq_part *P = &A.p[i];
        printf("%s: %d x %d px (W x H), %.3f um, %.1f keV, distance %.1f mm (effective %.2f), source %.0f mm, yrot %.4f mm, %d frames per file\n", P->name, P->W, P->H,
               P->pix_um, P->energy_kev, P->dist_mm, P->eff_dist_mm, P->src_mm, P->yrot, P->fpf);
        for (int s = 0; s < P->ns; s++) {
            const acq_scan *S = &P->sc[s];
            printf("  scan %d: %s, %d frames, t %.1f s", S->id, S->kind == ACQ_DARK ? "dark" : S->kind == ACQ_FLAT ? "flat" : "proj", S->n, S->tmid - P->sc[0].tmid);
            if (S->kind == ACQ_PROJ) {
                double dmin = 1e9, dmax = -1e9;
                for (int f = 1; f < S->n; f++) dmin = fmin(dmin, S->ang[f] - S->ang[f - 1]), dmax = fmax(dmax, S->ang[f] - S->ang[f - 1]);
                printf(", angle %.5f .. %.5f deg (step %.6f .. %.6f), z %.4f .. %.4f mm%s", S->ang[0], S->ang[S->n - 1], dmin, dmax, S->z[0], S->z[S->n - 1],
                       S->helical ? " (helix)" : "");
            }
            printf("\n");
        }
    }
    acq_free(&A);
    return 0;
}
RECON_CMD(info, cmd_info, "the acquisition as the masters describe it: info --scroll DIR");
