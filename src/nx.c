/* DLS I12 NXtomo grid scans: masters and detector files (nx.h) */
#include "nx.h"
#include "h5.h"
#include "json.h"
#include "recon.h"
#include "wide.h"
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { NX_FPF = 20, NX_SAT = 65000, NX_GROW = 3 };   /* frames per block; a flat's count that says the pixel is full; its neighbours that go with it */

static int is_master(const char *n) { const size_t k = strlen(n); return n[0] != '.' && k > 4 && !strcmp(n + k - 4, ".nxs"); }
int nx_has(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) return 0;
    int hit = 0;
    for (struct dirent *e; !hit && (e = readdir(d));) hit = is_master(e->d_name);
    closedir(d);
    return hit;
}

/* the value behind "key=" in the scan command kept in the master (a string in its heap) */
static int command_value(const uint8_t *m, size_t n, const char *key, double *v)
{
    const size_t k = strlen(key);
    for (size_t i = 0; i + k + 32 < n; i++) {
        if (m[i] != (uint8_t)key[0] || memcmp(m + i, key, k) || m[i + k] != '=') continue;
        char t[33];
        memcpy(t, m + i + k + 1, 32), t[32] = 0;
        char *e;
        *v = strtod(t, &e);
        if (e != t) return 0;
    }
    return -1;
}

static int read_master(const char *dir, const char *name, const json *js, acq_part *P)
{
    memset(P, 0, sizeof *P);
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    size_t n;
    uint8_t *m = read_all(p, &n);
    if (!m) return fprintf(stderr, "nx: cannot read %s\n", p), -1;
    uint64_t nk = 0, na = 0, nt = 0;
    double *key = h5_read(m, n, "entry1/instrument/image_key/image_key", &nk), *ang = h5_read(m, n, "entry1/instrument/zebraSM1/zebraSM1", &na),
           *cap = h5_read(m, n, "entry1/instrument/zebraContinuousMoveController/CaptureTime", &nt);
    double x, y1, y3, ex = 0;
    int rc = -1;
    if (!key || !ang || !cap || na != nk || nt != nk || nk < 16) { fprintf(stderr, "nx: %s: no image keys, angles or times\n", p); goto out; }
    if (command_value(m, n, "inBeamPosition", &x) || h5_double(m, n, "entry1/before_scan/ss1/ss1_y1", &y1) || h5_double(m, n, "entry1/before_scan/ss1/ss1_y3", &y3)) {
        fprintf(stderr, "nx: %s: no stage positions\n", p);
        goto out;
    }
    snprintf(P->name, sizeof P->name, "x%g", x);
    snprintf(P->dir, sizeof P->dir, "%s/pco1-%.*s.hdf", dir, (int)strlen(name) - 4, name);
    snprintf(P->det, sizeof P->det, "nx");
    P->fpf = NX_FPF;
    P->energy_kev = json_num(json_get(js, "energy (keV)"), 53), P->pix_um = json_num(json_get(js, "pixel size (um)"), 7.91);
    P->dist_mm = json_num(json_get(js, "detector_z"), 350), P->src_mm = 50000, P->eff_dist_mm = P->dist_mm * P->src_mm / (P->src_mm + P->dist_mm);
    P->yrot = -x;   /* the mirrored frames: the position farthest from the axis is the leftmost part */
    if (command_value(m, n, "exposureTime", &ex)) ex = 0;
    int fd = open(P->dir, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "nx: no %s\n", P->dir); goto out; }
    close(fd);
    {
        char one[1300];
        upc_frames F;
        snprintf(one, sizeof one, "%s@0+1", P->dir);
        if (nx_read(one, &F, 1, 0, 1, 1)) goto out;
        P->H = F.Hfull, P->W = F.W;
        free(F.q), free(F.cell);
    }
    /* the series: runs of one key (2 dark, 1 flat, 0 projections) */
    for (uint64_t a = 0, b; a < nk; a = b) {
        for (b = a; b < nk && key[b] == key[a]; b++) {}
        if (P->ns == ACQ_MAXSCAN) { fprintf(stderr, "nx: %s: too many series\n", p); goto out; }
        acq_scan *S = &P->sc[P->ns++];
        S->id = (int)a, S->n = (int)(b - a), S->kind = key[a] == 2 ? ACQ_DARK : key[a] == 1 ? ACQ_FLAT : ACQ_PROJ;
        S->tmid = 0.0005 * (cap[a] + cap[b - 1]);
        if (S->kind != ACQ_PROJ) continue;
        /* even steps: the recorded angles are rounded to .005 degrees, so a straight line through them; it must fit them */
        const int k = S->n;
        double sx = 0, sy = 0, sxx = 0, sxy = 0, worst = 0;
        for (int i = 0; i < k; i++) sx += i, sy += ang[a + i];
        for (int i = 0; i < k; i++) sxx += (i - sx / k) * (i - sx / k), sxy += (i - sx / k) * ang[a + i];
        const double st = sxy / sxx, a0 = sy / k - st * sx / k;
        S->ang = xmalloc(sizeof(double) * k), S->z = xmalloc(sizeof(double) * k), S->t = xmalloc(sizeof(double) * k);
        for (int i = 0; i < k; i++) {
            worst = fmax(worst, fabs(a0 + st * i - ang[a + i]));
            S->ang[i] = a0 + st * i + 180, S->z[i] = y1 + y3, S->t[i] = cap[a + i] / 1000;
        }
        if (worst > 0.02) fprintf(stderr, "nx: %s: the angles leave a straight line by up to %.3f degrees\n", p, worst);
    }
    rc = 0;
out:
    free(m), free(key), free(ang), free(cap);
    return rc;
}

int nx_open(const char *dir, acq *A)
{
    memset(A, 0, sizeof *A);
    char p[1200], *names[ACQ_MAXPART + 1];
    int nn = 0;
    DIR *d = opendir(dir);
    if (!d) return fprintf(stderr, "nx: cannot open %s\n", dir), -1;
    for (struct dirent *e; (e = readdir(d));)
        if (is_master(e->d_name) && nn <= ACQ_MAXPART) names[nn++] = strdup(e->d_name);
    closedir(d);
    int rc = nn > ACQ_MAXPART ? fprintf(stderr, "nx: %s: more than %d masters (a directory holds one height)\n", dir, ACQ_MAXPART), -1 : 0;
    snprintf(p, sizeof p, "%s/scan.json", dir);
    size_t n = 0;
    char *b = (char *)read_all(p, &n);
    json *js = b ? json_parse(b, n) : nullptr;
    if (!js) fprintf(stderr, "nx: no %s: 53 keV, 7.91 um and 350 mm taken\n", p);
    for (int i = 0; i < nn; i++) {
        if (!rc) rc = read_master(dir, names[i], js, &A->p[A->np++]);
        free(names[i]);
    }
    for (int i = 0; i < A->np; i++)   /* from the outside in */
        for (int j = i + 1; j < A->np; j++)
            if (A->p[j].yrot > A->p[i].yrot) { const acq_part t = A->p[i]; A->p[i] = A->p[j], A->p[j] = t; }
    for (int i = 1; i < A->np && !rc; i++)
        if (fabs(acq_find(&A->p[i], ACQ_PROJ, 0)->z[0] - acq_find(&A->p[0], ACQ_PROJ, 0)->z[0]) > 1e-3) rc = fprintf(stderr, "nx: %s: masters of different heights\n", dir), -1;
    json_free(js), free(b);
    return rc;
}

/* ---- detector files ---- */
typedef struct {
    char path[1024];
    int fd, N, H, W, r0, r1;   /* frames, rows, columns; the rows the file holds */
    uint64_t *at;              /* each frame's place */
    int l0, l1;                /* the rows the beam reaches */
    int *run, *rowrun, nrun;   /* bad columns: runs [run[2 i], run[2 i + 1]) of row r at i in [rowrun[r], rowrun[r + 1]) */
} nxfile;
static nxfile *nxf[64];
static int nnxf;
static pthread_mutex_t nxmu = PTHREAD_MUTEX_INITIALIZER;

static int pread_full(int fd, void *b, size_t n, uint64_t at)
{
    for (size_t k = 0; k < n;) {
        const ssize_t r = pread(fd, (char *)b + k, n - k, (off_t)(at + k));
        if (r <= 0) return -1;
        k += (size_t)r;
    }
    return 0;
}

/* the lit rows and the pixels to bridge, from flats taken at frames f0 .. f0 + 3 (nx_masks finds the series by the frames' own light: the
   brightest of the first 512 frames) */
static int masks(nxfile *F)
{
    const size_t N = (size_t)F->H * F->W;
    uint16_t *a = xcalloc(N, 2), *t = xmalloc(N * 2);
    const size_t band = (size_t)(F->r1 - F->r0) * F->W;
    int best = 0;
    double top = -1;
    for (int k = 0; k < F->N && k < 512; k += 25) {   /* a line of the middle row */
        if (pread_full(F->fd, t, (size_t)F->W * 2, F->at[k] + (uint64_t)((F->r0 + F->r1) / 2) * F->W * 2)) goto bad;
        double s = 0;
        for (int u = 0; u < F->W; u++) s += t[u];
        if (s > top * 1.02) top = s, best = k;
    }
    for (int k = best; k < best + 4 && k < F->N; k++) {
        if (pread_full(F->fd, t, band * 2, F->at[k] + (uint64_t)F->r0 * F->W * 2)) goto bad;
        for (size_t i = 0; i < band; i++) a[(size_t)F->r0 * F->W + i] = t[i] > a[(size_t)F->r0 * F->W + i] ? t[i] : a[(size_t)F->r0 * F->W + i];
    }
    double *row = xcalloc((size_t)F->H, sizeof *row), mx = 0;
    for (int r = F->r0; r < F->r1; r++) {
        for (int u = F->W / 4; u < F->W * 3 / 4; u++) row[r] += a[(size_t)r * F->W + u];
        mx = fmax(mx, row[r]);
    }
    F->l0 = F->r0, F->l1 = F->r1;
    while (F->l0 < F->l1 - 1 && row[F->l0] < 0.2 * mx) F->l0++;
    while (F->l1 > F->l0 + 1 && row[F->l1 - 1] < 0.2 * mx) F->l1--;
    /* the slits' blurred edges: in until eight rows further the beam is no longer a tenth brighter, and four more */
    const int e0 = F->l0, e1 = F->l1;
    while (F->l0 + 8 < F->l1 - 1 && row[F->l0] < 0.9 * row[F->l0 + 8]) F->l0++;
    while (F->l1 - 9 > F->l0 + 1 && row[F->l1 - 1] < 0.9 * row[F->l1 - 9]) F->l1--;
    if (F->l0 > e0 || F->l0 > F->r0) F->l0 += 4;
    if (F->l1 < e1 || F->l1 < F->r1) F->l1 -= 4;
    free(row);
    uint8_t *m = xcalloc(N, 1);
    size_t nb = 0;
    for (int r = F->l0; r < F->l1; r++)
        for (int u = 0; u < F->W; u++) {
            if (a[(size_t)r * F->W + u] < NX_SAT) continue;
            for (int y = r - NX_GROW < F->l0 ? F->l0 : r - NX_GROW; y <= r + NX_GROW && y < F->l1; y++)
                for (int x = u - NX_GROW < 0 ? 0 : u - NX_GROW; x <= u + NX_GROW && x < F->W; x++) m[(size_t)y * F->W + x] = 1;
        }
    F->rowrun = xcalloc((size_t)F->H + 1, sizeof(int));
    int cap = 0;
    for (int r = 0; r < F->H; r++) {
        F->rowrun[r] = F->nrun;
        for (int u = 0; u < F->W; u++) {
            if (!m[(size_t)r * F->W + u]) continue;
            int v = u;
            while (v < F->W && m[(size_t)r * F->W + v]) v++, nb++;
            if (F->nrun == cap) F->run = realloc(F->run, sizeof(int) * 2 * (size_t)(cap = cap ? 2 * cap : 256));
            F->run[2 * F->nrun] = u, F->run[2 * F->nrun + 1] = v, F->nrun++;
            u = v;
        }
    }
    F->rowrun[F->H] = F->nrun;
    printf("nx: %s: rows %d .. %d lit, %zu pixels bridged (%.4f %%)\n", strrchr(F->path, '/') ? strrchr(F->path, '/') + 1 : F->path, F->l0, F->l1 - 1, nb, 100.0 * nb / N);
    free(m), free(a), free(t);
    return 0;
bad:
    free(a), free(t);
    return -1;
}

static nxfile *nx_file(const char *path)
{
    pthread_mutex_lock(&nxmu);
    nxfile *F = nullptr;
    for (int i = 0; i < nnxf && !F; i++)
        if (!strcmp(nxf[i]->path, path)) F = nxf[i];
    if (F || nnxf == 64) goto out;
    F = xcalloc(1, sizeof *F);
    snprintf(F->path, sizeof F->path, "%s", path);
    if ((F->fd = open(path, O_RDONLY)) < 0) goto bad;
    char ip[1100];
    snprintf(ip, sizeof ip, "%.*s.idx", (int)strlen(path) - 4, path);
    FILE *f = fopen(ip, "r");
    if (f) {   /* the places written down by tools/dls/fetch.py */
        int ok = fscanf(f, "%d %d %d %d %d", &F->N, &F->H, &F->W, &F->r0, &F->r1) == 5 && F->N > 0 && F->N < 1 << 20 && F->H > 0 && F->W > 0;
        if (ok) {
            F->at = xmalloc(sizeof *F->at * (size_t)F->N);
            for (int k = 0; k < F->N && ok; k++) {
                unsigned long long v;
                ok = fscanf(f, "%llu", &v) == 1, F->at[k] = v;
            }
        }
        fclose(f);
        if (!ok) goto bad;
    } else {   /* a whole file: its own index */
        struct stat st;
        h5ds *D = xmalloc(sizeof *D);
        void *m = fstat(F->fd, &st) ? MAP_FAILED : mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, F->fd, 0);
        const int ok = m != MAP_FAILED && !h5_dataset(m, (uint64_t)st.st_size, "entry/instrument/detector/data", D) && D->ndim == 3 && D->esize == 2;
        if (ok) {
            F->N = (int)D->dim[0], F->H = (int)D->dim[1], F->W = (int)D->dim[2];
            F->at = xmalloc(sizeof *F->at * (size_t)F->N);
            for (int k = 0; k < F->N; k++) F->at[k] = D->frame[k];
        }
        if (m != MAP_FAILED) munmap(m, (size_t)st.st_size);
        free(D);
        if (!ok) goto bad;
    }
    if (F->r1 <= F->r0) F->r0 = 0, F->r1 = F->H;
    if (masks(F)) goto bad;
    nxf[nnxf++] = F;
    goto out;
bad:
    fprintf(stderr, "nx: cannot use %s\n", path);
    if (F->fd >= 0) close(F->fd);
    free(F->at), free(F), F = nullptr;
out:
    pthread_mutex_unlock(&nxmu);
    return F;
}

int nx_is(const char *path)
{
    const char *a = strrchr(path, '@');
    return a && a - path > 4 && !strncmp(a - 4, ".hdf", 4);
}

int nx_read(const char *path, upc_frames *O, int upto, int r0, int r1, int cells)
{
    memset(O, 0, sizeof *O);
    char p[1200];
    const char *a = strrchr(path, '@');
    int first, n;
    if (!nx_is(path) || sscanf(a + 1, "%d+%d", &first, &n) != 2) return -1;
    snprintf(p, sizeof p, "%.*s", (int)(a - path), path);
    nxfile *F = nx_file(p);
    if (!F || first < 0 || n < 1 || first + n > F->N) return -1;
    if (upto > 0 && upto < n) n = upto;
    if (r1 <= r0) r0 = 0, r1 = F->H;
    if (r0 < 0 || r1 > F->H) return -1;
    const int H = r1 - r0, W = F->W;
#define LIT(r) ((r) < F->l0 ? F->l0 : (r) >= F->l1 ? F->l1 - 1 : (r))
    const int a0 = LIT(r0), a1 = LIT(r1 - 1) + 1;
    uint16_t *t = xmalloc((size_t)(a1 - a0) * W * 2), *q = cells ? xmalloc((size_t)n * H * W * 2) : nullptr;
    float *f = cells ? nullptr : xmalloc((size_t)n * H * W * 4);
    int rc = 0;
    for (int k = 0; k < n && !rc; k++) {
        if ((rc = pread_full(F->fd, t, (size_t)(a1 - a0) * W * 2, F->at[first + k] + (uint64_t)a0 * W * 2))) break;
        for (int r = a0; r < a1; r++) {
            uint16_t *x = t + (size_t)(r - a0) * W;
            for (int i = F->rowrun[r]; i < F->rowrun[r + 1]; i++) {
                const int u0 = F->run[2 * i], u1 = F->run[2 * i + 1];
                if (u0 == 0 && u1 == W) continue;
                const float l = u0 ? x[u0 - 1] : x[u1], h = u1 < W ? x[u1] : l;
                for (int u = u0; u < u1; u++) x[u] = (uint16_t)(l + (h - l) * (float)(u - u0 + 1) / (float)(u1 - u0 + 1) + 0.5f);
            }
        }
        for (int r = r0; r < r1; r++) {
            const uint16_t *x = t + (size_t)(LIT(r) - a0) * W;
            const size_t o = ((size_t)k * H + (r - r0)) * W;
            if (cells) u16_reversed(q + o, x, (size_t)W);
            else for (int u = 0; u < W; u++) f[o + u] = x[W - 1 - u];
        }
    }
#undef LIT
    free(t);
    if (rc) return free(q), free(f), fprintf(stderr, "nx: %s: cannot read frames %d .. %d\n", p, first, first + n - 1), -1;
    *O = (upc_frames){.f = f, .n = n, .H = H, .W = W, .Hfull = F->H, .step = 1, .q = q, .plain = cells};
    if (cells) {
        O->ncell = 65536, O->cell = xmalloc(65536 * sizeof(float));
        for (int i = 0; i < 65536; i++) O->cell[i] = (float)i;
    }
    return 0;
}

/* a made-up height: two detector files with an index, a bad pixel, dark borders */
static int test_nx_read(void)
{
    char dir[] = "/tmp/recon-nx-XXXXXX", p[64], q[80];
    if (!mkdtemp(dir)) return printf("  no /tmp\n"), RECON_SKIP;
    enum { N = 60, H = 24, W = 40, PAD = 100 };
    snprintf(p, sizeof p, "%s/pco1-1.hdf", dir), snprintf(q, sizeof q, "%s/pco1-1.idx", dir);
    FILE *f = fopen(p, "wb"), *g = fopen(q, "w");
    if (!f || !g) return 1;
    fprintf(g, "%d %d %d 2 20\n", N, H, W);
    for (int k = 0; k < N; k++) {   /* frames 0..24 dark, 25..49 flat, then projections; rows 4..17 lit; pixel (9, 7) full in the flats */
        const uint16_t pad[PAD / 2] = {0};
        fprintf(g, "%d\n", k * (H * W * 2 + PAD));
        for (int r = 0; r < H; r++)
            for (int u = 0; u < W; u++) {
                uint16_t v = 100;
                if (r >= 4 && r < 18 && k >= 25) v = (uint16_t)(k < 50 ? 40000 : 20000 + 100 * r + 10 * u + k);
                if (r == 9 && u == 7 && k >= 25) v = k < 50 ? 65535 : 61000;
                if (r < 2 || r >= 20) v = 7;   /* not fetched */
                fwrite(&v, 2, 1, f);
            }
        fwrite(pad, 1, PAD, f);
    }
    fclose(f), fclose(g);
    int bad = 0;
    upc_frames A, B;
    char s[128];
    snprintf(s, sizeof s, "%s@50+10", p);
    if (!nx_is(s) || nx_is(p) || nx_read(s, &A, 0, 0, 0, 0) || nx_read(s, &B, 4, 6, 12, 1)) bad = 1;
    if (!bad) {
        bad |= A.n != 10 || A.H != H || A.W != W || B.n != 4 || B.H != 6 || B.Hfull != H || B.f || !B.q;
        for (int k = 0; k < A.n; k++)
            for (int r = 0; r < H; r++)
                for (int u = 0; u < W; u++) {
                    const int y = r < 8 ? 8 : r > 13 ? 13 : r;   /* rows 4..17 lit, 4 more left out at each edge */
                    const float want = (float)(20000 + 100 * y + 10 * (W - 1 - u) + 50 + k), got = A.f[((size_t)k * H + r) * W + u];
                    bad |= fabsf(got - want) > 1.01f;   /* (the bridge over the bad pixel: a line, as the frame is) */
                    if (k < 4 && r >= 6 && r < 12) bad |= B.cell[B.q[((size_t)k * 6 + r - 6) * W + u]] != got;
                }
        free(A.f), free(B.q), free(B.cell);
    }
    unlink(p), unlink(q), rmdir(dir);
    return bad;
}
RECON_TEST(nx_read);
