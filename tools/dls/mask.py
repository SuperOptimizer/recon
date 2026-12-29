"""mask.py IN.f32 NZ NY NX OUT.u8: which voxels of one height are scroll, at 1/4 resolution (IN: recon zbin), for `recon zjoin`.
In the box are the scroll, the printed case round it (a wall 0.9 to 1.8 mm thick, with a slit, now and then touching the scroll) and a thin film between
them. Case and scroll are told apart by how even they are: within 30 voxels the plastic differs by its noise alone, papyrus by much more, however dense
it is (PHerc1542 is as bright as its case and touches it). The case's level and noise are taken at the box's sides, where its flanges run out, for each
slice, as the noise grows towards a height's ends. What is even, about as bright as the case and more than a crumb is the case; the rest of the solid parts is the scroll;
every other voxel goes to the nearer one. Kept: the scroll and MARGIN
pixels of air round it, up to the case (--gap: nothing within so many pixels of it), and not the film where it stands free. Loose pieces of papyrus stay. Writes also
OUT.u8.png: the edge on some slices. Prints what is doubtful: how much of the scroll's edge lies against the case; DOUBT, when
that is so much that papyrus was taken for the case."""
import os, sys
if __name__ == "__main__" and "NUMPY_MADVISE_HUGEPAGE" not in os.environ:   # large arrays fetched anew each time cost more than the sums on them: the kernel looks for huge pages, the C library gives memory back
    os.environ.update(NUMPY_MADVISE_HUGEPAGE="0", MALLOC_MMAP_THRESHOLD_="4000000000", MALLOC_TRIM_THRESHOLD_="8000000000", MALLOC_TOP_PAD_="100000000"); os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)
import argparse, concurrent.futures as cf, mmap, multiprocessing as mp, time, numpy as np, scipy.ndimage as nd
if "CV2" in os.environ: sys.path.append(os.environ["CV2"])   # where it lies, if not where python looks
import cv2   # opencv-python-headless: its distances take a twentieth of scipy's time
cv2.setNumThreads(1); CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)); u8 = lambda m: np.ascontiguousarray(m).view(np.uint8)
def edt(m): return cv2.distanceTransform(u8(m), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)   # of a slice: from each pixel of m to the nearest that is not
def dilate(m, n=1, k=CROSS): return cv2.dilate(u8(m), k, iterations=n) > 0
def erode(m, n=1, k=CROSS): return cv2.erode(u8(m), k, iterations=n) > 0
def close(m, n=1, k=CROSS): return erode(dilate(m, n, k), n, k)
def mean2(v, w): return cv2.blur(np.asarray(v, np.float32), (w, w), borderType=cv2.BORDER_REFLECT)
def parts(m): k, L, s, _ = cv2.connectedComponentsWithStats(u8(m), connectivity=8, ltype=cv2.CV_32S); return L, k - 1, s[1:, 4], np.maximum(s[1:, 2], s[1:, 3])   # labels, how many, their pixels, their longer sides
def fill(m): L = cv2.connectedComponents(u8(np.pad(~m, 1, constant_values=True)), connectivity=4)[1]; return L[1:-1, 1:-1] != L[0, 0]   # holes filled
DBG = int(os.environ.get("MASK_DEBUG", 0))   # one slice's parts to OUT.dbg.npz
ROUGH = 30; MARGIN, LEAN, WALL = 6, 4, 26   # LEAN: so near the case the scroll leans on it; pixels of 4 voxels; WALL: less than the case is thick anywhere (0.9 mm = 28), so nothing so near the outside is scroll
DISK = (np.hypot(*np.mgrid[-6:7, -6:7]) <= 6).astype(np.uint8)
def otsu(a):
    h, e = np.histogram(a, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); v = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1); return c[np.argmax(v)]
def cores():   # RECON_THREADS, or half of what a container may use: the other half is for the height that is computed beside it
    if os.environ.get("RECON_THREADS"): return int(os.environ["RECON_THREADS"])
    try: q, p = open("/sys/fs/cgroup/cpu.max").read().split(); return max(1, min(len(os.sched_getaffinity(0)), round(int(q) / int(p) / 2)))
    except (OSError, ValueError): return len(os.sched_getaffinity(0))
def shared(n, t): return np.frombuffer(mmap.mmap(-1, int(np.prod(n)) * np.dtype(t).itemsize), t).reshape(n)   # written by the processes a fork makes
def each(f, n):   # f(0 .. n - 1) in processes: much of it is python's own time, which threads do not share out
    global F_; F_ = f
    with mp.get_context("fork").Pool(cores()) as p: p.map(call, range(n), chunksize=1)
def call(z): F_(z)
def main():
    T0 = time.time(); tick = lambda *w: print(f"  {time.time() - T0:.0f} s", *w, flush=True)
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("src"); [a.add_argument(k, type=int) for k in ("nz", "ny", "nx")]; a.add_argument("out"); a.add_argument("--t", type=float, default=0); a.add_argument("--erode", type=int, default=4); a.add_argument("--even", type=float, default=6.5); a.add_argument("--gap", type=int, default=0); a.add_argument("--shots", type=int, default=3); a = a.parse_args()
    B = np.memmap(a.src, np.float32, "r", shape=(a.nz, a.ny, a.nx)); t = a.t or otsu(np.asarray(B[::8, ::3, ::3]).ravel()); ex = cf.ThreadPoolExecutor(cores())
    mat = shared(B.shape, bool); fr = shared(B.shape, np.float32)
    def f(z): m = cv2.GaussianBlur(np.asarray(B[z]), (7, 7), .8, borderType=cv2.BORDER_REFLECT) > t; mat[z] = m; fr[z] = mean2(m, 9)
    each(f, a.nz); tick("solid parts")
    # how uneven it is: the standard deviation over 36 x 20 x 20 voxels, 4 to 9 levels in plastic (noise alone, more of it at a height's ends), 12 and more in papyrus, but for specks; stones are even too, but far brighter
    dev = shared(B.shape, np.uint8); n = [k // 2 * 2 for k in B.shape]; var = shared([k // 2 for k in B.shape], np.float32)
    def f(k):
        z = 32 * k; e = min(z + 32, a.nz); R = np.zeros((9, 3) + B.shape[1:], np.float32); W = np.zeros(R.shape[1:], np.float32); C = {}; half = lambda v: cv2.resize(np.asarray(v, np.float32)[:n[1], :n[2]], (n[2] // 2, n[1] // 2), interpolation=cv2.INTER_AREA)
        def put(i):   # the sums over 9 slices go along
            q = R[i % 9]; np.subtract(W, q, W)
            if not 0 <= i < a.nz: q[:] = 0; return
            c = erode(mat[i], 1, np.ones((3, 3), np.uint8)); b = (B[i] - 128) * c; [cv2.blur(v, (5, 5), dst=q[x], borderType=cv2.BORDER_REFLECT) for x, v in enumerate((c.astype(np.float32), b, b * b))]; np.add(W, q, W); C[i] = c
        for i in range(z - 4, z + 4): put(i)
        two = []
        for i in range(z, e):
            put(i + 4); w = np.maximum(W[0], 1e-5); q = W[1] / w; v = np.maximum(W[2] / w - q * q, 0); ok = C.pop(i) & (W[0] > .27); v *= ok; x = cv2.sqrt(v) * 8; x[~ok | (q > 32)] = 255; dev[i] = np.minimum(x, 255); two = two[-1:] + [(half(v), half(ok))]
            if i & 1 and i < n[0]: var[i // 2] = mean2(two[-2][0] + two[-1][0], 7) / np.maximum(mean2(two[-2][1] + two[-1][1], 7), 1e-3)
    each(f, (a.nz + 31) // 32); tick("evenness")
    # 1/8: the wall is even plastic, the scroll sheets and gaps: a mean over 56 voxels tells them (PHerc0842: 134 +- 2 in the wall, under 131 in 99.5 % of the scroll)
    half = lambda v: np.array(list(ex.map(lambda z: v[2 * z:2 * z + 2, :n[1], :n[2]].reshape(2, n[1] // 2, 2, n[2] // 2, 2).mean((0, 2, 4)), range(n[0] // 2))), np.float32); solid = half(fr) > .5; mean = nd.uniform_filter1d(np.array(list(ex.map(lambda v: mean2(v, 7), half(B)))), 7, axis=0)
    def f(z): return erode(solid[z], 3)
    core = np.array(list(ex.map(f, range(len(solid))))); rim = np.ones(core.shape[1:], bool); rim[60:-60, 60:-60] = False; nz = range(len(core)); along = lambda v, g: nd.median_filter(np.interp(nz, g, v[g]), 21, mode="nearest")
    noise = np.array([1.2 * np.percentile(q, 10) if len(q := var[z][core[z] & rim]) > 400 else np.nan for z in nz]); g = np.flatnonzero(noise == noise)   # at the box's sides: the case, or its rods, and at times some of a wide scroll
    if len(g) < len(core) // 4: raise SystemExit("mask: no case at the box's sides to take its level from")
    noise = along(noise, g); rough = np.array([var[z] / (noise[z] + ROUGH) for z in nz], np.float32); lev = np.array([np.median(q) if len(q := mean[z][core[z] & rim & (rough[z] < 1)]) > 200 else np.nan for z in nz]); g = np.flatnonzero(lev == lev)
    if len(g) < len(lev) // 4: raise SystemExit("mask: no case at the box's sides to take its level from")
    lev = along(lev, g); level = float(np.median(lev)); mean += (level - lev)[:, None, None].astype(np.float32); tick("means")   # the case's level drifts along z
    air = half(fr) < .15; out = shared(air.shape, bool)   # the air outside the case: it reaches the box's corners (the inside may reach a side, where the box cuts the case), its slit closed
    def f(z): o = erode(air[z], 4, np.ones((3, 3), np.uint8)); L = cv2.connectedComponents(u8(o), connectivity=4)[1]; out[z] = np.isin(L, np.setdiff1d(L[[0, 0, -1, -1], [0, -1, 0, -1]], 0))
    each(f, len(air))
    lab, k = nd.label(core & (mean > level - 4) & (mean < level + 15) & (rough < 1), np.ones((3, 3, 3))); size = np.bincount(lab.ravel(), minlength=k + 1); size[0] = 0; side = np.zeros(k + 1, bool)   # a dense scroll is as bright as its case and may touch it, but it is not even
    for e in (np.s_[:, :9], np.s_[:, -9:], np.s_[:, :, :9], np.s_[:, :, -9:]): side[np.unique(lab[e])] = True
    side |= size > 2000   # rods outside the case reach no side
    side[0] = False; hi = side[lab]; near = shared(hi.shape, np.float32)
    flat = shared(hi.shape, np.float32)
    def f(z): flat[z] = np.minimum(edt(~hi[z]), 13) ** 2 if hi[z].any() else 169
    each(f, len(hi))
    def f(z): near[z] = np.sqrt(np.minimum.reduce([flat[i] + (i - z) ** 2 for i in range(max(z - 12, 0), min(z + 13, len(hi)))] + [np.full(hi.shape[1:], 169, np.float32)]))   # in space, 13 at most
    each(f, len(hi)); del flat; pap = float(np.median(mean[core & (near > 12)])); rag = float(np.median(np.sqrt(var[core & (near > 12)])))
    case = hi | core & (rough < 1.25) & (near <= 3); lab, k = nd.label(core & ~case, np.ones((3, 3, 3))); size = np.bincount(lab.ravel(), minlength=k + 1); size[0] = 0; skin = np.bincount(lab[near <= 2], minlength=k + 1) > 0; skin &= size < .05 * size.max(); skin[0] = False; case |= skin[lab]; size[skin] = 0; body = size[lab] > 200   # the case's rough underside is one with it; papyrus and wall are never without a gap where each is 24 voxels deep
    print(f"solid above {t:.1f}; level of the case {level:.1f}, of the scroll {pap:.1f}; within 30 voxels the case differs by {noise.min() ** .5:.1f} to {noise.max() ** .5:.1f} levels, the scroll by {rag:.1f}; case {case.sum() / 1e6:.2f} M voxels of 1/8 ({int(side.sum())} pieces), scroll {size.max() / 1e6:.2f} M, others {(size.sum() - size.max()) / 1e6:.3f} M")
    if size.max() < 20000: print("NO SCROLL found: nothing kept; look at the pictures"); shared(B.shape, np.uint8).tofile(a.out); shots(B, t, np.zeros(B.shape, bool), a); return
    q = lab == np.argmax(size); q = [np.flatnonzero(q.any(x)) for x in ((0, 2), (0, 1))]; C = tuple(np.s_[max(2 * int(v[0]) - 80, 0):2 * int(v[-1]) + 82] for v in q)   # the scroll and 320 voxels round it: nothing else is looked at
    a.erode = 6; touch = shared(B.shape, np.uint8); keep = shared(B.shape, np.uint8); st = shared((a.nz, 4), float); thick = shared(B.shape, np.uint8); tick("case and scroll")
    # film is even plastic too
    even = shared(B.shape, bool); lim = 8 * np.sqrt(np.minimum(1.1 * noise + a.even ** 2 - 28, 56))[np.minimum(np.arange(a.nz) // 2, len(noise) - 1)]
    up = lambda v, z: np.pad(np.repeat(np.repeat(v[min(z // 2, len(v) - 1)], 2, 0), 2, 1), ((0, a.ny - 2 * v.shape[1]), (0, a.nx - 2 * v.shape[2])))[C]
    def f(z): c = up(case, z); v = np.zeros((a.ny, a.nx), bool); v[C] = (dev[z][C] < lim[z]) & ~c; even[z] = v
    each(f, a.nz); tick("even strands")
    def f(z):
        def u(v): q = np.repeat(np.repeat(v[min(z // 2, len(v) - 1)], 2, 0), 2, 1); w = np.zeros((a.ny, a.nx), bool); w[:q.shape[0], :q.shape[1]] = q; return w[C]
        m = mat[z][C]; far = np.full(m.shape, 1e6, np.float32); to = lambda v: edt(~v) if v.any() else far; dc = to(u(case)); db = to(u(body)); wall = m & ((dc < db) & (dc < 12) | (to(u(out)) < WALL + 8))
        near = m & ~wall & (fr[z][C] > .25) & ((db < a.erode + 12) | (mean2(m & ~wall, 31) > .25)); L, k, area, ext = parts(m & ~wall & ~dilate(near, 2))
        film = np.zeros(m.shape, bool); within = np.pad(near, 32); within = fill(edt(~within) <= 28); within = (edt(within) > 28)[32:-32, 32:-32]   # the scroll's outline, gaps closed: no film in there
        if k:   # film: alone within 124 voxels (loose sheets lie in bundles), long and thin, however it winds (the mean depth of a strip is a quarter of its width)
            i = np.arange(1, k + 1); deep = np.bincount(L.ravel(), edt(L > 0).ravel(), k + 1)[1:] / area; film = np.isin(L, i[(ext > 40) & (deep < 2.2) | (area < 12)]) & ~within
        ev = even[max(z - 8, 0):z + 9][(np.s_[:],) + C].any(0) & m; ev |= close(np.pad(ev, 8), 1, DISK)[8:-8, 8:-8]; L, k, _, long = parts(ev); ev = np.isin(L, 1 + np.flatnonzero(long >= 12)) & (edt(np.pad(within, 1))[1:-1, 1:-1] <= 40)
        strand = ev; film |= dilate(ev, 3)   # its strands beside the scroll too, wherever they are even there or within 32 slices; deeper than 160 voxels nothing is touched
        scr = m & ~wall & ~film & (to(within) <= 20); scr = fill(close(scr, 3) | scr) & ~wall & ~film; ds = to(scr); dw = to(wall)
        kp = fill((ds <= MARGIN) & (dw > a.gap) & ~dilate(film)); g = kp & scr; may = m & ~wall & ~strand & (dw > a.gap)
        for _ in range(6): g = dilate(g) & may   # the papyrus that lies closer to a strand than that was widened: up to the dark gap between them, or 24 voxels
        kp |= g; keep[z][C] = kp; thick[z][C] = np.where(scr, np.minimum(edt(scr), 255), 0); e = scr & ~erode(scr); e2 = e & (dw <= LEAN); touch[z][C] = e + e2.astype(np.uint8); DBG and z == DBG and np.savez_compressed(a.out + ".dbg.npz", B=np.asarray(B[z][C]).astype(np.uint8), wall=wall, film=film, within=within, scr=scr, kp=kp, near=near, ev=ev, body=u(body), case=u(case), out=u(out), C=[C[0].start, C[1].start]); st[z] = kp.sum(), e.sum(), e2.sum(), 0
    each(lambda k: f(2 * k), (a.nz + 1) // 2); tick("the edge on every 2nd slice")
    for v in (keep, thick, touch): v[1::2] = v[:-1:2] if a.nz % 2 else v[::2]
    # a slice alone may err: the majority of five; and slivers of film and wall go: pieces nowhere 12 pixels thick, or under 4000 (told at every 2nd pixel)
    def f(y): b = np.s_[:, 32 * y:32 * y + 32]; keep[b] = nd.uniform_filter1d(keep[b].astype(np.float32), 5, axis=0, mode="nearest") > .5
    each(f, (a.ny + 31) // 32); q = np.s_[::2, ::2, ::2]; k2 = keep[q]; deep = shared(k2.shape, bool)   # pieces: what hangs together where it is over 12 pixels wide, the air round it included
    def f(z): deep[z] = edt(k2[z] > 0) > 3
    each(f, len(k2)); lab, k = nd.label(deep); vol = 8 * np.bincount(lab.ravel(), minlength=k + 1); vol[0] = 0; drop = (np.bincount(lab[thick[q] >= 6], minlength=k + 1) == 0) | (vol < 4000)
    own = shared(k2.shape, np.int32)
    def f(z): d, i = nd.distance_transform_edt(lab[z] == 0, return_indices=True); own[z] = np.where(d <= 5, lab[z][tuple(i)], 0)
    each(f, len(k2)); eg = np.bincount(own[touch[q] > 0], minlength=k + 1); at = np.bincount(own[touch[q] == 2], minlength=k + 1) / np.maximum(eg, 1); drop |= (at > .35) & (vol < vol.max()); drop[0] = True   # and loose pieces that lie along the case: its own rough skin
    good = ~drop[own]
    def f(z): keep[z] &= np.repeat(np.repeat(good[z // 2], 2, 0), 2, 1)[:a.ny, :a.nx]
    each(f, a.nz); tick("whole pieces")
    print(f"{k} pieces, {int(drop[1:].sum())} dropped ({vol[drop].sum()} pixels), loose pieces kept {max(k - int(drop[1:].sum()) - 1, 0)}: {np.sort(vol[~drop])[::-1][1:9]} pixels"); keep.tofile(a.out)
    print(f"kept {100 * keep.mean():.2f} % of the box; of the scroll's edge {100 * st[:, 2].sum() / max(st[:, 1].sum(), 1):.2f} % lies against the case (within {4 * LEAN} voxels); by slice at most {100 * (st[:, 2] / np.maximum(st[:, 1], 1)).max():.1f} %; kept per slice {st[::2, 0].min():.0f} .. {st[::2, 0].max():.0f}")
    cut = shared(((a.nz + 7) // 8, 6), float)
    def f(k):   # what bright ground is not kept, on every 8th slice: a jump from one height to the next is a fault
        z = 8 * k; m = mat[z][C]; kp = keep[z][C] > 0; c = up(case, z); g = m & ~kp & ~c; e = g & dilate(even[max(z - 8, 0):z + 9][(np.s_[:],) + C].any(0), 4); g &= ~e; n = g & (edt(~c) <= 8) if c.any() else g & False; g &= ~n
        i = g & (edt(edt(~np.pad(kp, 24)) <= 20) > 20)[24:-24, 24:-24]; cut[k] = (m & kp).sum(), (m & c & ~kp).sum(), e.sum(), n.sum(), g.sum(), i.sum()
    each(f, len(cut)); q = cut.sum(0); print("bright ground, percent of what is kept of it: case %.1f, film and even skin %.1f, uneven within 32 voxels of the case %.2f, uneven elsewhere %.3f, of that within the scroll's outline %.4f (at most %.3f in a slice)" % (*(100 * q[1:6] / max(q[0], 1)), 100 * (cut[:, 5] / np.maximum(cut[:, 0], 1)).max()))
    side = np.flatnonzero(keep[:, 0].any(1) | keep[:, -1].any(1) | keep[:, :, 0].any(1) | keep[:, :, -1].any(1)); big = 0   # the largest piece, in a slice, that reaches the box's side
    for z in side[np.unique(np.linspace(0, len(side) - 1, 24).astype(int))] if len(side) else []:
        l = nd.label(keep[z])[0]; n = np.bincount(l.ravel()); e = np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])); big = max(big, n[e[e > 0]].max(initial=0))
    if big > 10000: print(f"THE BOX CUTS what is kept, slices {4 * side[0]} .. {4 * side[-1]}, a piece of {16 * big} pixels: a larger --box")   # 10000 of 4 x 4 voxels: .1 cm2
    elif len(side): print(f"a scrap of at most {16 * big} pixels reaches the box's side in slices {4 * side[0]} .. {4 * side[-1]}")
    if st[:, 2].sum() > .15 * st[:, 1].sum(): print("DOUBT: so much of the edge lies against the case that some of the scroll was taken for it")
    shots(B, t, keep, a)
def shots(B, t, keep, a):
    from PIL import Image
    P = []
    for z in np.linspace(0, a.nz - 1, a.shots + 2).astype(int)[1:-1]:
        g = np.clip((np.asarray(B[z]) - t + 40) / 90 * 255, 0, 255).astype(np.uint8); m = keep[z] > 0; e = m ^ nd.binary_erosion(m); r = np.stack([g] * 3, -1); r[~m] = r[~m] // 2; r[e] = 255, 60, 40; P.append(r)
    Image.fromarray(np.concatenate(P, 1)).save(a.out + ".png")
if __name__ == "__main__": main()
