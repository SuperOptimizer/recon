"""mask.py IN.f32 NZ NY NX OUT.u8 [--air A --mat M]: which voxels of one height are scroll, at 1/4 resolution (IN: recon zbin), for `recon zjoin`.
In the box are the scroll, the printed case round it (a wall 0.9 to 1.8 mm thick, with a slit, now and then touching the scroll) and a thin film between
them. Case and scroll are told apart by the mean over 56 voxels, the case's level taken
at the box's sides, where its flanges run out, and by the air outside, which only the case touches: what is as even and as bright there and hangs together is the case; the rest of the solid parts is the scroll;
every other voxel goes to the nearer one. Kept: the scroll and MARGIN
pixels of air round it, but nothing within GAP pixels of the case, and not the film where it stands free. Loose pieces of papyrus stay. Writes also
OUT.u8.png: the edge on some slices. Prints what is doubtful: how much of the scroll's edge lies against the case."""
import argparse, concurrent.futures as cf, mmap, multiprocessing as mp, os, time, numpy as np, scipy.ndimage as nd
DBG = int(os.environ.get("MASK_DEBUG", 0))   # one slice's parts to OUT.dbg.npz
MARGIN, GAP, WALL = 6, 3, 26   # pixels of 4 voxels; WALL: less than the case is thick anywhere (0.9 mm = 28), so nothing so near the outside is scroll
DISK = np.hypot(*np.mgrid[-6:7, -6:7]) <= 6
def otsu(a):
    h, e = np.histogram(a, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); v = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1); return c[np.argmax(v)]
def cores():   # what a container may use, not what its host has
    try: q, p = open("/sys/fs/cgroup/cpu.max").read().split(); return max(1, min(len(os.sched_getaffinity(0)), round(int(q) / int(p))))
    except (OSError, ValueError): return len(os.sched_getaffinity(0))
def shared(n, t): return np.frombuffer(mmap.mmap(-1, int(np.prod(n)) * np.dtype(t).itemsize), t).reshape(n)   # written by the processes a fork makes
def each(f, n):   # f(0 .. n - 1) in processes: much of it is python's own time, which threads do not share out
    global F_; F_ = f
    with mp.get_context("fork").Pool(cores()) as p: p.map(call, range(n), chunksize=1)
def call(z): F_(z)
def main():
    T0 = time.time(); tick = lambda *w: print(f"  {time.time() - T0:.0f} s", *w, flush=True)
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("src"); [a.add_argument(k, type=int) for k in ("nz", "ny", "nx")]; a.add_argument("out"); a.add_argument("--t", type=float, default=0); a.add_argument("--erode", type=int, default=4); a.add_argument("--even", type=float, default=6.5); a.add_argument("--shots", type=int, default=3); a = a.parse_args()
    B = np.memmap(a.src, np.float32, "r", shape=(a.nz, a.ny, a.nx)); t = a.t or otsu(np.asarray(B[::8, ::3, ::3]).ravel()); ex = cf.ThreadPoolExecutor(cores())
    mat = shared(B.shape, bool); fr = shared(B.shape, np.float32)
    def f(z): m = nd.gaussian_filter(np.asarray(B[z]), .8) > t; mat[z] = m; fr[z] = nd.uniform_filter(m.astype(np.float32), 9)
    each(f, a.nz); tick("solid parts")
    # 1/8: the wall is even plastic, the scroll sheets and gaps: a mean over 56 voxels tells them (PHerc0842: 134 +- 2 in the wall, under 131 in 99.5 % of the scroll)
    n = [k // 2 * 2 for k in B.shape]; half = lambda v: np.array(list(ex.map(lambda z: v[2 * z:2 * z + 2, :n[1], :n[2]].reshape(2, n[1] // 2, 2, n[2] // 2, 2).mean((0, 2, 4)), range(n[0] // 2))), np.float32); solid = half(fr) > .5; mean = nd.uniform_filter(half(B), 7)
    def f(z): return nd.binary_erosion(solid[z], iterations=3, border_value=1)
    core = np.array(list(ex.map(f, range(len(solid))))); rim = np.ones(core.shape[1:], bool); rim[60:-60, 60:-60] = False; lev = np.array([np.median(q) if len(q := mean[z][core[z] & rim]) > 400 else np.nan for z in range(len(core))]); g = np.flatnonzero(lev == lev)
    if len(g) < len(lev) // 4: raise SystemExit("mask: no case at the box's sides to take its level from")
    lev = nd.median_filter(np.interp(np.arange(len(lev)), g, lev[g]), 21, mode="nearest"); level = float(np.median(lev)); mean += (level - lev)[:, None, None].astype(np.float32); tick("means")   # the case's level drifts along z
    air = half(fr) < .15; out = shared(air.shape, bool)   # the air outside the case: it reaches the box's corners (the inside may reach a side, where the box cuts the case), its slit closed
    def f(z): o = nd.binary_erosion(air[z], np.ones((3, 3)), iterations=4, border_value=1); L, k = nd.label(o); out[z] = np.isin(L, np.setdiff1d(L[[0, 0, -1, -1], [0, -1, 0, -1]], 0))
    each(f, len(air)); lab, k = nd.label(core & (mean > level - 4), np.ones((3, 3, 3))); size = np.bincount(lab.ravel(), minlength=k + 1); size[0] = 0; side = np.zeros(k + 1, bool)
    for e in (np.s_[:, :9], np.s_[:, -9:], np.s_[:, :, :9], np.s_[:, :, -9:]): side[np.unique(lab[e])] = True
    def smooth(c, b, W=(9, 5, 5)): u = lambda v: nd.uniform_filter(v, W); n = np.maximum(u(c), 1e-6); q = u(c * b) / n; return (c > 0) & (n > .03) & (u(c * b * b) / n - q * q < a.even ** 2)   # even plastic: the values within differ by 4 to 6 levels (standard deviation over 36 x 20 x 20 voxels), within papyrus by 9 and more, but for specks
    def plastic(k):   # a large bright piece that reaches no side: part of the case, or a dense lump of papyrus
        w = np.flatnonzero((lab == k).any((1, 2))); g = [0, 0]
        for i in w[np.linspace(0, len(w) - 1, 8).astype(int)]:
            p = np.argwhere(lab[i] == k); y0, x0 = np.maximum(2 * p.min(0) - 8, 0); y1, x1 = 2 * p.max(0) + 10; z = slice(max(2 * i - 4, 0), 2 * i + 5); q = np.s_[z, y0:y1, x0:x1]; c = np.stack([nd.distance_transform_edt(v) for v in mat[q]]) >= 1.5; m = min(2 * i, 4); here = np.repeat(np.repeat(lab[i, y0 // 2:, x0 // 2:] == k, 2, 0), 2, 1)[:c.shape[1], :c.shape[2]]
            e = smooth(c.astype(np.float32), np.asarray(B[q]))[m]; h = np.zeros(e.shape, bool); h[:here.shape[0], :here.shape[1]] = here; g[0] += int((e & h).sum()); g[1] += int((c[m] & h).sum())
        return g[0] > .1 * g[1], g[0] / max(g[1], 1)
    for k in np.flatnonzero((size > 20000) & ~side):
        side[k], share = plastic(k); print(f"a bright piece of {size[k]} voxels of 1/8 on its own: {100 * share:.1f} % of it even, so it is {'case' if side[k] else 'papyrus'}")
    side[0] = False; hi = side[lab]; near = shared(hi.shape, np.float32)
    def f(b): z = 16 * b; lo = max(z - 13, 0); near[z:z + 16] = np.minimum(nd.distance_transform_edt(~hi[lo:z + 29]) if hi[lo:z + 29].any() else np.full(hi[lo:z + 29].shape, 13.), 13)[z - lo:z - lo + 16]
    each(f, (len(hi) + 15) // 16); pap = float(np.median(mean[core & (near > 12)])); mid = (level + pap) / 2   # rods outside the case reach no side, but are as even
    case = hi | core & (mean > mid) & (near <= 3); lab, k = nd.label(core & ~case, np.ones((3, 3, 3))); size = np.bincount(lab.ravel(), minlength=k + 1); size[0] = 0; skin = np.bincount(lab[near <= 2], minlength=k + 1) > 0; skin &= size < .05 * size.max(); skin[0] = False; case |= skin[lab]; size[skin] = 0; body = size[lab] > 200   # the case's rough underside is one with it; papyrus and wall are never without a gap where each is 24 voxels deep
    print(f"solid above {t:.1f}; level of the case {level:.1f}, of the scroll {pap:.1f}; case {case.sum() / 1e6:.2f} M voxels of 1/8 ({int(side.sum())} pieces), scroll {size.max() / 1e6:.2f} M, others {(size.sum() - size.max()) / 1e6:.3f} M")
    if size.max() < 20000: print("NO SCROLL found: nothing kept; look at the pictures"); shared(B.shape, np.uint8).tofile(a.out); shots(B, t, np.zeros(B.shape, bool), a); return
    q = lab == np.argmax(size); q = [np.flatnonzero(q.any(x)) for x in ((0, 2), (0, 1))]; C = tuple(np.s_[max(2 * int(v[0]) - 80, 0):2 * int(v[-1]) + 82] for v in q)   # the scroll and 320 voxels round it: nothing else is looked at
    a.erode = 6; touch = shared(B.shape, np.uint8); keep = shared(B.shape, np.uint8); st = shared((a.nz, 4), float); thick = shared(B.shape, np.uint8); tick("case and scroll")
    # film is even plastic too
    up = lambda v, z: np.pad(np.repeat(np.repeat(v[min(z // 2, len(v) - 1)], 2, 0), 2, 1), ((0, a.ny - 2 * v.shape[1]), (0, a.nx - 2 * v.shape[2])))[C]; even = shared(B.shape, bool)
    def f(k):
        z = 16 * k; lo = max(z - 4, 0); hi = min(z + 20, a.nz); q = smooth(np.stack([nd.distance_transform_edt(mat[i][C]) >= 1.5 for i in range(lo, hi)]).astype(np.float32), np.asarray(B[lo:hi])[(np.s_[:],) + C])
        for i in range(z, min(z + 16, a.nz)): even[i][C] = q[i - lo] & ~up(case, i)
    each(f, (a.nz + 15) // 16); tick("even strands")
    def f(z):
        def u(v): q = np.repeat(np.repeat(v[min(z // 2, len(v) - 1)], 2, 0), 2, 1); w = np.zeros((a.ny, a.nx), bool); w[:q.shape[0], :q.shape[1]] = q; return w[C]
        m = mat[z][C]; edt = nd.distance_transform_edt; far = np.full(m.shape, 1e6, np.float32); to = lambda v: edt(~v).astype(np.float32) if v.any() else far; dc = to(u(case)); db = to(u(body)); wall = m & ((dc < db) & (dc < 12) | (to(u(out)) < WALL + 8))
        near = m & ~wall & (fr[z][C] > .25) & ((db < a.erode + 12) | (nd.uniform_filter((m & ~wall).astype(np.float32), 31) > .25)); L, k = nd.label(m & ~wall & ~nd.binary_dilation(near, iterations=2), np.ones((3, 3)))
        film = np.zeros(m.shape, bool); within = np.pad(near, 32); within = nd.binary_fill_holes(edt(~within) <= 28); within = (edt(within) > 28)[32:-32, 32:-32]   # the scroll's outline, gaps closed: no film in there
        if k:   # film: alone within 124 voxels (loose sheets lie in bundles), long and thin, however it winds (the mean depth of a strip is a quarter of its width)
            i = np.arange(1, k + 1); area = np.bincount(L.ravel(), minlength=k + 1)[1:]; deep = np.bincount(L.ravel(), edt(L > 0).ravel(), k + 1)[1:] / area; ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in nd.find_objects(L)]); film = np.isin(L, i[(ext > 40) & (deep < 2.2) | (area < 12)]) & ~within
        ev = even[max(z - 8, 0):z + 9][(np.s_[:],) + C].any(0) & m; ev |= nd.binary_closing(np.pad(ev, 8), DISK)[8:-8, 8:-8]; L, k = nd.label(ev, np.ones((3, 3))); ob = nd.find_objects(L); ev = np.isin(L, [i + 1 for i in range(k) if max(ob[i][0].stop - ob[i][0].start, ob[i][1].stop - ob[i][1].start) >= 12]) & (edt(np.pad(within, 1))[1:-1, 1:-1] <= 40) if k else ev
        film |= nd.binary_dilation(ev, iterations=3)   # its strands beside the scroll too, wherever they are even there or within 32 slices; deeper than 160 voxels nothing is touched
        scr = m & ~wall & ~film & (to(within) <= 20); scr = nd.binary_fill_holes(nd.binary_closing(scr, iterations=3) | scr) & ~wall & ~film; ds = to(scr); dw = to(wall)
        kp = nd.binary_fill_holes((ds <= MARGIN) & (dw > GAP) & ~nd.binary_dilation(film, iterations=1)); keep[z][C] = kp; thick[z][C] = np.where(scr, np.minimum(edt(scr), 255), 0); e = scr & ~nd.binary_erosion(scr); e2 = e & (dw <= GAP + 1); touch[z][C] = e + e2.astype(np.uint8); DBG and z == DBG and np.savez_compressed(a.out + ".dbg.npz", B=np.asarray(B[z][C]).astype(np.uint8), wall=wall, film=film, within=within, scr=scr, kp=kp, near=near, ev=ev, body=u(body), case=u(case), out=u(out), C=[C[0].start, C[1].start]); st[z] = kp.sum(), e.sum(), e2.sum(), 0
    each(lambda k: f(2 * k), (a.nz + 1) // 2); tick("the edge on every 2nd slice")
    for v in (keep, thick, touch): v[1::2] = v[:-1:2] if a.nz % 2 else v[::2]
    # a slice alone may err: the majority of five; and slivers of film and wall go: pieces nowhere 12 pixels thick, or under 4000 (told at every 2nd pixel)
    def f(y): b = np.s_[:, 32 * y:32 * y + 32]; keep[b] = nd.uniform_filter1d(keep[b].astype(np.float32), 5, axis=0, mode="nearest") > .5
    each(f, (a.ny + 31) // 32); q = np.s_[::2, ::2, ::2]; k2 = keep[q]; deep = shared(k2.shape, bool)   # pieces: what hangs together where it is over 12 pixels wide, the air round it included
    def f(z): deep[z] = nd.distance_transform_edt(k2[z]) > 3
    each(f, len(k2)); lab, k = nd.label(deep); vol = 8 * np.bincount(lab.ravel(), minlength=k + 1); vol[0] = 0; drop = (np.bincount(lab[thick[q] >= 6], minlength=k + 1) == 0) | (vol < 4000)
    own = shared(k2.shape, np.int32)
    def f(z): d, i = nd.distance_transform_edt(lab[z] == 0, return_indices=True); own[z] = np.where(d <= 5, lab[z][tuple(i)], 0)
    each(f, len(k2)); eg = np.bincount(own[touch[q] > 0], minlength=k + 1); at = np.bincount(own[touch[q] == 2], minlength=k + 1) / np.maximum(eg, 1); drop |= (at > .35) & (vol < vol.max()); drop[0] = True   # and loose pieces that lie along the case: its own rough skin
    good = ~drop[own]
    def f(z): keep[z] &= np.repeat(np.repeat(good[z // 2], 2, 0), 2, 1)[:a.ny, :a.nx]
    each(f, a.nz); tick("whole pieces")
    print(f"{k} pieces, {int(drop[1:].sum())} dropped ({vol[drop].sum()} pixels), loose pieces kept {max(k - int(drop[1:].sum()) - 1, 0)}: {np.sort(vol[~drop])[::-1][1:9]} pixels"); keep.tofile(a.out)
    print(f"kept {100 * keep.mean():.2f} % of the box; of the scroll's edge {100 * st[:, 2].sum() / max(st[:, 1].sum(), 1):.2f} % lies against the case (within {4 * (GAP + 1)} voxels); by slice at most {100 * (st[:, 2] / np.maximum(st[:, 1], 1)).max():.1f} %; kept per slice {st[::2, 0].min():.0f} .. {st[::2, 0].max():.0f}")
    cut = shared(((a.nz + 7) // 8, 6), float)
    def f(k):   # what bright ground is not kept, on every 8th slice: a jump from one height to the next is a fault
        z = 8 * k; m = mat[z][C]; kp = keep[z][C] > 0; c = up(case, z); g = m & ~kp & ~c; e = g & nd.binary_dilation(even[max(z - 8, 0):z + 9][(np.s_[:],) + C].any(0), iterations=4); g &= ~e; n = g & (nd.distance_transform_edt(~c) <= 8) if c.any() else g & False; g &= ~n
        i = g & nd.binary_closing(np.pad(kp, 24), np.hypot(*np.mgrid[-20:21, -20:21]) <= 20)[24:-24, 24:-24]; cut[k] = (m & kp).sum(), (m & c & ~kp).sum(), e.sum(), n.sum(), g.sum(), i.sum()
    each(f, len(cut)); q = cut.sum(0); print("bright ground, percent of what is kept of it: case %.1f, film and even skin %.1f, uneven within 32 voxels of the case %.2f, uneven elsewhere %.3f, of that within the scroll's outline %.4f (at most %.3f in a slice)" % (*(100 * q[1:6] / max(q[0], 1)), 100 * (cut[:, 5] / np.maximum(cut[:, 0], 1)).max()))
    if any(keep[e].any() for e in (np.s_[:, 0], np.s_[:, -1], np.s_[:, :, 0], np.s_[:, :, -1])): print("THE BOX CUTS what is kept: a larger --box")
    shots(B, t, keep, a)
def shots(B, t, keep, a):
    from PIL import Image
    P = []
    for z in np.linspace(0, a.nz - 1, a.shots + 2).astype(int)[1:-1]:
        g = np.clip((np.asarray(B[z]) - t + 40) / 90 * 255, 0, 255).astype(np.uint8); m = keep[z] > 0; e = m ^ nd.binary_erosion(m); r = np.stack([g] * 3, -1); r[~m] = r[~m] // 2; r[e] = 255, 60, 40; P.append(r)
    Image.fromarray(np.concatenate(P, 1)).save(a.out + ".png")
if __name__ == "__main__": main()
