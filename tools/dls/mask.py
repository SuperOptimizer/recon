"""mask.py IN.f32 NZ NY NX OUT.u8 [--air A --mat M]: which voxels of one height are scroll, at 1/4 resolution (IN: recon zbin), for `recon zjoin`.
In the box are the scroll, the printed case round it (a wall 0.9 to 1.8 mm thick, with a slit, now and then touching the scroll) and a thin film between
them. Case and scroll are told apart in 3-D: what is left of the solid parts when so much is taken off all round that
the two let go of each other; the piece that is most of the
volume round the axis is the scroll, pieces that reach the box's sides are the case; every other voxel goes to the nearer one. Kept: the scroll and MARGIN
pixels of air round it, but nothing within GAP pixels of the case, and not the film where it stands free. Loose pieces of papyrus stay. Writes also
OUT.u8.png: the edge on some slices. Prints what is doubtful: how much of the scroll's edge lies against the case."""
import argparse, concurrent.futures as cf, os, numpy as np, scipy.ndimage as nd
MARGIN, GAP = 6, 3
def otsu(a):
    h, e = np.histogram(a, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); v = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1); return c[np.argmax(v)]
def cores():   # what a container may use, not what its host has
    try: q, p = open("/sys/fs/cgroup/cpu.max").read().split(); return max(1, min(len(os.sched_getaffinity(0)), round(int(q) / int(p))))
    except (OSError, ValueError): return len(os.sched_getaffinity(0))
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("src"); [a.add_argument(k, type=int) for k in ("nz", "ny", "nx")]; a.add_argument("out"); a.add_argument("--t", type=float, default=0); a.add_argument("--erode", type=int, default=4); a.add_argument("--shots", type=int, default=3); a = a.parse_args()
    B = np.memmap(a.src, np.float32, "r", shape=(a.nz, a.ny, a.nx)); t = a.t or otsu(np.asarray(B[::8, ::3, ::3]).ravel()); ex = cf.ThreadPoolExecutor(cores())
    mat = np.zeros(B.shape, bool); fr = np.zeros((a.nz, a.ny, a.nx), np.float32)
    def f(z): m = nd.gaussian_filter(np.asarray(B[z]), .8) > t; mat[z] = m; fr[z] = nd.uniform_filter(m.astype(np.float32), 9)
    list(ex.map(f, range(a.nz)))
    # 1/8: the solid parts and their cores
    n = [k // 2 * 2 for k in B.shape]; h = fr[:n[0], :n[1], :n[2]]; h = h.reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean((1, 3, 5)); solid = h > .5
    for er in range(a.erode // 2, 8):   # deeper until the two let go of each other
        def f(z): return nd.binary_erosion(solid[z], iterations=er, border_value=1)
        core = np.array(list(ex.map(f, range(len(solid))))); lab, k = nd.label(core, np.ones((3, 3, 3))); size = np.bincount(lab.ravel(), minlength=k + 1); size[0] = 0
        side = np.zeros(k + 1, bool); [side.__setitem__(np.unique(lab[s]), True) for s in (np.s_[:, 0], np.s_[:, -1], np.s_[:, :, 0], np.s_[:, :, -1])]; side[0] = False
        inner = size * ~side; scroll = int(np.argmax(inner)); print(f"threshold {t:.1f}, {8 * er} voxels taken off: {k} pieces; reaching the sides {size[side].sum() / 1e6:.2f} M voxels of 1/8, the scroll {size[scroll] / 1e6:.2f} M, others {(inner.sum() - inner[scroll]) / 1e6:.3f} M")
        if inner[scroll] > 0.2 * size.sum(): break
    else: raise SystemExit("mask: no scroll apart from the case: they hang together")
    a.erode = 2 * er
    case = side[lab]; body = (lab > 0) & ~case & (size[lab] > 200); keep = np.zeros(B.shape, np.uint8); st = np.zeros((a.nz, 4)); thick = np.zeros(B.shape, np.uint8)
    def f(z):
        u = lambda m: np.repeat(np.repeat(m[min(z // 2, len(m) - 1)], 2, 0), 2, 1); c, b = (np.zeros((a.ny, a.nx), bool) for _ in "ab"); q = u(case); c[:q.shape[0], :q.shape[1]] = q; q = u(body); b[:q.shape[0], :q.shape[1]] = q; m = mat[z]
        far = np.full(m.shape, 1e6, np.float32); dc = nd.distance_transform_edt(~c).astype(np.float32) if c.any() else far; db = nd.distance_transform_edt(~b).astype(np.float32) if b.any() else far
        wall = m & (dc < db) & (dc < a.erode + 5); mass = m & ~wall & (fr[z] > .25); L, k = nd.label(m & ~wall & ~nd.binary_dilation(mass & (db < a.erode + 8), iterations=2), np.ones((3, 3)))
        film = np.zeros(m.shape, bool); within = np.pad(mass & (db < a.erode + 8), 16); within = nd.binary_fill_holes(nd.distance_transform_edt(~within) <= 14); within = (nd.distance_transform_edt(within) > 14)[16:-16, 16:-16]   # the scroll's outline, gaps closed: no film in there
        if k:
            i = np.arange(1, k + 1); area = nd.sum(np.ones(m.shape), L, i); ob = nd.find_objects(L); ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in ob]); film = np.isin(L, i[(ext > 40) & (area / ext < 6) | (area < 12)]) & ~within
        scr = m & ~wall & ~film; scr = nd.binary_fill_holes(nd.binary_closing(scr, iterations=3) | scr) & ~wall; ds = nd.distance_transform_edt(~scr) if scr.any() else far; dw = nd.distance_transform_edt(~wall) if wall.any() else far
        kp = nd.binary_fill_holes((ds <= MARGIN) & (dw > GAP) & ~nd.binary_dilation(film, iterations=1)); keep[z] = kp; thick[z] = np.where(scr, np.minimum(nd.distance_transform_edt(scr), 255), 0); e = scr & ~nd.binary_erosion(scr); st[z] = kp.sum(), e.sum(), (e & (dw <= GAP + 1)).sum(), (kp & (B[z] > t) & (dw <= GAP + 2)).sum()
    list(ex.map(f, range(a.nz)))
    # a slice alone may err: the majority of five
    keep = (nd.uniform_filter1d(keep.astype(np.float32), 5, axis=0, mode="nearest") > .5).astype(np.uint8)
    lab, k = nd.label(keep); th = nd.maximum(thick, lab, np.arange(k + 1)) if k else np.zeros(1); vol = np.bincount(lab.ravel(), minlength=k + 1); drop = (th < 6) | (vol < 4000); drop[0] = False; keep[drop[lab]] = 0   # slivers of film and wall: nowhere 12 pixels thick
    print(f"{k} pieces, {int(drop.sum())} slivers dropped ({vol[drop].sum()} pixels), loose pieces kept {max(k - int(drop.sum()) - 1, 0)}"); keep.tofile(a.out)
    print(f"kept {100 * keep.mean():.2f} % of the box; of the scroll's edge {100 * st[:, 2].sum() / max(st[:, 1].sum(), 1):.2f} % lies against the case (within {4 * (GAP + 1)} voxels); by slice at most {100 * (st[:, 2] / np.maximum(st[:, 1], 1)).max():.1f} %; kept per slice {st[:, 0].min():.0f} .. {st[:, 0].max():.0f}")
    from PIL import Image
    P = []
    for z in np.linspace(0, a.nz - 1, a.shots + 2).astype(int)[1:-1]:
        g = np.clip((np.asarray(B[z]) - t + 40) / 90 * 255, 0, 255).astype(np.uint8); m = keep[z] > 0; e = m ^ nd.binary_erosion(m); r = np.stack([g] * 3, -1); r[~m] = r[~m] // 2; r[e] = 255, 60, 40; P.append(r)
    Image.fromarray(np.concatenate(P, 1)).save(a.out + ".png")
if __name__ == "__main__": main()
