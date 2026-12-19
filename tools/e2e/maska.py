# maska.py IN.zarr OUT.zarr [T] [J]: mask (A), case-only (the user 2026-12-18): zero the case (the foam ring) and everything outside it;
# everything the case encloses is kept (papyrus, flakes, the wrap film). Per slice: the case from mask1756's foam on the 4x4-binned slice,
# sealed by a closing of 12 binned px (its gaps where the film leaves), the enclosed region dilated 1 binned px; at full resolution the
# case's own voxels (> T) within 1 binned px of the foam are removed too. Chunks (128^3, volcomp) wholly inside are copied byte for
# byte, wholly outside are dropped (fill 0), the rest decoded, masked, re-encoded at q 1. Writes OUT/.zarray .zattrs + chunks.
import sys, os, json, shutil, numpy as np, scipy.ndimage as nd, multiprocessing as mp
def _local(k):   # tools/e2e/local.env (gitignored), when the environment does not set k
    try:
        for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "local.env")):
            if l.startswith(k + "="): return l.split("=", 1)[1].split("#")[0].strip()
    except OSError: pass
    return None
sys.path.insert(0, os.environ.get("VCCODEC_DIR") or _local("VCCODEC_DIR") or "vccodec"); import vccodec   # mega tools/vccodec.py + libvcshim.so
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mask1756 as M   # only its foam (the case) is used
src, dst = sys.argv[1], sys.argv[2]; T = float(sys.argv[3]) if len(sys.argv) > 3 else 112.0; J = int(sys.argv[4]) if len(sys.argv) > 4 else 16
za = json.load(open(os.path.join(src, ".zarray"))); NZ, NY, NX = za["shape"]; C = 128; sep = za.get("dimension_separator", ".")
enc = vccodec.Volcomp(1.0)
import numcodecs; dec = numcodecs.get_codec(za["compressor"])
key = lambda cz, cy, cx: os.path.join(dst if False else "", f"{cz}{sep}{cy}{sep}{cx}")
def rchunk(cz, cy, cx):
    p = os.path.join(src, key(cz, cy, cx))
    if not os.path.exists(p): return None
    return np.frombuffer(dec.decode(open(p, "rb").read()), np.uint8).reshape(C, C, C)
R = M.R
SEALS = [int(x) for x in os.environ.get("MASKA_SEAL", "12,24,48").split(",")]   # binned px: the case's gaps closed before the outside air is found
def foam_slice(b, t, S):   # -> (foam, outer): the case ring and the air outside it, on the binned slice b, the material's gaps sealed by S
    mat = nd.median_filter(b, 3) > t
    # the air outside the case, from the material with its gaps closed: where the case ring is open (the film's exit, a break), the
    # outside air otherwise reaches the gap around the scroll, and every papyrus surface it touches counted as case (12-19: 0608p's
    # mask A zeroed most of the scroll body: 10.5 % of z 6000's material kept)
    lab, n = nd.label(~(nd.binary_closing(mat, iterations=S, border_value=0) | mat))
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    outer = np.isin(lab, list(edge))
    core = nd.binary_erosion(mat, iterations=R)
    cl, n = nd.label(core)
    touch = np.unique(cl[nd.binary_dilation(outer, iterations=R + 2) & core])
    foamcore = np.isin(cl, touch[touch > 0])
    return nd.binary_dilation(foamcore, iterations=R + 1) & mat, outer
def up4(m, h, w):   # a 1/4 mask to (h, w) by 4 x 4 blocks
    return np.repeat(np.repeat(m, 4, 0), 4, 1)[:h, :w]
ZS = int(os.environ.get("MASKA_ZS", "4"))   # the case's mask on every ZS-th slice (it changes slowly in z); between, both neighbours'
def lut(lab, n, ids):   # lab's labels in ids, as a bool image (np.isin on a label image, without the sort)
    t = np.zeros(n + 1, bool); t[np.asarray(list(ids), np.int64)] = True; t[0] = False; return t[lab]
def masks4(v):   # v: (NY, NX) u8 -> (keep4, fz4) on the 4 x 4-binned grid
    h, w = NY // 4 * 4, NX // 4 * 4
    # the 4 x 4 means rounded to u8 (the median then runs on u8; the threshold T is in u8 levels)
    b = ((v[:h, :w].reshape(h // 4, 4, w // 4, 4).sum((1, 3), dtype=np.uint16) + 8) >> 4).astype(np.uint8)
    for S in SEALS:   # the smallest seal that leaves an enclosed interior (a wider gap in the ring: the next)
        foam, outer = foam_slice(b, T, S)
        fl, fn = nd.label(foam)   # the case is the big ring; small "foam" specks (thick papyrus touching outer air) are not
        if fn:
            fa = np.bincount(fl.ravel(), minlength=fn + 1); fa[0] = 0; foam = lut(fl, fn, np.nonzero(fa >= 0.02 * fa.max())[0])
        inner = ~outer & ~foam   # everything the sealed outline encloses that is not the case: papyrus, flakes, film, the air gap
        il, n_ = nd.label(inner)   # its big parts (small ones: thin material stuck to the case's outside, never foam)
        if n_:
            ia = np.bincount(il.ravel(), minlength=n_ + 1); ia[0] = 0; inner = lut(il, n_, np.nonzero(ia >= 0.1 * ia.max())[0])
        if inner.sum() >= 0.002 * inner.size: break
    inner = nd.binary_fill_holes(inner)
    return nd.binary_dilation(inner, iterations=1) & ~foam, nd.binary_dilation(foam, iterations=1)
def apply4(v, keep4, fz4):   # the full-resolution keep of slice v: keep4's blocks less the case's own voxels (> T) near the foam
    h, w = NY // 4 * 4, NX // 4 * 4
    keep = np.zeros((NY, NX), bool); keep[:h, :w] = up4(keep4, h, w)
    ys, xs = np.nonzero(fz4)   # (only in the foam's bounding box)
    if ys.size:
        y0, y1, x0, x1 = ys.min() * 4, ys.max() * 4 + 4, xs.min() * 4, xs.max() * 4 + 4
        keep[y0:y1, x0:x1] &= ~(up4(fz4[ys.min():ys.max() + 1, xs.min():xs.max() + 1], y1 - y0, x1 - x0) & (v[y0:y1, x0:x1] > T))
    return keep
def slice_mask(v):   # v: (NY, NX) u8 -> keep (NY, NX) bool (one slice on its own)
    return apply4(v, *masks4(v))
# MASKA_K4OUT=P.npz (OUT unused): write the case masks (K4 keep, F4 foam zone, 1/4 grid, plane j = slice 4j) and the N2I keep mask (P_n2i.npy:
# K4 | F4 dilated MASKA_NDIL cells in y, x and 1 plane in z) instead of a masked volume. MASKA_K4=P.npz: mask with those case masks.
KOUT = os.environ.get("MASKA_K4OUT"); K4 = F4 = None
if os.environ.get("MASKA_K4"):
    _z = np.load(os.environ["MASKA_K4"]); K4, F4 = _z["K4"], _z["F4"]
def block(cz):
    z0, z1 = cz * C, min(NZ, cz * C + C)
    V = np.zeros((z1 - z0, NY, NX), np.uint8)
    for cy in range((NY + C - 1) // C):
        for cx in range((NX + C - 1) // C):
            a = rchunk(cz, cy, cx)
            if a is not None:
                y1, x1 = min(NY, cy * C + C), min(NX, cx * C + C)
                V[:, cy * C:y1, cx * C:x1] = a[:z1 - z0, :y1 - cy * C, :x1 - cx * C]
    n = z1 - z0
    # each slice's keep is applied to V in place (no block-sized keep mask: a worker peaks at ~1.1 x 128 x NY x NX bytes, was 1.8);
    # per 128^3 chunk only whether the keep touches it (any) and covers it (all) is kept
    gy, gx = (NY + C - 1) // C, (NX + C - 1) // C
    anyk = np.zeros((gy, gx), bool); allk = np.ones((gy, gx), bool); kpad = np.zeros((gy * C, gx * C), bool)
    st = dict(copied=0, dropped=0, recoded=0, kept_vox=0, mat_cut=0)
    if K4 is not None:   # the case found beforehand (MASKA_K4, e.g. on the FBP slabs): plane j is slice 4j's
        if KOUT: return cz, None
        def keep(i): j = (z0 + i) // 4; j1 = min(j + 1, len(K4) - 1); return apply4(V[i], K4[j] | K4[j1], F4[j] & F4[j1])
    else:
        ss = sorted(set(list(range(0, n, ZS)) + [n - 1])); M4 = {i: masks4(V[i]) for i in ss}
        if KOUT:   # MASKA_K4OUT: only the case masks of slices 4j (z0 is a multiple of 4)
            return cz, {(z0 + i) // 4: M4[i] if i in M4 else masks4(V[i]) for i in range(0, n, 4)}
        def keep(i):   # between two sampled slices: keep what either keeps, cut the case where both see it
            a = max(j for j in ss if j <= i); b = min(j for j in ss if j >= i)
            return apply4(V[i], M4[a][0] | M4[b][0], M4[a][1] & M4[b][1])
    for i in range(n):
        k = keep(i); st["kept_vox"] += int(np.count_nonzero(k)); st["mat_cut"] += int(np.count_nonzero((V[i] > T) & ~k))
        kpad[:NY, :NX] = k; kb = kpad.reshape(gy, C, gx, C); anyk |= kb.any((1, 3))
        allk &= np.pad(k, ((0, gy * C - NY), (0, gx * C - NX)), constant_values=True).reshape(gy, C, gx, C).all((1, 3))
        V[i][~k] = 0
    for cy in range(gy):
        for cx in range(gx):
            p = os.path.join(src, key(cz, cy, cx))
            if not os.path.exists(p): continue
            y1, x1 = min(NY, cy * C + C), min(NX, cx * C + C)
            o = os.path.join(dst, key(cz, cy, cx))
            if not anyk[cy, cx]: st["dropped"] += 1; continue
            os.makedirs(os.path.dirname(o) or dst, exist_ok=True)
            if allk[cy, cx] and (n, y1 - cy * C, x1 - cx * C) == (C, C, C) and dec.codec_id == "volcomp": shutil.copyfile(p, o); st["copied"] += 1; continue
            a = np.zeros((C, C, C), np.uint8); a[:n, :y1 - cy * C, :x1 - cx * C] = V[:, cy * C:y1, cx * C:x1]   # (masked; 0 beyond the volume)
            open(o + ".tmp", "wb").write(enc.encode(a)); os.replace(o + ".tmp", o); st["recoded"] += 1
    return cz, st
def k4main(zs, J):
    h4, w4 = NY // 4, NX // 4; K = np.zeros(((NZ + 3) // 4, h4, w4), bool); F = np.zeros_like(K)
    with mp.get_context("fork").Pool(J) as pool:
        for cz, d in pool.imap_unordered(block, zs):
            for j, (k, f) in d.items(): K[j], F[j] = k, f
            print(f"maska: z chunk {cz}: case masks", flush=True)
    np.savez_compressed(KOUT, K4=K, F4=F); nd_ = int(os.environ.get("MASKA_NDIL", "9"))
    N = nd.binary_dilation(K | F, structure=np.ones((3, 1, 1), bool), iterations=1)
    N = nd.binary_dilation(N, structure=np.ones((1, 3, 3), bool), iterations=nd_)
    np.save(KOUT[:-4] + "_n2i.npy", N.astype(np.uint8)); print(f"maska: K4OUT {KOUT}: keep {100 * K.mean():.1f} %, n2i mask {100 * N.mean():.1f} %")
if __name__ == "__main__":
    if KOUT:   # case masks only: no output volume
        zs = [cz for cz in range((NZ + C - 1) // C) if os.path.isdir(os.path.join(src, str(cz))) or sep == "."]
        av = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        J = max(1, min(J, int(0.8 * av / (1.3 * C * NY * NX)))); k4main(zs, J); sys.exit(0)
    os.makedirs(dst, exist_ok=True)
    json.dump(dict(za, compressor=enc.get_config()), open(os.path.join(dst, ".zarray"), "w"), indent=1)
    if os.path.exists(os.path.join(src, ".zattrs")):
        at = json.load(open(os.path.join(src, ".zattrs"))); at["mask"] = "case-only (A): the case and everything outside it zeroed; all it encloses kept (recon maska.py 2026-12-18)"
        json.dump(at, open(os.path.join(dst, ".zattrs"), "w"), indent=1)
    zs = [cz for cz in range((NZ + C - 1) // C) if os.path.isdir(os.path.join(src, str(cz))) or sep == "."]
    if os.environ.get("MASKA_Z"): zs = [int(x) for x in os.environ["MASKA_Z"].split(",")]
    tot = {}
    # workers by the RAM free now: a z block takes ~1.1 x 128 x NY x NX bytes at its peak (the slices, the keep mask, the
    # binned work); two scans' FBPs can hold 120 GB of a 182 GB host, so J shrinks to what fits (at least 1)
    av = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    J = max(1, min(J, int(0.8 * av / (1.3 * C * NY * NX))))
    print(f"maska: {J} workers ({av / 1e9:.0f} GB available)", flush=True)
    with mp.get_context("fork").Pool(J) as pool:
        for cz, st in pool.imap_unordered(block, zs):
            for k_, v_ in st.items(): tot[k_] = tot.get(k_, 0) + v_
            print(f"maska: z chunk {cz}: {st}", flush=True)
    print(f"maska: DONE {tot}")
