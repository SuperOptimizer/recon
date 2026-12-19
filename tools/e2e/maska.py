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
def slice_mask(v):   # v: (NY, NX) u8 -> keep (NY, NX) bool
    h, w = NY // 4 * 4, NX // 4 * 4
    b = v[:h, :w].reshape(h // 4, 4, w // 4, 4).mean((1, 3)).astype(np.float32)
    _, _, foam = M.mask_slice(b, T)
    fl, fn = nd.label(foam)   # the case is the big ring; small "foam" specks (thick papyrus touching outer air) are not
    if fn:
        fa = nd.sum(foam, fl, np.arange(1, fn + 1)); foam = np.isin(fl, 1 + np.nonzero(fa >= 0.02 * fa.max())[0])
    sealed = nd.binary_closing(foam, iterations=12, border_value=0) | foam
    lab, n = nd.label(~sealed)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    inner = ~sealed & ~np.isin(lab, list(edge))
    inner = nd.binary_fill_holes(inner | (sealed & ~nd.binary_dilation(foam, iterations=1) & nd.binary_dilation(inner, iterations=12)))
    keep4 = nd.binary_dilation(inner, iterations=1) & ~foam
    fz4 = nd.binary_dilation(foam, iterations=1)
    up = lambda m: np.kron(m, np.ones((4, 4), bool))
    keep = np.zeros((NY, NX), bool); keep[:h, :w] = up(keep4)
    fz = np.zeros((NY, NX), bool); fz[:h, :w] = up(fz4)
    keep &= ~(fz & (v > T))
    return keep
def block(cz):
    z0, z1 = cz * C, min(NZ, cz * C + C)
    V = np.zeros((z1 - z0, NY, NX), np.uint8)
    for cy in range((NY + C - 1) // C):
        for cx in range((NX + C - 1) // C):
            a = rchunk(cz, cy, cx)
            if a is not None:
                y1, x1 = min(NY, cy * C + C), min(NX, cx * C + C)
                V[:, cy * C:y1, cx * C:x1] = a[:z1 - z0, :y1 - cy * C, :x1 - cx * C]
    K = np.stack([slice_mask(V[i]) for i in range(z1 - z0)])
    st = dict(copied=0, dropped=0, recoded=0, kept_vox=int(K.sum()), mat_cut=int(((V > T) & ~K).sum()))
    for cy in range((NY + C - 1) // C):
        for cx in range((NX + C - 1) // C):
            p = os.path.join(src, key(cz, cy, cx))
            if not os.path.exists(p): continue
            y1, x1 = min(NY, cy * C + C), min(NX, cx * C + C)
            k = K[:, cy * C:y1, cx * C:x1]
            o = os.path.join(dst, key(cz, cy, cx))
            if not k.any(): st["dropped"] += 1; continue
            os.makedirs(os.path.dirname(o) or dst, exist_ok=True)
            if k.all() and k.shape == (C, C, C) and dec.codec_id == "volcomp": shutil.copyfile(p, o); st["copied"] += 1; continue
            a = rchunk(cz, cy, cx).copy(); kk = np.zeros((C, C, C), bool); kk[:k.shape[0], :k.shape[1], :k.shape[2]] = k
            a[~kk] = 0
            open(o + ".tmp", "wb").write(enc.encode(a)); os.replace(o + ".tmp", o); st["recoded"] += 1
    return cz, st
if __name__ == "__main__":
    os.makedirs(dst, exist_ok=True)
    json.dump(dict(za, compressor=enc.get_config()), open(os.path.join(dst, ".zarray"), "w"), indent=1)
    if os.path.exists(os.path.join(src, ".zattrs")):
        at = json.load(open(os.path.join(src, ".zattrs"))); at["mask"] = "case-only (A): the case and everything outside it zeroed; all it encloses kept (recon maska.py 2026-12-18)"
        json.dump(at, open(os.path.join(dst, ".zattrs"), "w"), indent=1)
    zs = [cz for cz in range((NZ + C - 1) // C) if os.path.isdir(os.path.join(src, str(cz))) or sep == "."]
    if os.environ.get("MASKA_Z"): zs = [int(x) for x in os.environ["MASKA_Z"].split(",")]
    tot = {}
    # workers by the RAM free now: a z block takes ~3.5 x 128 x NY x NX bytes at its peak (the slices, the keep mask, the
    # binned work); two scans' FBPs can hold 120 GB of a 182 GB host, so J shrinks to what fits (at least 1)
    av = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    J = max(1, min(J, int(0.8 * av / (3.5 * C * NY * NX))))
    print(f"maska: {J} workers ({av / 1e9:.0f} GB available)", flush=True)
    with mp.get_context("fork").Pool(J) as pool:
        for cz, st in pool.imap_unordered(block, zs):
            for k_, v_ in st.items(): tot[k_] = tot.get(k_, 0) + v_
            print(f"maska: z chunk {cz}: {st}", flush=True)
    print(f"maska: DONE {tot}")
