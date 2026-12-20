#!/usr/bin/env python3
"""boxmask.py IN.zarr OUT.zarr KEEP.csv [REF.zarr]: a user-supplied support mask (12-19: PHerc0608p) applied to a volcomp 128^3 volume.
KEEP.csv rows z0,z1,y0,y1,x0,x1 (L0 voxels, start inclusive, stop exclusive, non-overlapping) are kept, everything else zeroed. Streams
by z chunk and chunk row (never the whole mask): chunks wholly inside are copied byte for byte, wholly outside dropped (fill 0), the
rest decoded, masked, re-encoded at volcomp q BOXMASK_EDGEQ (0, lossless: at q 1 the codec's ringing left 3.9 M voxels
of 1-3 grey levels outside the boxes in one z chunk of 0608p; the coordinator 12-19: exact) and decoded again to check that nothing outside the boxes is nonzero. REF (the
case-only masked volume): its nonzero voxels the boxes drop are counted. Env: BOXMASK_J workers (8), BOXMASK_Z=cz,... (tests)."""
import sys, os, json, shutil, numpy as np, multiprocessing as mp
sys.path.insert(0, os.environ.get("VCCODEC_DIR", ".")); import vccodec, numcodecs
src, dst, csv = sys.argv[1:4]; ref = sys.argv[4] if len(sys.argv) > 4 else None; J = int(os.environ.get("BOXMASK_J", "8"))
za = json.load(open(os.path.join(src, ".zarray"))); NZ, NY, NX = za["shape"]; C = 128; sep = za.get("dimension_separator", ".")
assert za["chunks"] == [C, C, C], za["chunks"]
enc = vccodec.Volcomp(1.0); EQ = float(os.environ.get("BOXMASK_EDGEQ", "0")); enc_edge = vccodec.Volcomp(EQ); dec = numcodecs.get_codec(za["compressor"])
rdec = numcodecs.get_codec(json.load(open(os.path.join(ref, ".zarray")))["compressor"]) if ref else None
key = lambda cz, cy, cx: f"{cz}{sep}{cy}{sep}{cx}"
def rd(root, d, cz, cy, cx):
    p = os.path.join(root, key(cz, cy, cx))
    return np.frombuffer(d.decode(open(p, "rb").read()), np.uint8).reshape(C, C, C) if os.path.exists(p) else None
B = np.loadtxt(csv, delimiter=",", skiprows=1, dtype=np.int64)
assert B.shape[1] == 6 and (B[:, 0] < B[:, 1]).all() and (B[:, 2] < B[:, 3]).all() and (B[:, 4] < B[:, 5]).all()
assert B[:, 0].min() >= 0 and B[:, 1].max() <= NZ and B[:, 2].min() >= 0 and B[:, 3].max() <= NY and B[:, 4].min() >= 0 and B[:, 5].max() <= NX
B = B[np.argsort(B[:, 0], kind="stable")]
def block(cz):
    z0, z1 = cz * C, min(NZ, cz * C + C); n = z1 - z0
    Z = B[(B[:, 0] < z1) & (B[:, 1] > z0)]
    st = dict(kept_vox=0, copied=0, dropped=0, recoded=0, out_nonzero=0, ref_nz=0, ref_dropped=0, nz_in=0)
    for cy in range((NY + C - 1) // C):
        y0, y1 = cy * C, min(NY, cy * C + C)
        R = Z[(Z[:, 2] < y1) & (Z[:, 3] > y0)]
        K = np.zeros((n, y1 - y0, NX), bool)
        for a0, a1, b0, b1, c0, c1 in R:
            K[max(a0, z0) - z0:min(a1, z1) - z0, max(b0, y0) - y0:min(b1, y1) - y0, c0:c1] = True
        st["kept_vox"] += int(np.count_nonzero(K))
        for cx in range((NX + C - 1) // C):
            x0, x1 = cx * C, min(NX, cx * C + C); k = K[:, :, x0:x1]
            if rdec is not None:
                r = rd(ref, rdec, cz, cy, cx)
                if r is not None:
                    rv = r[:n, :y1 - y0, :x1 - x0] != 0; st["ref_nz"] += int(np.count_nonzero(rv)); st["ref_dropped"] += int(np.count_nonzero(rv & ~k))
            p = os.path.join(src, key(cz, cy, cx))
            if not os.path.exists(p): continue
            o = os.path.join(dst, key(cz, cy, cx))
            if not k.any(): st["dropped"] += 1; continue
            os.makedirs(os.path.dirname(o) or dst, exist_ok=True)
            v = rd(src, dec, cz, cy, cx)
            if k.all() and k.shape == (C, C, C):
                shutil.copyfile(p, o); st["copied"] += 1; st["nz_in"] += int(np.count_nonzero(v)); continue
            a = np.zeros((C, C, C), np.uint8); a[:n, :y1 - y0, :x1 - x0] = np.where(k, v[:n, :y1 - y0, :x1 - x0], 0)
            b = enc_edge.encode(a); back = np.frombuffer(dec.decode(b), np.uint8).reshape(C, C, C)[:n, :y1 - y0, :x1 - x0]
            st["out_nonzero"] += int(np.count_nonzero(back[~k])); st["nz_in"] += int(np.count_nonzero(back[k]))
            open(o + ".tmp", "wb").write(b); os.replace(o + ".tmp", o); st["recoded"] += 1
    return cz, st
if __name__ == "__main__":
    os.makedirs(dst, exist_ok=True)
    json.dump(dict(za, compressor=enc.get_config()), open(os.path.join(dst, ".zarray"), "w"), indent=1)
    at = json.load(open(os.path.join(src, ".zattrs"))) if os.path.exists(os.path.join(src, ".zattrs")) else {}
    at["mask"] = f"user-supplied support mask ({os.path.basename(csv)}, {len(B)} keep-boxes; recon boxmask.py 2026-12-19): the union of the boxes kept, all else zeroed; chunks wholly inside copied (volcomp q 1), edge chunks volcomp q {EQ:g} (lossless at 0: exactly 0 outside the boxes, the unmasked final inside; the q 1 decoder reads both)"
    json.dump(at, open(os.path.join(dst, ".zattrs"), "w"), indent=1)
    zs = [int(x) for x in os.environ["BOXMASK_Z"].split(",")] if os.environ.get("BOXMASK_Z") else list(range((NZ + C - 1) // C))
    tot = {}
    with mp.get_context("fork").Pool(J) as pool:
        for cz, st in pool.imap_unordered(block, zs):
            for k_, v_ in st.items(): tot[k_] = tot.get(k_, 0) + v_
            print(f"boxmask: z chunk {cz}: {st}", flush=True)
    want = int((np.prod(B[:, 1::2] - B[:, 0::2], axis=1)).sum())
    print(f"boxmask: DONE {tot}; boxes {len(B)}, their volume {want}" + ("" if os.environ.get("BOXMASK_Z") else f", kept {'==' if tot['kept_vox'] == want else '!='} it"))
    if tot.get("ref_nz"): print(f"boxmask: of the reference's {tot['ref_nz']} nonzero voxels the boxes drop {tot['ref_dropped']} ({100 * tot['ref_dropped'] / tot['ref_nz']:.2f} %)")
    print("BOXMASK " + ("PASS" if tot["out_nonzero"] == 0 and (os.environ.get("BOXMASK_Z") or tot["kept_vox"] == want) else "FAIL"))
