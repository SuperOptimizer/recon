#!/usr/bin/env python3
"""sanity2.py UNMASKED.zarr MASKED.zarr OUT.png [N] [T]: mask (A) must keep everything the case encloses. Slices: N (default 48)
spread over the volume and every 0.5 % of NZ within SAN2_ENDS (default 6) % of both ends (12-19: 1482p's old mask lost the film in the
case channels at its top end, level-2 z 1700-1800, between the old check's 9 slices). Per slice the case interior is the masked slice's own kept region (cells mostly kept, hole-filled)
together with the interior maska finds on the unmasked slice, both 3 cells (12 px) off their rim, less the foam zone (the case and the
film in its wall's grooves, which count as case) of the slice and of the sampled slices maska masks it with; the material (unmasked
> T, 112 u8) in it the mask zeroed is counted (a little foam kept is fine, cavity material lost is not). FAIL when that share is above 1 % on a slice with at least SAN2_MINPX (20000) interior material px.
(A radial test, material zeroed inside the kept material's farthest radius per sector, was tried and dropped: the case is not convex
and the film leaving through its opening is kept, so on the fixed 0608p mask it counted 12-18 % of case foam as lost.) OUT.png: masked | unmasked, the
worst slice. SAN2_ZR=Z0,Z1 limits the slices (tests). SAN2_J workers (6). Exit 0 pass, 1 fail."""
import sys, os
sys.path.insert(0, os.environ.get("VCCODEC_DIR", "/data/recon/vcpilot/mega/tools")); import vccodec  # (registers volcomp)
import numpy as np, scipy.ndimage as nd, zarr, multiprocessing as mp
from PIL import Image
un, ma, out = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 48; T = float(sys.argv[5]) if len(sys.argv) > 5 else 112
E = float(os.environ.get("SAN2_ENDS", "6")); FZD = int(os.environ.get("SAN2_FZDIL", "1")); OPN = int(os.environ.get("SAN2_OPEN", "2")); MINPX = int(os.environ.get("SAN2_MINPX", "20000")); J = int(os.environ.get("SAN2_J", "6"))
U, M = zarr.open_array(un, mode="r"), zarr.open_array(ma, mode="r")
sys.argv = ["maska.py", un, "/nonexistent", str(T), "1"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import maska as A
assert U.shape == M.shape, (U.shape, M.shape)
NZ, NY, NX = U.shape; h, w = NY // 4 * 4, NX // 4 * 4
st = max(1, int(0.005 * NZ)); ee = int(E / 100 * NZ)
zs = sorted(set([int((i + 0.5) * NZ / N) for i in range(N)] + list(range(0, ee, st)) + list(range(NZ - 1, NZ - 1 - ee, -st))))
if os.environ.get("SAN2_ZR"): z0_, z1_ = map(int, os.environ["SAN2_ZR"].split(",")); zs = [z for z in zs if z0_ <= z < z1_]
up = lambda m4: np.repeat(np.repeat(m4, 4, 0), 4, 1)
def one(z):
    u, m = np.asarray(U[z]), np.asarray(M[z])
    k4 = (m[:h, :w] > 0).reshape(h // 4, 4, w // 4, 4).mean((1, 3)) >= 0.5   # (cells mostly kept: the foam's dark pores are kept, its solid cut)
    env4 = nd.binary_erosion(nd.binary_fill_holes(k4), iterations=3)   # its own holes (no closing: it bridges the case between lobes)
    k4u, fz = A.masks4(u)
    env4 |= nd.binary_erosion(k4u[:h // 4, :w // 4], iterations=3)   # and maska's interior of the unmasked slice
    # the cavity only: material in the foam zone (the case; the film in its wall's grooves counts as case, the coordinator 12-19) is not
    # counted, the foam zone of this slice or of the sampled slices maska's run masks it with (every ZS-th: where both see foam it cuts):
    # at the case's opening the film wraps a piece of foam that one slice's maska calls interior and its neighbours foam
    for zz in {z // A.ZS * A.ZS, min(NZ - 1, -(-z // A.ZS) * A.ZS)} - {z}: fz = fz | A.masks4(np.asarray(U[zz]))[1]
    # (SAN2_FZDIL cells)
    env4 &= ~nd.binary_dilation(fz[:h // 4, :w // 4], iterations=FZD)
    env = np.zeros((NY, NX), bool); env[:h, :w] = up(env4)
    mat = (u > T) & env; zer = mat & (m == 0)
    # zeroed slivers are not counted, only zeroed material at least 2 x SAN2_OPEN + 1 px thick (opening): the edges of film or case
    # that the cavity's envelope clips (1585p z 10266: film strands leaving the case at an arm's tip, 4.3 %); a lost sheet or flake
    # (the old masks' losses) is thicker
    if OPN and zer.any(): zer = nd.binary_opening(zer, iterations=OPN)
    return z, int(mat.sum()), int(zer.sum())
if __name__ == "__main__":
    rows = []
    with mp.get_context("fork").Pool(J) as p:
        for z, mt, zr in p.imap(one, zs):
            f = zr / max(1, mt); rows.append((z, f if mt >= MINPX else 0))
            print(f"sanity2: z {z}: interior material {mt} px, zeroed {zr} ({100 * f:.2f} %)", flush=True)
    wz, wf = max(rows, key=lambda t: t[1])
    u, m = np.asarray(U[wz]), np.asarray(M[wz]); Image.fromarray(np.concatenate([m[::4, ::4], u[::4, ::4]], 1)).save(out)
    bad = [r for r in rows if r[1] > 0.01]
    print(f"sanity2: {len(rows)} slices; worst z {wz}: {100 * wf:.2f} % zeroed; failing slices {[r[0] for r in bad][:40]}; image {out}")
    print("SANITY2 FAIL" if bad else "SANITY2 PASS"); sys.exit(1 if bad else 0)
