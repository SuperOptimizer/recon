#!/usr/bin/env python3
"""sanity2.py UNMASKED.zarr MASKED.zarr OUT.png [N] [T]: mask (A) must keep everything the case encloses. On N (9) slices spread over
the volume, the case interior is the masked slice's own kept region (cells mostly kept, hole-filled) together with the interior maska
finds on the unmasked slice, both 3 cells (12 px) off their rim; the material (unmasked > T, 112 u8) inside it the mask zeroed is counted. FAIL when any slice zeroes more than 1 % of its interior material
(12-19: 0608p's mask A zeroed most of the scroll body where the case ring was open; the old check passed it). OUT.png: masked |
unmasked, the worst slice first. Exit 0 pass, 1 fail."""
import sys, os
sys.path.insert(0, os.environ.get("VCCODEC_DIR", "/data/recon/vcpilot/mega/tools")); import vccodec  # (registers volcomp)
import numpy as np, scipy.ndimage as nd, zarr
from PIL import Image
un, ma, out = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 9; T = float(sys.argv[5]) if len(sys.argv) > 5 else 112
U, M = zarr.open_array(un, mode="r"), zarr.open_array(ma, mode="r")
sys.argv = ["maska.py", un, "/nonexistent", str(T), "1"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import maska as A
assert U.shape == M.shape, (U.shape, M.shape)
NZ, NY, NX = U.shape; h, w = NY // 4 * 4, NX // 4 * 4
rows, worst = [], (-1, None)
for i in range(N):
    z = int((i + 0.5) * NZ / N)
    u, m = np.asarray(U[z]), np.asarray(M[z])
    k4 = (m[:h, :w] > 0).reshape(h // 4, 4, w // 4, 4).mean((1, 3)) >= 0.5   # (cells mostly kept: the foam's dark pores are kept, its solid cut)
    env4 = nd.binary_erosion(nd.binary_fill_holes(k4), iterations=3)   # its own holes (no closing: it bridges the case between lobes)
    ref4 = A.masks4(u)[0][:h // 4, :w // 4]   # and the case interior maska finds on the unmasked slice itself (a mask made elsewhere,
    env4 |= nd.binary_erosion(ref4, iterations=3)   # e.g. from the FBP slabs, or an older maska, is held to it); 3 cells off the rim
    env = np.zeros((NY, NX), bool); env[:h, :w] = np.repeat(np.repeat(env4, 4, 0), 4, 1)
    mat = (u > T) & env; zer = mat & (m == 0)
    f = zer.sum() / max(1, mat.sum())
    rows.append((z, f, mat.sum()))
    print(f"sanity2: z {z}: interior material {mat.sum()} px, zeroed {zer.sum()} ({100 * f:.2f} %)")
    if f > worst[0]: worst = (f, np.concatenate([m[::4, ::4], u[::4, ::4]], 1))
Image.fromarray(worst[1]).save(out)
bad = [r for r in rows if r[1] > 0.01]
print(f"sanity2: worst {100 * worst[0]:.2f} % zeroed; image {out}")
print("SANITY2 FAIL" if bad else "SANITY2 PASS"); sys.exit(1 if bad else 0)
