#!/usr/bin/env python3
"""zcheck.py UNMASKED.zarr [N] [E] [J]: exact zeros inside the case interior of an unmasked final. ROI N2I (n2i --mask) writes 0 outside
its keep mask; a keep mask from the old maska (before 99d7f26) could leave papyrus out, and it would read 0 there. Per slice (N uniform
slices, default 48, and every 0.5 % of NZ within E (default 6) % of both ends): the interior maska finds on the slice, 3 cells (12 px)
off its rim; the pixels exactly 0 in it, and those within 8 px of material (> 112). One line per slice, then the totals."""
import sys, os
sys.path.insert(0, os.environ.get("VCCODEC_DIR", "vccodec")); import vccodec  # (registers volcomp)
import numpy as np, scipy.ndimage as nd, zarr, multiprocessing as mp
un = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 48; E = float(sys.argv[3]) if len(sys.argv) > 3 else 6; J = int(sys.argv[4]) if len(sys.argv) > 4 else 6
U = zarr.open_array(un, mode="r"); NZ, NY, NX = U.shape; h, w = NY // 4 * 4, NX // 4 * 4
sys.argv = ["maska.py", un, "/nonexistent", "112", "1"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import maska as A
st = max(1, int(0.005 * NZ)); ee = int(E / 100 * NZ)
zs = sorted(set([int((i + 0.5) * NZ / N) for i in range(N)] + list(range(0, ee, st)) + list(range(NZ - 1, NZ - 1 - ee, -st))))
def one(z):
    u = np.asarray(U[z]); env4 = nd.binary_erosion(A.masks4(u)[0][:h // 4, :w // 4], iterations=3)
    env = np.zeros((NY, NX), bool); env[:h, :w] = np.repeat(np.repeat(env4, 4, 0), 4, 1)
    z0 = (u == 0) & env; near = z0 & nd.binary_dilation(u > 112, iterations=8)
    return z, int(env.sum()), int(z0.sum()), int(near.sum()), int(((u > 112) & env).sum())
if __name__ == "__main__":
    tot = np.zeros(4, np.int64); bad = []
    with mp.get_context("fork").Pool(J) as p:
        for z, e, z0, nr, m in p.imap(one, zs):
            tot += (e, z0, nr, m); print(f"zcheck: z {z}: interior {e} px, material {m}, zeros {z0} ({100 * z0 / max(1, e):.3f} %), next to material {nr}", flush=True)
            if z0: bad.append(z)
    print(f"zcheck: {len(zs)} slices, interior {tot[0]} px, material {tot[3]}, exact zeros {tot[1]} ({100 * tot[1] / max(1, tot[0]):.4f} %), next to material {tot[2]}; slices with zeros {len(bad)}: {bad[:40]}")
