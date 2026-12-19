# k4cat.py OUT.npz NP [SLAB.npz OFF P0 P1]...: the e2e slabs' case masks (maska MASKA_K4OUT) on one volume's 1/4 planes: slab plane j is
# volume plane OFF + j; each slab gives the planes P0..P1 of its core (its halo planes left to its neighbours). Every plane must be set.
import sys, numpy as np
out, n = sys.argv[1], int(sys.argv[2]); a = sys.argv[3:]; K = F = None; got = np.zeros(n, bool)
for i in range(0, len(a), 4):
    z = np.load(a[i]); off, p0, p1 = int(a[i + 1]), int(a[i + 2]), min(int(a[i + 3]), n - 1)
    if K is None: K = np.zeros((n,) + z["K4"].shape[1:], bool); F = np.zeros_like(K)
    K[p0:p1 + 1] = z["K4"][p0 - off:p1 + 1 - off]; F[p0:p1 + 1] = z["F4"][p0 - off:p1 + 1 - off]; got[p0:p1 + 1] = True
if not got.all(): sys.exit(f"k4cat: planes without a case mask: {np.nonzero(~got)[0][:10]}")
np.savez_compressed(out, K4=K, F4=F); print(f"k4cat: {out}: {n} planes, keep {100 * K.mean():.1f} %")
