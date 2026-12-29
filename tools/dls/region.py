"""region.py WORK X0,NX,Y0,NY DIR..: which columns of chunks (128 x 128 voxels) of each height can hold papyrus, for recon vol --region: WORK/region/HEIGHT.u8, a
byte each, NY / 128 rows of NX / 128. Taken from quick.py's coarse slices (DIR/HEIGHT.npz, one DIR for each detector row they were made of): the inside of the
case in a height's own slices and in those of the heights beside it, and 160 voxels round it. A slice where the case is not found takes the whole box.
Prints what share of the box is kept, and how near the inside of the case comes to the box's sides."""
import glob, os, sys
import numpy as np, scipy.ndimage as nd
from multiprocessing import Pool
B = 8   # voxels of a coarse slice's pixel
def inside(f):   # the case's inside, or None
    V = np.load(f)["V"]; M = V.shape[0] // 2; g = np.arange(-M, M + 1); r = np.hypot(*np.meshgrid(g, g, indexing="ij")); V = np.where(r < 100, np.nan, V); lo = np.nanpercentile(V[r < 600], 10); hi = np.nanpercentile(V[r < 600], 97); m = np.where(np.isnan(V), True, V > lo + .4 * (hi - lo)); m = nd.gaussian_filter(m.astype(np.float32), 1) > .5
    c = np.pad(nd.binary_dilation(m, iterations=6), 2); o = nd.label(~c)[0]; out = nd.binary_dilation(o == o[0, 0], iterations=6)[2:-2, 2:-2]; d = nd.distance_transform_edt(~out); core = d > 14   # the wall is at least 14 pixels thick
    e = nd.distance_transform_edt(np.pad(core, 1))[1:-1, 1:-1] > 30; op = (nd.distance_transform_edt(~e) <= 30) & core if e.any() else np.zeros_like(core); L, k = nd.label(op); n = np.bincount(L.ravel(), minlength=k + 1); n[0] = 0
    ok = [j for j in range(1, k + 1) if n[j] > 2000 and np.hypot(*(np.argwhere(L == j).mean(0) - M)) < 450]; return (np.isin(L, ok), M) if ok else None
def main():
    W, box = sys.argv[1], [int(v) for v in sys.argv[2].split(",")]; X0, NX, Y0, NY = box; F = {}
    for d in sys.argv[3:]:
        for f in glob.glob(d + "/[0-9]*.npz"): F.setdefault(int(os.path.basename(f)[:-4]), []).append(f)
    J = [(i, f) for i in sorted(F) for f in F[i]]
    with Pool(6) as p: R = p.map(inside, [f for _, f in J])
    U = {}
    for (i, f), r in zip(J, R):
        u = np.zeros((NY // 128, NX // 128), bool)
        if r is None: u[:] = True; print(f"height {i}: no case found in {f}: the whole box")
        else:
            op, M = r; a = np.argwhere(op); y, x = (a - M).T * B
            if max(x.min() - X0, X0 + NX - x.max(), y.min() - Y0, Y0 + NY - y.max()) < -300 and len(F[i]) > 1: print(f"height {i}: a closed ring round the case in {f}: left to the slices beside it"); continue
            print(f"height {i}: the inside of the case is {x.min() - X0} {X0 + NX - x.max()} {y.min() - Y0} {Y0 + NY - y.max()} voxels from the box's sides (low x, high x, low y, high y)", os.path.dirname(f))
            a = np.argwhere(nd.distance_transform_edt(~op) <= 160 / B); y, x = ((a - M).T * B - np.array([[Y0], [X0]])) // 128; k = (y >= 0) & (y < NY // 128) & (x >= 0) & (x < NX // 128); u[y[k], x[k]] = True
        U[i] = U.get(i, np.zeros_like(u)) | u
    os.makedirs(W + "/region", exist_ok=True)
    for i in U:
        u = np.any([U[j] for j in (i - 1, i, i + 1) if j in U], 0); u |= nd.binary_closing(np.pad(u, 2, mode="edge"), np.ones((3, 3)))[2:-2, 2:-2]; open(f"{W}/region/{i}.u8", "wb").write(u.astype(np.uint8).tobytes()); print(f"height {i}: {100 * u.mean():.1f} % of the box")
if __name__ == "__main__": main()
