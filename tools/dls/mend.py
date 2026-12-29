"""mend.py WORK HEIGHT F0 F1 [--reach 40] [--out MASK]: a height's kept mask mended where it cuts papyrus, in its own slices F0 .. F1: crumbs at a scroll's end that lie in
melted film, which mask.py takes for the case's skin. The mask only grows: from the papyrus that it keeps, through bright ground that is not even plastic, REACH pixels of 4 voxels
at most, and 6 pixels of air round that. Writes OUT (default WORK/h/HEIGHT.mask.mended) and says how much came to it; nothing else is touched. It needs no case at the box's
sides, so it works on a height whose far blocks are deleted already."""
import argparse, json, os, subprocess, sys
import numpy as np, scipy.ndimage as nd
sys.path.insert(0, os.environ.get("CV2", "")); import cv2
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("work"); a.add_argument("height"); a.add_argument("f0", type=int); a.add_argument("f1", type=int); a.add_argument("--reach", type=int, default=40); a.add_argument("--even", type=float, default=9.5); a.add_argument("--t", type=float, default=99); a.add_argument("--out"); a = a.parse_args()
    W = a.work; S = json.load(open(W + "/state.json")); X0, NX, Y0, NY = S["box"]; m = f"{W}/h/{a.height}.mask"; M = np.fromfile(m, np.uint8).reshape(-1, NY // 4, NX // 4); z0, z1 = max(a.f0 // 4 - 4, 0), min(a.f1 // 4 + 4, M.shape[0])
    t = f"/dev/shm/mend{os.getpid()}.f32"; subprocess.run([os.environ.get("RECON_BIN", os.path.dirname(os.path.abspath(__file__)) + "/../../build/recon"), "zbin", "--zarr", f"{W}/h/{a.height}", "--z0", str(4 * z0), "--nz", str(4 * (z1 - z0)), "--out", t], check=True, stdout=subprocess.DEVNULL)
    B = np.fromfile(t, np.float32).reshape(z1 - z0, NY // 4, NX // 4); os.remove(t); k = M[z0:z1] > 0; q = k.any(0); y, x = (np.flatnonzero(q.any(i)) for i in (1, 0)); c = np.s_[:, max(y[0] - 60, 0):y[-1] + 61, max(x[0] - 60, 0):x[-1] + 61]; B, k = B[c], k[c]
    mat = np.array([cv2.GaussianBlur(b, (7, 7), .8) > a.t for b in B]); e = np.array([cv2.erode(v.astype(np.uint8), np.ones((3, 3), np.uint8)) for v in mat]).astype(np.float32); d = (B - 128) * e; s = lambda v: nd.uniform_filter(v, (5, 5, 5), mode="nearest"); w = np.maximum(s(e), 1e-4); u = s(d) / w; dev = np.sqrt(np.maximum(s(d * d) / w - u * u, 0))
    even = (e > 0) & (w > .3) & (dev < a.even); even = nd.binary_opening(even, np.ones((3, 3, 3))); lab, n = nd.label(even); size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0; ball = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    plastic = nd.binary_dilation(size[lab] > 3000, ball[None]) & mat; pap = mat & ~plastic; lab, n = nd.label(pap, np.ones((3, 3, 3))); rich = np.bincount(lab[k & pap], minlength=n + 1); rich[0] = 0
    g = k & pap & (rich[lab] > 200); cross = nd.generate_binary_structure(3, 1)
    g = nd.binary_dilation(g, cross, iterations=a.reach, mask=pap); disk = np.hypot(*np.mgrid[-6:7, -6:7]) <= 6; new = k | nd.binary_dilation(g, disk[None]) & (pap | ~mat); new = np.array([nd.binary_fill_holes(v) if h.any() else v for v, h in zip(new, k)]) & (k | ~plastic); new[:4] = k[:4]; new[-4:] = k[-4:]
    print(f"height {a.height}, slices {4 * z0} .. {4 * z1 - 1}: {int(k.sum())} pixels were kept, {int((new & ~k).sum())} came to it, {int((new & ~k & pap).sum())} of them papyrus"); out = a.out or m + ".mended"; N = M[z0:z1].copy(); N[c] |= new.astype(np.uint8) * max(int(M.max()), 1); M[z0:z1] = N; M.tofile(out)
if __name__ == "__main__": main()
