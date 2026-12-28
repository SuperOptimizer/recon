"""warp.py DIR OUT.txt [--angles 120] [--k ..]: the optics' distortion, the parts' places and the axis of one DLS I12 height (a directory as tools/dls/fetch.py
leaves it), measured from what is seen twice, as a calibration file for `recon --calib`.
What is seen twice: the strip two neighbouring lateral positions share, once near the left and once near the right edge of the detector, at the same
angle; and the strip around the rotation axis at angles half a turn apart, mirrored. In patches of 128 x 96 pixels the shift between the two views
(pooled over many angles) is measured by correlation; the model is a radial distortion about a centre of its own (k, a0, b0; every part has the same
camera), a shift of each part, the axis column and its lean along the rows (taken up in
the map: recon's axis is upright then). Prints what is left over, patch by patch rms.
Frames are mirrored left to right as recon reads them (src/nx.h); the outermost position is part 0."""
import argparse, concurrent.futures as cf, glob, json, os, re, sys
import numpy as np
import h5py
class Scan:
    def __init__(s, d, i):
        s.f = open(f"{d}/pco1-{i}.hdf", "rb"); L = open(f"{d}/pco1-{i}.idx").read().split(); s.N, s.H, s.W, s.r0, s.r1 = map(int, L[:5]); s.at = [int(x) for x in L[5:]]; s.fd = s.f.fileno()
        m = open(f"{d}/{i}.nxs", "rb").read(); s.x = float(re.search(rb"inBeamPosition=(-?[\d.]+)", m)[1]); h = h5py.File(f"{d}/{i}.nxs"); s.key = h["entry1/instrument/image_key/image_key"][()]; s.p0 = int(np.flatnonzero(s.key == 0)[0]); s.name = "x%g" % s.x
        s.dark = np.mean([s.raw(k) for k in np.flatnonzero(s.key == 2)[::5]], 0); fl = [s.raw(k) for k in np.flatnonzero(s.key == 1)[::5]]; s.flat = np.mean(fl, 0) - s.dark; s.bad = np.max(fl, 0) >= 65000
        for _ in range(3): b = s.bad.copy(); b[1:] |= s.bad[:-1]; b[:-1] |= s.bad[1:]; b[:, 1:] |= s.bad[:, :-1]; b[:, :-1] |= s.bad[:, 1:]; s.bad = b
    def raw(s, k): return np.frombuffer(os.pread(s.fd, (s.r1 - s.r0) * s.W * 2, s.at[k] + s.r0 * s.W * 2), "<u2").reshape(-1, s.W)[:, ::-1].astype(np.float32)
    def att(s, k):   # -log transmission of projection k, slow changes taken out
        x = -np.log(np.clip((s.raw(s.p0 + k) - s.dark) / np.maximum(s.flat, 1), .01, 2)); x[s.bad] = np.nan
        from scipy.ndimage import uniform_filter, gaussian_filter
        w = np.isfinite(x).astype(np.float32); x = np.where(w > 0, x, 0); m = uniform_filter(x, 41) / np.maximum(uniform_filter(w, 41), .05); x = np.where(w > 0, x - m, 0); return gaussian_filter(x, .7)
PH, PW = 128, 96
def peak(C):   # C: the pooled cross spectra; the shift (rows, columns) by which the second view lies further, and the height of the peak over the noise
    c = np.fft.fftshift(np.fft.irfft2(C / np.maximum(np.abs(C), 1e-30) * np.abs(C) ** .5, (PH, PW))); i, j = np.unravel_index(np.argmax(c), c.shape); s = (c[i, j] - np.median(c)) / (1.4826 * np.median(np.abs(c - np.median(c))) + 1e-30)
    if not (1 < i < PH - 2 and 1 < j < PW - 2): return 0, 0, 0
    f = lambda a, b, d: .5 * (a - d) / (a - 2 * b + d)
    return i - PH // 2 + f(c[i - 1, j], c[i, j], c[i + 1, j]), j - PW // 2 + f(c[i, j - 1], c[i, j], c[i, j + 1]), s
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("dir"); ap.add_argument("out"); ap.add_argument("--angles", type=int, default=120); ap.add_argument("--axis", type=float, default=0, help="first guess, column of the last part (0: from the stage)"); ap.add_argument("--save", default=""); a = ap.parse_args()
    J = json.load(open(a.dir + "/scan.json")); um = J["pixel size (um)"]; S = sorted((Scan(a.dir, os.path.basename(f)[:-4]) for f in glob.glob(a.dir + "/*.nxs")), key=lambda s: s.x); H, W, r0, r1 = S[0].H, S[0].W, S[0].r0, S[0].r1; n = len(S); nproj = int((S[0].key == 0).sum()) - 1
    win = np.outer(np.hanning(PH + 2)[1:-1], np.hanning(PW + 2)[1:-1]).astype(np.float32); rows = np.arange(0, r1 - r0 - PH + 1, PH // 2); ax0 = a.axis or (W - 1) / 2 - S[-1].x * 1000 / um; A = {}; view = []
    for p in range(1, n):   # part p - 1's right strip, part p's left strip
        s0 = round((S[p].x - S[p - 1].x) * 1000 / um) - 3
        for u in range(s0 + 6, W - PW - 6, PW // 2): view.append(("o", p, u, u - s0, s0))
    c2 = round(2 * ax0)
    for u in range(max(4, c2 - W + 1 + 8), W - PW - 8, PW // 2):   # the last part at u and, half a turn on, mirrored: column c2 - u
        if u + PW / 2 < c2 / 2 - 20: view.append(("a", n - 1, u, c2 - u, c2))
    def one(k):
        X = [s.att(k) for s in S] + [S[-1].att((k + nproj // 2) % nproj)]; o = []
        for t, p, u, w, _ in view:
            for r in rows:
                P = X[p - 1 if t == "o" else p][r:r + PH, u:u + PW]; Q = X[p][r:r + PH, w:w + PW] if t == "o" else X[-1][r:r + PH, w - PW + 1:w + 1][:, ::-1]
                F = lambda z: np.fft.rfft2((z - z.mean()) * win); o.append(np.conj(F(P)) * F(Q) / (P.std() * Q.std() + 1e-9))
        return np.array(o, np.complex64)
    C = 0
    with cf.ThreadPoolExecutor(12) as ex:
        for o in ex.map(one, np.linspace(0, nproj // 2 - 1, a.angles).astype(int)): C = C + o
    M = []; i = 0
    for t, p, u, w, g in view:
        for r in rows:
            dv, du, s = peak(C[i]); i += 1
            if s > 12: M.append((t == "a", p, u + PW / 2 - .5, r + r0 + PH / 2 - .5, w + PW / 2 - .5 if t == "o" else w - PW / 2 + .5, du, dv, s))
    M = np.array(M); print(f"{a.dir}: {len(M)} of {i} patches usable")
    if a.save: np.save(a.save, M)
    # seen at (x, v) lies in truth at (x, v) - D(x, v); D radial about (a0, b0), in units of W / 2
    na = lambda x: (x - (W - 1) / 2) / (W / 2); nb = lambda v: (v - (H - 1) / 2) / (W / 2)
    def D(q, x, v): X, Y = na(x) - q[1], nb(v) - q[2]; R = X * X + Y * Y; return q[0] * X * R, q[0] * Y * R
    # unknown: k, a0, b0; per part 1..n-1 the shift against the one before (columns, rows); axis (2 c), its tilt (columns a row), its rows
    ax = M[:, 0] > 0
    def res(q):
        x1, v1 = M[:, 2], M[:, 3]; x2 = np.where(ax, M[:, 4] - M[:, 5], M[:, 4] + M[:, 5]); v2 = v1 + M[:, 6]; D1, D2 = D(q, x1, v1), D(q, x2, v2); X1, V1, X2, V2 = x1 - D1[0], v1 - D1[1], x2 - D2[0], v2 - D2[1]; p = M[:, 1].astype(int)
        sx, sv = np.r_[0, q[3:3 + 2 * (n - 1):2]][p], np.r_[0, q[4:4 + 2 * (n - 1):2]][p]; c = q[3 + 2 * (n - 1):]
        return np.where(ax, X1 + X2 - c[0] - 2 * c[1] * (V1 - (H - 1) / 2), X1 - X2 - sx), np.where(ax, V1 - V2 - c[2] - c[3] * (X1 - X2) / 1000, V1 - V2 - sv)
    from scipy.optimize import least_squares
    q0 = np.r_[-6, 0, 0, np.ravel([[(S[p].x - S[p - 1].x) * 1000 / um, 0] for p in range(1, n)]), 2 * ax0, 0, 0, 0]; f = lambda q: np.r_[res(q)[0], res(q)[1]]
    # (a sum along x at fixed angle keeps rows: the axis pairs' own row terms c[2], c[3] take up a detector turned against the axis)
    R = least_squares(f, q0, loss="soft_l1", f_scale=.15, x_scale=np.r_[1, .1, .1, np.ones(2 * (n - 1)), 1, 1e-4, .1, .1]); q = R.x; ru, rv = res(q); rm = lambda z: 1.4826 * np.median(np.abs(z)) if len(z) else 0
    print(f"distortion k {q[0]:.3f} px about column {(W - 1) / 2 + q[1] * W / 2:.0f}, row {(H - 1) / 2 + q[2] * W / 2:.0f}; without it the patches differ by (rms) {rm(res(np.r_[0, 0, 0, q[3:]])[0]):.2f}")
    for p in range(1, n): i = ~ax & (M[:, 1] == p); print(f"{S[p].name} against {S[p - 1].name}: {q[1 + 2 * p]:.3f} columns, {q[2 + 2 * p]:.3f} rows; left over (robust sd) {rm(ru[i]):.3f} columns, {rm(rv[i]):.3f} rows, {i.sum()} patches")
    c = q[3 + 2 * (n - 1):]; print(f"axis: column {c[0] / 2:.3f} of {S[-1].name}, tilt {c[1]:.3e} columns a row, detector turned by {c[3] / 1000:.2e}; left over {rm(ru[ax]):.3f} columns, {rm(rv[ax]):.3f} rows, {ax.sum()} patches")
    # the calibration: recon reads ideal (x, v) of a part at (x + wu, v + wv); the shifts between the parts: columns to the offsets, rows to wv's constant, counted from the last part
    k, a0, b0 = q[:3]; U = np.zeros(10); V = np.zeros(10)   # E = 1, a, b, a2, ab, b2, a3, a2b, ab2, b3
    U[:] = [-a0 * (a0**2 + b0**2), 3 * a0**2 + b0**2, 2 * a0 * b0, -3 * a0, -2 * b0, -a0, 1, 0, 1, 0]; V[:] = [-b0 * (a0**2 + b0**2), 2 * a0 * b0, a0**2 + 3 * b0**2, -b0, -2 * a0, -3 * b0, 0, 1, 0, 1]; U *= k; V *= k; U[2] += c[1] * W / 2   # (the axis upright: the rows stay as they are, for frames half a turn apart keep their rows)
    off = np.r_[0, np.cumsum(q[3:3 + 2 * (n - 1):2])]; row = np.r_[0, np.cumsum(q[4:4 + 2 * (n - 1):2])]; L = []
    for p in range(n): L.append(f"offset {S[p].name} {off[p]:.4f}")
    L += [f"axis {off[-1] + c[0] / 2:.4f}", f"rows_per_mm {np.mean(np.diff(off)) / np.mean(np.diff([s.x for s in S])):.6f}"]
    for p in range(n):
        v = V.copy(); v[0] += row[-1] - row[p]
        L += [f"warp_u {S[p].name} " + " ".join(f"{x:.6f}" for x in U), f"warp_v {S[p].name} " + " ".join(f"{x:.6f}" for x in v)]
    open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
if __name__ == "__main__": main()
