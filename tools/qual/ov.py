# item 3, level-free shift measure: in the half-acquisition overlap (|u| < ~200 px about the axis) bin b sees column c + d and bin
# b + nbin/2 sees the same ray at c - d. Their relative shift per pair (gradient least squares, high-passed strips so levels and
# tilts drop out) = 2 x axis error + s(t) + s(t + pi): a per-angle motion shows up as variation over t.
import numpy as np, sys
for pre in sys.argv[1:]:
    log = open(pre + '.log').read(); import re
    c = float(re.search(r'axis c ([-\d.]+)', log).group(1))
    p = np.fromfile(pre + '_sino.f32', np.float32).reshape(13000, -1).astype(np.float64)
    h = 6500; W = p.shape[1]; R = min(200, W - 1 - int(c) - 2)
    u = np.arange(-R, R + 1); ja = c + u; jb = c - u
    def samp(rows, x):
        x0 = np.floor(x).astype(int); f = x - x0
        return rows[:, x0] * (1 - f) + rows[:, x0 + 1] * f
    A = samp(p[:h], ja); B = samp(p[h:2 * h], jb)          # both as functions of u (B mirrored)
    def hp(X):  # remove per-row line (level + tilt)
        U = np.stack([np.ones_like(u), u], 1).astype(float); q = np.linalg.lstsq(U, X.T, rcond=None)[0]; return X - (U @ q).T
    A, B = hp(A), hp(B)
    out = {}
    for k in (1, 16, 64):  # average k neighbouring bins (motion smooth, noise not)
        n = h // k; Ak = A[:n * k].reshape(n, k, -1).mean(1); Bk = B[:n * k].reshape(n, k, -1).mean(1)
        g = np.gradient(0.5 * (Ak + Bk), axis=1)
        d = ((Bk - Ak) * g).sum(1) / (g * g).sum(1)  # B(u) ~ A(u - d)  ->  shift of B relative to A, px
        out[k] = d
        print('%s: groups of %3d bins: relative shift mean %+.3f px, sd %.3f px, groups %d' % (pre, k, d.mean(), d.std(), n))
    d = out[16]; dd = np.diff(d).std() / np.sqrt(2)
    print('  16-bin groups: sd %.3f px, of which noise (neighbour difference) %.3f px -> smooth part ~%.3f px' % (d.std(), dd,
          np.sqrt(max(d.var() - dd ** 2, 0))))
    np.save(pre + '_ov.npy', out[16])
