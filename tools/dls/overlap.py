"""overlap.py A.u8 B.u8 NZ NY NX X0 Y0 [--save M.npy]: how two heights of a grid scan lie against each other, from the slices both have.
A and B: the same box of the same place as raw u8 (recon zraw), X0 Y0 its corner in pixels from the axis. In patches of 48 x 192 x 192 voxels the shift of B
against A is measured by phase correlation; then fitted, robustly: B(x) = A(x - d), d = shift + turn x r + scale * r, and for z a shift and a slope along
x and y. The last lines say by how much the turn changes over the slices (a rolling shutter shows here) and what is left over."""
import argparse, concurrent.futures as cf, numpy as np
from scipy.optimize import least_squares
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument(k) for k in ("A", "B")]; [a.add_argument(k, type=int) for k in ("nz", "ny", "nx")]; [a.add_argument(k, type=float) for k in ("x0", "y0")]; a.add_argument("--save"); a = a.parse_args()
    A, B = (np.memmap(f, "u1", "r", shape=(a.nz, a.ny, a.nx)) for f in (a.A, a.B)); PZ, PX = 48, 192; W = [np.hanning(n + 2)[1:-1] for n in (PZ, PX, PX)]; win = (W[0][:, None, None] * W[1][None, :, None] * W[2][None, None, :]).astype(np.float32); F = np.fft.rfftn
    fz, fy, fx = np.fft.fftfreq(PZ), np.fft.fftfreq(PX), np.fft.rfftfreq(PX); f = np.sqrt(fz[:, None, None] ** 2 + fy[None, :, None] ** 2 + fx[None, None, :] ** 2); band = ((f > .01) * np.exp(-(f / .18) ** 2)).astype(np.float32)
    def one(p):
        z, y, x = p; P, Q = (np.asarray(V[z:z + PZ, y:y + PX, x:x + PX], np.float32) for V in (A, B))
        if (P > 0).mean() < .99 or P.std() < 12: return None
        C = np.conj(F((P - P.mean()) * win)) * F((Q - Q.mean()) * win); c = np.fft.fftshift(np.fft.irfftn(C / (np.abs(C) + 1e-9) * band, P.shape)); i = np.unravel_index(np.argmax(c), c.shape); s = c[i] / c.std()
        if s < 12 or not all(2 < k < n - 3 for k, n in zip(i, c.shape)): return None
        d = []
        for ax in range(3):
            l, r = list(i), list(i); l[ax] -= 1; r[ax] += 1; u, v, w = c[tuple(l)], c[i], c[tuple(r)]; d.append(i[ax] - c.shape[ax] // 2 + .5 * (u - w) / (u - 2 * v + w))
        return z + PZ / 2, a.y0 + y + PX / 2, a.x0 + x + PX / 2, *d, s
    J = [(z, y, x) for z in range(0, a.nz - PZ + 1, PZ) for y in range(0, a.ny - PX + 1, 320) for x in range(0, a.nx - PX + 1, 320)]
    H = [[p for p in J if (p[0] // PZ + p[1] // 320 + p[2] // 320) % 2 == k] for k in (0, 1)]   # every other one, and the rest where these are few
    with cf.ThreadPoolExecutor(16) as ex:
        M = [m for m in ex.map(one, H[0]) if m]; J = H[0]
        if len(M) < 400: M += [m for m in ex.map(one, H[1]) if m]; J = H[0] + H[1]
    M = np.array(M); print(f"{len(M)} of {len(J)} patches usable, peaks {np.median(M[:, 6]):.0f} times the noise")
    if a.save: np.save(a.save, M)
    z, y, x, dz, dy, dx, _ = M.T; R = np.hypot(x, y).max(); fit = lambda f, q: least_squares(f, q, loss="soft_l1", f_scale=.3).x; rob = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    xy = lambda q: np.r_[q[0] - q[2] * y / R + q[3] * x / R - dx, q[1] + q[2] * x / R + q[3] * y / R - dy]; q = fit(xy, np.r_[np.median(dx), np.median(dy), 0, 0]); n = len(M); e = xy(q)
    pz = fit(lambda p: p[0] + p[1] * x / R + p[2] * y / R - dz, np.r_[np.median(dz), 0, 0]); ez = pz[0] + pz[1] * x / R + pz[2] * y / R - dz
    print(f"dx {q[0]:.3f} dy {q[1]:.3f} turn {np.rad2deg(q[2] / R):.5f} deg ({q[2]:.2f} px at r {R:.0f}) scale {q[3] / R:.2e} ({q[3]:.2f} px at r {R:.0f})"); print(f"dz {pz[0]:.3f} slope along x {pz[1] / R:.2e}, along y {pz[2] / R:.2e} ({pz[1]:.2f}, {pz[2]:.2f} slices at r {R:.0f})"); print(f"left over (robust sd): x {rob(e[:n]):.3f} y {rob(e[n:]):.3f} z {rob(ez):.3f}")
    for k in np.unique(z):
        i = z == k
        if i.sum() > 20: g = lambda p: np.r_[p[0] - p[2] * y[i] / R - dx[i], p[1] + p[2] * x[i] / R - dy[i]]; p = fit(g, q[:3]); print(f"slices about {k:.0f}: {i.sum()} patches, dx {p[0]:.3f} dy {p[1]:.3f} turn {np.rad2deg(p[2] / R):.5f} deg, dz {np.median(dz[i] - pz[1] * x[i] / R - pz[2] * y[i] / R):.3f}")
if __name__ == "__main__": main()
