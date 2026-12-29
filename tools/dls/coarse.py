"""coarse.py A.f32 B.f32 NA NB NY NX: how far two heights lie apart when the lab jack was moved between them and overlap.py's patches would not meet. A and B: the
same box binned 4 x 4 x 4 (recon zbin), B's NB layers expected in the middle of A's NA. Patches of B (1024 voxels wide) are looked for in A, 128 slices up and down and
400 voxels to every side; the shift that most of them agree on is printed as overlap.py prints it: B(x) = A(x - d), in voxels."""
import concurrent.futures as cf, sys, numpy as np
def main():
    NA, NB, NY, NX = map(int, sys.argv[3:]); A = np.memmap(sys.argv[1], np.float32, "r", shape=(NA, NY, NX)); B = np.memmap(sys.argv[2], np.float32, "r", shape=(NB, NY, NX)); P, T = 256, 176; z0 = (NA - NB) // 2
    w = np.hanning(P + 2)[1:-1]; w = np.outer(w, w); wa = np.minimum(1, np.minimum(np.arange(1, NA + 1), np.arange(NA, 0, -1)) / 8)[:, None, None] * w; wb = np.hanning(NB + 2)[1:-1, None, None] * w
    fz, fy, fx = np.fft.fftfreq(NA), np.fft.fftfreq(P), np.fft.rfftfreq(P); f = np.sqrt(fz[:, None, None] ** 2 + fy[None, :, None] ** 2 + fx[None, None, :] ** 2); band = ((f > .015) * np.exp(-(f / .2) ** 2)).astype(np.float32)
    def one(p):
        y, x = p; b = np.asarray(B[:, y:y + P, x:x + P], np.float32)
        if (b > 110).mean() < .25: return None   # mostly air
        a = np.asarray(A[:, y:y + P, x:x + P], np.float32)
        if a.min() == a.max(): return None   # the height before has nothing there (its region ends)
        q = np.zeros_like(a); q[z0:z0 + NB] = (b - b.mean()) * wb
        C = np.conj(np.fft.rfftn((a - a.mean()) * wa)) * np.fft.rfftn(q); c = np.fft.fftshift(np.fft.irfftn(C / (np.abs(C) + 1e-9) * band, a.shape)); i = np.unravel_index(np.argmax(c), c.shape); return [4 * (k - n // 2) for k, n in zip(i, c.shape)] + [c[i] / c.std()]
    J = [(y, x) for y in range(0, NY - P + 1, T) for x in range(0, NX - P + 1, T)]
    with cf.ThreadPoolExecutor(8) as ex: M = np.array([m for m in ex.map(one, J) if m])
    d = np.array([(np.abs(M[:, :3] - m[:3]).max(1) <= 24).sum() for m in M]); k = np.abs(M[:, :3] - M[np.argmax(d), :3]).max(1) <= 24; m = np.median(M[k], 0)
    print(f"{k.sum()} of {len(M)} patches agree, peaks {m[3]:.0f} times the noise"); print(f"dx {m[2]:.3f} dy {m[1]:.3f} turn 0.0"); print(f"dz {m[0]:.3f}")
if __name__ == "__main__": main()
