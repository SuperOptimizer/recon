"""quick.py URL_DIR SCAN.json OUT [ROW ..]: a coarse slice (8 pixels a voxel) of every height of a DLS I12 grid scan, from every 4th projection and 16 detector rows, about
0.2 GB a height: where the axis is, how wide the scroll and its case are, which box to reconstruct. Writes OUT/ROW.npz and OUT/all.png, x to the right and y down as recon
writes them (--flipy 0), a tick each 1000 pixels from the axis; prints the axis as a column of the last part mirrored, as warp.py --axis takes it.
One slice a height is not enough for the box: between two of them PHerc0115 reached 150 voxels out of it. ROW=1400 and ROW=1800 in the environment take other
detector rows, each into an OUT of its own (the whole of them for region.py); far from the middle row the search for the axis can go wrong, so give it what row
1000 found: AXIS2=495,530 looks between columns (2559 - axis) x 2."""
import concurrent.futures as cf, io, json, os, re, sys, threading
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fetch as F
L = threading.local(); W = 2560; R0 = int(os.environ.get("ROW", 1000)); R1 = R0 + 16; B = 8; C2 = [int(v) for v in os.environ.get("AXIS2", "200,1100").split(",")]
def part(u, i, ex):
    m = F.plain(f"{u}/{i}.nxs"); h = h5py.File(io.BytesIO(m), "r"); key = h["entry1/instrument/image_key/image_key"][()].astype(int); x = float(re.search(rb"inBeamPosition=(-?[\d.]+)", m)[1]); r = F.Remote(f"{u}/pco1-{i}.hdf"); d = h5py.File(io.BufferedReader(r, 1 << 16), "r")["entry/instrument/detector/data"]
    a, b = (d.id.get_chunk_info(k).byte_offset for k in (0, 1)); rd = lambda j: np.frombuffer(bytes(F.get(f"{u}/pco1-{i}.hdf", a + int(j) * (b - a) + R0 * W * 2, (R1 - R0) * W * 2, L.__dict__.setdefault("c", [None, None]))), "<u2").reshape(-1, W).astype(np.float32).mean(0)
    p = np.flatnonzero(key == 0); k = np.r_[np.flatnonzero(key == 2)[::10], np.flatnonzero(key == 1)[::10], p[:-1:4]]; X = np.array(list(ex.map(rd, k))); q = key[k]; dk = X[q == 2].mean(0); return x, -np.log(np.clip((X[q == 0] - dk) / np.maximum(X[q == 1].mean(0) - dk, 1), .01, 3))
def height(u, ids, ex):
    P = sorted((part(u, i, ex) for i in ids), key=lambda t: -t[0]); n = min(len(t) for _, t in P); S = [int(round((P[0][0] - x) * 126.9)) for x, _ in P]; full = np.zeros((n, S[-1] + W)); w = np.zeros(full.shape[1]); r = np.minimum(np.arange(W), W - 1 - np.arange(W)) + .5
    for s, (_, t) in zip(S, P): full[:, s:s + W] += t[:n] * r; w[s:s + W] += r
    full /= w; from scipy.ndimage import uniform_filter1d; A = full[:, :1200] - uniform_filter1d(full[:, :1200], 31, axis=1); h = n // 2; best = (-1, 0)
    for c2 in range(*C2):   # half a turn on, mirrored about the axis
        c = np.arange(max(8, c2 - 1190), min(c2 - 8, 1190)); a, b = A[:h][:, c], A[h:2 * h][:, c2 - c]; q = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()); best = max(best, (q, c2 / 2))
    c = best[1]; v = np.arange(full.shape[1]) - c; f = full * np.where(v <= -c, 0, np.where(v < c, np.sin(np.pi / 4 * (1 + v / c)) ** 2, 1)); m = f.shape[1] // B; s = f[:, :m * B].reshape(n, m, B).mean(2); uc = (np.arange(m) + .5) * B - .5 - c; N = 4096; s = np.fft.irfft(np.fft.rfft(s, N, axis=1) * np.abs(np.fft.rfftfreq(N)), N, axis=1)[:, :m]
    M = int(uc.max() // B); g = np.arange(-M, M + 1) * B; y, x = np.meshgrid(g, g, indexing="ij"); V = np.zeros(x.shape, np.float32)
    for i in range(n): t = 2 * np.pi * i / n; V += np.interp(x * np.cos(t) + y * np.sin(t), uc, s[i], left=0, right=0).astype(np.float32)
    return V, W - 1 - c, best[0]
if __name__ == "__main__":
    u, js, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True); J = json.loads(F.plain(f"{u}/{js}")); n, w = J["shape"][:2]; todo = [int(x) for x in sys.argv[4:]] or range(n); T = []; from PIL import Image
    with cf.ThreadPoolExecutor(48) as ex:
        for i in todo:
            if os.path.exists(f"{out}/{i}.npz"): z = np.load(f"{out}/{i}.npz"); V, c, q = z["V"], float(z["c"]), float(z["q"])
            else: V, c, q = height(u, [f[:-4] for f in J["files"][i * w:(i + 1) * w]], ex); np.savez(f"{out}/{i}.npz", V=V, c=c, q=q)
            lo, hi = np.percentile(V, [3, 99.6]); g = (np.clip((V - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8); M = V.shape[0] // 2
            for k in range(-M * B // 1000, M * B // 1000 + 1): p = M + k * 1000 // B; g[max(p, 0):p + 2, :12 + 12 * (k == 0)] = 255; g[:12 + 12 * (k == 0), max(p, 0):p + 2] = 255
            T.append(np.asarray(Image.fromarray(g).resize((600, 600), Image.LANCZOS))); print(f"height {i}: axis {c:.1f}, correlation {q:.2f}, half width {M * B}", flush=True)
    c = min(4, len(T)); T += [np.zeros((600, 600), np.uint8)] * (-len(T) % c); Image.fromarray(np.concatenate([np.concatenate(T[k:k + c], 1) for k in range(0, len(T), c)], 0)).save(out + "/all.png")
