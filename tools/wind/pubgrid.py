# the published PHerc0306B volume (u8, nabu, nominal z scale) resampled onto one of our boxes (evaluation only): chunks fetched from the
# open-data bucket into $PUB_CACHE (default ./pub), then published (s, row, col) = (14702.30 + 0.997238 Z + dz, 4424 - y + dy, 4424 + x + dx) with dz, dy, dx
# found by correlation against our full volume (z in 0.1-slice steps, in-plane by phase correlation, sub-pixel), trilinear.
# usage: pubgrid.py Z0,nz,y0,ny,x0,nx OURS.f32[+OURS2.f32] OUT.npy     (OUT: u8 on our grid; prints the shifts and the correlation)
import sys, os, urllib.request, numpy as np
from scipy.ndimage import map_coordinates
Z0, nz, y0, ny, x0, nx = (int(float(v)) for v in sys.argv[1].split(','))
fs = sys.argv[2].split('+'); ours = sum(np.fromfile(f, np.float32).reshape(nz, ny, nx) for f in fs) / len(fs)
out = sys.argv[3]
U = os.environ.get('PUB_URL', 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0')
# (PUB_URL: another published volume on the same grid, e.g. .../20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr/0, blosc chunks)
CD = os.environ.get('PUB_CACHE', 'pub'); os.makedirs(CD, exist_ok=True)   # the fetched chunks
M = 12   # margin (voxels) for the shift search
s = lambda Z: 14702.30 + float(os.environ.get('PUB_DZ', 0)) + 0.997238 * Z   # PUB_DZ: the 2026-12-02 vctomo volume sits 19 slices lower (-19)
lo = np.array([int(np.floor(s(Z0))) - M, 4424 - (y0 + ny - 1) - M, 4424 + x0 - M]); hi = np.array([int(np.ceil(s(Z0 + nz - 1))) + M, 4424 - y0 + M, 4424 + x0 + nx - 1 + M]) + 1
c0, c1 = lo // 128, (hi - 1) // 128
def chunk(p):   # raw or blosc chunk (the newer volumes are blosc-zstd)
    b = open(p, 'rb').read()
    if len(b) != 128 ** 3:
        from numcodecs import Blosc
        b = Blosc().decode(b)
    return np.frombuffer(b, np.uint8).reshape(128, 128, 128)
P = np.zeros(tuple((c1 - c0 + 1) * 128), np.uint8)
for a in range(c0[0], c1[0] + 1):
    for b in range(c0[1], c1[1] + 1):
        for c in range(c0[2], c1[2] + 1):
            p = '%s/%d.%d.%d' % (CD, a, b, c)
            if not os.path.exists(p):
                try: urllib.request.urlretrieve('%s/%d/%d/%d' % (U, a, b, c), p + '.part'); os.rename(p + '.part', p)
                except Exception as e: print('miss', a, b, c, e); continue
            P[(a - c0[0]) * 128:(a - c0[0] + 1) * 128, (b - c0[1]) * 128:(b - c0[1] + 1) * 128, (c - c0[2]) * 128:(c - c0[2] + 1) * 128] = chunk(p)
P = P.astype(np.float32); base = c0 * 128
k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
def sample(dz, dy, dx, sub=None):
    kk, jj, ii = (k, j, i) if sub is None else (k[sub], j[sub], i[sub])
    q = [s(Z0 + kk) + dz - base[0], 4424 - (y0 + jj) + dy - base[1], 4424 + (x0 + ii) + dx - base[2]]
    return map_coordinates(P, q, order=1, mode='nearest')
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
sub = (slice(nz // 4, 3 * nz // 4, 4), slice(16, ny - 16, 2), slice(16, nx - 16, 2))
o = ours[sub]
best = max((corr(sample(dz, 0, 0, sub), o), dz) for dz in np.arange(-M + 2, M - 2, 1.0))
best = max((corr(sample(dz, 0, 0, sub), o), dz) for dz in np.arange(best[1] - 1, best[1] + 1.01, 0.1)); dz = best[1]
# in-plane: phase correlation of the middle slices (published as resampled with dz), then a sub-pixel refinement on a 0.1 px grid
mid = slice(nz // 2 - 8, nz // 2 + 8)
A = sample(dz, 0, 0)[mid].mean(0); B = ours[mid].mean(0)
F = np.fft.fft2(A - A.mean()) * np.conj(np.fft.fft2(B - B.mean())); r = np.real(np.fft.ifft2(F / np.maximum(np.abs(F), 1e-9)))
py, px = np.unravel_index(np.argmax(r), r.shape); py = py - ny if py > ny // 2 else py; px = px - nx if px > nx // 2 else px
# A(j - py, i - px) ~ B: the published sample for our j is at row 4424 - y - (-py)... search sign and sub-pixel directly
cands = [(corr(sample(dz, sy * py + ty, sx * px + tx, sub), o), sy * py + ty, sx * px + tx) for sy in (-1, 1) for sx in (-1, 1) for ty in (0,) for tx in (0,)]
c, dy, dx = max(cands)
for step in (0.5, 0.1):
    c, dy, dx = max((corr(sample(dz, dy + a * step, dx + b * step, sub), o), dy + a * step, dx + b * step) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2))
V = sample(dz, dy, dx)
np.save(out, np.clip(np.rint(V), 0, 255).astype(np.uint8))
print('%s: dz %+.1f dy %+.1f dx %+.1f, correlation %.4f (whole box %.4f)' % (out, dz, dy, dx, c, corr(V, ours)))
