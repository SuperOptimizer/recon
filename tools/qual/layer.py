# recon's layer measures on one box (evaluation only), after nanorecon (github giorgioangel/nanorecon 9c5a4fe, MIT License,
# Copyright (c) 2026 Giorgio Angelotti: sequences.py's stack discovery and cross-split matching and metrics.py's directional FRC are
# ported here, with their constants).
# usage: layer.py NZ,NY,NX LABEL=prefix [LABEL=prefix ...] [--ref LABEL] [--zstep 16] [--json OUT]
#   prefix_0.f32 / prefix_1.f32: the split halves (vol --split 2 --part 0|1 --f32), 1/cm, slice-major
# Per slice (every zstep-th), per 256 x 256 crop:
#   span: stacks of four ridges and three valleys found on the reference's half h (the same paths for every label: discovery happens
#     once, on --ref), each followed across nine sections 2 px apart on the label's other half (1 - h); the longest run of sections
#     whose seven extrema all match, as a share of 16 px, minus the same at the +-23 px displaced controls (net span); long: the net
#     share of stacks matched over all nine sections
#   frc: Fourier ring correlation of the label's two halves in 32 x 32 patches on layers (the reference's structure-tensor coherence
#     > 0.28), only the frequencies within +-15 deg of the layer normal: rings 4-5 (0.13-0.19 cyc/px) and 11-13 (0.34-0.44)
#   line: the correlation of the halves' profiles along the normal (32 px, 5 lines), the same bands
import sys, json, numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

args = sys.argv[1:]
def opt(k, d=None):
    if k in args:
        i = args.index(k); v = args[i + 1]; del args[i:i + 2]; return v
    return d
ref, zstep, jout = opt('--ref'), int(opt('--zstep', '16')), opt('--json')
selfd = '--self' in args
if selfd: args.remove('--self')
nz, ny, nx = (int(v) for v in args[0].split(','))
labs = [a.split('=', 1) for a in args[1:]]
ref = ref or labs[0][0]
rd = lambda p: np.fromfile(p, np.float32).reshape(nz, ny, nx)

# --- nanorecon probes.py / sequences.py (MIT) ---
def take(image, xy, order=1): return map_coordinates(image, [xy[..., 1], xy[..., 0]], order=order, mode='nearest')
def vector(angle): return np.stack((np.cos(angle), np.sin(angle)), axis=-1)
def perpendicular(normal): return normal[..., ::-1] * [1, -1]
def tensor(image, sigma=1.05, rho=4):
    gx = gaussian_filter(image, sigma, order=(0, 1)); gy = gaussian_filter(image, sigma, order=(1, 0))
    u = (gx + 1j * gy) ** 2; u /= np.sqrt(1e-6 + abs(u))
    return gaussian_filter(u, rho) / (gaussian_filter(abs(u), rho) + 1e-10)
S = np.arange(-8, 9, 2); U = np.arange(-23, 23.01, 0.5); MID = len(U) // 2
BASIS = np.stack((np.ones_like(S), S, S ** 2), axis=-1); SIGN = np.array([1, -1, 1, -1, 1, -1, 1])
def profiles(image, origins, normals):
    s = np.arange(S[0] - 7, S[-1] + 8)
    grid = origins[:, None, None, :] + normals[:, None, None, :] * U[None, :, None] + perpendicular(normals)[:, None, None, :] * s[:, None, None]
    a = take(gaussian_filter(image, 0.85), grid, 3)
    return gaussian_filter1d(a, 2.4, axis=1)[:, 7:-7:2, :]
def extrema(a):
    prev, mid, fol = a[..., :-2], a[..., 1:-1], a[..., 2:]
    found = np.zeros_like(a, dtype='i1')
    found[..., 1:-1] = ((mid > prev) & (mid >= fol)).astype('i1') - ((mid < prev) & (mid <= fol))
    return found
def geometry(v, k, vlo, vhi):
    spacing = np.diff(k[..., ::2], axis=-1)
    return ((spacing.min(-1) >= 6) & (spacing.max(-1) <= 28) & (spacing.max(-1) <= 2.5 * spacing.min(-1)) & (np.diff(k, axis=-1).min(-1) >= 2)
            & ((-SIGN[:-1] * np.diff(v, axis=-1)).min(-1) >= 0.002) & (v.min(-1) > vlo) & (v.max(-1) < vhi))
def seeds(p, vlo, vhi):
    a = p[:, len(S) // 2]
    rid, col = np.nonzero(extrema(a))
    if len(col) < 7: return np.empty(0, int), np.empty((0, 7), int)
    win = np.lib.stride_tricks.sliding_window_view(col, 7)
    keep = (rid[:-6] == rid[6:]) & (abs(win[:, 3] - MID) <= 8)
    rid, win = rid[:-6][keep], win[keep]
    good = geometry(a[rid[:, None], win], win, vlo, vhi)
    return rid[good], win[good]
def match(a, expected, tol, discovery=False):
    kind = extrema(a); k = np.rint(expected).astype(int)
    nearby = np.clip(k[..., None] + np.arange(-tol, tol + 1), 1, len(U) - 2)
    loc = np.arange(len(a))[:, None, None]
    dist = np.where(kind[loc, nearby] == SIGN[:, None], abs(nearby - expected[..., None]), 100.0)
    best = np.take_along_axis(nearby, dist.argmin(-1)[..., None], axis=-1)[..., 0]
    row = loc[:, :, 0]; number = np.cumsum(abs(kind), axis=1)
    ordered = (np.diff(number[row, best], axis=1) == 1).all(1)
    valid = (dist.min(-1).max(-1) <= tol + 1e-6) & ordered
    if discovery: valid &= np.diff(best, axis=-1).min(-1) >= 2
    else:
        v = a[row, np.clip(k, 0, len(U) - 1)]; valid &= (-SIGN[:-1] * np.diff(v, axis=-1) > 0).all(1)
    return valid, best
def longest(mask):
    run = np.zeros(mask.shape[:-1], dtype=int); best = run.copy()
    for col in np.moveaxis(mask, -1, 0): run = (run + 1) * col; best = np.maximum(best, run)
    return best
def coordinates(origin, normal, pred): return origin + perpendicular(normal) * S[:, None, None] + normal * (pred - MID)[..., None] * 0.5
def discover(image, region, half, vlo, vhi):
    y, x = np.mgrid[36:221:3, 36:221:3].reshape(2, -1)
    sub = (x // 128 + y // 128 + region) % 2 == half
    y, x = y[sub], x[sub]
    local = tensor(image, 1.1, 7)[y, x]; ii = abs(local) > 0.28
    origins = np.stack((x, y), 1)[ii]; normals = vector(0.5 * np.angle(local[ii]))
    if not len(origins): return []
    a = profiles(image, origins, normals); rid, center = seeds(a, vlo, vhi)
    if not len(rid): return []
    p = a[rid]; origin, n = origins[rid], normals[rid]
    k = np.zeros((len(p), len(S), 7)); ok = np.zeros((len(p), len(S)), bool); mid = len(S) // 2
    k[:, mid] = center; ok[:, mid] = True
    for d in [-1, 1]:
        for j in range(1, mid + 1):
            t = mid + j * d; prev = k[:, t - d]
            valid, idx = match(p[:, t], prev, 3, True)
            k[:, t] = np.where(valid[:, None], idx, prev); ok[:, t] = valid
    w = ok.astype(float)
    coef = np.linalg.solve(BASIS.T @ (w[..., None] * BASIS) + np.eye(3) * 1e-8, BASIS.T @ (k * w[..., None]))
    pred = BASIS @ coef; err = abs(k - pred) * 0.5
    support = match(p.reshape(-1, len(U)), pred.reshape(-1, 7), 2)[0].reshape(len(p), len(S))
    slope = 0.5 * (coef[:, 1, None, :] + 2 * S[None, :, None] * coef[:, 2, None, :])
    space = np.diff(pred[:, :, ::2], axis=2) * 0.5
    good = ((longest(support) >= 7) & (abs(slope).max((1, 2)) <= 0.7) & (np.ptp(slope, axis=2).max(1) <= 0.65) & (space.min((1, 2)) >= 2.75)
            & (space.max((1, 2)) <= 14.5) & (np.diff(pred, axis=2).min((1, 2)) >= 1.5) & (pred.min((1, 2)) >= 4) & (pred.max((1, 2)) <= len(U) - 5))
    quality = support.sum(1) - (err * support[..., None]).sum((1, 2)) / (7 * support.sum(1).clip(1))
    found = []
    for i in np.argsort(-quality):
        if not good[i]: continue
        if any(np.linalg.norm(f['origin'] - origin[i]) < 36 for f in found): continue
        xy = coordinates(origin[i], n[i], pred[i]); tile = (int(origin[i][1] // 128), int(origin[i][0] // 128))
        if (xy[:, :, 0] // 128 != tile[1]).any() or (xy[:, :, 1] // 128 != tile[0]).any(): continue
        if (np.minimum(xy, 255 - xy) < (23 * abs(n[i]) + 8 * abs(perpendicular(n[i])) + 5)).any(): continue
        found.append(dict(origin=origin[i], normal=n[i], pred=pred[i]))
    return found
def assess(data, paths, tol=2):
    origins = np.stack([d['origin'] for d in paths]); normals = np.stack([d['normal'] for d in paths]); pred = np.stack([d['pred'] for d in paths])
    centers = origins[:, None] + normals[:, None] * np.array([0, -23, 23])[None, :, None]
    p = profiles(data, centers.reshape(-1, 2), normals.repeat(3, axis=0))
    m, _ = match(p.reshape(-1, len(U)), pred.repeat(3, axis=0).reshape(-1, 7), tol)
    lengths = longest(m.reshape(len(paths), 3, len(S)))
    span = (lengths - 1).clip(0) / (len(S) - 1)
    return span[:, 0] - span[:, 1:].mean(1), 1.0 * (lengths[:, 0] >= 7) - (lengths[:, 1:] >= 7).mean(1)
# metrics.py's directional FRC and line correlation
WIN = np.hanning(32); WIN2 = np.outer(WIN, WIN)
FY, FX = np.meshgrid(fft.fftfreq(32), fft.fftfreq(32), indexing='ij')
RING = np.floor(np.hypot(FX, FY) * 32).astype(int); ANG = np.arctan2(FY, FX)
BANDS = [(4, 6), (11, 14)]
def spec_terms(img, centers, theta):
    nrm = vector(theta)
    lines = centers[:, None, None] + nrm[:, None, None] * (np.arange(32) - 15.5)[None, None, :, None] + perpendicular(nrm)[:, None, None] * np.arange(-2, 3)[None, :, None, None]
    prof = take(img, lines, 3)
    line = fft.rfft(WIN * (prof - np.average(prof, axis=2, weights=WIN)[..., None]))
    ci = np.rint(centers).astype(int)
    pt = np.stack([img[y - 16:y + 16, x - 16:x + 16] for x, y in ci])
    c0 = (pt * WIN2).sum((1, 2), keepdims=True) / WIN2.sum()
    return line, fft.fft2(WIN2 * (pt - c0))

# --- the box ---
crops = [(y, x) for y in range(0, ny - 255, 256) for x in range(0, nx - 255, 256)]
zs = list(range(zstep // 2, nz, zstep))
R0 = [rd(p + '_%d.f32' % h) for h in (0, 1) for l, p in labs if l == ref]
lv = np.percentile(R0[0][zs], [50, 99.5])
vlo, vhi = 0.15 * lv[0], 1.35 * lv[1]   # nanorecon's 0.015 / 0.135 (1/cm, its papyrus ~0.1) scaled to this box's levels
paths = {}   # (z, crop, h) -> paths found on the reference's half h
cent = {}    # (z, crop) -> patch centres and normals on layers (the reference's mean of halves)
for z in zs:
    for ci, (y, x) in enumerate(crops):
        for h in (0, 1):
            ps = discover(R0[h][z, y:y + 256, x:x + 256].astype(np.float64), ci, h, vlo, vhi)
            if ps: paths[(z, ci, h)] = ps
        m = 0.5 * (R0[0][z, y:y + 256, x:x + 256] + R0[1][z, y:y + 256, x:x + 256]).astype(np.float64)
        loc = tensor(m, 1.1, 7)
        gy, gx = np.mgrid[24:233:16, 24:233:16].reshape(2, -1)
        ok = abs(loc[gy, gx]) > 0.28
        cent[(z, ci)] = (np.stack((gx[ok], gy[ok]), 1).astype(float), 0.5 * np.angle(loc[gy[ok], gx[ok]]))
npath = sum(len(v) for v in paths.values())
print('layer: %d slices x %d crops, %d stacks on %s (value window %.3f..%.3f), %d layer patches' % (len(zs), len(crops), npath, ref, vlo, vhi,
      sum(len(v[1]) for v in cent.values())))
res = {}
for l, p in labs:
    V = [rd(p + '_%d.f32' % h) for h in (0, 1)]
    sp, lg = [], []
    if selfd:   # discovery on this label's own half h, matched on its half 1 - h (no reference: each label's own reproducible stacks)
        paths = {}
        for z in zs:
            for ci, (y, x) in enumerate(crops):
                for h in (0, 1):
                    ps = discover(V[h][z, y:y + 256, x:x + 256].astype(np.float64), ci, h, vlo, vhi)
                    if ps: paths[(z, ci, h)] = ps
    acc = {k: np.zeros(3) for k in ('frc0', 'frc1', 'line0', 'line1')}
    for (z, ci, h), ps in paths.items():
        y, x = crops[ci]
        a, b = assess(V[1 - h][z, y:y + 256, x:x + 256].astype(np.float64), ps)
        sp += list(a); lg += list(b)
    for (z, ci), (c, th) in cent.items():
        if not len(th): continue
        y, x = crops[ci]
        A = [spec_terms(V[h][z, y:y + 256, x:x + 256].astype(np.float64), c, th) for h in (0, 1)]
        for bi, (lo, hi) in enumerate(BANDS):
            band = (RING >= lo) & (RING < hi)
            sel = abs(np.cos(ANG[band][None] - th[:, None])) >= np.cos(np.pi / 12)
            pa, pb = A[0][1][:, band], A[1][1][:, band]
            acc['frc%d' % bi] += [((pa * pb.conj()).real * sel).sum(), (abs(pa) ** 2 * sel).sum(), (abs(pb) ** 2 * sel).sum()]
            la, lb = A[0][0][..., lo:hi], A[1][0][..., lo:hi]
            acc['line%d' % bi] += [(la * lb.conj()).real.sum(), (abs(la) ** 2).sum(), (abs(lb) ** 2).sum()]
    r = {k: v[0] / np.sqrt(v[1] * v[2]) for k, v in acc.items()}
    r['span'] = float(np.mean(sp)) if sp else float('nan'); r['long'] = float(np.mean(lg)) if lg else float('nan')
    r['span_se'] = float(np.std(sp) / np.sqrt(max(len(sp), 1)))
    r['n'] = len(sp); r['rec'] = float(np.sum(lg)) / len(zs)   # stacks recovered over all nine sections (net of the controls) per slice
    res[l] = r
print('%-14s %5s %7s %16s %8s %9s %9s %9s %9s' % ('label', 'n', 'rec/sl', 'net span (+-se)', 'long', 'frc.13-19', 'frc.34-44', 'line.13-19', 'line.34-44'))
for l, r in res.items():
    print('%-14s %5d %7.3f %8.4f +-%.4f %8.4f %9.4f %9.4f %9.4f %9.4f' % (l, r['n'], r['rec'], r['span'], r['span_se'], r['long'], r['frc0'], r['frc1'], r['line0'], r['line1']))
if jout: json.dump({l: {k: float(v) for k, v in r.items()} for l, r in res.items()}, open(jout, 'w'), indent=1)
