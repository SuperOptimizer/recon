# ours vs the published volume on one box (evaluation only), per |f| band in the tangential / radial sectors (in-plane) and along z,
# Tukey(0.25) windows. Model: published P = T F + E, F = (A + B) / 2 our full volume, T a linear gain per band, E what no linear filter of
# ours explains (registration, the nominal z scale, u8 steps, other processing). From our halves: signal S = Re<A B*>, noise of the full
# N = <|A - B|^2> / 4. Printed per band: T (published's gain relative to ours), coh = |<P F*>|^2 / (<|P|^2> <|F|^2>), and
# rel = S/N of the published over ours = N / (N + E / |T|^2) (1: published holds the same information; < 1: lost).
# A row 'ours u8' does the same for our F quantised to u8 with the published-equivalent window (the share u8 alone explains).
# usage: pubcmp.py nz,ny,nx x0 y0 A.f32 B.f32 PUB.npy
import sys, numpy as np
from numpy.fft import rfftn, fftfreq, rfftfreq
from scipy.signal.windows import tukey
nz, ny, nx = map(int, sys.argv[1].split(',')); x0, y0 = map(float, sys.argv[2:4])
rd = lambda p: np.fromfile(p, np.float32).reshape(nz, ny, nx)
A, B = rd(sys.argv[4]), rd(sys.argv[5]); P = np.load(sys.argv[6]).astype(np.float32)[:, :, :]
F = (A + B) / 2
lo, hi = -0.041566, 0.23765
F8 = np.clip(np.rint(255 * (F - lo) / (hi - lo)), 0, 255).astype(np.float32)
c = np.polyfit(F.ravel()[::7], P.ravel()[::7], 1); P = (P - c[1]) / c[0]   # published into ours' units (1/cm), affine
F8 = F8 * (hi - lo) / 255 + lo
W = (tukey(nz, 0.25)[:, None, None] * tukey(ny, 0.25)[None, :, None] * tukey(nx, 0.25)[None, None, :]).astype(np.float32)
H = lambda v: rfftn((v - v.mean()) * W)
hA, hB, hF, hP, h8 = H(A), H(B), H(F), H(P), H(F8)
xc, yc = x0 + (nx - 1) / 2, y0 + (ny - 1) / 2; rr = np.hypot(xc, yc); ux, uy = xc / rr, yc / rr
fz = fftfreq(nz)[:, None, None]; fy = fftfreq(ny)[None, :, None]; fx = rfftfreq(nx)[None, None, :]
fp = np.sqrt(fx ** 2 + fy ** 2) * np.ones((nz, 1, 1)); cosr = np.abs(fx * ux + fy * uy) / np.maximum(fp, 1e-9)
fzz = np.abs(fz) * np.ones((1, ny, nx // 2 + 1)); flat = fp < 0.1
sect = {'tan': (cosr < np.cos(np.radians(60)), fp), 'rad': (cosr > np.cos(np.radians(30)), fp), 'z': (flat, fzz)}
edges = {'tan': [0.03, 0.08, 0.13, 0.18, 0.25, 0.35], 'rad': [0.03, 0.08, 0.13, 0.18, 0.25, 0.35], 'z': [0.02, 0.06, 0.10, 0.15, 0.20, 0.30, 0.40]}
print('box r %.0f px; published fit P = %.1f + %.1f mu (u8 per 1/cm); whole-box correlation %.4f' % (rr, c[1], c[0], np.corrcoef(P.ravel(), F.ravel())[0, 1]))
for k, (m, f) in sect.items():
    e = edges[k]
    print('%s bands %s' % (k, ' '.join('%.2f-%.2f' % (e[i], e[i + 1]) for i in range(len(e) - 1))))
    rows = {'S/N ours': [], 'T pub': [], 'coh pub': [], 'rel pub': [], 'rel ours u8': []}
    for i in range(len(e) - 1):
        b = m & (f >= e[i]) & (f < e[i + 1])
        S = np.real(hA[b] * np.conj(hB[b])).sum(); N = (np.abs(hA[b] - hB[b]) ** 2).sum() / 4; PF = (np.abs(hF[b]) ** 2).sum()
        rows['S/N ours'].append(S / N)
        for lab, h in (('pub', hP), ('ours u8', h8)):
            X = (h[b] * np.conj(hF[b])).sum(); T = X / PF; E = (np.abs(h[b] - T * hF[b]) ** 2).sum()
            if lab == 'pub': rows['T pub'].append(abs(T)); rows['coh pub'].append(abs(X) ** 2 / ((np.abs(h[b]) ** 2).sum() * PF))
            rows['rel ' + lab].append(N / (N + E / abs(T) ** 2))
    for lab, v in rows.items(): print('  %-12s %s' % (lab, ' '.join('%9.4f' % x for x in v)))
