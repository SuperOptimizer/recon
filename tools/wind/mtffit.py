# detector MTF from raw flats (evaluation only; villa idea 4 input): the noise power spectrum of consecutive flat differences, radial,
# along rows and along columns, fitted as a M(nu)^2 + b with M Gaussian exp(-2 pi^2 s^2 nu^2) (photon noise blurred by the scintillator
# plus a white floor). Also prints the measured sqrt((NPS - b) / (NPS(0) - b)) as a table usable as an MTF.
# usage: mtffit.py PARTDIR   (a raw part directory: scan0003 flats; frames via `recon h5frames` ($RECON_BIN) into $FLAT_CACHE)
import sys, os, numpy as np
from scipy.optimize import curve_fit
H, W, T = 1200, 2528, 256
d = sys.argv[1]
def frames(path):
    import subprocess, hashlib
    fc = os.environ.get('FLAT_CACHE', 'flats'); os.makedirs(fc, exist_ok=True)
    o = os.path.join(fc, hashlib.md5(path.encode()).hexdigest() + '.u16')
    if not os.path.exists(o): subprocess.run([os.environ.get('RECON_BIN', 'recon'), 'h5frames', '--file', path, '--out', o], check=True, stdout=subprocess.DEVNULL)
    return np.memmap(o, np.uint16, 'r').reshape(-1, H, W)
flats = sorted(os.path.join(d, 'scan0003', f) for f in os.listdir(os.path.join(d, 'scan0003')))
F = np.concatenate([np.asarray(frames(flats[0]), np.float32), np.asarray(frames(flats[1]), np.float32)])
Dif = F[1::2] - F[0::2]
win = np.outer(np.hanning(T), np.hanning(T)).astype(np.float32)
P = np.zeros((T, T)); n = 0
m = F.mean(0)
for i in range(0, H - T + 1, T):
    for j in range(0, W - T + 1, T):
        if m[i:i + T, j:j + T].mean() < 0.3 * m.max(): continue
        t = Dif[:, i:i + T, j:j + T]; t = (t - t.mean((1, 2), keepdims=True)) * win
        P += (np.abs(np.fft.fft2(t)) ** 2).mean(0); n += 1
P /= n
f = np.fft.fftfreq(T); fy, fx = f[:, None], f[None, :]; fr = np.hypot(fx, fy)
edges = np.arange(0.02, 0.52, 0.02); cen = (edges[:-1] + edges[1:]) / 2
def prof(mask): return np.array([P[mask & (fr >= edges[k]) & (fr < edges[k + 1])].mean() for k in range(len(cen))])
ang = np.abs(np.arctan2(np.abs(fy), np.abs(fx)) + 0 * fr)
rad = prof(np.ones_like(fr, bool)); along_x = prof(ang < np.radians(20)); along_y = prof(ang > np.radians(70))
def model(nu, a, s, b): return a * np.exp(-4 * np.pi ** 2 * s ** 2 * nu ** 2) + b
print('%s: %d tiles of %d^2, %d differences' % (os.path.basename(d), n, T, len(Dif)))
for lab, pr in (('radial', rad), ('along columns (fx)', along_x), ('along rows (fy)', along_y)):
    p, _ = curve_fit(model, cen, pr, p0=(pr[0], 0.5, pr[-1] * 0.5), bounds=([0, 0.05, 0], [np.inf, 3, np.inf]))
    a, s, b = p
    M = np.sqrt(np.clip((pr - b) / a, 1e-6, None))
    print('  %-20s sigma %.3f px, floor %.3f of the peak; fit rms %.2f %%' % (lab, s, b / (a + b), 100 * np.sqrt(np.mean((model(cen, *p) / pr - 1) ** 2))))
    print('    nu   ' + ' '.join('%5.2f' % c for c in cen[::2]))
    print('    NPS  ' + ' '.join('%5.3f' % (v / pr[0]) for v in pr[::2]))
    print('    M    ' + ' '.join('%5.3f' % v for v in M[::2]))
