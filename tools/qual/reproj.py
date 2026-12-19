# the held-out-view reprojection metric (recon reproj; after nanorecon's withheld-ray term, github giorgioangel/nanorecon, MIT):
# usage: reproj.py REF LABEL=OUT [LABEL=OUT ...]
#   REF: recon reproj --dump --split 2 --part 1 prefix (the held-out half's measured stage-A sinograms, no phase retrieval); OUT: recon reproj --img's prefix (a split
#   part's full-slice reconstruction projected at the other part's bins). Per held-out row: 256-column patches across the slice's
#   shadow, each patch's mean and linear trend removed, Hann window; the correlation of measured and predicted spectra summed over
#   rows and patches in nanorecon's bands (cycles per detector column).
import sys, numpy as np
from scipy import fft
ref = sys.argv[1]
nb, W, c, ph, nz, pix = open(ref + '.txt').read().split()
nb, W, c, nz = int(nb), int(W), float(c), int(nz)
R = np.memmap(ref + '.f32', np.float32, 'r', shape=(nz, nb, W))
BANDS = [(0.08, 0.2), (0.2, 0.35), (0.35, 0.45)]
f = fft.rfftfreq(256); M = np.array([(f >= a) & (f < b) for a, b in BANDS])
u = np.linspace(-1, 1, 256); win = np.hanning(256)
def spec(rows, j0):
    p = rows[:, j0[:, None] + np.arange(256)[None, :]].astype(np.float64)   # rows x patches x 256
    p -= p.mean(2, keepdims=True); p -= (p @ u)[..., None] * u / (u @ u)
    return fft.rfft(p * win)
print('%-16s %s   (%s)' % ('label', '  '.join('%.2f-%.2f' % b for b in BANDS), 'rows, patches'))
for a in sys.argv[2:]:
    l, o = a.split('=', 1)
    hd = open(o + '.txt').read().split()
    ns, Wo, nzo = int(hd[0]), int(hd[1]), int(hd[2]); sel = np.array(hd[3:3 + ns], int)
    P = np.memmap(o + '.f32', np.float32, 'r', shape=(nzo, ns, Wo))
    acc = np.zeros((3, len(BANDS)))
    # patches over 90 % of each side of the axis the detector has (an offset detector, 0306B: c near one end, was one patch)
    j0 = np.arange(int(c - 0.9 * c), int(c + 0.9 * (W - 1 - c)) - 256, 256)
    for z in range(min(nz, nzo)):
        for k in range(0, ns, 64):
            A = spec(np.asarray(R[z, sel[k:k + 64]]), j0); B = spec(np.asarray(P[z, k:k + 64]), j0)
            acc += np.stack([(A * B.conj()).real.sum((0, 1)), (abs(A) ** 2).sum((0, 1)), (abs(B) ** 2).sum((0, 1))]) @ M.T
    cr = acc[0] / np.sqrt(acc[1] * acc[2])
    print('%-16s %s   (%d x %d, %d)' % (l, '  '.join('%9.5f' % v for v in cr), min(nz, nzo), ns, len(j0)))
