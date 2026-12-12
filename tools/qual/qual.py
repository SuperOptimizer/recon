# recon's quality measures on one box (evaluation only; tools/qual/README in qual.sh's header).
# usage: qual.py BOX LABEL=prefix [LABEL=prefix ...] [--pub P.npy[:z0]] [--ref LABEL] [--direct LABEL] [--json OUT]
#   BOX: nz,ny,nx,x0,y0 (pixels from the axis, y up, dx 1); prefix_0.f32 / prefix_1.f32: the split halves (vol --split 2 --part 0|1 --f32)
#   --pub: the published volume resampled onto the box (tools/wind/pubgrid.py; :z0 = the box's first slice in it)
#   --ref: the label the S/N ratios are taken against (default the first); --direct: the exact direct backprojection (--bp 1) of the
#   same recipe, for the reconstruction error of each label's two-level (hbp) backprojection.
# Headline (the user's rule): split-half S/N per band (tangential / radial in-plane, as tanradw.py; 3-D shells, as winsn.py) and the
# FSC of our full volume against the published one. Diagnostics: noise sd (air, papyrus), contrast and CNR, edge width across sheet
# surfaces, rings and streaks (coherent structure in air), the u8 window's use, the split-half FSC 0.143 resolution.
import sys, json, numpy as np
from numpy.fft import rfftn, fftfreq, rfftfreq
from scipy.signal.windows import tukey
from scipy import ndimage as ndi

args = [a for a in sys.argv[1:]]
def opt(k, d=None):
    if k in args:
        i = args.index(k); v = args[i + 1]; del args[i:i + 2]; return v
    return d
pub, ref, direct, jout = opt('--pub'), opt('--ref'), opt('--direct'), opt('--json')
nz, ny, nx, x0, y0 = (int(float(v)) for v in args[0].split(','))
labs = [a.split('=', 1) for a in args[1:]]
LO, HI = -0.08, 0.27   # vol's u8 window in the headline runs (1/cm)
rd = lambda p: np.fromfile(p, np.float32).reshape(nz, ny, nx)
W = (tukey(nz, 0.25)[:, None, None] * tukey(ny, 0.25)[None, :, None] * tukey(nx, 0.25)[None, None, :]).astype(np.float32)
H = lambda v: rfftn((v - v.mean()) * W)
fz = fftfreq(nz)[:, None, None]; fy = fftfreq(ny)[None, :, None]; fx = rfftfreq(nx)[None, None, :]
fp = np.sqrt(fx ** 2 + fy ** 2) * np.ones((nz, 1, 1)); f3 = np.sqrt(fp ** 2 + fz ** 2)
xc, yc = x0 + (nx - 1) / 2, y0 + (ny - 1) / 2; rc = np.hypot(xc, yc); ux, uy = xc / max(rc, 1e-9), yc / max(rc, 1e-9)
cosr = np.abs(fx * ux + fy * uy) / np.maximum(fp, 1e-9)
sect = {'tan': cosr < np.cos(np.radians(60)), 'rad': cosr > np.cos(np.radians(30))}
E2 = [0.03, 0.08, 0.13, 0.18, 0.25, 0.35]          # in-plane bands (cyc/px)
E3 = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]          # 3-D shells
bands = lambda e: list(zip(e[:-1], e[1:]))
# radius of each voxel about the axis (rings)
yy, xx = np.mgrid[0:ny, 0:nx]; R = np.hypot(x0 + xx, y0 + yy).astype(np.float32)   # (as vol's window_of: row iy is y0 + iy)

def masks(F):
    s = ndi.gaussian_filter(F, 1.5)
    h, e = np.histogram(s, 256); c = (e[:-1] + e[1:]) / 2; w0 = np.cumsum(h); m0 = np.cumsum(h * c)
    w1 = w0[-1] - w0; mu0 = m0 / np.maximum(w0, 1); mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    t = c[np.argmax(w0 * w1 * (mu0 - mu1) ** 2)]
    air = ndi.binary_erosion(s < t, iterations=3); pap = ndi.binary_erosion(s >= t, iterations=1)
    return air, pap, t

def one(lab, pre):
    A, B = rd(pre + '_0.f32'), rd(pre + '_1.f32'); F = (A + B) / 2; D = (A - B) / 2
    hA, hB = H(A), H(B); S = np.real(hA * np.conj(hB)); N = np.abs(hA - hB) ** 2 / 4
    o = {'label': lab}
    for k, m in sect.items():
        o['sn_' + k] = [float(S[m & (fp >= a) & (fp < b)].sum() / N[m & (fp >= a) & (fp < b)].sum()) for a, b in bands(E2)]
        o['s_' + k] = [float(S[m & (fp >= a) & (fp < b)].sum()) for a, b in bands(E2)]
    o['sn_3d'] = [float(S[(f3 >= a) & (f3 < b)].sum() / N[(f3 >= a) & (f3 < b)].sum()) for a, b in bands(E3)]
    # split-half FSC and its 0.143 crossing (fine shells)
    fine = np.linspace(0.01, 0.5, 50); fsc = []
    for a, b in zip(fine[:-1], fine[1:]):
        m = (f3 >= a) & (f3 < b); fsc.append(S[m].sum() / np.sqrt((np.abs(hA[m]) ** 2).sum() * (np.abs(hB[m]) ** 2).sum()))
    fsc = np.array(fsc); i = np.nonzero(fsc < 0.143)[0]
    o['fsc_half_0143'] = float(fine[i[0]]) if len(i) else 0.5
    air, pap, t = masks(F)
    if air.any() and pap.any() and (np.median(F[pap]) - np.median(F[air])) < 3 * D.std():   # no papyrus: the whole box is air
        air = np.ones_like(air); pap = np.zeros_like(pap)
    o['air_frac'] = float(air.mean())
    o['noise_air'] = float(D[air].std()) if air.any() else None
    o['noise_pap'] = float(D[pap].std()) if pap.any() else None
    if air.sum() > 1000 and pap.sum() > 1000:
        con = float(np.median(F[pap]) - np.median(F[air])); o['contrast'] = con; o['cnr'] = con / o['noise_air']
        # edge width: contrast over the edges' gradient; the gradient from the halves' dot product (unbiased by noise)
        gA = np.gradient(ndi.gaussian_filter(A, 0.5)); gB = np.gradient(ndi.gaussian_filter(B, 0.5))
        g2 = sum(a * b for a, b in zip(gA, gB)); g2 = g2[~ndi.binary_erosion(air, iterations=2) & ~ndi.binary_erosion(pap, iterations=2)]
        o['edge_width'] = float(0.8 * con / np.sqrt(max(np.percentile(g2, 99), 1e-30))) if g2.size else None
    if air.sum() > 1000:
        # artifacts in air: structure both halves share (signal in air is artifact), each slice's mean removed
        Ac = A - np.array([A[z][air[z]].mean() if air[z].any() else 0 for z in range(nz)])[:, None, None]
        Bc = B - np.array([B[z][air[z]].mean() if air[z].any() else 0 for z in range(nz)])[:, None, None]
        cov = float((Ac[air] * Bc[air]).mean()); o['air_artifact_rms'] = float(np.sqrt(max(cov, 0)))
        # rings: the radial profile of the shared part (1-px rings about the axis), less its 15-px running mean
        Rr = np.broadcast_to(R, (nz, ny, nx))[air].astype(np.int64); v = (Ac[air] + Bc[air]) / 2; r0 = Rr.min()
        cnt = np.bincount(Rr - r0); sm = np.bincount(Rr - r0, v); ok = cnt > 64
        prof = np.where(ok, sm / np.maximum(cnt, 1), 0); run = ndi.uniform_filter1d(prof, 15) / np.maximum(ndi.uniform_filter1d(ok * 1.0, 15), 1e-9)
        ring = (prof - run)[ok]; o['ring_rms'] = float(np.sqrt((ring ** 2 * cnt[ok]).sum() / cnt[ok].sum())) if ok.any() else None
        # streaks: what is left of the shared part in air once the rings are taken out
        o['streak_rms'] = float(np.sqrt(max(cov - (ring ** 2 * cnt[ok]).sum() / max(cnt[ok].sum(), 1) if ok.any() else cov, 0)))
    if x0 <= 0 <= x0 + nx - 1 and y0 <= 0 <= y0 + ny - 1:   # the box holds the axis: rings from full annuli (all voxels)
        # a ring is the same in every direction, papyrus is not: the radial profile in 8 sectors, high-passed; ring power = the
        # squared sector mean less its sampling variance (the between-sector spread / 8), so structure does not count as rings
        rmax = int(min(-x0, x0 + nx - 1, -y0, y0 + ny - 1)); Rr = R.astype(np.int64); inn = Rr < rmax; Fm = F.mean(0)
        sec = ((np.arctan2(y0 + yy, x0 + xx) + np.pi) / (2 * np.pi) * 8).astype(np.int64) % 8; hps = []
        for s_ in range(8):
            m_ = inn & (sec == s_); c_ = np.bincount(Rr[m_], minlength=rmax); p_ = np.bincount(Rr[m_], Fm[m_], minlength=rmax) / np.maximum(c_, 1)
            hps.append(p_ - ndi.uniform_filter1d(p_, 15))
        hps = np.array(hps); mu = hps.mean(0); var = hps.var(0, ddof=1) / 8; pw = mu ** 2 - var
        for a_, b_ in ((3, 30), (30, 100), (100, rmax)): o['ring_c_%d_%d' % (a_, b_)] = float(np.sqrt(max(pw[a_:b_].mean(), 0)))
    u = np.clip(np.rint(255 * (F - LO) / (HI - LO)), 0, 255).astype(np.uint8); h = np.bincount(u.ravel(), minlength=256) / u.size
    o['u8_clip0'], o['u8_clip255'] = float(h[0]), float(h[255]); c = np.cumsum(h)
    o['u8_p001'], o['u8_p999'] = int(np.searchsorted(c, 0.001)), int(np.searchsorted(c, 0.999))
    o['_F'] = F
    return o

res = [one(l, p) for l, p in labs]
refo = next((o for o in res if o['label'] == ref), res[0])
if pub:
    pp, _, pz = pub.partition(':'); P = np.load(pp).astype(np.float32)[int(pz or 0):int(pz or 0) + nz]
    from numpy.fft import fftn, ifftn
    def reg(F, P):   # P shifted onto F by phase correlation (sub-voxel, parabolic peak): geometry changes move the image
        X = fftn(F - F.mean()) * np.conj(fftn(P - P.mean())); c = np.real(ifftn(X / np.maximum(np.abs(X), 1e-12)))
        i = np.unravel_index(np.argmax(c), c.shape); d = []
        for ax, n in enumerate(c.shape):
            m = [i[0], i[1], i[2]]; m[ax] = (i[ax] - 1) % n; a0 = c[tuple(m)]; m[ax] = (i[ax] + 1) % n; a2 = c[tuple(m)]; a1 = c[i]
            s = i[ax] + 0.5 * (a0 - a2) / (a0 - 2 * a1 + a2 + 1e-30); d.append(s - n if s > n / 2 else s)
        k = np.meshgrid(*[fftfreq(n) for n in P.shape], indexing='ij')
        return np.real(ifftn(fftn(P) * np.exp(-2j * np.pi * sum(kk * dd for kk, dd in zip(k, d))))).astype(np.float32), d
    for o in res:
        Pr, o['pub_shift'] = reg(o['_F'], P); hP = H(Pr)
        hF = H(o['_F']); x = np.real(hF * np.conj(hP))
        o['fsc_pub'] = [float(x[(f3 >= a) & (f3 < b)].sum() / np.sqrt((np.abs(hF[(f3 >= a) & (f3 < b)]) ** 2).sum() * (np.abs(hP[(f3 >= a) & (f3 < b)]) ** 2).sum()))
                        for a, b in bands(E3)]
if direct:
    Dd = next(o for o in res if o['label'] == direct)['_F']; sd = Dd.std()
    for o in res:
        e = o['_F'] - Dd; o['err_direct_rel'] = float(e.std() / sd)
        q = lambda v: np.clip(np.rint(255 * (v - LO) / (HI - LO)), 0, 255).astype(np.int16)
        o['err_direct_u8_gt1'] = float((np.abs(q(o['_F']) - q(Dd)) > 1).mean())
B2 = ' '.join('%.2f-%.2f' % b for b in bands(E2)); B3 = ' '.join('%.2f-%.2f' % b for b in bands(E3))
print('box %s (centre r %.0f px); in-plane bands %s; 3-D shells %s' % (args[0], rc, B2, B3))
for o in res:
    print('%s:' % o['label'])
    for k in ('tan', 'rad'):
        print('  S/N %s   %s   vs %s: %s' % (k, ' '.join('%8.3f' % v for v in o['sn_' + k]), refo['label'],
                                         ' '.join('%+6.1f%%' % (100 * (a / b - 1)) for a, b in zip(o['sn_' + k], refo['sn_' + k]))))
    print('  S/N 3-D   %s   vs %s: %s' % (' '.join('%8.3f' % v for v in o['sn_3d']), refo['label'],
                                       ' '.join('%+6.1f%%' % (100 * (a / b - 1)) for a, b in zip(o['sn_3d'], refo['sn_3d']))))
    if 'fsc_pub' in o: print('  FSC vs published (3-D shells) %s   (published shifted by z %+.2f y %+.2f x %+.2f)' % ((' '.join('%.3f' % v for v in o['fsc_pub']),) + tuple(o['pub_shift'])))
    fmt = lambda k, f: (f % o[k]) if o.get(k) is not None else '-'
    print('  diag: split-half FSC 0.143 at %s cyc/px; noise sd air %s papyrus %s 1/cm; contrast %s, CNR %s; edge width %s px; air %.0f %%' % (
        fmt('fsc_half_0143', '%.3f'), fmt('noise_air', '%.5f'), fmt('noise_pap', '%.5f'), fmt('contrast', '%.4f'), fmt('cnr', '%.1f'),
        fmt('edge_width', '%.2f'), 100 * o['air_frac']))
    print('  diag: %s rms %s (rings %s, streaks %s) 1/cm; u8 clipped %.3f %% / %.3f %%, 0.1-99.9 %% at %d..%d' % (
        'air artifacts' if o['air_frac'] > 0.5 else 'shared structure in the gaps (not artifacts here)', fmt('air_artifact_rms', '%.5f'), fmt('ring_rms', '%.5f'), fmt('streak_rms', '%.5f'), 100 * o['u8_clip0'], 100 * o['u8_clip255'], o['u8_p001'], o['u8_p999']))
    rk = [k for k in o if k.startswith('ring_c_')]
    if rk: print('  rings about the axis (common to 8 sectors of the slab mean, high-passed, rms 1/cm): %s' % ', '.join('r %s-%s px %.5f' % (k.split('_')[2], k.split('_')[3], o[k]) for k in rk))
    if 'err_direct_rel' in o: print('  vs direct backprojection: rms error %.4f of the rms voxel, %.2f %% of u8 voxels off by more than 1' % (o['err_direct_rel'], 100 * o['err_direct_u8_gt1']))
if jout:
    json.dump([{k: v for k, v in o.items() if k != '_F'} for o in res], open(jout, 'w'), indent=1)
