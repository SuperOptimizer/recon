# quality items 3 + 4: Helgason-Ludwig moments of aligncheck's slice-0 raw sinogram (nbin x W per turn, -log after Paganin, half
# acquisition). Full projection at t in [0, pi) from bins b and b + nbin/2 (the mirror u -> -u) with the weights wh:
#   M(t) = sum_j wh_j (p(t, j) + p(t + pi, j))            constant for a consistent parallel scan
#   C(t) = sum_j wh_j (j - c) (p(t, j) - p(t + pi, j)) / M  = x cos t + y sin t (+ an axis offset)
# Item 3: C's residual from the sinusoid (px): per-angle shift error, with a noise estimate (difference of neighbouring bins:
# motion is smooth over ~1 bin, noise is not). Item 4: p' = p + c2 p^2 fitted so that M'(t) is flattest.
import sys, re, numpy as np
for pre in sys.argv[1:]:
    log = open(pre + '.log').read()
    m = re.search(r'sinogram (\d+) bins x (\d+) columns, axis c ([-\d.]+), ph ([-\d.]+)', log)
    nb, W, c, ph = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
    p = np.fromfile(pre + '_sino.f32', np.float32).reshape(nb, W).astype(np.float64)
    wh = np.fromfile(pre + '_wh.f32', np.float32).astype(np.float64)
    h = nb // 2; u = np.arange(W) - c; t = ph + np.arange(h) * 2 * np.pi / nb
    a, b = p[:h], p[h:2 * h]
    M = (a * wh).sum(1) + (b * wh).sum(1)
    C = ((a - b) * wh * u).sum(1) / M
    X = np.stack([np.ones(h), np.cos(t), np.sin(t)], 1)
    co, *_ = np.linalg.lstsq(X, C, rcond=None); r = C - X @ co
    nz = np.diff(r).std() / np.sqrt(2)
    # smooth part: running mean over 65 bins (~1.8 deg)
    k = 65; sm = np.convolve(np.r_[r[-k:], r, r[:k]], np.ones(k) / k, 'same')[k:-k]
    print('%s: %d bins x %d cols, axis c %.2f, p max %.3f' % (pre, nb, W, c, p.max()))
    print('  COM: offset %+.3f px, x %.1f, y %.1f; residual rms %.4f px, noise (bin-to-bin) %.4f px, smooth part (65 bins) rms %.4f px' %
          (co[0], co[1], co[2], r.std(), nz, sm.std()))
    sp = np.abs(np.fft.rfft(r)) ** 2; fr = np.arange(len(sp))
    for lo, hi in ((1, 4), (4, 16), (16, 64), (64, 256), (256, 1024), (1024, len(sp))):
        print('    residual power in cycles/half-turn %4d-%4d: rms %.4f px' % (lo, hi, np.sqrt(2 * sp[lo:hi].sum()) / h))
    Mm = M.mean()
    print('  mass: rms %.3e rel; bin-to-bin noise %.3e rel; smooth (65 bins) %.3e rel' % (M.std() / Mm, np.diff(M).std() / np.sqrt(2) / Mm,
          (np.convolve(np.r_[M[-k:], M, M[:k]], np.ones(k) / k, 'same')[k:-k] - Mm).std() / Mm))
    M2 = (a * a * wh).sum(1) + (b * b * wh).sum(1)
    for lab, idx in (('all', np.ones(h, bool)), ('even', np.arange(h) % 2 == 0), ('odd', np.arange(h) % 2 == 1)):
        Y = np.stack([np.ones(idx.sum()), M2[idx]], 1); q, *_ = np.linalg.lstsq(Y, M[idx], rcond=None)
        c2 = -q[1]; Mc = M + c2 * M2
        print('  beam hardening fit (%s bins): c2 %+.4f; mass rms %.3e -> %.3e rel; M2 varies %.3e rel, corr(M, M2) %.3f' %
              (lab, c2, M.std() / Mm, Mc.std() / Mc.mean(), M2.std() / M2.mean(), np.corrcoef(M, M2)[0, 1]))
    np.save(pre + '_hl.npy', np.stack([t, C, r, M, M2]))
