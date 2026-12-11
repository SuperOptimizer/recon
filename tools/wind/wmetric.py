# winding metric (evaluation only): the winding surface model's dense heads (nwc examples/winding volume --dump) on two volumes of the
# same place, compared per 160^3 cube core. Per pair (X, Y):
#   wind   share of sheet voxels whose winding phase agrees, |dphi - median dphi| < 0.5 wrap (phi is the model's winding coordinate,
#          1 per wrap; the median absorbs each cube's free offset); sheet voxels: band 2^3 max >= 0.5 in both, at /2
#   phi    median |dphi - median| (wraps): sub-wrap agreement of the numbering
#   dice   Dice of the sheet masks (band >= 0.5) at full resolution; corr: correlation of the band probabilities
#   nrm    mean |nX . nY| over the sheet voxels (/2)
# Per volume: sheet = share of voxels with band >= 0.5, amb = voxels with 0.2 <= band < 0.8 per sheet voxel (lower = more decisive).
# usage: wmetric.py DUMP[,DUMP2..] SLOTS.json[,SLOTS2..] var V1 V2 ...    (slots V_o0 V_o1 V_oF, V_i0 V_i1 V_iF: the halves' agreement, the full's confidence;
#                                                     paired differences per cube against V1)
#        wmetric.py DUMP SLOTS.json pair X,Y ...      (any two slots of one kind)
import sys, json, numpy as np
mode = sys.argv[3]
S = {}
for d, sj in zip(sys.argv[1].split(','), sys.argv[2].split(',')):   # several runs: DUMP1,DUMP2 SLOTS1,SLOTS2
    for s in json.load(open(sj)): s['dump'] = d; S[s['name']] = s
C, C2 = 160, 80
def load(key):
    d = '%s/%d.%d.%d/' % key
    b = np.fromfile(d + 'band.f32', np.float32).reshape(C, C, C)
    n = np.fromfile(d + 'normal.f32', np.float32).reshape(3, C2, C2, C2)
    p = np.fromfile(d + 'phase.f32', np.float32).reshape(C2, C2, C2)
    return b, n, p
def bmax2(b): return b.reshape(C2, 2, C2, 2, C2, 2).max((1, 3, 5))
def pair_cube(kx, ky):
    bx, nx, px = load(kx); by, ny, py = load(ky)
    sx, sy = bx >= 0.5, by >= 0.5
    m = (bmax2(bx) >= 0.5) & (bmax2(by) >= 0.5)
    d = (px - py)[m]; d = d - np.median(d)
    return {'wind': float((np.abs(d) < 0.5).mean()), 'phi': float(np.median(np.abs(d))),
            'dice': float(2 * (sx & sy).sum() / max(sx.sum() + sy.sum(), 1)), 'corr': float(np.corrcoef(bx.ravel(), by.ravel())[0, 1]),
            'nrm': float(np.abs((nx * ny).sum(0))[m].mean())}
def one_cube(k):
    b, _, _ = load(k)
    s = (b >= 0.5).sum()
    return {'sheet': float(s / b.size), 'amb': float(((b >= 0.2) & (b < 0.8)).sum() / max(s, 1))}
K = lambda n: [(S[n]['dump'], *c) for c in S[n]['cubes']]
PK, OK = ('wind', 'phi', 'dice', 'corr', 'nrm'), ('sheet', 'amb')
def table(rows, keys):
    a = np.array([[r[k] for k in keys] for r in rows]); return a
def fmt(m, se=None): return ' '.join('%7.4f' % v if se is None else '%7.4f+-%.4f' % (v, e) for v, e in zip(m, se if se is not None else m))
if mode == 'pair':
    for a in sys.argv[4:]:
        x, y = a.split(',')
        rows = [pair_cube(kx, ky) for kx, ky in zip(K(x), K(y))]
        t = table(rows, PK)
        print('%-24s %s: %s  (%d cubes)' % (a, ' '.join(PK), fmt(t.mean(0), t.std(0) / np.sqrt(len(t))), len(t)))
else:
    V = sys.argv[4:]
    for g, gn in (('o', 'outer box r 2640'), ('i', 'ink box')):
        if V[0] + '_' + g + '0' not in S: continue
        print('%s: halves agree (%s) | full (%s)' % (gn, ' '.join(PK), ' '.join(OK)))
        ref = None
        for v in V:
            if v + '_' + g + '0' not in S: continue
            P = table([pair_cube(a, b) for a, b in zip(K(v + '_' + g + '0'), K(v + '_' + g + '1'))], PK)
            F = table([one_cube(k) for k in K(v + '_' + g + 'F')], OK) if v + '_' + g + 'F' in S else None
            print('  %-10s %s | %s' % (v, fmt(P.mean(0)), fmt(F.mean(0)) if F is not None else '-'))
            if ref is None: ref = (P, F); continue
            dP = P - ref[0]; n = len(dP)
            print('  %-10s %s | %s   (paired vs %s, +- SE over %d cubes)' % ('  minus', ' '.join('%+.4f+-%.4f' % (m, s) for m, s in zip(dP.mean(0), dP.std(0, ddof=1) / np.sqrt(n))),
                  ' '.join('%+.4f+-%.4f' % (m, s) for m, s in zip((F - ref[1]).mean(0), (F - ref[1]).std(0, ddof=1) / np.sqrt(n))) if F is not None and ref[1] is not None else '-', V[0], n))
