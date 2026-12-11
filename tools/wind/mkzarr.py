# winding-metric input (evaluation only): recon f32 boxes into one u8 zarr v2 (raw 64^3 chunks) of slots along z, laid out so each
# slot's 192^3 model cubes sit wholly inside the box; writes OUT.zarr, WOUT/cubes.txt (the cube list of `winding volume`) and
# OUT.zarr/slots.json (slot -> kind, source, cubes).
# usage: mkzarr.py OUT.zarr WOUT LO HI SLOT...   SLOT = name:kind:file[+file]  (kind o = 192x512x512 box, i = 256x512x256 ink box,
#   P = an already-u8 .npy volume of the o/i geometry, kind given as Po / Pi); file+file = the mean of two split halves (the full volume)
import sys, os, json, numpy as np
out, wout, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
slots = [a.split(':') for a in sys.argv[5:]]
GEOM = {'o': (192, 512, 512), 'i': (256, 512, 256)}
# source window (z0, y0, x0, nz, ny, nx) put at zarr (320 k + 144, 144, 144), and the cubes (cz, cy, cx) per slot
WIN = {'o': ((0, 0, 0), (192, 512, 512)), 'i': ((32, 0, 32), (192, 512, 192))}
CUB = {'o': [(1, y, x) for y in (1, 2, 3) for x in (1, 2, 3)], 'i': [(1, y, 1) for y in (1, 2, 3)]}
S = len(slots); shape = (320 * S + 32, 704, 704); CH = 64
os.makedirs(out, exist_ok=True); os.makedirs(wout, exist_ok=True)
json.dump({'zarr_format': 2, 'shape': list(shape), 'chunks': [CH] * 3, 'dtype': '|u1', 'compressor': None, 'fill_value': 0,
           'order': 'C', 'filters': None}, open(out + '/.zarray', 'w'))
V = np.zeros(shape, np.uint8)
meta = []; cubes = []
for k, (name, kind, src) in enumerate(slots):
    pub = kind.startswith('P'); g = kind[-1]
    if pub: A = np.load(src).astype(np.uint8)
    else:
        fs = src.split('+')
        A = sum(np.fromfile(f, np.float32).reshape(GEOM[g]) for f in fs) / len(fs)
        A = np.clip(np.rint(255 * (A - lo) / (hi - lo)), 0, 255).astype(np.uint8)
    (z0, y0, x0), (nz, ny, nx) = WIN[g]
    V[320 * k + 144:320 * k + 144 + nz, 144:144 + ny, 144:144 + nx] = A[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]
    cs = [(2 * k + c[0], c[1], c[2]) for c in CUB[g]]; cubes += cs
    meta.append({'name': name, 'kind': g, 'src': src, 'cubes': cs, 'k': k})
for a in range(0, shape[0], CH):
    for b in range(0, shape[1], CH):
        for c in range(0, shape[2], CH):
            ch = V[a:a + CH, b:b + CH, c:c + CH]
            if not ch.any(): continue
            full = np.zeros((CH,) * 3, np.uint8); full[:ch.shape[0], :ch.shape[1], :ch.shape[2]] = ch
            full.tofile('%s/%d.%d.%d' % (out, a // CH, b // CH, c // CH))
json.dump(meta, open(out + '/slots.json', 'w'), indent=1)
with open(wout + '/cubes.txt', 'w') as f:
    for c in cubes: f.write('%d %d %d\n' % c)
print('%s: %d slots, %d cubes' % (out, S, len(cubes)))
