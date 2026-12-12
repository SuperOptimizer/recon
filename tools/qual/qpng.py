# before / after crops (evaluation only): the middle slice of each label's full volume (mean of its split halves), side by side,
# through vol's u8 window, with a 2x zoom of the central 128 x 128 below.
# usage: qpng.py BOX OUT.png LABEL=prefix ...   (BOX nz,ny,nx[,...]; prefix_0.f32 / prefix_1.f32)
import sys, numpy as np
from PIL import Image, ImageDraw
nz, ny, nx = (int(float(v)) for v in sys.argv[1].split(',')[:3])
LO, HI = -0.08, 0.27
tiles = []
for a in sys.argv[3:]:
    lab, pre = a.split('=', 1)
    m = [np.memmap(pre + '_%d.f32' % h, np.float32, 'r').reshape(nz, ny, nx)[nz // 2] for h in (0, 1)]
    s = (m[0] + m[1]) / 2
    u = np.clip(np.rint(255 * (s - LO) / (HI - LO)), 0, 255).astype(np.uint8)
    cy, cx = ny // 2, nx // 2
    z = np.kron(u[cy - 64:cy + 64, cx - 64:cx + 64], np.ones((2, 2), np.uint8))
    col = np.full((ny + 20 + 256, max(nx, 256)), 0, np.uint8)
    col[20:20 + ny, :nx] = u; col[20 + ny:, :256] = z
    im = Image.fromarray(col).convert('RGB'); ImageDraw.Draw(im).text((4, 4), lab, fill=(255, 64, 64))
    tiles.append(im)
W = sum(t.width for t in tiles) + 8 * (len(tiles) - 1); out = Image.new('RGB', (W, tiles[0].height), (40, 40, 40)); x = 0
for t in tiles: out.paste(t, (x, 0)); x += t.width + 8
out.save(sys.argv[2])
