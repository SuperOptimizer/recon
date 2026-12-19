# papyrus mask at 1/4 resolution from attenuation (f32 raw z-major or a u8 zarr slab), vc_tomography convention: (z,y,x) uint8, 1 keep.
# Per 4x-binned slice: material (Otsu on a 3x3-median), the foam ring = the thick material (survives an erosion of R px) connected to the
# outer air, the papyrus mass = interior material whose local material fraction (15x15) exceeds FR (a lone sleeve line does not),
# holes filled, dilated by MARGIN px (each px = 4 voxels). Prints the kept fraction and interior material outside the mask (doubtful).
import sys, numpy as np, scipy.ndimage as nd
R, FR, MARGIN = 5, 0.25, 6
def otsu(a):
    h, e = np.histogram(a, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c)
    wb, wf = w, w[-1] - w; mb = m / np.maximum(wb, 1); mf = (m[-1] - m) / np.maximum(wf, 1)
    return c[np.argmax(wb * wf * (mb - mf) ** 2)]
def mask_slice(b, t):
    mat = nd.median_filter(b, 3) > t
    air = ~mat
    lab, n = nd.label(air)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    outer = np.isin(lab, list(edge))
    core = nd.binary_erosion(mat, iterations=R)
    cl, n = nd.label(core)
    touch = np.unique(cl[nd.binary_dilation(outer, iterations=R + 2) & core])
    foamcore = np.isin(cl, touch[touch > 0])
    foam = nd.binary_dilation(foamcore, iterations=R + 1) & mat
    inside = nd.binary_fill_holes(foam | mat) & ~nd.binary_dilation(foam, iterations=2) & ~outer
    pm = inside & mat
    frac = nd.uniform_filter(pm.astype(np.float32), 15)
    mass = nd.binary_fill_holes(nd.binary_closing((frac > FR) & inside, iterations=3))
    keep = nd.binary_dilation(mass, iterations=MARGIN)
    # interior material outside the mass: loose fragments are kept (dilated); only long thin curves (the sleeve) stay out, as doubtful
    lab, n = nd.label(pm & ~keep, np.ones((3, 3)))
    if n:
        idx = np.arange(1, n + 1)
        area = nd.sum(np.ones_like(lab), lab, idx)
        sl = nd.find_objects(lab)
        ext = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in sl])
        sleeve = (ext > 250) & (area / np.maximum(ext, 1) < 6)   # the sleeve: long and thin (loose papyrus here < 150 px long)
        fz = nd.binary_dilation(foam, iterations=3)
        nearfoam = nd.maximum(fz.astype(np.uint8), lab, idx) > 0
        sleeve |= nearfoam & (area < 40)   # specks on the foam's inner surface
        frag = np.isin(lab, idx[~sleeve])
        keep |= nd.binary_dilation(frag, iterations=MARGIN)
    doubt = pm & ~keep
    return keep, doubt, foam
if __name__ == "__main__":
    f, nz, ny, nx, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    if len(sys.argv) > 6 and sys.argv[6] == "binned":   # already 1/4 (recon zbin): nz ny nx are the binned sizes; argv[7]: a fixed threshold
        B = np.fromfile(f, np.float32).reshape(nz, ny, nx); bz = nz
        t = float(sys.argv[7]) if len(sys.argv) > 7 else otsu(B[:, ::2, ::2].ravel())
    else:
        v = np.memmap(f, np.float32, "r", shape=(nz, ny, nx))
        bz, by, bx = nz // 4, ny // 4, nx // 4
        B = np.zeros((bz, by, bx), np.float32)
        for z in range(bz):
            B[z] = np.array(v[4 * z:4 * z + 4, :by * 4, :bx * 4]).reshape(4, by, 4, bx, 4).mean((0, 2, 4))
        t = otsu(B[:, ::2, ::2].ravel())
    M = np.zeros(B.shape, np.uint8); D = np.zeros(B.shape, bool)
    import os, multiprocessing as mp   # slices are independent: MASK_J processes (default 8; the same mask as one)
    with mp.get_context("fork").Pool(int(os.environ.get("MASK_J", "8"))) as pool:
        for z, (k, d, _) in enumerate(pool.starmap(mask_slice, ((B[z], t) for z in range(bz)), chunksize=4)): M[z] = k; D[z] = d
    np.save(out + ".npy", M)
    print(f"mask: threshold {t:.4f}, kept {M.mean() * 100:.2f} % of the box, doubtful interior material outside it: {D.sum()} binned voxels")
    # outline preview of the middle slice
    z = bz // 2; b = B[z]; lo, hi = np.percentile(b, [0.1, 99.9]); g = np.clip((b - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    edge = M[z].astype(bool) & ~nd.binary_erosion(M[z].astype(bool))
    rgb = np.stack([g, g, g], -1); rgb[edge] = [255, 40, 40]; rgb[D[z]] = [40, 120, 255]
    import zlib, struct
    h, w = g.shape; raw = b"".join(b"\0" + rgb[i].tobytes() for i in range(h))
    ch = lambda t_, d_: struct.pack(">I", len(d_)) + t_ + d_ + struct.pack(">I", zlib.crc32(t_ + d_) & 0xffffffff)
    open(out + "_outline.png", "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b""))
