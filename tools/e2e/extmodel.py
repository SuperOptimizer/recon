#!/usr/bin/env python3
"""extmodel.py FBP.zarr K4.npz OUT.npz [MARGIN]: the exterior model of one FBP slab for the cropped projection archive.
Every 8th slice of the slab (u8, recon's window), averaged over 8x8 pixels, with the case interior (the K4 keep mask of maska.py's
MASKA_K4OUT, 1/4 grid, plane j = slice 4j) dilated by MARGIN 1/8 cells (default 2: 16 voxels) set to 0: the case and everything outside
it, at 1/8 resolution in z, y and x. OUT.npz: E (u8 means, 0 inside), mu_lo / mu_hi (the window, 1/cm), z0 (the slab's first slice in
recon's frame, from .zattrs recon.Z0) and the 1/8 grid's origin in the slab (slice 0, row 0, column 0)."""
import json, sys
import numpy as np
import scipy.ndimage as nd
import zarr
src, kpath, out = sys.argv[1:4]
margin = int(sys.argv[4]) if len(sys.argv) > 4 else 2
a = zarr.open_array(src, mode="r")
NZ, NY, NX = a.shape
k4 = np.load(kpath)["K4"]
at = json.load(open(src + "/.zattrs")); rc = at.get("recon", {})
nz8, ny8, nx8 = (NZ + 7) // 8, NY // 8, NX // 8
E = np.zeros((nz8, ny8, nx8), np.uint8)
M = np.zeros((nz8, ny8, nx8), np.float32)
for z0 in range(0, NZ, 128):   # (each 128^3 chunk read once: 128 slices x 128 rows x every column, every 8th slice of it pooled)
    for y0 in range(0, ny8 * 8, 128):
        y1 = min(y0 + 128, ny8 * 8)
        b = np.asarray(a[z0:min(z0 + 128, NZ):8, y0:y1, :nx8 * 8]).astype(np.float32)
        M[z0 // 8:z0 // 8 + b.shape[0], y0 // 8:y1 // 8] = b.reshape(b.shape[0], (y1 - y0) // 8, 8, nx8, 8).mean(axis=(2, 4))
for i in range(nz8):
    m = M[i]
    j = min(2 * i, len(k4) - 1); k = k4[j][:ny8 * 2, :nx8 * 2]
    k8 = np.zeros((ny8, nx8), bool); kk = k.reshape(k.shape[0] // 2, 2, k.shape[1] // 2, 2).any(axis=(1, 3)); k8[:kk.shape[0], :kk.shape[1]] = kk
    if margin > 0: k8 = nd.binary_dilation(k8, iterations=margin)
    m[k8] = 0
    E[i] = np.clip(np.rint(m), 0, 255).astype(np.uint8)
np.savez_compressed(out, E=E, mu_lo=rc.get("lo_per_cm", -0.25), mu_hi=rc.get("hi_per_cm", 0.5), z0=rc.get("Z0", 0), step=8, margin=margin,
                    shape=np.array([NZ, NY, NX]))
print(f"extmodel: {src} -> {out}: {E.shape}, exterior {100 * (E > 0).mean():.1f} % of cells, margin {margin}")
