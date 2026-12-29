"""punch.py RAW_DIR ROW0 ROW1: gives back the disk under rows ROW0 .. ROW1-1 of every projection of one height (they read as zeros afterwards; darks
and flats stay whole). grid.py does this behind the reconstruction, which goes through the rows in order: the volume grows as the frames shrink."""
import ctypes, glob, os, re, sys
import numpy as np, h5py
def frames(raw):   # (file, the offsets of its projections, bytes of a row)
    r = []
    for f in sorted(glob.glob(raw + "/*.idx")):
        h, *at = open(f).read().split("\n"); N, H, W = map(int, h.split()[:3]); n = re.search(r"(\d+)\.idx$", f)[1]
        with h5py.File(f"{raw}/{n}.nxs", "r") as g: key = np.ravel(g["entry1/tomo_entry/instrument/detector/image_key"][()])
        if len(key) != N: raise SystemExit(f"{f}: {N} frames, {len(key)} keys")
        r.append((f[:-4] + ".hdf", np.array([int(x) for x in at[:N]])[key == 0], W * 2))
    return r
def punch(F, r0, r1):
    lib = ctypes.CDLL(None, use_errno=True); lib.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    for f, at, row in F:
        fd = os.open(f, os.O_RDWR)
        for o in at:
            if lib.fallocate(fd, 3, int(o) + r0 * row, (r1 - r0) * row): raise OSError(ctypes.get_errno(), "fallocate: " + f)   # PUNCH_HOLE | KEEP_SIZE
        os.close(fd)
if __name__ == "__main__": punch(frames(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
