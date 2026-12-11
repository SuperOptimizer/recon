# recon arrays in numpy. Everything recon writes (roi boxes, frame, h5frames, zdump, cached mean flats) is a zarr v2 array, blosc-zstd
# with a byte shuffle; raw files written before stay readable. load(p, shape, dtype): p a zarr directory, or a raw file (shape, dtype
# given); a raw name (x.f32, x.u16, x.raw) whose zarr twin (x.zarr) exists reads the twin. lazy=True: the zarr array itself (sliced on
# demand) or a memmap. save(p, a): a compressed zarr the same way recon writes one (nothing new is written raw).
import os
import numpy as np

RAW_EXT = ('.f32', '.u16', '.u8', '.raw')


def path_of(p):
    if not os.path.isdir(p):
        for e in RAW_EXT:
            if p.endswith(e) and os.path.isdir(p[:-len(e)] + '.zarr'):
                return p[:-len(e)] + '.zarr'
    return p


def load(p, shape=None, dtype=np.float32, lazy=False):
    p = path_of(p)
    if os.path.isdir(p):
        import zarr
        a = zarr.open(p, mode='r')
        if lazy:
            return a
        a = a[:]
    else:
        a = np.memmap(p, dtype, 'r') if lazy else np.fromfile(p, dtype)
    return a if shape is None else a.reshape(shape)


def save(p, a, chunks=None, attrs=None):
    import zarr
    from numcodecs import Blosc
    a = np.ascontiguousarray(a)
    if chunks is None:   # recon's default: 64 along leading axes, 256 along the last two
        chunks = tuple(min(n, 256 if d >= a.ndim - 2 else 64) for d, n in enumerate(a.shape))
    z = zarr.open_array(p, mode='w', shape=a.shape, chunks=chunks, dtype=a.dtype, zarr_format=2,
                        compressor=Blosc(cname='zstd', clevel=3, shuffle=Blosc.SHUFFLE))
    z[:] = a
    if attrs:
        z.attrs.update(attrs)
    return z
