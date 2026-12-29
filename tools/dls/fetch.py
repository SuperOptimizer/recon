"""fetch.py URL_DIR JSON ROW OUT [R0:R1] [CONNS]: one height (ROW of the json's grid) of a DLS I12 grid scan from an open bucket, for `recon --scroll OUT`.
Every master (.nxs) and, of each pco1-NNNNNN.hdf, the detector rows R0:R1 of all frames, written at their own places into a sparse file of the full
size, so that a height takes the disk of its rows only; beside it pco1-NNNNNN.idx, one line `frames H W R0 R1` and then each frame's offset in the file
(the frames lie uncompressed, a chunk each). What is there already is not fetched again (pco1-NNNNNN.got, a byte a frame).
With LEAVE=BYTES in the environment it waits, between two frames, as long as the disk has less than that left; LEAVE=FILE: the file says how many, and may be written anew meanwhile.
The place of the frames is read with h5py over HTTP ranges. Prints MB/s; code 1 if something is missing at the end."""
import http.client, io, json, multiprocessing as mp, os, sys, time, urllib.parse, urllib.request
LEAVE = os.environ.get("LEAVE", "")
def leave():
    if not LEAVE.startswith("/"): return float(LEAVE or 0)
    try: return float(open(LEAVE).read())
    except (OSError, ValueError): return 1e18   # being written
def get(u, a, n, c=[None, None]):   # bytes [a, a + n) over a kept connection; a line that is down for some minutes is waited for
    p = urllib.parse.urlsplit(u)
    for t in range(40):
        try:
            if c[1] != p.netloc or c[0] is None: c[0], c[1] = http.client.HTTPSConnection(p.netloc, timeout=15), p.netloc
            c[0].request("GET", p.path, headers={"Range": f"bytes={a}-{a + n - 1}"}); r = c[0].getresponse(); b = bytearray(n); m = memoryview(b); k = 0
            while k < n and (j := r.readinto(m[k:])): k += j
            if r.status == 206 and k == n: return b
            r.close(); c[0].close(); c[0] = None
        except (OSError, http.client.HTTPException): c[0] = None
        time.sleep(min(15, .5 * 2 ** min(t, 6)))
    raise OSError(f"{u}: bytes {a} + {n} not to be had")
def plain(u, method="GET"):   # a whole small object, or its size
    for t in range(30):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, method=method), timeout=60) as r: return r.read() if method == "GET" else int(r.headers["Content-Length"])
        except OSError:
            if t == 29: raise
            time.sleep(min(15, .5 * 2 ** min(t, 6)))
class Remote(io.RawIOBase):
    def __init__(s, u): s.u, s.p = u, 0; s.n = plain(u, "HEAD")
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o + (0, s.p, s.n)[w]; return s.p
    def readinto(s, b):
        n = min(len(b), s.n - s.p)
        if n > 0: b[:n] = get(s.u, s.p, n); s.p += n
        return max(n, 0)
def index(u, f, r0, r1):   # the places of the frames, into the sparse file and its .idx
    import h5py
    r = Remote(u); h = h5py.File(io.BufferedReader(r, 1 << 16), "r"); d = h["entry/instrument/detector/data"]; N, H, W = d.shape
    if d.dtype != "<u2" or d.compression or d.chunks not in (None, (1, H, W)): raise SystemExit(f"{u}: not plain 16-bit frames, a chunk each")
    at = [d.id.get_offset() + k * H * W * 2 for k in range(N)] if d.chunks is None else [d.id.get_chunk_info(k).byte_offset for k in range(N)]
    with open(f, "ab") as g: g.truncate(r.n)
    with open(f[:-4] + ".idx.t", "w") as g: g.write(f"{N} {H} {W} {r0} {r1}\n" + "".join(f"{a}\n" for a in at))
    os.replace(f[:-4] + ".idx.t", f[:-4] + ".idx")
def work(j):
    u, f, k, a, n = j
    while LEAVE and os.statvfs(f).f_bavail * os.statvfs(f).f_frsize < leave(): time.sleep(2)
    b = get(u, a, n); g = os.open(f, os.O_WRONLY)
    try: os.pwrite(g, b, a)
    finally: os.close(g)
    return f, k, n
if __name__ == "__main__":
    if len(sys.argv) < 5: raise SystemExit(__doc__)
    base, js, row, out = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]), sys.argv[4]; r0, r1 = map(int, (sys.argv[5] if len(sys.argv) > 5 else "0:0").split(":")); conns = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    J = json.loads(plain(f"{base}/{js}")); w = J["shape"][1]; ids = [x[:-4] for x in J["files"][row * w:(row + 1) * w]]; os.makedirs(out, exist_ok=True); jobs, got = [], {}
    with open(f"{out}/scan.json", "w") as g: json.dump(J, g, indent=1)
    for i in ids:
        if not os.path.exists(f"{out}/{i}.nxs"):
            b = plain(f"{base}/{i}.nxs")
            with open(f"{out}/{i}.nxs", "wb") as g: g.write(b)
        f, u = f"{out}/pco1-{i}.hdf", f"{base}/pco1-{i}.hdf"
        if not os.path.exists(f[:-4] + ".idx"): index(u, f, r0, r1)
        with open(f[:-4] + ".idx") as g: N, H, W, a, b = map(int, g.readline().split()); at = [int(x) for x in g]
        if b <= a: a, b = 0, H
        if not os.path.exists(f[:-4] + ".got"): open(f[:-4] + ".got", "wb").write(bytes(N))
        got[f] = open(f[:-4] + ".got", "r+b"); h = got[f].read(); jobs += [(u, f, k, at[k] + a * W * 2, (b - a) * W * 2) for k in range(N) if not h[k]]
    t = time.time(); n = c = 0
    with mp.Pool(conns) as P:
        for f, k, m in P.imap_unordered(work, jobs, 1):
            got[f].seek(k); got[f].write(b"\1"); n += m; c += 1
            if c % 1000 == 0: [g.flush() for g in got.values()]; print(f"{c} of {len(jobs)} frames, {n / 1e6 / (time.time() - t):.0f} MB/s", flush=True)
    left = 0
    for g in got.values(): g.flush(); g.seek(0); left += g.read().count(0)
    print(f"height {row}: {', '.join(ids)}: {n / 1e9:.1f} GB in {time.time() - t:.0f} s" + (f"; {left} frames MISSING" if left else ""), flush=True); sys.exit(1 if left else 0)
