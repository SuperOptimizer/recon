"""What a grid scan's heights leave behind, and the only place where they are deleted; grid.py calls it after each join.

  letgo.py WORK [--seen N ..]   (--seen: the pictures of these heights' masks were looked at and are right)
  letgo.py WORK --whole         (every height is joined: the last one, which has no next one, may go as the others do; WORK/keep/whole remembers it)

A height's volume goes when all of this holds:
  - its mask and its place are in WORK/keep, where nothing is written over;
  - somebody has looked at the picture of its mask and of the next height's (--seen): a mask that has to be mended needs both heights' voxels;
  - the next height is joined to it: every slice of it stands in the joined volume;
  - the join read those layers back from the disk (WORK/check.txt): no chunk is further than LIMIT levels (rms) from what it was joined from (whole ones are 3 to 4, one that is lost is 60 and more), and at most FAR voxels of a layer further than 64 (the packing does that to one or two, at single bright specks);
  - 104 slices from the middle of what it has in common with each neighbour, of it and of the neighbour, are in WORK/keep without loss, in every chunk the mask touches.
Before that only blocks wholly outside go: more than RIM blocks (of 1 mm) from every block the mask touches, once the mask is kept and its picture was looked at; a mask
drawn a little too tight can then be mended without the height being made again. WORK/keep and WORK/cal go by hand when the volume is public and was read back. Says what it deleted and, of what it did not, why. """
import fcntl, json, os, shutil, subprocess, sys, zlib
import numpy as np, scipy.ndimage as nd
R = os.environ.get("RECON_BIN", os.path.dirname(os.path.abspath(__file__)) + "/../../build/recon"); LIMIT, FAR, CUT, RIM = 20., 1000, 104, int(os.environ.get("RIM", 3))
def touched(i):   # the blocks of 128 of height i that its mask keeps something of (32 of the mask's)
    b = zlib.decompress(open(f"{W}/keep/{i}.mask.z", "rb").read()); y, x = NY // 4, NX // 4; n = y * x // 8; o = np.zeros(((NS // 4 + 31) // 32, y // 32, x // 32), bool)
    for z in range(NS // 4): o[z // 32] |= np.frombuffer(b, np.uint8, n, z * n).reshape(y // 32, 32, x // 32, 4).any((1, 3))
    return o
def cut(i, name, z):   # CUT slices of height i from slice z of the whole on, as it wrote them
    out = f"{W}/keep/{name}"
    if os.path.exists(out): return
    s = first[i] + NS - z - CUT; m = touched(i).astype(np.uint8); t = f"{W}/keep/tmp"   # the whole counts from a height's other end
    if not 0 <= s <= NS - CUT: raise SystemExit(f"{name}: slices {s} .. are not in height {i}")
    shutil.rmtree(t, True); os.makedirs(t); 
    with open(t + "/m", "wb") as f:   # the mask's own size; only the slices that are cut are written
        for z in range(s // 4, min((s + CUT + 3) // 4 + 1, NS // 4)): f.seek(z * (NY // 4) * (NX // 4)); f.write(np.repeat(np.repeat(m[z // 32], 32, 0), 32, 1).tobytes())
        f.truncate(NS // 4 * (NY // 4) * (NX // 4))
    open(t + "/list", "w").write(f"{W}/h/{i} {-s} {t}/m\n")
    subprocess.run([R, "zjoin", "--list", t + "/list", "--out", t + "/v", "--nz", str(CUT), "--q", "0", "--check", t + "/check"], check=True, stdout=subprocess.DEVNULL)
    if [float(x) for x in open(t + "/check").read().split()] != [0, CUT, 0, 0, 0]: raise SystemExit(f"{name}: not without loss")
    os.replace(t + "/v", out); shutil.rmtree(t)
def trim(k):   # a block that is gone reads as 0: there the join takes the other height alone
    if not os.path.exists(f"{W}/keep/{k}.seen") or not os.path.exists(f"{W}/keep/{k}.mask.z") or os.path.exists(f"{W}/h/{k}.trimmed"): return
    near = nd.binary_dilation(touched(k), np.ones((2 * RIM + 1,) * 3, bool)); n = b = 0
    for z, y, x in np.argwhere(~near):
        p = f"{W}/h/{k}/{z}/{y}/{x}"
        if os.path.exists(p): b += os.stat(p).st_blocks * 512; os.remove(p); n += 1
    open(f"{W}/h/{k}.trimmed", "w").close(); print(f"height {k}: {n} blocks further than {RIM} from its mask are deleted, {b / 1e9:.0f} GB; {near.mean() * 100:.0f} % of its blocks stay")
def why_not(k, t):
    if t is None and not (WHOLE and S["joined"] == S["nz"]): return "it is the last"
    for i in (k, t) if t is not None else (k,):
        for e in ("mask.z", "place.json"):
            if not os.path.exists(f"{W}/keep/{i}.{e}"): return f"keep/{i}.{e} is not there"
        if not os.path.exists(f"{W}/keep/{i}.seen"): return f"nobody has looked at the mask of height {i} yet (--seen {i})"
    end = first[k] + NS
    if S["joined"] < end: return f"joined to slice {S['joined']}, it reaches {end}"
    z = max(first[k], since)
    while z < end:
        c = seen.get(z // 128 * 128)
        if not c: return f"slice {z} was not read back"
        if c[2] > LIMIT or c[3] > FAR: return f"slices {z // 128 * 128} .. are off: worst chunk {c[2]:.1f} levels, {c[3]:.0f} voxels more than 64"
        z = int(c[0])
if __name__ == "__main__":
    W = os.path.abspath(sys.argv[1]); lock = open(W + "/keep/lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)   # one at a time
    S = json.load(open(W + "/state.json")); L = sorted(int(k) for k in S["h"] if "first" in S["h"][k]); first = {k: S["h"][str(k)]["first"] for k in L}; X0, NX, Y0, NY = S["box"]
    NS = 1604; seen = {}; w = W + "/keep/whole"; since = int(open(W + "/since").read()) if os.path.exists(W + "/since") else 0   # slices joined before there was a check
    if "--whole" in sys.argv: open(w, "w").write(str(S["nz"]))
    WHOLE = os.path.exists(w) and int(open(w).read()) == S.get("nz")
    if os.path.exists(W + "/check.txt"):
        for l in open(W + "/check.txt"): v = [float(x) for x in l.split()]; seen[int(v[0])] = v[1:]
    for k in map(int, sys.argv[3:] if sys.argv[2:3] == ["--seen"] else []):
        if not os.path.exists(f"{W}/keep/{k}.mask.z"): raise SystemExit(f"height {k} has no mask yet")
        open(f"{W}/keep/{k}.seen", "w").close()
    for a, k in enumerate(L):
        if not os.path.exists(f"{W}/h/{k}/recon_slabs.txt") or k not in S["made"]: continue
        t = L[a + 1] if a + 1 < len(L) else None; w = why_not(k, t)
        if w: print(f"height {k} stays: {w}"); trim(k); continue
        if t is not None: z = (first[t] + first[k] + NS) // 2 - CUT // 2; cut(k, f"{k}-{t}.of{k}", z); cut(t, f"{k}-{t}.of{t}", z)
        shutil.rmtree(f"{W}/h/{k}"); [os.path.exists(f"{W}/h/{k}{e}") and os.remove(f"{W}/h/{k}{e}") for e in (".mask", ".masked", ".trimmed")]; print(f"height {k} is deleted: joined, read back" + (f", and slices {z} .. {z + CUT - 1} of the whole kept of it and of height {t}" if t is not None else ""))
