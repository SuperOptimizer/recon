"""thin.py WORK [--last]: gives back the room that a scroll in work takes for its half level (WORK/half/0, without loss: at the end a third as large again as the volume itself).
Layers of it that the join is through with are packed as they will be published (WORK/vol/1, volcomp q 1), the level after it is made of them (WORK/half/1, without loss), and they are
deleted; not those of a height whose mask nobody has looked at (letgo.py --seen), which may have to be joined again. The bytes are those that finish.py's steps make at the end: each block of a level hangs on eight blocks of the one before and on nothing else. Before anything is deleted the
packed blocks are counted and read back (zpack), and two slices of the new level are compared with their means. --last: the volume is whole, the last layers too; WORK/log/pack1.log then
says what zpack would. WORK/thin.json: how far it is. One at a time; it may be stopped at any point and called again."""
import fcntl, json, math, os, random, re, shutil, subprocess, sys
import numpy as np
R = os.environ.get("RECON_BIN", os.path.dirname(os.path.abspath(__file__)) + "/../../build/recon")
def run(*a): return subprocess.run([R, *map(str, a)], check=True, stdout=subprocess.PIPE, text=True, env=dict(os.environ, RECON_PYR_Q="0")).stdout
def count(d): return sum(f[0].isdigit() for _, _, l in os.walk(d, followlinks=True) for f in l)
def meta(d): return json.load(open(d + "/.zarray"))
def slices(v, z, n, t): run("zraw", "--zarr", v, "--z0", z, "--nz", n, "--out", t); a = np.fromfile(t, np.uint8).reshape(n, *meta(v)["shape"][1:]); os.remove(t); return a
def main():
    W = os.path.abspath(sys.argv[1]); last = "--last" in sys.argv; lock = open(W + "/thin.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX); S = json.load(open(W + "/state.json")); H, V, T = W + "/half", W + "/vol", W + "/thin.tmp"
    D = json.load(open(W + "/thin.json")) if os.path.exists(W + "/thin.json") else dict(layers=0, sq=0., n=0.); a = D["layers"]; nz = S.get("nz", 0); hz = (nz + 1) // 2   # layers: of half/1, 512 slices of the volume each
    if not nz and not last: return   # the first join is not done yet
    if last and (not nz or S["joined"] != nz): raise SystemExit("the volume is not whole yet")
    new = {k: h["first"] for k, h in S["h"].items() if "first" in h and not os.path.exists(f"{W}/keep/{k}.seen")}   # heights whose mask nobody has looked at yet
    if last and new: raise SystemExit(f"nobody has looked at the mask of height {', '.join(new)} yet")
    b = math.ceil(hz / 256) if last else min([S["joined"], *new.values()]) // 512
    if b > a:
        shutil.rmtree(T, True); os.makedirs(T + "/g/0"); m = meta(H + "/0"); m["shape"][0] = min(hz, 256 * b) - 256 * a; json.dump(m, open(T + "/g/0/.zarray", "w")); shutil.copy(H + "/0/.zattrs", T + "/g/0/.zattrs")
        for i in range(2 * a, 2 * b): os.path.isdir(f"{H}/0/{i}") and os.symlink(f"{H}/0/{i}", f"{T}/g/0/{i - 2 * a}")
        run("zpyr", "--group", T + "/g", "--levels", 2); s = run("zpack", "--zarr", T + "/g/0", "--out", T + "/v", "--q", 1); e, n = map(float, re.search(r"rms ([\d.]+) levels over (\d+) voxels", s).groups())
        if count(T + "/v") != count(T + "/g/0") or not e < 5: raise SystemExit(f"layers {a} .. {b - 1}: {count(T + '/v')} blocks of {count(T + '/g/0')}, {e} levels: nothing is deleted")
        for k in random.sample(range(m["shape"][0] // 2), 2):
            x = slices(T + "/g/0", 2 * k, 2, T + "/a").astype(np.uint16).sum(0); y = slices(T + "/g/1", k, 1, T + "/b")[0]; x = (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2] + 4) >> 3
            if not np.array_equal(x, y): raise SystemExit(f"slice {k} of the new level is not the mean of its eight: nothing is deleted")
        for src, dst, f, sh in ((T + "/v", V + "/1", 2 * a, hz), (T + "/g/1", H + "/1", a, (hz + 1) // 2)):
            os.makedirs(dst, exist_ok=True); m = meta(src); m["shape"][0] = sh; json.dump(m, open(dst + "/.zarray", "w")); shutil.copy(src + "/.zattrs", dst + "/.zattrs")
            for d in os.listdir(src):
                if d.isdigit(): shutil.rmtree(f"{dst}/{int(d) + f}", True); os.rename(f"{src}/{d}", f"{dst}/{int(d) + f}")
        D = dict(layers=b, sq=D["sq"] + e * e * n, n=D["n"] + n); json.dump(D, open(W + "/thin.t", "w")); os.replace(W + "/thin.t", W + "/thin.json")
        for i in range(2 * a, 2 * b): shutil.rmtree(f"{H}/0/{i}", True)
        shutil.rmtree(T); print(f"slices {512 * a} .. {min(512 * b, nz) - 1}: the half level is packed ({e:.3f} levels rms) and deleted, the quarter level made")
    if last:
        open(W + "/log/pack1.log", "w").write(f"zpack: {hz} slices -> {V}/1, in parts (thin.py); error over the voxels that are not 0: rms {(D['sq'] / max(D['n'], 1))**.5:.3f} levels over {D['n']:.0f} voxels\n")
if __name__ == "__main__": main()
