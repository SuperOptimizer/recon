"""grid.py URL_DIR SCAN.json WORK --box X0,NX,Y0,NY [--axis C] [--rows N] [--window GB] [--start K] [--upto K] [--keep-raw]: a whole DLS I12 grid scan into one volume, WORK/vol/0.
Height after height, from the first row of the json: fetch.py (the next height comes while this one is worked on), warp.py, recon rings, then a few slices that the height
before has too: overlap.py says where they lie, and the height is reconstructed on the common grid with the shift and the turn that take this away; mask.py; recon zjoin writes
every layer of 128 slices that no later height reaches, and the raw frames go. The volume is turned half round about x (zjoin --turn 1): z runs against the detector's rows and
y down, as in the published I12 volumes. WORK/state.json holds what was measured: a run that broke goes on. The box: pixels from the axis in recon's frame, multiples of 128."""
import argparse, concurrent.futures as cf, json, os, re, shutil, subprocess, sys, time
import numpy as np, h5py
H = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get("RECON_BIN", H + "/../../build/recon"); T0 = time.time()
A0, NS = 272, 1604   # the detector rows used of each height, first and number (a multiple of 4); 256 .. 1900 are fetched
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def run(name, *a, env=None):
    t = time.time(); f = f"{W}/log/{name}.log"
    with open(f, "w") as g: c = subprocess.run([str(x) for x in a], stdout=g, stderr=subprocess.STDOUT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", **(env or {})}).returncode
    s = open(f, errors="replace").read()
    if c: raise SystemExit(f"{name}: code {c}\n{s[-1500:]}")
    say(f"{name}: {time.time() - t:.0f} s"); return s
def fetch(i):
    if i >= n or i in S["done"]: return
    while shutil.disk_usage(W).free < 125e9 and not os.path.exists(f"{W}/raw/{i}"): time.sleep(5)
    for k in range(200):
        t = time.time()
        if subprocess.run([sys.executable, "-I", H + "/fetch.py", a.url, a.json, str(i), f"{W}/raw/{i}", "256:1900", str(a.conns)], stdout=open(f"{W}/log/fetch{i}.log", "a"), stderr=subprocess.STDOUT).returncode == 0: say(f"height {i} here:", open(f"{W}/log/fetch{i}.log").read().strip().split("\n")[-1]); return
        time.sleep(20)
    raise SystemExit(f"height {i} cannot be fetched")
def stage(i):   # mm; the two stages the sample stands on move in turns
    b = h5py.File(f"{W}/nxs/{i}.nxs", "r")["entry1/before_scan/ss1"]; return sum(float(np.ravel(b[k][()])[0]) for k in ("ss1_y1", "ss1_y3"))
def vol(i, name, z0, nz, h, q): shutil.rmtree(f"{W}/h/{name}", True); shutil.rmtree(f"{W}/h/{name}.stage", True); return run(name, R, "vol", "--scroll", f"{W}/raw/{i}", "--calib", f"{W}/cal/{i}/calib.txt", "--cache", f"{W}/cal/{i}", "--out", f"{W}/h/{name}", "--z0", f"{z0 - h['off']:.4f}", "--nz", nz, "--x0", f"{X0 + h['dx']:.4f}", "--y0", f"{Y0 + h['dy']:.4f}", "--nx", NX, "--ny", NY, "--turn", f"{h['turn']:.6f}", "--delta-beta", a.db, "--window", a.window, "--lo", a.lo, "--hi", a.hi, "--q", q)
def save(): json.dump(S, open(W + "/state.t", "w"), indent=1); os.replace(W + "/state.t", W + "/state.json")
def join(upto, nz, last=False):   # layers that are whole
    e = nz if last else upto // 128 * 128
    if e <= S["joined"]: return
    with open(W + "/list.txt", "w") as g: g.write("".join(f"{W}/h/{i} {S['h'][str(i)]['first']} {W}/h/{i}.mask\n" for i in range(a.start, n) if os.path.exists(f"{W}/h/{i}.mask")))
    say(run(f"join{S['joined']}", R, "zjoin", "--list", W + "/list.txt", "--out", W + "/vol/0", "--nz", nz, "--z0", S["joined"], "--n", e - S["joined"], "--q", a.q, "--turn", 1).strip().split("\n")[-1]); S["joined"] = e; S["nz"] = nz; save()
def height(i):
    h = dict(dx=0., dy=0., turn=0., off=0.); D = f"{W}/raw/{i}"; C = f"{W}/cal/{i}"; os.makedirs(C, exist_ok=True)
    s = run(f"warp{i}", sys.executable, H + "/warp.py", D, C + "/calib.txt", "--angles", 90, *(["--axis", a.axis] if a.axis else [])); [say("  " + l) for l in s.split("\n")[:6]]; run(f"rings{i}", R, "rings", "--scroll", D, "--calib", C + "/calib.txt", "--cache", C); h["y"] = stage(i)
    if i > a.start:   # slices of the middle of what both have; off: a row v of this height is the slice v + off of the whole, counted down the detector
        p = S["h"][str(i - 1)]; step = (p["y"] - h["y"]) * a.mm; h.update({k: p[k] for k in ("dx", "dy", "turn")}); h["off"] = p["off"] - step; lo = max(p["ga"], round(A0 + h["off"])); hi = min(p["ga"], round(A0 + h["off"])) + NS; m = 144; z = (lo + hi - m) // 2
        if hi - lo < m + 20: raise SystemExit(f"height {i}: only {hi - lo} slices in common with the one before")
        for t in range(2):
            vol(i, f"{i}.try", z, m, h, 0); run(f"cutA{i}", R, "zraw", "--zarr", f"{W}/h/{i - 1}", "--z0", z - p["ga"], "--nz", m, "--out", f"{W}/h/A.u8"); run(f"cutB{i}", R, "zraw", "--zarr", f"{W}/h/{i}.try", "--out", f"{W}/h/B.u8")
            s = run(f"overlap{i}.{t}", sys.executable, H + "/overlap.py", f"{W}/h/A.u8", f"{W}/h/B.u8", m, NY, NX, X0, Y0); [say("  " + l) for l in s.split("\n")[:4]]; g = lambda e: float(re.search(e + r" (-?[\d.]+)", s)[1]); k = int(re.match(r"(\d+) of", s)[1])
            if k < 60: raise SystemExit(f"height {i}: only {k} patches agree with the height before")
            h["dx"] += g("dx"); h["dy"] += g("dy"); h["turn"] -= g("turn"); h["off"] += -g("dz"); moved = max(abs(g("dx")), abs(g("dy")), abs(g("dz")), np.deg2rad(abs(g("turn"))) * 3000)
            h["patches"] = k; h["left"] = re.search("left over.*", s)[0]
            if moved < .15: break
        [os.remove(f"{W}/h/{x}.u8") for x in "AB"]; shutil.rmtree(f"{W}/h/{i}.try", True)
    h["ga"] = round(A0 + h["off"] + .5) if i > a.start else A0; S["h"][str(i)] = h; g0 = S["h"][str(a.start)]["ga"] + NS - 1; h["first"] = g0 - (h["ga"] + NS - 1); save(); say(f"height {i}: y {h['y']:.3f} mm, row 0 is slice {h['off']:.3f}, shift {h['dx']:.3f} {h['dy']:.3f}, turn {h['turn']:.5f}; written from slice {h['first']}")
    s = vol(i, str(i), h["ga"], NS, h, 0); [say("  " + l) for l in s.split("\n") if "quality" in l and "rings" in l or "clipped" in l]; run(f"zbin{i}", R, "zbin", "--zarr", f"{W}/h/{i}", "--out", f"{W}/h/{i}.f32")
    say("  " + run(f"mask{i}", sys.executable, "-I", H + "/mask.py", f"{W}/h/{i}.f32", NS // 4, NY // 4, NX // 4, f"{W}/h/{i}.mask").strip().replace("\n", "\n   ")); os.remove(f"{W}/h/{i}.f32"); os.replace(f"{W}/h/{i}.mask.png", f"{W}/mask{i}.png")
def main():
    global a, W, S, n, X0, NX, Y0, NY; a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument(k) for k in ("url", "json", "work")]; a.add_argument("--box", required=True); a.add_argument("--axis", type=float, default=0); a.add_argument("--rows", type=int, default=0); a.add_argument("--start", type=int, default=0); a.add_argument("--upto", type=int, default=999); a.add_argument("--conns", type=int, default=64); a.add_argument("--window", default="8"); a.add_argument("--db", default="125"); a.add_argument("--lo", default="-0.15"); a.add_argument("--hi", default="0.45"); a.add_argument("--q", default="2"); a.add_argument("--mm", type=float, default=126.495, help="slices a mm of the height stage, a first guess"); a.add_argument("--keep-raw", action="store_true"); a = a.parse_args()
    W = os.path.abspath(a.work); X0, NX, Y0, NY = map(int, a.box.split(",")); [os.makedirs(f"{W}/{d}", exist_ok=True) for d in ("raw", "cal", "h", "log", "vol")]; sys.path.insert(0, H); import fetch as F
    if NX % 128 or NY % 128: raise SystemExit("--box: sizes that are multiples of 128")
    J = json.loads(F.plain(f"{a.url.rstrip('/')}/{a.json}")); json.dump(J, open(W + "/scan.json", "w"), indent=1); n = min(a.rows or J["shape"][0], a.upto); S = json.load(open(W + "/state.json")) if os.path.exists(W + "/state.json") else dict(box=[X0, NX, Y0, NY], h={}, done=[], joined=0)
    w = J["shape"][1]; os.makedirs(W + "/nxs", exist_ok=True)
    for i in range(n):
        if not os.path.exists(f"{W}/nxs/{i}.nxs"): b = F.plain(f"{a.url.rstrip('/')}/{J['files'][i * w][:-4]}.nxs"); open(f"{W}/nxs/{i}.nxs", "wb").write(b)
    say("height stage, mm:", " ".join(f"{stage(i):.3f}" for i in range(n)))
    if S["box"] != [X0, NX, Y0, NY]: raise SystemExit("--box: another one than the run that broke had")
    say(f"{n} heights of {J['shape'][1]} positions"); ex = cf.ThreadPoolExecutor(1); todo = [i for i in range(a.start, n) if i not in S["done"]]; q = {i: ex.submit(fetch, i) for i in todo}
    for i in todo:
        q[i].result(); height(i); S["done"].append(i); save()
        h = S["h"][str(i)]
        if i + 1 < n: join(int(h["first"] + (h["y"] - stage(i + 1)) * a.mm - 24), h["first"] + NS)   # the layers that the next height does not reach
        for k in range(a.start, i):   # heights that no layer to come reaches
            if os.path.exists(f"{W}/h/{k}") and S["h"][str(k)]["first"] + NS <= S["joined"]: shutil.rmtree(f"{W}/h/{k}"); os.remove(f"{W}/h/{k}.mask")
        if not a.keep_raw: shutil.rmtree(f"{W}/raw/{i}")
        say(f"height {i} done, {(time.time() - T0) / 60:.1f} min, free {shutil.disk_usage(W).free / 1e9:.0f} GB")
    nz = S["h"][str(n - 1)]["first"] + NS; join(nz, nz, True); say(f"volume {nz} x {NY} x {NX}, {(time.time() - T0) / 60:.1f} min")
if __name__ == "__main__": main()
