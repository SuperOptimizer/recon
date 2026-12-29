"""grid.py URL_DIR SCAN.json WORK --box X0,NX,Y0,NY [--axis C] [--rows N] [--window GB] [--start K] [--upto K] [--keep-raw]: a whole DLS I12 grid scan into one volume, WORK/vol/0.
Height after height, from the first row of the json: fetch.py (the next height comes while this one is worked on), warp.py, recon rings, then a few slices that the height
before has too: overlap.py says where they lie, and the height is reconstructed on the common grid with the shift and the turn that take this away; mask.py; recon zjoin writes
every layer of 128 slices that no later height reaches, and the raw frames go. --weak: slices of each height (as recon writes them) with a spot on the detector, which leaves a ring there 2126 pixels from the axis: the height beside it has them too and is taken.
The volume is turned half round about x (zjoin --turn 1): z runs against the detector's rows and
y down, as in the published I12 volumes. Beside each height the next one is fetched and measured, and the one before masked and written. WORK/state.json holds what was measured: a run that broke goes on. The box: pixels from the axis in recon's frame, multiples of 128."""
import argparse, concurrent.futures as cf, json, os, re, shutil, subprocess, sys, threading, time, traceback
import numpy as np, h5py
H = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get("RECON_BIN", H + "/../../build/recon"); T0 = time.time()
ENV = {"OPENBLAS_NUM_THREADS": "1", "MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": "8000000000", "MALLOC_TOP_PAD_": "67108864"}   # numpy's large arrays kept for reuse: 15 processes that take and give them back spend three quarters of their time in the kernel
A0, NS = 272, 1604   # the detector rows used of each height, first and number (a multiple of 4); 256 .. 1900 are fetched
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def run(name, *a, env=None):
    t = time.time(); f = f"{W}/log/{name}.log"
    with open(f, "w") as g: q = subprocess.Popen([str(x) for x in a], stdout=g, stderr=subprocess.STDOUT, env={**os.environ, **ENV, **(env or {})}); _, c, u = os.wait4(q.pid, 0); q.returncode = c
    s = open(f, errors="replace").read()
    if c: raise SystemExit(f"{name}: code {c}\n{s[-1500:]}")
    say(f"{name}: {time.time() - t:.0f} s, {u.ru_utime:.0f} + {u.ru_stime:.0f} core s"); return s
def fetch(i):   # the raw frames, then what is measured on them alone: beside the height before
    get(i); C = f"{W}/cal/{i}"; os.makedirs(C, exist_ok=True)
    if os.path.exists(C + "/ready"): return
    s = run(f"warp{i}", sys.executable, H + "/warp.py", f"{W}/raw/{i}", C + "/calib.txt", "--angles", 90, *(["--axis", a.axis] if a.axis else [])); [say("  " + l) for l in s.split("\n")[:6]]; run(f"rings{i}", R, "rings", "--scroll", f"{W}/raw/{i}", "--calib", C + "/calib.txt", "--cache", C); open(C + "/ready", "w").close()
def get(i):
    while not os.path.exists(f"{W}/raw/{i}") and (len(os.listdir(W + "/raw")) > 1 or shutil.disk_usage(W).free < 125e9): time.sleep(5)   # one height ahead
    for k in range(200):
        t = time.time()
        if subprocess.run([sys.executable, "-I", H + "/fetch.py", a.url, a.json, str(i), f"{W}/raw/{i}", "256:1900", str(a.conns)], stdout=open(f"{W}/log/fetch{i}.log", "a"), stderr=subprocess.STDOUT).returncode == 0: say(f"height {i} here:", open(f"{W}/log/fetch{i}.log").read().strip().split("\n")[-1]); return
        time.sleep(20)
    raise SystemExit(f"height {i} cannot be fetched")
def stage(i):   # mm; the two stages the sample stands on move in turns
    b = h5py.File(f"{W}/nxs/{i}.nxs", "r")["entry1/before_scan/ss1"]; return sum(float(np.ravel(b[k][()])[0]) for k in ("ss1_y1", "ss1_y3"))
def vol(i, name, z0, nz, h): shutil.rmtree(f"{W}/h/{name}", True); os.path.exists(f"{W}/h/{name}.masked") and os.remove(f"{W}/h/{name}.masked"); shutil.rmtree(f"{W}/h/{name}.stage", True); return run(name, R, "vol", "--scroll", f"{W}/raw/{i}", "--calib", f"{W}/cal/{i}/calib.txt", "--cache", f"{W}/cal/{i}", "--out", f"{W}/h/{name}", "--z0", f"{z0 - h['off']:.4f}", "--nz", nz, "--x0", f"{X0 + h['dx']:.4f}", "--y0", f"{Y0 + h['dy']:.4f}", "--nx", NX, "--ny", NY, "--turn", f"{h['turn']:.6f}", "--delta-beta", a.db, "--window", a.window, "--lo", a.lo, "--hi", a.hi, "--codec", "blosc")
LOCK = threading.Lock()
def save():
    with LOCK: json.dump(S, open(W + "/state.t", "w"), indent=1); os.replace(W + "/state.t", W + "/state.json")
def join(upto, nz, last=False):   # layers that are whole
    e = nz if last else upto // 128 * 128; ok = S.get("good")   # [Z, N], when heights are made again (taken out of made and done): the layers from slice Z to N stand already
    if ok: e, nz = min(e, ok[0]), max(nz, ok[1])
    if e <= S["joined"]: return
    with open(W + "/list.txt", "w") as g: g.write("".join(f"{W}/h/{i} {S['h'][str(i)]['first']} {W}/h/{i}.mask\n" for i in range(a.start, n) if os.path.exists(f"{W}/h/{i}.mask")))
    say(run(f"join{S['joined']}", R, "zjoin", "--list", W + "/list.txt", "--out", W + "/vol/0", "--half", W + "/half/0", "--nz", nz, "--z0", S["joined"], "--n", e - S["joined"], "--q", a.q, "--turn", 1, *(["--weak", a.weak] if a.weak else [])).strip().split("\n")[-1]); S["joined"] = e; S["nz"] = nz
    if ok and e == ok[0]: S["joined"] = ok[1]; del S["good"]
    save()
def height(i, e):
    while shutil.disk_usage(W).free < 1.1 * .8 * NS * NY * NX and any(not x.done() for x in e): time.sleep(5)   # room for this height: the joins make it
    h = S["h"].get(str(i)) or dict(dx=0., dy=0., turn=0., off=0.); h["y"] = stage(i); known = "first" in h   # its place, if measured, stays: later heights hang on it
    if i > a.start and not known:   # slices of the middle of what both have; off: a row v of this height is the slice v + off of the whole, counted down the detector
        p = S["h"][str(i - 1)]; step = (p["y"] - h["y"]) * a.mm; h.update({k: p[k] for k in ("dx", "dy", "turn")}); h["off"] = p["off"] - step; lo = max(p["ga"], round(A0 + h["off"])); hi = min(p["ga"], round(A0 + h["off"])) + NS; m = 128; z = (lo + hi - m) // 2; z += (p["ga"] - z + 64) % 128 - 64   # a whole layer of the height before
        if hi - lo < m + 20: raise SystemExit(f"height {i}: only {hi - lo} slices in common with the one before")
        for t in range(3):
            vol(i, f"{i}.try", z, m, h); run(f"cutA{i}", R, "zraw", "--zarr", f"{W}/h/{i - 1}", "--z0", z - p["ga"], "--nz", m, "--out", f"{W}/h/A.u8"); run(f"cutB{i}", R, "zraw", "--zarr", f"{W}/h/{i}.try", "--out", f"{W}/h/B.u8")
            s = run(f"overlap{i}.{t}", sys.executable, H + "/overlap.py", f"{W}/h/A.u8", f"{W}/h/B.u8", m, NY, NX, X0, Y0); [say("  " + l) for l in s.split("\n")[:4]]; g = lambda e: float(re.search(e + r" (-?[\d.]+)", s)[1]); k = int(re.match(r"(\d+) of", s)[1])
            if k < 60: raise SystemExit(f"height {i}: only {k} patches agree with the height before")
            h["dx"] += g("dx"); h["dy"] += g("dy"); h["turn"] -= g("turn"); h["off"] += -g("dz"); moved = max(abs(g("dx")), abs(g("dy")), abs(g("dz")), np.deg2rad(abs(g("turn"))) * 3000)
            h["patches"] = k; h["left"] = re.search("left over.*", s)[0]
            if moved < 2: break   # a shift of 0.72 slices measured and taken away left 0.004
        [os.remove(f"{W}/h/{x}.u8") for x in "AB"]; shutil.rmtree(f"{W}/h/{i}.try", True)
    if not known: h["ga"] = round(A0 + h["off"] + .5) if i > a.start else A0; S["h"][str(i)] = h; g0 = S["h"][str(a.start)]["ga"] + NS - 1; h["first"] = g0 - (h["ga"] + NS - 1); save()
    say(f"height {i}: y {h['y']:.3f} mm, row 0 is slice {h['off']:.3f}, shift {h['dx']:.3f} {h['dy']:.3f}, turn {h['turn']:.5f}; written from slice {h['first']}")
    s = vol(i, str(i), h["ga"], NS, h); [say("  " + l) for l in s.split("\n") if "quality" in l and "rings" in l or "clipped" in l]; S["made"].append(i); save()
    if not a.keep_raw: shutil.rmtree(f"{W}/raw/{i}")
def mask(i):
    run(f"zbin{i}", R, "zbin", "--zarr", f"{W}/h/{i}", "--out", f"{W}/h/{i}.f32")
    s = run(f"mask{i}", sys.executable, "-I", H + "/mask.py", f"{W}/h/{i}.f32", NS // 4, NY // 4, NX // 4, f"{W}/h/{i}.mask"); say("  " + s.strip().replace("\n", "\n   "))
    if "DOUBT" in s: raise SystemExit(f"height {i}: the mask is in doubt; nothing of the height is deleted: look at h/{i}.mask.png")
    os.remove(f"{W}/h/{i}.f32"); os.replace(f"{W}/h/{i}.mask.png", f"{W}/mask{i}.png")
    k = np.fromfile(f"{W}/h/{i}.mask", np.uint8).reshape(NS // 4, NY // 4, NX // 4); k = np.pad(k, ((0, -len(k) % 32), (0, 0), (0, 0))); k = k.reshape(len(k) // 32, 32, NY // 128, 32, NX // 128, 32).any((1, 3, 5))
    for z, y, x in np.argwhere(~k):   # chunks outside the scroll: half the disk
        try: os.remove(f"{W}/h/{i}/{z}/{y}/{x}")
        except FileNotFoundError: pass
    open(f"{W}/h/{i}.masked", "w").close()
def probe(i):   # the middle 512 slices of one height with their mask, to look at before the whole scroll is paid for; what was measured on its frames stays
    fetch(i); m = f"{W}/h/probe"; vol(i, "probe", A0 + (NS - 512) // 2, 512, dict(dx=0., dy=0., turn=0., off=0.)); shutil.rmtree(f"{W}/raw/{i}"); run("probezbin", R, "zbin", "--zarr", m, "--out", m + ".f32")
    say("  " + run(f"probe{i}", sys.executable, "-I", H + "/mask.py", m + ".f32", 128, NY // 4, NX // 4, m + ".mask").strip().replace("\n", "\n   ")); os.replace(m + ".mask.png", f"{W}/probe{i}.png"); shutil.rmtree(m); [os.remove(m + e) for e in (".f32", ".mask")]; say(f"probe of height {i}: {(time.time() - T0) / 60:.1f} min")
def after(i):   # the mask, and the layers that are whole: beside the next height
    h = S["h"][str(i)]
    if not os.path.exists(f"{W}/h/{i}.masked"): mask(i)
    if i + 1 < n: join(10**9 if S.get("good") and i + 1 in S["done"] else int(h["first"] + (h["y"] - stage(i + 1)) * a.mm - 24), h["first"] + NS)   # the layers that the next height does not reach
    for k in range(a.start, i):   # heights that no layer to come reaches
        if os.path.exists(f"{W}/h/{k}") and S["h"][str(k)]["first"] + NS <= S["joined"]: shutil.rmtree(f"{W}/h/{k}"); [os.remove(f"{W}/h/{k}.{e}") for e in ("mask", "masked")]
    S["done"].append(i); save(); say(f"height {i} done, {(time.time() - T0) / 60:.1f} min, free {shutil.disk_usage(W).free / 1e9:.0f} GB")
def main():
    global a, W, S, n, X0, NX, Y0, NY; a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument(k) for k in ("url", "json", "work")]; a.add_argument("--box", required=True); a.add_argument("--axis", type=float, default=0); a.add_argument("--weak", default="1388:1444"); a.add_argument("--rows", type=int, default=0); a.add_argument("--start", type=int, default=0); a.add_argument("--probe", type=int, default=-1); a.add_argument("--upto", type=int, default=999); a.add_argument("--conns", type=int, default=64); a.add_argument("--window", default="8"); a.add_argument("--db", default="125"); a.add_argument("--lo", default="-0.15"); a.add_argument("--hi", default="0.45"); a.add_argument("--q", default="2"); a.add_argument("--mm", type=float, default=126.495, help="slices a mm of the height stage, a first guess"); a.add_argument("--keep-raw", action="store_true"); a = a.parse_args()
    W = os.path.abspath(a.work); X0, NX, Y0, NY = map(int, a.box.split(",")); [os.makedirs(f"{W}/{d}", exist_ok=True) for d in ("raw", "cal", "h", "log", "vol")]; sys.path.insert(0, H); import fetch as F
    if NX % 128 or NY % 128: raise SystemExit("--box: sizes that are multiples of 128")
    J = json.loads(F.plain(f"{a.url.rstrip('/')}/{a.json}")); json.dump(J, open(W + "/scan.json", "w"), indent=1); n = min(a.rows or J["shape"][0], a.upto); S = json.load(open(W + "/state.json")) if os.path.exists(W + "/state.json") else dict(box=[X0, NX, Y0, NY], h={}, made=[], done=[], joined=0)
    w = J["shape"][1]; os.makedirs(W + "/nxs", exist_ok=True)
    for i in range(n):
        if not os.path.exists(f"{W}/nxs/{i}.nxs"): b = F.plain(f"{a.url.rstrip('/')}/{J['files'][i * w][:-4]}.nxs"); open(f"{W}/nxs/{i}.nxs", "wb").write(b)
    [shutil.rmtree(f"{W}/raw/{i}") for i in S["made"] if not a.keep_raw and os.path.exists(f"{W}/raw/{i}")]   # half deleted when a run was stopped: it would hold up the fetching
    say("height stage, mm:", " ".join(f"{stage(i):.3f}" for i in range(n)))
    if a.probe >= 0: return probe(a.probe)
    if S["box"] != [X0, NX, Y0, NY]: raise SystemExit("--box: another one than the run that broke had")
    say(f"{n} heights of {J['shape'][1]} positions"); ex = cf.ThreadPoolExecutor(1); ea = cf.ThreadPoolExecutor(1); q = {i: ex.submit(fetch, i) for i in range(a.start, n) if i not in S["made"]}; e = []
    for i in range(a.start, n):
        if i not in S["made"]: q[i].result(); [x.result() for x in e if x.done()]; height(i, e)
        if i not in S["done"]: e.append(ea.submit(after, i))
    [x.result() for x in e]
    nz = S["h"][str(n - 1)]["first"] + NS; join(nz, nz, True); say(f"volume {nz} x {NY} x {NX}, {(time.time() - T0) / 60:.1f} min")
if __name__ == "__main__":
    try: main()
    except BaseException as e: traceback.print_exc() if not isinstance(e, SystemExit) else None; say("stopped:", e); sys.stderr.flush(); os._exit(1)   # not waiting for the threads: the machine is paid by the hour
