"""grid.py URL_DIR SCAN.json WORK --box X0,NX,Y0,NY [--axis C] [--rows N] [--window GB] [--start K] [--upto K] [--keep-raw]: a whole DLS I12 grid scan into one volume, WORK/vol/0.
Height after height, from the first row of the json: fetch.py (the next height comes while this one is worked on), warp.py, recon rings, then a few slices that the height
before has too: overlap.py says where they lie, and the height is reconstructed on the common grid with the shift and the turn that take this away; mask.py; recon zjoin writes
every layer of 128 slices that no later height reaches, and the raw frames go. --weak: slices of each height (as recon writes them) with a spot on the detector, which leaves a ring there 2126 pixels from the axis: the height beside it has them too and is taken.
The volume is turned half round about x (zjoin --turn 1): z runs against the detector's rows and
y down, as in the published I12 volumes. Beside each height the next one is fetched, measured and laid against it (its slices that the next one has too are the first it writes), and the one before masked and written. WORK/state.json holds what was measured: a run that broke goes on. The box: pixels from the axis in recon's frame, multiples of 128."""
import argparse, concurrent.futures as cf, contextlib, fcntl, json, os, re, shutil, subprocess, sys, threading, time, traceback, zlib
import numpy as np, h5py
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import punch; R = os.environ.get("RECON_BIN", H + "/../../build/recon"); T0 = time.time()
ENV = {"OPENBLAS_NUM_THREADS": "1", "MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": "8000000000", "MALLOC_TOP_PAD_": "67108864"}   # numpy's large arrays kept for reuse: 15 processes that take and give them back spend three quarters of their time in the kernel
RAW, SPARE = 96e9, 34e9   # bytes: a height's raw frames; what no fetch takes: the volume and the joins that run beside it write some 30 GB before they give back as much
A0, NS = 272, 1604   # the detector rows used of each height, first and number (a multiple of 4); 256 .. 1900 are fetched
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def run(name, *a, env=None):
    t = time.time(); f = f"{W}/log/{name}.log"
    with open(f, "w") as g: q = subprocess.Popen([str(x) for x in a], stdout=g, stderr=subprocess.STDOUT, env={**os.environ, **ENV, **(env or {})}); _, c, u = os.wait4(q.pid, 0); q.returncode = c
    s = open(f, errors="replace").read()
    if c: raise SystemExit(f"{name}: code {c}\n{s[-1500:]}")
    say(f"{name}: {time.time() - t:.0f} s, {u.ru_utime:.0f} + {u.ru_stime:.0f} core s"); return s
WANT = [-1]   # the height that the card stands still for: nothing else is being written but joins, and its rows may take the disk to where a volume can still begin
def spare(i): return 31e9 if i == WANT[0] else SPARE
def want(i):
    WANT[0] = i
    with open(W + "/leave.t", "w") as f: f.write(str(spare(i) if i >= 0 else SPARE))
    os.replace(W + "/leave.t", W + "/leave")
def fetch(i):   # the raw frames, then what is measured on them alone: beside the height before
    get(i); C = f"{W}/cal/{i}"; os.makedirs(C, exist_ok=True)
    if os.path.exists(C + "/ready"): return
    s = run(f"warp{i}", sys.executable, H + "/warp.py", f"{W}/raw/{i}", C + "/calib.txt", "--angles", 90, *(["--axis", a.axis] if a.axis else [])); [say("  " + l) for l in s.split("\n")[:6]]; run(f"rings{i}", R, "rings", "--scroll", f"{W}/raw/{i}", "--calib", C + "/calib.txt", "--cache", C); open(C + "/ready", "w").close()
CORES = int(subprocess.run([R, "threads"], capture_output=True, text=True).stdout.split()[0]); HALF = {"RECON_THREADS": str(max(1, CORES // 2))}   # for what runs beside a volume: more threads than the quota has cores stop all of them in turns, but a volume keeps only a third of them busy
def aside():   # a thread, and all that it starts, kept to 10 CPUs: with no more threads than the quota has cores in sum the volume was still stopped in 3 of 4 periods, as the others spend the quota early in each, and its card stood still
    c = sorted(os.sched_getaffinity(0)); len(c) > 24 and os.sched_setaffinity(0, c[1::len(c) // 10][:10])
def free(): return shutil.disk_usage(W).free
def room(what, need, busy=lambda: False):   # the disk is never filled: it waits, and says so
    t = 0
    while busy() or free() < need():
        if not busy() and time.time() > t: t = time.time() + 600; say(f"{what} waits for the disk: {free() / 1e9:.0f} GB free, {need() / 1e9:.0f} needed")
        time.sleep(5)
def once(name, b):   # what was measured or drawn for a height is written once, kept to the end, and never over
    f = f"{W}/keep/{name}"
    if os.path.exists(f):
        if open(f, "rb").read() != b: raise SystemExit(f"{f} is there already and says something else: nothing is written over")
        return
    with open(f + ".part", "wb") as g: g.write(b); g.flush(); os.fsync(g.fileno())
    os.link(f + ".part", f); os.remove(f + ".part"); os.chmod(f, 0o444)   # (a link fails where a file stands)
def keep_place(i): once(f"{i}.place.json", json.dumps({k: S["h"][str(i)][k] for k in ("dx", "dy", "turn", "s", "off", "ga", "first", "cut") if k in S["h"][str(i)]}).encode())
def keep_mask(i):   # a slice at a time: the memory of the whole at once took a minute to come
    n = NY // 4 * (NX // 4); c = zlib.compressobj(1); b = []
    with open(f"{W}/h/{i}.mask", "rb") as f:
        for z in range(NS // 4): b.append(c.compress(np.packbits(np.frombuffer(f.read(n), np.uint8) > 0).tobytes()))   # n is a multiple of 8
    once(f"{i}.mask.z", b"".join(b) + c.flush())
def get(i):
    if not os.path.exists(f"{W}/raw/{i}"): room(f"the fetch of height {i}", lambda: spare(i) + 5e9, lambda: sum(d.isdigit() and int(d) < i and written(d) < .35 * NS for d in os.listdir(W + "/raw")) > 1)   # one height ahead, and one more once the volume in work is a third through: it gives its rows back
    for k in range(200):
        t = time.time()
        if subprocess.run([sys.executable, "-I", H + "/fetch.py", a.url, a.json, str(i), f"{W}/raw/{i}", "256:1900", str(a.conns)], stdout=open(f"{W}/log/fetch{i}.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, LEAVE=f"{W}/leave")).returncode == 0: say(f"height {i} here:", open(f"{W}/log/fetch{i}.log").read().strip().split("\n")[-1]); return
        time.sleep(20)
    raise SystemExit(f"height {i} cannot be fetched")
def jack(i):   # mm; the lab jack under both, which moves between the parts of a scan
    for s in S["parts"]:
        if i < s[0]: return s[1]
        i -= s[0]
def stage(i):   # mm; the two stages the sample stands on move in turns
    b = h5py.File(f"{W}/nxs/{i}.nxs", "r")["entry1/before_scan/ss1"]; return jack(i) + sum(float(np.ravel(b[k][()])[0]) for k in ("ss1_y1", "ss1_y3"))
def vol(i, name, z0, nz, h, *more):
    if name == str(i) and (i in S["made"] or os.path.exists(f"{W}/keep/{i}.mask.z")): raise SystemExit(f"height {i} is made already: it is not written over")
    shutil.rmtree(f"{W}/h/{name}", True); os.path.exists(f"{W}/h/{name}.masked") and os.remove(f"{W}/h/{name}.masked"); shutil.rmtree(f"{W}/h/{name}.stage", True); return run(name, R, "vol", "--scroll", f"{W}/raw/{i}", "--calib", f"{W}/cal/{i}/calib.txt", "--cache", f"{W}/cal/{i}", "--out", f"{W}/h/{name}", "--z0", f"{z0 - h['off']:.4f}", "--nz", nz, "--x0", f"{X0 * h.get('s', 1) + h['dx']:.4f}", "--y0", f"{Y0 * h.get('s', 1) + h['dy']:.4f}", "--dx", f"{h.get('s', 1):.7f}", "--nx", NX, "--ny", NY, "--turn", f"{h['turn']:.6f}", "--delta-beta", a.db, "--window", a.window, "--lo", a.lo, "--hi", a.hi, "--codec", "blosc", "--stage", "ram", "--batch", "64", *(["--region", f"{W}/region/{i}.u8"] if name == str(i) and os.path.exists(f"{W}/region/{i}.u8") else []), *more, env=HALF if name.endswith(".try") else {"RECON_GPU_WAIT": "300"})   # the trial of the next height holds some 11 GB of the card for two or three minutes: the volume waits for them, the trial does not (place() has it made later)
def written(i):   # the slices of a height in work that are on the disk
    try: return 16 * len(open(f"{W}/h/{i}/recon_slabs.txt").read().split())
    except FileNotFoundError: return 0
def eat(i, stop):   # the raw rows that the reconstruction is through with are given back: its volume takes their room
    F, r = None, 256
    while not stop.wait(10):
        t = A0 + written(i) - 200   # a window of slices reads a hundred rows more on either side
        if t >= r + 128: F = F or punch.frames(f"{W}/raw/{i}"); open(f"{W}/raw/{i}/eaten", "w").close(); punch.punch(F, r, t); r = t
LOCK = threading.Lock(); EL, LET = cf.ThreadPoolExecutor(1, initializer=aside), []
def save():
    with LOCK: json.dump(S, open(W + "/state.t", "w"), indent=1); os.replace(W + "/state.t", W + "/state.json")
def join(upto, nz, last=False):   # layers that are whole
    e = nz if last else upto // 128 * 128; ok = S.get("good")   # [Z, N], when heights are made again (taken out of made and done): the layers from slice Z to N stand already
    if ok: e, nz = min(e, ok[0]), max(nz, ok[1])
    if e <= S["joined"]: return
    [x.result() for x in LET]   # nothing is deleted under a join
    with open(W + "/list.txt", "w") as g: g.write("".join(f"{W}/h/{i} {S['h'][str(i)]['first']} {W}/h/{i}.mask {taken(i)}\n" for i in L if os.path.exists(f"{W}/h/{i}.masked")))   # .mask alone may be half written
    say(run(f"join{S['joined']}", R, "zjoin", "--list", W + "/list.txt", "--out", W + "/vol/0", "--half", W + "/half/0", "--check", W + "/check.txt", "--nz", nz, "--z0", S["joined"], "--n", e - S["joined"], "--q", a.q, "--turn", 1, *(["--weak", a.weak] if a.weak else [])).strip().split("\n")[-1])   # one at a time: it holds 40 GB
    with LOCK: S["joined"] = e; S["nz"] = nz
    if ok and e == ok[0]: S["joined"] = ok[1]; del S["good"]
    save()
def before(i): return L[L.index(i) - 1]
def taken(i):   # of the whole's slices, those a height gives: the scroll sits tilted a little differently after the lab jack moved (PHerc1455: 1.4 mrad, 4 slices at its edge), so there the two are blended over 64 slices only, in the middle of what both have
    t = L[L.index(i) + 1] if i != L[-1] else None; cut = lambda k: S["h"].get(str(k), {}).get("cut") if k is not None else None; return f"{cut(i) - 32 if cut(i) else 0} {cut(t) + 32 if cut(t) else 10**9}"
# (a trial runs beside a volume: its window of rows is not pinned, two such windows were more than the driver would map)
def place(i):   # where a height lies: against the one before, as soon as that one has written slices of the middle of what both have
    q[i].result(); h = S["h"].get(str(i)) or dict(dx=0., dy=0., turn=0., off=0., s=1.); h["y"] = stage(i)
    if "first" in h: return   # measured already, and it stays: later heights hang on it
    if i > L[0]:   # off: a row v of this height is the slice v + off of the whole, counted down the detector
        b = before(i); p = S["h"][str(b)]; step = (p["y"] - h["y"]) * a.mm; h.update({k: p.get(k, 1.) for k in ("dx", "dy", "turn", "s")}); h["off"] = p["off"] - step; lo = max(p["ga"], round(A0 + h["off"])); hi = min(p["ga"], round(A0 + h["off"])) + NS; m = 128; z = (lo + hi - m) // 2; z += (p["ga"] - z + 64) % 128 - 64   # a whole layer of the height
        if hi - lo < m + 20: raise SystemExit(f"height {i}: only {hi - lo} slices in common with the one before")
        far = jack(i) != jack(b); f = z - p["ga"]   # the slices of the height before
        if far: f = min(max(f, 128), NS // 128 * 128 - 256); z = p["ga"] + f
        def slices():   # of the height before: on the disk already
            while b not in S["made"] and written(b) < f + m + (128 if far else 0): time.sleep(3)
        def cut(*x):   # of the height before, which may break off meanwhile and be made again: then of the new one
            while True:
                slices(); whole = b in S["made"]
                try: return run(f"cutA{i}", R, *x)
                except SystemExit as e:
                    if whole: raise
                    say(f"height {b} is not there to lay height {i} on; once it is made ({str(e).strip()[-120:]})")
                    while b not in S["made"]: time.sleep(3)
        slices()
        if far:   # the lab jack was moved: a shift too large for the fine measurement is looked for first
            vol(i, f"{i}.try", z, m, h); cut("zbin", "--zarr", f"{W}/h/{b}", "--z0", f - 128, "--nz", m + 256, "--out", f"{SHM}/A.f32"); run(f"cutB{i}", R, "zbin", "--zarr", f"{W}/h/{i}.try", "--out", f"{SHM}/B.f32")
            s = run(f"coarse{i}", sys.executable, H + "/coarse.py", f"{SHM}/A.f32", f"{SHM}/B.f32", m // 4 + 64, m // 4, NY // 4, NX // 4); say("  the jack moved: " + s.strip().replace("\n", "; ")); g = lambda e: float(re.search(e + r" (-?[\d.]+)", s)[1])
            if int(re.search(r"(\d+) of", s)[1]) < 8: raise SystemExit(f"height {i}: its place after the jack moved is not found")
            h["dx"] += g("dx"); h["dy"] += g("dy"); h["off"] -= g("dz"); [os.remove(f"{SHM}/{x}.f32") for x in "AB"]
        for t in range(3):
            try: vol(i, f"{i}.try", z, m, h)
            except SystemExit as x:
                if b in S["made"]: raise
                say(f"height {i}: no trial beside the height before ({str(x).strip()[-200:]}); after it")
                while b not in S["made"]: time.sleep(3)
                vol(i, f"{i}.try", z, m, h)
            cut("zraw", "--zarr", f"{W}/h/{b}", "--z0", f, "--nz", m, "--out", f"{SHM}/A.u8"); run(f"cutB{i}", R, "zraw", "--zarr", f"{W}/h/{i}.try", "--out", f"{SHM}/B.u8")
            s = run(f"overlap{i}.{t}", sys.executable, H + "/overlap.py", f"{SHM}/A.u8", f"{SHM}/B.u8", m, NY, NX, X0, Y0); [say("  " + l) for l in s.split("\n")[:4]]; g = lambda e: float(re.search(e + r" (-?[\d.]+)", s)[1]); k = int(re.search(r"(\d+) of", s)[1])
            if k < 60: raise SystemExit(f"height {i}: only {k} patches agree with the height before")
            e = float(re.search(r"scale (\S+)", s)[1])   # each height's calibration has its own magnification, up to 3e-4 from the next one's (PHerc1455): a voxel at the scroll's edge
            h["dx"] += g("dx"); h["dy"] += g("dy"); h["turn"] -= g("turn"); h["off"] += -g("dz"); h["s"] *= 1 + e; moved = max(abs(g("dx")), abs(g("dy")), abs(g("dz")), np.deg2rad(abs(g("turn"))) * 3000, abs(e) * 3000)
            h["patches"] = k; h["left"] = re.search("left over.*", s)[0]
            if moved < 2 and (t or i != L[1]): break   # the first one is measured twice, to see that what was found is taken away; a shift of 0.72 slices measured and taken away left 0.004
        [os.remove(f"{SHM}/{x}.u8") for x in "AB"]; shutil.rmtree(f"{W}/h/{i}.try", True)
    h["ga"] = round(A0 + h["off"] + .5) if i > L[0] else A0; h["first"] = (S["h"][str(L[0])] if i > L[0] else h)["ga"] - h["ga"]
    if i > L[0] and jack(i) != jack(before(i)): h["cut"] = (h["first"] + S["h"][str(before(i))]["first"] + NS) // 2
    with LOCK: S["h"][str(i)] = h
    save(); keep_place(i); say(f"height {i}: y {h['y']:.3f} mm, row 0 is slice {h['off']:.3f}, shift {h['dx']:.3f} {h['dy']:.3f}, turn {h['turn']:.5f}, magnified {h['s'] - 1:.2e}; written from slice {h['first']}")
@contextlib.contextmanager
def card(last):   # one volume at a time, whichever run it is of; WORK/last: the next scroll may be fetched and measured now
    if last: open(W + "/last", "w").close()
    with open("/dev/shm/recon-card", "a") as f: fcntl.flock(f, fcntl.LOCK_EX); yield
def height(i, e):
    room(f"the volume of height {i}", lambda: (RAW if a.keep_raw else 0) + 30e9)
    h = S["h"][str(i)]
    for again in (False, True):   # a volume that breaks off is made once more, of raw frames fetched once more: nobody may be looking, and the queue would go on to the next scroll
        stop = threading.Event(); t = threading.Thread(target=eat, args=(i, stop)); a.keep_raw or t.start()
        try:
            with card(i == L[-1]): s = vol(i, str(i), h["ga"], NS, h, "--bin4", f"{SHM}/{i}.f32")
            break
        except SystemExit as x:
            if again: raise
            say(f"the volume of height {i} broke off and is made once more: {' '.join(str(x).split())[:300]}"); os.replace(f"{W}/log/{i}.log", f"{W}/log/{i}.broken.log")
        finally: stop.set(); a.keep_raw or t.join()
        if os.path.exists(f"{W}/raw/{i}/eaten"): shutil.rmtree(f"{W}/h/{i}", True); shutil.rmtree(f"{W}/raw/{i}"); want(i); get(i); want(-1)
    [say("  " + l) for l in s.split("\n") if "quality" in l and "rings" in l or "clipped" in l]; open(f"{SHM}/{i}.whole", "w").close(); S["made"].append(i); save()
    if not a.keep_raw: shutil.rmtree(f"{W}/raw/{i}")
def end_scrap(m, g):   # what a mask keeps outside the region, if it is there in the height's first or last 4 layers of 4 slices only and hangs together with nothing inside: the case's flange, cut off by the height's end (PHerc0803, height 10), where no layer above says what it is; or if it is no more than 32 pixels (.03 mm2) in any layer (film between the case's flanges at the box's side: PHerc1212, height 12). It goes out of the mask: True
    k = np.memmap(m, np.uint8, "r+", shape=(NS // 4, NY // 4, NX // 4)); G = np.kron(g, np.ones((32, 32), bool)); T = []
    for z in range(NS // 4):
        e = (k[z] > 0) & ~G; j = (k[z] > 0) & G
        if not e.any(): continue
        if e.sum() > 32 and (4 <= z < NS // 4 - 4 or (e[1:] & j[:-1]).any() or (e[:-1] & j[1:]).any() or (e[:, 1:] & j[:, :-1]).any() or (e[:, :-1] & j[:, 1:]).any()): return False
        T.append(z)
    c = sum(int(((k[z] > 0) & ~G).sum()) for z in T); say(f"  slices {4 * T[0]} .. {4 * T[-1] + 3}: {c} pixels of the mask outside the region, scraps, are taken out")
    for z in T: k[z] *= G
    k.flush(); return True
def mask(i):
    m, z = f"{W}/h/{i}.mask", f"{W}/keep/{i}.mask.z"
    if os.path.exists(z):   # drawn already
        with open(m, "wb") as f:
            b = zlib.decompress(open(z, "rb").read()); [f.write(np.unpackbits(np.frombuffer(b[k:k + 2**20], np.uint8)).tobytes()) for k in range(0, len(b), 2**20)]
    else:
        if not os.path.exists(f"{SHM}/{i}.f32"): run(f"zbin{i}", R, "zbin", "--zarr", f"{W}/h/{i}", "--out", f"{SHM}/{i}.f32")   # of a run that broke
        s = run(f"mask{i}", sys.executable, "-I", H + "/mask.py", f"{SHM}/{i}.f32", NS // 4, NY // 4, NX // 4, m, env=HALF); say("  " + s.strip().replace("\n", "\n   "))
        if "DOUBT" in s: raise SystemExit(f"height {i}: the mask is in doubt and is not kept; nothing of the height is deleted: look at h/{i}.mask.png")
        if "THE BOX CUTS" in s and not os.path.exists(f"{W}/keep/{i}.cut_ok"): raise SystemExit(f"height {i}: what the mask keeps reaches the box's side: papyrus is lost there. A larger --box, or keep/{i}.cut_ok where it is no papyrus; nothing of the height is joined or deleted")
        if os.path.exists(f"{W}/region/{i}.u8"):   # what the volume was written of: the mask is drawn from all of the box
            g = np.fromfile(f"{W}/region/{i}.u8", np.uint8).reshape(NY // 128, NX // 128) > 0; k = np.memmap(m, np.uint8, "r", shape=(NS // 4, NY // 4, NX // 4)); u = np.zeros_like(g)
            for z in range(NS // 4): u |= k[z].reshape(NY // 128, 32, NX // 128, 32).any((1, 3))
            if (u & ~g).any() and end_scrap(m, g): u &= g
            if (u & ~g).any(): raise SystemExit(f"height {i}: the mask keeps something in {(u & ~g).sum()} columns of chunks that region/{i}.u8 left out: take that file away and make the height again")
        os.replace(m + ".png", f"{W}/mask{i}.png"); keep_mask(i); [os.path.exists(f"{SHM}/{i}.{e}") and os.remove(f"{SHM}/{i}.{e}") for e in ("whole", "f32")]
    open(f"{W}/h/{i}.masked", "w").close()
def goes_on(i):   # mm2 of what the mask keeps in the slices of a height that the next one would go on from (its first rows), the least of four layers; 0 when the mask is gone, the height being joined long since
    m = f"{W}/h/{i}.mask"; return min(int((np.fromfile(m, np.uint8, NY // 4 * (NX // 4), offset=z * (NY // 4) * (NX // 4)) > 0).sum()) for z in range(4)) * (4 / a.mm)**2 if os.path.exists(m) else 0
def probe(i):   # the middle 512 slices of one height with their mask, to look at before the whole scroll is paid for; what was measured on its frames stays
    fetch(i); m = f"{W}/h/probe"
    with card(True): vol(i, "probe", A0 + (NS - 512) // 2, 512, dict(dx=0., dy=0., turn=0., off=0., s=1.))
    shutil.rmtree(f"{W}/raw/{i}"); run("probezbin", R, "zbin", "--zarr", m, "--out", m + ".f32")
    say("  " + run(f"probe{i}", sys.executable, "-I", H + "/mask.py", m + ".f32", 128, NY // 4, NX // 4, m + ".mask").strip().replace("\n", "\n   ")); os.replace(m + ".mask.png", f"{W}/probe{i}.png"); shutil.rmtree(m); [os.remove(m + e) for e in (".f32", ".mask")]; say(f"probe of height {i}: {(time.time() - T0) / 60:.1f} min")
def after(i, m):   # the mask (beside the join of the height before), and the layers that are whole: beside the next height
    h = S["h"][str(i)]; m.result()
    t = L[L.index(i) + 1] if i != L[-1] else None
    if t is not None: join(10**9 if S.get("good") and t in S["done"] else int(S["h"][str(t)]["first"] - 24 if str(t) in S["h"] else h["first"] + (h["y"] - stage(t)) * a.mm - (24 if jack(t) == jack(i) else 300)), h["first"] + NS)   # the layers that the next height does not reach
    LET.append(EL.submit(lambda: say("  " + run(f"letgo{i}", sys.executable, "-I", H + "/letgo.py", W, env=HALF).strip().replace("\n", "\n   "))))   # what may be deleted is decided there and nowhere else
    S["done"].append(i); save(); say(f"height {i} done, {(time.time() - T0) / 60:.1f} min, free {shutil.disk_usage(W).free / 1e9:.0f} GB")
def main():
    global a, W, S, L, n, X0, NX, Y0, NY, SHM, q; a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument(k) for k in ("url", "json", "work")]; a.add_argument("--box", required=True); a.add_argument("--axis", type=float, default=0); a.add_argument("--weak", default="1388:1444"); a.add_argument("--rows", type=int, default=0); a.add_argument("--start", type=int, default=0); a.add_argument("--skip", type=int, nargs="*", default=[], help="heights not needed: their neighbours have enough in common"); a.add_argument("--probe", type=int, default=-1); a.add_argument("--upto", type=int, default=999); a.add_argument("--conns", type=int, default=64); a.add_argument("--window", default="8"); a.add_argument("--db", default="125"); a.add_argument("--lo", default="-0.15"); a.add_argument("--hi", default="0.45"); a.add_argument("--q", default="2"); a.add_argument("--mm", type=float, default=126.495, help="slices a mm of the height stage, a first guess"); a.add_argument("--keep-raw", action="store_true"); a = a.parse_args()
    W = os.path.abspath(a.work); X0, NX, Y0, NY = map(int, a.box.split(",")); [os.makedirs(f"{W}/{d}", exist_ok=True) for d in ("raw", "cal", "h", "log", "vol", "keep")]; import fetch as F
    SHM = "/dev/shm/" + os.path.basename(W) if os.path.exists("/dev/shm") and shutil.disk_usage("/dev/shm").free > 45e9 else W + "/shm"; os.makedirs(SHM, exist_ok=True); [os.remove(f"{SHM}/{x}") for x in os.listdir(SHM) if not os.path.exists(f"{SHM}/{x.split('.')[0]}.whole")]   # what lives for minutes: two cuts of 9 GB, a binned height of 7
    if NX % 128 or NY % 128: raise SystemExit("--box: sizes that are multiples of 128")
    J = json.loads(F.plain(f"{a.url.rstrip('/')}/{a.json}")); json.dump(J, open(W + "/scan.json", "w"), indent=1); n = min(a.rows or J["shape"][0], a.upto); S = json.load(open(W + "/state.json")) if os.path.exists(W + "/state.json") else dict(box=[X0, NX, Y0, NY], h={}, made=[], done=[], joined=0)
    S["parts"] = [(s["shape"][0], s.get("y_lab_jack") or 0) for s in J.get("subscans", [])] or [(10**9, 0)]; L = [i for i in range(a.start, n) if i not in a.skip]; w = J["shape"][1]; os.makedirs(W + "/nxs", exist_ok=True)
    share = max([np.fromfile(f"{W}/region/{i}.u8", np.uint8).mean() if os.path.exists(f"{W}/region/{i}.u8") else 1 for i in L] or [1]); globals()["SPARE"] = SPARE + max(0, .79 * share * NS * NX * NY - 88e9)   # a wide box writes more than the raw rows give back
    for i in range(n):
        if not os.path.exists(f"{W}/nxs/{i}.nxs"): b = F.plain(f"{a.url.rstrip('/')}/{J['files'][i * w][:-4]}.nxs"); open(f"{W}/nxs/{i}.nxs", "wb").write(b)
    [shutil.rmtree(f"{W}/raw/{i}") for i in range(n) if os.path.exists(f"{W}/raw/{i}") and (i in S["made"] and not a.keep_raw or os.path.exists(f"{W}/raw/{i}/eaten"))]   # half deleted when a run was stopped
    [shutil.rmtree(f"{W}/h/{i}{x}", True) for i in range(n) if i not in S["made"] for x in ("", ".try")]
    for k in S["h"]: S["h"][k]["y"] = stage(int(k)); "first" in S["h"][k] and keep_place(int(k))
    [keep_mask(i) for i in L if os.path.exists(f"{W}/h/{i}.masked") and os.path.exists(f"{W}/h/{i}.mask") and not os.path.exists(f"{W}/keep/{i}.mask.z")]
    say("height, mm:", " ".join(f"{stage(i):.3f}" for i in range(n)))
    if a.probe >= 0: want(-1); return probe(a.probe)   # a fetch waits until it is told how much of the disk to leave
    if S["box"] != [X0, NX, Y0, NY]: raise SystemExit("--box: another one than the run that broke had")
    say(f"{len(L)} heights of {J['shape'][1]} positions"); ex = cf.ThreadPoolExecutor(1, initializer=aside); ea = cf.ThreadPoolExecutor(1, initializer=aside); ep = cf.ThreadPoolExecutor(1, initializer=aside); em = cf.ThreadPoolExecutor(1, initializer=aside); want(-1); T = [i for i in L if i not in S["made"]]; q = {i: ex.submit(fetch, i) for i in T}; p = {i: ep.submit(place, i) for i in T}; e = []
    for i in L:
        if i not in S["made"]:
            want(i)
            while not p[i].done(): cf.wait([p[i]], 2); [x.result() for x in e if x.done()]   # a mask that was refused stops the run now: the fetch may be waiting for the room its join would make
            p[i].result(); want(-1); [x.result() for x in e if x.done()]; height(i, e)
        if i not in S["done"]: e.append(ea.submit(after, i, em.submit(lambda i=i: os.path.exists(f"{W}/h/{i}.masked") or mask(i))))
    [x.result() for x in e + LET]
    if n < J["shape"][0] and goes_on(L[-1]) > 50 and not os.path.exists(f"{W}/keep/{L[-1]}.end_ok"): raise SystemExit(f"height {L[-1]}: its mask still keeps {goes_on(L[-1]) / 100:.1f} cm2 in its last slices, and the scan has {J['shape'][0] - n} more: the scroll goes on there. A larger --upto (what is made stays), or keep/{L[-1]}.end_ok where it is no papyrus")
    nz = S["h"][str(L[-1])]["first"] + NS; join(nz, nz, True); say("  " + run("letgo", sys.executable, "-I", H + "/letgo.py", W, "--whole").strip().replace("\n", "\n   ")); say(f"volume {nz} x {NY} x {NX}, {(time.time() - T0) / 60:.1f} min")
if __name__ == "__main__":
    try: main()
    except BaseException as e: traceback.print_exc() if not isinstance(e, SystemExit) else None; say("stopped:", e); sys.stderr.flush(); os._exit(1)   # not waiting for the threads: the machine is paid by the hour
