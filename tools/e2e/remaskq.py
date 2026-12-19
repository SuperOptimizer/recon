#!/usr/bin/env python3
"""remaskq.py DIR: mask (A) for several scans at once, one maska.py process per z chunk (MASKA_Z=cz, 1 worker), as many at a time as
the RAM, the disks and DIR/maxp allow, so the work grows as other jobs (FBPs) free the host and shrinks before they need it back.
DIR/jobs: lines "TAG SRC.zarr DST.zarr" in priority order (re-read every pass: append a scan while it runs). DIR/<TAG>.done: the
chunks finished (maska exit 0); DIR/<TAG>.log: their maska lines; DIR/<TAG>.DONE when every chunk of SRC is done. Knobs, files in
DIR re-read every pass: maxp (processes, default 8), reserve_gb (MemAvailable left after a new chunk's peak, default 60),
minfree (lines "PATH GB": no new chunk while PATH has less free), fbp_peak_gb (55: a running FBP's
peak, less its RSS, counts as used for its first fbp_ramp_s, 300 s), max_psi (15: no new chunk while
/proc/pressure/memory some avg10 is above it; 12-19, two FBPs + 8 chunks: pressure 37 %, a chunk 829 s, at 3 chunks 213 s), pause (exists: start nothing). A chunk's peak is ~1.2 x 128 x NY
x NX bytes (maska.py; a running chunk's peak less its RSS counts as used); under DIR/stop_gb (default 10) GB available the youngest chunk is stopped (SIGSTOP to its process group: maska
forks a pool worker; 12-19 the parent alone was stopped, the worker ran on), resumed above 2x that."""
import os, sys, json, time, subprocess, signal
D = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("RECON_PY", sys.executable); T = os.environ.get("MASKT", "112"); NICE = os.environ.get("MASKA_NICE", "15")
def knob(name, default, cast=float):
    try: return cast(open(os.path.join(D, name)).read().split()[0])
    except (OSError, IndexError, ValueError): return default
def avail():
    return next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 1e9
def freegb(p):
    s = os.statvfs(p); return s.f_bavail * s.f_frsize / 1e9
def rss(pid):
    try: return next(int(l.split()[1]) for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS")) / 1e6
    except (OSError, StopIteration): return 0.0
def fbps():   # the PIDs of running FBPs (recon ... vol --scroll): an FBP slab grows to ~50 GB over its first minutes
    out = []
    for q in os.listdir("/proc"):
        if not q.isdigit(): continue
        try: c = open(f"/proc/{q}/cmdline", "rb").read().split(b"\0")
        except OSError: continue
        if len(c) > 2 and c[1] == b"vol" and c[2] == b"--scroll": out.append(int(q))
    return out
def age(pid):   # seconds since the process started
    try: st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    except OSError: return 1e9
    return float(open("/proc/uptime").read().split()[0]) - int(st[19]) / os.sysconf("SC_CLK_TCK")
def psi():   # memory pressure: the share of the last 10 s some task stalled on memory (reclaim, swap-in)
    try: return float(open("/proc/pressure/memory").readline().split()[1].split("=")[1])
    except (OSError, IndexError, ValueError): return 0.0
def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)
info = {}   # TAG -> (src, dst, chunks, peak GB)
def jobs():
    out = []
    try: lines = open(os.path.join(D, "jobs")).read().split("\n")
    except OSError: return out
    for l in lines:
        w = l.split("#")[0].split()
        if len(w) != 3: continue
        tag, src, dst = w
        if tag not in info:
            za = json.load(open(os.path.join(src, ".zarray"))); NZ, NY, NX = za["shape"]
            zs = sorted(int(d) for d in os.listdir(src) if d.isdigit() and os.path.isdir(os.path.join(src, d)))
            info[tag] = (src, dst, zs, 1.2 * 128 * NY * NX / 1e9)
            log(f"{tag}: {len(zs)} z chunks, ~{info[tag][3]:.1f} GB each")
        out.append(tag)
    return out
def done(tag):
    try: return {int(x) for x in open(os.path.join(D, tag + ".done")).read().split()}
    except OSError: return set()
run = {}   # pid -> (tag, cz, Popen, logfile, t0)
stopped = []
while True:
    for pid, (tag, cz, p, lf, t0) in list(run.items()):
        rc = p.poll()
        if rc is None: continue
        lf.close(); del run[pid]
        if pid in stopped: stopped.remove(pid)
        if rc == 0:
            open(os.path.join(D, tag + ".done"), "a").write(f"{cz}\n"); log(f"{tag} chunk {cz} done in {time.time() - t0:.0f} s")
        else: log(f"{tag} chunk {cz} FAILED rc {rc} (again later)")
    tags = jobs()
    for tag in tags:   # a scan whose chunks are all done
        src, dst, zs, pk = info[tag]
        if not os.path.exists(os.path.join(D, tag + ".DONE")) and set(zs) <= done(tag) and not any(r[0] == tag for r in run.values()):
            open(os.path.join(D, tag + ".DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n")); log(f"{tag}: DONE")
    av = avail(); stop = knob("stop_gb", 10)
    owed = sum(max(0.0, info[r[0]][3] - rss(pid)) for pid, r in run.items())   # the running chunks' RAM still to come, up to their peaks
    owed += sum(max(0.0, knob("fbp_peak_gb", 55) - rss(q)) for q in fbps() if age(q) < knob("fbp_ramp_s", 300))   # and young FBPs' (they grow over minutes)
    live = [pid for pid in run if pid not in stopped]
    if av < stop and len(live) > 1:
        pid = max(live, key=lambda q: run[q][4]); os.killpg(pid, signal.SIGSTOP); stopped.append(pid); log(f"avail {av:.0f} GB: stopped {run[pid][0]} chunk {run[pid][1]}")
    elif stopped and av > 2 * stop + info[run[stopped[0]][0]][3]:
        pid = stopped.pop(0); os.killpg(pid, signal.SIGCONT); log(f"avail {av:.0f} GB: resumed {run[pid][0]} chunk {run[pid][1]}")
    ok = not os.path.exists(os.path.join(D, "pause")) and not stopped and psi() <= knob("max_psi", 15)
    try:
        for l in open(os.path.join(D, "minfree")):
            w = l.split()
            if len(w) == 2 and freegb(w[0]) < float(w[1]): ok = False
    except OSError: pass
    busy = {(r[0], r[1]) for r in run.values()}
    todo = [(tag, cz) for tag in tags for cz in info[tag][2] if cz not in done(tag) and (tag, cz) not in busy] if ok else []
    if todo and len(run) < knob("maxp", 8, int):
        tag, cz = todo[0]; src, dst, zs, pk = info[tag]
        if av - owed - pk >= knob("reserve_gb", 60):
            lf = open(os.path.join(D, tag + ".log"), "a")
            p = subprocess.Popen(["nice", "-n", NICE, PY, "-I", os.path.join(HERE, "maska.py"), src, dst, T, "1"], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                                 env=dict(os.environ, MASKA_Z=str(cz)))
            run[p.pid] = (tag, cz, p, lf, time.time()); log(f"{tag} chunk {cz} started (pid {p.pid}, {len(run)} running, {av:.0f} GB available)")
            time.sleep(5); continue
    if not run and not todo and all(os.path.exists(os.path.join(D, t + ".DONE")) for t in tags) and os.path.exists(os.path.join(D, "exit_when_done")):
        log("all done"); break
    time.sleep(10)
