"""finish.py WORK OUT_DIR --scroll NAME --url URL_DIR [--commit SHA] [--stamp YYYYMMDDHHMMSS] [--note TEXT ..]: grid.py's volume (WORK/vol/0) as a volume to publish: OUT_DIR/STAMP-7.910um-53keV-dls-i12-recon-pag125-masked.zarr,
zarr v3 with OME-NGFF 0.5, volcomp, levels 0 .. 5 (means of 2 x 2 x 2; level 0 at grid.py's q, the coarser ones at q 1), with how it was made in its attributes and in a README.md.
STAMP is the time when this program begins, or what --stamp says: a name that is known before the volume is made. The real time stands in the attributes ("created").
The voxels' size is the scan's own nominal one; what the stages say is in the README. Prints the new folder's name last."""
import argparse, glob, json, os, re, subprocess, sys, time
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get("RECON_BIN", H + "/../../build/recon")
def run(*a, **e): s = subprocess.run([str(x) for x in a], check=True, env={**os.environ, **e}, stdout=subprocess.PIPE, text=True).stdout; print(s, end="", flush=True); return s
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("work"); p.add_argument("out"); p.add_argument("--scroll", required=True); p.add_argument("--url", required=True); p.add_argument("--commit", default=""); p.add_argument("--gap", type=int, default=0, help="voxels cut off before the case, where mask.py had a --gap"); p.add_argument("--db", default="125"); p.add_argument("--lo", type=float, default=-.15); p.add_argument("--hi", type=float, default=.45); p.add_argument("--rings", default="", help="what was found when looking for rings in the finished volume; without it the README says nothing of them"); p.add_argument("--note", nargs="*", default=[]); p.add_argument("--stamp", default=""); p.add_argument("--have", default="", help="the folder in OUT_DIR that an earlier run packed already: only its attributes and README.md are written"); a = p.parse_args()
    W = a.work; S = json.load(open(W + "/state.json")); J = json.load(open(W + "/scan.json")); um = float(J["pixel size (um)"]); kev = J["energy (keV)"]; now = time.gmtime(); t = time.strptime(a.have[:14] or a.stamp, "%Y%m%d%H%M%S") if a.have or a.stamp else now; nz = S["nz"]; X0, NX, Y0, NY = S["box"]; ks = sorted(S["h"], key=int); hs = [S["h"][k] for k in ks]; P = J.get("subscans", [J])[0]   # a scan in two parts has what the stages say in its parts
    if S["joined"] != nz: raise SystemExit("the volume is not whole yet")
    name = f"{time.strftime('%Y%m%d%H%M%S', t)}-{um:.3f}um-{kev}keV-dls-i12-recon-pag{a.db}-masked.zarr"; o = f"{a.out}/{name}"; os.makedirs(a.out, exist_ok=True)
    if a.have and a.have != name: raise SystemExit(f"{a.have} is not {name}")
    if not a.have:
        run(R, "zpyr", "--group", W + "/half", "--levels", 5, RECON_PYR_Q="0")   # each level a mean of the one before, all of voxels that were never packed
        for l in range(5): x = run(R, "zpack", "--zarr", f"{W}/half/{l}", "--out", f"{W}/vol/{l + 1}", "--q", 1); open(f"{W}/log/pack{l + 1}.log", "w").write(x)
    E = [open(f"{W}/log/pack{l + 1}.log").read() for l in range(5)]
    e0 = [(float(x), float(m)) for f in glob.glob(W + "/log/join*.log") for x, m in re.findall(r"packing error rms ([\d.]+) levels over (\d+) voxels", open(f, errors="replace").read())]; err = [(sum(x * x * m for x, m in e0) / max(sum(m for _, m in e0), 1))**.5] + [float(re.search(r"rms ([\d.]+)", e)[1]) for e in E]
    if not a.have: run(R, "zv3", "--group", W + "/vol", "--out", o, "--name", "/", "--source", a.url)
    size = [sum(os.path.getsize(os.path.join(d, f)) for d, _, l in os.walk(f"{o}/{k}") for f in l) / 1e6 for k in range(6)]; mb = lambda v: f"{v / 1e3:.1f} GB" if v > 999 else f"{v:.0f} MB" if v > 9.5 else f"{v:.1f} MB"; q0 = json.load(open(W + "/vol/0/.zarray"))["compressor"]["q"]
    step = [(hs[i]["off"] - hs[i + 1]["off"]) / (hs[i]["y"] - hs[i + 1]["y"]) for i in range(len(hs) - 1) if "cut" not in hs[i + 1]]; g = lambda f, e: (re.findall(e, open(f, errors="replace").read()) if os.path.exists(f) else [])[-1:] or [None]
    M = [g(f"{W}/log/mask{k}.log", r"scroll's edge ([\d.]+) % lies against the case .*?by slice at most ([\d.]+) %")[0] for k in ks]; C = [open(f"{W}/cal/{k}/calib.txt").read() for k in ks]; left = [re.findall(r"[xyz] ([\d.]+)", h["left"]) for h in hs[1:]]
    cuts = []   # where the lab jack was moved between two parts of the scan: [the slice, the axis of the heights after it, the tilt between the parts in mrad]
    for k, h in zip(ks, hs):
        if "cut" in h: b = g(f"{W}/log/overlap{k}.0.log", r"slope along x (\S+), along y (\S+) ")[0]; cuts.append((h["cut"], -X0 - h["dx"], NY - 1 + Y0 + h["dy"], 1e3 * np.hypot(float(b[0]), float(b[1]))))
    K = [int(k) for k in ks]; mid = max(K) - min(K) + 1 - len(K); out = J["shape"][0] - len(K) - mid   # heights left out between others; before the first and after the last
    used = (f", {len(K)} of them used: " + " and ".join([f"{mid} between others would add no slice"] * (mid > 0) + [f"{out} at the end{'s' * (min(K) > 0 and max(K) + 1 < J['shape'][0])} hold{'s' * (out == 1)} none of the scroll"] * (out > 0))) if len(K) < J["shape"][0] else ""
    more = "".join(f" From slice {c} on (the lab jack had been moved) the scroll sat {t:.1f} mrad differently: the two parts are laid on each other there and blended over 64 slices only, so a point 3000 voxels from the middle may jump by up to {3 * t:.0f} voxels along z." for c, _, _, t in cuts)
    at = json.load(open(o + "/zarr.json")); made = at.get("attributes", {}).get("recon", {}).get("created") or time.strftime("%Y-%m-%dT%H:%M:%SZ", t if a.have else now); sc = lambda l: dict(path=str(l), coordinateTransformations=[dict(type="scale", scale=[um * 2**l] * 3), dict(type="translation", translation=[um * (2**l - 1) / 2] * 3)])
    at["attributes"] = dict(ome=dict(version="0.5", multiscales=[dict(name="/", axes=[dict(name=c, type="space", unit="micrometer") for c in "zyx"], datasets=[sc(l) for l in range(6)], type="mean", metadata=dict(downsampling_method="mean"))]),
        recon=dict(created=made, program="https://github.com/SuperOptimizer/recon", commit=a.commit, projections=a.url, facility="Diamond Light Source, beamline I12", energy_keV=kev, voxel_um=um, detector_distance_mm=round(P["detector_z"], 3), heights=J["shape"][0], heights_used=[int(k) for k in ks], lateral_positions=J["shape"][1], views_per_turn=3600, half_acquisition=True,
            phase=dict(filter="paganin", delta_beta=float(a.db)), backprojection="two-level filtered backprojection along the diverging rays", box_from_axis_xy=[X0, NX, Y0, NY], box_rows="counted before the turn: row r of this volume is row NY - 1 - r of the box", axis_xy=[-X0, NY - 1 + Y0], z_runs="against the detector's rows", handedness="right, as in the published I12 volumes",
            height_places=[dict(first_slice=h["first"], stage_mm=round(h["y"], 4), shift_xy=[round(h["dx"], 3), round(h["dy"], 3)], turn_deg=round(h["turn"], 5), magnified=round(h.get("s", 1), 7), row0=round(h["off"], 3)) for h in hs], parts_joined_at=[dict(slice=c, axis_xy_after=[round(x, 1), round(y, 1)], tilt_mrad=round(t, 2)) for c, x, y, t in cuts], edge_against_case_percent=[float(m[0]) if m else None for m in M]),
        recon_uint8_window_per_cm=[a.lo, a.hi], recon_uint8_kept_min=1, volcomp=dict(q_by_level={str(l): float(q0 if l == 0 else 1) for l in range(6)}, rms_error_by_level={str(l): round(err[l], 3) for l in range(6)}))
    json.dump(at, open(o + "/zarr.json", "w"), indent=1); d = lambda i: max(float(x[i]) for x in left) if left else 0; s = f"{np.mean(step):.3f}" if step else "-"
    open(o + "/README.md", "w").write(f"""# {a.scroll}: {um} um, {kev} keV, Diamond I12, reconstructed with recon

{nz} x {NY} x {NX} voxels (z, y, x) of {um} um, 8 bits. OME-Zarr (zarr v3, 128^3 chunks in 1024^3 shards), codec volcomp: level 0 at q {q0:g}, levels 1 to 5 (means of 2 x 2 x 2, taken of the voxels before packing) at q 1. Sizes: {', '.join(map(mb, size))}.

## Source

{a.url}
Made at Diamond Light Source, beamline I12, {P['ts_start'].strip()[:10]}: {J['shape'][0]} heights of {J['shape'][1]} lateral positions{used}, {J['shape'][0] * J['shape'][1]} scans of 3600 views over a whole turn, {kev} keV, detector {P['detector_z']:.0f} mm behind the scroll by the scan's own record. The raw data is the Vesuvius Challenge's open data.

## How it was made

https://github.com/SuperOptimizer/recon{', commit ' + a.commit if a.commit else ''}: `tools/dls/grid.py` (one height after the other), then `tools/dls/finish.py`.

1. Flat and dark fields; the pixels that are saturated in the flats (about 0.1 %) bridged from their neighbours.
2. The optics' distortion (up to 13 pixels at the corners), the places of the three lateral positions, the axis and its tilt: measured in the scans themselves, where the positions overlap and at opposite angles. What is left between the positions is about 0.1 pixel.
3. Rings: each detector pixel's own offset, from the mean over all views of a turn.
4. Phase: Paganin's filter, delta/beta {a.db}, no unsharp mask. 60, 125, 250 and 500 were compared on PHerc0842: 125 keeps the sheets apart, 250 and more blur them.
5. Filtered backprojection along the diverging rays.
6. The heights laid on one grid: shift, turn and place along z measured by 3-D correlation in the slices that both have; left over at most {d(0):.2f}, {d(1):.2f}, {d(2):.2f} voxels in x, y, z (robust standard deviation over patches). Where two heights have a slice they are blended, each by its distance to its own end; 57 slices of each height that a spot on the detector disturbs are taken from the height beside it.{more}
7. Mask: the scroll is kept with at most 24 voxels of air round it. The printed case and the film between case and scroll are 0{f', nothing nearer than {a.gap} voxels to the case is kept' if a.gap else '; where the scroll leans on the case it is kept up to it'}. Case and film are told from papyrus by their evenness. Kept voxels are at least 1 (before volcomp).

Levels: 0 is {a.lo} and 255 is {a.hi} 1/cm.

## Axes

z runs against the detector's rows, y down, x to the right: the same handedness as the published volumes of I12. This was checked by reconstructing raw slices of PHerc0172 and laying them over its published volume (20241024131838): only this orientation agrees. The scan turned about x {-X0}, y {NY - 1 + Y0}{"".join(f"; from slice {c} on about x {x:.0f}, y {y:.0f}" for c, x, y, _ in cuts)}. Which end of the scroll is its top is not known from the scan.

## What to know before using it

- The outermost layer: where the scroll leans on its case, {f'up to {a.gap} voxels ({a.gap * um:.0f} um) of papyrus are cut off with the wall' if a.gap else 'some of the plastic wall may have stayed with it: rather that than papyrus cut away'}. That is {', '.join(m[0] if m else '-' for m in M)} % of the scroll's edge in the heights from first to last (at most {max(float(m[1]) for m in M if m):.0f} % in one slice). Treat the outer 24 voxels as uncertain there.
- Film: short strands that lie close against the scroll are still there in places, as a thin even line at the edge. Single thin pieces of papyrus that stand free may have gone with the film.
{"- Rings: " + a.rings + chr(10) if a.rings else ""}- volcomp is lossy. Inside the mask levels 0 to 5 differ from the uncompressed voxels by {', '.join(f'{e:.1f}' for e in err)} grey levels (rms, all voxels). Next to the mask's edge, voxels that should be 0 can be a few levels above it.
- The voxel's size is the scan's nominal {um} um. The height stage gives {s} slices a millimetre ({1000 / np.mean(step) if step else um:.3f} um), the lateral stage about 7.88 um: the size is known to about 0.4 %.
- Mean levels are not calibrated against a known material.
""" + "".join(f"- {n}\n" for n in a.note))
    print(name)
if __name__ == "__main__": main()
